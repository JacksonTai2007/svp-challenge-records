#!/usr/bin/env python3
"""
bench_qi_overlap.py - A/B + known-answer driver for the qi_overlap patch (run on the Colab node).

Run it with PYTHONPATH pointing at the tree whose binaries you want to test (apply_and_build.sh builds a
separate copy, e.g. /opt/svp_stack/g6k-gpu-qi) and pass --expect-g6k-dir so a silently loaded production
.so aborts the run instead of producing a meaningless A/B.

The sieve dimension reached by the pump is blocksize - dim4free.

Examples
  # n = 120 A/B (basis dim 150 from the official SVP-challenge generator, seed 0), same randomization
  python3 bench_qi_overlap.py --challenge-dim 150 --blocksize 150 --dim4free 30 --mode legacy  --seed 1 \
          --expect-g6k-dir /opt/svp_stack/g6k-gpu-qi --log ab_legacy_120.log
  python3 bench_qi_overlap.py --challenge-dim 150 --blocksize 150 --dim4free 30 --mode overlap --seed 1 \
          --expect-g6k-dir /opt/svp_stack/g6k-gpu-qi --log ab_overlap_120.log

  # cheap known-answer test (dim 110 seed 1, BKZ-40 -> pump f=12 with down-sieve; exact SVP norm 2670.5204
  # was reached by two independent production-tree runs): both modes must reach <= 2670.6
  python3 bench_qi_overlap.py --challenge-dim 110 --challenge-seed 1 --bkz 40 --blocksize 110 --dim4free 12 \
          --down-sieve --mode overlap --expect-dim 110 --expect-seed 1 --expect-norm-le 2670.6 \
          --expect-g6k-dir /opt/svp_stack/g6k-gpu-qi --log kat110_overlap.log

  # record-vector known-answer test (project WIN #6: dim 132 seed 500824, exact norm 2837.607 found at d=110
  # of a 132@113 blitz; blitz recipe passed through --param, pump stops at the hit via --goal-norm)
  python3 bench_qi_overlap.py --challenge-dim 132 --challenge-seed 500824 --bkz 24 --bkz 44 --bkz 60 \
          --blocksize 132 --dim4free 19 --down-sieve --prefer-left-insert 1.25 --goal-norm 2838.5 \
          --param dh_min=95 --param dh_dim=20 --param dh_vecs=48 --param dh_acceptance=1e-5 --param dh_dim4free=25 \
          --param lift_radius=1.8 --param saturation_ratio=0.375 --param multi_bucket=4 --param db_size_factor=2.77 \
          --mode overlap --expect-dim 132 --expect-seed 500824 --expect-norm-le 2838.5 \
          --expect-g6k-dir /opt/svp_stack/g6k-gpu-qi --log kat132_overlap.log

--log redirects file descriptor 2, so the C++ per-iteration table (std::cerr) and the
"gpu_sieve: Qi overlap ON/OFF" line end up in the file; parse it with parse_gpu_sieve_log.py.
Exit codes: 0 ok / KAT passed, 1 KAT failed, 2 setup guard failed (wrong tree, unknown param, wrong basis).
"""
import argparse
import json
import os
import re
import sys
import time


def parse_kv(item):
    if "=" not in item:
        raise argparse.ArgumentTypeError("--param expects key=value, got %r" % item)
    key, val = item.split("=", 1)
    low = val.lower()
    if low in ("true", "false"):
        return key, low == "true"
    for conv in (int, float):
        try:
            return key, conv(val)
        except ValueError:
            pass
    return key, val


def loaded_libg6k_paths():
    """Paths of every libG6K*.so mapped into this process (Linux /proc; [] elsewhere)."""
    paths = []
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 6 and "libG6K" in parts[5] and parts[5] not in paths:
                    paths.append(parts[5])
    except OSError:
        pass
    return paths


def peak_rss_gib():
    try:
        import resource
        kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # KiB on Linux
        return round(kib / (1024.0 ** 2), 2)
    except Exception:
        return None


def guard(cond, msg):
    if not cond:
        print("BENCH " + json.dumps({"event": "guard_failed", "reason": msg}), flush=True)
        print("BENCH " + json.dumps({"event": "guard_failed", "reason": msg}), file=sys.stderr, flush=True)
        sys.exit(2)


def seed_from_basis_name(path):
    name = os.path.basename(path)
    for pat in (r"seed[-_]?0*(\d+)", r"dim[-_]?\d+[-_]s(\d+)", r"_(\d+)_(\d+)\.(?:txt|mat)$"):
        m = re.search(pat, name)
        if m:
            return int(m.group(m.lastindex))
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--basis", help="basis file in fplll / SVP-challenge matrix format (e.g. tools/fetch_lattice.py output)")
    src.add_argument("--challenge-dim", type=int, help="fetch dim/seed from the official generator via g6k.utils.util.load_svpchallenge_and_randomize")
    ap.add_argument("--challenge-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0, help="basis re-randomization seed (use the same value for both modes)")
    ap.add_argument("--bkz", type=int, action="append", default=[], metavar="BLOCKSIZE",
                    help="progressive fpylll BKZ2 preprocessing block sizes (repeatable, e.g. --bkz 24 --bkz 44 --bkz 60); default none")
    ap.add_argument("--bkz-loops", type=int, default=2, help="max_loops per BKZ block size (default 2, as in the blitz recipe)")
    ap.add_argument("--blocksize", type=int, required=True)
    ap.add_argument("--dim4free", type=int, required=True)
    ap.add_argument("--kappa", type=int, default=0)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--streams-per-thread", type=int, default=1)
    ap.add_argument("--mode", choices=["legacy", "overlap"], required=True,
                    help="sets G6K_QI_OVERLAP=0 (legacy) or 1 (overlap) before the first sieve; always explicit")
    ap.add_argument("--param", action="append", default=[], type=parse_kv, help="extra SieverParams key=value (repeatable)")
    ap.add_argument("--allow-unknown-params", action="store_true",
                    help="do not abort when a --param key is not a known SieverParams attribute (typo guard)")
    ap.add_argument("--start-up-n", type=int, default=50)
    ap.add_argument("--down-sieve", action="store_true")
    ap.add_argument("--prefer-left-insert", type=float, default=1.04, help="pump() prefer_left_insert (blitz uses 1.25)")
    goal = ap.add_mutually_exclusive_group()
    goal.add_argument("--goal-r0", type=float, default=None, help="pump() goal_r0 (squared norm)")
    goal.add_argument("--goal-norm", type=float, default=None, help="same as --goal-r0 NORM**2")
    ap.add_argument("--expect-dim", type=int, default=None, help="abort unless the loaded basis has this dimension")
    ap.add_argument("--expect-seed", type=int, default=None, help="abort unless the challenge seed (or the seed in the --basis file name) matches")
    ap.add_argument("--expect-norm-le", type=float, default=None,
                    help="known-answer test: after the pump sqrt(r_kappa) must be <= this bound, else exit 1")
    ap.add_argument("--expect-g6k-dir", default=None,
                    help="abort unless the imported g6k package AND the mapped libG6K.so live under this directory")
    ap.add_argument("--log", help="append fd 2 (C++ std::cerr: per-iteration table) to this file")
    args = ap.parse_args()

    # must be set before the first gpu_sieve() call; the C++ side reads it once (static)
    os.environ["G6K_QI_OVERLAP"] = "1" if args.mode == "overlap" else "0"

    if args.log:
        fd = os.open(args.log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        os.dup2(fd, 2)
        sys.stderr = os.fdopen(2, "w", buffering=1)

    import g6k as g6k_pkg
    from g6k import Siever, SieverParams
    from g6k.algorithms.pump import pump
    try:
        from g6k.utils.stats import dummy_tracer
    except ImportError:
        from fpylll.tools.bkz_stats import dummy_tracer
    from g6k.utils.util import load_matrix_file, load_svpchallenge_and_randomize

    g6k_dir = os.path.realpath(os.path.dirname(os.path.dirname(g6k_pkg.__file__)))
    libs = [os.path.realpath(p) for p in loaded_libg6k_paths()]
    if args.expect_g6k_dir:
        want = os.path.realpath(args.expect_g6k_dir)
        guard(g6k_dir == want or g6k_dir.startswith(want + os.sep),
              "imported g6k from %s, expected under %s (fix PYTHONPATH)" % (g6k_dir, want))
        guard(len(libs) >= 1, "no libG6K.so mapping found in /proc/self/maps (non-Linux? or static build)")
        guard(all(p.startswith(want + os.sep) for p in libs),
              "libG6K.so loaded from %s, expected under %s (rpath/LD_LIBRARY_PATH points at another tree)" % (libs, want))

    if args.basis:
        A, _ = load_matrix_file(args.basis, randomize=True, seed=args.seed)
        basis_desc = args.basis
        if args.expect_seed is not None:
            s = seed_from_basis_name(args.basis)
            guard(s is not None, "--expect-seed given but no seed number recognisable in the basis file name %r" % args.basis)
            guard(s == args.expect_seed, "basis file name seed %d != --expect-seed %d" % (s, args.expect_seed))
    else:
        A, _ = load_svpchallenge_and_randomize(args.challenge_dim, s=args.challenge_seed, seed=args.seed)
        basis_desc = "svpchallenge dim %d seed %d" % (args.challenge_dim, args.challenge_seed)
        if args.expect_seed is not None:
            guard(args.challenge_seed == args.expect_seed, "--challenge-seed %d != --expect-seed %d" % (args.challenge_seed, args.expect_seed))
    if args.expect_dim is not None:
        guard(A.nrows == args.expect_dim, "basis dimension %d != --expect-dim %d" % (A.nrows, args.expect_dim))

    t_bkz = 0.0
    if args.bkz:
        from fpylll import GSO, BKZ as FPYLLL_BKZ
        from fpylll.algorithms.bkz2 import BKZReduction as BKZ2
        t0 = time.time()
        gso_pre = GSO.Mat(A, float_type="dd" if A.nrows >= 149 else "d")
        gso_pre.update_gso()
        bkz = BKZ2(gso_pre)
        for beta in args.bkz:
            if beta < A.nrows:
                bkz(FPYLLL_BKZ.Param(block_size=beta, strategies=FPYLLL_BKZ.DEFAULT_STRATEGY, max_loops=args.bkz_loops,
                                     flags=FPYLLL_BKZ.MAX_LOOPS | FPYLLL_BKZ.GH_BND))
        t_bkz = time.time() - t0

    extra = dict(args.param)
    kw = dict(threads=args.threads, streams_per_thread=args.streams_per_thread, default_sieve="gpu")
    kw.update(extra)                      # --param may override threads / streams_per_thread / default_sieve
    params = SieverParams(**kw)
    _ua = getattr(params, "unknown_attributes", ()); unknown = tuple(_ua() if callable(_ua) else _ua)
    if unknown and not args.allow_unknown_params:
        guard(False, "unknown SieverParams attribute(s) %s - typo? (use --allow-unknown-params to override)" % (unknown,))
    g6k = Siever(A, params)

    goal_r0 = args.goal_r0
    if args.goal_norm is not None:
        goal_r0 = args.goal_norm ** 2

    header = {
        "event": "start", "mode": args.mode, "G6K_QI_OVERLAP": os.environ["G6K_QI_OVERLAP"],
        "g6k_dir": g6k_dir, "libG6K": libs, "basis": basis_desc, "dim": A.nrows,
        "bkz": args.bkz, "bkz_s": round(t_bkz, 1),
        "kappa": args.kappa, "blocksize": args.blocksize, "dim4free": args.dim4free,
        "sieve_dim": args.blocksize - args.dim4free, "threads": args.threads,
        "streams_per_thread": args.streams_per_thread, "down_sieve": args.down_sieve,
        "prefer_left_insert": args.prefer_left_insert, "goal_r0": goal_r0,
        "params_extra": extra, "unknown_params": list(unknown), "params_effective": params.dict(),
        "seed": args.seed, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    line = "BENCH " + json.dumps(header, default=str)
    print(line, flush=True)
    print(line, file=sys.stderr, flush=True)

    t0 = time.time()
    pump(g6k, dummy_tracer, args.kappa, args.blocksize, args.dim4free,
         down_sieve=args.down_sieve, goal_r0=goal_r0, start_up_n=args.start_up_n,
         prefer_left_insert=args.prefer_left_insert, saturation_error="weaken", verbose=True)
    wall = time.time() - t0

    r_kappa = g6k.M.get_r(args.kappa, args.kappa)
    norm = r_kappa ** 0.5
    summary = {
        "event": "done", "mode": args.mode, "G6K_QI_OVERLAP": os.environ["G6K_QI_OVERLAP"],
        "sieve_dim": args.blocksize - args.dim4free, "pump_wall_s": round(wall, 1),
        "r_kappa": r_kappa, "norm": norm, "peak_rss_gib": peak_rss_gib(),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    line = "BENCH " + json.dumps(summary)
    print(line, flush=True)
    print(line, file=sys.stderr, flush=True)

    if args.expect_norm_le is not None:
        passed = norm <= args.expect_norm_le
        kat = {"event": "kat", "mode": args.mode, "norm": norm, "bound": args.expect_norm_le, "pass": bool(passed),
               "basis": basis_desc, "sieve_dim": args.blocksize - args.dim4free}
        line = "BENCH " + json.dumps(kat)
        print(line, flush=True)
        print(line, file=sys.stderr, flush=True)
        if not passed:
            sys.exit(1)


if __name__ == "__main__":
    main()
