#!/usr/bin/env python3
"""
kat_check.py - known-answer / A-B gate for the int8 IMMA P-kernel (driven by kat_int8.sh).

Compares a control run of the production solver (tools/remote_gpu_solver.py, fp16 kernel, G6K_P_INT8_MODE=0 or the
production library) with the SAME run under G6K_P_INT8_MODE=1 on the known answer
    SVP Challenge dim 145 / seed 300955  ->  norm 3016  (||v||^2 = 9094428, verified 2026-12-21)
and decides PASS / FAIL / INCONCLUSIVE from the two logs, the two live_status.json files and tools/verify_vector.py.

Criteria (all must hold for PASS; the first failing one is reported, all are printed):
  (A) evidence   the int8 log contains the banner "[G6K_P_INT8] P-phase mode=1" (the int8-enabled libG6K.so was loaded
                 and the int8 kernel drove the sieve); the control log contains "mode=0" or no banner (production lib).
  (B) health     no "CUDA Error" / "Traceback" / "cudaError" in the int8 log; "Result overflow" lines in the int8 log
                 <= control + --ovf-tol (default 5).
  (C) schedule   the per-iteration tables printed by kernel/gpu_sieve.cpp (n It #B ... | L B P Qi T Psflops) are split
                 into sieve calls (a call starts at It==0).  On the common prefix of both runs the n of the k-th call
                 must agree, and for every call with n >= --min-n the number of iterations must satisfy
                     |It_int8 - It_ctrl| <= max(--it-tol, ceil(--it-rel * It_ctrl))      (defaults 1 and 0.10)
                 The reviewer's "+-1 iteration" is --it-rel 0.  Two fp16 runs of the same randomised sieve already
                 differ by a few percent in iterations at the top layers (bucket centres are drawn from an RNG seeded
                 with the lattice seed, but multi-threaded insertion order is not deterministic), so calibrate the
                 tolerance with a control-vs-control run (kat_int8.sh control) if a FAIL here is marginal.
  (D) answer     the int8 run's best vector (live_status.json: best_vector_str / best_sq_norm) has
                     4*S < (2*(KNOWN+1)-1)^2   <=>   ||v|| < KNOWN + 0.5   (integer norm <= KNOWN, exact big-int)
                 AND tools/verify_vector.py --record KNOWN+1 exits 0 on it (exact lattice membership, read-only
                 auditor).  If the control missed the answer as well the result is INCONCLUSIVE (exit 3): the known
                 answer is a probabilistic outcome of the randomised sieve; re-run with more top repeats.
                 If verify_vector.py is not available (node side) the script stops with exit 4 ("verification
                 pending"): pull the directory to the controller and run `kat_int8.sh verify`.
Speed is reported, not gated: per-layer sums of the P and T columns (control vs int8) on the common prefix.

usage:
  python3 kat_check.py --ctrl-log L0 --int8-log L1 --ctrl-status S0.json --int8-status S1.json
                       [--basis LATTICE.txt --verify-script tools/verify_vector.py] [--dim 145] [--known-norm 3016]
                       [--min-n 100] [--it-tol 1] [--it-rel 0.10] [--ovf-tol 5] [--json OUT.json] [--vector-out V.txt]
  python3 kat_check.py --selftest
exit: 0 PASS, 2 FAIL, 3 INCONCLUSIVE (control missed the known answer too), 4 missing input / verification pending
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys

# fixed-width prefix printed by gpu_sieve.cpp: setw(4) n, setw(4) it, setw(7) #B, setw(7) Bsize, setw(7) Bvar,
# then nine setw(9) fields, then "| " and six setw(8) timing fields (L B P Qi T Psflops)
PREFIX_OFFSETS = [0, 4, 8, 15, 22, 29, 38, 47, 56, 65, 74, 83, 92, 101]
PREFIX_COLS = ["n", "it", "nb", "bsize", "bvar", "a_s", "lenbound", "silen", "ql", "q2", "q3", "nondup", "replaced"]
TIMING_COLS = ["L", "B", "P", "Qi", "T", "psflops"]
INT_COLS = {"n", "it", "nb", "bsize", "ql", "q2", "q3", "nondup", "replaced"}
TABLE_LIKE_RE = re.compile(r"^\s*\d+\s*\d+\s*\d+.*\|")
BANNER_RE = re.compile(r"\[G6K_P_INT8\] P-phase mode=(\d)")


def parse_row(line):
    line = line.rstrip("\r\n")
    bar = line.find("|")
    if bar < 0:
        return None
    prefix, rest = line[:bar], line[bar + 1:]
    vals = None
    if bar == PREFIX_OFFSETS[-1]:
        sliced = [prefix[a:b] for a, b in zip(PREFIX_OFFSETS, PREFIX_OFFSETS[1:])]
        if all(s.strip() for s in sliced):
            vals = sliced
    if vals is None:
        toks = prefix.split()
        if len(toks) != len(PREFIX_COLS):
            return None
        vals = toks
    ttoks = rest.split()
    if len(ttoks) != len(TIMING_COLS):
        return None
    row = {}
    try:
        for name, text in zip(PREFIX_COLS, vals):
            text = text.strip()
            row[name] = int(text) if name in INT_COLS else float(text)
        for name, text in zip(TIMING_COLS, ttoks):
            row[name] = float(text)
    except ValueError:
        return None
    return row


def parse_log(text):
    rows, unparsed, banners, errors, overflows = [], 0, [], 0, 0
    for line in text.splitlines():
        m = BANNER_RE.search(line)
        if m:
            banners.append(int(m.group(1)))
        if "CUDA Error" in line or "cudaError" in line or line.startswith("Traceback"):
            errors += 1
        if "Result overflow" in line:
            overflows += 1
        r = parse_row(line)
        if r is not None:
            rows.append(r)
        elif TABLE_LIKE_RE.match(line) and "n   It" not in line:
            unparsed += 1
    return {"rows": rows, "unparsed": unparsed, "banners": banners, "errors": errors, "overflows": overflows}


def sieve_calls(rows):
    """Split rows into sieve calls: a new call starts at it==0 (or when n changes / it does not advance)."""
    calls = []
    cur = None
    last_it = None
    for r in rows:
        if r["it"] == 0 or cur is None or r["n"] != cur["n"] or (last_it is not None and r["it"] <= last_it):
            cur = {"n": r["n"], "its": 0, "replaced": 0, "P": 0.0, "T": 0.0, "Qi": 0.0, "B": 0.0, "psflops": []}
            calls.append(cur)
        cur["its"] = max(cur["its"], r["it"] + 1)
        cur["replaced"] += r["replaced"]
        for k in ("P", "T", "Qi", "B"):
            cur[k] += r[k]
        cur["psflops"].append(r["psflops"])
        last_it = r["it"]
    for c in calls:
        c["psflops_mean"] = sum(c["psflops"]) / len(c["psflops"]) if c["psflops"] else 0.0
        del c["psflops"]
    return calls


def exact_norm2(vec_str):
    toks = [t for t in re.split(r"[\s,\[\]]+", vec_str.strip()) if t]
    v = [int(t) for t in toks]
    return v, sum(x * x for x in v)


def integer_norm_ok(norm2, known):
    # ||v|| < known + 0.5  <=>  4*S < (2*(known+1) - 1)^2   (exact integers)
    return 4 * norm2 < (2 * (known + 1) - 1) ** 2


def load_status(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def run_verify(script, basis, vec_path, dim, record):
    cmd = [sys.executable, "-I", script, "--basis", basis, "--vec", "@" + vec_path, "--dim", str(dim), "--record", str(record)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, f"verify_vector.py could not be run: {e}"
    out = (p.stdout or "") + (p.stderr or "")
    return p.returncode, out.strip()[-800:]


def check(args):
    res = {"criteria": {}, "result": None}
    fails, notes = [], []

    with open(args.ctrl_log, "r", encoding="utf-8", errors="replace") as fh:
        ctrl = parse_log(fh.read())
    with open(args.int8_log, "r", encoding="utf-8", errors="replace") as fh:
        int8 = parse_log(fh.read())

    # (A) evidence
    a_ok = (1 in int8["banners"]) and all(b == 1 for b in int8["banners"]) and all(b == 0 for b in ctrl["banners"])
    res["criteria"]["A_evidence"] = {"ok": a_ok, "int8_banners": sorted(set(int8["banners"])), "ctrl_banners": sorted(set(ctrl["banners"]))}
    if not a_ok:
        fails.append("A: int8 log must contain '[G6K_P_INT8] P-phase mode=1' (and only mode=1); control must be mode=0 or production (no banner). "
                     f"int8={sorted(set(int8['banners']))} ctrl={sorted(set(ctrl['banners']))}")

    # (B) health
    b_ok = int8["errors"] == 0 and int8["overflows"] <= ctrl["overflows"] + args.ovf_tol
    res["criteria"]["B_health"] = {"ok": b_ok, "int8_errors": int8["errors"], "int8_overflow_lines": int8["overflows"],
                                   "ctrl_overflow_lines": ctrl["overflows"], "ovf_tol": args.ovf_tol}
    if not b_ok:
        fails.append(f"B: int8 errors={int8['errors']} 'Result overflow' lines int8={int8['overflows']} ctrl={ctrl['overflows']} (+{args.ovf_tol} allowed)")

    # (C) schedule / iterations
    cc, ci = sieve_calls(ctrl["rows"]), sieve_calls(int8["rows"])
    common = min(len(cc), len(ci))
    c_rows, c_fail = [], []
    for k in range(common):
        f, g = cc[k], ci[k]
        if f["n"] != g["n"]:
            c_fail.append(f"call #{k}: n differs (ctrl {f['n']} vs int8 {g['n']}) -> schedules diverged, check the arguments")
            break
        tol = max(args.it_tol, math.ceil(args.it_rel * f["its"]))
        ok = abs(g["its"] - f["its"]) <= tol or f["n"] < args.min_n
        c_rows.append({"call": k, "n": f["n"], "its_ctrl": f["its"], "its_int8": g["its"], "tol": tol, "ok": ok,
                       "replaced_ctrl": f["replaced"], "replaced_int8": g["replaced"],
                       "P_ctrl": round(f["P"], 1), "P_int8": round(g["P"], 1), "T_ctrl": round(f["T"], 1), "T_int8": round(g["T"], 1),
                       "Qi_ctrl": round(f["Qi"], 1), "Qi_int8": round(g["Qi"], 1),
                       "psflops_ctrl": round(f["psflops_mean"], 1), "psflops_int8": round(g["psflops_mean"], 1)})
        if not ok:
            c_fail.append(f"call #{k} n={f['n']}: iterations ctrl {f['its']} vs int8 {g['its']} (tol {tol})")
    c_ok = not c_fail and common > 0 and ctrl["unparsed"] == 0 and int8["unparsed"] == 0
    if common == 0:
        c_fail.append("no per-iteration table rows in one of the logs (rows print only for n>=80)")
    if ctrl["unparsed"] or int8["unparsed"]:
        c_fail.append(f"unparsable table-like lines: ctrl {ctrl['unparsed']} int8 {int8['unparsed']}")
    res["criteria"]["C_schedule"] = {"ok": c_ok, "calls_ctrl": len(cc), "calls_int8": len(ci), "common": common, "rows": c_rows, "problems": c_fail}
    if not c_ok:
        fails.append("C: " + "; ".join(c_fail))
    # speed summary (not gated)
    gated = [r for r in c_rows if r["n"] >= args.min_n]
    if gated:
        sp = sum(r["P_ctrl"] for r in gated); si = sum(r["P_int8"] for r in gated)
        st = sum(r["T_ctrl"] for r in gated); sti = sum(r["T_int8"] for r in gated)
        res["speed"] = {"min_n": args.min_n, "P_ctrl_s": round(sp, 1), "P_int8_s": round(si, 1), "P_ratio": round(si / sp, 3) if sp else None,
                        "T_ctrl_s": round(st, 1), "T_int8_s": round(sti, 1), "T_ratio": round(sti / st, 3) if st else None}

    # (D) known answer
    d = {"known_norm": args.known_norm}
    ctrl_hit = int8_hit = None
    try:
        s0 = load_status(args.ctrl_status); s1 = load_status(args.int8_status)
        v0, n0 = exact_norm2(s0["best_vector_str"]); v1, n1 = exact_norm2(s1["best_vector_str"])
        d.update({"ctrl_best_sq": n0, "ctrl_best_norm": round(math.sqrt(n0), 4), "int8_best_sq": n1, "int8_best_norm": round(math.sqrt(n1), 4),
                  "ctrl_status_sq": s0.get("best_sq_norm"), "int8_status_sq": s1.get("best_sq_norm"),
                  "int8_vec_dim": len(v1), "ctrl_vec_dim": len(v0)})
        if s1.get("best_sq_norm") not in (None, n1):
            notes.append(f"int8 live_status best_sq_norm={s1.get('best_sq_norm')} != recomputed {n1}")
        if len(v1) != args.dim:
            fails.append(f"D: int8 best vector has {len(v1)} coordinates, expected {args.dim}")
        ctrl_hit = integer_norm_ok(n0, args.known_norm)
        int8_hit = integer_norm_ok(n1, args.known_norm)
        d.update({"ctrl_reached_known": ctrl_hit, "int8_reached_known": int8_hit})
        if args.vector_out:
            with open(args.vector_out, "w", encoding="utf-8") as fh:
                fh.write("[" + " ".join(str(x) for x in v1) + "]\n")
            d["vector_out"] = args.vector_out
        if int8_hit:
            if args.verify_script and args.basis:
                vec_path = args.vector_out or (os.path.splitext(args.int8_status)[0] + ".vec.txt")
                if not args.vector_out:
                    with open(vec_path, "w", encoding="utf-8") as fh:
                        fh.write("[" + " ".join(str(x) for x in v1) + "]\n")
                rc, out = run_verify(args.verify_script, args.basis, vec_path, args.dim, args.known_norm + 1)
                d.update({"verify_rc": rc, "verify_tail": out})
                if rc != 0:
                    fails.append(f"D: tools/verify_vector.py exit {rc} on the int8 vector (record {args.known_norm + 1}): {out[-200:]}")
            else:
                d["verify_rc"] = None
                d["verify_pending"] = True
        else:
            fails.append(f"D: int8 run did not reach integer norm <= {args.known_norm} (best {math.sqrt(n1):.3f}); control "
                         + ("reached it" if ctrl_hit else f"did not reach it either (best {math.sqrt(n0):.3f})"))
    except (OSError, KeyError, ValueError, json.JSONDecodeError) as e:
        fails.append(f"D: cannot evaluate live_status files: {e}")
    res["criteria"]["D_answer"] = d

    # verdict
    if fails:
        if int8_hit is False and ctrl_hit is False and not any(f.startswith(("A:", "B:", "C:")) for f in fails):
            res["result"] = "INCONCLUSIVE"; code = 3
        else:
            res["result"] = "FAIL"; code = 2
    elif d.get("verify_pending"):
        res["result"] = "VERIFY_PENDING"; code = 4
    else:
        res["result"] = "PASS"; code = 0
    res["fails"], res["notes"] = fails, notes
    return res, code


def print_report(res):
    c = res["criteria"]
    print(f"(A) evidence : {'ok' if c['A_evidence']['ok'] else 'FAIL'}  int8 banners={c['A_evidence']['int8_banners']} ctrl banners={c['A_evidence']['ctrl_banners']}")
    b = c["B_health"]
    print(f"(B) health   : {'ok' if b['ok'] else 'FAIL'}  int8 errors={b['int8_errors']} overflow lines int8={b['int8_overflow_lines']} ctrl={b['ctrl_overflow_lines']}")
    s = c["C_schedule"]
    print(f"(C) schedule : {'ok' if s['ok'] else 'FAIL'}  sieve calls ctrl={s['calls_ctrl']} int8={s['calls_int8']} compared={s['common']}")
    print(f"    {'#':>3} {'n':>4} {'It_ctrl':>7} {'It_int8':>7} {'tol':>3} {'ok':>3} {'repl_ctrl':>10} {'repl_int8':>10} {'P_ctrl':>8} {'P_int8':>8} {'T_ctrl':>8} {'T_int8':>8} {'Qi_ctrl':>8} {'Qi_int8':>8}")
    for r in s["rows"]:
        print(f"    {r['call']:>3} {r['n']:>4} {r['its_ctrl']:>7} {r['its_int8']:>7} {r['tol']:>3} {'y' if r['ok'] else 'N':>3} "
              f"{r['replaced_ctrl']:>10} {r['replaced_int8']:>10} {r['P_ctrl']:>8} {r['P_int8']:>8} {r['T_ctrl']:>8} {r['T_int8']:>8} {r['Qi_ctrl']:>8} {r['Qi_int8']:>8}")
    for p in s["problems"]:
        print(f"    problem: {p}")
    if "speed" in res:
        sp = res["speed"]
        print(f"    speed (n>={sp['min_n']}, not gated): P {sp['P_ctrl_s']} s -> {sp['P_int8_s']} s (x{sp['P_ratio']})   T {sp['T_ctrl_s']} s -> {sp['T_int8_s']} s (x{sp['T_ratio']})")
    d = c["D_answer"]
    print(f"(D) answer   : known {d.get('known_norm')}  ctrl best {d.get('ctrl_best_norm')} reached={d.get('ctrl_reached_known')}  "
          f"int8 best {d.get('int8_best_norm')} reached={d.get('int8_reached_known')}  verify_vector.py rc={d.get('verify_rc')}"
          + ("  (verification pending: run kat_int8.sh verify on the controller)" if d.get("verify_pending") else ""))
    for n in res["notes"]:
        print(f"    note: {n}")
    for f in res["fails"]:
        print(f"    FAIL: {f}")
    print(f"KAT_INT8_RESULT: {res['result']}")


def _fmt_row(n, it, nb, bsize, bvar, a_s, lb, sil, ql, q2, q3, nd, rep, L, B, P, Qi, T, ps):
    # emulate the exact C++ formatting (std::left, fixed widths, no separators)
    def w(v, width, prec=None):
        s = (f"{v:.{prec}f}" if prec is not None else f"{v}")
        return s.ljust(width)
    return (w(n, 4) + w(it, 4) + w(nb, 7) + w(bsize, 7) + w(bvar, 7, 0) + w(a_s, 9, 2) + w(lb, 9, 3) + w(sil, 9, 3)
            + w(ql, 9) + w(q2, 9) + w(q3, 9) + w(nd, 9) + w(rep, 9) + "| "
            + w(L, 8, 2) + w(B, 8, 2) + w(P, 8, 2) + w(Qi, 8, 2) + w(T, 8, 2) + w(ps, 8, 2))


def selftest():
    import tempfile
    hdr = "n   It  #B     Bsize  Bvar   A/S      lenbound s.i.len  #Ql      #Q2      #Q3      #nondup  #replaced| L       B       P       Qi      T       Psflops"
    def make_log(mode, its_by_layer, p_scale):
        lines = [f"[G6K_P_INT8] P-phase mode={mode} (0=half, 1=int8, 2=shadow) slack=2 filter=1 report_every=256"] if mode is not None else []
        for n, its in its_by_layer:
            lines.append(hdr)
            for it in range(its):
                lines.append(_fmt_row(n, it, 1234, 65536, 123, 0.95, 1.330, 1.401, 123456789, 987654321, 12345, 100000000, 1234567,
                                      0.01, 41.0, 76.0 * p_scale, 10.0, 125.0 - 76.0 * (1 - p_scale), 115.0))
        return "\n".join(lines) + "\n"
    ctrl = make_log(0, [(100, 3), (110, 8), (118, 20), (120, 31)], 1.0)
    int8 = make_log(1, [(100, 3), (110, 9), (118, 19), (120, 33)], 0.65)
    bad = make_log(1, [(100, 3), (110, 9), (118, 19), (120, 40)], 0.65)
    vec = "[" + " ".join(["3016"] + ["0"] * 144) + "]"       # norm exactly 3016 -> integer norm 3016 passes
    vec_bad = "[" + " ".join(["3017"] + ["0"] * 144) + "]"
    with tempfile.TemporaryDirectory() as td:
        def wr(name, text):
            p = os.path.join(td, name)
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(text)
            return p
        l0, l1, lb = wr("c.log", ctrl), wr("i.log", int8), wr("b.log", bad)
        s0 = wr("s0.json", json.dumps({"best_vector_str": vec, "best_sq_norm": 3016 ** 2}))
        s1 = wr("s1.json", json.dumps({"best_vector_str": vec, "best_sq_norm": 3016 ** 2}))
        sb = wr("sb.json", json.dumps({"best_vector_str": vec_bad, "best_sq_norm": 3017 ** 2}))
        base = ["--dim", "145", "--known-norm", "3016"]
        ns = argparse.Namespace(ctrl_log=l0, int8_log=l1, ctrl_status=s0, int8_status=s1, basis=None, verify_script=None, dim=145,
                                known_norm=3016, min_n=100, it_tol=1, it_rel=0.10, ovf_tol=5, vector_out=None)
        r, code = check(ns)
        assert code == 4 and r["result"] == "VERIFY_PENDING", (code, r["fails"])         # no verify script -> pending
        rows = r["criteria"]["C_schedule"]["rows"]
        assert [x["ok"] for x in rows] == [True, True, True, True], rows                    # 31 vs 33 within ceil(3.1)=4
        assert abs(r["speed"]["P_ratio"] - (64 * 0.65 / 62)) < 2e-3, r["speed"]       # 64 int8 rows x 0.65 vs 62 ctrl rows
        ns.int8_log = lb
        r, code = check(ns)
        assert code == 2 and any(f.startswith("C:") for f in r["fails"]), r["fails"]       # 31 vs 40 -> FAIL
        ns.int8_log = l1; ns.int8_status = sb
        r, code = check(ns)
        assert code == 2 and any("did not reach" in f for f in r["fails"]), r["fails"]      # int8 missed, ctrl hit -> FAIL
        ns.ctrl_status = sb
        r, code = check(ns)
        assert code == 3 and r["result"] == "INCONCLUSIVE", (code, r["fails"])              # both missed
        ns.ctrl_status = s0; ns.int8_status = s1; ns.ctrl_log = l1                           # control with a mode=1 banner -> A fails
        r, code = check(ns)
        assert code == 2 and any(f.startswith("A:") for f in r["fails"]), r["fails"]
        # fake verify script: exit 0 -> PASS
        vs = wr("verify.py", "import sys\nprint('ok', sys.argv)\nsys.exit(0)\n")
        ns.ctrl_log = l0; ns.verify_script = vs; ns.basis = wr("basis.txt", "[]"); ns.vector_out = os.path.join(td, "v.txt")
        r, code = check(ns)
        assert code == 0 and r["result"] == "PASS", (code, r["fails"], r["criteria"]["D_answer"])
        assert open(ns.vector_out).read().startswith("[3016 0 0")
        vs2 = wr("verify2.py", "import sys\nsys.exit(1)\n")
        ns.verify_script = vs2
        r, code = check(ns)
        assert code == 2 and any("verify_vector.py exit 1" in f for f in r["fails"]), r["fails"]
    # parser: a glued 9-digit field is still sliced correctly
    row = parse_row(_fmt_row(132, 7, 1234, 65536, 123, 0.95, 1.330, 1.401, 123456789, 987654321, 12345, 100000000, 1234567, 0.01, 41, 76, 10, 125, 115))
    assert row and row["q2"] == 987654321 and row["replaced"] == 1234567 and row["P"] == 76.0, row
    print("kat_check selftest OK")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ctrl-log"); ap.add_argument("--int8-log")
    ap.add_argument("--ctrl-status"); ap.add_argument("--int8-status")
    ap.add_argument("--basis", default=None, help="official lattice file (NTL [[...]] format) for verify_vector.py")
    ap.add_argument("--verify-script", default=None, help="path to tools/verify_vector.py (read-only auditor)")
    ap.add_argument("--dim", type=int, default=145)
    ap.add_argument("--known-norm", type=int, default=3016)
    ap.add_argument("--min-n", type=int, default=100, help="gate iteration counts only for sieve calls with n >= this")
    ap.add_argument("--it-tol", type=int, default=1)
    ap.add_argument("--it-rel", type=float, default=0.10)
    ap.add_argument("--ovf-tol", type=int, default=5)
    ap.add_argument("--json", default=None)
    ap.add_argument("--vector-out", default=None, help="write the int8 run's best vector here ([v1 ... vn])")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    for a in ("ctrl_log", "int8_log", "ctrl_status", "int8_status"):
        if not getattr(args, a) or not os.path.isfile(getattr(args, a)):
            print(f"KAT_INT8_RESULT: MISSING_INPUT ({a} = {getattr(args, a)})")
            return 4
    res, code = check(args)
    print_report(res)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
    return code


if __name__ == "__main__":
    sys.exit(main())
