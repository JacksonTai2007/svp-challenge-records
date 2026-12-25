#!/usr/bin/env python3
"""
High-Velocity Small-Determinant + Dual-Hash Tensor Core Blitz Solver
(tools/remote_fast_blitz.py).

Designed for rapid Hall of Fame entry & multi-dimension breakthrough on 83.5 GiB A100 nodes:
  1. Parallel NTL-9.3.0 determinant pre-filter (`svp_scan_small_p`):
       Scans 11,000+ official NTL-9.3.0 primes p = det(L) in ~4 seconds across 11 cores,
       selecting seeds with p / 2^(10*n - 1) -> 1.000+ (minimum possible lattice volume,
       doubling Poisson density below any fixed integer Euclidean norm target).
  2. Optimal mid-dimension Dual-Hash Tensor Core configuration (`params.txt` + `runchal2.sh`):
       - dh_min = max(86, dim - 37) (96 for dim=133, 98 for dim=135) so Dual-Hash Lifting (#Ql)
         fires across every pump iteration in [dh_min, MSD].
       - dh_dim = 20, dh_vecs = 48, dh_acceptance = 1e-5, dh_dim4free = min(32, dim - msd + 6).
       - GSO float_type = "long double" for dim <= 148 (fast hardware 80-bit extended precision),
         "dd" for dim >= 149.
  3. Sequential 1-seed-at-a-time full blitz to MSD (minimizing expected time-to-first-win),
     with zero-leak RecordWatcher (`best_lifts()` + `shortest_x_np(20000)` Babai-0 big-int proof)
     and automatic multi-dimension chaining (`dim=133 -> dim=135 -> dim=136 -> dim=141`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import gc
import json
import math
import multiprocessing as mp
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import psutil
from fpylll import BKZ as FPYLLL_BKZ
from fpylll import GSO, IntegerMatrix
from fpylll.algorithms.bkz2 import BKZReduction as BKZ2
from fpylll.tools.bkz_stats import dummy_tracer
from fpylll.util import gaussian_heuristic

from g6k.algorithms.pump import pump
from g6k.siever_params import SieverParams
from g6k.utils.util import load_matrix_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from remote_gpu_solver import (
    RecordWatcher,
    WatchedSiever,
    atomic_write_json,
    db_size_ec21,
    determine_ec21_tier_limits,
    get_remaining_session_sec,
    get_system_ram_stats_gib,
    pump_ec21,
    query_gpu_telemetry,
    read_live_record,
    save_basis_checkpoint,
    success_prob,
)


def _scan_prime_chunk(task: Tuple[str, int, int, int, float]) -> List[Tuple[float, int]]:
    scan_bin, dim, s0, cnt, max_ratio = task
    cmd = [scan_bin, str(dim), str(s0), str(cnt), f"{max_ratio:.6f}"]
    if os.name == "posix":
        cmd = ["nice", "-n", "19"] + cmd
    out = subprocess.check_output(cmd, text=True)
    hits: List[Tuple[float, int]] = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2:
            hits.append((float(parts[1]), int(parts[0])))
    return hits


def scan_smallest_p_seeds(
    scan_bin: str,
    dim: int,
    seed_start: int,
    total_count: int,
    top_k: int,
    workers: int = 11,
) -> List[Tuple[int, float]]:
    t0 = time.time()
    chunk = max(100, total_count // workers)
    tasks = [
        (scan_bin, dim, seed_start + i * chunk, chunk, 1.015)
        for i in range(workers)
    ]
    all_hits: List[Tuple[float, int]] = []
    with mp.Pool(processes=workers) as pool:
        for sub in pool.map(_scan_prime_chunk, tasks):
            all_hits.extend(sub)
    all_hits.sort(key=lambda x: (x[0], x[1]))
    chosen = [(seed, ratio) for (ratio, seed) in all_hits[:top_k]]
    dt_s = time.time() - t0
    preview = [(s, round(r, 6)) for s, r in chosen[:6]]
    print(
        f"[SMALL_P_SCAN] dim={dim} scanned {chunk * workers} NTL-9.3.0 seeds in {dt_s:.2f}s | "
        f"found {len(all_hits)} with p/2^{10*dim-1}<=1.015 | Top-6={preview}",
        flush=True,
    )
    return chosen


def build_blitz_schedule(start_d: int, msd: int, top_repeats: int = 2) -> List[int]:
    # S2: top pumps step down from msd in strides of BLITZ_TOP_STEP (default 3) -> no msd-1 / msd-2 pumps;
    # BLITZ_TOP_STEP=0 restores the legacy +6/+4/+2/+1 rule.
    top_step = int(os.environ.get("BLITZ_TOP_STEP", "3"))
    d = max(60, min(start_d, msd))
    seq: List[int] = []
    if top_step > 0:
        low = [x for x in (76, 82, 88, 94, 100, 104) if d <= x < msd]
        tops: List[int] = []
        t = msd - top_step
        while t > 104:
            tops.append(t)
            t -= top_step
        tops.reverse()
        tops = [t for t in tops if t >= d]  # 12-24 fix: honour start_d on resume (e.g. start 113 -> [113, 116], start 116 -> [116])
        cut = (tops[0] - 2) if tops else (msd - 2)
        seq = [x for x in low if x <= cut] + tops
    else:
        while d < msd:
            seq.append(d)
            if d < 96:
                d = min(msd, d + 6)
            elif d < 106:
                d = min(msd, d + 4)
            elif d < msd - 2:
                d = min(msd, d + 2)
            else:
                d = min(msd, d + 1)
    for _ in range(max(1, top_repeats)):
        seq.append(msd)
    return seq


def blitz_single_seed(
    node_id: str,
    dim: int,
    seed: int,
    p_ratio: float,
    seed_rank: int,
    total_seeds: int,
    record_norm: int,
    msd: int,
    bucketer: str,
    threads: int,
    top_repeats: int,
    work_dir: Path,
    gen_bin: str,
    resume_mat: Optional[Path] = None,
    start_sieve_dim: int = 76,
    legacy_pump: bool = False,
    skip_final_down_sieve: bool = False,
    down_sieve_min_n_gap: int = 12,
    up_lift_off: bool = False,
    final_pump_boost: bool = False,
) -> bool:
    t0 = time.time()
    proc = psutil.Process(os.getpid())
    status_file = work_dir / "live_status.json"
    wins_jsonl = work_dir / "candidates_breaking_record.jsonl"
    blitz_dir = work_dir / f"blitz_dim{dim}"
    blitz_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = blitz_dir / f"ckpt_dim{dim}_seed{seed}.mat"

    if resume_mat is not None and resume_mat.exists():
        print(f"[INIT_BLITZ] Resuming dim={dim} seed={seed} from {resume_mat} @ start_d={start_sieve_dim}", flush=True)
        A, _ = load_matrix_file(str(resume_mat), doLLL=True, high_prec=True)
        t_bkz = time.time() - t0
        eff_start_d = start_sieve_dim
    else:
        raw_file = blitz_dir / f"raw_dim{dim}_seed{seed}.txt"
        if not raw_file.exists():
            with open(raw_file, "w", encoding="utf-8") as fh:
                subprocess.run([gen_bin, "--dim", str(dim), "--seed", str(seed)], stdout=fh, check=True)

        A, _ = load_matrix_file(str(raw_file), doLLL=True, high_prec=True)
        raw_file.unlink(missing_ok=True)

        # Fast progressive BKZ-24 -> BKZ-44 -> BKZ-60 preprocessing
        gso_pre = GSO.Mat(A, float_type="dd" if dim >= 149 else "d")
        gso_pre.update_gso()
        bkz = BKZ2(gso_pre)
        for beta in (24, 44, 60):
            if beta < dim:
                par = FPYLLL_BKZ.Param(
                    block_size=beta,
                    strategies=FPYLLL_BKZ.DEFAULT_STRATEGY,
                    max_loops=2,
                    flags=FPYLLL_BKZ.MAX_LOOPS | FPYLLL_BKZ.GH_BND,
                )
                bkz(par)
        t_bkz = time.time() - t0
        eff_start_d = 76

    _, total_ram_gib = get_system_ram_stats_gib()
    db_limit = determine_ec21_tier_limits(dim, total_ram_gib, 128)[1]
    live_rec = read_live_record(work_dir, dim)
    if live_rec is not None and live_rec < record_norm:
        record_norm = live_rec
    dh_min_opt = max(86, dim - 37)
    dh_d4f_opt = max(22, dim - msd + 6)

    M = GSO.Mat(
        A,
        float_type="dd" if dim >= 149 else "long double",
        U=IntegerMatrix.identity(dim, int_type=A.int_type),
        UinvT=IntegerMatrix.identity(dim, int_type=A.int_type),
    )

    params = SieverParams(
        threads=threads,
        gpus=1,
        streams_per_thread=1,
        default_sieve="gpu",
        gauss_crossover=40,
        gpu_bucketer=bucketer,
        gpu_triple=True,
        db_size_base=math.sqrt(4.0 / 3.0),
        db_size_factor=2.77,
        db_limit=db_limit,
        reserved_db_size=min(db_limit, db_size_ec21(msd) + 20000),
        saturation_ratio=0.375,
        saturation_radius=4.0 / 3.0,
        multi_bucket=4,
        max_nr_buckets=65536,
        dh_min=dh_min_opt,
        dh_dim=16,  # P1 (bench 2026-12-24): dual-hash lifting also where l = dim - msd < 20
        dh_vecs=48,
        dh_acceptance=1e-5,
        dh_dim4free=dh_d4f_opt,
        otf_lift=True,
        lift_radius=1.8,
        lift_unitary_only=True,
        sample_by_sums=True,
    )

    g6k = WatchedSiever(M, params, seed=seed + 1337)
    watcher = RecordWatcher(
        g6k=g6k,
        node_id=node_id,
        dim=dim,
        seed=seed,
        record_norm=record_norm,
        out_jsonl=wins_jsonl,
        topk_db=20000,
        t_start=t0,
        max_sieve_dim=msd,
    )
    g6k.watcher = watcher
    watcher.scan_basis_rows("post_bkz60")

    gh = math.sqrt(gaussian_heuristic([g6k.M.get_r(i, i) for i in range(dim)]))
    goal_r0 = (record_norm - 0.5) ** 2
    schedule_ds = build_blitz_schedule(eff_start_d, msd, top_repeats=top_repeats)

    print(
        f"[START_BLITZ] {node_id} | dim={dim} seed={seed} (#{seed_rank}/{total_seeds}, p_ratio={p_ratio:.6f}) | "
        f"rec={record_norm} (<{record_norm-0.5}) | GH={gh:.2f} | bkz60={t_bkz:.1f}s "
        f"init_best={math.sqrt(watcher.best2):.2f} | dh_min={dh_min_opt} buck={bucketer} | sched={schedule_ds}",
        flush=True,
    )

    stagnant_high = 0
    shared_solved_flag = work_dir.parent / f"SOLVED_DIM_{dim}.flag"
    local_solved_flag = work_dir / f"SOLVED_DIM_{dim}.flag"
    for step_idx, d_cur in enumerate(schedule_ds, 1):
        if local_solved_flag.exists() or shared_solved_flag.exists():
            print(f"[SKIP_MID_SEED] dim={dim} marked solved by controller/peer; advancing!", flush=True)
            break
        best2_prev = watcher.best2
        live_rec = read_live_record(work_dir, dim)
        if live_rec is not None and live_rec < watcher.record_norm:
            print(f"[RECORD_REFRESH] dim={dim}: HoF record {watcher.record_norm} -> {live_rec}", flush=True)
            watcher.set_record(live_rec)
            record_norm = live_rec
            goal_r0 = (record_norm - 0.5) ** 2

        t_step = time.time()
        f_eff = max(0, dim - d_cur)
        watcher.pump_target_l = f_eff
        step_lr = 1.55 if d_cur < dh_min_opt else 1.8
        down_stop_d = max(50, d_cur - 36)

        is_final_pump = step_idx == len(schedule_ds)
        ds_min_n = None if (down_sieve_min_n_gap <= 0 or d_cur < 100) else d_cur - down_sieve_min_n_gap
        boost = (
            {"saturation_ratio": 0.5, "dh_acceptance": 1e-5, "lift_radius": 2.0}
            if (final_pump_boost and is_final_pump)
            else None
        )
        with g6k.temp_params(lift_radius=step_lr):
            if legacy_pump:
                pump(
                    g6k,
                    dummy_tracer,
                    0,
                    dim,
                    f_eff,
                    goal_r0=goal_r0,
                    down_sieve=True,
                    down_stop=down_stop_d,
                    start_up_n=50,
                    prefer_left_insert=1.25,
                    saturation_error="weaken",
                    verbose=False,
                )
            else:
                pump_ec21(
                    g6k,
                    dummy_tracer,
                    0,
                    dim,
                    f_eff,
                    goal_r0=goal_r0,
                    down_sieve=not (skip_final_down_sieve and is_final_pump),
                    down_sieve_min_n=None if is_final_pump else ds_min_n,
                    start_up_n=50,  # keep 50 to avoid cold-DB nr_buckets=1 > GPUVECNUM=65536 segfault in gpu_sieve.cpp:874
                    prefer_left_insert=1.25,
                    saturation_error="weaken",
                    up_lift_off=up_lift_off,
                    top_boost=boost,
                )

        watcher.scan_basis_rows(f"blitz_d{d_cur}")
        save_basis_checkpoint(g6k, ckpt_file)

        dt_step = time.time() - t_step
        exact_norm = math.sqrt(watcher.best2)
        af = exact_norm / gh
        psucc_msd, _, _ = success_prob(g6k, msd, record_norm - 0.5, R2=1.6)
        ram_used, ram_tot = get_system_ram_stats_gib()
        rss_gib = proc.memory_info().rss / (1024.0**3)

        payload = {
            "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "node_id": node_id,
            "mode": f"fast_blitz_seed{seed_rank}of{total_seeds}",
            "dim": dim,
            "seed": seed,
            "p_ratio": round(p_ratio, 6),
            "record_norm": record_norm,
            "safety_target": record_norm - 0.5,
            "gh": round(gh, 3),
            "step": step_idx,
            "total_steps_planned": len(schedule_ds),
            "current_sieve_dim": d_cur,
            "max_sieve_dim": msd,
            "db_size": g6k.db_size(),
            "rss_gib": round(rss_gib, 3),
            "ram_used_gb": round(ram_used, 2),
            "ram_total_gb": round(ram_tot, 2),
            "gpu_telemetry": query_gpu_telemetry(),
            "pump_wall_sec": round(dt_step, 2),
            "remaining_session_hours": round(get_remaining_session_sec() / 3600.0, 2),
            "total_elapsed_sec": round(time.time() - t0, 2),
            "p_succ_d130": round(psucc_msd, 5),
            "best_sq_norm": watcher.best2,
            "best_exact_norm": round(exact_norm, 6),
            "best_approx_factor": round(af, 5),
            "record_broken": watcher.record_hit,
            "checkpoint_mat": str(ckpt_file),
            "best_vector_str": "[" + " ".join(str(x) for x in watcher.best_vec) + "]",
        }
        atomic_write_json(status_file, payload)

        print(
            f"[DONE #{step_idx}/{len(schedule_ds)}] dim={dim} s={seed} (p={p_ratio:.5f}) @ d={d_cur}/{msd} | "
            f"best={exact_norm:.2f} (rec={record_norm}, AF={af:.5f}, P_msd={psucc_msd:.3f}) | "
            f"dt={dt_step:.1f}s tot={time.time()-t0:.1f}s",
            flush=True,
        )

        if watcher.record_hit:
            win_copy = work_dir / f"WIN_CAND_dim{dim}_seed{seed}_sq{watcher.best2}.json"
            atomic_write_json(win_copy, payload)
            g6k.watcher = None
            watcher.g6k = None
            del g6k, watcher, M, A
            gc.collect()
            return True

        if d_cur >= msd - 4:
            stagnant_high = 0 if watcher.best2 < best2_prev else (stagnant_high + 1)
            if os.environ.get("BLITZ_EARLY_ROTATE", "0") == "1" and stagnant_high >= 2 and d_cur >= msd - 2:  # S2: off by default
                print(
                    f"[BLITZ_EARLY_ROTATE] dim={dim} s={seed}: 2 consecutive high pumps @ d={d_cur} "
                    f"plateaued at lambda_1~={exact_norm:.2f} > {record_norm}; rotating to next small-p seed!",
                    flush=True,
                )
                break

    hit_ret = watcher.record_hit
    g6k.watcher = None
    watcher.g6k = None
    del g6k, watcher, M, A
    gc.collect()
    return hit_ret


def main() -> int:
    parser = argparse.ArgumentParser(description="Small-Determinant + Dual-Hash Tensor Core Blitz Engine.")
    parser.add_argument("--node-id", type=str, default="Node-06")
    parser.add_argument(
        "--targets",
        type=str,
        default="133:2905:114,135:2910:115,136:2914:116,141:2978:119",
        help="Comma-separated dim:record:msd targets",
    )
    parser.add_argument("--bucketer", type=str, default="bgj1", choices=["bgj1", "bdgl"])
    parser.add_argument("--scan-start", type=int, default=60000)
    parser.add_argument("--scan-count", type=int, default=11000)
    parser.add_argument("--max-seeds-per-dim", type=int, default=16)
    parser.add_argument("--skip-seeds", type=str, default="", help="Comma-separated seeds already tested to skip")
    parser.add_argument(
        "--explicit-first-seeds",
        type=str,
        default="",
        help="Optional pre-scanned seed[:p_ratio],... list for the first target dim (skips 75s rescan!)",
    )
    parser.add_argument("--top-repeats", type=int, default=1)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--work-dir", type=Path, default=Path("/opt/svp_work"))
    parser.add_argument("--gen-bin", type=str, default="/opt/svp_stack/local/bin/svp_gen_ntl930")
    parser.add_argument("--scan-bin", type=str, default="/opt/svp_stack/local/bin/svp_scan_small_p")
    parser.add_argument("--resume-mat", type=Path, default=None)
    parser.add_argument("--start-sieve-dim", type=int, default=76)
    parser.add_argument(
        "--legacy-pump",
        action="store_true",
        help="A/B baseline: call g6k.algorithms.pump.pump exactly as before.",
    )
    parser.add_argument(
        "--skip-final-down-sieve",
        action="store_true",
        help="Final pump of each seed: insert + shrink only, no down re-sieve.",
    )
    parser.add_argument(
        "--down-sieve-min-n-gap",
        type=int,
        default=12,
        help="Intermediate pumps (d >= 100) re-sieve on the way down only while n > d - gap (0 = original).",
    )
    parser.add_argument(
        "--up-lift-off",
        action="store_true",
        help="H5: disable OTF lifting in up-phase layers below the top 3.",
    )
    parser.add_argument(
        "--final-pump-boost",
        action="store_true",
        help="H1: boost saturation_ratio=0.5, dh_acceptance=1e-5, lift_radius=2.0 on top 3 layers of final pump.",
    )
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    threads = max(1, min(12, args.threads))
    skip_set = {int(x.strip()) for x in args.skip_seeds.split(",") if x.strip()}

    target_list = []
    for spec in args.targets.split(","):
        spec = spec.strip()
        if not spec:
            continue
        p_toks = spec.split(":")
        target_list.append((int(p_toks[0]), int(p_toks[1]), int(p_toks[2])))

    bg_workers = max(1, min(2, threads // 3))
    bg_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    next_dim_scan_fut: Optional[concurrent.futures.Future] = None
    next_dim_scanned: Optional[int] = None

    try:
        for t_idx, (dim, record_norm, msd) in enumerate(target_list):
            win_flag = args.work_dir / f"SOLVED_DIM_{dim}.flag"
            parent_win_flag = args.work_dir.parent / f"SOLVED_DIM_{dim}.flag"
            if win_flag.exists() or parent_win_flag.exists():
                print(f"[SKIP] dim={dim} already solved ({win_flag})", flush=True)
                continue

            tail_scan_fut: Optional[concurrent.futures.Future] = None
            if args.explicit_first_seeds.strip():
                top_seeds: List[Tuple[int, float]] = []
                for item in args.explicit_first_seeds.split(","):
                    item = item.strip()
                    if not item:
                        continue
                    if ":" in item:
                        sv, rv = item.split(":", 1)
                        top_seeds.append((int(sv), float(rv)))
                    else:
                        top_seeds.append((int(item), 1.0005))
                args.explicit_first_seeds = ""  # only applies to the first active target dim
            elif next_dim_scan_fut is not None and next_dim_scanned == dim:
                top_seeds = next_dim_scan_fut.result()
                next_dim_scan_fut = None
            elif args.resume_mat is not None and args.resume_mat.exists():
                m_seed = re.search(r"seed(\d+)", args.resume_mat.name)
                res_seed = int(m_seed.group(1)) if m_seed else args.scan_start
                top_seeds = [(res_seed, 1.0001)]
                tail_scan_fut = bg_pool.submit(
                    scan_smallest_p_seeds,
                    args.scan_bin,
                    dim,
                    args.scan_start,
                    args.scan_count,
                    args.max_seeds_per_dim,
                    bg_workers,
                )
            else:
                # Fast 2-4s bootstrap scan (~1,500 seeds) so GPU starts sieving immediately without 7m stall,
                # while the remaining seeds scan asynchronously at nice -n 19 during Seed #1's GPU sieve!
                quick_cnt = min(args.scan_count, 1500)
                top_seeds = scan_smallest_p_seeds(
                    scan_bin=args.scan_bin,
                    dim=dim,
                    seed_start=args.scan_start,
                    total_count=quick_cnt,
                    top_k=max(2, args.max_seeds_per_dim),
                    workers=min(11, threads),
                )
                if not top_seeds:
                    top_seeds = [(args.scan_start, 1.5)]
                rem_cnt = args.scan_count - quick_cnt
                if rem_cnt > 0:
                    tail_scan_fut = bg_pool.submit(
                        scan_smallest_p_seeds,
                        args.scan_bin,
                        dim,
                        args.scan_start + quick_cnt,
                        rem_cnt,
                        args.max_seeds_per_dim,
                        bg_workers,
                    )

            top_seeds = [item for item in top_seeds if item[0] not in skip_set]
            tried_in_dim: set[int] = set()
            won_dim = False
            seed_queue = list(top_seeds)
            idx = 0

            while seed_queue:
                seed_val, p_rat = seed_queue.pop(0)
                if seed_val in tried_in_dim or seed_val in skip_set:
                    continue
                if win_flag.exists() or parent_win_flag.exists():  # 12-24 fix: a peer solved this dim mid-list -> next dim, not next seed
                    print(f"[SKIP_DIM] dim={dim} marked solved by controller/peer; advancing to the next dimension", flush=True)
                    break
                tried_in_dim.add(seed_val)
                idx += 1

                # Pre-scan NEXT target dimension in background once current dim's tail scan has merged
                if tail_scan_fut is None and next_dim_scan_fut is None and (t_idx + 1) < len(target_list):
                    nxt_dim = target_list[t_idx + 1][0]
                    next_dim_scanned = nxt_dim
                    next_dim_scan_fut = bg_pool.submit(
                        scan_smallest_p_seeds,
                        args.scan_bin,
                        nxt_dim,
                        args.scan_start,
                        args.scan_count,
                        args.max_seeds_per_dim,
                        bg_workers,
                    )

                won_dim = blitz_single_seed(
                    node_id=args.node_id,
                    dim=dim,
                    seed=seed_val,
                    p_ratio=p_rat,
                    seed_rank=idx,
                    total_seeds=args.max_seeds_per_dim,
                    record_norm=record_norm,
                    msd=msd,
                    bucketer=args.bucketer,
                    threads=threads,
                    top_repeats=args.top_repeats,
                    work_dir=args.work_dir,
                    gen_bin=args.gen_bin,
                    resume_mat=args.resume_mat,
                    start_sieve_dim=args.start_sieve_dim,
                    legacy_pump=args.legacy_pump,
                    skip_final_down_sieve=args.skip_final_down_sieve,
                    down_sieve_min_n_gap=args.down_sieve_min_n_gap,
                    up_lift_off=args.up_lift_off,
                    final_pump_boost=args.final_pump_boost,
                )
                args.resume_mat = None
                args.start_sieve_dim = 76
                if won_dim:
                    print(
                        f"\n*** [CANDIDATE_BLITZ] {args.node_id} candidate hit on dim={dim} (seed={seed_val}); "
                        f"awaiting controller verification & advancing immediately to next dimension! ***\n",
                        flush=True,
                    )
                    break

                if tail_scan_fut is not None:
                    extra_seeds = tail_scan_fut.result()
                    tail_scan_fut = None
                    merged = {s: r for s, r in (seed_queue + extra_seeds) if s not in tried_in_dim and s not in skip_set}
                    ranked = sorted(merged.items(), key=lambda kv: (kv[1], kv[0]))
                    rem_slots = max(0, args.max_seeds_per_dim - idx)
                    seed_queue = ranked[:rem_slots]
                if idx >= args.max_seeds_per_dim:
                    break
    finally:
        bg_pool.shutdown(wait=False)

    return 0


if __name__ == "__main__":
    sys.exit(main())
