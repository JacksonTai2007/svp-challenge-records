#!/usr/bin/env python3
"""
Eurocrypt'21 Section 4.3 Two-Stage GPU Successive Halving ("Seed Horse-Racing" / 赛马引擎)
(tools/remote_seed_scout.py).

Replaces cheap static LLL/BKZ GS-slope proxies with true medium-depth GPU workout sampling
on 83.5 GiB nodes (Node-06, safe for d <= 124 with db_limit = N(124) = 1.54e8):

  - Stage 0 (Parallel CPU): LLL + BKZ-60 preprocessing across candidate seeds (11 workers).
  - Stage 1 (GPU Sieve to d=112, down_sieve=True, RecordWatcher active):
      Evaluates actual realized lift quality r_0 / gh(L)^2 and post-pump Beta capture
      probability P_succ(d_target=130) via:
          S_1 = (r_0 / gh(L)^2) - 0.02 * ln(P_succ(130; current pumped profile))   [smaller is better]
      Promotes Top `stage2_k` seeds!
  - Stage 2 (GPU Sieve continuation from Stage-1 .mat up to d=122, down_sieve=True):
      Computes S_2, exports Top-2 reduced `.mat` checkpoints (`race_winner_dim{n}_seed{s}_d122.mat`)
      and writes structured leaderboard to `/opt/svp_work/race_results.json` & `live_status.json`
      for immediate handoff to 167 GiB heavy nodes (Node-01 / Node-05).
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import math
import multiprocessing as mp
import os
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
from fpylll import GSO, IntegerMatrix, LLL
from fpylll.algorithms.bkz2 import BKZReduction as BKZ2
from fpylll.tools.bkz_stats import dummy_tracer
from fpylll.util import gaussian_heuristic

from g6k.algorithms.pump import pump
from g6k.siever_params import SieverParams
from g6k.utils.util import load_matrix_file

# Reuse exact RecordWatcher, WatchedSiever, success_prob, db_size_ec21 from remote_gpu_solver
sys.path.insert(0, str(Path(__file__).resolve().parent))
from remote_gpu_solver import (
    RecordWatcher,
    WatchedSiever,
    atomic_write_json,
    build_ec21_schedule,
    db_size_ec21,
    determine_ec21_tier_limits,
    get_system_ram_stats_gib,
    pump_ec21,
    query_gpu_telemetry,
    read_live_record,
    save_basis_checkpoint,
    success_prob,
)


def stage0_bkz60_worker(task: Tuple[int, int, str, str]) -> Tuple[int, str, float]:
    dim, seed, gen_bin, out_mat_str = task
    t0 = time.time()
    out_mat = Path(out_mat_str)
    if out_mat.exists() and out_mat.stat().st_size > 10000:
        return seed, out_mat_str, 0.0

    raw_tmp = out_mat.with_suffix(".raw")
    with open(raw_tmp, "w", encoding="utf-8") as fh:
        subprocess.run([gen_bin, "--dim", str(dim), "--seed", str(seed)], stdout=fh, check=True)

    A = IntegerMatrix.from_file(str(raw_tmp))
    raw_tmp.unlink(missing_ok=True)
    LLL.reduction(A)

    M = GSO.Mat(A, float_type="dd" if dim >= 155 else "d")
    M.update_gso()
    bkz = BKZ2(M)
    for beta in (24, 42, 60):
        if beta < dim:
            par = FPYLLL_BKZ.Param(
                block_size=beta,
                strategies=FPYLLL_BKZ.DEFAULT_STRATEGY,
                max_loops=2,
                flags=FPYLLL_BKZ.MAX_LOOPS | FPYLLL_BKZ.GH_BND,
            )
            bkz(par)

    tmp_save = out_mat.with_suffix(".tmp")
    tmp_save.write_text(str(A) + "\n", encoding="utf-8")
    tmp_save.replace(out_mat)
    return seed, out_mat_str, round(time.time() - t0, 2)


def run_gpu_workout_stage(
    node_id: str,
    stage_name: str,
    dim: int,
    seed: int,
    record_norm: int,
    in_mat: Path,
    out_mat: Path,
    start_d: int,
    target_d: int,
    threads: int,
    work_dir: Path,
    top_repeats: int = 1,
    eval_target_d: int = 130,
) -> Dict[str, Any]:
    t0 = time.time()
    proc = psutil.Process(os.getpid())
    _, host_ram_gib = get_system_ram_stats_gib()
    db_limit = determine_ec21_tier_limits(dim, host_ram_gib, 128)[1]
    live_rec = read_live_record(work_dir, dim)
    if live_rec is not None and live_rec < record_norm:
        record_norm = live_rec
    wins_jsonl = work_dir / "candidates_breaking_record.jsonl"
    status_file = work_dir / "live_status.json"

    A, _ = load_matrix_file(str(in_mat), doLLL=True, high_prec=True)
    M = GSO.Mat(
        A,
        float_type="dd" if dim >= 155 else "long double",
        U=IntegerMatrix.identity(dim, int_type=A.int_type),
        UinvT=IntegerMatrix.identity(dim, int_type=A.int_type),
    )

    params = SieverParams(
        threads=threads,
        gpus=1,
        streams_per_thread=1,
        default_sieve="gpu",
        gauss_crossover=40,
        gpu_bucketer="bgj1",
        gpu_triple=True,
        db_size_base=math.sqrt(4.0 / 3.0),
        db_size_factor=2.77,
        db_limit=db_limit,
        reserved_db_size=min(db_limit, db_size_ec21(target_d) + 10000),
        saturation_ratio=0.375,
        saturation_radius=4.0 / 3.0,
        multi_bucket=4,
        max_nr_buckets=65536,
        dh_min=112,
        dh_dim=24,
        dh_vecs=32,
        dh_acceptance=5e-6,
        dh_dim4free=min(32, max(18, dim - 130 + 4)),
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
        max_sieve_dim=target_d,
    )
    g6k.watcher = watcher
    watcher.scan_basis_rows(f"{stage_name}_init")

    gh = math.sqrt(gaussian_heuristic([g6k.M.get_r(i, i) for i in range(dim)]))
    goal_r0 = (record_norm - 0.5) ** 2
    pref_left = 1.3 if dim == 156 else 1.2

    sched = build_ec21_schedule(dim, start_d, target_d, top_repeats=top_repeats)
    for d_cur in sched:
        f_eff = max(0, dim - d_cur)
        watcher.pump_target_l = f_eff
        step_lr = 1.5 if d_cur < 112 else 1.8
        with g6k.temp_params(lift_radius=step_lr):
            pump_ec21(
                g6k,
                dummy_tracer,
                0,
                dim,
                f_eff,
                goal_r0=goal_r0,
                down_sieve=True,
                down_sieve_min_n=None if d_cur >= target_d else (d_cur - 12 if d_cur >= 100 else None),
                start_up_n=50,  # keep 50 to avoid cold-DB nr_buckets=1 > GPUVECNUM=65536 segfault in gpu_sieve.cpp:874
                prefer_left_insert=pref_left,
                saturation_error="weaken",
            )
        watcher.scan_basis_rows(f"{stage_name}_d{d_cur}")
        save_basis_checkpoint(g6k, out_mat)
        if watcher.record_hit:
            break

    watcher.scan_basis_rows(f"{stage_name}_end")
    save_basis_checkpoint(g6k, out_mat)

    eff_eval_d = min(dim, max(target_d, eval_target_d))
    psucc_eval, hits_eval, gamma_eval = success_prob(g6k, eff_eval_d, record_norm - 0.5, R2=1.6)
    r0_over_gh2 = watcher.best2 / (gh * gh)
    score_S = r0_over_gh2 - 0.02 * math.log(max(1e-12, psucc_eval))
    exact_norm = math.sqrt(watcher.best2)
    rss_gib = proc.memory_info().rss / (1024.0**3)
    ram_used, ram_tot = get_system_ram_stats_gib()

    res = {
        "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "node_id": node_id,
        "mode": f"horse_race_{stage_name}",
        "dim": dim,
        "seed": seed,
        "record_norm": record_norm,
        "current_sieve_dim": target_d,
        "max_sieve_dim": max(target_d, eval_target_d),
        "gh": round(gh, 3),
        "best_sq_norm": watcher.best2,
        "best_exact_norm": round(exact_norm, 6),
        "best_approx_factor": round(exact_norm / gh, 5),
        "r0_over_gh2": round(r0_over_gh2, 6),
        "p_succ_d130": round(psucc_eval, 5),
        "gamma_130": round(gamma_eval, 5),
        "race_score_S": round(score_S, 6),
        "rss_gib": round(rss_gib, 3),
        "ram_used_gb": round(ram_used, 2),
        "ram_total_gb": round(ram_tot, 2),
        "gpu_telemetry": query_gpu_telemetry(),
        "wall_sec": round(time.time() - t0, 2),
        "record_broken": watcher.record_hit,
        "checkpoint_mat": str(out_mat),
        "best_vector_str": "[" + " ".join(str(x) for x in watcher.best_vec) + "]",
    }
    atomic_write_json(status_file, res)
    print(
        f"[RACE {stage_name}] dim={dim} seed={seed} @ d={target_d} | S={score_S:.6f} "
        f"(r0/gh^2={r0_over_gh2:.5f}, P_succ={psucc_eval:.4f}) | best={exact_norm:.2f} "
        f"(AF={exact_norm/gh:.5f}) | dt={res['wall_sec']:.1f}s -> {out_mat.name}",
        flush=True,
    )
    g6k.watcher = None
    watcher.g6k = None
    del g6k, watcher, M, A
    gc.collect()
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="EC'21 Sec 4.3 Two-Stage GPU Seed Horse-Racer.")
    parser.add_argument("--node-id", type=str, default="Node-06")
    parser.add_argument("--dim", type=int, default=156)
    parser.add_argument("--record", type=int, required=True, help="Live Hall of Fame record norm for --dim")
    parser.add_argument("--num-stage1", type=int, default=16, help="Seeds in Stage 1 (d=s1_d)")
    parser.add_argument("--num-stage2", type=int, default=4, help="Promoted seeds in Stage 2 (d=s2_d)")
    parser.add_argument("--s1-d", type=int, default=112, help="Stage 1 target sieving dimension (default: 112)")
    parser.add_argument("--s2-d", type=int, default=122, help="Stage 2 target sieving dimension (default: 122)")
    parser.add_argument("--s2-repeats", type=int, default=1, help="Top-level pump repeats at Stage 2 target_d")
    parser.add_argument("--seed-start", type=int, default=201)
    parser.add_argument("--explicit-seeds", type=str, default="", help="Optional comma-separated seed list overriding seed-start..seed-start+num-stage1")
    parser.add_argument("--next-dim", type=int, default=0, help="Optional fallback dimension after race completes without hit")
    parser.add_argument("--next-record", type=int, default=0, help="Record norm for --next-dim")
    parser.add_argument("--next-s1-d", type=int, default=110)
    parser.add_argument("--next-s2-d", type=int, default=120)
    parser.add_argument("--include-ckpt", type=Path, default=None, help="Existing .mat seed to include (e.g. seed=84)")
def execute_race_for_dim(
    node_id: str,
    dim: int,
    record_norm: int,
    seeds: List[int],
    s1_d: int,
    s2_d: int,
    num_stage2: int,
    s2_repeats: int,
    threads: int,
    work_dir: Path,
    gen_bin: str,
    include_ckpt: Optional[Path] = None,
    include_seed: int = 84,
) -> bool:
    race_dir = work_dir / f"race_dim{dim}"
    race_dir.mkdir(parents=True, exist_ok=True)
    race_json = work_dir / "race_results.json"

    print(f"[STAGE 0] Parallel LLL + BKZ-60 generation for {len(seeds)} seeds (dim={dim})...", flush=True)
    s0_tasks = [
        (dim, s, gen_bin, str(race_dir / f"s0_dim{dim}_seed{s}.mat"))
        for s in seeds
    ]
    with mp.Pool(processes=min(11, threads)) as pool:
        for s_done, m_path, dt_s in pool.imap_unordered(stage0_bkz60_worker, s0_tasks):
            print(f"  [STAGE 0] dim={dim} seed={s_done} BKZ-60 ready ({dt_s}s)", flush=True)

    stage1_results: List[Dict[str, Any]] = []
    if include_ckpt and include_ckpt.exists():
        s1_inc_out = race_dir / f"s1_dim{dim}_seed{include_seed}_d{s1_d}.mat"
        r_inc = run_gpu_workout_stage(
            node_id=node_id,
            stage_name=f"S1_d{s1_d}",
            dim=dim,
            seed=include_seed,
            record_norm=record_norm,
            in_mat=include_ckpt,
            out_mat=s1_inc_out,
            start_d=s1_d,
            target_d=s1_d,
            threads=threads,
            work_dir=work_dir,
            top_repeats=1,
            eval_target_d=s2_d,
        )
        stage1_results.append(r_inc)
        if r_inc["record_broken"]:
            return True

    for s in seeds:
        s0_mat = race_dir / f"s0_dim{dim}_seed{s}.mat"
        s1_mat = race_dir / f"s1_dim{dim}_seed{s}_d{s1_d}.mat"
        r1 = run_gpu_workout_stage(
            node_id=node_id,
            stage_name=f"S1_d{s1_d}",
            dim=dim,
            seed=s,
            record_norm=record_norm,
            in_mat=s0_mat,
            out_mat=s1_mat,
            start_d=76,
            target_d=s1_d,
            threads=threads,
            work_dir=work_dir,
            top_repeats=1,
            eval_target_d=s2_d,
        )
        stage1_results.append(r1)
        stage1_results.sort(key=lambda x: x["race_score_S"])
        atomic_write_json(race_json, {"dim": dim, "stage1": stage1_results, "stage2": []})
        if r1["record_broken"]:
            return True

    promoted = stage1_results[:num_stage2]
    print(
        f"\n[STAGE 2] Promoting Top {len(promoted)} seeds of dim={dim} to d={s2_d} (repeats={s2_repeats}): "
        f"{[(x['seed'], x['race_score_S'], x['best_exact_norm']) for x in promoted]}",
        flush=True,
    )

    stage2_results: List[Dict[str, Any]] = []
    for item in promoted:
        s = int(item["seed"])
        s1_mat = Path(item["checkpoint_mat"])
        s2_mat = work_dir / f"race_winner_dim{dim}_seed{s}_d{s2_d}.mat"
        r2 = run_gpu_workout_stage(
            node_id=node_id,
            stage_name=f"S2_d{s2_d}",
            dim=dim,
            seed=s,
            record_norm=record_norm,
            in_mat=s1_mat,
            out_mat=s2_mat,
            start_d=min(s2_d, s1_d + 2),
            target_d=s2_d,
            threads=threads,
            work_dir=work_dir,
            top_repeats=s2_repeats,
            eval_target_d=s2_d,
        )
        stage2_results.append(r2)
        stage2_results.sort(key=lambda x: x["race_score_S"])
        atomic_write_json(
            race_json,
            {
                "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "dim": dim,
                "stage1": stage1_results,
                "stage2": stage2_results,
                "top2_handoff_mats": [x["checkpoint_mat"] for x in stage2_results[:2]],
            },
        )
        if r2["record_broken"]:
            return True

    print(f"[HORSE_RACE_COMPLETE] dim={dim} Top-2 d={s2_d} bases ready!", flush=True)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="EC'21 Sec 4.3 Two-Stage GPU Seed Horse-Racer.")
    parser.add_argument("--node-id", type=str, default="Node-06")
    parser.add_argument("--dim", type=int, default=156)
    parser.add_argument("--record", type=int, required=True, help="Live Hall of Fame record norm for --dim")
    parser.add_argument("--num-stage1", type=int, default=16, help="Seeds in Stage 1 (d=s1_d)")
    parser.add_argument("--num-stage2", type=int, default=4, help="Promoted seeds in Stage 2 (d=s2_d)")
    parser.add_argument("--s1-d", type=int, default=112, help="Stage 1 target sieving dimension (default: 112)")
    parser.add_argument("--s2-d", type=int, default=122, help="Stage 2 target sieving dimension (default: 122)")
    parser.add_argument("--s2-repeats", type=int, default=1, help="Top-level pump repeats at Stage 2 target_d")
    parser.add_argument("--seed-start", type=int, default=201)
    parser.add_argument("--explicit-seeds", type=str, default="", help="Optional comma-separated seed list overriding seed-start..seed-start+num-stage1")
    parser.add_argument("--next-dim", type=int, default=0, help="Optional fallback dimension after race completes without hit")
    parser.add_argument("--next-record", type=int, default=0, help="Record norm for --next-dim")
    parser.add_argument("--next-s1-d", type=int, default=110)
    parser.add_argument("--next-s2-d", type=int, default=120)
    parser.add_argument("--include-ckpt", type=Path, default=None, help="Existing .mat seed to include (e.g. seed=84)")
    parser.add_argument("--include-seed", type=int, default=84)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--work-dir", type=Path, default=Path("/opt/svp_work"))
    parser.add_argument("--gen-bin", type=str, default="/opt/svp_stack/local/bin/svp_gen_ntl930")
    args = parser.parse_args()

    if args.explicit_seeds.strip():
        seeds = [int(x.strip()) for x in args.explicit_seeds.split(",") if x.strip()]
    else:
        seeds = list(range(args.seed_start, args.seed_start + args.num_stage1))

    won = execute_race_for_dim(
        node_id=args.node_id,
        dim=args.dim,
        record_norm=args.record,
        seeds=seeds,
        s1_d=args.s1_d,
        s2_d=args.s2_d,
        num_stage2=args.num_stage2,
        s2_repeats=args.s2_repeats,
        threads=args.threads,
        work_dir=args.work_dir,
        gen_bin=args.gen_bin,
        include_ckpt=args.include_ckpt,
        include_seed=args.include_seed,
    )
    if won:
        print(f"[CONQUERED] {args.node_id} broke world record on dim={args.dim}!", flush=True)

    if args.next_dim > 0 and args.next_record > 0:
        next_seeds = list(range(args.seed_start, args.seed_start + args.num_stage1))
        execute_race_for_dim(
            node_id=args.node_id,
            dim=args.next_dim,
            record_norm=args.next_record,
            seeds=next_seeds,
            s1_d=args.next_s1_d,
            s2_d=args.next_s2_d,
            num_stage2=args.num_stage2,
            s2_repeats=args.s2_repeats,
            threads=args.threads,
            work_dir=args.work_dir,
            gen_bin=args.gen_bin,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
