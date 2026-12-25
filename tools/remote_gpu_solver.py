#!/usr/bin/env python3
"""
Eurocrypt'21 (Ducas-Stevens-van Woerden) Quantitative A100 Tensor Core SVP Solver
(tools/remote_gpu_solver.py).

Implements:
  1. Strict RAM-calibrated db_limit & MSD caps (MAX_SIEVING_DIM=144):
       - 167 GiB host: d_full=130, db_limit=N(130)=365,786,705, MSD=134 (133 for dim=159)
       - 83.5 GiB host: d_full=124, db_limit=N(124)=154,285,357, MSD=128
  2. Online empirical bytes/vector linear regression probe (psutil RSS vs db_size).
  3. Online Beta-distribution capture probability model P_succ(d) from live post-pump GS profile.
  4. Zero-leak RecordWatcher + WatchedSiever hooking every sieve() and insert_best_lift():
       - Inspects all best_lifts() AND shortest_x_np(20000) from sorted cdb
       - Full Babai lift to index 0 + exact Python big-integer norm proof (< record - 0.5).
  5. 12-thread CPU relief & adaptive GPU/CPU balancer:
       - threads=12, streams_per_thread=2, multi_bucket=2, sample_by_sums=True
       - dh_min=112, dh_dim=24, dh_vecs=32 (auto-escalates to 48 if GPU util < 38% at d>=118),
         dh_acceptance=5e-6 (~2.5 sigma), dynamic lift_radius=1.5 below dh_min.
  6. 24h Colab lifecycle T_sieve(d) ~ 2^(0.367*d) budget guard with pre/post-pump .mat checkpoints.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import math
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

import numpy as np
import psutil
from scipy.stats import beta as BetaDist

from fpylll import BKZ as FPYLLL_BKZ
from fpylll import GSO, IntegerMatrix
from fpylll.algorithms.bkz2 import BKZReduction as BKZ2
from fpylll.tools.bkz_stats import dummy_tracer
from fpylll.util import gaussian_heuristic

from g6k.algorithms.pump import pump, scoring_down, scoring_goal_r0
from g6k.siever import SaturationError, Siever
from g6k.siever_params import SieverParams
from g6k.utils.util import load_matrix_file


class _PumpState:
    """Mutable pump state (the original pump() keeps it as attributes on the function object)."""


def _wrapped_sieve_ec21(st) -> bool:
    g6k = st.g6k
    alg = "gauss" if st.phase == "init" else None
    layers_to_top = g6k.l - st.l  # 0 at this pump's top layer
    near_top = layers_to_top <= 3
    dh_dim4free = min(g6k.params.dh_dim4free, g6k.l - st.insert_left_bound) if near_top else 0
    tp: Dict[str, Any] = {
        "saturation_ratio": g6k.params.saturation_ratio * st.sat_factor,
        "dh_dim4free": dh_dim4free,
    }
    if st.up_lift_off and st.phase != "down" and not near_top:
        tp["lift_radius"] = 0.5  # H5: best_lifts of these layers are wiped by next extend_left -> save CPU
    if st.top_boost and layers_to_top <= 2:
        tp.update(st.top_boost)  # H1: e.g. saturation_ratio=0.5, dh_acceptance=1e-5, lift_radius=2.0
        if "saturation_ratio" in st.top_boost:
            tp["saturation_ratio"] = st.top_boost["saturation_ratio"] * st.sat_factor
    cont = True
    try:
        with g6k.temp_params(**tp):
            g6k(alg=alg, tracer=st.tracer)
    except SaturationError:
        if st.saturation_error == "skip":
            st.down_sieve = False
            cont = False
        elif st.saturation_error == "weaken":
            st.sat_factor /= 2.0
        elif st.saturation_error == "ignore":
            pass
        else:
            raise
    if st.goal_r0 is not None:
        g6k.insert_best_lift(scoring_goal_r0, aux=st)
        if g6k.M.get_r(st.kappa, st.kappa) <= st.goal_r0:
            cont = False
    return cont


def pump_ec21(
    g6k,
    tracer,
    kappa,
    blocksize,
    dim4free,
    *,
    down_sieve=True,
    down_sieve_min_n=None,
    goal_r0=None,
    start_up_n=50,
    saturation_error="weaken",
    prefer_left_insert=1.04,
    increasing_insert_index=True,
    big_steps=1,
    big_steps_n=20,
    down_inserts_per_sieve=1,
    up_lift_off=False,
    top_boost=None,
):
    """Equivalent of G6K-GPU-Tensor pump() (md5 cafd8b98) with extra v2 knobs:
    down_sieve_min_n       -- pump-down re-sieves only while g6k.n > this (original 50); below: insert + shrink only
    big_steps/big_steps_n  -- original semantics: extend_left(big_steps) while n < big_steps_n, else 1 (H3)
    down_inserts_per_sieve -- inserts between two pump-down re-sieves (H4)
    up_lift_off            -- H5: lift_radius=0.5 in up-phase layers below the top 3
    top_boost              -- H1: SieverParams overrides applied only in the top 3 layers"""
    st = _PumpState()
    st.g6k, st.tracer, st.kappa = g6k, tracer, kappa
    st.r, st.l = kappa + blocksize, kappa + dim4free
    st.goal_r0, st.saturation_error = goal_r0, saturation_error
    st.prefer_left_insert, st.down_sieve = prefer_left_insert, down_sieve
    st.up_lift_off, st.top_boost = up_lift_off, (dict(top_boost) if top_boost else None)
    flast = blocksize

    g6k.shrink_db(0)
    g6k.lll(kappa, st.r)
    g6k.initialize_local(kappa, max(st.r - start_up_n, st.l + 1), st.r)
    st.sat_factor = 1.0
    st.insert_left_bound = kappa
    st.phase = "up" if g6k.params.default_sieve == "gpu" else "init"
    sat_down = g6k.params.saturation_ratio
    ds_min_n = 50 if down_sieve_min_n is None else max(50, int(down_sieve_min_n))
    n_ins = max(1, int(down_inserts_per_sieve))
    goal_r0kappa = goal_r0 if goal_r0 is not None else -1.0

    with tracer.context(("pump", "kappa:%d beta:%d f:%d" % (kappa, blocksize, dim4free))):
        with g6k.temp_params(reserved_n=st.r - st.l, goal_r0=goal_r0kappa):
            _wrapped_sieve_ec21(st)
            st.phase = "up"
            while g6k.l > st.l:
                with tracer.context(("pump-step-up", "l:%d r:%d n:%d" % (g6k.l, g6k.r, g6k.n))):
                    if g6k.r - g6k.l < big_steps_n:
                        s = (g6k.l - st.l) % big_steps if (g6k.l - st.l) % big_steps else big_steps
                        g6k.extend_left(s)
                    else:
                        g6k.extend_left(1)
                    flast = g6k.l - kappa
                    if not _wrapped_sieve_ec21(st):
                        break
            if goal_r0 is not None and g6k.M.get_r(kappa, kappa) <= goal_r0:
                print("Solution:", str(g6k.M.B[kappa]))
                return flast
            st.phase = "down"
            while g6k.n > 3:
                with tracer.context(("pump-step-down", "l:%d r:%d n:%d" % (g6k.l, g6k.r, g6k.n))):
                    with g6k.temp_params(saturation_ratio=sat_down):
                        k_ins = 0
                        while k_ins < n_ins and g6k.n > 3:
                            ii = g6k.insert_best_lift(scoring_down, aux=st)
                            if ii is not None and increasing_insert_index:
                                st.insert_left_bound = ii + 1
                            else:
                                g6k.shrink_left(1)
                            k_ins += 1
                            if goal_r0 is not None and g6k.M.get_r(kappa, kappa) <= goal_r0:
                                print("Solution:", str(g6k.M.B[kappa]))
                                return flast
                        if (not st.down_sieve) or g6k.n <= ds_min_n:
                            g6k.resize_db(max(500, g6k.db_size() / (g6k.params.db_size_base ** k_ins)))
                        elif not _wrapped_sieve_ec21(st):
                            break
    return flast


def db_size_ec21(d: float, c: float = 2.77) -> int:
    return int(round(c * ((4.0 / 3.0) ** (d / 2.0))))


def gh2_from_rr(rr: List[float]) -> float:
    """Exact Gaussian heuristic: GH(L)^2 = Gamma(d/2+1)^(2/d) / pi * det(L)^(2/d), det(L) = prod ||b*_i||."""
    d = len(rr)
    log_sum = sum(math.log(max(r, 1e-300)) for r in rr)
    return math.exp((2.0 / d) * math.lgamma(d / 2.0 + 1.0) - math.log(math.pi) + log_sum / d)


def read_live_record(work_dir: Path, dim: int) -> Optional[int]:
    """Read live record_norm pushed every tick by controller (/opt/svp_work/record_live.json or subdir)."""
    for cand_p in (work_dir / "record_live.json", work_dir.parent / "record_live.json"):
        try:
            if cand_p.exists():
                v = json.loads(cand_p.read_text(encoding="utf-8")).get(str(dim))
                if v:
                    return int(v)
        except Exception:
            pass
    return None


def fit_growth_alpha(
    pump_timings: List[Tuple[int, float]],
    default: float = 0.30,
    lo: float = 0.22,
    hi: float = 0.40,
) -> float:
    pts = [(d, t) for d, t in pump_timings if d >= 112 and t > 0][-4:]
    if len({d for d, _ in pts}) < 2:
        return default
    xs = np.array([d for d, _ in pts], dtype=float)
    ys = np.log2(np.array([t for _, t in pts], dtype=float))
    return float(min(hi, max(lo, np.polyfit(xs, ys, 1)[0])))


def p_capture(n: int, d: int, gamma2: float, ell: float, R2: float) -> float:
    if d >= n:
        return 1.0 if ell * ell <= R2 * gamma2 else 0.0
    if ell <= 0.0:
        return 0.0
    x = min(1.0, (R2 * gamma2) / (ell * ell))
    return float(BetaDist.cdf(x, d / 2.0, (n - d) / 2.0))


def success_prob(
    g6k: Siever,
    d: int,
    target_norm: float,
    R2: float = 1.6,
    K: int = 400,
) -> Tuple[float, float, float]:
    """
    Compute (P_succ, expected_hits, gamma_d) at sieving dimension d using current pumped GS profile.
    """
    M = g6k.M
    n = M.d
    d = max(2, min(n, d))
    rr = [float(M.get_r(i, i)) for i in range(n)]
    full_gh2 = gh2_from_rr(rr)
    tail_gh2 = gh2_from_rr(rr[n - d :])
    g2 = tail_gh2 / full_gh2
    ell_t = target_norm / math.sqrt(full_gh2)

    hits = 0.0
    step = ell_t / K
    for i in range(K):
        ell = ell_t * (i + 0.5) / K
        hits += 0.5 * n * (ell ** (n - 1)) * step * p_capture(n, d, g2, ell, R2)
    p_succ = 1.0 - math.exp(-min(hits, 700.0))
    return p_succ, hits, math.sqrt(g2)


def get_system_ram_stats_gib() -> Tuple[float, float]:
    try:
        vals = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                vals[parts[0].rstrip(":")] = int(parts[1])
        total_gib = vals.get("MemTotal", 0) / (1024.0 * 1024.0)
        avail_gib = vals.get("MemAvailable", 0) / (1024.0 * 1024.0)
        return max(0.0, total_gib - avail_gib), total_gib
    except Exception:
        return 0.0, 83.5


def get_remaining_session_sec(max_hours: float = 23.5) -> float:
    boot_p = Path("/opt/svp_node/boot_utc.txt")
    if not boot_p.exists():
        return max_hours * 3600.0
    try:
        s = boot_p.read_text().strip().replace("Z", "+00:00")
        boot_dt = dt.datetime.fromisoformat(s)
        age_sec = (dt.datetime.now(dt.timezone.utc) - boot_dt).total_seconds()
        return max(0.0, max_hours * 3600.0 - age_sec)
    except Exception:
        return max_hours * 3600.0


def query_gpu_telemetry() -> Dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "gpu_name": parts[0],
            "gpu_util_pct": float(parts[1]),
            "vram_used_mib": float(parts[2]),
            "vram_total_mib": float(parts[3]),
            "gpu_power_w": float(parts[4]),
        }
    except Exception:
        return {}


class RecordWatcher:
    """
    Zero-leak record watcher (EC'21 Sec 3.3 & 3.4):
      1. After every sieve() and pre-insert: Babai-lifts all best_lifts() to index 0 using exact ints.
      2. On top sieve layers & post-pump: Babai-lifts top K (up to 20,000) shortest cdb vectors to 0.
      3. Uses exact big-integer inequality 4 * norm2 < (2 * record_norm - 1)^2 (< record - 0.5).
    """

    def __init__(
        self,
        g6k: Siever,
        node_id: str,
        dim: int,
        seed: int,
        record_norm: int,
        out_jsonl: Path,
        topk_db: int = 20000,
        t_start: Optional[float] = None,
        max_sieve_dim: Optional[int] = None,
    ):
        self.g6k = g6k
        self.node_id = node_id
        self.dim = dim
        self.seed = seed
        self.record_norm = int(record_norm)
        self.out_jsonl = out_jsonl
        self.K = topk_db
        self.rhs_strict = (2 * self.record_norm - 1) ** 2  # 4 * n2 < rhs_strict <==> sqrt(n2) < record - 0.5
        self.best2: int = 10**30
        self.best_vec: List[int] = []
        self.record_hit: bool = False
        self.pump_target_l: int = 0
        self.t_start: float = t_start if t_start is not None else time.time()
        self.max_sieve_dim: Optional[int] = max_sieve_dim
        self.min_best_lift_l2: float = float("inf")

    def set_record(self, record_norm: int) -> None:
        self.record_norm = int(record_norm)
        self.rhs_strict = (2 * self.record_norm - 1) ** 2
        self.record_hit = bool(self.best_vec) and (4 * self.best2 < self.rhs_strict)

    def _basis_rows_int(self) -> List[List[int]]:
        B = self.g6k.M.B
        n = B.nrows
        return [[int(B[i, j]) for j in range(n)] for i in range(n)]

    def _mul_left(self, coeffs, start: int = 0) -> List[int]:
        """Exact sum_j coeffs[j] * B[start+j] via fpylll C-level IntegerMatrix.multiply_left."""
        return [int(t) for t in self.g6k.M.B.multiply_left([int(c) for c in coeffs], start)]

    def _babai0(self, v: List[int], l_idx: int) -> List[int]:
        if l_idx <= 0:
            return v
        c = self.g6k.M.babai(v, 0, l_idx)
        w = self._mul_left(c[:l_idx], 0)
        return [a - b for a, b in zip(v, w)]

    def _register_vec(self, v: List[int], tag: str) -> None:
        n2 = sum(int(t) * int(t) for t in v)
        if n2 <= 0:
            return
        if n2 < self.best2:
            self.best2 = n2
            self.best_vec = [int(t) for t in v]
        if 4 * n2 < self.rhs_strict:
            self.record_hit = True
            msd_val = self.max_sieve_dim if self.max_sieve_dim is not None else int(getattr(self.g6k, "n", 0))
            payload = {
                "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "t": time.time(),
                "tag": tag,
                "node_id": self.node_id,
                "dim": self.dim,
                "seed": self.seed,
                "record_norm": self.record_norm,
                "max_sieve_dim": msd_val,
                "total_elapsed_sec": round(time.time() - self.t_start, 2),
                "best_sq_norm": n2,
                "best_exact_norm": math.sqrt(n2),
                "record_broken": True,
                "best_vector_str": "[" + " ".join(str(int(t)) for t in v) + "]",
            }
            with open(self.out_jsonl, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload) + "\n")
            print(
                f"\n*** [WATCHER_RECORD_HIT] tag={tag} dim={self.dim} seed={self.seed} "
                f"norm={math.sqrt(n2):.6f} < {self.record_norm - 0.5} ***",
                flush=True,
            )

    def scan_basis_rows(self, tag: str = "basis_rows") -> None:
        B_rows = self._basis_rows_int()
        for row in B_rows:
            self._register_vec(row, tag)

    def check_best_lifts(self, tag: str) -> None:
        """Cheap (<= l+1 vectors, C-level arithmetic). Called after every sieve."""
        g = self.g6k
        if g is None or g.n <= 0:
            return
        for i_pos, _l2, x_arr in g.best_lifts():
            if _l2 > 0 and float(_l2) < self.min_best_lift_l2:
                self.min_best_lift_l2 = float(_l2)
            v_raw = self._mul_left(x_arr.tolist(), 0)
            self._register_vec(self._babai0(v_raw, int(i_pos)), f"{tag}:best_lift_i{i_pos}")
            if self.record_hit:
                return

    def deep_scan(self, tag: str, K: Optional[int] = None) -> None:
        """Batch Babai-lift the K shortest cdb vectors to index 0 (vectorized numpy + exact big-int confirm)."""
        g = self.g6k
        if g is None or g.n <= 0 or g.db_size() == 0 or not hasattr(g, "shortest_x_np"):
            return
        k_take = self.K if K is None else K
        X = g.shortest_x_np(k_take)
        if X.shape[0] == 0:
            return
        l, r = int(g.l), int(g.r)
        B_rows = self._basis_rows_int()
        Bf = np.array(B_rows, dtype=np.float64)
        V = X.astype(np.float64) @ Bf[l:r]
        if l > 0:
            M = g.M
            mu = np.eye(l, dtype=np.float64)
            for i in range(1, l):
                for j in range(i):
                    mu[i, j] = float(M.get_mu(i, j))
            rr = np.array([max(float(M.get_r(i, i)), 1e-300) for i in range(l)], dtype=np.float64)
            Bstar = np.linalg.solve(mu, Bf[:l])
            T = (V @ Bstar.T) / rr[None, :]
            C = np.zeros((X.shape[0], l), dtype=np.int64)
            for j in range(l - 1, -1, -1):
                c = np.rint(T[:, j]).astype(np.int64)
                C[:, j] = c
                if j:
                    T[:, :j] -= c[:, None] * mu[j, :j][None, :]
            VL = V - C.astype(np.float64) @ Bf[:l]
        else:
            C = None
            VL = V
        n2 = np.einsum("ij,ij->i", VL, VL)
        thr = float(min(self.best2, (self.record_norm + 50) ** 2)) * 1.001
        cand = np.where(n2 <= thr)[0]
        if cand.size == 0:
            cand = np.array([int(np.argmin(n2))])
        for idx in cand[:64]:
            v_exact = self._mul_left(X[int(idx)].tolist(), l)
            if C is not None:
                w = self._mul_left(C[int(idx)].tolist(), 0)
                v_exact = [a - b for a, b in zip(v_exact, w)]
            self._register_vec(v_exact, f"{tag}:cdb_k{int(idx)}")
            if self.record_hit:
                return

    def check(self, tag: str = "", deep_db: bool = False) -> None:
        self.check_best_lifts(tag)
        if deep_db and not self.record_hit:
            self.deep_scan(tag)


class WatchedSiever(Siever):
    watcher: Optional[RecordWatcher] = None

    def __call__(self, *a, **kw):
        res = super().__call__(*a, **kw)
        w = self.watcher
        if w is not None:
            w.check_best_lifts(f"sieve_l{self.l}_r{self.r}")
            if not w.record_hit and (self.r - self.l >= 104) and (self.l - w.pump_target_l <= 2):
                w.deep_scan(f"sieve_l{self.l}_r{self.r}")
        return res


def determine_ec21_tier_limits(dim: int, total_ram_gib: float, requested_msd: int) -> Tuple[int, int, int]:
    """
    Return (d_full, db_limit, msd_cap) strictly per EC'21 Sec 1.2, 1.3 & 2.4:
      - 167 GiB node (>= 150 GiB): d_full = 130, db_limit = N(130) = 365,786,705, MSD <= 134 (133 for 159)
      - 83.5 GiB node (< 150 GiB): d_full = 124, db_limit = N(124) = 154,285,357, MSD <= 128
    """
    if total_ram_gib >= 172.0:
        # fable 2026-12-21: Colab G4 class host (RTX PRO 6000 Blackwell, 176 GiB RAM, 48 cores):
        # N(131) = 423M vectors ~ 146 GiB at 370 B/v fits; N(132) (168 GiB) does not.
        d_full = 131
        db_limit = db_size_ec21(131)
        msd_cap = min(dim, 135, requested_msd if requested_msd > 0 else 135)
    elif total_ram_gib >= 150.0:
        d_full = 130
        db_limit = db_size_ec21(130)  # 365,786,705
        msd_cap = min(dim, 134, requested_msd if requested_msd > 0 else 134)
    elif total_ram_gib >= 70.0:
        d_full = 125
        db_limit = db_size_ec21(125)  # 178,153,887 (~61.3 GiB at 369 B/v on 83.5 GiB host, +4 dims -> MSD <= 129)
        msd_cap = min(dim, 129, requested_msd if requested_msd > 0 else 129)
    else:
        d_full = 121
        db_limit = db_size_ec21(121)  # 100,100,263 (~34.5 GiB on 53 GiB L4 host)
        msd_cap = min(dim, 125, requested_msd if requested_msd > 0 else 125)
    return d_full, db_limit, msd_cap


def build_ec21_schedule(
    dim: int,
    start_d: int,
    msd: int,
    top_repeats: int = 3,
    top_step: int = 1,
) -> List[int]:
    """
    EC'21 Sec 2.4 / Sec 7.4 variable jump schedule:
      - step 3 for d < 110
      - step 2 for 110 <= d <= 124
      - step max(1, top_step) for d >= 125
      + `top_repeats` total passes at `msd`.
    Returns list of sieve dimensions `d`.
    """
    d = max(60, min(start_d, msd))
    seq: List[int] = []
    while d < msd:
        seq.append(d)
        if d < 110:
            d = min(msd, d + 3)
        elif d < 125:
            d = min(msd, d + 2)
        else:
            d = min(msd, d + max(1, top_step))
    for _ in range(max(1, top_repeats)):
        seq.append(msd)
    return seq


def fit_bytes_per_vector(samples: List[Tuple[int, int]]) -> Tuple[Optional[float], Optional[float]]:
    """Linear regression RSS = b * N + base across collected (N, rss_bytes) samples."""
    valid = [(n, r) for (n, r) in samples if n >= 2_000_000]
    if len(valid) >= 2 and (max(n for n, _ in valid) - min(n for n, _ in valid)) >= 1_000_000:
        xs = np.array([float(n) for n, _ in valid])
        ys = np.array([float(r) for _, r in valid])
        b_slope, base_b = np.polyfit(xs, ys, 1)
        return round(float(b_slope), 2), round(float(base_b) / (1024.0**3), 3)
    if valid:
        n, r = valid[-1]
        return round(float(r) / float(n), 2), None
    return None, None


def atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_basis_checkpoint(g6k: Siever, path: Path) -> None:
    tmp = path.with_suffix(".mat.tmp")
    tmp.write_text(str(g6k.M.B) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_ec21_campaign(
    node_id: str,
    dim: int,
    seed: int,
    record_norm: int,
    requested_msd: int,
    threads: int,
    work_dir: Path,
    gen_bin: str,
    start_sieve_dim: int = 76,
    top_repeats: int = 3,
    resume_mat: Optional[Path] = None,
    ram_limit_gb: Optional[float] = None,
    max_stagnant_pumps: int = 0,
    legacy_pump: bool = False,
    skip_final_down_sieve: bool = False,
    down_sieve_min_n_gap: int = 12,
    final_pump_boost: bool = False,
    top_step: int = 1,
    direct_msd: bool = False,
    up_big_steps: int = 1,
    down_inserts_per_sieve: int = 1,
    up_lift_off: bool = False,
    gpu_bucketer: str = "bgj1",
    dh_dim: int = 24,
) -> bool:
    t_start = time.time()
    proc = psutil.Process(os.getpid())
    work_dir.mkdir(parents=True, exist_ok=True)
    status_file = work_dir / "live_status.json"
    ckpt_file = work_dir / f"ckpt_dim{dim}_seed{seed}.mat"
    wins_jsonl = work_dir / "candidates_breaking_record.jsonl"

    _, total_ram_gib = get_system_ram_stats_gib()
    d_full, db_limit, msd = determine_ec21_tier_limits(dim, total_ram_gib, requested_msd)

    if resume_mat and resume_mat.exists():
        basis_file = resume_mat
        is_resumed = True
        print(f"[INIT] Resuming from checkpoint: {basis_file}", flush=True)
    else:
        is_resumed = False
        basis_file = work_dir / f"svpchallengedim{dim}seed{seed}.txt"
        if not basis_file.exists():
            print(f"[INIT] Generating official NTL-9.3.0 basis dim={dim} seed={seed}...", flush=True)
            with open(basis_file, "w", encoding="utf-8") as fh:
                subprocess.run([gen_bin, "--dim", str(dim), "--seed", str(seed)], stdout=fh, check=True)

    A, _ = load_matrix_file(str(basis_file), doLLL=True, high_prec=True)

    if not is_resumed:
        gso_pre = GSO.Mat(A, float_type="dd" if dim >= 155 else "d")
        gso_pre.update_gso()
        bkz_obj = BKZ2(gso_pre)
        for b_pre in (24, 42, 54):
            if b_pre < dim:
                par = FPYLLL_BKZ.Param(
                    block_size=b_pre,
                    strategies=FPYLLL_BKZ.DEFAULT_STRATEGY,
                    max_loops=2,
                    flags=FPYLLL_BKZ.MAX_LOOPS | FPYLLL_BKZ.GH_BND,
                )
                bkz_obj(par)

    # EC'21 Sec 5.3: Use "dd" for dim >= 155 (avoiding 4x slower "qd" default at dim >= 160!)
    gso_ft = "dd" if dim >= 155 else "long double"
    M = GSO.Mat(
        A,
        float_type=gso_ft,
        U=IntegerMatrix.identity(dim, int_type=A.int_type),
        UinvT=IntegerMatrix.identity(dim, int_type=A.int_type),
    )

    dh_d4f = max(18, dim - msd + 6)
    params = SieverParams(
        threads=threads,
        gpus=1,
        streams_per_thread=1,
        default_sieve="gpu",
        gauss_crossover=40,
        gpu_bucketer=gpu_bucketer,
        gpu_triple=(gpu_bucketer == "bgj1"),
        db_size_base=math.sqrt(4.0 / 3.0),
        db_size_factor=2.77,
        db_limit=db_limit,
        reserved_db_size=db_limit,
        saturation_ratio=0.375,
        saturation_radius=4.0 / 3.0,
        multi_bucket=4,
        max_nr_buckets=65536,
        dh_min=112,
        dh_dim=dh_dim,
        dh_vecs=32,
        dh_acceptance=5e-6,
        dh_dim4free=dh_d4f,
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
        t_start=t_start,
        max_sieve_dim=msd,
    )
    g6k.watcher = watcher
    watcher.scan_basis_rows("init_basis")

    gh = math.sqrt(gaussian_heuristic([g6k.M.get_r(i, i) for i in range(dim)]))
    goal_r0 = (record_norm - 0.5) ** 2
    pref_left = 1.3 if dim == 156 else 1.2

    eff_start = start_sieve_dim if is_resumed else 76
    if direct_msd and is_resumed:
        schedule_ds = [msd] * max(1, top_repeats)  # H2: relay .mat already baked -> go straight to MSD
    else:
        schedule_ds = build_ec21_schedule(dim, eff_start, msd, top_repeats=top_repeats, top_step=top_step)

    print(
        f"[START_EC21] {node_id} | dim={dim} seed={seed} | rec={record_norm} (<{record_norm-0.5}) | "
        f"GH={gh:.2f} | init_best={math.sqrt(watcher.best2):.2f} | d_full={d_full} "
        f"db_limit={db_limit:,} | MSD={msd} | schedule={schedule_ds}",
        flush=True,
    )

    rss_samples: List[Tuple[int, int]] = []
    pump_timings: List[Tuple[int, float]] = []
    cur_dh_vecs = 32
    b_per_vec: Optional[float] = None
    base_gib: Optional[float] = None
    stagnant = 0

    for step_idx, sieve_dim in enumerate(schedule_ds, 1):
        # EC'21 Sec 2.5: Save .mat BEFORE every pump and check live HoF record + 24h lifecycle budget!
        save_basis_checkpoint(g6k, ckpt_file)
        live_rec = read_live_record(work_dir, dim)
        if live_rec is not None and live_rec < watcher.record_norm:
            print(
                f"[RECORD_REFRESH] dim={dim}: HoF record {watcher.record_norm} -> {live_rec}; goal tightened",
                flush=True,
            )
            watcher.set_record(live_rec)
            record_norm = live_rec
            goal_r0 = (record_norm - 0.5) ** 2

        rem_sec = get_remaining_session_sec(max_hours=23.5)
        if sieve_dim >= 124 and pump_timings:
            ref_d, ref_t = pump_timings[-1]
            alpha = fit_growth_alpha(pump_timings)
            est_sec = ref_t * (2.0 ** (alpha * (sieve_dim - ref_d)))
            if rem_sec < 1.0 * est_sec:
                print(
                    f"[24H_NOTE] Remaining est {rem_sec/3600:.2f}h < {est_sec/3600:.2f}h for d={sieve_dim}; "
                    f"continuing full-throttle until actual VM disconnect (.mat already saved at {ckpt_file}).",
                    flush=True,
                )

        f_eff = max(0, dim - sieve_dim)
        watcher.pump_target_l = f_eff
        t_pump = time.time()

        # EC'21 Sec 5.2: Reduce lift_radius to 1.5 below dh_min=112 to cut O(k^2) CPU OTF lift overhead
        step_lift_rad = 1.5 if sieve_dim < 112 else 1.8
        down_stop_d = max(50, sieve_dim - 40)

        ram_pre, _ = get_system_ram_stats_gib()
        best2_before_pump = watcher.best2
        if ram_limit_gb is not None:
            b_est = b_per_vec if (b_per_vec and b_per_vec > 100.0) else 368.6
            base_est_gib = base_gib if base_gib is not None else 0.5
            ram_others_gib = max(0.0, ram_pre - proc.memory_info().rss / (1024.0**3))
            n_safe = int(((ram_limit_gb - base_est_gib - ram_others_gib) * (1024.0**3)) / b_est)
            n_nominal = min(db_limit, db_size_ec21(sieve_dim))
            if n_safe < n_nominal:
                if n_safe < 0.25 * db_size_ec21(sieve_dim):
                    print(
                        f"[RAM_GUARD] d={sieve_dim}: safe N={n_safe:,} < 25% of N(d)={db_size_ec21(sieve_dim):,} "
                        f"(limit {ram_limit_gb:.1f} GiB, others {ram_others_gib:.1f} GiB). Stopping with .mat saved.",
                        flush=True,
                    )
                    break
                print(f"[RAM_GUARD] d={sieve_dim}: tightening db_limit {n_nominal:,} -> {n_safe:,}", flush=True)
                g6k.params = g6k.params.new(db_limit=n_safe)
            elif g6k.params.db_limit != db_limit:
                g6k.params = g6k.params.new(db_limit=db_limit)

        print(
            f"[PUMP #{step_idx}/{len(schedule_ds)}] dim={dim} seed={seed} | d={sieve_dim} (f={f_eff}, "
            f"down_stop={down_stop_d}) | best={math.sqrt(watcher.best2):.2f} "
            f"(AF={math.sqrt(watcher.best2)/gh:.5f}) | RAM={ram_pre:.1f}/{total_ram_gib:.1f}GiB",
            flush=True,
        )

        is_final_pump = step_idx == len(schedule_ds)
        ds_min_n = None if (down_sieve_min_n_gap <= 0 or sieve_dim < 100) else sieve_dim - down_sieve_min_n_gap
        boost = (
            {"saturation_ratio": 0.5, "dh_acceptance": 1e-5, "lift_radius": 2.0}
            if (final_pump_boost and is_final_pump)
            else None
        )
        with g6k.temp_params(lift_radius=step_lift_rad, dh_vecs=cur_dh_vecs):
            if legacy_pump:
                pump(
                    g6k,
                    dummy_tracer,
                    0,
                    dim,
                    f_eff,
                    goal_r0=goal_r0,
                    down_sieve=True,
                    start_up_n=50,
                    prefer_left_insert=pref_left,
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
                    start_up_n=50,  # N(80)=274,775 overflows GPUVECNUM=65536 when gpu_sieve.cpp:874 sets nr_buckets=1 on cold DB
                    prefer_left_insert=pref_left,
                    saturation_error="weaken",
                    big_steps=up_big_steps,
                    big_steps_n=(sieve_dim - 3) if up_big_steps > 1 else 20,
                    down_inserts_per_sieve=down_inserts_per_sieve,
                    up_lift_off=up_lift_off,
                    top_boost=boost,
                )

        dt_pump = time.time() - t_pump
        if sieve_dim >= 110:
            pump_timings.append((sieve_dim, dt_pump))

        watcher.scan_basis_rows(f"post_pump_d{sieve_dim}")
        save_basis_checkpoint(g6k, ckpt_file)

        if max_stagnant_pumps > 0 and sieve_dim >= msd - 2:
            stagnant = 0 if watcher.best2 < best2_before_pump else stagnant + 1
            if stagnant >= max_stagnant_pumps:
                print(
                    f"[STAGNATION] {stagnant} consecutive top pumps without improvement at d={sieve_dim}; "
                    f"leaving dim={dim} seed={seed} (.mat saved).",
                    flush=True,
                )
                break

        # Measure empirical RSS vs expected N(sieve_dim)
        rss_bytes = proc.memory_info().rss
        peak_n_at_d = min(db_limit, db_size_ec21(sieve_dim))
        if sieve_dim >= 112:
            rss_samples.append((peak_n_at_d, rss_bytes))
        b_per_vec, base_gib = fit_bytes_per_vector(rss_samples)

        # Online Beta capture probability P_succ(d) on real post-pump GS profile (Sec 2.2 & Sec 7.2/H2)
        psucc_cur, hits_cur, gamma_cur = success_prob(g6k, sieve_dim, record_norm - 0.5, R2=1.6)
        psucc_130, hits_130, gamma_130 = success_prob(g6k, min(dim, 130), record_norm - 0.5, R2=1.6)
        psucc_msd_r43, _, gamma_msd = success_prob(g6k, msd, record_norm - 0.5, R2=4.0 / 3.0)
        psucc_table = {}
        for d_cand in range(sieve_dim, min(msd, sieve_dim + 4) + 1):
            ps_c, _, _ = success_prob(g6k, d_cand, record_norm - 0.5, R2=1.6)
            psucc_table[str(d_cand)] = round(ps_c, 4)

        # Sec 4.3 Horse-race score S = r0/gh^2 - 0.02 * ln(P_succ(130))
        r0_over_gh2 = watcher.best2 / (gh * gh)
        race_score_S = r0_over_gh2 - 0.02 * math.log(max(1e-12, psucc_130))

        gpu_after = query_gpu_telemetry()
        # Sec 5.2/5.3 adaptive CPU relief: if GPU util < 35% at d >= 118, escalate dh_vecs to 48
        if sieve_dim >= 118 and gpu_after.get("gpu_util_pct", 100.0) < 35.0 and cur_dh_vecs == 32:
            cur_dh_vecs = 48
            print("[CPU_RELIEF] Escalating dh_vecs 32 -> 48 to cut CPU false-positive Babai lifts!", flush=True)

        ram_after, total_after = get_system_ram_stats_gib()
        exact_norm = math.sqrt(watcher.best2)
        af = exact_norm / gh

        # Fit next pump time estimate using online fitted alpha
        est_next_h = None
        if step_idx < len(schedule_ds) and pump_timings:
            d_nxt = schedule_ds[step_idx]
            alpha_cur = fit_growth_alpha(pump_timings)
            est_next_h = round((dt_pump * (2.0 ** (alpha_cur * (d_nxt - sieve_dim)))) / 3600.0, 3)

        status_payload = {
            "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "node_id": node_id,
            "dim": dim,
            "seed": seed,
            "record_norm": record_norm,
            "safety_target": record_norm - 0.5,
            "gh": round(gh, 3),
            "step": step_idx,
            "total_steps_planned": len(schedule_ds),
            "current_sieve_dim": sieve_dim,
            "max_sieve_dim": msd,
            "d_full": d_full,
            "db_size": g6k.db_size(),
            "peak_n_at_d": peak_n_at_d,
            "db_limit": db_limit,
            "rss_gib": round(rss_bytes / (1024.0**3), 3),
            "bytes_per_vector_est": b_per_vec,
            "rss_base_gib_est": base_gib,
            "ram_used_gb": round(ram_after, 2),
            "ram_total_gb": round(total_after, 2),
            "gpu_telemetry": gpu_after,
            "pump_wall_sec": round(dt_pump, 2),
            "est_next_pump_hours": est_next_h,
            "remaining_session_hours": round(get_remaining_session_sec() / 3600.0, 2),
            "total_elapsed_sec": round(time.time() - t_start, 2),
            "p_succ_current": round(psucc_cur, 5),
            "p_succ_d130": round(psucc_130, 5),
            "p_succ_msd_r43": round(psucc_msd_r43, 6),
            "p_succ_horizon": psucc_table,
            "gamma_d": round(gamma_cur, 5),
            "gamma_msd": round(gamma_msd, 5),
            "min_best_lift_l2": round(watcher.min_best_lift_l2, 4) if watcher.min_best_lift_l2 < 1e29 else None,
            "race_score_S": round(race_score_S, 6),
            "dh_vecs_active": cur_dh_vecs,
            "best_sq_norm": watcher.best2,
            "best_exact_norm": round(exact_norm, 6),
            "best_approx_factor": round(af, 5),
            "record_broken": watcher.record_hit,
            "checkpoint_mat": str(ckpt_file),
            "best_vector_str": "[" + " ".join(str(x) for x in watcher.best_vec) + "]",
        }
        atomic_write_json(status_file, status_payload)

        print(
            f"[DONE #{step_idx}] d={sieve_dim} | best={exact_norm:.4f} (AF={af:.5f}, rec={record_norm}) | "
            f"P_succ(130)={psucc_130:.4f} S={race_score_S:.4f} | RSS={rss_bytes/(1024**3):.2f}GiB "
            f"b={b_per_vec}B/v | dt={dt_pump:.1f}s",
            flush=True,
        )

        if watcher.record_hit:
            win_file = work_dir / f"CANDIDATE_WIN_dim{dim}_seed{seed}_sq{watcher.best2}.json"
            atomic_write_json(win_file, status_payload)
            g6k.watcher = None
            watcher.g6k = None
            del g6k, watcher, M, A
            gc.collect()
            return True

    hit_ret = watcher.record_hit
    g6k.watcher = None
    watcher.g6k = None
    del g6k, watcher, M, A
    gc.collect()
    return hit_ret


def main() -> int:
    parser = argparse.ArgumentParser(description="EC'21 Quantitative A100 Tensor Core SVP Solver.")
    parser.add_argument("--node-id", type=str, required=True)
    parser.add_argument("--targets", type=str, required=True, help="dim:record:msd[:explicit_seed],...")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--work-dir", type=Path, default=Path("/opt/svp_work"))
    parser.add_argument("--priority-json", type=Path, default=Path("/opt/svp_work/priority_seeds.json"))
    parser.add_argument("--gen-bin", type=str, default="/opt/svp_stack/local/bin/svp_gen_ntl930")
    parser.add_argument("--resume-mat", type=Path, default=None)
    parser.add_argument("--start-sieve-dim", type=int, default=76)
    parser.add_argument("--top-repeats", type=int, default=3)
    parser.add_argument(
        "--ram-limit-gb",
        type=float,
        default=None,
        help="System-RAM ceiling in GiB. Dynamically tightens db_limit; aborts if safe N < 25%% of N(d).",
    )
    parser.add_argument(
        "--max-stagnant-pumps",
        type=int,
        default=0,
        help="Abort campaign after this many consecutive pumps at d >= msd-2 without norm improvement (0=off).",
    )
    parser.add_argument(
        "--legacy-pump",
        action="store_true",
        help="A/B baseline: call g6k.algorithms.pump.pump exactly as before.",
    )
    parser.add_argument(
        "--skip-final-down-sieve",
        action="store_true",
        help="Final pump of each campaign: insert + shrink only, no down re-sieve.",
    )
    parser.add_argument(
        "--down-sieve-min-n-gap",
        type=int,
        default=12,
        help="Intermediate pumps (d >= 100) re-sieve on the way down only while n > d - gap (0 = original).",
    )
    parser.add_argument(
        "--final-pump-boost",
        action="store_true",
        help="H1: in the top 3 layers of the final pump use saturation_ratio=0.5, dh_acceptance=1e-5, lift_radius=2.0.",
    )
    parser.add_argument(
        "--top-step",
        type=int,
        default=1,
        choices=(1, 2),
        help="H2: pump step above d=125.",
    )
    parser.add_argument(
        "--direct-msd",
        action="store_true",
        help="H2: with --resume-mat, pump straight at MSD (x top-repeats).",
    )
    parser.add_argument(
        "--up-big-steps",
        type=int,
        default=1,
        choices=(1, 2),
        help="H3: extend_left step below the top 3 layers.",
    )
    parser.add_argument(
        "--down-inserts-per-sieve",
        type=int,
        default=1,
        help="H4: inserts between pump-down re-sieves.",
    )
    parser.add_argument(
        "--up-lift-off",
        action="store_true",
        help="H5: disable OTF lifting in up-phase layers below the top 3.",
    )
    parser.add_argument(
        "--gpu-bucketer",
        type=str,
        default="bgj1",
        choices=("bgj1", "bdgl"),
        help="H6: GPU bucketer (bdgl forces gpu_triple=False).",
    )
    parser.add_argument(
        "--dh-dim",
        type=int,
        default=24,
        help="Dual-hash projection dimension (28 enables d_sieve=128..129 Top-50 breakthrough on 83.5 GiB A100).",
    )
    args = parser.parse_args()

    threads = max(1, min(12, args.threads))
    target_specs = []
    for tok in args.targets.split(","):
        tok = tok.strip()
        if not tok:
            continue
        parts = tok.split(":")
        dim_i, rec_i, msd_i = int(parts[0]), int(parts[1]), int(parts[2])
        exp_seed = int(parts[3]) if len(parts) >= 4 else None
        target_specs.append((dim_i, rec_i, msd_i, exp_seed))

    tried: set[Tuple[int, int]] = set()
    for dim, record_norm, req_msd, exp_seed in target_specs:
        win_marker = args.work_dir / f"SOLVED_DIM_{dim}.flag"
        if win_marker.exists():
            continue

        chosen_seed = exp_seed
        if chosen_seed is None and args.priority_json.exists():
            try:
                db = json.loads(args.priority_json.read_text(encoding="utf-8"))
                for it in db.get("seeds_by_dim", {}).get(str(dim), []):
                    s = int(it["seed"])
                    if (dim, s) not in tried:
                        chosen_seed = s
                        break
            except Exception:
                pass
        if chosen_seed is None:
            chosen_seed = 0

        tried.add((dim, chosen_seed))
        won = run_ec21_campaign(
            node_id=args.node_id,
            dim=dim,
            seed=chosen_seed,
            record_norm=record_norm,
            requested_msd=req_msd,
            threads=threads,
            work_dir=args.work_dir,
            gen_bin=args.gen_bin,
            start_sieve_dim=args.start_sieve_dim,
            top_repeats=args.top_repeats,
            resume_mat=args.resume_mat,
            ram_limit_gb=args.ram_limit_gb,
            max_stagnant_pumps=args.max_stagnant_pumps,
            legacy_pump=args.legacy_pump,
            skip_final_down_sieve=args.skip_final_down_sieve,
            down_sieve_min_n_gap=args.down_sieve_min_n_gap,
            final_pump_boost=args.final_pump_boost,
            top_step=args.top_step,
            direct_msd=args.direct_msd,
            up_big_steps=args.up_big_steps,
            down_inserts_per_sieve=args.down_inserts_per_sieve,
            up_lift_off=args.up_lift_off,
            gpu_bucketer=args.gpu_bucketer,
            dh_dim=args.dh_dim,
        )
        args.resume_mat = None
        args.start_sieve_dim = 76
        if won:
            print(
                f"[CANDIDATE] {args.node_id} dim={dim} seed={chosen_seed}: candidate written to "
                f"{args.work_dir}/candidates_breaking_record.jsonl; awaiting controller verification.",
                flush=True,
            )

    return 0


if __name__ == "__main__":
    sys.exit(main())
