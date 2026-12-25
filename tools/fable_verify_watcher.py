#!/usr/bin/env python3
"""
Fable audit helper: tools/fable_verify_watcher.py  (no fpylll needed, read-only)

Validates the RecordWatcher Babai usage in tools/remote_gpu_solver.py by *replicating* the fplll contract
    w = M.babai(v, start=0, dimension=l)   with   ||w*B - v|| small   (nearest plane over b_0..b_{l-1})
so the caller must compute  v - sum_j w_j * B[j]   (this is what RecordWatcher._babai0_exact / check() do).

Tests on the REAL checkpoint bases (state/checkpoints/ckpt_dim159_seed111.mat, l = 159-128 = 31 and
ckpt_dim161_seed255.mat, l = 161-134 = 27) with synthetic sieve-DB-like coefficient vectors over rows [l, r):
  T1  residual Gram-Schmidt coordinates j < l all lie in [-1/2, 1/2]   (nearest-plane invariant -> sign/offset OK)
  T2  lifted vector is still a lattice vector (exact integer coefficient vector recovered)
  T3  int64 numpy path == exact Python big-int path (no overflow at these magnitudes)
  T4  vectorized batch nearest-plane (proposed patch) == per-vector loop, bit-for-bit
Then benchmarks the pure-Python inner loop of RecordWatcher.check() (lines 293-304) against the batch version.
"""
from __future__ import annotations

import math
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def load_ckpt(path: Path):
    rows = re.findall(r"\[([^\[\]]+)\]", path.read_text(encoding="utf-8").strip())
    return [[int(t) for t in r.split()] for r in rows]


def gso(Bf: np.ndarray):
    """Return (Bstar, rr, mu) with b*_i rows, rr_i = ||b*_i||^2, mu[i,j] = <b_i, b*_j>/rr_j (j<i)."""
    n = Bf.shape[0]
    Q, R = np.linalg.qr(Bf.T)              # columns of Bf.T are the basis vectors
    Bstar = (Q * np.diag(R)[None, :]).T    # b*_i = R_ii * q_i   (row i)
    rr = np.diag(R) ** 2
    mu = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            mu[i, j] = R[j, i] / R[j, j]
    return Bstar, rr, mu


def babai_single(v: np.ndarray, l: int, Bstar, rr, mu) -> np.ndarray:
    """fplll-style nearest plane over b_0..b_{l-1}: returns integer w (len l) with ||w*B[:l] - v|| small."""
    t = (Bstar[:l] @ v) / rr[:l]           # GS coordinates of v along b*_0..b*_{l-1}
    w = np.zeros(l, dtype=np.int64)
    for j in range(l - 1, -1, -1):
        c = int(round(t[j]))
        w[j] = c
        if c:
            t[:j] -= c * mu[j, :j]
    return w


def babai_batch(V: np.ndarray, l: int, Bstar, rr, mu) -> np.ndarray:
    """Vectorized version of babai_single for K vectors (rows of V). Returns C (K x l) int64."""
    T = (V.astype(np.float64) @ Bstar[:l].T) / rr[:l][None, :]
    C = np.zeros((V.shape[0], l), dtype=np.int64)
    for j in range(l - 1, -1, -1):
        c = np.rint(T[:, j]).astype(np.int64)
        C[:, j] = c
        if j:
            T[:, :j] -= c[:, None] * mu[j, :j][None, :]
    return C


def run_case(path: Path, msd: int, K: int = 2048, seed: int = 7):
    B = load_ckpt(path)
    n = len(B)
    l, r = n - msd, n
    Bf = np.array(B, dtype=np.float64)
    B64 = np.array(B, dtype=np.int64)
    Bstar, rr, mu = gso(Bf)
    rng = np.random.default_rng(seed)

    # synthetic "cdb" vectors: sparse small coefficients over local rows [l, r), like real sieve entries
    X = np.zeros((K, r - l), dtype=np.int64)
    for k in range(K):
        nz = rng.integers(6, 24)
        idx = rng.choice(r - l, size=nz, replace=False)
        X[k, idx] = rng.choice([-2, -1, -1, 1, 1, 2], size=nz)
    V = X @ B64[l:r]                                           # exactly what check() computes as V_sub

    # --- T1/T2/T3 on a sample, per-vector ---------------------------------------------------------
    t1_ok = t2_ok = t3_ok = 0
    sample = range(min(K, 256))
    t_loop = 0.0
    for k in sample:
        v = V[k]
        t0 = time.perf_counter()
        w = babai_single(v, l, Bstar, rr, mu)
        # replica of RecordWatcher.check() lines 297-304 (pure Python, dim-wide loop per nonzero coefficient)
        v_cand = v.tolist()
        for pos, ci in enumerate(w.tolist()):
            if ci:
                row = B[pos]
                for col in range(n):
                    v_cand[col] -= ci * row[col]
        n2_est = sum(t * t for t in v_cand)
        t_loop += time.perf_counter() - t0

        res = np.array(v_cand, dtype=np.float64)
        gs = (Bstar[:l] @ res) / rr[:l]
        if np.all(np.abs(gs) <= 0.5 + 1e-7):
            t1_ok += 1
        # exact integer coefficient recovery: coefficient vector must be (-w, x)
        coeff = np.concatenate([-w, X[k]])
        if np.array_equal(coeff @ B64, np.array(v_cand, dtype=np.int64)):
            t2_ok += 1
        # exact big-int path (as _babai0_exact) vs int64 path
        v_exact = [int(t) for t in v.tolist()]
        for pos, ci in enumerate(w.tolist()):
            if ci:
                row = B[pos]
                for col in range(n):
                    v_exact[col] -= int(ci) * row[col]
        if v_exact == v_cand and sum(t * t for t in v_exact) == n2_est:
            t3_ok += 1

    # --- T4 + benchmark: batch vs loop on all K ----------------------------------------------------
    t0 = time.perf_counter()
    C = babai_batch(V, l, Bstar, rr, mu)
    VL = V - C @ B64[:l]
    n2_batch = np.einsum("ij,ij->i", VL, VL)
    t_batch = time.perf_counter() - t0

    t4_ok = all(np.array_equal(C[k], babai_single(V[k], l, Bstar, rr, mu)) for k in sample)

    per_vec_ms = 1000.0 * t_loop / len(sample)
    print(f"\n=== {path.name}: n={n} l={l} (msd={msd}) K={K} ===")
    print(f"  T1 residual GS coords in [-1/2,1/2]      : {t1_ok}/{len(sample)}")
    print(f"  T2 lifted vector exact lattice member    : {t2_ok}/{len(sample)}")
    print(f"  T3 int64 path == big-int path            : {t3_ok}/{len(sample)}")
    print(f"  T4 batch nearest-plane == per-vector     : {t4_ok}")
    print(f"  per-vector Python loop (babai + lines 297-304 replica): {per_vec_ms:.3f} ms/vec"
          f"  -> K=2048: {per_vec_ms*2048/1000:.1f} s, K=20000: {per_vec_ms*20000/1000:.1f} s")
    print(f"  batch numpy (babai + lift + norms) for K={K}: {t_batch*1000:.1f} ms  (x{per_vec_ms*K/1000/t_batch:.0f} faster)")
    print(f"  lifted norms: min={math.sqrt(int(n2_batch.min())):.1f}  median={math.sqrt(float(np.median(n2_batch))):.1f}  "
          f"(b0={math.isqrt(sum(x*x for x in B[0]))}, raw V median={math.sqrt(float(np.median(np.einsum('ij,ij->i', V, V)))):.1f})")
    return t1_ok == t2_ok == t3_ok == len(sample) and t4_ok


def main() -> int:
    ok = True
    ok &= run_case(ROOT / "state/checkpoints/ckpt_dim159_seed111.mat", msd=128)
    ok &= run_case(ROOT / "state/checkpoints/ckpt_dim161_seed255.mat", msd=134)
    print("\nALL PASS" if ok else "\nFAILURES PRESENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
