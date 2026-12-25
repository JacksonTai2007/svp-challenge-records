#!/usr/bin/env python3
"""
Fable audit helper (READ-ONLY w.r.t. state/): tools/fable_checkpoint_audit.py

1. For every state/checkpoints/*.mat (fpylll `str(IntegerMatrix)` format, no outer brackets):
     - fetch the official basis from generator.php into a *temp* cache (never touches state/lattices),
     - prove every checkpoint row is a lattice vector (exact big-int, lower-triangular GM structure),
     - prove the checkpoint is a *basis* of the same lattice: det(X) == +-1 for X with ckpt = X * B_official
       (exact fraction-free Bareiss determinant)  ->  "no unimodular degeneration".
2. Dump the GSO profile r_ii = ||b*_i||^2 (float64 QR, plenty for 12-bit entries) and evaluate the
   Beta capture model used by tools/remote_gpu_solver.py::success_prob in two flavours:
     - "code":  gh2_from_rr = (d/(2*pi*e)) * det^(2/d)          (Stirling approximation, as implemented)
     - "exact": gh2 = exp( (2/d)*lgamma(d/2+1) - log(pi) + (1/d)*sum(log r_ii) )  (true Gaussian heuristic)
   for d in a range and R2 in {4/3, 1.6}, plus expected #lattice vectors below the target.
3. Repeated-pump economics: P(>=1 success in k pumps) and time budgets with T(d) = T_ref * 2^(alpha*(d-d_ref)).

Usage:
  python -I tools/fable_checkpoint_audit.py                # all checkpoints, network fetch of official bases
  python -I tools/fable_checkpoint_audit.py --no-network   # skip membership/det proof, model only
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.special import gammaln
from scipy.stats import beta as BetaDist

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from fetch_lattice import fetch_from_online_generator, parse_ntl_matrix  # noqa: E402  (read-only POST)

CKPT_RE = re.compile(r"ckpt_dim(\d+)_seed(\d+)\.mat$")

# Record table (official HoF, synced 2026-12-19) – used only for model evaluation.
RECORDS = {151: 3128, 156: 3219, 159: 3296, 161: 3344}


# ----------------------------------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------------------------------
def parse_rows(text: str) -> List[List[int]]:
    rows = re.findall(r"\[([^\[\]]+)\]", text.strip())
    return [[int(t) for t in r.split()] for r in rows]


# ----------------------------------------------------------------------------------------------
# Exact lattice algebra
# ----------------------------------------------------------------------------------------------
def check_gm_structure(B: List[List[int]]) -> bool:
    """Goldstein-Mayer / SVP-challenge shape: B[0]=[p,0..0], B[i]=[a_i, 0.., 1 at i, ..0] (lower-triangular)."""
    n = len(B)
    if any(len(r) != n for r in B):
        return False
    for i in range(n):
        for j in range(n):
            if i == j:
                if i > 0 and B[i][j] != 1:
                    return False
            elif j != 0 and B[i][j] != 0:
                return False
    return B[0][0] > 1


def coords_gm(B: List[List[int]], v: List[int]) -> Optional[List[int]]:
    """Exact x with x*B = v for GM-shaped B. None if v not in the lattice."""
    n = len(v)
    p = B[0][0]
    x = [0] * n
    acc = v[0]
    for i in range(1, n):
        x[i] = v[i]  # column i (i>=1) has a single 1 at row i
        acc -= v[i] * B[i][0]
    if acc % p != 0:
        return None
    x[0] = acc // p
    return x


def bareiss_det(M: List[List[int]]) -> int:
    """Fraction-free Bareiss determinant over Z (exact)."""
    A = [row[:] for row in M]
    n = len(A)
    sign = 1
    prev = 1
    for k in range(n - 1):
        if A[k][k] == 0:
            swap = next((i for i in range(k + 1, n) if A[i][k] != 0), None)
            if swap is None:
                return 0
            A[k], A[swap] = A[swap], A[k]
            sign = -sign
        akk = A[k][k]
        for i in range(k + 1, n):
            aik = A[i][k]
            rowi = A[i]
            rowk = A[k]
            for j in range(k + 1, n):
                rowi[j] = (rowi[j] * akk - aik * rowk[j]) // prev
            rowi[k] = 0
        prev = akk
    return sign * A[n - 1][n - 1]


# ----------------------------------------------------------------------------------------------
# GSO profile + capture model (mirrors remote_gpu_solver.py exactly for the "code" flavour)
# ----------------------------------------------------------------------------------------------
def gso_profile(B: List[List[int]]) -> List[float]:
    Bf = np.array(B, dtype=np.float64)
    _, R = np.linalg.qr(Bf.T)  # columns = basis vectors -> |R_ii| = ||b*_i||
    return [float(R[i, i] ** 2) for i in range(len(B))]


def gh2_code(rr: List[float]) -> float:
    d = len(rr)
    log_sum = sum(math.log(max(r, 1e-300)) for r in rr)
    return (d / (2.0 * math.pi * math.e)) * math.exp(log_sum / d)


def gh2_exact(rr: List[float]) -> float:
    d = len(rr)
    log_sum = sum(math.log(max(r, 1e-300)) for r in rr)
    # GH(L)^2 = (Gamma(d/2+1)^(2/d) / pi) * det(L)^(2/d),  det(L) = prod ||b*_i||  ->  det^(2/d) = exp(log_sum/d)
    return math.exp((2.0 / d) * gammaln(d / 2.0 + 1.0) - math.log(math.pi) + log_sum / d)


def p_capture(n: int, d: int, gamma2: float, ell: float, R2: float) -> float:
    if d >= n:
        return 1.0 if ell * ell <= R2 * gamma2 else 0.0
    if ell <= 0.0:
        return 0.0
    x = min(1.0, (R2 * gamma2) / (ell * ell))
    return float(BetaDist.cdf(x, d / 2.0, (n - d) / 2.0))


def success_prob(rr: List[float], d: int, target_norm: float, R2: float, exact: bool, K: int = 400):
    n = len(rr)
    d = max(2, min(n, d))
    gh2 = gh2_exact if exact else gh2_code
    full_gh2 = gh2(rr)
    tail_gh2 = gh2(rr[n - d:])
    g2 = tail_gh2 / full_gh2
    ell_t = target_norm / math.sqrt(full_gh2)
    hits = 0.0
    step = ell_t / K
    for i in range(K):
        ell = ell_t * (i + 0.5) / K
        hits += 0.5 * n * (ell ** (n - 1)) * step * p_capture(n, d, g2, ell, R2)
    return 1.0 - math.exp(-min(hits, 700.0)), hits, math.sqrt(g2), ell_t, math.sqrt(full_gh2)


# ----------------------------------------------------------------------------------------------
def audit_checkpoint(path: Path, cache_dir: Path, use_network: bool) -> Dict:
    m = CKPT_RE.search(path.name)
    dim, seed = int(m.group(1)), int(m.group(2))
    rows = parse_rows(path.read_text(encoding="utf-8"))
    res: Dict = {"file": path.name, "dim": dim, "seed": seed, "rows": len(rows),
                 "cols": sorted({len(r) for r in rows}), "max_abs_entry": max(abs(x) for r in rows for x in r)}
    if len(rows) != dim or res["cols"] != [dim]:
        res["shape_ok"] = False
        return res
    res["shape_ok"] = True
    norms = sorted(math.isqrt(sum(x * x for x in r)) for r in rows)
    res["min_row_norm"] = norms[0]
    res["b0_norm"] = math.isqrt(sum(x * x for x in rows[0]))

    if use_network:
        off_path = cache_dir / f"svpchallengedim{dim}seed{seed}.txt"
        if not off_path.exists():
            t0 = time.time()
            off_path.write_text(fetch_from_online_generator(dim, seed), encoding="utf-8", newline="\n")
            res["fetch_sec"] = round(time.time() - t0, 2)
        B_off = parse_ntl_matrix(off_path.read_text(encoding="utf-8"), expected_dim=dim)
        res["official_gm_structure"] = check_gm_structure(B_off)
        X = []
        bad = 0
        for r in rows:
            x = coords_gm(B_off, r)
            if x is None:
                bad += 1
                X.append(None)
            else:
                X.append(x)
        res["rows_not_in_lattice"] = bad
        if bad == 0:
            t0 = time.time()
            det_x = bareiss_det(X)  # type: ignore[arg-type]
            res["det_X"] = det_x
            res["unimodular_basis"] = abs(det_x) == 1
            res["det_sec"] = round(time.time() - t0, 2)
            res["max_abs_x0"] = max(abs(x[0]) for x in X)  # type: ignore[index]
    rr = gso_profile(rows)
    res["gso_r00"] = rr[0]
    res["gh_exact"] = math.sqrt(gh2_exact(rr))
    res["gh_code"] = math.sqrt(gh2_code(rr))
    res["gh_ratio_exact_over_code"] = res["gh_exact"] / res["gh_code"]
    rec = RECORDS.get(dim)
    if rec:
        target = rec - 0.5
        res["record"] = rec
        res["ell_t_exact"] = target / res["gh_exact"]
        res["expected_pairs_below_target_exact"] = 0.5 * res["ell_t_exact"] ** dim
        res["expected_pairs_below_target_code"] = 0.5 * (target / res["gh_code"]) ** dim
        table = []
        for d in range(120, min(dim, 140) + 1, 2):
            row = {"d": d}
            for R2, tag in ((4.0 / 3.0, "R2_4/3"), (1.6, "R2_1.6")):
                pc, hc, gc, _, _ = success_prob(rr, d, target, R2, exact=False)
                pe, he, ge, _, _ = success_prob(rr, d, target, R2, exact=True)
                row[f"P_code_{tag}"] = pc
                row[f"P_exact_{tag}"] = pe
                row[f"hits_code_{tag}"] = hc
                row[f"hits_exact_{tag}"] = he
            row["gamma_d_exact"] = ge
            table.append(row)
        res["capture_table"] = table
    return res


def economics(p_single: float, t_ref_sec: float, d_ref: int, d: int, alphas=(0.22, 0.30, 0.367)) -> Dict:
    out = {}
    for a in alphas:
        t_d = t_ref_sec * 2.0 ** (a * (d - d_ref))
        out[str(a)] = {
            "T_pump_hours": t_d / 3600.0,
            "P_1": p_single,
            "P_3": 1 - (1 - p_single) ** 3,
            "P_6": 1 - (1 - p_single) ** 6,
            "E_pumps_to_success": (1.0 / p_single) if p_single > 0 else float("inf"),
            "E_hours_to_success": (t_d / 3600.0 / p_single) if p_single > 0 else float("inf"),
        }
    return out


def schedule_hours(t112: float, dims: List[int], alpha: float) -> float:
    return sum(t112 * 2.0 ** (alpha * (d - 112)) for d in dims) / 3600.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-network", action="store_true")
    ap.add_argument("--out", type=Path, default=None, help="JSON output (default: temp dir)")
    args = ap.parse_args()

    cache_dir = Path(tempfile.gettempdir()) / "fable_official_bases"
    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpts = sorted((ROOT / "state" / "checkpoints").glob("ckpt_dim*_seed*.mat"))
    results = []
    for p in ckpts:
        print(f"\n=== {p.name} ===", flush=True)
        r = audit_checkpoint(p, cache_dir, use_network=not args.no_network)
        results.append(r)
        keys = ["rows", "cols", "max_abs_entry", "b0_norm", "min_row_norm", "official_gm_structure",
                "rows_not_in_lattice", "det_X", "unimodular_basis", "max_abs_x0", "gh_exact", "gh_code",
                "gh_ratio_exact_over_code", "record", "ell_t_exact", "expected_pairs_below_target_exact",
                "expected_pairs_below_target_code"]
        for k in keys:
            if k in r:
                print(f"  {k:36s}: {r[k]}")
        if "capture_table" in r:
            print("  d   | P_code(4/3) P_exact(4/3) | P_code(1.6) P_exact(1.6) | hits_exact(1.6) gamma_d")
            for row in r["capture_table"]:
                print(f"  {row['d']:3d} | {row['P_code_R2_4/3']:.5f}   {row['P_exact_R2_4/3']:.5f}    "
                      f"| {row['P_code_R2_1.6']:.5f}   {row['P_exact_R2_1.6']:.5f}    "
                      f"| {row['hits_exact_R2_1.6']:.4g}   {row['gamma_d_exact']:.4f}")

    # Economics for the live plan: Node-05 dim=159 seed=111 to MSD=128 (T(112)=624 s measured on Node-06 for this very seed)
    for r in results:
        if r["dim"] == 159 and "capture_table" in r:
            p128 = next(x for x in r["capture_table"] if x["d"] == 128)
            print("\n=== dim=159 seed=111 @ d=128 repeated-pump economics (T(112)=624 s measured) ===")
            for tag in ("P_exact_R2_1.6", "P_exact_R2_4/3", "P_code_R2_1.6"):
                print(f"  {tag}: P_single(128)={p128[tag]:.5f}")
                for a, e in economics(p128[tag], 624.0, 112, 128).items():
                    print(f"    alpha={a}: T_pump={e['T_pump_hours']:.2f}h  P3={e['P_3']:.4f}  P6={e['P_6']:.4f}  "
                          f"E[pumps]={e['E_pumps_to_success']:.1f}  E[hours]={e['E_hours_to_success']:.1f}")
            sched = [112, 114, 116, 118, 120, 122, 124, 126, 127, 128, 128, 128]
            for a in (0.22, 0.30, 0.367):
                print(f"  schedule {sched} total hours @alpha={a}: {schedule_hours(624.0, sched, a):.1f} h (session budget 23.5 h)")
        if r["dim"] == 156 and "capture_table" in r:
            p128 = next(x for x in r["capture_table"] if x["d"] == 128)
            print("\n=== dim=156 seed=84 @ d=128 (T(112)=572 s measured on Node-05) ===")
            for tag in ("P_exact_R2_1.6", "P_exact_R2_4/3"):
                print(f"  {tag}: P_single(128)={p128[tag]:.5f}")
                for a, e in economics(p128[tag], 572.0, 112, 128).items():
                    print(f"    alpha={a}: T_pump={e['T_pump_hours']:.2f}h  P3={e['P_3']:.4f}  E[hours]={e['E_hours_to_success']:.1f}")
        if r["dim"] == 161 and "capture_table" in r:
            for d in (130, 132, 134):
                pd = next(x for x in r["capture_table"] if x["d"] == d)
                print(f"\n=== dim=161 seed=255 @ d={d} (T(112)=733 s measured on Node-01) === P_exact(1.6)={pd['P_exact_R2_1.6']:.5f} P_exact(4/3)={pd['P_exact_R2_4/3']:.5f}")
                for a, e in economics(pd["P_exact_R2_1.6"], 733.0, 112, d).items():
                    print(f"    alpha={a}: T_pump={e['T_pump_hours']:.2f}h  P3={e['P_3']:.4f}  E[hours]={e['E_hours_to_success']:.1f}")

    out = args.out or (Path(tempfile.gettempdir()) / "fable_checkpoint_audit.json")
    out.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print(f"\n[JSON] {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
