#!/usr/bin/env python3
"""
SVP Challenge Official Lattice Fetcher & NTL < 9.4 Parity Verifier.

Red Line:
SVP Challenge lattices rely on legacy NTL < 9.4 PRNG. Never generate lattices with modern
system NTL 10/11. This utility fetches matrices directly from the official online generator:
  https://www.latticechallenge.org/svp-challenge/generator.php
and verifies 100% element-by-element parity against the official dim=140, seed=0 reference file.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import List

import requests

GENERATOR_URL = "https://www.latticechallenge.org/svp-challenge/generator.php"
OFFICIAL_EXAMPLE_URL_TMPL = (
    "https://www.latticechallenge.org/svp-challenge/download/svpchallengedim{dim}seed0.txt"
)
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / "state" / "lattices"


def parse_ntl_matrix(text: str, expected_dim: int | None = None) -> List[List[int]]:
    """Parse NTL [[row1]\n[row2]\n...] format into a 2D list of Python big integers."""
    stripped = text.strip()
    if not (stripped.startswith("[") and stripped.endswith("]")):
        raise ValueError("Invalid NTL matrix format: missing outer brackets '[' ... ']'")

    # Extract each inner row [...]
    inner = stripped[1:-1].strip()
    row_matches = re.findall(r"\[([^\[\]]+)\]", inner)
    if not row_matches:
        raise ValueError("Invalid NTL matrix format: no row brackets found")

    matrix: List[List[int]] = []
    for idx, row_str in enumerate(row_matches):
        tokens = row_str.split()
        try:
            row = [int(tok) for tok in tokens]
        except ValueError as exc:
            raise ValueError(f"Non-integer token in row {idx}") from exc
        matrix.append(row)

    nrows = len(matrix)
    if expected_dim is not None and nrows != expected_dim:
        raise ValueError(f"Matrix row count mismatch: expected {expected_dim}, got {nrows}")

    ncols = len(matrix[0])
    if expected_dim is not None and ncols != expected_dim:
        raise ValueError(f"Matrix col count mismatch: expected {expected_dim}, got {ncols}")

    for idx, row in enumerate(matrix):
        if len(row) != ncols:
            raise ValueError(f"Ragged matrix at row {idx}: expected {ncols} cols, got {len(row)}")

    return matrix


def fetch_from_online_generator(dim: int, seed: int, retries: int = 3, timeout: int = 45) -> str:
    if not (40 <= dim <= 300):
        raise ValueError(f"SVP Challenge online generator supports dim in [40, 300], got {dim}")
    if seed < 0:
        raise ValueError(f"Seed must be non-negative integer, got {seed}")

    headers = {
        "User-Agent": "Mozilla/5.0 (SVP-Challenge-Client/2026; +https://www.latticechallenge.org)"
    }
    payload = {
        "dimension": str(dim),
        "seed": str(seed),
        "sent": "true",
    }

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(GENERATOR_URL, data=payload, headers=headers, timeout=timeout)
            resp.raise_for_status()
            text = resp.text
            # Sanity-parse immediately so HTML error pages are never cached as matrices
            parse_ntl_matrix(text, expected_dim=dim)
            return text
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(
        f"Failed to fetch dim={dim}, seed={seed} from {GENERATOR_URL} after {retries} attempts: {last_err}"
    )


def fetch_lattice_file(
    dim: int,
    seed: int,
    out_path: Path | None = None,
    force: bool = False,
) -> Path:
    target = out_path or (DEFAULT_CACHE_DIR / f"svpchallengedim{dim}seed{seed}.txt")
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists() and not force:
        # Validate cached file
        parse_ntl_matrix(target.read_text(encoding="utf-8"), expected_dim=dim)
        return target

    raw_text = fetch_from_online_generator(dim=dim, seed=seed)
    target.write_text(raw_text, encoding="utf-8", newline="\n")
    return target


def verify_official_dim140_seed0(cache_dir: Path = DEFAULT_CACHE_DIR) -> bool:
    dim, seed = 140, 0
    ref_url = OFFICIAL_EXAMPLE_URL_TMPL.format(dim=dim)
    headers = {"User-Agent": "Mozilla/5.0 (SVP-Challenge-Auditor/2026)"}

    print(f"[1/3] Downloading static official reference: {ref_url}")
    ref_resp = requests.get(ref_url, headers=headers, timeout=45)
    ref_resp.raise_for_status()
    ref_text = ref_resp.text
    ref_mat = parse_ntl_matrix(ref_text, expected_dim=dim)

    print(f"[2/3] Requesting online generator.php for dim={dim}, seed={seed}")
    gen_text = fetch_from_online_generator(dim=dim, seed=seed)
    gen_mat = parse_ntl_matrix(gen_text, expected_dim=dim)

    print(f"[3/3] Performing 100% element-by-element big-integer verification ({dim}x{dim} = {dim*dim} entries)...")
    mismatches = 0
    for i in range(dim):
        for j in range(dim):
            if ref_mat[i][j] != gen_mat[i][j]:
                mismatches += 1
                if mismatches <= 5:
                    print(f"  [MISMATCH] at ({i},{j}): ref={ref_mat[i][j]} vs gen={gen_mat[i][j]}")

    if mismatches > 0:
        raise RuntimeError(f"FATAL: Parity check failed with {mismatches} element mismatches!")

    cache_dir.mkdir(parents=True, exist_ok=True)
    out_file = cache_dir / f"svpchallengedim{dim}seed{seed}.txt"
    out_file.write_text(gen_text, encoding="utf-8", newline="\n")

    q_val = gen_mat[0][0]
    print(
        f"[PASS] 100% ELEMENT-LEVEL PARITY VERIFIED (19600/19600 exact matches, "
        f"B[0][0]={str(q_val)[:24]}... [{q_val.bit_length()} bits]) -> saved {out_file}"
    )
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch official SVP Challenge lattice basis.")
    parser.add_argument("--dim", type=int, help="Lattice dimension (40..300)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (non-negative integer)")
    parser.add_argument("--out", type=Path, default=None, help="Output file path")
    parser.add_argument("--force", action="store_true", help="Re-download even if cached")
    parser.add_argument(
        "--verify-official-140",
        action="store_true",
        help="Run mandatory 100%% element-level parity check on dim=140, seed=0",
    )
    args = parser.parse_args()

    if args.verify_official_140:
        verify_official_dim140_seed0()
        if args.dim is None:
            return 0

    if args.dim is None:
        parser.error("--dim is required unless --verify-official-140 is specified")

    saved = fetch_lattice_file(dim=args.dim, seed=args.seed, out_path=args.out, force=args.force)
    mat = parse_ntl_matrix(saved.read_text(encoding="utf-8"), expected_dim=args.dim)
    print(
        f"[OK] Lattice dim={args.dim}, seed={args.seed} ready at {saved} "
        f"(shape={len(mat)}x{len(mat[0])}, q_bits={mat[0][0].bit_length()})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
