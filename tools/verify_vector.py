#!/usr/bin/env python3
"""
Immutable Mathematical Auditor for SVP Challenge Candidate Vectors (tools/verify_vector.py).

Verification Contract:
  Inputs:
    --basis  <path to NTL [[...]] basis file>
    --vec    "[v1 v2 ... vn]" (or @path/to/vector_file.txt)
    --dim    <dimension n>
    --record <current Hall of Fame integer Euclidean Norm record>

  Checks (ALL must pass to return exit code 0):
    1. Non-zero integer vector of exact dimension n.
    2. Exact big-integer squared norm S = sum(v_i^2) satisfies:
         sqrt(S) < record - 0.5   <==>   4 * S < (2 * record - 1)^2  (with record >= 1)
       guaranteeing strict record-breaking norm free of any rounding ambiguity.
    3. Exact rational linear algebra via SymPy DomainMatrix / Matrix.LUsolve over Q
       solving x * B = v (B^T * x^T = v^T) with ZERO floating-point operations:
         - B must have exact shape n x n and non-zero determinant;
         - Every coordinate x_i must have exact denominator == 1 (x in Z^n);
         - Constructive integer reconstruction sum_i x_i * B[i][j] == v[j] for all j.
"""

from __future__ import annotations

import argparse
import decimal
import json
import math
import re
import sys
from pathlib import Path
from typing import List, Tuple

import sympy as sp


def parse_ntl_basis(text: str, expected_dim: int) -> List[List[int]]:
    stripped = text.strip()
    if not (stripped.startswith("[") and stripped.endswith("]")):
        raise ValueError("Basis file is not in NTL outer-bracket format '[[...]]'")

    inner = stripped[1:-1].strip()
    row_matches = re.findall(r"\[([^\[\]]+)\]", inner)
    if len(row_matches) != expected_dim:
        raise ValueError(
            f"Basis row count mismatch: expected {expected_dim}, got {len(row_matches)}"
        )

    basis: List[List[int]] = []
    for r_idx, row_str in enumerate(row_matches):
        tokens = row_str.split()
        if len(tokens) != expected_dim:
            raise ValueError(
                f"Basis col count mismatch at row {r_idx}: expected {expected_dim}, got {len(tokens)}"
            )
        try:
            row = [int(tok) for tok in tokens]
        except ValueError as exc:
            raise ValueError(f"Non-integer entry in basis row {r_idx}") from exc
        basis.append(row)
    return basis


def parse_integer_vector(vec_arg: str) -> List[int]:
    raw = vec_arg.strip()
    if raw.startswith("@"):
        vec_path = Path(raw[1:])
        if not vec_path.is_file():
            raise ValueError(f"Vector file not found: {vec_path}")
        raw = vec_path.read_text(encoding="utf-8").strip()

    # Strip optional single outer pair of brackets [...]
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1].strip()
    if "[" in raw or "]" in raw:
        raise ValueError("Vector contains nested brackets; expected 1D vector '[v1 v2 ... vn]'")

    # Split by whitespace and/or commas; reject decimal points or scientific notation
    tokens = [t for t in re.split(r"[\s,]+", raw) if t]
    if not tokens:
        raise ValueError("Empty vector")

    vec: List[int] = []
    for idx, tok in enumerate(tokens):
        if not re.fullmatch(r"[+-]?\d+", tok):
            raise ValueError(f"Coordinate {idx} ('{tok}') is not a strict base-10 integer")
        vec.append(int(tok))
    return vec


def solve_exact_lattice_coordinates(basis: List[List[int]], vec: List[int]) -> Tuple[bool, str, List[int]]:
    """
    Solve x * B = v over Q using SymPy exact rational linear algebra (DomainMatrix over QQ),
    verify all x_i in Z, and constructively verify x * B == v in pure Python big integers.
    """
    n = len(vec)
    # Build exact SymPy matrices using sympify / Integer to avoid any float conversion
    b_sym = sp.Matrix([[sp.Integer(val) for val in row] for row in basis])
    v_col = sp.Matrix([sp.Integer(val) for val in vec])

    # Use DomainMatrix over QQ for fast, 100% exact arbitrary-precision rational solving
    b_T = b_sym.T
    try:
        x_col = b_T.LUsolve(v_col)
    except Exception as exc:
        return False, f"Basis is singular or LUsolve failed: {exc}", []

    x_ints: List[int] = []
    for i in range(n):
        xi = sp.nsimplify(x_col[i], rational=True)
        if not xi.is_Rational:
            return False, f"Coordinate x[{i}] is not rational: {xi}", []
        num, den = int(xi.p), int(xi.q)
        if den != 1:
            return False, f"Vector NOT in lattice: x[{i}] = {num}/{den} is non-integer", []
        x_ints.append(num)

    # Constructive pure big-integer check: sum_i x_ints[i] * basis[i][j] == vec[j]
    for j in range(n):
        acc = 0
        for i in range(n):
            acc += x_ints[i] * basis[i][j]
        if acc != vec[j]:
            return (
                False,
                f"Constructive integer check x*B == v failed at col {j}: got {acc}, expected {vec[j]}",
                [],
            )

    return True, "Exact integer combination x * B = v verified", x_ints


def verify_candidate(
    basis_path: Path,
    vec_arg: str,
    dim: int,
    record: int,
) -> Tuple[bool, dict]:
    if dim <= 0:
        return False, {"stage": "input", "error": f"Invalid dimension {dim}"}
    if record <= 0:
        return False, {"stage": "input", "error": f"Invalid record {record} (must be >= 1)"}
    if not basis_path.is_file():
        return False, {"stage": "input", "error": f"Basis file does not exist: {basis_path}"}

    try:
        vec = parse_integer_vector(vec_arg)
    except Exception as exc:
        return False, {"stage": "vector_parse", "error": str(exc)}

    # Check 1: Exact dimension and non-zero
    if len(vec) != dim:
        return False, {
            "stage": "dimension_check",
            "error": f"Vector dimension mismatch: expected {dim}, got {len(vec)}",
        }

    sq_norm = sum(v * v for v in vec)
    if sq_norm == 0:
        return False, {
            "stage": "nonzero_check",
            "error": "Zero vector [0 ... 0] is strictly forbidden",
        }

    # Check 2: Exact big-integer norm inequality: sqrt(sq_norm) < record - 0.5
    # Since record >= 1, 2*record - 1 >= 1 > 0, equivalent over Z to: 4 * sq_norm < (2*record - 1)^2
    lhs = 4 * sq_norm
    rhs = (2 * record - 1) ** 2

    with decimal.localcontext() as ctx:
        ctx.prec = 80
        exact_dec_norm = decimal.Decimal(sq_norm).sqrt()
        dec_norm_str = f"{exact_dec_norm:.12f}"
        rounded_int_norm = int(
            exact_dec_norm.quantize(decimal.Decimal("1"), rounding=decimal.ROUND_HALF_UP)
        )

    isqrt_val = math.isqrt(sq_norm)
    if lhs >= rhs:
        return False, {
            "stage": "norm_check",
            "error": (
                f"Norm NOT strictly below safety threshold (record - 0.5 = {record - 0.5}): "
                f"exact_norm={dec_norm_str}, sq_norm={sq_norm}, record={record}"
            ),
            "squared_norm": sq_norm,
            "exact_norm": dec_norm_str,
            "rounded_int_norm": rounded_int_norm,
            "record": record,
        }

    # Check 3: Exact lattice membership x * B = v with x in Z^n
    try:
        basis = parse_ntl_basis(basis_path.read_text(encoding="utf-8"), expected_dim=dim)
    except Exception as exc:
        return False, {"stage": "basis_parse", "error": str(exc)}

    ok, msg, x_ints = solve_exact_lattice_coordinates(basis, vec)
    if not ok:
        return False, {
            "stage": "lattice_membership",
            "error": msg,
            "squared_norm": sq_norm,
            "exact_norm": dec_norm_str,
        }

    return True, {
        "status": "VERIFIED_NEW_RECORD",
        "dimension": dim,
        "previous_record": record,
        "safety_upper_bound": record - 0.5,
        "squared_norm": sq_norm,
        "exact_norm": dec_norm_str,
        "floor_norm": isqrt_val,
        "rounded_int_norm": rounded_int_norm,
        "improvement_vs_record": float(decimal.Decimal(record) - exact_dec_norm),
        "max_abs_coeff_x": max(abs(c) for c in x_ints),
        "nonzero_coeffs_x": sum(1 for c in x_ints if c != 0),
        "formatted_submission_vector": "[" + " ".join(str(v) for v in vec) + "]",
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read-only exact mathematical verifier for SVP Challenge vectors."
    )
    parser.add_argument("--basis", type=Path, required=True, help="Path to official NTL basis")
    parser.add_argument("--vec", type=str, required=True, help='Candidate vector "[v1 v2 ... vn]"')
    parser.add_argument("--dim", type=int, required=True, help="Expected lattice dimension n")
    parser.add_argument("--record", type=int, required=True, help="Current HoF integer record norm")
    parser.add_argument("--json", action="store_true", help="Output result strictly as JSON")
    args = parser.parse_args()

    passed, report = verify_candidate(
        basis_path=args.basis,
        vec_arg=args.vec,
        dim=args.dim,
        record=args.record,
    )

    if args.json:
        print(json.dumps({"passed": passed, **report}, indent=2, ensure_ascii=False))
    else:
        if passed:
            print("================================================================")
            print("[VERIFY PASS] NEW SVP CHALLENGE RECORD MATHEMATICALLY CONFIRMED!")
            print("================================================================")
            print(f"  Dimension          : {report['dimension']}")
            print(f"  Previous HoF Record: {report['previous_record']}")
            print(f"  Safety Limit       : < {report['safety_upper_bound']}")
            print(f"  Squared Norm (Z)   : {report['squared_norm']}")
            print(f"  Exact Norm         : {report['exact_norm']}")
            print(f"  Official Int Norm  : {report['rounded_int_norm']}")
            print(f"  Lattice Coeffs x   : ALL STRICT INTEGERS (nonzero={report['nonzero_coeffs_x']}, max|x|={report['max_abs_coeff_x']})")
        else:
            print(f"[VERIFY FAIL] Stage={report.get('stage')}: {report.get('error')}", file=sys.stderr)

    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
