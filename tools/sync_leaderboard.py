#!/usr/bin/env python3
"""
SVP Challenge Hall of Fame Real-Time Leaderboard Synchronizer.
Fetches https://www.latticechallenge.org/svp-challenge/halloffame.php,
extracts the historical minimum Euclidean Norm, Approx. Factor, Seed, and Submission Date
for dimensions 118..175 (inclusive), and saves structured targets to state/leaderboard_targets.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import requests
from bs4 import BeautifulSoup

HALL_OF_FAME_URL = "https://www.latticechallenge.org/svp-challenge/halloffame.php"
SOLUTION_ID_RE = re.compile(r"solution\.php\?id=(\d+)")


def fetch_hall_of_fame_html(url: str = HALL_OF_FAME_URL, timeout: int = 30) -> str:
    headers = {
        "User-Agent": "Mozilla/5.0 (SVP-Challenge-Auditor/2026; +https://www.latticechallenge.org)"
    }
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    # Hall of fame page declares iso-8859-1 or utf-8 entities
    if not resp.encoding or resp.encoding.lower() == "iso-8859-1":
        resp.encoding = resp.apparent_encoding or "utf-8"
    return resp.text


def parse_hall_of_fame(html: str, min_dim: int = 118, max_dim: int = 175) -> Dict[str, Any]:
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table")
    if table is None:
        raise RuntimeError("Could not locate leaderboard <table> in halloffame.php HTML")

    all_rows: List[Dict[str, Any]] = []
    tbody = table.find("tbody") or table
    for tr in tbody.find_all("tr"):
        tds = tr.find_all("td")
        if len(tds) < 9:
            continue
        try:
            pos = int(tds[0].get_text(strip=True))
            dim = int(tds[1].get_text(strip=True))
            norm = int(tds[2].get_text(strip=True))
            seed_text = tds[3].get_text(strip=True)
            try:
                seed: Any = int(seed_text)
            except ValueError:
                seed = seed_text
            contestant = tds[4].get_text(" ", strip=True)
            sol_link = tds[5].find("a")
            sol_id = None
            if sol_link and sol_link.get("onclick"):
                m = SOLUTION_ID_RE.search(sol_link.get("onclick", ""))
                if m:
                    sol_id = int(m.group(1))
            algorithm = tds[6].get_text(" ", strip=True)
            subm_date = tds[7].get_text(strip=True)
            approx_factor = float(tds[8].get_text(strip=True))
            notes = tr.get("title", "") or ""
        except (ValueError, IndexError):
            continue

        all_rows.append(
            {
                "position": pos,
                "dimension": dim,
                "euclidean_norm": norm,
                "seed": seed,
                "contestant": contestant,
                "solution_id": sol_id,
                "algorithm": algorithm,
                "subm_date": subm_date,
                "approx_factor": approx_factor,
                "notes": notes.strip(),
            }
        )

    if not all_rows:
        raise RuntimeError("Parsed 0 valid rows from halloffame.php")

    # Group by dimension within [min_dim, max_dim] and find strict minimum Euclidean Norm
    by_dim: Dict[int, List[Dict[str, Any]]] = {}
    for row in all_rows:
        d = row["dimension"]
        if min_dim <= d <= max_dim:
            by_dim.setdefault(d, []).append(row)

    dimensions_summary: Dict[str, Any] = {}
    for d in range(min_dim, max_dim + 1):
        entries = by_dim.get(d, [])
        if not entries:
            dimensions_summary[str(d)] = {
                "dimension": d,
                "solved": False,
                "record_norm": None,
                "target_strict_less_than": None,
                "approx_factor": None,
                "seed": None,
                "subm_date": None,
                "contestant": None,
                "algorithm": None,
                "position": None,
                "solution_id": None,
                "num_entries": 0,
            }
            continue

        # Sort by (euclidean_norm ASC, approx_factor ASC, position ASC)
        entries_sorted = sorted(
            entries,
            key=lambda r: (r["euclidean_norm"], r["approx_factor"], r["position"]),
        )
        best = entries_sorted[0]
        dimensions_summary[str(d)] = {
            "dimension": d,
            "solved": True,
            "record_norm": best["euclidean_norm"],
            "safe_target_norm_upper": best["euclidean_norm"] - 0.5,
            "approx_factor": best["approx_factor"],
            "seed": best["seed"],
            "subm_date": best["subm_date"],
            "contestant": best["contestant"],
            "algorithm": best["algorithm"],
            "position": best["position"],
            "solution_id": best["solution_id"],
            "num_entries": len(entries),
            "notes_preview": best["notes"][:240],
        }

    # Rank weak solved/unsolved targets in [min_dim, max_dim] by highest approx_factor
    solved_targets = [
        v for v in dimensions_summary.values() if v["solved"]
    ]
    weakest_by_af = sorted(
        solved_targets,
        key=lambda x: (-x["approx_factor"], x["dimension"]),
    )

    return {
        "synced_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_url": HALL_OF_FAME_URL,
        "total_hof_entries_parsed": len(all_rows),
        "global_max_solved_dimension": max(r["dimension"] for r in all_rows),
        "range": {"min_dim": min_dim, "max_dim": max_dim},
        "dimensions": dimensions_summary,
        "weakest_targets_ranked": [
            {
                "dimension": t["dimension"],
                "record_norm": t["record_norm"],
                "approx_factor": t["approx_factor"],
                "seed": t["seed"],
                "subm_date": t["subm_date"],
            }
            for t in weakest_by_af
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync SVP Challenge Hall of Fame leaderboard.")
    parser.add_argument("--min-dim", type=int, default=118)
    parser.add_argument("--max-dim", type=int, default=175)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "state" / "leaderboard_targets.json",
    )
    parser.add_argument("--check-dim", type=int, default=None, help="Print record for specific dim")
    args = parser.parse_args()

    html = fetch_hall_of_fame_html()
    data = parse_hall_of_fame(html, min_dim=args.min_dim, max_dim=args.max_dim)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    solved_cnt = sum(1 for v in data["dimensions"].values() if v["solved"])
    unsolved_dims = [int(k) for k, v in data["dimensions"].items() if not v["solved"]]
    print(
        f"[OK] Synced {data['total_hof_entries_parsed']} HoF rows -> {args.out} "
        f"(dims {args.min_dim}..{args.max_dim}: {solved_cnt} solved, {len(unsolved_dims)} unsolved)"
    )
    if unsolved_dims:
        print(f"[INFO] Unsolved dimensions in {args.min_dim}..{args.max_dim}: {unsolved_dims}")

    if args.check_dim is not None:
        info = data["dimensions"].get(str(args.check_dim))
        print(json.dumps(info, indent=2, ensure_ascii=False))
    else:
        print("\nTop 15 highest Approx. Factor (weakest) solved dimensions in 118..175:")
        for item in data["weakest_targets_ranked"][:15]:
            print(
                f"  dim={item['dimension']:3d} | norm={item['record_norm']:4d} | "
                f"AF={item['approx_factor']:.5f} | seed={item['seed']} | date={item['subm_date']}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
