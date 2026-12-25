#!/usr/bin/env python3
"""
Verified Hall of Fame Submission Tool for latticechallenge.org/svp-challenge/submission.php.
Enforces:
  1. Live halloffame.php refresh (confirms candidate strictly beats current live record - 0.5).
  2. Read-only tools/verify_vector.py mathematical audit (exit code 0) against official basis.
  3. Standard participant identity (Jackson Tai / <contact-email-redacted>) and
     https://github.com/JacksonTai2007 on Line 1 of Optional Notes.
"""

from __future__ import annotations

import os
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
SYNC_SCRIPT = ROOT_DIR / "tools" / "sync_leaderboard.py"
FETCH_SCRIPT = ROOT_DIR / "tools" / "fetch_lattice.py"
VERIFY_SCRIPT = ROOT_DIR / "tools" / "verify_vector.py"
LEADERBOARD_JSON = ROOT_DIR / "state" / "leaderboard_targets.json"

SUBMISSION_URL = "https://www.latticechallenge.org/svp-challenge/submission.php"
PARTICIPANT_NAME = os.environ.get("SVP_PARTICIPANT_NAME", "")
PARTICIPANT_EMAIL = os.environ.get("SVP_PARTICIPANT_EMAIL", "")
GITHUB_URL = os.environ.get("SVP_PARTICIPANT_URL", "")


def parse_win_file(win_path: Path) -> dict:
    text = win_path.read_text(encoding="utf-8")
    dim_m = re.search(r"^Dimension\s*:\s*(\d+)", text, re.M)
    seed_m = re.search(r"^Random Seed\s*:\s*(\d+)", text, re.M)
    vec_m = re.search(r"^(\[[-0-9\s]+\])\s*$", text, re.M)
    notes_m = re.search(
        r"^Optional Notes\s*:\s*\n(.*?)\n\nVector \(copy single line",
        text,
        re.M | re.S,
    )
    if not (dim_m and seed_m and vec_m and notes_m):
        raise ValueError(f"Could not parse required fields from {win_path}")
    notes = notes_m.group(1).strip()
    if GITHUB_URL.lower() not in notes.lower():
        notes = f"{GITHUB_URL}\n{notes}"
    return {
        "dim": int(dim_m.group(1)),
        "seed": int(seed_m.group(1)),
        "vector": vec_m.group(1).strip(),
        "notes": notes,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify and submit a WIN_*.txt package to SVP Challenge HoF.")
    ap.add_argument("win_file", type=Path, help="Path to state/hall_of_fame_ready/WIN_*.txt")
    ap.add_argument("--dry-run", action="store_true", help="Run live verification without POSTing to submission.php")
    args = ap.parse_args()

    pkg = parse_win_file(args.win_file)
    dim, seed, vec_str, notes = pkg["dim"], pkg["seed"], pkg["vector"], pkg["notes"]

    # 1. Refresh live Hall of Fame
    subprocess.run([sys.executable, str(SYNC_SCRIPT)], check=True, timeout=90)
    lb = json.loads(LEADERBOARD_JSON.read_text(encoding="utf-8"))
    live_entry = lb["dimensions"][str(dim)]
    live_record = int(live_entry["record_norm"])

    # 2. Ensure official basis & run read-only verify_vector.py
    basis_path = ROOT_DIR / "state" / "lattices" / f"svpchallengedim{dim}seed{seed}.txt"
    if not basis_path.exists() or basis_path.stat().st_size < 1000:
        subprocess.run([sys.executable, str(FETCH_SCRIPT), "--dim", str(dim), "--seed", str(seed)], check=True, timeout=180)

    ver = subprocess.run(
        [
            sys.executable,
            str(VERIFY_SCRIPT),
            "--basis",
            str(basis_path),
            "--vec",
            vec_str,
            "--dim",
            str(dim),
            "--record",
            str(live_record),
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if ver.returncode != 0:
        print(f"[ABORT] verify_vector.py failed against live record {live_record}:\n{ver.stdout}\n{ver.stderr}", file=sys.stderr)
        return 1

    vdata = json.loads(ver.stdout)
    print(f"[VERIFIED] dim={dim} seed={seed} exact_norm={vdata['exact_norm']} < {live_record - 0.5}")
    print(f"[IDENTITY] name={PARTICIPANT_NAME!r}, email={PARTICIPANT_EMAIL!r}")
    print(f"[NOTES]\n{notes}\n")

    if args.dry_run:
        print("[DRY_RUN] Skipping HTTP POST.")
        return 0

    files = {
        "vector": (None, vdata["formatted_submission_vector"]),
        "dimension": (None, str(dim)),
        "seed": (None, str(seed)),
        "name": (None, PARTICIPANT_NAME),
        "email": (None, PARTICIPANT_EMAIL),
        "algorithm2": (None, "on"),
        "algorithm3": (None, "on"),
        "notes": (None, notes),
        "sent": (None, "true"),
    }
    resp = requests.post(SUBMISSION_URL, files=files, timeout=60)
    resp.raise_for_status()
    print(f"[HTTP {resp.status_code}] Response check:")
    for marker in ("Congratulations", "enters the SVP-Challenge", "error", "Error", "short", "norm"):
        for line in resp.text.splitlines():
            if marker in line:
                print(" ", re.sub(r"<[^>]+>", " ", line).strip())
                break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
