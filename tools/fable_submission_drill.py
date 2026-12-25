#!/usr/bin/env python3
"""
Fable audit helper: OFFLINE end-to-end drill of the Phase-6 submission chain
(cluster/mission_daemon.audit_and_package_win -> tools/verify_vector.py -> WIN_*.txt ->
 mission_daemon.count_verified_winning_dimensions).

Everything is redirected into a temp directory: state/, hall_of_fame_ready/, leaderboard json and the
network scripts (sync_leaderboard.py / fetch_lattice.py) are replaced by stubs, so NOTHING under
state/ is written and no remote node is touched.  verify_vector.py itself is executed unmodified.

Candidate = row 0 of state/checkpoints/ckpt_dim151_seed151.mat (a true lattice vector, norm ~5408)
against a FAKE record of 6000 so the strict norm check passes and the exact Z-membership path runs.
Official basis (151, seed 151) must be present in %TEMP%/fable_official_bases (fetched by
tools/fable_checkpoint_audit.py) or it is fetched here into that temp cache.
"""
from __future__ import annotations

import json
import math
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cluster"))
sys.path.insert(0, str(ROOT / "tools"))
import mission_daemon as md  # noqa: E402
from fetch_lattice import fetch_from_online_generator  # noqa: E402

DIM, SEED, FAKE_RECORD = 151, 151, 6000


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="fable_drill_"))
    (tmp / "lattices").mkdir()
    (tmp / "hof").mkdir()
    cache = Path(tempfile.gettempdir()) / "fable_official_bases"
    cache.mkdir(exist_ok=True)
    src_basis = cache / f"svpchallengedim{DIM}seed{SEED}.txt"
    if not src_basis.exists():
        src_basis.write_text(fetch_from_online_generator(DIM, SEED), encoding="utf-8", newline="\n")

    # --- candidate vector: row 0 of the real checkpoint -------------------------------------------
    ck = (ROOT / "state" / "checkpoints" / f"ckpt_dim{DIM}_seed{SEED}.mat").read_text(encoding="utf-8")
    row0 = [int(t) for t in re.findall(r"\[([^\[\]]+)\]", ck.strip())[0].split()]
    sq = sum(x * x for x in row0)
    print(f"candidate: dim={DIM} seed={SEED} |v|={math.sqrt(sq):.3f} sq={sq} (fake record {FAKE_RECORD})")

    # --- fake leaderboard + stubs ----------------------------------------------------------------
    lb = json.loads((ROOT / "state" / "leaderboard_targets.json").read_text(encoding="utf-8"))
    lb["dimensions"][str(DIM)]["record_norm"] = FAKE_RECORD
    (tmp / "lb.json").write_text(json.dumps(lb), encoding="utf-8")
    (tmp / "noop_sync.py").write_text("import sys\nsys.exit(0)\n", encoding="utf-8")
    dst = tmp / "lattices" / f"svpchallengedim{DIM}seed{SEED}.txt"
    (tmp / "copy_fetch.py").write_text(
        "import shutil, sys\nshutil.copy(sys.argv[-1], sys.argv[-2])\n", encoding="utf-8"
    )
    # mission_daemon calls FETCH_SCRIPT with [--dim, d, --seed, s]; our stub copies src->dst using trailing args.
    # Simplest robust stub: ignore argv, copy fixed paths.
    (tmp / "copy_fetch.py").write_text(
        f"import shutil\nshutil.copy(r'{src_basis}', r'{dst}')\n", encoding="utf-8"
    )

    md.STATE_DIR = tmp
    md.HOF_READY_DIR = tmp / "hof"
    md.LEADERBOARD_JSON = tmp / "lb.json"
    md.SYNC_SCRIPT = tmp / "noop_sync.py"
    md.FETCH_SCRIPT = tmp / "copy_fetch.py"

    cand = {
        # exactly the keys RecordWatcher._register_vec writes to candidates_breaking_record.jsonl
        "updated_at_utc": "2026-12-20T00:00:00+00:00", "t": time.time(), "tag": "drill",
        "node_id": "Node-05", "dim": DIM, "seed": SEED, "record_norm": FAKE_RECORD,
        "best_sq_norm": sq, "best_exact_norm": math.sqrt(sq), "record_broken": True,
        "best_vector_str": "[" + " ".join(str(x) for x in row0) + "]",
    }
    t0 = time.time()
    win = md.audit_and_package_win("Node-05", cand, "NVIDIA A100-SXM4-40GB")
    t_audit = time.time() - t0
    print(f"\naudit_and_package_win -> {win}  ({t_audit:.1f} s incl. verify_vector.py)")
    if win is None:
        print("DRILL FAILED: audit returned None")
        return 1
    text = win.read_text(encoding="utf-8")
    vm = re.search(r"(\[[-+\d\s]+\])", text)
    print("first bracket group in report == vector:", vm is not None and vm.group(1) == cand["best_vector_str"])
    print("filename:", win.name, "| regex match:", bool(md.re.match(r"WIN_dim(\d+)_seed(\d+)_norm(\d+)_node", win.name)))

    t0 = time.time()
    n, dims, files = md.count_verified_winning_dimensions()
    print(f"count_verified_winning_dimensions -> {n} {sorted(dims)} {[f.name for f in files]} ({time.time()-t0:.1f} s re-verify)")
    print(f"\n[TEMP DIR] {tmp}  (safe to delete)")
    return 0 if n == 1 else 1


if __name__ == "__main__":
    sys.exit(main())
