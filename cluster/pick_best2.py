#!/usr/bin/env python
"""pick_best2.py RECORD MSD path1 [path2 ...] -> prints the basis path with the highest p_succ_msd_r43 at MSD (ties -> first).
Scores with fable_checkpoint_audit (exact GH, R2=4/3) against RECORD-0.5. Logs one line per candidate to stderr."""
import sys, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fable_checkpoint_audit as FA
rec = float(sys.argv[1]); msd = int(sys.argv[2]); best = None
for p in sys.argv[3:]:
    try:
        rows = FA.parse_rows(Path(p).read_text(encoding="utf-8").replace("\r\n", "\n"))
        rr = FA.gso_profile(rows)
        ps = {d: FA.success_prob(rr, d, rec - 0.5, 4.0/3.0, True)[0] for d in (132, msd)}
        print(f"[PICK_BEST2] {Path(p).name}: b1={math.sqrt(rr[0]):.1f} rec={rec:.0f} " + " ".join(f"p{d}={v:.4f}" for d, v in ps.items()), file=sys.stderr)
        if best is None or ps[msd] > best[0] + 1e-9: best = (ps[msd], p)
    except Exception as e:
        print(f"[PICK_BEST2] {p}: error {e}", file=sys.stderr)
print(best[1] if best else sys.argv[3])
