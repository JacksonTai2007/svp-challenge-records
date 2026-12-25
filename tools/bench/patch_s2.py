#!/usr/bin/env python3
"""patch_s2.py FILE -- S2 patch for a COPY of remote_fast_blitz.py:
   (1) build_blitz_schedule: near the top step down from msd in strides of BLITZ_TOP_STEP (default 3; 0 = legacy +2/+1 rule)
   (2) BLITZ_EARLY_ROTATE disabled unless env BLITZ_EARLY_ROTATE=1
   Exact-string replacement, each anchor must occur exactly once; self-verifies the new schedules."""
import os, sys
p = sys.argv[1]
src = open(p, encoding="utf-8").read()
OLD1 = '''def build_blitz_schedule(start_d: int, msd: int, top_repeats: int = 2) -> List[int]:
    d = max(60, min(start_d, msd))
    seq: List[int] = []
    while d < msd:
        seq.append(d)
        if d < 96:
            d = min(msd, d + 6)
        elif d < 106:
            d = min(msd, d + 4)
        elif d < msd - 2:
            d = min(msd, d + 2)
        else:
            d = min(msd, d + 1)
    for _ in range(max(1, top_repeats)):
        seq.append(msd)
    return seq
'''
NEW1 = '''def build_blitz_schedule(start_d: int, msd: int, top_repeats: int = 2) -> List[int]:
    # S2: top pumps step down from msd in strides of BLITZ_TOP_STEP (default 3) -> no msd-1 / msd-2 pumps;
    # BLITZ_TOP_STEP=0 restores the legacy +6/+4/+2/+1 rule.
    top_step = int(os.environ.get("BLITZ_TOP_STEP", "3"))
    d = max(60, min(start_d, msd))
    seq: List[int] = []
    if top_step > 0:
        low = [x for x in (76, 82, 88, 94, 100, 104) if d <= x < msd]
        tops: List[int] = []
        t = msd - top_step
        while t > 104:
            tops.append(t)
            t -= top_step
        tops.reverse()
        cut = (tops[0] - 2) if tops else (msd - 2)
        seq = [x for x in low if x <= cut] + tops
    else:
        while d < msd:
            seq.append(d)
            if d < 96:
                d = min(msd, d + 6)
            elif d < 106:
                d = min(msd, d + 4)
            elif d < msd - 2:
                d = min(msd, d + 2)
            else:
                d = min(msd, d + 1)
    for _ in range(max(1, top_repeats)):
        seq.append(msd)
    return seq
'''
OLD2 = '            if stagnant_high >= 2 and d_cur >= msd - 2:\n'
NEW2 = '            if os.environ.get("BLITZ_EARLY_ROTATE", "0") == "1" and stagnant_high >= 2 and d_cur >= msd - 2:  # S2: off by default\n'
for old, new, tag in ((OLD1, NEW1, "build_blitz_schedule"), (OLD2, NEW2, "EARLY_ROTATE")):
    n = src.count(old)
    if n != 1:
        sys.exit(f"ANCHOR {tag} found {n} times (expected 1) -- file is not the expected production copy, aborting")
    src = src.replace(old, new)
open(p, "w", encoding="utf-8", newline="\n").write(src)
# self-check: exec only the new function (no g6k imports) and print schedules
ns = {"os": os, "List": list}
exec(NEW1, ns)
f = ns["build_blitz_schedule"]
exp = {107: [76, 82, 88, 94, 100, 104, 107], 109: [76, 82, 88, 94, 100, 104, 106, 109],
       110: [76, 82, 88, 94, 100, 104, 107, 110], 113: [76, 82, 88, 94, 100, 104, 107, 110, 113],
       114: [76, 82, 88, 94, 100, 105, 108, 111, 114], 116: [76, 82, 88, 94, 100, 104, 107, 110, 113, 116],
       119: [76, 82, 88, 94, 100, 104, 107, 110, 113, 116, 119]}
ok = True
for msd, want in exp.items():
    got = f(76, msd, 1)
    ok &= (got == want)
    print(f"msd={msd}: {got} {'OK' if got == want else 'MISMATCH want ' + str(want)}")
os.environ["BLITZ_TOP_STEP"] = "0"
print("legacy(109):", f(76, 109, 1), "resume(104,109):", f(104, 109, 1))
print("PATCH_S2", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
