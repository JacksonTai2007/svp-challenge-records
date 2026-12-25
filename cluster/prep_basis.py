#!/usr/bin/env python
"""prep_basis.py DIM SEED BETA OUT.mat -- official lattice (svp_gen_ntl930) -> LLL -> progressive BKZ up to BETA (fpylll, 2 loops each)
-> write the reduced basis in fplll [[...]] format for local p_succ_msd_r43 scoring (fable_checkpoint_audit)."""
import sys, subprocess, time
from fpylll import IntegerMatrix, LLL, BKZ, GSO, FPLLL
from fpylll.algorithms.bkz2 import BKZReduction
dim, seed, beta, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
txt = subprocess.check_output(["/opt/svp_stack/local/bin/svp_gen_ntl930", "--dim", str(dim), "--seed", str(seed)], text=True)
rows = [[int(x) for x in line.replace('[', ' ').replace(']', ' ').split()] for line in txt.splitlines()]
rows = [r for r in rows if r]
A = IntegerMatrix.from_matrix(rows)
FPLLL.set_random_seed(20261222)
t0 = time.time(); LLL.reduction(A)
M = GSO.Mat(A, float_type="dd" if dim >= 149 else "long double"); M.update_gso()
bkz = BKZReduction(M)
for b in [20, 30, 40, 50, 60, 70]:
    if b > beta: break
    bkz(BKZ.Param(block_size=b, strategies=BKZ.DEFAULT_STRATEGY, max_loops=2, flags=BKZ.MAX_LOOPS | BKZ.GH_BND))
    print(f"[PREP] dim={dim} seed={seed} bkz-{b} done at {time.time()-t0:.0f}s b1={M.get_r(0,0)**0.5:.1f}", flush=True)
with open(out, "w") as f:
    f.write("[" + "\n".join("[" + " ".join(str(A[i, j]) for j in range(dim)) + "]" for i in range(dim)) + "]\n")
print(f"[PREP] wrote {out} in {time.time()-t0:.0f}s", flush=True)
