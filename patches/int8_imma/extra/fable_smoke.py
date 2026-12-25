#!/usr/bin/env python
"""Smoke test for the int8-storage G6K build: pump a random 90-dim q-ary lattice on the GPU and report norms + overflow counter.
Run with PYTHONPATH/LD_LIBRARY_PATH pointing at either tree; compare outputs."""
import sys, time, math
from fpylll import IntegerMatrix, LLL, GSO
from g6k import Siever, SieverParams
from g6k.algorithms.pump import pump
from g6k.utils.stats import dummy_tracer
import g6k as g6kmod
n = int(sys.argv[1]) if len(sys.argv) > 1 else 90
f = int(sys.argv[2]) if len(sys.argv) > 2 else 20
A = IntegerMatrix.random(n, "qary", k=n//2, bits=30, int_type="long")
LLL.reduction(A)
params = SieverParams(threads=4, gpus=1, streams_per_thread=1, default_sieve="gpu", gauss_crossover=40,
                      gpu_bucketer="bgj1", gpu_triple=True, multi_bucket=4, max_nr_buckets=65536,
                      saturation_ratio=0.375, saturation_radius=4.0/3.0, db_size_base=math.sqrt(4.0/3.0), db_size_factor=2.77,
                      otf_lift=True, lift_radius=1.8, dh_min=60, dh_dim=16, dh_vecs=32, dh_acceptance=5e-6, dh_dim4free=18)
g6k = Siever(A, params, seed=1337)
r00 = g6k.M.get_r(0, 0)
t0 = time.time()
pump(g6k, dummy_tracer, 0, n, f, down_sieve=False, verbose=False)
dt = time.time() - t0
r00b = g6k.M.get_r(0, 0)
ovf = g6k.xt_overflow_count() if hasattr(g6k, "xt_overflow_count") else "n/a"
print(f"SMOKE n={n} f={f} tree={g6kmod.__file__.split('/')[3]} | r0 before={math.sqrt(r00):.1f} after={math.sqrt(r00b):.1f} | db={g6k.db_size()} | dt={dt:.1f}s | xt_overflows={ovf}")
