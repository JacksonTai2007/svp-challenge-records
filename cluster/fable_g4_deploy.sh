#!/usr/bin/env bash
# fable_g4_deploy.sh <Node-ID>  -- run LOCALLY (Git Bash) after `register_tokens()` + `deploy_node_stack()` finished for a Colab G4
# runtime (RTX PRO 6000 Blackwell = sm_120). deploy_node_stack installs the sm_80 binaries, which cannot run on sm_120, so this
# rebuilds the G6K kernel + Cython module on the node for sm_120 with all 48 cores, then runs a 1-minute GPU smoke test.
set -u
NODE=${1:?Node-ID}
CFG="$(cd "$(dirname "$0")" && pwd)/ssh_config"
ssh -F "$CFG" -o ConnectTimeout=30 -T "$NODE" bash -s <<'REMOTE'
set -u
source /opt/svp_stack/activate.sh
echo "[G4] host: $(nproc) cores, $(awk '/MemTotal/{printf "%.1f GiB", $2/1048576}' /proc/meminfo), $(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader)"
nvcc --version | tail -n 2
cd /opt/svp_stack/g6k-gpu
J=$(nproc)
make -C kernel clean >/dev/null 2>&1
echo "[G4] compiling kernel for sm_120 with -j$J ..."
make -C kernel -j"$J" SMS=120 2>&1 | grep -E "error|warning: .*deprecated|nvcc fatal" | head -n 20
ls -la kernel/libG6K.so && echo "MADVISE_COUNT=$(grep -ac madvise kernel/libG6K.so)"
echo "[G4] rebuilding Cython module ..."
python setup.py build_ext --inplace 2>&1 | grep -E "error|Error" | head -n 10
python - <<'PY'
import math, time
from fpylll import IntegerMatrix, LLL, BKZ, FPLLL
from fpylll.algorithms.bkz2 import BKZReduction
from g6k import Siever, SieverParams
from g6k.algorithms.pump import pump
from g6k.utils.stats import dummy_tracer
n, f = 100, 20
FPLLL.set_random_seed(20261221)
A = IntegerMatrix.random(n, "qary", k=n//2, bits=30, int_type="long"); LLL.reduction(A)
BKZReduction(A)(BKZ.Param(block_size=30, max_loops=4, flags=BKZ.MAX_LOOPS))
p = SieverParams(threads=16, gpus=1, streams_per_thread=1, default_sieve="gpu", gauss_crossover=40, gpu_bucketer="bgj1", gpu_triple=True,
                 multi_bucket=4, max_nr_buckets=65536, saturation_ratio=0.375, saturation_radius=4.0/3.0, db_size_base=math.sqrt(4.0/3.0),
                 db_size_factor=2.77, otf_lift=True, lift_radius=1.8, dh_min=60, dh_dim=16, dh_vecs=32, dh_acceptance=5e-6, dh_dim4free=18)
g = Siever(A, p, seed=1337); r0 = g.M.get_r(0,0); t0 = time.time()
pump(g, dummy_tracer, 0, n, f, down_sieve=False, verbose=False)
print(f"[G4 SMOKE] n={n} f={f} r0 {math.sqrt(r0):.1f} -> {math.sqrt(g.M.get_r(0,0)):.1f} db={g.db_size()} dt={time.time()-t0:.1f}s  (A100-40G reference: ~67578 in 55.6 s)")
PY
REMOTE
