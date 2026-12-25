#!/usr/bin/env bash
# qi_test.sh -- validate the qi_overlap build in /opt/svp_stack/g6k-gpu-qi while the harvest keeps running (nice 5, 6 threads like a slot).
#   1) KAT-A dim110 seed1 (legacy + overlap): exact SVP norm 2670.5204 must be reproduced (expect-norm-le 2670.6)
#   2) A/B at sieve dim 110 (dim130 f=20, blitz-like BKZ 24/44/60, same --seed): legacy vs overlap, then compare (min-n 100)
set -u
source /opt/svp_stack/activate.sh
export PYTHONPATH=/opt/svp_stack/g6k-gpu-qi
export LD_LIBRARY_PATH=/opt/svp_stack/g6k-gpu-qi/kernel:$LD_LIBRARY_PATH
export OMP_NUM_THREADS=1
QI=/opt/svp_work/qi; cd /opt/svp_stack/g6k-gpu-qi
T0=$(date -u +%s)
echo "[QI_TEST $(date -u +%FT%TZ)] start; tree=$(python3 -c 'import g6k,os;print(os.path.dirname(g6k.__file__))') madvise=$(grep -ac madvise /opt/svp_stack/g6k-gpu-qi/kernel/libG6K.so)"
for m in legacy overlap; do
  nice -n 5 python3 $QI/bench_qi_overlap.py --challenge-dim 110 --challenge-seed 1 --bkz 40 --blocksize 110 --dim4free 12 --down-sieve \
      --threads 6 --mode $m --expect-dim 110 --expect-seed 1 --expect-norm-le 2670.6 \
      --expect-g6k-dir /opt/svp_stack/g6k-gpu-qi --log $QI/kat110_$m.log > $QI/kat110_$m.out 2>&1
  echo "[QI_TEST $(date -u +%FT%TZ)] KAT-A $m rc=$? $(grep -h '"event": "kat"' $QI/kat110_$m.out $QI/kat110_$m.log 2>/dev/null | tail -n 1 | cut -c1-200)"
done
for m in legacy overlap; do
  nice -n 5 python3 $QI/bench_qi_overlap.py --challenge-dim 130 --challenge-seed 7 --bkz 24 --bkz 44 --bkz 60 --blocksize 130 --dim4free 20 \
      --threads 6 --mode $m --seed 1 --expect-g6k-dir /opt/svp_stack/g6k-gpu-qi --log $QI/ab_${m}_110.log > $QI/ab_${m}_110.out 2>&1
  echo "[QI_TEST $(date -u +%FT%TZ)] A/B $m rc=$? $(grep -h '"event": "done"' $QI/ab_${m}_110.out 2>/dev/null | tail -n 1 | cut -c1-220)"
done
python3 $QI/parse_gpu_sieve_log.py compare $QI/ab_legacy_110.log $QI/ab_overlap_110.log --min-n 100 2>&1 | tail -n 25
echo "[QI_TEST $(date -u +%FT%TZ)] finished in $(( ($(date -u +%s)-T0)/60 )) min"
