#!/usr/bin/env bash
# fable_harvest_relaunch_qi.sh NODE SLOT [now|boundary] -- restart one harvest slot on the qi_overlap tree (G6K_QI_OVERLAP=1),
# same target list as fable_harvest_launch.sh, skipping seeds this slot already started (from its campaign.log).
set -u
NODE=$1; S=$2; MODE=${3:-boundary}; W=/opt/svp_work; CL=$W/fable_chain.log; TREE=${TREE:-/opt/svp_stack/g6k-gpu-qi}
case "$NODE:$S" in
  Node-06:a) TG="129:2818:110,127:2790:108,130:2812:111"; SS=510000; CORES=0,1,2,6,7,8 ;;
  Node-06:b) TG="134:2876:114,126:2775:107,133:2852:113"; SS=610000; CORES=3,4,5,9,10,11 ;;
  Node-01:a) TG="122:2704:103,124:2743:105,129:2818:110"; SS=710000; CORES=0,1,2,6,7,8 ;;
  Node-01:b) TG="125:2753:106,139:2942:118,127:2790:108"; SS=810000; CORES=3,4,5,9,10,11 ;;
  *) echo "unknown $NODE:$S"; exit 2 ;;
esac
TG=${TG_OVERRIDE:-$TG}; SS=${SS_OVERRIDE:-$SS}
[ -f $TREE/kernel/libG6K.so ] || { echo "no tree $TREE"; exit 3; }
LOG=$W/$S/campaign.log
if [ "$MODE" = "boundary" ]; then
  N0=$(grep -c START_BLITZ $LOG 2>/dev/null || echo 0)
  echo "[QI_RELAUNCH $(date -u +%FT%TZ)] ${NODE}$S waiting for seed boundary (START_BLITZ now $N0)" >> $CL
  while [ "$(grep -c START_BLITZ $LOG 2>/dev/null || echo 0)" -le "$N0" ]; do sleep 10; done
fi
SKIP=$(grep -oE "START_BLITZ\] ${NODE}$S \| dim=[0-9]+ seed=[0-9]+" $LOG 2>/dev/null | grep -oE "seed=[0-9]+" | cut -d= -f2 | sort -u | tr '\n' ',' | sed 's/,$//')
tmux kill-session -t =svp_$S 2>/dev/null; pkill -TERM -f "remote_fast_blitz.py --node-id ${NODE}$S " 2>/dev/null; sleep 3; pkill -KILL -f "remote_fast_blitz.py --node-id ${NODE}$S " 2>/dev/null
COMMON="--scan-count 5500 --max-seeds-per-dim 40 --top-repeats ${TOP_REPEATS:-2} --skip-final-down-sieve --up-lift-off --final-pump-boost --threads 6"
tmux new-session -d -s svp_$S "bash -lc 'source /opt/svp_stack/activate.sh && export PYTHONPATH=$TREE && export LD_LIBRARY_PATH=$TREE/kernel:\$LD_LIBRARY_PATH && export G6K_QI_OVERLAP=1 && export OMP_NUM_THREADS=1 && exec taskset -c $CORES python -u /opt/svp_stack/tools/remote_fast_blitz.py --node-id ${NODE}$S --targets $TG --scan-start $SS $COMMON --skip-seeds \"$SKIP\" --work-dir $W/$S >> $W/$S/campaign.log 2>&1'"
echo "[QI_RELAUNCH $(date -u +%FT%TZ)] ${NODE}$S relaunched on $TREE (overlap=1): $TG skip=[$SKIP]" >> $CL
sleep 25; echo "[QI_RELAUNCH $(date -u +%FT%TZ)] ${NODE}$S tree check: $(tr '\0' ' ' < /proc/$(pgrep -f "remote_fast_blitz.py --node-id ${NODE}$S " | head -n 1)/environ 2>/dev/null | grep -oE 'PYTHONPATH=[^ ]+' | head -n 1)" >> $CL
tail -n 3 $CL | cut -c1-200
