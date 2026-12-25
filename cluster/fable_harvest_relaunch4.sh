#!/usr/bin/env bash
# fable_harvest_relaunch4.sh NODE SLOT CORES SCANSTART "TARGETS" [now|boundary]  -- 2026-12-24 bench rollout relauncher.
#   Relaunches ONE harvest slot on the production tree (/opt/svp_stack) at a true seed boundary (the slot's last log line is
#   the seed-final [DONE #N/N] / BLITZ_EARLY_ROTATE / CANDIDATE_BLITZ line and no new START_BLITZ yet, i.e. the next seed is
#   still in gen/LLL/BKZ -> nothing is lost from the seed list), skipping every seed this slot already started.
#   Differences from relaunch3: production tree (relaunch3 defaults to the removed g6k-gpu-qi tree and TOP_REPEATS=2),
#   no pkill -f (anchored pgrep on the slot's own python cmdline), extra flags via EXTRA_FLAGS env.
#   Run it detached so the wait survives ssh drops:
#     tmux new-session -d -s svp_roll_a "bash /opt/svp_work/fable_harvest_relaunch4.sh Node-01 a 0,1,2,6,7,8 730000 '126:2775:107,129:2818:110' boundary"
set -u
NODE=$1; S=$2; CORES=$3; SS=$4; TG=$5; MODE=${6:-boundary}; W=/opt/svp_work; CL=$W/fable_chain.log; L=$W/$S/campaign.log
COMMON="--scan-count 5500 --max-seeds-per-dim 40 --top-repeats ${TOP_REPEATS:-1} --skip-final-down-sieve --up-lift-off --final-pump-boost --threads 6 ${EXTRA_FLAGS:-}"
PID=$(pgrep -o -f "^python -u /opt/svp_stack/tools/remote_fast_blitz.py --node-id ${NODE}${S} ")  # -o: the parent (prescan mp.Pool children share its cmdline)
if [ "$MODE" = "boundary" ] && [ -n "$PID" ]; then
  echo "[RELAUNCH4 $(date -u +%FT%TZ)] ${NODE}${S} pid=$PID waiting for seed boundary" >> $CL
  until T=$(tail -n 2 "$L"); echo "$T" | grep -qE '\[DONE #([0-9]+)/\1\]|BLITZ_EARLY_ROTATE|CANDIDATE_BLITZ' && ! echo "$T" | grep -q START_BLITZ; do sleep 5; done
fi
if [ -n "$PID" ]; then kill -TERM "$PID"; sleep 5; kill -0 "$PID" 2>/dev/null && kill -KILL "$PID"; fi
tmux kill-session -t =svp_$S 2>/dev/null
SKIP=$(grep -oE "START_BLITZ\] ${NODE}${S} \| dim=[0-9]+ seed=[0-9]+" $L 2>/dev/null | grep -oE "seed=[0-9]+" | cut -d= -f2 | sort -u | tr '\n' ',' | sed 's/,$//')
mkdir -p $W/$S
tmux new-session -d -s svp_$S "bash -lc 'source /opt/svp_stack/activate.sh && export OMP_NUM_THREADS=1 && exec taskset -c $CORES python -u /opt/svp_stack/tools/remote_fast_blitz.py --node-id ${NODE}${S} --targets $TG --scan-start $SS $COMMON --skip-seeds \"$SKIP\" --work-dir $W/$S >> $L 2>&1'"
echo "[RELAUNCH4 $(date -u +%FT%TZ)] ${NODE}${S} relaunched: $TG cores=$CORES ss=$SS extra=[${EXTRA_FLAGS:-}] skip=[$SKIP] md5=$(md5sum /opt/svp_stack/tools/remote_fast_blitz.py | cut -c1-32)" >> $CL
sleep 20; echo "[RELAUNCH4 $(date -u +%FT%TZ)] ${NODE}${S} running: $(pgrep -fc "^python -u /opt/svp_stack/tools/remote_fast_blitz.py --node-id ${NODE}${S} ")" >> $CL
tail -n 3 $CL | cut -c1-220
