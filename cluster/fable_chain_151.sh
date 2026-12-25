#!/usr/bin/env bash
# fable_chain_151.sh NODE [WAIT_PID] -- soft-record chain for dim 151 (rec 3242? no: 151 rec 3128) on an 83.5 GiB / A100-40GB node.
#   per attempt: remote_fast_blitz preprocessing of ONE new small-p seed to MSD PRE (default 112, ~45 min incl. BKZ-60)
#                -> remote_gpu_solver.py --direct-msd single pump to MSD (default 128, ~4.5 h) from the blitz checkpoint.
#   Stops when the VM uptime leaves less than ATT_MIN minutes before the 24 h wall. WAIT_PID: wait for a running solver first.
set -u
NODE=${1:-Node-06}; WAIT_PID=${2:-}
DIM=${DIM:-151}; REC=${REC:-3128}; MSD=${MSD:-128}; PRE=${PRE:-112}; DH=${DH:-$((DIM-MSD))}; ATT_MIN=${ATT_MIN:-340}
W=/opt/svp_work; LOG=$W/campaign.log; CL=$W/fable_chain.log; SS=${SS:-536000}
source /opt/svp_stack/activate.sh; export OMP_NUM_THREADS=1
RAMLIM=$(awk '/MemTotal/{printf "%.0f", $2/1048576*0.885}' /proc/meminfo)
left() { awk '{printf "%d", (24*3600 - $1)/60 - 15}' /proc/uptime; }
solved() { grep -q "\"dim\": $DIM" $W/candidates_breaking_record.jsonl 2>/dev/null; }
done_seeds() { grep -oE "dim=$DIM seed=[0-9]+" $LOG 2>/dev/null | grep -oE "[0-9]+$" | sort -u | tr '\n' ',' | sed 's/,$//'; grep -oE "dim=$DIM s=[0-9]+" $LOG 2>/dev/null | grep -oE "[0-9]+$" | sort -u | tr '\n' ',' | sed 's/,$//'; }
echo "[CHAIN151 $(date -u +%FT%TZ)] start on $NODE dim=$DIM rec=$REC msd=$MSD pre=$PRE dh=$DH ramlim=${RAMLIM}G left=$(left)min wait_pid=${WAIT_PID:-none}" >> $CL
if [ -n "$WAIT_PID" ]; then while [ -d /proc/$WAIT_PID ]; do sleep 20; done; echo "[CHAIN151 $(date -u +%FT%TZ)] previous solver $WAIT_PID exited" >> $CL; fi
for attempt in 1 2 3 4 5 6 7 8; do
  solved && { echo "[CHAIN151 $(date -u +%FT%TZ)] dim $DIM candidate present -> stop" >> $CL; break; }
  L=$(left); [ $L -ge $ATT_MIN ] || { echo "[CHAIN151 $(date -u +%FT%TZ)] left=${L}min < $ATT_MIN -> stop" >> $CL; break; }
  SKIP=$(done_seeds | tr '\n' ',' | sed 's/,,*/,/g; s/^,//; s/,$//')
  echo "[CHAIN151 $(date -u +%FT%TZ)] attempt=$attempt preprocessing one seed to MSD $PRE (skip=[$SKIP])" >> $CL
  N0=$(grep -c "START_BLITZ" $LOG 2>/dev/null || echo 0)
  taskset -c 0-11 python -u /opt/svp_stack/tools/remote_fast_blitz.py --node-id $NODE --targets ${DIM}:${REC}:${PRE} --scan-start $SS --scan-count 5500 \
    --max-seeds-per-dim 1 --top-repeats 1 --skip-final-down-sieve --up-lift-off --threads 12 --skip-seeds "$SKIP" --work-dir $W >> $LOG 2>&1
  SEED=$(grep -E "START_BLITZ.*dim=$DIM seed=" $LOG | tail -n 1 | grep -oE "seed=[0-9]+" | cut -d= -f2)
  CK=$W/blitz_dim${DIM}/ckpt_dim${DIM}_seed${SEED}.mat
  [ -n "$SEED" ] && [ -f "$CK" ] || { echo "[CHAIN151 $(date -u +%FT%TZ)] no checkpoint for seed '$SEED' -> stop" >> $CL; break; }
  solved && break
  L=$(left); [ $L -ge $((ATT_MIN-50)) ] || { echo "[CHAIN151 $(date -u +%FT%TZ)] left=${L}min after preprocessing -> stop" >> $CL; break; }
  REL=$W/relay${DIM}_s${SEED}.mat; cp -f "$CK" $REL
  echo "[CHAIN151 $(date -u +%FT%TZ)] attempt=$attempt direct pump seed=$SEED MSD=$MSD dh=$DH src_md5=$(md5sum $REL | cut -c1-12) left=${L}min" >> $CL
  T0=$(date -u +%s)
  taskset -c 0-11 python -u /opt/svp_stack/tools/remote_gpu_solver.py --node-id $NODE --targets ${DIM}:${REC}:${MSD}:${SEED} --resume-mat $REL --direct-msd \
    --start-sieve-dim $MSD --top-repeats 1 --skip-final-down-sieve --dh-dim $DH --up-lift-off --ram-limit-gb ${RAMLIM}.0 --max-stagnant-pumps 3 --threads 12 --work-dir $W >> $LOG 2>&1
  echo "[CHAIN151 $(date -u +%FT%TZ)] attempt=$attempt exited rc=$? after $(( ($(date -u +%s)-T0)/60 ))min | $(grep -E 'DONE #' $LOG | tail -n 1 | cut -c1-120)" >> $CL
done
echo "[CHAIN151 $(date -u +%FT%TZ)] chain finished" >> $CL
