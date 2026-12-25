#!/usr/bin/env bash
# fable_chain_159_v4.sh NODE THREADS CORES -- 159-dim top-50 push at MSD 134 against the 2026-12-21 record 3242 (Pingzhi Li).
#   env: REC=3242 MSD=134 DH=25 TOP_REPEATS=1 ATT_MIN=560 (min minutes left before starting an attempt)
#        STAGES_CSV/EST_CSV optional pnj-BKZ stages (blocksize:jump:d4f / est minutes), run only if an attempt still fits after them
#        WAIT_FILE + WAIT_PATTERN: takeover at a blitz seed boundary -- wait until the regex matches in WAIT_FILE or a new
#        START_BLITZ line appears there; STOP_BLITZ=1 then stops tmux svp_a/svp_b and the blitz processes before the first attempt.
set -u
source /opt/svp_stack/activate.sh; export OMP_NUM_THREADS=1
NODE=${1:-Node-01}; THREADS=${2:-12}; CORES=${3:-0-11}
W=/opt/svp_work; E=$W/exp; LOG=$W/campaign.log; CL=$W/fable_chain.log; mkdir -p $E
REC=${REC:-3242}; MSD=${MSD:-134}; DH=${DH:-25}; TOP_REPEATS=${TOP_REPEATS:-1}; ATT_MIN=${ATT_MIN:-560}
BOOT=$(cat /opt/svp_node/boot_utc.txt 2>/dev/null || date -u +%FT%TZ)
WALL=$(( $(date -u -d "${BOOT/Z/}" +%s) + 23*3600 + 50*60 ))
STAGES=(); EST=()
[ -n "${STAGES_CSV:-}" ] && IFS="," read -r -a STAGES <<< "$STAGES_CSV"
[ -n "${EST_CSV:-}" ] && IFS="," read -r -a EST <<< "$EST_CSV"
CK=$W/ckpt_dim159_seed111.mat
RAMLIM=$(awk '/MemTotal/{printf "%.0f", $2/1048576*0.885}' /proc/meminfo)   # 167 GiB -> 148
left() { echo $(( (WALL - $(date -u +%s)) / 60 )); }
solved() { [ -f $W/SOLVED_DIM_159.flag ] || grep -q '"dim": 159' $W/candidates_breaking_record.jsonl 2>/dev/null; }
echo "[CHAIN4 $(date -u +%FT%TZ)] start on $NODE rec=$REC msd=$MSD dh=$DH repeats=$TOP_REPEATS threads=$THREADS wall=$(date -u -d @$WALL +%FT%TZ) left=$(left)min ramlim=${RAMLIM}G basis_md5=$(md5sum $CK | cut -c1-12)" >> $CL
if [ -n "${WAIT_FILE:-}" ]; then
  N0=$(grep -c START_BLITZ "$WAIT_FILE" 2>/dev/null || echo 0)
  echo "[CHAIN4 $(date -u +%FT%TZ)] takeover armed: wait for /${WAIT_PATTERN:-}/ or a new START_BLITZ (now $N0) in $WAIT_FILE" >> $CL
  while :; do
    [ -n "${WAIT_PATTERN:-}" ] && grep -q -E "$WAIT_PATTERN" "$WAIT_FILE" 2>/dev/null && break
    [ "$(grep -c START_BLITZ "$WAIT_FILE" 2>/dev/null || echo 0)" -gt "$N0" ] && break
    sleep 5
  done
  echo "[CHAIN4 $(date -u +%FT%TZ)] boundary reached: $(grep -E "DONE #|START_BLITZ" "$WAIT_FILE" | tail -n 1 | cut -c1-150)" >> $CL
fi
if [ "${STOP_BLITZ:-1}" = "1" ]; then
  for s in svp_a svp_b; do tmux kill-session -t =$s 2>/dev/null; done
  pkill -TERM -f "remote_fast_blitz.py --node-id ${NODE}" 2>/dev/null; sleep 10
  pkill -KILL -f "remote_fast_blitz.py --node-id ${NODE}" 2>/dev/null
  pkill -f "remote_gpu_solver.py --node-id ${NODE}" 2>/dev/null; sleep 5
  echo "[CHAIN4 $(date -u +%FT%TZ)] blitz stopped ($(pgrep -fc remote_fast_blitz || true) left) | a: $(grep -E 'DONE #' $W/a/campaign.log 2>/dev/null | tail -n 1 | cut -c1-110) | b: $(grep -E 'DONE #' $W/b/campaign.log 2>/dev/null | tail -n 1 | cut -c1-110)" >> $CL
fi
si=0
for attempt in 1 2 3 4 5 6; do
  solved && { echo "[CHAIN4 $(date -u +%FT%TZ)] dim159 candidate/flag present -> stop" >> $CL; break; }
  L=$(left)
  if [ ${#STAGES[@]} -gt 0 ] && [ $si -lt ${#STAGES[@]} ] && [ $L -ge $(( ${EST[$si]} + ATT_MIN )) ]; then
    st=${STAGES[$si]}; si=$((si+1)); SRC=$E/relay159_v4_before_stage${si}.mat; cp -f $CK $SRC
    DL=$(( $(date -u +%s) + 5*60 ))
    echo "[CHAIN4 $(date -u +%FT%TZ)] stage${si} $st on $(md5sum $SRC | cut -c1-12) left=${L}min est=${EST[$((si-1))]}min" >> $CL
    taskset -c $CORES python -u $E/bkz_exp.py $SRC $REC $st $DL $THREADS $E >> $E/bkz_exp.log 2>&1
    NEW=$(ls -t $E/relay159_v4_before_stage${si}_pnj*.mat 2>/dev/null | head -n 1)
    if [ -n "$NEW" ]; then cp -f "$NEW" $CK; echo "[CHAIN4 $(date -u +%FT%TZ)] stage${si} done -> $(basename $NEW) new_basis_md5=$(md5sum $CK | cut -c1-12) $(grep BKZ_EXP $E/bkz_exp.log | grep after | tail -n 1 | cut -c1-200)" >> $CL
    else echo "[CHAIN4 $(date -u +%FT%TZ)] stage${si} produced no basis (see $E/bkz_exp.log)" >> $CL; fi
  fi
  solved && { echo "[CHAIN4 $(date -u +%FT%TZ)] dim159 solved during stage -> stop" >> $CL; break; }
  L=$(left); [ $L -ge $ATT_MIN ] || { echo "[CHAIN4 $(date -u +%FT%TZ)] left=${L}min < ${ATT_MIN} -> stop" >> $CL; break; }
  BEST=$CK
  if [ -f $W/pool_best.mat ]; then BEST=$(taskset -c $CORES python $E/pick_best2.py $REC $MSD $CK $W/pool_best.mat 2>>$CL || echo $CK); fi
  REL=$W/relay_dim159_seed111_v4_attempt${attempt}.mat; cp -f "$BEST" $REL
  echo "[CHAIN4 $(date -u +%FT%TZ)] attempt=$attempt MSD=$MSD dh$DH repeats=$TOP_REPEATS left=${L}min src=$(basename $BEST) src_md5=$(md5sum $REL | cut -c1-12)" >> $CL
  T0=$(date -u +%s)
  taskset -c $CORES python -u /opt/svp_stack/tools/remote_gpu_solver.py --node-id $NODE --targets 159:${REC}:${MSD}:111 \
    --resume-mat $REL --direct-msd --start-sieve-dim $MSD --top-repeats $TOP_REPEATS --skip-final-down-sieve \
    --dh-dim $DH --up-lift-off --ram-limit-gb ${RAMLIM}.0 --max-stagnant-pumps 3 --threads $THREADS --work-dir $W >> $LOG 2>&1
  echo "[CHAIN4 $(date -u +%FT%TZ)] attempt=$attempt exited rc=$? after $(( ($(date -u +%s)-T0)/60 ))min | $(grep -E 'DONE #' $LOG | tail -n 1 | cut -c1-130)" >> $CL
done
echo "[CHAIN4 $(date -u +%FT%TZ)] chain finished" >> $CL
