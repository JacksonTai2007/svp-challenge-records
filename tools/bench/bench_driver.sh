#!/usr/bin/env bash
# bench_driver.sh -- 2026-12-24 one-slot A/B bench (dim 126, seed 735047) on Node-01 slot-a cores. Run it INSIDE tmux:
#     tmux new-session -d -s svp_bench "bash /opt/svp_work/bench/bench_driver.sh"
# Steps: (0) rebuild the three variant copies from the production script and verify them (idempotent);
#        (1) wait until slot a's last log line is seed-final ([DONE #N/N] / BLITZ_EARLY_ROTATE / CANDIDATE_BLITZ with no
#            new START_BLITZ, i.e. the next seed is still in gen/LLL/BKZ) and stop ONLY slot a (pgrep -o on its own
#            cmdline, never pkill -f); (2) run the arms sequentially on slot a's 6 cores, one seed each, retrying an arm
#            once if it ends without a seed-final line (segfault class); (3) summarize; (4) relaunch slot a as production.
# Env overrides: ARMS="c v3 v1 v4 v2" SEED=735047 PR=1.001336 CORES=0,1,2,6,7,8 RESTORE=1
#                RESTORE_TG=126:2775:109,129:2818:113 SS=730000
# Never touches slot b, Node-06 or the daemon. Everything it does is logged to /opt/svp_work/fable_chain.log as [BENCH ...].
set -u
W=/opt/svp_work; B=$W/bench; CL=$W/fable_chain.log; PROD=/opt/svp_stack/tools/remote_fast_blitz.py
SEED=${SEED:-735047}; PR=${PR:-1.001336}; CORES=${CORES:-0,1,2,6,7,8}; ARMS=${ARMS:-"c v3 v1 v4 v2"}
RESTORE=${RESTORE:-1}; RESTORE_TG=${RESTORE_TG:-126:2775:109,129:2818:113}; SS=${SS:-730000}
NODE=Node-01; SLOT=a; L=$W/$SLOT/campaign.log
COMMON="--explicit-first-seeds $SEED:$PR --max-seeds-per-dim 1 --top-repeats 1 --skip-final-down-sieve --up-lift-off --final-pump-boost --threads 6"
log(){ echo "[BENCH $(date -u +%FT%TZ)] $*" >> "$CL"; }
die(){ log "ABORT: $*"; exit 2; }
arm_script(){ case $1 in c|v3) echo "$PROD";; v1) echo "$B/v1_dh16.py";; v2) echo "$B/v2_step3.py";; v4) echo "$B/v4_stack.py";; *) echo "";; esac; }
arm_targets(){ case $1 in c|v1|v2) echo 126:2775:109;; v3|v4) echo 126:2775:107;; *) echo "";; esac; }

source /opt/svp_stack/activate.sh; export OMP_NUM_THREADS=1; export PYTHONPATH=/opt/svp_stack/tools:$PYTHONPATH

# ---- step 0: preflight + rebuild the variant copies from the production script ----
[ "$(md5sum "$PROD" | cut -c1-32)" = "d464bdbab8fde23bcf3f2e965beb0c28" ] || die "production script md5 changed; re-verify the anchors before benching"
[ -f "$B/patch_s2.py" ] && [ -f "$B/summarize_bench.py" ] || die "missing $B/patch_s2.py or $B/summarize_bench.py"
[ -e "$W/SOLVED_DIM_126.flag" ] && die "SOLVED_DIM_126.flag exists"
cp "$PROD" "$B/v1_dh16.py" && cp "$PROD" "$B/v2_step3.py" && cp "$PROD" "$B/v4_stack.py" || die "cp failed"
sed -i 's/^        dh_dim=20,$/        dh_dim=16,  # BENCH V1 (P1): dual-hash lifting also where l = dim - msd < 20/' "$B/v1_dh16.py" "$B/v4_stack.py"
[ "$(grep -c '^        dh_dim=16,' "$B/v1_dh16.py")" = "1" ] && [ "$(grep -c '^        dh_dim=16,' "$B/v4_stack.py")" = "1" ] || die "dh_dim sed did not apply exactly once"
python3 "$B/patch_s2.py" "$B/v2_step3.py" > "$B/patch_v2.out" 2>&1 && grep -q "PATCH_S2 OK" "$B/patch_v2.out" || die "patch_s2 failed on v2 (see $B/patch_v2.out)"
python3 "$B/patch_s2.py" "$B/v4_stack.py" > "$B/patch_v4.out" 2>&1 && grep -q "PATCH_S2 OK" "$B/patch_v4.out" || die "patch_s2 failed on v4 (see $B/patch_v4.out)"
python3 -m py_compile "$B/v1_dh16.py" "$B/v2_step3.py" "$B/v4_stack.py" || die "py_compile failed"
log "prep OK: v1=$(md5sum "$B/v1_dh16.py" | cut -c1-8) v2=$(md5sum "$B/v2_step3.py" | cut -c1-8) v4=$(md5sum "$B/v4_stack.py" | cut -c1-8) arms=[$ARMS] seed=$SEED cores=$CORES"
[ "${PREP_ONLY:-0}" = "1" ] && { log "PREP_ONLY=1: copies built and verified, exiting without touching any slot"; tail -n 2 "$CL"; exit 0; }

# ---- step 1: stop slot a at a true seed boundary (nothing else is touched) ----
PID=$(pgrep -o -f "^python -u $PROD --node-id ${NODE}${SLOT} ")
if [ -n "$PID" ]; then
  log "${NODE}${SLOT} pid=$PID waiting for seed boundary ($(grep -c START_BLITZ "$L") seeds started so far)"
  until T=$(tail -n 2 "$L"); echo "$T" | grep -qE '\[DONE #([0-9]+)/\1\]|BLITZ_EARLY_ROTATE|CANDIDATE_BLITZ' && ! echo "$T" | grep -q START_BLITZ; do sleep 5; done
  kill -TERM "$PID"; sleep 5; kill -0 "$PID" 2>/dev/null && kill -KILL "$PID"
  tmux kill-session -t "=svp_$SLOT" 2>/dev/null
  log "${NODE}${SLOT} stopped at seed boundary; last: $(tail -n 1 "$L" | cut -c1-120)"
else
  log "${NODE}${SLOT} not running; starting the arms immediately"
fi

# ---- step 2: arms, strictly sequential, one seed each ----
: > "$B/summary.txt"
for a in $ARMS; do
  S=$(arm_script "$a"); TG=$(arm_targets "$a"); [ -n "$S" ] || die "unknown arm $a"
  for attempt in 1 2; do
    [ -e "$W/SOLVED_DIM_126.flag" ] && { log "STOP: dim 126 solved during the bench"; break 2; }
    d=$W/bench_$a; [ "$attempt" = 2 ] && d=${d}_retry; mkdir -p "$d"
    log "arm $a attempt $attempt start: $(basename "$S") --targets $TG | svp_b=$(tmux has-session -t =svp_b 2>/dev/null && echo alive || echo MISSING) vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr -d ' ')"
    taskset -c "$CORES" python -u "$S" --node-id "${NODE}x" --targets "$TG" $COMMON --work-dir "$d" >> "$d/campaign.log" 2>&1
    rc=$?
    fin=$(grep -E '\[DONE #([0-9]+)/\1\]|CANDIDATE_BLITZ|BLITZ_EARLY_ROTATE' "$d/campaign.log" | tail -n 1 | cut -c1-160)
    log "arm $a attempt $attempt exit rc=$rc | ${fin:-NO_SEED_FINAL_LINE}"
    python3 "$B/summarize_bench.py" "$d/campaign.log" >> "$B/summary.txt" 2>&1
    [ -n "$fin" ] && break
    log "arm $a attempt $attempt ended without a seed-final line (crash?) -> $([ "$attempt" = 1 ] && echo retrying once || echo giving up)"
  done
done

# ---- step 3: relaunch slot a exactly as production, skipping every seed it already started ----
if [ "$RESTORE" = "1" ]; then
  SKIP=$(grep -oE "START_BLITZ\] ${NODE}${SLOT} \| dim=[0-9]+ seed=[0-9]+" "$L" 2>/dev/null | grep -oE "seed=[0-9]+" | cut -d= -f2 | sort -u | tr '\n' ',' | sed 's/,$//')
  tmux new-session -d -s "svp_$SLOT" "bash -lc 'source /opt/svp_stack/activate.sh && export OMP_NUM_THREADS=1 && exec taskset -c $CORES python -u $PROD --node-id ${NODE}${SLOT} --targets $RESTORE_TG --scan-start $SS --scan-count 5500 --max-seeds-per-dim 40 --top-repeats 1 --skip-final-down-sieve --up-lift-off --final-pump-boost --threads 6 --skip-seeds \"$SKIP\" --work-dir $W/$SLOT >> $L 2>&1'"
  sleep 20; log "${NODE}${SLOT} relaunched after bench: $RESTORE_TG skip=[$SKIP] running=$(pgrep -fc "^python -u $PROD --node-id ${NODE}${SLOT} ")"
fi
log "bench finished; per-arm summaries in $B/summary.txt"
