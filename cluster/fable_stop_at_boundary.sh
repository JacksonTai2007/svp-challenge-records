#!/usr/bin/env bash
# fable_stop_at_boundary.sh NODE SLOT -- wind-down helper (2026-12-25): let the slot's CURRENT seed finish, then stop the
# slot for good (no new seed). Waits until the slot log's last seed-final line ([DONE #N/N] / CANDIDATE_BLITZ /
# BLITZ_EARLY_ROTATE) is newer than the last START_BLITZ, then TERMs the slot's blitz (anchored pgrep, never pkill -f)
# and kills its tmux session. Run detached:  tmux new-session -d -s svp_stop_a "bash /opt/svp_work/fable_stop_at_boundary.sh Node-06 a"
set -u
NODE=$1; S=$2; W=/opt/svp_work; CL=$W/fable_chain.log; L=$W/$S/campaign.log
PAT="^python -u /opt/svp_stack/tools/remote_fast_blitz.py --node-id ${NODE}${S} "
PID=$(pgrep -o -f "$PAT")
[ -n "$PID" ] || { echo "[STOP $(date -u +%FT%TZ)] ${NODE}${S}: no blitz process, nothing to do" >> $CL; exit 0; }
echo "[STOP $(date -u +%FT%TZ)] ${NODE}${S} pid=$PID: waiting for the current seed to finish, then stopping (no new seed)" >> $CL
while kill -0 "$PID" 2>/dev/null; do
  fin=$(grep -nE '\[DONE #([0-9]+)/\1\]|CANDIDATE_BLITZ|BLITZ_EARLY_ROTATE' "$L" | tail -n 1 | cut -d: -f1)
  st=$(grep -n 'START_BLITZ' "$L" | tail -n 1 | cut -d: -f1)
  if [ -n "$fin" ] && [ "${fin:-0}" -gt "${st:-0}" ]; then
    kill -TERM "$PID"; sleep 5; kill -0 "$PID" 2>/dev/null && kill -KILL "$PID"
    tmux kill-session -t "=svp_$S" 2>/dev/null
    echo "[STOP $(date -u +%FT%TZ)] ${NODE}${S} stopped at seed boundary; last: $(sed -n "${fin}p" "$L" | cut -c1-140)" >> $CL
    exit 0
  fi
  sleep 3
done
echo "[STOP $(date -u +%FT%TZ)] ${NODE}${S} blitz exited on its own before the boundary stop" >> $CL
