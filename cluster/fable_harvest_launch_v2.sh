#!/usr/bin/env bash
# fable_harvest_launch_v2.sh NODE  -- 2026-12-22 10:50Z: harvest launcher with re-tuned sieve depths (MSD ~ dim-15 for AF 0.975-0.985
# records: capture of record-level vectors 75-90% per fable_checkpoint_audit.success_prob) and single top pass. For fresh sessions.
#   Targets ranked by expected slot-hours per hit (P(exist)=1-exp(-((rec-0.5)/GH)^dim/2), half-slot cost 1.6h*1.2^(MSD-113)):
#   129 (2019) 25h | 122 (2022) 27h | 124 (2021) 29h | 125 (2022) 29h | 126 (2022) 31h | 127 (2020) 35h | 134 42h | 139 60h | 133 63h | 130 66h
#   Node-01: kill the 159@134 run (3-5% today) and both slots now. Node-06: kill slot a (138, 150h/hit) now; slot b waits for the
#   running 134 seed's natural end (DONE #12/12 or a new START_BLITZ), then restarts with the new list.
set -u
NODE=$1; W=/opt/svp_work; CL=$W/fable_chain.log
source /opt/svp_stack/activate.sh; export OMP_NUM_THREADS=1
case $NODE in
  Node-06) TA="129:2818:113,130:2812:113,127:2790:111"; SA=520000; TB="134:2876:118,133:2852:116"; SB=620000; WAIT_B=0 ;;
  Node-01) TA="122:2704:104,124:2743:105"; SA=720000; TB="127:2790:111,126:2775:109,129:2818:113"; SB=820000; WAIT_B=0 ;;
  *) echo "unknown node $NODE"; exit 2 ;;
esac
COMMON="--scan-count 5500 --max-seeds-per-dim 40 --top-repeats ${TOP_REPEATS:-1} --skip-final-down-sieve --up-lift-off --final-pump-boost --threads 6"
launch() { # slot cores targets scanstart
  local s=$1 cores=$2 tg=$3 ss=$4
  tmux kill-session -t =svp_$s 2>/dev/null; pkill -TERM -f "remote_fast_blitz.py --node-id ${NODE}$s " 2>/dev/null; sleep 3; pkill -KILL -f "remote_fast_blitz.py --node-id ${NODE}$s " 2>/dev/null
  mkdir -p $W/$s
  tmux new-session -d -s svp_$s "bash -lc 'source /opt/svp_stack/activate.sh && export OMP_NUM_THREADS=1 && exec taskset -c $cores python -u /opt/svp_stack/tools/remote_fast_blitz.py --node-id ${NODE}$s --targets $tg --scan-start $ss $COMMON --work-dir $W/$s >> $W/$s/campaign.log 2>&1'"
  echo "[HARVEST $(date -u +%FT%TZ)] ${NODE}$s launched: $tg seeds ${ss}+ cores $cores" >> $CL
}
echo "[HARVEST $(date -u +%FT%TZ)] $NODE: user directive = harvest old/soft records, stop low-probability runs" >> $CL
if [ "$NODE" = "Node-01" ]; then
  tmux kill-session -t =svp_chain4 2>/dev/null; pkill -f fable_chain_159_v4.sh 2>/dev/null
  pkill -TERM -f "remote_gpu_solver.py --node-id Node-01" 2>/dev/null; sleep 8; pkill -KILL -f "remote_gpu_solver.py --node-id Node-01" 2>/dev/null
  echo "[HARVEST $(date -u +%FT%TZ)] Node-01 159@134 run stopped at: $(tail -n 1 $W/campaign.log | cut -c1-80)" >> $CL
fi
for d in 125 132 135 136 141 145; do touch $W/SOLVED_DIM_$d.flag; done
launch a 0,1,2,6,7,8 "$TA" $SA
sleep 15
if [ "$WAIT_B" = "1" ]; then
  tmux kill-session -t =svp_waitb 2>/dev/null
  tmux new-session -d -s svp_waitb "bash -c 'N0=\$(grep -c START_BLITZ $W/b/campaign.log); while ! grep -q -E \"DONE #12/12\\] dim=134 s=601803\" $W/b/campaign.log && [ \$(grep -c START_BLITZ $W/b/campaign.log) -le \$N0 ]; do sleep 10; done; echo \"[HARVEST \$(date -u +%FT%TZ)] Node-06b boundary: \$(grep -E \"DONE #|START_BLITZ\" $W/b/campaign.log | tail -n 1 | cut -c1-120)\" >> $CL; tmux kill-session -t =svp_b; pkill -TERM -f \"remote_fast_blitz.py --node-id ${NODE}b \"; sleep 3; pkill -KILL -f \"remote_fast_blitz.py --node-id ${NODE}b \"; mkdir -p $W/b; tmux new-session -d -s svp_b \"bash -lc \\\"source /opt/svp_stack/activate.sh && export OMP_NUM_THREADS=1 && exec taskset -c 3,4,5,9,10,11 python -u /opt/svp_stack/tools/remote_fast_blitz.py --node-id ${NODE}b --targets $TB --scan-start $SB $COMMON --work-dir $W/b >> $W/b/campaign.log 2>&1\\\"\"; echo \"[HARVEST \$(date -u +%FT%TZ)] ${NODE}b launched: $TB seeds ${SB}+\" >> $CL'"
  echo "[HARVEST $(date -u +%FT%TZ)] ${NODE}b: waiter armed (svp_waitb) for the 134 s601803 boundary, then $TB" >> $CL
else
  launch b 3,4,5,9,10,11 "$TB" $SB
fi
sleep 5; echo "[HARVEST $(date -u +%FT%TZ)] blitz processes: $(ps -eo args | grep -c '[r]emote_fast_blitz.py')" >> $CL
tail -n 6 $CL | cut -c1-200
