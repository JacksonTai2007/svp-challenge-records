#!/usr/bin/env bash
# fable_harvest_launch_v3.sh NODE  -- 2026-12-24 00:55Z: fresh-session harvest launcher (dim-19 depths + dh_dim 16 + step-3 schedule per the 12-24 bench; 127 solved, 135 lost -> retarget 2893).
# 2026-12-23 14:05Z original header follows.
#   Differences from v2: (1) solved dims 122/124/134 removed from the lists and flagged; (2) NEW scan-start ranges
#   (530000/630000 on Node-06, 730000/830000 on Node-01) so no seed overlaps the ranges already scanned before the wall
#   (126: 511323..514980 | 127: 610269..614969 | 129: 520423..525277 | 133: 622277..624344 -> see
#   state/checkpoints/wall_20261223/Node-06/campaign_{a,b}.log), hence no --skip-seeds needed; (3) lists/ranges overridable
#   via env TA/SA/TB/SB; (4) hedged depths from the 12-22 11:45Z probe calibration (126@109, 127@111, 129@113, 130@113, 133@116).
#   Usage: bash /opt/svp_work/fable_harvest_launch_v3.sh Node-06      (TOP_REPEATS=1 default)
set -u
NODE=$1; W=/opt/svp_work; CL=$W/fable_chain.log
source /opt/svp_stack/activate.sh; export OMP_NUM_THREADS=1
case $NODE in
  Node-06) TA=${TA:-"133:2852:114,138:2915:119,137:2897:118"}; SA=${SA:-540000}; TB=${TB:-"135:2893:116,133:2852:114"}; SB=${SB:-640000} ;;
  Node-01) TA=${TA:-"133:2852:114,138:2915:119,137:2897:118"}; SA=${SA:-740000}; TB=${TB:-"135:2893:116,133:2852:114"}; SB=${SB:-840000} ;;
  *) echo "unknown node $NODE"; exit 2 ;;
esac
COMMON="--scan-count 5500 --max-seeds-per-dim 40 --top-repeats ${TOP_REPEATS:-1} --skip-final-down-sieve --up-lift-off --final-pump-boost --threads 6"
launch() { # slot cores targets scanstart
  local s=$1 cores=$2 tg=$3 ss=$4
  tmux kill-session -t =svp_$s 2>/dev/null; pkill -TERM -f "remote_fast_blitz.py --node-id ${NODE}$s " 2>/dev/null; sleep 3; pkill -KILL -f "remote_fast_blitz.py --node-id ${NODE}$s " 2>/dev/null
  mkdir -p $W/$s $W/qi
  tmux new-session -d -s svp_$s "bash -lc 'source /opt/svp_stack/activate.sh && export OMP_NUM_THREADS=1 && exec taskset -c $cores python -u /opt/svp_stack/tools/remote_fast_blitz.py --node-id ${NODE}$s --targets $tg --scan-start $ss $COMMON --work-dir $W/$s >> $W/$s/campaign.log 2>&1'"
  echo "[HARVEST $(date -u +%FT%TZ)] ${NODE}$s launched: $tg seeds ${ss}+ cores $cores" >> $CL
}
echo "[HARVEST $(date -u +%FT%TZ)] $NODE: v3 fresh-session launch (harvest old/soft records; solved dims flagged)" >> $CL
if [ "$NODE" = "Node-01" ]; then
  # switching Node-01 from the 151 chain to harvest: stop the chain and its solver first
  tmux kill-session -t =svp_chain151 2>/dev/null; tmux kill-session -t =svp_chain4 2>/dev/null
  pkill -f "fable_chain_151" 2>/dev/null; pkill -f fable_chain_159_v4.sh 2>/dev/null
  pkill -TERM -f "remote_gpu_solver.py --node-id Node-01" 2>/dev/null; sleep 8; pkill -KILL -f "remote_gpu_solver.py --node-id Node-01" 2>/dev/null
  echo "[HARVEST $(date -u +%FT%TZ)] Node-01 chain stopped at: $(tail -n 1 $W/campaign.log 2>/dev/null | cut -c1-80)" >> $CL
fi
for d in 122 124 125 126 127 129 130 132 134 136 139 141 145; do touch $W/SOLVED_DIM_$d.flag; done
launch a 0,1,2,6,7,8 "$TA" $SA
sleep 15
launch b 3,4,5,9,10,11 "$TB" $SB
sleep 5; echo "[HARVEST $(date -u +%FT%TZ)] blitz processes: $(ps -eo args | grep -c '[r]emote_fast_blitz.py')" >> $CL
tail -n 6 $CL | cut -c1-200
