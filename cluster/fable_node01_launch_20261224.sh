#!/usr/bin/env bash
# fable_node01_launch_20261224.sh -- fresh Node-01 session (A100-40GB) after the 12-24 06:21Z wall.
#   slot b: first RESUME the promising 135 seed 833372 (d=110 basis, best 2905.65, record 2893) from its checkpoint at
#           start dim 113 (schedule [113,116] under the step-3 rule), then continue the normal 135@116 -> 133@114 list;
#   slot a: 130@111 -> 133@114.  Production blitz = v4 (dh_dim 16, step-3 schedule, SKIP_DIM fix). Flags for all 11 solved dims.
set -u
W=/opt/svp_work; CL=$W/fable_chain.log; NODE=Node-01
source /opt/svp_stack/activate.sh; export OMP_NUM_THREADS=1
COMMON="--scan-count 5500 --max-seeds-per-dim 40 --top-repeats 1 --skip-final-down-sieve --up-lift-off --final-pump-boost --threads 6"
for d in 122 124 125 126 127 129 132 134 136 141 145; do touch $W/SOLVED_DIM_$d.flag; done
mkdir -p $W/a $W/b $W/qi
CK=$W/resume/ckpt_dim135_seed833372.mat
[ -s "$CK" ] || { echo "missing $CK"; exit 3; }
tmux kill-session -t =svp_a 2>/dev/null; tmux kill-session -t =svp_b 2>/dev/null
tmux new-session -d -s svp_b "bash -lc 'source /opt/svp_stack/activate.sh && export OMP_NUM_THREADS=1 && exec taskset -c 3,4,5,9,10,11 python -u /opt/svp_stack/tools/remote_fast_blitz.py --node-id ${NODE}b --targets 135:2893:116,133:2852:114 --scan-start 840000 $COMMON --resume-mat $CK --start-sieve-dim 113 --work-dir $W/b >> $W/b/campaign.log 2>&1'"
echo "[HARVEST $(date -u +%FT%TZ)] ${NODE}b launched: RESUME 135 seed 833372 from $CK @113 then 135:2893:116,133:2852:114 seeds 840000+ cores 3,4,5,9,10,11" >> $CL
sleep 10
tmux new-session -d -s svp_a "bash -lc 'source /opt/svp_stack/activate.sh && export OMP_NUM_THREADS=1 && exec taskset -c 0,1,2,6,7,8 python -u /opt/svp_stack/tools/remote_fast_blitz.py --node-id ${NODE}a --targets 130:2812:111,133:2852:114 --scan-start 740000 $COMMON --work-dir $W/a >> $W/a/campaign.log 2>&1'"
echo "[HARVEST $(date -u +%FT%TZ)] ${NODE}a launched: 130:2812:111,133:2852:114 seeds 740000+ cores 0,1,2,6,7,8" >> $CL
sleep 5; echo "[HARVEST $(date -u +%FT%TZ)] blitz processes: $(ps -eo args | grep -c '[r]emote_fast_blitz.py') md5=$(md5sum /opt/svp_stack/tools/remote_fast_blitz.py | cut -c1-12)" >> $CL
tail -n 3 $CL | cut -c1-200
