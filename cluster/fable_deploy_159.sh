#!/usr/bin/env bash
# fable_deploy_159.sh NODE [BASIS.mat] [POOL.mat] [extra env...]  -- local Git Bash helper (run from the repo root after the
# node is registered and deploy_node_stack has run): ships the 159 chain v4 + exp helpers + bases, then starts tmux svp_chain4.
#   examples: bash cluster/fable_deploy_159.sh Node-06 state/basis_pool/relay159_pnj134_99813d3b.mat state/basis_pool/relay159_pnj124_694eed39.mat
#             STAGES_CSV=134:6:26 EST_CSV=80 bash cluster/fable_deploy_159.sh Node-01 state/checkpoints/<latest 159 ckpt>.mat
set -eu
NODE=$1; BASIS=${2:-state/basis_pool/relay159_pnj134_99813d3b.mat}; POOL=${3:-}
CFG=cluster/ssh_config; SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=30 -F $CFG"; SCP="scp -o BatchMode=yes -o ConnectTimeout=30 -F $CFG"
$SSH $NODE 'mkdir -p /opt/svp_work/exp /opt/svp_work/a /opt/svp_work/b; for d in 132 135 136 141 145; do touch /opt/svp_work/SOLVED_DIM_$d.flag; done'
$SCP cluster/fable_chain_159_v4.sh $NODE:/opt/svp_work/fable_chain_159_v4.sh
$SCP cluster/pick_best2.py tools/fable_checkpoint_audit.py tools/fetch_lattice.py $NODE:/opt/svp_work/exp/
[ -f /tmp/fable_exp/bkz_exp.py ] && $SCP /tmp/fable_exp/bkz_exp.py $NODE:/opt/svp_work/exp/bkz_exp.py
$SCP "$BASIS" $NODE:/opt/svp_work/ckpt_dim159_seed111.mat
[ -n "$POOL" ] && $SCP "$POOL" $NODE:/opt/svp_work/pool_best.mat
ENVS="REC=${REC:-3242} MSD=${MSD:-134} DH=${DH:-25} TOP_REPEATS=${TOP_REPEATS:-1} ATT_MIN=${ATT_MIN:-560} STAGES_CSV=${STAGES_CSV:-} EST_CSV=${EST_CSV:-} STOP_BLITZ=${STOP_BLITZ:-0}"
$SSH $NODE "chmod +x /opt/svp_work/fable_chain_159_v4.sh /opt/svp_work/exp/*.py; md5sum /opt/svp_work/ckpt_dim159_seed111.mat | cut -c1-12; tmux kill-session -t =svp_chain4 2>/dev/null; tmux new-session -d -s svp_chain4 \"$ENVS bash /opt/svp_work/fable_chain_159_v4.sh $NODE 12 0-11\"; sleep 5; tail -n 2 /opt/svp_work/fable_chain.log | cut -c1-220"
