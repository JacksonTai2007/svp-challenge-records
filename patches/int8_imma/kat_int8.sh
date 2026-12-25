#!/usr/bin/env bash
# =============================================================================
# kat_int8.sh -- known-answer test (KAT) of the int8 IMMA P-kernel against the production fp16 path.
#
# Known answer: SVP Challenge dim 145 / seed 300955 -> norm 3016 (||v||^2 = 9094428, exact 3015.6969, AF 0.99437),
# found by our G6K-GPU-Tensor blitz at sieve dim 120 (top repeats 2) on 2026-12-21.
#
# run   (node)  : runs tools/remote_gpu_solver.py twice on that lattice with the int8-enabled tree
#                   mode0 = control  (G6K_P_INT8_MODE=0, fp16 kernel; or KAT_CONTROL_TREE=<production tree>)
#                   mode1 = int8     (G6K_P_INT8_MODE=1)
#                 same seed / MSD / threads / repeats, each in its own work dir OUTSIDE /opt/svp_work (the mission
#                 daemon scans /opt/svp_work/* for candidates; the KAT must not look like a new record), records which
#                 libG6K.so each process mapped, stores the best vector of each run, then runs the node-side check
#                 (everything except tools/verify_vector.py, which lives on the controller).
# check (node)  : re-run the node-side check on an existing KAT dir.
# verify (local): on the controller (repo checkout), after `scp -r Node:/opt/svp_kat_int8 artifacts/.../kat_runs/<date>`:
#                 kat_check.py with tools/verify_vector.py (read-only auditor) + state/lattices/svpchallengedim145seed300955.txt
#                 -> KAT_INT8_RESULT: PASS|FAIL|INCONCLUSIVE, exit 0 only on PASS.
# control (node): optional calibration: a second fp16 control run (mode0b) to measure the natural iteration spread.
#
# usage (node, inside tmux -- the two runs take several hours on a full A100):
#   tmux new -d -s kat_int8 'bash /opt/svp_work/kat_int8.sh run > /opt/svp_kat_int8.out 2>&1'
#   tail -n 5 /opt/svp_kat_int8/mode1/solver.log ; grep -E 'KAT|\[DONE' /opt/svp_kat_int8.out
# environment (all optional):
#   INT8_TREE=/opt/svp_stack/g6k-gpu-int8   KAT_WORK=/opt/svp_kat_int8   KAT_CONTROL_TREE=$INT8_TREE (prod tree -> no banner)
#   KAT_MSD=120  KAT_REPEATS=2  KAT_THREADS=12  KAT_DIM=145  KAT_SEED=300955  KAT_RECORD=3035 (solver goal; the HoF record
#   BEFORE our win so the watcher registers the 3016 hit)  KAT_KNOWN=3016  KAT_SOLVER=/opt/svp_stack/tools/remote_gpu_solver.py
#   KAT_SOLVER_EXTRA="--dh-dim 24"  KAT_SKIP_CONTROL=1 (reuse an existing mode0 dir)  KAT_RAM_LIMIT_GB (auto: 148 / 73)
#   KAT_IT_TOL=1 KAT_IT_REL=0.10 (iteration-count tolerance, see kat_check.py)
# Exit codes of `verify` / `check`: 0 PASS, 2 FAIL, 3 INCONCLUSIVE (control missed the answer too), 4 verification pending/missing.
# Never run this against the production tree with MODE=1 and never copy the int8 binaries over /opt/svp_stack/g6k-gpu.
# =============================================================================
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CMD="${1:-run}"
INT8_TREE="${INT8_TREE:-/opt/svp_stack/g6k-gpu-int8}"
KAT_WORK="${KAT_WORK:-/opt/svp_kat_int8}"
KAT_CONTROL_TREE="${KAT_CONTROL_TREE:-$INT8_TREE}"
KAT_MSD="${KAT_MSD:-120}"
KAT_REPEATS="${KAT_REPEATS:-2}"
KAT_THREADS="${KAT_THREADS:-12}"
KAT_DIM="${KAT_DIM:-145}"
KAT_SEED="${KAT_SEED:-300955}"
KAT_RECORD="${KAT_RECORD:-3035}"
KAT_KNOWN="${KAT_KNOWN:-3016}"
KAT_SOLVER="${KAT_SOLVER:-/opt/svp_stack/tools/remote_gpu_solver.py}"
KAT_SOLVER_EXTRA="${KAT_SOLVER_EXTRA:-}"
KAT_SKIP_CONTROL="${KAT_SKIP_CONTROL:-0}"
KAT_IT_TOL="${KAT_IT_TOL:-1}"
KAT_IT_REL="${KAT_IT_REL:-0.10}"
GEN_BIN="${GEN_BIN:-/opt/svp_stack/local/bin/svp_gen_ntl930}"
PY="${PY:-python3}"

log() { echo "[KAT $(date -u +%FT%TZ)] $*"; }
die() { log "ERROR: $*"; exit 4; }

case "$KAT_WORK/" in /opt/svp_work/*) die "KAT_WORK must not be inside /opt/svp_work (the mission daemon scans it for candidates)";; esac

ram_limit_default() {
    local kb; kb=$(awk '/MemTotal/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)
    if [ "$kb" -ge 150000000 ]; then echo 148; else echo 73; fi
}

tree_check() {   # $1 = tree ; prints the g6k dir and the mapped libG6K.so, exit 1 on mismatch
    local tree="$1"
    PYTHONPATH="$tree${PYTHONPATH:+:$PYTHONPATH}" LD_LIBRARY_PATH="$tree/kernel${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$PY" - "$tree" <<'PY'
import os, sys
want = os.path.realpath(sys.argv[1])
import g6k, g6k.siever
pkg = os.path.realpath(os.path.dirname(os.path.dirname(g6k.__file__)))
libs = sorted({l.split()[5] for l in open("/proc/self/maps") if len(l.split()) >= 6 and "libG6K" in l.split()[5]})
print("g6k package dir :", pkg)
print("libG6K mapped   :", libs)
ok = (pkg == want) and bool(libs) and all(os.path.realpath(p).startswith(want + os.sep) for p in libs)
print("tree check      :", "OK" if ok else "MISMATCH")
sys.exit(0 if ok else 1)
PY
}

run_one() {   # $1 = mode (0|1) ; $2 = tree ; $3 = subdir name
    local mode="$1" tree="$2" name="$3"
    local wd="$KAT_WORK/$name"
    mkdir -p "$wd"
    if [ -f "$wd/DONE" ] && [ "$name" = "mode0" ] && [ "$KAT_SKIP_CONTROL" = "1" ]; then
        log "reusing existing control run in $wd"; return 0
    fi
    rm -f "$wd/DONE"
    local ramlim="${KAT_RAM_LIMIT_GB:-$(ram_limit_default)}"
    log "=== $name: G6K_P_INT8_MODE=$mode tree=$tree msd=$KAT_MSD repeats=$KAT_REPEATS threads=$KAT_THREADS ram_limit=$ramlim ==="
    log "tree check for $tree"
    tree_check "$tree" | tee "$wd/tree_check.txt" || die "$tree does not load its own g6k / libG6K.so"
    # no live record file may tighten the goal below the known answer: the solver reads <work>/record_live.json and <work>/../record_live.json
    rm -f "$wd/record_live.json" "$KAT_WORK/record_live.json"
    local t0; t0=$(date -u +%s)
    echo "$t0" > "$wd/start_epoch"
    ( export PYTHONPATH="$tree${PYTHONPATH:+:$PYTHONPATH}" LD_LIBRARY_PATH="$tree/kernel${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
      export G6K_P_INT8_MODE="$mode" G6K_P_INT8_REPORT=0
      env | grep -E '^(G6K_P_INT8|PYTHONPATH|LD_LIBRARY_PATH)' > "$wd/env.txt"
      exec "$PY" -u "$KAT_SOLVER" --node-id "KAT-int8-$name" --targets "${KAT_DIM}:${KAT_RECORD}:${KAT_MSD}:${KAT_SEED}" \
            --threads "$KAT_THREADS" --top-repeats "$KAT_REPEATS" --work-dir "$wd" --gen-bin "$GEN_BIN" \
            --priority-json "$wd/no_priority.json" --ram-limit-gb "$ramlim" $KAT_SOLVER_EXTRA ) > "$wd/solver.log" 2>&1 &
    local pid=$!
    echo "$pid" > "$wd/pid"
    sleep 120
    if kill -0 "$pid" 2>/dev/null; then
        grep -E 'libG6K|siever' "/proc/$pid/maps" 2>/dev/null | awk '{print $6}' | sort -u > "$wd/maps_libG6K.txt" || true
        log "$name pid $pid mapped: $(tr '\n' ' ' < "$wd/maps_libG6K.txt")"
        # the children of python (threads) share the maps; also record the GPU state once
        nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader > "$wd/nvidia_smi_t120.txt" 2>/dev/null || true
    fi
    wait "$pid"; local rc=$?
    local t1; t1=$(date -u +%s)
    echo "$t1" > "$wd/end_epoch"
    log "$name finished rc=$rc after $(( (t1 - t0) / 60 )) min; last DONE: $(grep -E '\[DONE #' "$wd/solver.log" | tail -n 1 | cut -c1-160)"
    [ -f "$wd/live_status.json" ] || die "$wd/live_status.json missing (solver did not complete a pump?)"
    "$PY" - "$wd/live_status.json" "$wd/best_vector.txt" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
v = s["best_vector_str"].strip()
open(sys.argv[2], "w").write(v + "\n")
S = sum(int(t)**2 for t in v.strip("[]").split())
print(f"best_sq_norm(status)={s.get('best_sq_norm')} recomputed={S} exact_norm={S**0.5:.4f} dim={len(v.strip('[]').split())}")
PY
    grep -m1 -E '\[G6K_P_INT8\]' "$wd/solver.log" > "$wd/banner.txt" || echo "(no [G6K_P_INT8] banner: production library or int8 not compiled in)" > "$wd/banner.txt"
    log "$name banner: $(cat "$wd/banner.txt")"
    touch "$wd/DONE"
}

node_check() {   # node-side check (verify_vector.py optional via VERIFY_VECTOR_PY + basis in mode1 dir)
    local extra=()
    if [ -n "${VERIFY_VECTOR_PY:-}" ] && [ -f "$VERIFY_VECTOR_PY" ]; then
        extra=(--verify-script "$VERIFY_VECTOR_PY" --basis "$KAT_WORK/mode1/svpchallengedim${KAT_DIM}seed${KAT_SEED}.txt")
    fi
    "$PY" "$HERE/kat_check.py" --ctrl-log "$KAT_WORK/mode0/solver.log" --int8-log "$KAT_WORK/mode1/solver.log" \
        --ctrl-status "$KAT_WORK/mode0/live_status.json" --int8-status "$KAT_WORK/mode1/live_status.json" \
        --dim "$KAT_DIM" --known-norm "$KAT_KNOWN" --it-tol "$KAT_IT_TOL" --it-rel "$KAT_IT_REL" \
        --vector-out "$KAT_WORK/kat_int8_vector_mode1.txt" --json "$KAT_WORK/kat_node_check.json" ${extra[@]+"${extra[@]}"} \
        | tee "$KAT_WORK/kat_node_check.txt"
    return "${PIPESTATUS[0]}"
}

# node-side commands use the node environment (venv + fpylll); the controller-side `verify` must not source it
case "$CMD" in run|control|check) [ -f /opt/svp_stack/activate.sh ] && source /opt/svp_stack/activate.sh ;; esac

case "$CMD" in
    run)
        [ -f "$KAT_SOLVER" ] || die "$KAT_SOLVER not found"
        [ -x "$GEN_BIN" ] || die "$GEN_BIN not found (official NTL-9.3.0 generator)"
        [ -d "$INT8_TREE/kernel" ] || die "$INT8_TREE not found (run build_int8_tree.sh first)"
        [ -f "$HERE/kat_check.py" ] || die "$HERE/kat_check.py missing (copy kat_check.py next to this script)"
        mkdir -p "$KAT_WORK"
        if [ "$INT8_TREE" = "$KAT_CONTROL_TREE" ]; then
            strings -a "$INT8_TREE/kernel/libG6K.so" 2>/dev/null | grep -q 'G6K_P_INT8\] P-phase mode' || die "$INT8_TREE/kernel/libG6K.so was not built with -DG6K_P_INT8"
        fi
        log "KAT start: dim=$KAT_DIM seed=$KAT_SEED known=$KAT_KNOWN solver_goal_record=$KAT_RECORD msd=$KAT_MSD repeats=$KAT_REPEATS work=$KAT_WORK"
        nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | tee "$KAT_WORK/gpu.txt" || true
        run_one 0 "$KAT_CONTROL_TREE" mode0
        run_one 1 "$INT8_TREE" mode1
        log "node-side check (tools/verify_vector.py runs on the controller unless VERIFY_VECTOR_PY is set)"
        node_check; rc=$?
        log "KAT run complete, node-side rc=$rc. Pull $KAT_WORK to the controller and run: bash kat_int8.sh verify <pulled dir>"
        exit $rc
        ;;
    control)
        [ -d "$INT8_TREE/kernel" ] || die "$INT8_TREE not found"
        mkdir -p "$KAT_WORK"
        run_one 0 "$KAT_CONTROL_TREE" mode0b
        log "control-vs-control: compare mode0 and mode0b iteration counts to calibrate KAT_IT_TOL/KAT_IT_REL"
        "$PY" "$HERE/kat_check.py" --ctrl-log "$KAT_WORK/mode0/solver.log" --int8-log "$KAT_WORK/mode0b/solver.log" \
            --ctrl-status "$KAT_WORK/mode0/live_status.json" --int8-status "$KAT_WORK/mode0b/live_status.json" \
            --dim "$KAT_DIM" --known-norm "$KAT_KNOWN" --it-tol "$KAT_IT_TOL" --it-rel "$KAT_IT_REL" | tee "$KAT_WORK/kat_control_vs_control.txt" || true
        echo "(criterion A fails by construction for control-vs-control: only the (C) table matters here)"
        ;;
    check)
        KAT_WORK="${2:-$KAT_WORK}"; node_check; exit $?
        ;;
    verify)
        # controller side: repo checkout = HERE/../../..  (artifacts/kernel_patches/int8_imma)
        KDIR="${2:-}"; [ -n "$KDIR" ] && [ -d "$KDIR" ] || die "usage: kat_int8.sh verify <pulled KAT dir containing mode0/ mode1/>"
        REPO="${REPO:-$(cd "$HERE/../../.." && pwd)}"
        VERIFY="${VERIFY_VECTOR_PY:-$REPO/tools/verify_vector.py}"
        BASIS="${KAT_BASIS:-$REPO/state/lattices/svpchallengedim${KAT_DIM}seed${KAT_SEED}.txt}"
        [ -f "$VERIFY" ] || die "$VERIFY not found (read-only auditor; run from the repo checkout)"
        [ -f "$BASIS" ] || die "$BASIS not found (official generator.php copy; fetch with tools/fetch_lattice.py)"
        "$PY" "$HERE/kat_check.py" --ctrl-log "$KDIR/mode0/solver.log" --int8-log "$KDIR/mode1/solver.log" \
            --ctrl-status "$KDIR/mode0/live_status.json" --int8-status "$KDIR/mode1/live_status.json" \
            --basis "$BASIS" --verify-script "$VERIFY" --dim "$KAT_DIM" --known-norm "$KAT_KNOWN" \
            --it-tol "$KAT_IT_TOL" --it-rel "$KAT_IT_REL" \
            --vector-out "$KDIR/kat_int8_vector_mode1.txt" --json "$KDIR/kat_verify.json" | tee "$KDIR/kat_verify.txt"
        exit "${PIPESTATUS[0]}"
        ;;
    *)
        die "unknown command '$CMD' (run | control | check [dir] | verify <dir>)"
        ;;
esac
