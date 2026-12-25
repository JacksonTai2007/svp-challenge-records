#!/usr/bin/env bash
# bench_sieving_sm80.sh -- P-kernel micro-benchmark + synthetic shadow gate for the int8 IMMA kernel (A100 sm_80, CUDA 13).
#
# Builds cuda/bench_sieving twice from a tree that already has int8_imma.patch applied (build_int8_tree.sh):
#   bench_sieving_half : production flags                      (fp16 WMMA kernel only)
#   bench_sieving_int8 : production flags + -DG6K_P_INT8       (fp16 + int8 kernels, runtime switch G6K_P_INT8_MODE)
# and runs:
#   1. kernel-only timing (bench mode 1 = send + kernel + postprocess; the kernel ms come from cudaEvents around the
#      sieve kernel) for n = 120 (VECDIM 128) and n = 132 (VECDIM 160), pair-only and gpu_triple, bucket 65536
#   2. SYNTHETIC SHADOW GATE: G6K_P_INT8_MODE=2 on the same synthetic buckets (lenbound 1.2 -> ~10^3 x more candidate
#      pairs than lenbound 1.0 so the statistics are meaningful), both VECDIMs, gated by shadow_gate.py
#      (missed_by_int8 < 1 %, int8 ovf == 0, >= 1000 true pairs per VECDIM).  Non-zero exit if a gate fails.
#
# Output format (see the patched cuda/bench_sieving.cpp):
#   <mode> <bucket> <rate>                                         (original line: full-square MAC rate over WALL time, n not VECDIM)
#   bench_sieving: mode=.. bucket=.. n=.. triple=.. lenbound=.. wall_ms=.. wall_rate_TMAC/s(full-square,n)=..
#   bench_sieving: per-stream kernel-only: [full-square MACs (bucketsize^2*VECDIM)] [kernel ms] [MACs/ms*1e3/2^40]
#   <MACs> <ms> <rate>   x 8 streams                               (mode 1 only; DEBUG_BENCHMARK=1 is passed below)
# The per-stream kernel-only rate is the apples-to-apples figure (fp16 vs int8); it counts the FULL square with VECDIM
# (2x the triangular MACs the kernel performs), so 156 "TMAC/s" would be the fp16 tensor peak and 312 the int8 peak.
# The wall-time rate in mode 1 also contains P_send_data (cuBLAS + quantisation) and P_receive_data.
#
# usage: bash bench_sieving_sm80.sh [/opt/svp_stack/g6k-gpu-int8]
set -euo pipefail
G6K=${1:-/opt/svp_stack/g6k-gpu-int8}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}
OUT=${OUT:-$G6K/cuda/bench_out_$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$OUT"
cd "$G6K/cuda"
grep -q 'kernel_triple_sieve_int8' GPUStreamGeneral.cu || { echo "ERROR: $G6K has no int8 patch applied (run build_int8_tree.sh)"; exit 1; }
[ -f "$HERE/shadow_gate.py" ] || { echo "ERROR: $HERE/shadow_gate.py missing"; exit 1; }
# same -std / -include / -O3 / -gencode as kernel/Makefile (SMS=80) + DEBUG_BENCHMARK=1 so the kernel cudaEvents are recorded
COMMON="-ccbin g++ -std=c++17 -include cstdint -O3 -lineinfo -gencode arch=compute_80,code=sm_80 -I/usr/local/cuda/include -I../parallel-hashmap -Xcompiler -fPIC -Xcompiler -O3 -Xcompiler -march=native -Xcompiler -pthread"
DEFS="-DNOYR=1 -DPOPCOUNT=0 -DNDEBUG -DTEMPLATED_DIM -DMAX_SIEVING_DIM=144 -DGPUVECNUM=65536 -DHAVE_CUDA -DDEBUG_BENCHMARK=1"
grep -q -- '-DG6K_P_INT8_SAFE_EPILOGUE' ../Makefile.local 2>/dev/null && SAFE="-DG6K_P_INT8_SAFE_EPILOGUE" || SAFE=""
for variant in half int8; do
    EXTRA=""
    [ "$variant" = int8 ] && EXTRA="-DG6K_P_INT8 $SAFE"
    echo "== building bench_sieving_$variant ($EXTRA)"
    $NVCC $COMMON $DEFS $EXTRA -c GPUStreamGeneral.cu -o GPUStreamGeneral_bench_$variant.o
    $NVCC $COMMON $DEFS $EXTRA bench_sieving.cpp GPUStreamGeneral_bench_$variant.o -o bench_sieving_$variant -lcublas -lcurand
done
RUN_FAIL=0
run() {   # run <label> <logfile> <env...> -- <cmd...>   (full output in $OUT/<logfile>, summary lines on stdout, exit status recorded)
    local label=$1 logf=$2 rc=0; shift 2
    echo "== $label"
    "$@" > "$OUT/$logf" 2>&1 || rc=$?
    grep -E '^bench_sieving:|^[0-9]+ [0-9]+ |^[0-9.e+]+ [0-9.]+ [0-9.]+$|int8-shadow|G6K_P_INT8|CUDA Error' "$OUT/$logf" || true
    echo "   exit=$rc  (log: $OUT/$logf)"
    [ "$rc" -eq 0 ] || RUN_FAIL=1
}
echo "== 1. kernel-only timing (bench mode 1), bucket 65536, 8 streams; compare the per-stream kernel-only rates"
for n in 120 132; do
    for triple in 0 1; do
        run "fp16  n=$n triple=$triple"          half_n${n}_t${triple}.log                     ./bench_sieving_half 65536 1 $n $triple
        run "int8  n=$n triple=$triple (MODE=1)" int8_n${n}_t${triple}.log env G6K_P_INT8_MODE=1 ./bench_sieving_int8 65536 1 $n $triple
    done
done
echo "== 1b. wall-clock sanity, kernel-only loop (bench mode 0, data sent once): n=132 triple=1"
run "fp16 mode0 n=132" half_mode0_n132.log ./bench_sieving_half 65536 0 132 1
run "int8 mode0 n=132" int8_mode0_n132.log env G6K_P_INT8_MODE=1 ./bench_sieving_int8 65536 0 132 1
echo "== 2. synthetic shadow gate (MODE=2: fp16 drives, int8 compared per bucket), lenbound 1.2, triple=1"
for n in 120 132; do
    run "shadow n=$n" shadow_synth_n${n}.log env G6K_P_INT8_MODE=2 G6K_P_INT8_REPORT=256 ./bench_sieving_int8 65536 1 $n 1 1.2
done
VD120=128; VD132=160
python3 "$HERE/shadow_gate.py" "$OUT/shadow_synth_n120.log" "$OUT/shadow_synth_n132.log" --expect-vecdim $VD120 $VD132 \
        --max-missed 1.0 --max-ovf 0 --min-true 1000 --json "$OUT/shadow_gate.json" | tee "$OUT/shadow_gate.txt"
rc=${PIPESTATUS[0]}
echo "== logs in $OUT ; SHADOW gate rc=$rc (0 = PASS) ; bench runs with non-zero exit: $RUN_FAIL"
[ "$RUN_FAIL" -eq 0 ] || exit 1
exit $rc
