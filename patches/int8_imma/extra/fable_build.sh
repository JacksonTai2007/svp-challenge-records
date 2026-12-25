#!/usr/bin/env bash
# Build the int8-storage variant in the isolated tree /opt/svp_stack/g6k-int8 (library renamed libG6K8.so so it can never be mixed with production).
set -u
T=/opt/svp_stack/g6k-int8
source /opt/svp_stack/activate.sh
export PYTHONPATH=$T
export LD_LIBRARY_PATH=$T/kernel:${LD_LIBRARY_PATH:-}
cd $T
echo "[BUILD $(date -u +%T)] EXTRAFLAGS: $(grep ^EXTRAFLAGS Makefile.local)"
echo "[BUILD $(date -u +%T)] kernel: make clean + make -j4 (nice 19)"
nice -n 19 make -C kernel clean >/dev/null 2>&1
nice -n 19 make -C kernel -j4 2>&1 | grep -vE "^\s*$" | tail -n 25
echo "[BUILD $(date -u +%T)] kernel rc=${PIPESTATUS[0]}"
rm -rf build g6k/siever*.so g6k/siever_params*.so
echo "[BUILD $(date -u +%T)] cython build_ext"
nice -n 19 python setup.py build_ext --inplace 2>&1 | grep -iE "error|warning: .*siever|Compiling|g\+\+ .*siever\.cpp" | tail -n 12
echo "[BUILD $(date -u +%T)] cython rc=${PIPESTATUS[0]}"
ls -la kernel/libG6K8.so g6k/*.so 2>&1
echo "[BUILD $(date -u +%T)] sizeof check"
EXTRA=$(sed -nE 's/^EXTRAFLAGS=//p' Makefile.local)
cat > /tmp/sz.cpp <<'CPP'
#include "siever.h"
#include <cstdio>
std::atomic<uint64_t> g6k_xt_overflow_count{0};
int main(){ printf("sizeof(Entry)=%zu sizeof(CompressedEntry)=%zu sizeof(XT)=%zu MAX_SIEVING_DIM=%d\n", sizeof(Entry), sizeof(CompressedEntry), sizeof(XT), (int)MAX_SIEVING_DIM); return 0; }
CPP
g++ -std=c++17 -include cstdint $EXTRA -I$T/kernel -I$T/parallel-hashmap -I/usr/local/cuda/include /tmp/sz.cpp -o /tmp/sz 2>&1 | tail -n 3 && /tmp/sz
python - <<'PY'
import g6k
from g6k.siever import Siever
print("import OK from", g6k.__file__, "| has xt_overflow_count:", hasattr(Siever, "xt_overflow_count"))
PY
echo "[BUILD $(date -u +%T)] done"
