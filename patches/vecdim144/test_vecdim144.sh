#!/bin/bash
# Build and run the VECDIM=144 GPU-vs-CPU reference test.
# Run from the g6k-gpu/cuda directory AFTER `make -C ../kernel` (needs ../cuda/GPUStreamGeneral.o
# compiled with the same EXTRAFLAGS, because Entry's layout depends on MAX_SIEVING_DIM/NOYR).
#
#   cd /path/to/g6k-gpu/cuda && ./test_vecdim144.sh            # default dims 128 132 140 144 150
#   cd /path/to/g6k-gpu/cuda && ./test_vecdim144.sh --bench 128 132 150
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f ../Makefile.local ]; then echo "../Makefile.local missing (run ../rebuild.sh --onlyconf)"; exit 2; fi
if [ ! -f GPUStreamGeneral.o ]; then echo "GPUStreamGeneral.o missing (run: make -C ../kernel)"; exit 2; fi

EXTRAFLAGS=$(grep '^EXTRAFLAGS=' ../Makefile.local | cut -d= -f2-)
CUDA_PATH=$(grep '^CUDA_PATH=' ../Makefile.local | cut -d= -f2-)
NVCC=$(grep '^NVCC=' ../Makefile.local | cut -d= -f2-)
: "${CUDA_PATH:=/usr/local/cuda}"
: "${NVCC:=$CUDA_PATH/bin/nvcc}"
SM=${SM:-80}

echo "EXTRAFLAGS = $EXTRAFLAGS"
"$NVCC" -ccbin g++ -std=c++17 -O3 -include cstdint \
    -Xcompiler -fPIC -Xcompiler -O3 -Xcompiler -march=native -Xcompiler -pthread \
    $EXTRAFLAGS -I../parallel-hashmap -I"$CUDA_PATH/include" \
    -gencode arch=compute_${SM},code=sm_${SM} -lineinfo \
    test_vecdim144.cpp GPUStreamGeneral.o -L"$CUDA_PATH/lib64" -lcudart -lcublas -lcurand -o test_vecdim144

./test_vecdim144 "$@"
