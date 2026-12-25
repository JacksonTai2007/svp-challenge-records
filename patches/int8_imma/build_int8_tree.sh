#!/usr/bin/env bash
# =============================================================================
# build_int8_tree.sh -- node-side build of the int8 IMMA test tree (G6K-GPU-Tensor, A100 sm_80, CUDA 13).
#
#   bash build_int8_tree.sh [SRC=/opt/svp_stack/g6k-gpu] [DST=/opt/svp_stack/g6k-gpu-int8] [PATCH=<this dir>/int8_imma.patch] [JOBS=12]
#
# The production tree SRC is NEVER modified.  Steps:
#   1. cp -a SRC DST (DST must not exist)
#   2. re-target the hard-coded "/opt/svp_stack/g6k-gpu/kernel" (-L / -Wl,-rpath in kernel/Makefile, library_dirs in setup.py,
#      and Makefile.local if present) to DST/kernel -- otherwise g6k/siever.so built in DST would link against and, through
#      DT_RPATH, load the PRODUCTION fp16-only libG6K.so and every A/B would silently compare fp16 with fp16.
#   3. git apply int8_imma.patch (fallback: patch -p1); sanity-grep the landed symbols
#   4. append -DG6K_P_INT8 to EXTRAFLAGS in DST/Makefile.local (production flags otherwise unchanged; nvcc -gencode sm_80
#      comes from kernel/Makefile SMS=80), full rebuild of kernel/libG6K.so and the Cython extensions
#   5. verify: the banner string "[G6K_P_INT8] P-phase mode=" exists in DST/kernel/libG6K.so, RPATH/RUNPATH of the
#      extensions point at DST/kernel, `import g6k` from DST maps DST/kernel/libG6K.so (never the production one)
#   6. build + run probe_int8_frag_layout.cu (accumulator layout); on MISMATCH print the SAFE-epilogue rebuild command
# Runtime switch (same binary): G6K_P_INT8_MODE unset/0 = production fp16 path, 2 = shadow, 1 = int8 (only after the gates).
# Rollback: rm -rf DST.  Never copy DST binaries over SRC (the deployed production libG6K.so carries a THP/madvise patch
# that exists only in that binary).
# =============================================================================
set -euo pipefail

SRC="${1:-/opt/svp_stack/g6k-gpu}"
DST="${2:-/opt/svp_stack/g6k-gpu-int8}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH="${3:-$HERE/int8_imma.patch}"
JOBS="${4:-12}"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
PROD_KERNEL_LITERAL="/opt/svp_stack/g6k-gpu/kernel"

die() { echo "ERROR: $*" >&2; exit 1; }

[ -d "$SRC/kernel" ] || die "$SRC/kernel not found"
[ -f "$PATCH" ] || die "patch $PATCH not found"
[ -f "$SRC/Makefile.local" ] || die "$SRC/Makefile.local missing"
PATCH="$(cd "$(dirname "$PATCH")" && pwd)/$(basename "$PATCH")"
SRC="$(realpath -m "$SRC")"; DST="$(realpath -m "$DST")"
[ "$SRC" != "$DST" ] || die "DST must differ from SRC"
case "$DST/" in "$SRC"/*) die "DST must not be inside SRC";; esac
[ -e "$DST" ] && die "$DST already exists; rm -rf it yourself if it is stale (refusing to overwrite)"
grep -q -- '-DHAVE_CUDA' "$SRC/Makefile.local" || die "$SRC/Makefile.local has no -DHAVE_CUDA"
grep -q 'kernel_triple_sieve_int8' "$SRC/cuda/GPUStreamGeneral.cu" && die "$SRC already contains the int8 code (production tree must be unpatched)"
echo "== production flags =="; grep -E '^EXTRAFLAGS=' "$SRC/Makefile.local"
wc -l < "$SRC/cuda/GPUStreamGeneral.cu" | sed 's/^/GPUStreamGeneral.cu lines: /'   # snapshot the patch was made from: 3092

echo "== 1. cp -a $SRC -> $DST =="
cp -a "$SRC" "$DST"
cd "$DST"
rm -f kernel/*.o cuda/*.o g6k/*.so g6k/siever.cpp g6k/siever_params.cpp 2>/dev/null || true
rm -rf build 2>/dev/null || true

echo "== 2. re-target rpath/-L/library_dirs to $DST/kernel =="
for f in kernel/Makefile setup.py Makefile.local; do
    [ -f "$f" ] || continue
    grep -q -- "$PROD_KERNEL_LITERAL" "$f" && sed -i "s#${PROD_KERNEL_LITERAL}#${DST}/kernel#g" "$f"
    [ "$SRC/kernel" != "$PROD_KERNEL_LITERAL" ] && grep -q -- "$SRC/kernel" "$f" && sed -i "s#${SRC}/kernel#${DST}/kernel#g" "$f"
done
grep -q -- "$DST/kernel" kernel/Makefile || die "kernel/Makefile does not reference $DST/kernel after re-targeting"
grep -q -- "$DST/kernel" setup.py || die "setup.py does not reference $DST/kernel after re-targeting"
grep -q -- "$PROD_KERNEL_LITERAL" kernel/Makefile setup.py Makefile.local 2>/dev/null && die "a reference to $PROD_KERNEL_LITERAL survived"
grep -E 'rpath' kernel/Makefile

echo "== 3. apply $PATCH =="
if git apply --check -p1 "$PATCH" 2>/dev/null; then git apply -p1 "$PATCH"; else patch -p1 --dry-run < "$PATCH" && patch -p1 < "$PATCH"; fi
grep -q 'kernel_triple_sieve_int8' cuda/GPUStreamGeneral.cu || die "patch did not land in cuda/GPUStreamGeneral.cu"
grep -q 'p_insert_bound' kernel/gpu_sieve.cpp || die "patch did not land in kernel/gpu_sieve.cpp"
grep -q 'int8_frag_traits' cuda/cuda_tensor_wmma.hpp || die "patch did not land in cuda/cuda_tensor_wmma.hpp"
grep -q '__shared__ __align__(16) int32_t a_thr_len' cuda/GPUStreamGeneral.cu || die "threshold arrays lack __align__(16) (stale patch?)"
echo "patch applied"

echo "== 4. EXTRAFLAGS += -DG6K_P_INT8, full rebuild (-j$JOBS) =="
grep -q -- '-DG6K_P_INT8' Makefile.local || sed -i 's/^EXTRAFLAGS=\(.*\)$/EXTRAFLAGS=\1 -DG6K_P_INT8/' Makefile.local
grep -E '^EXTRAFLAGS=' Makefile.local
grep -q -- '-DG6K_P_INT8' Makefile.local || die "could not add -DG6K_P_INT8 to Makefile.local"
if ! make -C kernel -j"$JOBS" 2>&1 | tee build_kernel.log; then die "make -C kernel failed (see $DST/build_kernel.log)"; fi
grep -iE 'warning.*(int8|G6K_P_INT8|kernel_triple_sieve_int8)' build_kernel.log | head -n 20 || true
if ! ( python3 setup.py build_ext --inplace -j"$JOBS" || python3 setup.py build_ext --inplace ) 2>&1 | tee build_ext.log; then die "setup.py build_ext failed (see $DST/build_ext.log)"; fi
ls g6k/siever*.so >/dev/null 2>&1 || die "no g6k/siever*.so produced"

echo "== 5. verification =="
strings -a kernel/libG6K.so | grep -q 'G6K_P_INT8\] P-phase mode' || die "banner string missing in $DST/kernel/libG6K.so: -DG6K_P_INT8 did not reach the nvcc compile"
echo "OK: int8 code present in $DST/kernel/libG6K.so"
if command -v readelf >/dev/null 2>&1; then
    for so in g6k/siever*.so g6k/siever_params*.so; do
        rp="$(readelf -d "$so" | grep -E 'RPATH|RUNPATH' || true)"
        echo "$so: ${rp:-<no RPATH/RUNPATH>}"
        echo "$rp" | grep -q -- "$DST/kernel" || echo "WARNING: $so has no RPATH/RUNPATH for $DST/kernel; LD_LIBRARY_PATH=$DST/kernel is then mandatory"
        echo "$rp" | grep -q -- "$PROD_KERNEL_LITERAL" && die "$so still carries an RPATH to the production kernel dir"
    done
fi
PYTHONPATH="$DST" LD_LIBRARY_PATH="$DST/kernel${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" python3 - "$DST" <<'PY'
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
echo "OK: import g6k from $DST maps $DST/kernel/libG6K.so"

echo "== 6. accumulator-layout probe (FAST epilogue assumption) =="
if [ -f "$HERE/probe_int8_frag_layout.cu" ] && [ -x "$NVCC" ]; then
    "$NVCC" -std=c++17 -O2 -gencode arch=compute_80,code=sm_80 -o "$DST/probe_int8_frag_layout" "$HERE/probe_int8_frag_layout.cu"
    if "$DST/probe_int8_frag_layout" | tee "$DST/probe_int8_frag_layout.txt" | grep -q 'ACC LAYOUT OK'; then
        echo "probe: ACC LAYOUT OK -> FAST epilogue valid on this GPU"
    else
        echo "probe: MISMATCH -> rebuild with the layout-agnostic epilogue:"
        echo "  sed -i 's/-DG6K_P_INT8\$/-DG6K_P_INT8 -DG6K_P_INT8_SAFE_EPILOGUE/' $DST/Makefile.local && make -C $DST/kernel -j$JOBS && (cd $DST && rm -f g6k/*.so g6k/siever*.cpp && python3 setup.py build_ext --inplace -j$JOBS)"
        exit 3
    fi
else
    echo "probe skipped ($HERE/probe_int8_frag_layout.cu or $NVCC missing) -- run it before trusting MODE=1"
fi

cat <<EOT

Done. Production tree $SRC untouched; test tree $DST (rollback: rm -rf $DST).
Use it with:
  export PYTHONPATH=$DST
  export LD_LIBRARY_PATH=$DST/kernel\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}
  G6K_P_INT8_MODE=2 ...   (shadow)      G6K_P_INT8_MODE=1 ...   (int8 drives the sieve, only after the gates)
The first P-phase call prints "[G6K_P_INT8] P-phase mode=<m> ..." on stderr: that banner is the mandatory evidence
that the int8-enabled library was loaded; abort any A/B whose int8 log lacks it.
EOT
