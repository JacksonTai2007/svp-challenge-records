#!/usr/bin/env bash
# apply_and_build.sh - node side helper for the qi_overlap patch (G6K-GPU-Tensor).
#
#   bash apply_and_build.sh [SRC=/opt/svp_stack/g6k-gpu] [DST=/opt/svp_stack/g6k-gpu-qi] [PATCH=<this dir>/qi_overlap.patch] [JOBS=12]
#
# The production tree SRC is NEVER modified. The script
#   0. records the THP state of production: madvise references in SRC/kernel/libG6K.so and
#      Rss/AnonHugePages of every running process that has libG6K.so mapped (read-only, nothing is signalled)
#   1. copies SRC to DST (cp -a; DST must not exist)
#   2. re-targets the hard-coded rpath/-L (/opt/svp_stack/g6k-gpu/kernel) in DST/kernel/Makefile, DST/setup.py
#      and DST/Makefile.local to DST/kernel, so DST binaries never resolve the production libG6K.so
#   3. applies the patch in DST (git apply, falls back to patch -p1)
#   4. rebuilds DST/kernel/libG6K.so and the Cython extensions with the EXISTING Makefile.local
#      (production EXTRAFLAGS unchanged; nvcc re-compiles cuda/GPUStreamGeneral.cu because siever.h changed)
#   5. verifies: new symbol present, RUNPATH/RPATH of the extensions point at DST/kernel, the imported g6k and the
#      mapped libG6K.so come from DST, and prints the madvise count of the new .so (expected 0 -> no THP, see README 8)
#
# Run the A/B with:  export PYTHONPATH=DST ; python3 bench_qi_overlap.py ... --expect-g6k-dir DST
# Runtime switch (same binary): G6K_QI_OVERLAP unset/0 -> legacy path (default), G6K_QI_OVERLAP=1 -> overlapped Qi.
# Rollback: rm -rf DST. Never copy DST/kernel/libG6K.so or DST/g6k/*.so over the production tree: the deployed
# production libG6K.so carries a hugepage (madvise) patch that exists only in that binary, not in the sources.
set -euo pipefail

SRC="${1:-/opt/svp_stack/g6k-gpu}"
DST="${2:-/opt/svp_stack/g6k-gpu-qi}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH="${3:-$HERE/qi_overlap.patch}"
JOBS="${4:-12}"
PROD_KERNEL_LITERAL="/opt/svp_stack/g6k-gpu/kernel"   # literal hard-coded in kernel/Makefile and setup.py

die() { echo "ERROR: $*" >&2; exit 1; }

[ -d "$SRC/kernel" ] || die "$SRC/kernel not found"
[ -f "$PATCH" ] || die "patch $PATCH not found"
[ -f "$SRC/Makefile.local" ] || die "$SRC/Makefile.local missing (run ./rebuild.sh --onlyconf ... in the production tree first)"
PATCH="$(cd "$(dirname "$PATCH")" && pwd)/$(basename "$PATCH")"
SRC="$(realpath -m "$SRC")"
DST="$(realpath -m "$DST")"
[ "$SRC" != "$DST" ] || die "DST must differ from SRC: this script never builds in the production tree"
case "$DST/" in "$SRC"/*) die "DST must not be inside SRC";; esac
case "$SRC/" in "$DST"/*) die "SRC must not be inside DST";; esac
if [ -e "$DST" ]; then
    die "$DST already exists; remove it yourself (rm -rf) if it is a stale copy. Refusing to overwrite."
fi
grep -q -- '-DHAVE_CUDA' "$SRC/Makefile.local" || die "$SRC/Makefile.local has no -DHAVE_CUDA"
if grep -q 'gpu_insert_queue_overlapped' "$SRC/kernel/gpu_sieve.cpp" 2>/dev/null; then
    die "$SRC/kernel/gpu_sieve.cpp already contains the qi_overlap code (the production tree should be unpatched)"
fi

echo "== 0. production THP state (read-only) =="
if command -v strings >/dev/null 2>&1 && [ -f "$SRC/kernel/libG6K.so" ]; then
    MADV_PROD="$(strings -a "$SRC/kernel/libG6K.so" | grep -c madvise || true)"
else
    MADV_PROD="unknown (no strings(1) or no libG6K.so)"
fi
echo "production $SRC/kernel/libG6K.so madvise references: $MADV_PROD"
echo "production kernel sources madvise references: $(grep -rl madvise "$SRC/kernel" "$SRC/cuda" 2>/dev/null | wc -l) file(s)"
for maps in /proc/[0-9]*/maps; do
    pid="${maps#/proc/}"; pid="${pid%/maps}"
    if grep -q 'libG6K' "$maps" 2>/dev/null; then
        echo "-- pid $pid: $(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | cut -c1-120)"
        grep -E 'libG6K' "$maps" | awk '{print $6}' | sort -u | sed 's/^/     mapped: /'
        grep -E '^(Rss|AnonHugePages)' "/proc/$pid/smaps_rollup" 2>/dev/null | sed 's/^/     /' || true
    fi
done
case "$MADV_PROD" in
    0|unknown*) ;;
    *) echo "NOTE: the production .so has a madvise (THP) patch that is NOT in the sources; the rebuilt DST binaries will lack it."
       echo "      Use DST only for the A/B / KAT; never copy DST binaries over $SRC." ;;
esac

echo "== 1. copying $SRC -> $DST =="
cp -a "$SRC" "$DST"
cd "$DST"
rm -f kernel/*.o cuda/*.o 2>/dev/null || true      # force a full rebuild in the copy (siever.h changes anyway)

echo "== 2. re-targeting rpath/-L to $DST/kernel =="
for f in kernel/Makefile setup.py Makefile.local; do
    [ -f "$f" ] || continue
    if grep -q -- "$PROD_KERNEL_LITERAL" "$f"; then
        sed -i "s#${PROD_KERNEL_LITERAL}#${DST}/kernel#g" "$f"
    fi
    if [ "$SRC/kernel" != "$PROD_KERNEL_LITERAL" ] && grep -q -- "$SRC/kernel" "$f"; then
        sed -i "s#${SRC}/kernel#${DST}/kernel#g" "$f"
    fi
done
grep -q -- "$DST/kernel" kernel/Makefile || die "kernel/Makefile does not reference $DST/kernel after re-targeting; check its -L/-rpath manually"
grep -q -- "$DST/kernel" setup.py || die "setup.py does not reference $DST/kernel after re-targeting; check library_dirs manually"
if grep -q -- "$PROD_KERNEL_LITERAL" kernel/Makefile setup.py Makefile.local 2>/dev/null; then
    die "a reference to $PROD_KERNEL_LITERAL survived in kernel/Makefile, setup.py or Makefile.local"
fi
echo "-- build flags (unchanged) --"
grep -E '^(EXTRAFLAGS|HAVE_CUDA|NVCC)=' Makefile.local
grep -E 'rpath' kernel/Makefile

echo "== 3. applying $PATCH in $DST =="
if git apply --check "$PATCH" 2>/dev/null; then
    git apply "$PATCH"
else
    patch -p1 --dry-run < "$PATCH"
    patch -p1 < "$PATCH"
fi
grep -q 'gpu_insert_queue_overlapped' kernel/gpu_sieve.cpp || die "patch did not land in kernel/gpu_sieve.cpp"
grep -q 'GpuInsertState' kernel/siever.h || die "patch did not land in kernel/siever.h"
echo "patch applied"

echo "== 4a. building $DST/kernel/libG6K.so (-j$JOBS; nvcc step takes several minutes) =="
if ! make -C kernel -j"$JOBS" 2>&1 | tee build_kernel.log; then
    die "make -C kernel failed (see $DST/build_kernel.log)"
fi

echo "== 4b. rebuilding Cython extensions in $DST =="
rm -f g6k/siever.cpp g6k/siever_params.cpp g6k/*.so
if ! ( python3 setup.py build_ext --inplace -j"$JOBS" || python3 setup.py build_ext --inplace ) 2>&1 | tee build_ext.log; then
    die "setup.py build_ext failed (see $DST/build_ext.log)"
fi
ls g6k/siever*.so >/dev/null 2>&1 || die "no g6k/siever*.so produced (see $DST/build_ext.log)"

echo "== 5. verification =="
nm -DC kernel/libG6K.so | grep -q 'gpu_insert_queue_overlapped' || die "new symbol missing in kernel/libG6K.so"
echo "OK: Siever::gpu_insert_queue_overlapped present in $DST/kernel/libG6K.so"
if command -v readelf >/dev/null 2>&1; then
    for so in g6k/siever*.so g6k/siever_params*.so; do
        rp="$(readelf -d "$so" | grep -E 'RPATH|RUNPATH' || true)"
        echo "$so: ${rp:-<no RPATH/RUNPATH>}"
        echo "$rp" | grep -q -- "$DST/kernel" || echo "WARNING: $so has no RPATH/RUNPATH entry for $DST/kernel; rely on LD_LIBRARY_PATH=$DST/kernel"
    done
fi
if command -v strings >/dev/null 2>&1; then
    MADV_NEW="$(strings -a kernel/libG6K.so | grep -c madvise || true)"
    echo "madvise references: production=$MADV_PROD  rebuilt=$MADV_NEW"
    if [ "$MADV_NEW" = "0" ] && [ "$MADV_PROD" != "0" ]; then
        echo "WARNING: rebuilt libG6K.so has NO madvise/THP patch (expected: it is binary-only in production)."
        echo "         A/B legacy-vs-overlap inside $DST is fair, but absolute B/P times are not production's;"
        echo "         do not deploy these binaries."
    fi
fi
PYTHONPATH="$DST" LD_LIBRARY_PATH="$DST/kernel${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" python3 - "$DST" <<'PY'
import os, sys
want = os.path.realpath(sys.argv[1])
import g6k
pkg = os.path.realpath(os.path.dirname(os.path.dirname(g6k.__file__)))
libs = sorted({l.split()[5] for l in open("/proc/self/maps") if len(l.split()) >= 6 and "libG6K" in l.split()[5]})
print("g6k package dir :", pkg)
print("libG6K mapped   :", libs)
ok = (pkg == want) and libs and all(os.path.realpath(p).startswith(want + os.sep) for p in libs)
print("tree check      :", "OK" if ok else "MISMATCH")
sys.exit(0 if ok else 1)
PY
[ $? -eq 0 ] || die "tree check failed: the DST build does not load its own g6k/libG6K.so"

cat <<EOT

Done. Production tree $SRC untouched.
Test tree: $DST  (rollback: rm -rf $DST)

Run the A/B / KAT from any directory with:
  export PYTHONPATH=$DST
  export LD_LIBRARY_PATH=$DST/kernel\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}
  python3 $HERE/bench_qi_overlap.py ... --mode legacy  --expect-g6k-dir $DST ...
  python3 $HERE/bench_qi_overlap.py ... --mode overlap --expect-g6k-dir $DST ...
G6K_QI_OVERLAP unset/0 -> legacy (default), 1 -> overlapped Qi; bench_qi_overlap.py sets it from --mode.
EOT
