# patches/

Our changes to [WvanWoerden/G6K-GPU-Tensor](https://github.com/WvanWoerden/G6K-GPU-Tensor), branch `python3`, commit `b974e22173ff928633777578e31f9074330ec4e4`.
Upstream has no LICENSE file, so we ship **only diffs**, never full upstream files or compiled binaries. The diffs are licensed GPL-2.0-or-later (G6K itself is GPL-2.0).

| directory | what it does | status in the campaign |
|---|---|---|
| `max144_thp/` | `MAX_SIEVING_DIM=144` build (saves 32 B per vector vs 160), `madvise(MADV_HUGEPAGE)` on the big arrays in `Siever::reserve`, `shortest_x(_np)` accessors in `siever.pyx` | **production** on every node; `extra/` holds our build glue (`Makefile.local`, `.build_cpu_flags`, `activate.sh`) |
| `vecdim144/` | a dedicated VECDIM=144 tensor-core kernel instance instead of padding n=129..144 to 160 (−11% wasted MMA work) | designed and unit-tested offline; not deployed before the campaign moved to shallow sieves |
| `qi_overlap/` | overlap the CPU-only queue-insert phase with the GPU phase (`G6K_QI_OVERLAP` switch); `qi_overlap.patch` is the reviewed patch, `qi_overlap_vs_upstream.diff` the as-built tree | **rejected**: correct (identical known-answer result) but 2.1–3.6× slower per pump in the two-slot layout; the host's 12 vCPUs were the bottleneck |
| `int8_imma/` | int8 IMMA pair-search prototype behind `-DG6K_P_INT8` (176 B entries); `int8_imma.patch` is the design patch, `int8_full_tree.diff` the tree that was built and crashed | **rejected**: CUDA error at the first dual-hash layer, tens of millions of coordinate overflows |
| `bgj_bench/` | thread configuration for a known-answer benchmark of the competing BGJ-Sieve-GPU engine | benchmark lost with the node |

Apply: `git clone -b python3 https://github.com/WvanWoerden/G6K-GPU-Tensor && cd G6K-GPU-Tensor && git checkout b974e22173ff928633777578e31f9074330ec4e4 && git apply --directory=. ../patches/max144_thp/max_sieving_dim_144.diff`,
then build with `EXTRAFLAGS="-DNOYR=1 -DPOPCOUNT=0 -DNDEBUG -DTEMPLATED_DIM -DMAX_SIEVING_DIM=144 -DGPUVECNUM=65536 -DHAVE_CUDA"`, `-march=native`, `-gencode arch=compute_80,code=sm_80` (the sub-directory READMEs cover the others).
