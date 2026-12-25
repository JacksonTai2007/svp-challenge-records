#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
apply_edits.py  --  reproducible source edits for the VECDIM=144 patch (G6K-GPU-Tensor).

Usage:  python apply_edits.py <path-to-g6k-gpu-tree-copy>

Every edit is an exact-anchor replacement; the script aborts if an anchor is not
found exactly the expected number of times, so it can never silently mis-patch.
The script is idempotent-unsafe on purpose (run it once on a pristine copy).
"""
import re
import sys
from pathlib import Path


def read(p: Path) -> str:
    return p.read_text(encoding="utf-8", newline="")


def write(p: Path, s: str) -> None:
    p.write_text(s, encoding="utf-8", newline="")


def replace_n(text: str, old: str, new: str, n: int, what: str) -> str:
    c = text.count(old)
    if c != n:
        sys.exit(f"[apply_edits] anchor for '{what}' found {c} times, expected {n}")
    return text.replace(old, new)


def replace_once(text: str, old: str, new: str, what: str) -> str:
    return replace_n(text, old, new, 1, what)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root = Path(sys.argv[1])
    h_path = root / "cuda" / "GPUStreamGeneral.h"
    cu_path = root / "cuda" / "GPUStreamGeneral.cu"
    gs_path = root / "kernel" / "gpu_sieve.cpp"
    for p in (h_path, cu_path, gs_path):
        if not p.is_file():
            sys.exit(f"[apply_edits] missing {p}")

    # ------------------------------------------------------------------ #
    # 1. VECDIM selection (single source of truth: n_to_vecdim)
    # ------------------------------------------------------------------ #
    h = read(h_path)
    h = replace_once(
        h,
        "inline int n_to_vecdim( const uint32_t n ) {\n"
        "    return ((n+31)/32) * 32;\n"
        "}\n",
        "// Padded vector dimension used by every GPU kernel and buffer.\n"
        "// Kernels are instantiated for VECDIM in {32, 64, 96, 128, 144, 160}.\n"
        "// 144 (= 9 wmma fragments of 16 columns) serves n = 129..144 so that these sieving\n"
        "// dimensions no longer pay for 160-wide inner products (10% less tensor-core work,\n"
        "// 10% less H2D/global traffic, 19% smaller mu_R GEMM).\n"
        "// NOTE: kernel/gpu_sieve.cpp must use this same function to detect VECDIM changes.\n"
        "inline int n_to_vecdim( const uint32_t n ) {\n"
        "    if( n > 128 and n <= 144 )\n"
        "        return 144;\n"
        "    return ((n+31)/32) * 32;\n"
        "}\n",
        "n_to_vecdim",
    )
    write(h_path, h)

    gs = read(gs_path)
    gs = replace_once(
        gs,
        "    int new_VECDIM = ((n+31)/32)*32;\n",
        "    // must be the same mapping as GPUStreamGeneral (constructor uses n_to_vecdim),\n"
        "    // otherwise a VECDIM change (e.g. 144 -> 160 at n = 145) would not re-allocate the streams\n"
        "    int new_VECDIM = n_to_vecdim(n);\n",
        "gpu_sieve.cpp new_VECDIM",
    )
    # Psflops column: count the work the kernel really does (VECDIM), not a 32-rounded n.
    # With VECDIM=144 the old formula would over-report the processing throughput by 160/144.
    gs = replace_once(
        gs,
        "                total_flops += double(buckets[i].size) * double(buckets[i].size) * ((n+31)/32)*32;\n",
        "                total_flops += double(buckets[i].size) * double(buckets[i].size) * n_to_vecdim(n); // true kernel width (144 for n=129..144)\n",
        "gpu_sieve.cpp Psflops width",
    )
    write(gs_path, gs)

    # ------------------------------------------------------------------ #
    # 2. GPUStreamGeneral.cu kernels
    # ------------------------------------------------------------------ #
    cu = read(cu_path)

    # 2a. warp-strided per-coordinate kernels: elmts = ceil(VECDIM/32) + lane guards
    cu = replace_n(
        cu,
        "    constexpr int elmts = VECDIM / WARP_SIZE;\n",
        "    // ceil(VECDIM/32): for VECDIM=144 this is 5 chunks, the last one covering lanes 0..15 only\n"
        "    constexpr int elmts = (VECDIM + WARP_SIZE - 1) / WARP_SIZE;\n",
        4,
        "elmts (postprocess/recompute_len/check_len/recompute_uid)",
    )

    # kernel_postprocess: B_yr preload
    cu = replace_once(
        cu,
        "        for( int i = 0; i < elmts; i++ ) {\n"
        "            B_yr_reg[i] = B_yr[WARP_SIZE*i + threadIdx.x%32];\n"
        "        }\n",
        "        for( int i = 0; i < elmts; i++ ) {\n"
        "            B_yr_reg[i] = ( WARP_SIZE*i + int(threadIdx.x%32) < VECDIM ) ? B_yr[WARP_SIZE*i + threadIdx.x%32] : 0.f;\n"
        "        }\n",
        "postprocess B_yr preload",
    )
    # kernel_postprocess: pair loop
    cu = replace_once(
        cu,
        "            for( int i = 0; i < elmts; i++ ) {\n"
        "                float yrx = *(A_yr_ptr_x + i * WARP_SIZE);\n"
        "                float yry = *(A_yr_ptr_y + i * WARP_SIZE);\n"
        "                float yr = yrx - yry;\n"
        "                len += yr * yr;\n"
        "            }\n",
        "            for( int i = 0; i < elmts; i++ ) {\n"
        "                if( WARP_SIZE*i + int(threadIdx.x%32) < VECDIM ) {\n"
        "                    float yrx = *(A_yr_ptr_x + i * WARP_SIZE);\n"
        "                    float yry = *(A_yr_ptr_y + i * WARP_SIZE);\n"
        "                    float yr = yrx - yry;\n"
        "                    len += yr * yr;\n"
        "                }\n"
        "            }\n",
        "postprocess pair loop",
    )
    # kernel_postprocess: triple loop
    cu = replace_once(
        cu,
        "            for( int i = 0; i < elmts; i++ ) {\n"
        "                float yrx = *(A_yr_ptr_x + i * WARP_SIZE);\n"
        "                float yry = *(A_yr_ptr_y + i * WARP_SIZE);\n"
        "                float yr = B_len_reg * B_yr_reg[i] - yrx - yry;\n"
        "                len += yr * yr;\n"
        "            }\n",
        "            for( int i = 0; i < elmts; i++ ) {\n"
        "                if( WARP_SIZE*i + int(threadIdx.x%32) < VECDIM ) {\n"
        "                    float yrx = *(A_yr_ptr_x + i * WARP_SIZE);\n"
        "                    float yry = *(A_yr_ptr_y + i * WARP_SIZE);\n"
        "                    float yr = B_len_reg * B_yr_reg[i] - yrx - yry;\n"
        "                    len += yr * yr;\n"
        "                }\n"
        "            }\n",
        "postprocess triple loop",
    )
    # kernel_recompute_len
    cu = replace_once(
        cu,
        "        for(uint32_t i = 0; i < elmts; i++ ) {\n"
        "            float yr = *(A_yr_ptr + i * WARP_SIZE);\n"
        "            len += yr * yr;\n"
        "        }\n",
        "        for(uint32_t i = 0; i < elmts; i++ ) {\n"
        "            if( int(WARP_SIZE*i + threadIdx.x%32) < VECDIM ) {\n"
        "                float yr = *(A_yr_ptr + i * WARP_SIZE);\n"
        "                len += yr * yr;\n"
        "            }\n"
        "        }\n",
        "recompute_len loop",
    )
    # kernel_check_len
    cu = replace_once(
        cu,
        "        for( int i = 0; i < elmts; i++ ) {\n"
        "            float yr = *(A_yr_ptr + i * WARP_SIZE);\n"
        "            len += yr * yr;\n"
        "        }\n",
        "        for( int i = 0; i < elmts; i++ ) {\n"
        "            if( WARP_SIZE*i + int(threadIdx.x%32) < VECDIM ) {\n"
        "                float yr = *(A_yr_ptr + i * WARP_SIZE);\n"
        "                len += yr * yr;\n"
        "            }\n"
        "        }\n",
        "check_len loop",
    )
    # kernel_recompute_uid
    cu = replace_once(
        cu,
        "    for( int i = 0; i < elmts; i++ )\n"
        "        reg_coeff[i] = uid_coeffs[WARP_SIZE * i + threadIdx.x%32];\n",
        "    for( int i = 0; i < elmts; i++ )\n"
        "        reg_coeff[i] = ( WARP_SIZE*i + int(threadIdx.x%32) < VECDIM ) ? uid_coeffs[WARP_SIZE * i + threadIdx.x%32] : UidType(0);\n",
        "recompute_uid coeff preload",
    )
    cu = replace_once(
        cu,
        "        for( uint32_t i = 0; i < elmts; i++ ) {\n"
        "            UidType x = UidType(*(A_x_ptr + i * WARP_SIZE));\n"
        "            uid += x * reg_coeff[i];\n"
        "\n"
        "        }\n",
        "        for( uint32_t i = 0; i < elmts; i++ ) {\n"
        "            if( int(WARP_SIZE*i + threadIdx.x%32) < VECDIM ) {\n"
        "                UidType x = UidType(*(A_x_ptr + i * WARP_SIZE));\n"
        "                uid += x * reg_coeff[i];\n"
        "            }\n"
        "        }\n",
        "recompute_uid loop",
    )

    # 2b. bdgl bucketing kernels: ceil(VECDIM/32) half-stacks (1block and 2block)
    cu = replace_n(
        cu,
        "    constexpr int total_h_stacks = VECDIM/32;\n",
        "    constexpr int total_h_stacks = (VECDIM+31)/32; // ceil: VECDIM=144 -> 5 stacks of 32 (last one half filled)\n",
        2,
        "bdgl total_h_stacks",
    )
    # 2block: cooperative float4 load must tolerate vecs*VECDIM/8 not being a multiple of 32
    cu = replace_once(
        cu,
        "        curand_init( seed, tx, 1+b, &bucketState[b] );\n"
        "    }\n"
        "\n"
        "    __shared__ half a_shared[vecs][VECDIM];\n"
        "    const int halfs_per_float4 = 8;\n"
        "    static_assert( (vecs*VECDIM)%(WARP_SIZE*halfs_per_float4) == 0 );\n"
        "    const int cache_regs = vecs * VECDIM / WARP_SIZE / halfs_per_float4;\n"
        "    \n"
        "    float4 reg_cache[cache_regs];\n"
        "\n"
        "    const float4* a_global = reinterpret_cast<const float4*>( a + bx * VECDIM * vecs ) + tx; \n"
        "    const float4* const a_end = reinterpret_cast<const float4*>( a + batch_size * VECDIM );\n"
        "\n"
        "    const int A_GLOBAL_SHIFT = cuda_blocks * VECDIM * vecs / halfs_per_float4;\n"
        "\n"
        "    // first global -> reg1\n"
        "    #pragma unroll\n"
        "    for( int i = 0; i < cache_regs; i++ ) {\n"
        "        reg_cache[i] = *(a_global + i*WARP_SIZE);\n"
        "    }\n"
        "    a_global += A_GLOBAL_SHIFT;\n",
        "        curand_init( seed, tx, 1+b, &bucketState[b] );\n"
        "    }\n"
        "\n"
        "    __shared__ half a_shared[vecs][VECDIM];\n"
        "    constexpr int halfs_per_float4 = 8;\n"
        "    // One warp loads vecs*VECDIM halfs as float4 (8 halfs each). For VECDIM=144 that is\n"
        "    // 8*144/8 = 144 float4 = 4.5 per lane, so the last cache register is only valid for lanes\n"
        "    // tx < total_float4 % WARP_SIZE; its load/store is guarded (the guard folds away whenever\n"
        "    // total_float4 is a multiple of WARP_SIZE, i.e. for VECDIM = 64/96/128/160).\n"
        "    static_assert( VECDIM % halfs_per_float4 == 0 );\n"
        "    constexpr int total_float4 = vecs * VECDIM / halfs_per_float4;\n"
        "    constexpr int cache_regs = (total_float4 + WARP_SIZE - 1) / WARP_SIZE;\n"
        "    constexpr bool cache_tail = (total_float4 % WARP_SIZE) != 0;\n"
        "    \n"
        "    float4 reg_cache[cache_regs];\n"
        "\n"
        "    const float4* a_global = reinterpret_cast<const float4*>( a + bx * VECDIM * vecs ) + tx; \n"
        "    const float4* const a_end = reinterpret_cast<const float4*>( a + batch_size * VECDIM );\n"
        "\n"
        "    const int A_GLOBAL_SHIFT = cuda_blocks * VECDIM * vecs / halfs_per_float4;\n"
        "\n"
        "    // first global -> reg1\n"
        "    #pragma unroll\n"
        "    for( int i = 0; i < cache_regs; i++ ) {\n"
        "        if( !cache_tail or WARP_SIZE*i + tx < total_float4 )\n"
        "            reg_cache[i] = *(a_global + i*WARP_SIZE);\n"
        "    }\n"
        "    a_global += A_GLOBAL_SHIFT;\n",
        "bdgl 2block cooperative load setup",
    )
    cu = replace_once(
        cu,
        "        // reg1 -> shared\n"
        "        #pragma unroll\n"
        "        for( int i = 0; i < cache_regs; i++ )\n"
        "            *reinterpret_cast<float4*>(&a_shared[(WARP_SIZE*i+tx)*8/VECDIM][(WARP_SIZE*i+tx)*8%VECDIM]) = reg_cache[i];\n"
        "\n"
        "        __syncthreads(); // theoretically not needed within a single warp\n"
        "    \n"
        "        if( a_global < a_end ) {\n"
        "            // global -> reg1\n"
        "            for( int i = 0; i < cache_regs; i++ ) {\n"
        "                reg_cache[i] = *(a_global + i*WARP_SIZE);\n"
        "            }\n"
        "        }\n",
        "        // reg1 -> shared\n"
        "        #pragma unroll\n"
        "        for( int i = 0; i < cache_regs; i++ )\n"
        "            if( !cache_tail or WARP_SIZE*i + tx < total_float4 )\n"
        "                *reinterpret_cast<float4*>(&a_shared[(WARP_SIZE*i+tx)*8/VECDIM][(WARP_SIZE*i+tx)*8%VECDIM]) = reg_cache[i];\n"
        "\n"
        "        __syncthreads(); // theoretically not needed within a single warp\n"
        "    \n"
        "        if( a_global < a_end ) {\n"
        "            // global -> reg1\n"
        "            #pragma unroll\n"
        "            for( int i = 0; i < cache_regs; i++ ) {\n"
        "                if( !cache_tail or WARP_SIZE*i + tx < total_float4 )\n"
        "                    reg_cache[i] = *(a_global + i*WARP_SIZE);\n"
        "            }\n"
        "        }\n",
        "bdgl 2block cooperative load loop",
    )

    # 2c. kernel_bucketing: software pipeline needs an even fragment count -> add odd tail
    cu = replace_once(
        cu,
        "            #pragma unroll\n"
        "            for( int r = 0; r < VECDIM/16; r+=B ) {\n",
        "            // Software pipeline over the K fragments (16 columns each): iteration r consumes\n"
        "            // fragments r and r+1 (frags[0]/frags[1]) and prefetches r+3 and r+4 into frags_cache.\n"
        "            // The schedule is periodic only for an even fragment count; for an odd count\n"
        "            // (VECDIM=144 -> 9 fragments) the last fragment is handled by the tail step below.\n"
        "            constexpr int row_frags = VECDIM/16;\n"
        "            constexpr int row_frags_even = (row_frags/B)*B;\n"
        "            #pragma unroll\n"
        "            for( int r = 0; r < row_frags_even; r+=B ) {\n",
        "kernel_bucketing r-loop head",
    )

    def odd_tail(bside: str) -> str:
        return (
            "\n"
            "            // ---- odd fragment count tail (only compiled for VECDIM/16 odd, e.g. VECDIM=144) ----\n"
            "            // State here: frags[0] = F[row_frags-1], frags_cache[0] = F'[0], frags_cache[1] = F'[1]\n"
            "            // (F' = fragments of the next b block; bid was already advanced at r = row_frags-3).\n"
            "            // Consume F[row_frags-1] alone and restore the loop invariant\n"
            "            // frags[0] = F'[0], frags_cache[0] = F'[1], frags_cache[1] = F'[2].\n"
            "            if constexpr( row_frags_even < row_frags ) {\n"
            "                static_assert( row_frags >= 3, \"odd tail needs at least 3 fragments\" );\n"
            "\n"
            "                // frags_cache -> shared_frags  (cache[0]=F'[0] -> shared[1], cache[1]=F'[1] -> shared[0])\n"
            "                #pragma unroll\n"
            "                for( int i = 0; i < B; i++ ) {\n"
            "                    #pragma unroll\n"
            "                    for( int j = 0; j < h_cache_per_warp; j++ )\n"
            "                        shared_afrags[i^1][threadIdx.x + j * threads_per_block] = afrags_cache[i][j].w[0];\n"
            "                    #pragma unroll\n"
            "                    for( int j = 0; j < w_cache_per_warp; j++ )\n"
            "                        shared_bfrags[i^1][threadIdx.x + j * threads_per_block] = bfrags_cache[i][j].w[0];\n"
            "                }\n"
            "\n"
            "                __syncthreads();\n"
            "\n"
            "                // register shift: cache[0] <- cache[1] (= F'[1])\n"
            "                #pragma unroll\n"
            "                for( int j = 0; j < h_cache_per_warp; j++ )\n"
            "                    afrags_cache[0][j].w[0] = afrags_cache[1][j].w[0];\n"
            "                #pragma unroll\n"
            "                for( int j = 0; j < w_cache_per_warp; j++ )\n"
            "                    bfrags_cache[0][j].w[0] = bfrags_cache[1][j].w[0];\n"
            "\n"
            "                // G -> cache[1] (= F'[2])\n"
            "                #pragma unroll\n"
            "                for( int j = 0; j < h_cache_per_warp; j++ )\n"
            "                    matrix.loadc_frag(&(afrags_cache[1][j]), aid + 16 * (warps_per_block*j+warpid), 2);\n"
            "                if( bid < bid_end ) {\n"
            "                    #pragma unroll\n"
            "                    for( int j = 0; j < w_cache_per_warp; j++ )\n"
            f"                        {bside}.bloadc_frag(&(bfrags_cache[1][j]), bid + 16 * (warps_per_block*j+warpid), 2);\n"
            "                }\n"
            "\n"
            "                // Compute frags[0] (= F[row_frags-1])\n"
            "                #pragma unroll\n"
            "                for( int i = 0; i < h_frags_per_warp; i++ ) {\n"
            "                    #pragma unroll\n"
            "                    for( int j = 0; j < w_frags_per_warp; j++ )\n"
            "                        wmma::mma_sync(cfrags[i][j].frag, afrags[0][i].frag, bfrags[0][j].frag, cfrags[i][j].frag);\n"
            "                }\n"
            "\n"
            "                // shared_frags[1] (= F'[0]) -> frags[0]\n"
            "                #pragma unroll\n"
            "                for( int j = 0; j < h_frags_per_warp; j++ )\n"
            "                    afrags[0][j].w[0] = shared_afrags[1][(wx*h_frags_per_warp+j) * WARP_SIZE + laneid];\n"
            "                #pragma unroll\n"
            "                for( int j = 0; j < w_frags_per_warp; j++ )\n"
            "                    bfrags[0][j].w[0] = shared_bfrags[1][(wy*w_frags_per_warp+j) * WARP_SIZE + laneid];\n"
            "\n"
            "                __syncthreads();\n"
            "            }\n"
        )

    cu = replace_once(
        cu,
        "                __syncthreads();\n"
        "            }\n"
        "\n"
        "            // process results\n"
        "            #pragma unroll\n"
        "            for( int i = 0; i < h_frags_per_warp; i++ ) {\n"
        "                #pragma unroll\n"
        "                for( int k = 0; k < 8; k++ ) {\n",
        "                __syncthreads();\n"
        "            }\n"
        + odd_tail("bucket")
        + "\n"
        "            // process results\n"
        "            #pragma unroll\n"
        "            for( int i = 0; i < h_frags_per_warp; i++ ) {\n"
        "                #pragma unroll\n"
        "                for( int k = 0; k < 8; k++ ) {\n",
        "kernel_bucketing odd tail insertion",
    )

    # 2d. kernel_triple_sieve: same pipeline, b side is the same matrix
    cu = replace_once(
        cu,
        "            #pragma unroll\n"
        "            for( int r = 0; r < matrix.row_frags; r+=B ) {\n",
        "            // see kernel_bucketing: even part of the fragment pipeline, odd tail below\n"
        "            constexpr int row_frags = mat_type::row_frags;\n"
        "            constexpr int row_frags_even = (row_frags/B)*B;\n"
        "            #pragma unroll\n"
        "            for( int r = 0; r < row_frags_even; r+=B ) {\n",
        "kernel_triple_sieve r-loop head",
    )
    cu = replace_once(
        cu,
        "                __syncthreads();\n"
        "            }\n"
        "                \n"
        "            // load a data \n"
        "            half2 b_len[w_frags_per_warp][2];\n",
        "                __syncthreads();\n"
        "            }\n"
        + odd_tail("matrix")
        + "                \n"
        "            // load a data \n"
        "            half2 b_len[w_frags_per_warp][2];\n",
        "kernel_triple_sieve odd tail insertion",
    )

    # 2e. switch(VECDIM) dispatch sites: add case 144 next to every case 160
    lines = cu.split("\n")
    out = []
    i = 0
    n_sites = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^(\s*)case 160:(.*)$", line)
        if not m:
            out.append(line)
            i += 1
            continue
        n_sites += 1
        if "break;" in line:
            # one-line bdgl dispatch
            if "assert(false)" in line:
                # 1-block bdgl hash is only defined for VECDIM <= 128 (kernel_bdgl_subbucketing);
                # make the unsupported case visible instead of a silent no-op under NDEBUG.
                indent = m.group(1)
                out.append(
                    indent
                    + "case 144: case 160: std::cerr << \"B_launch_kernel: bdgl 1-block bucketing supports VECDIM <= 128 only (VECDIM=\" << VECDIM << \"), use gpu_bucketer=bgj1 or more buckets\" << std::endl; assert(false); break;"
                )
            else:
                out.append(line.replace("case 160:", "case 144:").replace("<160,", "<144,"))
                out.append(line)
            i += 1
            continue
        # multi-line block: from 'case 160:' through the first line containing 'break;'
        block = [line]
        j = i + 1
        while "break;" not in lines[j]:
            block.append(lines[j])
            j += 1
        block.append(lines[j])
        dup = [
            b.replace("case 160:", "case 144:")
            .replace("<160,", "<144,")
            .replace("<160>", "<144>")
            .rstrip()  # the original 'case 160' blocks carry trailing blanks; do not copy them
            for b in block
        ]
        for b in dup:
            assert "160" not in b, f"unexpected 160 left in duplicated line: {b}"
        out.extend(dup)
        out.extend(block)
        i = j + 1
    if n_sites != 20:
        sys.exit(f"[apply_edits] expected 20 'case 160' dispatch sites, found {n_sites}")
    cu = "\n".join(out)

    write(cu_path, cu)
    print("[apply_edits] all edits applied:", h_path, gs_path, cu_path, sep="\n  ")


if __name__ == "__main__":
    main()
