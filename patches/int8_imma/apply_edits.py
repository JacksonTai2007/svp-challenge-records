#!/usr/bin/env python3
"""
apply_edits.py <tree>  --  applies the int8_imma edits to a COPY of the g6k-gpu tree.
Every edit is anchored on a unique snippet of the snapshot; the script aborts if an anchor
is not found exactly once, so it never silently produces a half-applied tree.
"""
import re, sys, os, io

root = sys.argv[1]

def read(p):
    with io.open(os.path.join(root, p), 'r', encoding='utf-8', newline='') as f:
        return f.read()

def write(p, s):
    with io.open(os.path.join(root, p), 'w', encoding='utf-8', newline='') as f:
        f.write(s)

def replace_once(s, old, new, what):
    c = s.count(old)
    if c != 1:
        sys.exit(f"anchor for '{what}' found {c} times (expected 1)")
    return s.replace(old, new)

def insert_before(s, anchor, text, what):
    return replace_once(s, anchor, text + anchor, what)

def insert_after(s, anchor, text, what):
    return replace_once(s, anchor, anchor + text, what)

# ----------------------------------------------------------------------------------------
# 1. cuda/cuda_tensor_wmma.hpp : int8 fragment traits (typedefs + compile-time checks only)
# ----------------------------------------------------------------------------------------
INT8_TRAITS = r'''
#ifdef G6K_P_INT8
// ---------------------------------------------------------------------------
// EXPERIMENTAL (G6K_P_INT8): fragment traits for the INT8 IMMA pair-search kernel
// (kernel_triple_sieve_int8 in GPUStreamGeneral.cu).  Only typedefs and compile-time
// checks live here.  The int8 kernel keeps its own "panel-major" memory layout and
// uses the documented wmma::load_matrix_sync API, so row_matrix / row_data (which
// hard-code the fp16 fragment register layout) are deliberately left untouched.
// ---------------------------------------------------------------------------
struct int8_frag_traits
{
	static const int m = 16, n = 16, k = 16;
	typedef signed char value_type;
	typedef int acc_type;
	typedef wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> afrag_t;
	typedef wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> bfrag_t;
	typedef wmma::fragment<wmma::accumulator, 16, 16, 16, int> cfrag_t;
	// one 16x16 int8 tile = 256 bytes = 8 bytes per lane; one 16x16 int32 tile = 1 KiB = 32 bytes per lane
	static const int tile_bytes = m * k * int(sizeof(value_type));
	static const int lane_bytes = tile_bytes / WARP_SIZE;
	static_assert(tile_bytes == 256 && lane_bytes == 8, "unexpected int8 16x16 tile size");
	static_assert(cfrag_t::num_elements == 8, "int32 accumulator fragment: expected 8 elements per lane");
};
#endif // G6K_P_INT8
'''
h = read('cuda/cuda_tensor_wmma.hpp')
# insert before the LAST #endif (the include guard)
_tail = h.rstrip()
assert _tail.endswith('#endif'), 'wmma.hpp does not end with #endif'
_cut = h.rfind('#endif')
h = h[:_cut] + INT8_TRAITS.lstrip('\n') + '\n' + h[_cut:]

write('cuda/cuda_tensor_wmma.hpp', h)

# ----------------------------------------------------------------------------------------
# 2. cuda/GPUStreamGeneral.h : new members
# ----------------------------------------------------------------------------------------
hh = read('cuda/GPUStreamGeneral.h')
hh = insert_after(hh, "        cudaEvent_t H2D;\n        cudaEvent_t D2H;\n", r'''#ifdef G6K_P_INT8
        // EXPERIMENTAL int8 IMMA pair search (see kernel_triple_sieve_int8 in GPUStreamGeneral.cu)
        signed char* dev_Q8 = nullptr;              // quantised yr, panel-major, VECNUM*VECDIM bytes
        int32_t* dev_thr_len = nullptr;             // pair thresholds   (int32, accumulator units)
        int32_t* dev_thr_ips = nullptr;             // triple thresholds (int32, accumulator units)
        float* dev_absmax = nullptr;                // per-bucket max |yr| (scale S = absmax/127)
        indextype* dev_indices_shadow = nullptr;    // shadow mode (G6K_P_INT8_MODE=2): int8 results next to the half results
        indextype* dev_nr_results_shadow = nullptr;
        lentype* dev_len_out_shadow = nullptr;
        indextype* host_indices_shadow = nullptr;
        indextype* host_nr_results_shadow = nullptr;
        lentype* host_len_out_shadow = nullptr;
        float p_lenbound_curr = 0.f;                // lenbound of the bucket currently on the GPU / previously sent
        float p_lenbound_prev = 0.f;
        float p_insbound_curr = 0.f;                // MODE=1 exact-length filter bound of the current / previous bucket
        float p_insbound_prev = 0.f;                //   = max( lenbound, p_insert_bound )  (set in P_send_data)
        void P_launch_int8( indextype* res_indices, indextype* res_nr, lentype* res_len_out, bool record_bench );
        void P_int8_shadow_compare( float lenbound );
#endif
''', 'header members')
hh = insert_after(hh, "    public:\n", r'''#ifdef G6K_P_INT8
        // Set by Siever::gpu_processing_task before each bucket batch: cdb.back().len / REDUCE_LEN_MARGIN_HALF,
        // the largest exact length gpu_sieve_replace_in_db can still insert in this iteration.  The MODE=1
        // exact-length filter in P_receive_data uses max(lenbound, p_insert_bound) so it never drops a candidate
        // the half kernel would have inserted; < 0 = unknown (bench_sieving) -> lenbound alone.
        float p_insert_bound = -1.f;
#endif
''', 'header public insert bound')
write('cuda/GPUStreamGeneral.h', hh)

# ----------------------------------------------------------------------------------------
# 3. cuda/GPUStreamGeneral.cu
# ----------------------------------------------------------------------------------------
cu = read('cuda/GPUStreamGeneral.cu')

# 3a. includes
cu = insert_after(cu, '#include "GPUStreamGeneral.h"\n', r'''
#ifdef G6K_P_INT8
#include <cstdlib>
#include <atomic>
#include <mutex>
#include <unordered_set>
#endif
''', 'includes')

# 3b. kernels: inserted right before the half kernel_triple_sieve header comment
KERNELS = r'''
#ifdef G6K_P_INT8
// ===========================================================================================
// EXPERIMENTAL (compile with -DG6K_P_INT8): INT8 IMMA pair / triple search.
//
//  * yr (fp32, produced by cublasSgemm in P_send_data) is quantised with ONE scale per bucket:
//        S = max_{bucket} |yr_ij| / 127,     q = rint(yr / S)  in [-127, 127]
//    so <x,y> ~= S^2 * <q_x,q_y> with an int32 accumulator and NO per-pair floating point:
//        pair   :  acc > t_x + t_y,  t_x = floor( (len_x/2 - lenbound/4)/S^2 - slack_x ) - 1
//        triple :  acc < u_x + u_y,  u_x = ceil ( (lenbound/4 - len_x/2 - |b|^2/4 + |<x,b>|)/S^2 + slack_x ) + 1
//        slack_x = k * sqrt(len_x / 24) / S   (this vector's share of k sigma of the quantisation noise)
//    These are exactly the tests of kernel_prepare_len_and_ips / kernel_triple_sieve, scaled by 1/S^2.
//  * Layout of the quantised bucket (dev_Q8) is "panel-major": 16 int8 per (k-step, row)
//        byte(v, c) = Q8[ (size_t(c/16) * bucketsize + v) * 16 + (c % 16) ]
//    -> a 16-row x 16-col WMMA tile is 256 contiguous bytes, global loads are fully coalesced and
//       wmma::load_matrix_sync(..., ldm = 16) from shared memory is bank-conflict free.
//  * kernel_postprocess is UNCHANGED: exact fp32 lengths are recomputed from dev_YR_float, the int8
//    kernel is only a candidate filter (slack k makes it a slight superset, see README).
//  * Fragment register layouts are NOT assumed for the operands (documented load API).  The
//    accumulator element -> (row, col) mapping of the FAST epilogue is the same one the fp16 kernel
//    already relies on; -DG6K_P_INT8_SAFE_EPILOGUE selects a layout-agnostic epilogue (store to
//    shared + indexed reads) for validation.
// ===========================================================================================
namespace g6k_int8 {
    constexpr int PANEL_BYTES = 16;
    __device__ __forceinline__ size_t panel_off( const uint32_t panel, const uint32_t row, const uint32_t bucketsize ) {
        return (size_t(panel) * bucketsize + row) * PANEL_BYTES;
    }
}

// max |Y| over n_float4 float4's -> *dev_absmax (float bits; the buffer must be zeroed before the launch)
__global__ void kernel_int8_absmax( const float* __restrict__ Y, const uint32_t n_float4, float* dev_absmax ) {
    const float4* p = reinterpret_cast<const float4*>( Y );
    float m = 0.f;
    for( uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_float4; i += gridDim.x * blockDim.x ) {
        const float4 v = __ldg( p + i );
        m = fmaxf( m, fmaxf( fmaxf( fabsf(v.x), fabsf(v.y) ), fmaxf( fabsf(v.z), fabsf(v.w) ) ) );
    }
    #pragma unroll
    for( int o = 16; o > 0; o >>= 1 )
        m = fmaxf( m, __shfl_xor_sync( 0xffffffff, m, o ) );
    if( (threadIdx.x & 31) == 0 )
        atomicMax( reinterpret_cast<int*>( dev_absmax ), __float_as_int( m ) );   // m >= 0: int order == float order
}

// one thread per (panel, row): 16 fp32 -> 16 int8 (one 16-byte store into the panel-major layout)
template<int VECDIM>
__global__ void __launch_bounds__(256) kernel_int8_quantize( const float* __restrict__ Y, const float* __restrict__ dev_absmax, signed char* Q8, const uint32_t bucketsize ) {
    constexpr uint32_t RF = VECDIM / 16;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if( tid >= bucketsize * RF )
        return;
    const uint32_t panel = tid / bucketsize;
    const uint32_t row = tid - panel * bucketsize;
    const float inv_s = 127.f / fmaxf( *dev_absmax, 1e-30f );
    const float4* src = reinterpret_cast<const float4*>( Y + size_t(row) * VECDIM + panel * 16 );
    union { signed char q[16]; uint4 u; } out;
    #pragma unroll
    for( int i = 0; i < 4; i++ ) {
        const float4 v = __ldg( src + i );
        out.q[4*i+0] = (signed char) max( -127, min( 127, __float2int_rn( v.x * inv_s ) ) );
        out.q[4*i+1] = (signed char) max( -127, min( 127, __float2int_rn( v.y * inv_s ) ) );
        out.q[4*i+2] = (signed char) max( -127, min( 127, __float2int_rn( v.z * inv_s ) ) );
        out.q[4*i+3] = (signed char) max( -127, min( 127, __float2int_rn( v.w * inv_s ) ) );
    }
    *reinterpret_cast<uint4*>( Q8 + g6k_int8::panel_off( panel, row, bucketsize ) ) = out.u;
}

// int32 thresholds: same algebra as kernel_prepare_len_and_ips, kept in fp32 and scaled by 1/S^2.
// ips_in are the ORIGINAL bucket ips (<x, b/|b|>), i.e. this must run before kernel_prepare_len_and_ips
// (which overwrites dev_ips in place).  thr_ips may be nullptr (pair-only sieve).
__global__ void kernel_int8_prepare_thr( const lentype* __restrict__ len_in, const iptype* __restrict__ ips_in, const float* __restrict__ dev_absmax,
                                         int32_t* thr_len, int32_t* thr_ips, const float lenbound, const float b_len, const float slack_sigma, const uint32_t bucketsize ) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if( i >= bucketsize )
        return;
    const float S = fmaxf( *dev_absmax, 1e-30f ) / 127.f;
    const float inv_S2 = 1.f / (S * S);
    const float len = len_in[i];
    const float slack = slack_sigma * sqrtf( fmaxf( len, 0.f ) / 24.f ) / S;        // k*sigma share of this vector (acc units)
    const float L = 0.5f * len - 0.25f * lenbound;                                   // pair  : S^2*acc > L_x + L_y
    thr_len[i] = (int32_t) floorf( fminf( fmaxf( L * inv_S2 - slack, -1e9f ), 1e9f ) ) - 1;
    if( thr_ips != nullptr ) {
        const float ip = fabsf( __half2float( ips_in[i] ) );                           // |<x, b/|b|>|
        const float I = 0.25f * lenbound - 0.5f * len - 0.25f * b_len + sqrtf( b_len ) * ip;   // triple: S^2*acc < I_x + I_y
        thr_ips[i] = (int32_t) ceilf( fminf( fmaxf( I * inv_S2 + slack, -1e9f ), 1e9f ) ) + 1;
    }
}

// INT8 IMMA pair/triple search.  Same tiling / pipeline / result format as kernel_triple_sieve:
//   block = 128 a-rows x (all b-rows below), 8 warps = 2 x 4, warp tile 64 x 64 (4 x 4 fragments),
//   double-buffered k-steps of 16 int8 through shared memory, results via save_result2 (negative
//   indices = triples), per-block cap max_results_per_block, global cap VECNUM.
template<int VECDIM, bool TRIPLE>
__global__
__launch_bounds__(256, 1)
void kernel_triple_sieve_int8( const signed char* __restrict__ Q8, const int32_t* __restrict__ thr_len, const int32_t* __restrict__ thr_ips,
                               const uint32_t bucketsize, uint32_t* nr_results, int* results )
{
    using namespace g6k_int8;
    typedef int8_frag_traits::afrag_t afrag_t;
    typedef int8_frag_traits::bfrag_t bfrag_t;
    typedef int8_frag_traits::cfrag_t cfrag_t;

    constexpr int RF = VECDIM / 16;                       // k-steps of 16 int8 columns
    static_assert( VECDIM % 32 == 0 && RF >= 4, "int8 kernel: VECDIM must be in {64,96,128,160} (RF even and >= 4)" );
    constexpr int warps_per_block = 8;
    constexpr int threads_per_block = warps_per_block * WARP_SIZE;
    constexpr int h_frags_per_warp = 4;
    constexpr int w_frags_per_warp = 4;
    constexpr int h_warps_per_block = 2;
    constexpr int w_warps_per_block = 4;
    constexpr int astep = 16 * h_frags_per_warp * h_warps_per_block;   // 128 a-rows per block
    constexpr int bstep = 16 * w_frags_per_warp * w_warps_per_block;   // 256 b-rows per tile
    static_assert( astep == 128 && bstep == 256 && threads_per_block == 256, "thread->row mapping below assumes 128/256/256" );
    constexpr int B = 2;                                   // k-steps per pipeline stage (double buffering)

    const int tx = threadIdx.x;
    const int warpid = tx / WARP_SIZE;
    const int laneid = tx % WARP_SIZE;
    const int wx = warpid / w_warps_per_block;             // 0..1 : 64-row half of the a tile
    const int wy = warpid % w_warps_per_block;             // 0..3 : 64-col quarter of the b tile
    const int g = laneid / 4;                              // accumulator row group  (rows g, g+8)
    const int t4 = laneid % 4;                             // accumulator column pair (cols 2*t4, 2*t4+1, +8)

    int aid = blockIdx.x * astep;
    assert( aid < (int)bucketsize );
    const int aid_end = aid + astep;

    // shared memory: double-buffered int8 panels (one k-step each) + int32 thresholds
    __shared__ __align__(128) signed char shared_a[B][astep * PANEL_BYTES];   // 2 x 2 KiB
    __shared__ __align__(128) signed char shared_b[B][bstep * PANEL_BYTES];   // 2 x 4 KiB
    // int32 thresholds.  The epilogue reads them with 8-byte (int2) vector loads at even offsets, so the
    // arrays need an explicit alignment: without it nvcc emits `.shared .align 4` and ptxas may place them
    // behind the 4-byte shared scalars of this TU (tmpwriteidx, ...) at offset 4 mod 8 -> LDS.64 fault
    // (cudaErrorMisalignedAddress).  The TRIPLE-only arrays have 1 element in the pair-only instantiation
    // and are never referenced there (every use sits inside `if constexpr( TRIPLE )`).
    __shared__ __align__(16) int32_t a_thr_len[astep];
    __shared__ __align__(16) int32_t b_thr_len[bstep];
    __shared__ __align__(16) int32_t a_thr_ips[TRIPLE ? astep : 1];
    __shared__ __align__(16) int32_t b_thr_ips[TRIPLE ? bstep : 1];
#ifdef G6K_P_INT8_SAFE_EPILOGUE
    __shared__ __align__(128) int32_t c_scratch[warps_per_block][256];
#endif

    // global -> register caches, 16 bytes each:
    //   a_cache     = (a-row tx%128, k-step offset tx/128)   -> shared_a[(tx/128)^1] (offset 0 = odd k-step)
    //   b_cache[i]  = (b-row tx,     k-step offset i)        -> shared_b[i^1]
    const int a_row = tx % astep;
    const int a_koff = tx / astep;
    uint4 a_cache = make_uint4( 0, 0, 0, 0 );
    uint4 b_cache[B] = { make_uint4( 0, 0, 0, 0 ), make_uint4( 0, 0, 0, 0 ) };

    afrag_t afrags[B][h_frags_per_warp];
    bfrag_t bfrags[B][w_frags_per_warp];
    cfrag_t cfrags[h_frags_per_warp][w_frags_per_warp];

    if( tx == 0 )
        tmpwriteidx = 0;

    // thresholds of this block's a-rows (fixed for the whole block)
    for( int i = tx; i < astep; i += threads_per_block ) {
        a_thr_len[i] = thr_len[aid + i];
        if constexpr( TRIPLE ) a_thr_ips[i] = thr_ips[aid + i];
    }

    for( ; aid < aid_end; aid += astep ) {

        const int b_start = 0;
        const int bid_end = aid - ((aid - b_start) % bstep);
        if( b_start >= bid_end )
            continue;
        int bid = b_start;

        // --- prologue: k-step 0 -> shared[0]; k-steps 1,2 -> register caches ---
        if( tx < astep )
            *reinterpret_cast<uint4*>( shared_a[0] + tx * PANEL_BYTES ) = __ldg( reinterpret_cast<const uint4*>( Q8 + panel_off( 0, aid + tx, bucketsize ) ) );
        *reinterpret_cast<uint4*>( shared_b[0] + tx * PANEL_BYTES ) = __ldg( reinterpret_cast<const uint4*>( Q8 + panel_off( 0, bid + tx, bucketsize ) ) );

        a_cache = __ldg( reinterpret_cast<const uint4*>( Q8 + panel_off( 1 + a_koff, aid + a_row, bucketsize ) ) );
        #pragma unroll
        for( int i = 0; i < B; i++ )
            b_cache[i] = __ldg( reinterpret_cast<const uint4*>( Q8 + panel_off( 1 + i, bid + tx, bucketsize ) ) );

        for( int i = tx; i < bstep; i += threads_per_block ) {
            b_thr_len[i] = thr_len[bid + i];
            if constexpr( TRIPLE ) b_thr_ips[i] = thr_ips[bid + i];
        }

        __syncthreads();

        // shared[0] (k-step 0) -> frags[0]
        #pragma unroll
        for( int i = 0; i < h_frags_per_warp; i++ )
            wmma::load_matrix_sync( afrags[0][i], shared_a[0] + (wx * h_frags_per_warp + i) * 16 * PANEL_BYTES, 16 );
        #pragma unroll
        for( int j = 0; j < w_frags_per_warp; j++ )
            wmma::load_matrix_sync( bfrags[0][j], shared_b[0] + (wy * w_frags_per_warp + j) * 16 * PANEL_BYTES, 16 );

        // (the fp16 kernel has no barrier here; shared[0] is overwritten by the first loop iteration)
        __syncthreads();

        for( ; bid < bid_end; ) {
            #pragma unroll
            for( int i = 0; i < h_frags_per_warp; i++ ) {
                #pragma unroll
                for( int j = 0; j < w_frags_per_warp; j++ )
                    wmma::fill_fragment( cfrags[i][j], 0 );
            }

            #pragma unroll
            for( int r = 0; r < RF; r += B ) {

                // register caches (k-steps r+1 -> shared[1], r+2 -> shared[0])
                *reinterpret_cast<uint4*>( shared_a[a_koff ^ 1] + a_row * PANEL_BYTES ) = a_cache;
                *reinterpret_cast<uint4*>( shared_b[1] + tx * PANEL_BYTES ) = b_cache[0];
                *reinterpret_cast<uint4*>( shared_b[0] + tx * PANEL_BYTES ) = b_cache[1];

                __syncthreads();

                if( r == 0 ) {
                    // thresholds of the current b tile (bid already points at it; the previous tile's
                    // epilogue finished before the barrier above)
                    for( int i = tx; i < bstep; i += threads_per_block ) {
                        b_thr_len[i] = thr_len[bid + i];
                        if constexpr( TRIPLE ) b_thr_ips[i] = thr_ips[bid + i];
                    }
                }

                // global -> register caches for k-steps (r+3)%RF, (r+4)%RF; the b side moves on to the next tile
                a_cache = __ldg( reinterpret_cast<const uint4*>( Q8 + panel_off( (r + 3 + a_koff) % RF, aid + a_row, bucketsize ) ) );
                #pragma unroll
                for( int i = 0; i < B; i++ ) {
                    if( r + i + 3 == RF )
                        bid += bstep;
                    if( bid < bid_end )
                        b_cache[i] = __ldg( reinterpret_cast<const uint4*>( Q8 + panel_off( (r + i + 3) % RF, bid + tx, bucketsize ) ) );
                }

                // shared[1] (k-step r+1) -> frags[1]
                #pragma unroll
                for( int i = 0; i < h_frags_per_warp; i++ )
                    wmma::load_matrix_sync( afrags[1][i], shared_a[1] + (wx * h_frags_per_warp + i) * 16 * PANEL_BYTES, 16 );
                #pragma unroll
                for( int j = 0; j < w_frags_per_warp; j++ )
                    wmma::load_matrix_sync( bfrags[1][j], shared_b[1] + (wy * w_frags_per_warp + j) * 16 * PANEL_BYTES, 16 );

                // compute k-step r
                #pragma unroll
                for( int i = 0; i < h_frags_per_warp; i++ ) {
                    #pragma unroll
                    for( int j = 0; j < w_frags_per_warp; j++ )
                        wmma::mma_sync( cfrags[i][j], afrags[0][i], bfrags[0][j], cfrags[i][j] );
                }

                // shared[0] (k-step r+2) -> frags[0]
                #pragma unroll
                for( int i = 0; i < h_frags_per_warp; i++ )
                    wmma::load_matrix_sync( afrags[0][i], shared_a[0] + (wx * h_frags_per_warp + i) * 16 * PANEL_BYTES, 16 );
                #pragma unroll
                for( int j = 0; j < w_frags_per_warp; j++ )
                    wmma::load_matrix_sync( bfrags[0][j], shared_b[0] + (wy * w_frags_per_warp + j) * 16 * PANEL_BYTES, 16 );

                // compute k-step r+1
                #pragma unroll
                for( int i = 0; i < h_frags_per_warp; i++ ) {
                    #pragma unroll
                    for( int j = 0; j < w_frags_per_warp; j++ )
                        wmma::mma_sync( cfrags[i][j], afrags[1][i], bfrags[1][j], cfrags[i][j] );
                }

                __syncthreads();
            }

            // ---- epilogue for the tile [aid, aid+128) x [bid-bstep, bid) ----
            // accumulator element idx (0..7) of lane (g, t4) is C[g + 8*((idx/2)%2)][2*t4 + idx%2 + 8*(idx/4)]
            // (the mapping the fp16 kernel relies on; verify with probe_int8_frag_layout.cu or use the SAFE epilogue)
            int2 tb_len[w_frags_per_warp][2];
            int2 tb_ips[w_frags_per_warp][2];
            #pragma unroll
            for( int j = 0; j < w_frags_per_warp; j++ ) {
                #pragma unroll
                for( int s = 0; s < 2; s++ ) {
                    const int col = 16 * (wy * w_frags_per_warp + j) + 8 * s + 2 * t4;
                    // col is even and the arrays are __align__(16) -> the int2 loads are 8-byte aligned
                    tb_len[j][s] = *reinterpret_cast<const int2*>( b_thr_len + col );
                    tb_ips[j][s] = make_int2( 0, 0 );
                    if constexpr( TRIPLE ) tb_ips[j][s] = *reinterpret_cast<const int2*>( b_thr_ips + col );
                }
            }

            #pragma unroll
            for( int i = 0; i < h_frags_per_warp; i++ ) {
                const int arow = 16 * (wx * h_frags_per_warp + i) + g;
                const int ta_len[2] = { a_thr_len[arow], a_thr_len[arow + 8] };
                int ta_ips[2] = { 0, 0 };
                if constexpr( TRIPLE ) { ta_ips[0] = a_thr_ips[arow]; ta_ips[1] = a_thr_ips[arow + 8]; }

                unsigned int cmask = 0;
                #pragma unroll
                for( int j = 0; j < w_frags_per_warp; j++ ) {
                    int v[8];
#ifdef G6K_P_INT8_SAFE_EPILOGUE
                    int32_t* cs = c_scratch[warpid];
                    wmma::store_matrix_sync( cs, cfrags[i][j], 16, wmma::mem_row_major );
                    __syncwarp();
                    #pragma unroll
                    for( int idx = 0; idx < 8; idx++ )
                        v[idx] = cs[ (g + 8 * ((idx / 2) % 2)) * 16 + 2 * t4 + (idx % 2) + 8 * (idx / 4) ];
                    __syncwarp();
#else
                    #pragma unroll
                    for( int idx = 0; idx < 8; idx++ )
                        v[idx] = cfrags[i][j].x[idx];
#endif
                    #pragma unroll
                    for( int k = 0; k < 4; k++ ) {
                        const int2 tbl = tb_len[j][k / 2];
                        // pair: ||x - y||^2 < lenbound  <=>  S^2*acc > L_x + L_y  <=>  acc > t_x + t_y
                        if( v[2*k]   > ta_len[k % 2] + tbl.x ) cmask |= 1u << (16 * (j % 2) + 2 * k);
                        if( v[2*k+1] > ta_len[k % 2] + tbl.y ) cmask |= 1u << (16 * (j % 2) + 2 * k + 1);
                        if constexpr( TRIPLE ) {
                            const int2 tbi = tb_ips[j][k / 2];
                            // triple: ||b - x - y||^2 < lenbound  <=>  acc < u_x + u_y
                            if( v[2*k]   < ta_ips[k % 2] + tbi.x ) cmask |= 1u << (16 * (j % 2) + 8 + 2 * k);
                            if( v[2*k+1] < ta_ips[k % 2] + tbi.y ) cmask |= 1u << (16 * (j % 2) + 8 + 2 * k + 1);
                        }
                    }
                    if( j % 2 == 1 and cmask ) {
                        save_result2( cmask, aid + 16 * (wx * h_frags_per_warp + i), bid - bstep + 16 * (wy * w_frags_per_warp + (j - 1)), results );
                        cmask = 0;
                    }
                }
            }
        }
    }

    __syncthreads();

    __shared__ uint32_t globalIndex;
    uint32_t nr = min( tmpwriteidx, uint32_t(max_results_per_block) );
    if( tx == 0 )
        globalIndex = atomicAdd( nr_results, nr );

    __syncthreads();

    const uint32_t max_results = VECNUM;
    if( globalIndex < max_results ) {
        nr = min( nr, max_results - globalIndex );
        for( int i = tx; i < (int)nr; i += threads_per_block )
            *reinterpret_cast<int2*>( &results[2 * (globalIndex + i)] ) = *reinterpret_cast<int2*>( &resultbuffer[2 * i] );
    }
}
#endif // G6K_P_INT8

'''
cu = insert_before(cu,
    "// input a must be using half (fp16), of size 16 m x 16 k x cudablocks for integers m and k,\n// Assume lengths are precomputed as 1/2 * ||x||^2 - 1/4 * lenbound",
    KERNELS, 'kernel insertion point')

# 3c. host helpers (env-var configuration + shadow statistics), inserted before the constructor
HOST_HELPERS = r'''
#ifdef G6K_P_INT8
// ------------------------------- int8 IMMA: host-side configuration -------------------------------
// G6K_P_INT8_MODE   : 0 = half kernel (production path).  DEFAULT, also when the variable is unset or invalid:
//                         a library compiled with -DG6K_P_INT8 behaves exactly like production unless MODE is set.
//                     1 = int8 kernel replaces the half kernel (only after the probe and the shadow gate passed, README 7)
//                     2 = shadow: the half kernel drives the sieve, the int8 kernel runs on the same bucket
//                         and its candidate set is compared (statistics on stderr every G6K_P_INT8_REPORT buckets)
// G6K_P_INT8_SLACK  : threshold slack in units of the quantisation-noise sigma (default 2.0, see README)
// G6K_P_INT8_FILTER : 1 (default) = in mode 1 drop candidates whose exact fp32 length is >= lenbound before
//                     they reach the CPU queue (the slack admits ~25-30% such candidates)
// G6K_P_INT8_REPORT : shadow statistics period in buckets (default 256; 0 = never)
static int g6k_p_int8_env_int( const char* name, int def ) { const char* e = std::getenv( name ); return e ? std::atoi( e ) : def; }
static float g6k_p_int8_env_float( const char* name, float def ) { const char* e = std::getenv( name ); return e ? float( std::atof( e ) ) : def; }
static float g6k_p_int8_slack() { static const float s = g6k_p_int8_env_float( "G6K_P_INT8_SLACK", 2.0f ); return s; }
static bool g6k_p_int8_filter() { static const bool f = g6k_p_int8_env_int( "G6K_P_INT8_FILTER", 1 ) != 0; return f; }
static int g6k_p_int8_report_every() { static const int r = g6k_p_int8_env_int( "G6K_P_INT8_REPORT", 256 ); return r; }
static int g6k_p_int8_mode() {
    static const int mode = []() {
        int m = g6k_p_int8_env_int( "G6K_P_INT8_MODE", 0 );
        if( m < 0 or m > 2 ) m = 0;
        std::cerr << "[G6K_P_INT8] P-phase mode=" << m << " (0=half, 1=int8, 2=shadow)"
                  << " slack=" << g6k_p_int8_slack() << " filter=" << g6k_p_int8_filter()
                  << " report_every=" << g6k_p_int8_report_every() << std::endl;
        return m;
    }();
    return mode;
}

namespace {
    std::atomic<uint64_t> g_sh_buckets{0}, g_sh_half_res{0}, g_sh_int8_res{0}, g_sh_half_true{0}, g_sh_int8_true{0},
                          g_sh_both_true{0}, g_sh_half_fp{0}, g_sh_int8_fp{0}, g_sh_half_ovf{0}, g_sh_int8_ovf{0};
    std::mutex g_sh_print_mutex;
}

// shadow mode: compare the int8 candidate set of the bucket just received with the half candidate set.
// "true" = exact fp32 length (kernel_postprocess) < lenbound; "fp" = candidate with length >= lenbound.
void GPUStreamGeneral::P_int8_shadow_compare( float lenbound ) {
    const uint32_t max_results = VECNUM;
    const uint32_t nh = std::min<uint32_t>( host_nr_results[0], max_results );
    const uint32_t ni = std::min<uint32_t>( host_nr_results_shadow[0], max_results );
    auto key = []( int i1, int i2 ) {
        uint32_t a = uint32_t( i1 ), b = uint32_t( i2 );
        if( a > b ) std::swap( a, b );
        return (uint64_t( a ) << 32) | uint64_t( b );
    };
    const int* hi = reinterpret_cast<const int*>( host_indices );
    const int* si = reinterpret_cast<const int*>( host_indices_shadow );
    std::unordered_set<uint64_t> half_true;
    half_true.reserve( 2 * nh + 1 );
    uint64_t half_fp = 0, int8_fp = 0, int8_true = 0, both = 0;
    for( uint32_t i = 0; i < nh; i++ ) {
        if( host_len_out[i] < lenbound ) half_true.insert( key( hi[2*i], hi[2*i+1] ) );
        else half_fp++;
    }
    for( uint32_t i = 0; i < ni; i++ ) {
        if( host_len_out_shadow[i] < lenbound ) {
            int8_true++;
            if( half_true.count( key( si[2*i], si[2*i+1] ) ) ) both++;
        } else int8_fp++;
    }
    g_sh_half_res += nh; g_sh_int8_res += ni;
    g_sh_half_true += half_true.size(); g_sh_int8_true += int8_true; g_sh_both_true += both;
    g_sh_half_fp += half_fp; g_sh_int8_fp += int8_fp;
    if( host_nr_results[0] > max_results ) g_sh_half_ovf++;
    if( host_nr_results_shadow[0] > max_results ) g_sh_int8_ovf++;
    const uint64_t nb = ++g_sh_buckets;
    const int every = g6k_p_int8_report_every();
    if( every > 0 and nb % uint64_t( every ) == 0 ) {
        std::lock_guard<std::mutex> lock( g_sh_print_mutex );
        const double ht = double( g_sh_half_true.load() ), it = double( g_sh_int8_true.load() ), bt = double( g_sh_both_true.load() );
        const double ir = double( g_sh_int8_res.load() ), hr = double( g_sh_half_res.load() );
        std::cerr << "[int8-shadow] n=" << n << " VECDIM=" << VECDIM << " buckets=" << nb
                  << " half(res=" << g_sh_half_res << " true=" << uint64_t( ht ) << " fp=" << g_sh_half_fp << " ovf=" << g_sh_half_ovf << ")"
                  << " int8(res=" << g_sh_int8_res << " true=" << uint64_t( it ) << " fp=" << g_sh_int8_fp << " ovf=" << g_sh_int8_ovf << ")"
                  << " both=" << uint64_t( bt )
                  << " missed_by_int8=" << (ht > 0 ? 100.0 * (ht - bt) / ht : 0.0) << "%"
                  << " gained_by_int8=" << (ht > 0 ? 100.0 * (it - bt) / ht : 0.0) << "%"
                  << " int8_fp_frac=" << (ir > 0 ? 100.0 * double( g_sh_int8_fp.load() ) / ir : 0.0) << "%"
                  << " res_ratio=" << (hr > 0 ? ir / hr : 0.0)
                  << std::endl;
    }
}

// int8 sieve kernel + exact fp32 post-processing into the given result buffers
void GPUStreamGeneral::P_launch_int8( indextype* res_indices, indextype* res_nr, lentype* res_len_out, bool record_bench ) {
    const auto B_id = curr_bucket->b_local_index;
    const lentype B_len = curr_bucket->b_len;
    const size_t blocks = last_bucketsize / 128;
    const size_t threads = 256;
#define G6K_P_INT8_LAUNCH(VD) \
    if( triple ) kernel_triple_sieve_int8<VD,true><<<blocks, threads, 0, stream>>>( dev_Q8, dev_thr_len, dev_thr_ips, uint32_t(last_bucketsize), res_nr, (int*)res_indices ); \
    else         kernel_triple_sieve_int8<VD,false><<<blocks, threads, 0, stream>>>( dev_Q8, dev_thr_len, nullptr, uint32_t(last_bucketsize), res_nr, (int*)res_indices ); \
    if( record_bench and benchmark ) CUDA_CHECK( cudaEventRecord( stop[bench_alternation], stream ) ); \
    if( triple ) kernel_postprocess<VD,true><<<128, 32, 0, stream>>>( dev_YR_float, dev_B_float + VECDIM * B_id, B_len, res_indices, res_nr, res_len_out ); \
    else         kernel_postprocess<VD,false><<<128, 32, 0, stream>>>( dev_YR_float, nullptr, B_len, res_indices, res_nr, res_len_out ); \
    break;
    switch( VECDIM ) {
        case 64:  G6K_P_INT8_LAUNCH(64)
        case 96:  G6K_P_INT8_LAUNCH(96)
        case 128: G6K_P_INT8_LAUNCH(128)
        case 160: G6K_P_INT8_LAUNCH(160)
        default:
            assert( false );
    }
#undef G6K_P_INT8_LAUNCH
    CUDA_CHECK( cudaPeekAtLastError() );
}
#endif // G6K_P_INT8

'''
cu = insert_before(cu, "GPUStreamGeneral::GPUStreamGeneral(const int _device, const size_t _n,", HOST_HELPERS, 'host helpers')

# 3d. malloc
cu = insert_after(cu, "            CUDA_CHECK( cudaMalloc(&dev_nr_results, 2 * sizeof(indextype)) );\n", r'''#ifdef G6K_P_INT8
            // int8 IMMA buffers (quantised bucket + thresholds) and the shadow-mode result buffers
            CUDA_CHECK( cudaMalloc(&dev_Q8, Xsize * sizeof(signed char)) );
            CUDA_CHECK( cudaMalloc(&dev_thr_len, lensize * sizeof(int32_t)) );
            CUDA_CHECK( cudaMalloc(&dev_thr_ips, lensize * sizeof(int32_t)) );
            CUDA_CHECK( cudaMalloc(&dev_absmax, sizeof(float)) );
            CUDA_CHECK( cudaMalloc(&dev_indices_shadow, max_results * sizeof(indextype)) );
            CUDA_CHECK( cudaMalloc(&dev_nr_results_shadow, 2 * sizeof(indextype)) );
            CUDA_CHECK( cudaMalloc(&dev_len_out_shadow, lensize * sizeof(lentype)) );
            CUDA_CHECK( cudaMallocHost(&host_indices_shadow, max_results * sizeof(indextype)) );
            CUDA_CHECK( cudaMallocHost(&host_nr_results_shadow, 2 * sizeof(indextype)) );
            CUDA_CHECK( cudaMallocHost(&host_len_out_shadow, lensize * sizeof(lentype)) );
            host_nr_results_shadow[0] = host_nr_results_shadow[1] = indextype(0);
#endif
''', 'malloc')

# 3e. free
cu = insert_after(cu, "            CUDA_CHECK( cudaFree( dev_nr_results ) );\n", r'''#ifdef G6K_P_INT8
            CUDA_CHECK( cudaFree( dev_Q8 ) );
            CUDA_CHECK( cudaFree( dev_thr_len ) );
            CUDA_CHECK( cudaFree( dev_thr_ips ) );
            CUDA_CHECK( cudaFree( dev_absmax ) );
            CUDA_CHECK( cudaFree( dev_indices_shadow ) );
            CUDA_CHECK( cudaFree( dev_nr_results_shadow ) );
            CUDA_CHECK( cudaFree( dev_len_out_shadow ) );
            CUDA_CHECK( cudaFreeHost( host_indices_shadow ) );
            CUDA_CHECK( cudaFreeHost( host_nr_results_shadow ) );
            CUDA_CHECK( cudaFreeHost( host_len_out_shadow ) );
            dev_Q8 = nullptr; dev_thr_len = nullptr; dev_thr_ips = nullptr; dev_absmax = nullptr;
            dev_indices_shadow = nullptr; dev_nr_results_shadow = nullptr; dev_len_out_shadow = nullptr;
            host_indices_shadow = nullptr; host_nr_results_shadow = nullptr; host_len_out_shadow = nullptr;
#endif
''', 'free')

# 3f. P_send_data: quantise + thresholds (before prepare_len_and_ips, which overwrites dev_ips)
m = re.search(r"(    cublasSgemm\(handle, CUBLAS_OP_T, CUBLAS_OP_N, VECDIM, bucketsize, VECDIM, &alpha, dev_mu_R, VECDIM, dev_X_float, VECDIM, &beta, dev_YR_float, VECDIM\);\n)"
              r"(    float_to_half\( dev_YR_float, dev_YR_half, bucketsize \);\n.*?    reorder\( dev_YR_half, bucketsize \); \n)", cu, re.S)
if not m or cu.count(m.group(2)) != 1:
    sys.exit("P_send_data anchor not unique")
send_block = m.group(2)
new_send = r'''#ifdef G6K_P_INT8
    // EXPERIMENTAL int8 IMMA path: one scale per bucket (max |yr| / 127), int8 panels, int32 thresholds.
    // Must run BEFORE prepare_len_and_ips (which overwrites dev_ips in place with the triple thresholds).
    const int p_int8_mode = g6k_p_int8_mode();
    const bool p_int8_run = (p_int8_mode >= 1) and (VECDIM >= 64);
    const bool p_half_run = (p_int8_mode != 1) or (VECDIM < 64);
    if( p_int8_run ) {
        CUDA_CHECK( cudaMemsetAsync( dev_absmax, 0, sizeof(float), stream ) );
        const uint32_t n_float4 = uint32_t(bucketsize) * uint32_t(VECDIM) / 4;
        const size_t absmax_blocks = std::min<size_t>( 1024, (n_float4 + 255) / 256 );
        kernel_int8_absmax<<<absmax_blocks, 256, 0, stream>>>( dev_YR_float, n_float4, dev_absmax );
        const size_t q_threads = bucketsize * size_t(VECDIM / 16);
        const size_t q_blocks = (q_threads + 255) / 256;
        switch( VECDIM ) {
            case 64:  kernel_int8_quantize<64><<<q_blocks, 256, 0, stream>>>( dev_YR_float, dev_absmax, dev_Q8, uint32_t(bucketsize) ); break;
            case 96:  kernel_int8_quantize<96><<<q_blocks, 256, 0, stream>>>( dev_YR_float, dev_absmax, dev_Q8, uint32_t(bucketsize) ); break;
            case 128: kernel_int8_quantize<128><<<q_blocks, 256, 0, stream>>>( dev_YR_float, dev_absmax, dev_Q8, uint32_t(bucketsize) ); break;
            case 160: kernel_int8_quantize<160><<<q_blocks, 256, 0, stream>>>( dev_YR_float, dev_absmax, dev_Q8, uint32_t(bucketsize) ); break;
            default: assert( false );
        }
        kernel_int8_prepare_thr<<<(bucketsize + 255) / 256, 256, 0, stream>>>( dev_len_in, dev_ips, dev_absmax, dev_thr_len, triple ? dev_thr_ips : nullptr,
                                                                                lenbound, bucket.b_len, g6k_p_int8_slack(), uint32_t(bucketsize) );
        CUDA_CHECK( cudaPeekAtLastError() );
    }
    p_lenbound_prev = p_lenbound_curr;
    p_lenbound_curr = lenbound;
    p_insbound_prev = p_insbound_curr;
    p_insbound_curr = (p_insert_bound > lenbound) ? p_insert_bound : lenbound;
    if( p_half_run ) {
#endif
''' + send_block + r'''#ifdef G6K_P_INT8
    }
#endif
'''
cu = cu.replace(send_block, new_send, 1)

# 3g. P_launch_kernel: mode dispatch around the existing switch
cu = insert_before(cu, "\t\tswitch( VECDIM ) {\n            case 32:\n                if( triple )\n                    kernel_triple_sieve<32,true>", r'''#ifdef G6K_P_INT8
        const int p_int8_mode = g6k_p_int8_mode();
        const bool p_int8_capable = (VECDIM >= 64);
        if( p_int8_mode == 1 and p_int8_capable ) {
            // int8 kernel replaces the half kernel (same result buffers, same post-processing)
            P_launch_int8( dev_indices, dev_nr_results, dev_len_out, true );
        } else {
            if( p_int8_mode == 2 and p_int8_capable ) {
                // shadow: int8 kernel on the same bucket into separate buffers; the half kernel below drives the sieve
                CUDA_CHECK( cudaMemsetAsync( dev_nr_results_shadow, 0, 2 * sizeof(indextype), stream ) );
                P_launch_int8( dev_indices_shadow, dev_nr_results_shadow, dev_len_out_shadow, false );
            }
#endif
''', 'P_launch switch start')
cu = insert_before(cu, "        if( lift and dh_bound > 0 ) {\n", r'''#ifdef G6K_P_INT8
        }
#endif

''', 'P_launch switch end')

# 3h. P_receive_data: shadow compare + optional exact-length filter + shadow D2H
cu = insert_after(cu, "                const auto b_size = onlyprocess ? curr_bucket->size : prev_bucket->size;\n", r'''#ifdef G6K_P_INT8
                const float p_lb = onlyprocess ? p_lenbound_curr : p_lenbound_prev;      // GPU threshold (shadow "true" = len < p_lb)
                const float p_fb = onlyprocess ? p_insbound_curr : p_insbound_prev;      // MODE=1 filter bound = max(lenbound, insertion bound)
                const bool p_int8_filter_active = (g6k_p_int8_mode() == 1) and (VECDIM >= 64) and g6k_p_int8_filter();
                if( g6k_p_int8_mode() == 2 and VECDIM >= 64 )
                    P_int8_shadow_compare( p_lb );
#endif
''', 'P_receive compare')
cu = insert_after(cu, "                    int i2 = ((int*)host_indices)[2*i+1];\n", r'''#ifdef G6K_P_INT8
                    // int8 slack admits candidates slightly above lenbound.  Drop those that gpu_sieve_replace_in_db
                    // could not insert anyway (exact fp32 length from kernel_postprocess >= max(lenbound, cdb.back().len /
                    // REDUCE_LEN_MARGIN_HALF)) instead of paying compute_x/uid/recompute for them on the CPU.  Candidates
                    // in [lenbound, insertion bound) are kept: the half kernel inserts such near-tail vectors too.
                    if( p_int8_filter_active and not (host_len_out[i] < p_fb) )
                        continue;
#endif
''', 'P_receive filter')
cu = insert_before(cu, "                CUDA_CHECK( cudaMemcpyAsync(host_nr_results, dev_nr_results, 2*sizeof(indextype), cudaMemcpyDeviceToHost, stream) );\n", r'''#ifdef G6K_P_INT8
                if( g6k_p_int8_mode() == 2 and VECDIM >= 64 ) {
                    CUDA_CHECK( cudaMemcpyAsync(host_indices_shadow, dev_indices_shadow, results * 2 * sizeof(indextype), cudaMemcpyDeviceToHost, stream) );
                    CUDA_CHECK( cudaMemcpyAsync(host_len_out_shadow, dev_len_out_shadow, results * sizeof(lentype), cudaMemcpyDeviceToHost, stream) );
                    CUDA_CHECK( cudaMemcpyAsync(host_nr_results_shadow, dev_nr_results_shadow, 2*sizeof(indextype), cudaMemcpyDeviceToHost, stream) );
                }
#endif
''', 'P_receive shadow D2H')
write('cuda/GPUStreamGeneral.cu', cu)

# ----------------------------------------------------------------------------------------
# 3i. kernel/gpu_sieve.cpp : hand the real insertion bound to the streams (MODE=1 filter)
# ----------------------------------------------------------------------------------------
g = read('kernel/gpu_sieve.cpp')
g = replace_once(g, "    // TODO: divide work dynamically using atomics?\n    size_t b = t_id;\n", r'''#ifdef G6K_P_INT8
    // int8 IMMA, G6K_P_INT8_MODE=1 + G6K_P_INT8_FILTER=1: the exact-length filter in P_receive_data must not drop
    // anything gpu_sieve_replace_in_db could still insert.  cdb is sorted here (parallel_sort_cdb() at the end of
    // the previous iteration; lenbound above was taken from cdb[cdb.size()-max_results]), so the loosest insertable
    // length this iteration is cdb.back().len / REDUCE_LEN_MARGIN_HALF.  lenbound itself still drives the GPU thresholds.
    {
        const float p_int8_insert_bound = float( cdb.back().len ) / float( REDUCE_LEN_MARGIN_HALF );
        for( size_t i = 0; i < streams; i++ )
            gpu_general[t_id][i]->p_insert_bound = p_int8_insert_bound;
    }
#endif
    // TODO: divide work dynamically using atomics?
    size_t b = t_id;
''', 'gpu_sieve.cpp insertion bound hook')
write('kernel/gpu_sieve.cpp', g)

# ----------------------------------------------------------------------------------------
# 4. cuda/bench_sieving.cpp : n / triple / lenbound from argv, explicit output, kernel-only event timing
# ----------------------------------------------------------------------------------------
b = read('cuda/bench_sieving.cpp')
b = replace_once(b, "        mode = atoi(argv[2]); \n", r'''        mode = atoi(argv[2]); 

    size_t n = 160;            // argv[3]: sieve dimension (VECDIM = n rounded up to 32)
    if( argc > 3 )
        n = atoi(argv[3]);
    bool gpu_triple = false;   // argv[4]: 1 = gpu_triple (kernel_triple_sieve[_int8]<VD,true>; int32 ips thresholds in the int8 path)
    if( argc > 4 )
        gpu_triple = atoi(argv[4]) != 0;
    float lenbound = 1.;       // argv[5]: pair bound ||x-y||^2 < lenbound (synthetic vectors have length ~1; 1.2 gives ~10^3 x more candidates)
    if( argc > 5 )
        lenbound = atof(argv[5]);
''', 'bench argv')
b = replace_once(b, "    const size_t n = 160;\n", "", 'bench n')
b = replace_once(b, "    const bool gpu_triple = false; \n", "", 'bench triple')
b = replace_once(b, "    float lenbound = 1.;\n", "", 'bench lenbound')
b = replace_once(b, r'''    std::cerr << mode << " " << bucket_size << " " << (flop_total / time_total * 1000. / std::pow(10., 12)) << std::endl;

    for( int s = 0; s < streams; s++ ) {
        //gpu[s]->P_receive_data( queue, true );
        //gpu[s]->bench_results();
        gpu[s]->free();
''', r'''    std::cerr << mode << " " << bucket_size << " " << (flop_total / time_total * 1000. / std::pow(10., 12)) << std::endl;
    // Explicit version of the line above: full-square MAC rate (streams*buckets*n*bucketsize^2, i.e. 2x the triangular
    // MACs the kernel performs, with n not VECDIM) over the WALL time of the loop; in mode 1 the wall time also
    // contains P_send_data (cuBLAS, quantisation) and P_receive_data.
    std::cerr << "bench_sieving: mode=" << mode << " bucket=" << bucket_size << " n=" << n << " triple=" << gpu_triple
              << " lenbound=" << lenbound << " wall_ms=" << time_total
              << " wall_rate_TMAC/s(full-square,n)=" << (flop_total / time_total * 1000. / std::pow(10., 12)) << std::endl;
    if( mode > 0 ) {
        // Kernel-only timing from the cudaEvents recorded around the sieve kernel (needs DEBUG_BENCHMARK=1 in the
        // GPUStreamGeneral.cu compile; only mode 1 calls P_receive_data, which reads the events).  Per stream:
        //   <full-square MACs = sum over buckets of bucketsize^2 * VECDIM>  <kernel ms>  <MACs/ms*1e3/2^40 ("TMAC/s", binary tera>
        // In G6K_P_INT8_MODE=2 (shadow) the interval covers the int8 AND the half kernel.
        std::cerr << "bench_sieving: per-stream kernel-only: [full-square MACs (bucketsize^2*VECDIM)] [kernel ms] [MACs/ms*1e3/2^40]" << std::endl;
        for( int s = 0; s < streams; s++ )
            gpu[s]->bench_results();
    }

    for( int s = 0; s < streams; s++ ) {
        //gpu[s]->P_receive_data( queue, true );
        gpu[s]->free();
''', 'bench output')
write('cuda/bench_sieving.cpp', b)

# ----------------------------------------------------------------------------------------
# 5. rebuild.sh : --p-int8 switch
# ----------------------------------------------------------------------------------------
r = read('rebuild.sh')
r = replace_once(r, "enable_yr=1\njobs=4\n", "enable_yr=1\nenable_p_int8=0\njobs=4\n", 'rebuild var')
r = replace_once(r, "\t\t-p|--no_popcount)\n\t\t\tenable_popcount=0\n\t\t\t;;\n", "\t\t-p|--no_popcount)\n\t\t\tenable_popcount=0\n\t\t\t;;\n\t\t--p-int8)\n\t\t\tenable_p_int8=1\n\t\t\t;;\n", 'rebuild case')
r = replace_once(r, "if [ \"$gpuvecnum\" != \"\" ]; then\n\tEXTRAFLAGS=\"$EXTRAFLAGS -DGPUVECNUM=${gpuvecnum}\"\nfi\n",
                    "if [ \"$gpuvecnum\" != \"\" ]; then\n\tEXTRAFLAGS=\"$EXTRAFLAGS -DGPUVECNUM=${gpuvecnum}\"\nfi\nif [ ${enable_p_int8} -eq 1 ]; then\n\tEXTRAFLAGS=\"$EXTRAFLAGS -DG6K_P_INT8\"\nfi\n", 'rebuild flag')
write('rebuild.sh', r)

print("all edits applied")
