// probe_int8_frag_layout.cu -- run ON THE NODE (A100, sm_80) before trusting the FAST epilogue of
// kernel_triple_sieve_int8.  It verifies the only undocumented layout fact the int8 kernel relies on:
//
//   (1) the element -> (row, col) mapping of the m16n16k16 INT32 accumulator fragment:
//         x[idx] == C[ lane/4 + 8*((idx/2)%2) ][ 2*(lane%4) + idx%2 + 8*(idx/4) ]
//       (the same mapping the production fp16 kernel already uses for its half accumulator).
//   (2) (informational) the per-lane register byte layout of the s8 matrix_a (row_major) and
//       matrix_b (col_major) fragments -- needed only for a future "pack" loader (row_matrix::load_pack
//       style) that would replace wmma::load_matrix_sync; the shipped kernel does not depend on it.
//
// build: /usr/local/cuda/bin/nvcc -std=c++17 -O2 -gencode arch=compute_80,code=sm_80 -o probe_int8_frag_layout probe_int8_frag_layout.cu
// run  : ./probe_int8_frag_layout      -> "ACC LAYOUT OK" (safe to use the FAST epilogue) or "ACC LAYOUT MISMATCH"
//                                        (then build with -DG6K_P_INT8_SAFE_EPILOGUE, which is layout agnostic)
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <mma.h>
using namespace nvcuda;

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1);} } while (0)

__global__ void probe(int* acc_row, int* acc_col, int* a_frag, int* b_frag, int* nelem) {
    __shared__ __align__(128) signed char A1[256], B1[256], A2[256], B2[256], Mrow[256], Mcol[256];
    const int lane = threadIdx.x;
    for (int i = lane; i < 256; i += 32) {
        const int r = i / 16, k = i % 16;        // row-major A: A[r][k] at r*16+k ; col-major B: B[k][c] at c*16+k (r plays c)
        A1[i] = (k == 0) ? (signed char)(r + 1) : 0;
        B1[i] = (k == 0) ? 1 : 0;
        A2[i] = (k == 0) ? 1 : 0;
        B2[i] = (k == 0) ? (signed char)(r + 1) : 0;
        Mrow[i] = (signed char)r;
        Mcol[i] = (signed char)k;
    }
    __syncwarp();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, int> c;

    // (1) C[i][j] = (i+1)  -> row ids
    wmma::fill_fragment(c, 0);
    wmma::load_matrix_sync(a, A1, 16);
    wmma::load_matrix_sync(b, B1, 16);
    wmma::mma_sync(c, a, b, c);
    for (int e = 0; e < c.num_elements; e++) acc_row[lane * 8 + e] = c.x[e] - 1;
    //     C[i][j] = (j+1)  -> col ids
    wmma::fill_fragment(c, 0);
    wmma::load_matrix_sync(a, A2, 16);
    wmma::load_matrix_sync(b, B2, 16);
    wmma::mma_sync(c, a, b, c);
    for (int e = 0; e < c.num_elements; e++) acc_col[lane * 8 + e] = c.x[e] - 1;

    // (2) operand register layout (informational)
    wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> ar, ak;
    wmma::load_matrix_sync(ar, Mrow, 16);
    wmma::load_matrix_sync(ak, Mcol, 16);
    for (int e = 0; e < ar.num_elements && e < 16; e++) { a_frag[(lane * 16 + e) * 2] = ar.x[e]; a_frag[(lane * 16 + e) * 2 + 1] = ak.x[e]; }
    wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> bc, bk;
    wmma::load_matrix_sync(bc, Mrow, 16);   // for col-major B the "row" index of our fill is the column c
    wmma::load_matrix_sync(bk, Mcol, 16);
    for (int e = 0; e < bc.num_elements && e < 16; e++) { b_frag[(lane * 16 + e) * 2] = bc.x[e]; b_frag[(lane * 16 + e) * 2 + 1] = bk.x[e]; }
    if (lane == 0) { nelem[0] = c.num_elements; nelem[1] = ar.num_elements; nelem[2] = bc.num_elements; }
}

int main() {
    int *d_row, *d_col, *d_a, *d_b, *d_n;
    CK(cudaMalloc(&d_row, 32 * 8 * sizeof(int)));
    CK(cudaMalloc(&d_col, 32 * 8 * sizeof(int)));
    CK(cudaMalloc(&d_a, 32 * 16 * 2 * sizeof(int)));
    CK(cudaMalloc(&d_b, 32 * 16 * 2 * sizeof(int)));
    CK(cudaMalloc(&d_n, 3 * sizeof(int)));
    probe<<<1, 32>>>(d_row, d_col, d_a, d_b, d_n);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    int h_row[256], h_col[256], h_a[1024], h_b[1024], h_n[3];
    CK(cudaMemcpy(h_row, d_row, sizeof(h_row), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_col, d_col, sizeof(h_col), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_a, d_a, sizeof(h_a), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_b, d_b, sizeof(h_b), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_n, d_n, sizeof(h_n), cudaMemcpyDeviceToHost));
    printf("num_elements: acc(int32)=%d  a(s8)=%d  b(s8)=%d\n", h_n[0], h_n[1], h_n[2]);

    int bad = 0;
    for (int lane = 0; lane < 32; lane++) {
        for (int e = 0; e < 8; e++) {
            const int er = lane / 4 + 8 * ((e / 2) % 2);
            const int ec = 2 * (lane % 4) + (e % 2) + 8 * (e / 4);
            const int gr = h_row[lane * 8 + e], gc = h_col[lane * 8 + e];
            if (gr != er || gc != ec) {
                if (bad < 16) printf("  lane %2d x[%d]: got (row %2d, col %2d) expected (row %2d, col %2d)\n", lane, e, gr, gc, er, ec);
                bad++;
            }
        }
    }
    printf(bad == 0 ? "ACC LAYOUT OK   (FAST epilogue of kernel_triple_sieve_int8 is valid on this GPU)\n"
                    : "ACC LAYOUT MISMATCH (%d elements) -> build with -DG6K_P_INT8_SAFE_EPILOGUE\n", bad);

    printf("\nmatrix_a s8 row_major fragment: lane -> [(row,k)] per element\n");
    for (int lane = 0; lane < 32; lane++) {
        printf("  lane %2d:", lane);
        for (int e = 0; e < h_n[1] && e < 16; e++) printf(" (%2d,%2d)", h_a[(lane * 16 + e) * 2], h_a[(lane * 16 + e) * 2 + 1]);
        printf("\n");
    }
    printf("\nmatrix_b s8 col_major fragment: lane -> [(col,k)] per element\n");
    for (int lane = 0; lane < 32; lane++) {
        printf("  lane %2d:", lane);
        for (int e = 0; e < h_n[2] && e < 16; e++) printf(" (%2d,%2d)", h_b[(lane * 16 + e) * 2], h_b[(lane * 16 + e) * 2 + 1]);
        printf("\n");
    }
    return bad == 0 ? 0 : 2;
}
