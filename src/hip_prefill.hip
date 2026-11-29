// Prefill dense GEMMs on gfx1030 via rocBLAS.
//
// Strata's AMD notes and our own measurement agree: on RDNA2 rocBLAS only has *tuned* kernels for
// fp16-in/fp16-out (and fp16-in/fp32-out) GEMM -- we measured 9.8 TFLOP/s for f16xf16->f32 on a
// 2304x2304x1024 shape, against ~0.6 TFLOP/s for the hand-written FMA GEMM. So the fast prompt path
// on this card is: dequantize the weight rows to fp16 once per chunk, convert the activation tile to
// fp16, and call rocBLAS.
//
// Both entry points live in the same .so as the kernels, so the Rust side just dlsyms them and the
// stream keeps everything ordered with the surrounding hand-written kernels.

#include "hip_gemm.hip"
#include <rocblas/rocblas.h>

struct DeqArgs {
    uint w_lo, w_hi, row_bytes, wtype;
    uint rows, k, src_row0, dst_stride;   // dst is [rows][dst_stride] fp16, row r = src_row0 + r
};

// dequantize `rows` quantized rows (wtype 12/14/8/6/30) into contiguous fp16
extern "C" __global__ void k_deq_f16(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const uchar * W = (const uchar *) __b0;
    const uchar * PB = (const uchar *) __b1;
    h16 * D = (h16 *) __b2;
    const DeqArgs & a = *(const DeqArgs *) __b5;
    const uint row = blockIdx.y;
    if (row >= a.rows) return;
    const uint r = a.src_row0 + row;
    const uchar * src = (a.wtype == 30 ? PB : W) + (ulong(a.w_hi) << 32 | a.w_lo) + (ulong) r * a.row_bytes;
    // 16 values per thread x 16 threads per block => 256 values per block; grid.x covers K
    const uint k0 = (blockIdx.x * blockDim.x + threadIdx.x) * 16;
    if (k0 >= a.k) return;
    h16 * dst = D + (ulong) row * a.dst_stride + k0;
    deq16(src, a.wtype, k0, dst);
}

static rocblas_handle hg_handle() {
    static rocblas_handle h = nullptr;
    if (!h) rocblas_create_handle(&h);
    return h;
}

// C[t][r] = sum_k B[t][k] * A[r][k]   (f16 in, f32 accumulate, f32 out; ldo = C row stride)
extern "C" int ink_hgemm(const void * w_f16, const void * x_f16, void * c_f32, int rows, int tokens, int k,
                         int ldc, void * stream) {
    rocblas_handle h = hg_handle();
    rocblas_set_stream(h, (hipStream_t) stream);
    const float alpha = 1.0f, beta = 0.0f;
    // row-major (rows x K) as column-major (K x rows) with lda = K, and the same for the inputs, so both
    // operands are transposed and C comes out column-major (rows x tokens) = our row-major [t][r]
    rocblas_status st = rocblas_gemm_ex(
        h, rocblas_operation_transpose, rocblas_operation_transpose,
        rows, tokens, k,
        &alpha,
        w_f16, rocblas_datatype_f16_r, k,
        x_f16, rocblas_datatype_f16_r, k,
        &beta,
        c_f32, rocblas_datatype_f32_r, ldc,
        c_f32, rocblas_datatype_f32_r, ldc,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    return (int) st;
}
