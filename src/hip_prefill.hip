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
    deq16_any(src, a.wtype, k0, dst);
}

struct F2HArgs { uint src_off, dst_off, k, rows, src_stride, dst_stride; };

// f32 rows of the activation arena -> fp16 rows of a *different* buffer.
//
// k_tohalf writes back into the arena it reads (slot 2 both ways), which is right for staging a weight
// tile but cannot stage an activation tile into scratch: binding scratch as slot 2 made the source
// pointer land outside the arena (a device fault on the first prefill). Here the destination is its
// own buffer slot (3), like k_deq_f16, so source and destination never alias.
//   __b2: arena (float *), __b5.src_off/src_stride in floats
//   __b3: destination (h16 *), dst_off/dst_stride in halves
extern "C" __global__ void k_f32_to_f16(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const float * A = (const float *) __b2;
    h16 * D = (h16 *) __b3;
    const F2HArgs & a = *(const F2HArgs *) __b5;
    const uint r = blockIdx.y;
    if (r >= a.rows) return;
    const uint c = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c >= a.k) return;
    const float * src = A + a.src_off + (ulong) r * a.src_stride + c;
    h16 * dst = D + (ulong) a.dst_off + (ulong) r * a.dst_stride + c;
    if (c + 4 <= a.k) *(v4h *) dst = mk_v4h(*(const v4f *) src);
    else for (int i = 0; i < 4; i++) dst[i] = (h16) src[i];
}

static rocblas_handle hg_handle() {
    static rocblas_handle h = nullptr;
    if (!h) rocblas_create_handle(&h);
    return h;
}

// C[t][r] = sum_k B[t][k] * A[r][k]   (f16 in, f32 accumulate; ldo = C row stride)
static int hgemm_common(const void * w_f16, const void * x_f16, void * c, int rows, int tokens, int k,
                        int ldc, void * stream, int dt16) {
    rocblas_handle h = hg_handle();
    rocblas_set_stream(h, (hipStream_t) stream);
    const float alpha = 1.0f, beta = 0.0f;
    // row-major (rows x K) as column-major (K x rows) with lda = K, and the same for the inputs, so both
    // operands are transposed and C comes out column-major (rows x tokens) = our row-major [t][r]
    const rocblas_datatype dty = dt16 ? rocblas_datatype_f16_r : rocblas_datatype_f32_r;
    rocblas_status st = rocblas_gemm_ex(
        h, rocblas_operation_transpose, rocblas_operation_transpose,
        rows, tokens, k,
        &alpha,
        w_f16, rocblas_datatype_f16_r, k,
        x_f16, rocblas_datatype_f16_r, k,
        &beta,
        c, dty, ldc,
        c, dty, ldc,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    return (int) st;
}

extern "C" int ink_hgemm(const void * w_f16, const void * x_f16, void * c_f32, int rows, int tokens, int k,
                         int ldc, void * stream) {
    return hgemm_common(w_f16, x_f16, c_f32, rows, tokens, k, ldc, stream, 0);
}

// same GEMM with an fp16 destination (the MoE path keeps every per-assignment intermediate in half,
// as the upstream fp16 path does)
extern "C" int ink_hgemm16(const void * w_f16, const void * x_f16, void * c_f16, int rows, int tokens, int k,
                           int ldc, void * stream) {
    return hgemm_common(w_f16, x_f16, c_f16, rows, tokens, k, ldc, stream, 1);
}
