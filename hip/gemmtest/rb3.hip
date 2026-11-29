
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
typedef _Float16 h16;
int main(int argc, char ** argv) {
    const int N = atoi(argv[1]), M = atoi(argv[2]), K = atoi(argv[3]);
    const int dt16 = atoi(argv[4]);           // 1: f16 out, 0: f32 out
    const int tmode = atoi(argv[5]);          // 0: none/none, 1: T/T, 2: T/N, 3: N/T
    const int ctype = atoi(argv[6]);          // 1: compute f16, 0: compute f32
    const int useHgemm = atoi(argv[7]);       // 1: classic rocblas_hgemm (f16 out, compute f16)
    rocblas_handle h; rocblas_create_handle(&h);
    h16 *dW = nullptr, *dX = nullptr; void *dC = nullptr;
    std::vector<h16> w((size_t) M * K), x((size_t) N * K);
    for (size_t i = 0; i < w.size(); i++) w[i] = (h16) (((int) (i * 37 % 199) - 99) / 99.0f);
    for (size_t i = 0; i < x.size(); i++) x[i] = (h16) (((int) (i * 53 % 197) - 98) / 98.0f);
    hipMalloc(&dW, w.size() * 2); hipMalloc(&dX, x.size() * 2);
    hipMemcpy(dW, w.data(), w.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dX, x.data(), x.size() * 2, hipMemcpyHostToDevice);
    const size_t cb = (size_t) M * N * (dt16 || useHgemm ? 2 : 4);
    hipMalloc(&dC, cb); hipMemset(dC, 0, cb);
    rocblas_float alpha = 1.f, beta = 0.f;
    rocblas_half alf = {}, bet = {};
    const rocblas_datatype cty = ctype ? rocblas_datatype_f16_r : rocblas_datatype_f32_r;
    // shapes: with TT, A is [M][K] row-major via (K x M) col-major, B is [N][K] row-major via (K x N), C is [N][M] col-major
    rocblas_operation ta = (tmode == 0 || tmode == 3) ? rocblas_operation_none : rocblas_operation_transpose;
    rocblas_operation tb = (tmode == 0 || tmode == 2) ? rocblas_operation_none : rocblas_operation_transpose;
    int mm = M, nn = N, kk = K, lda = K, ldb = K;
    if (tmode != 1) { mm = K; nn = N; kk = M; lda = M; ldb = K; }   // toy: just something dimensionally legal
    auto go = [&]() {
        if (useHgemm) return (int) rocblas_hgemm(h, ta, tb, nn, mm, kk, &alf, (const rocblas_half *) dX, ldb, (const rocblas_half *) dW, lda, &bet, (rocblas_half *) dC, nn);
        const rocblas_datatype dty = dt16 ? rocblas_datatype_f16_r : rocblas_datatype_f32_r;
        return (int) rocblas_gemm_ex(h, ta, tb, mm, nn, kk, &alpha,
                                     dX, rocblas_datatype_f16_r, ldb, dW, rocblas_datatype_f16_r, lda, &beta,
                                     dC, dty, mm, dC, dty, mm, cty, rocblas_gemm_algo_standard, 0, 0);
    };
    const int st = go();
    hipError_t e = hipDeviceSynchronize();
    printf("N=%d M=%d K=%d dt16=%d tmode=%d ctype=%d hgemm=%d -> status %d, %s\n", N, M, K, dt16, tmode, ctype, useHgemm, st,
           e ? hipGetErrorString(e) : "no hip error");
    if (e || st) return 1;
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    for (int i = 0; i < 2; i++) go();
    hipEventRecord(e0); for (int i = 0; i < 10; i++) go(); hipEventRecord(e1); hipEventSynchronize(e1);
    float t = 0; hipEventElapsedTime(&t, e0, e1);
    const double flop = 2.0 * mm * nn * kk;
    printf("   %7.3f ms  %.2f TFLOP/s\n", t / 10, flop / (t / 10) / 1e9);
    return 0;
}
