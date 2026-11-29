
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
typedef _Float16 h16;
int main(int argc, char ** argv) {
    const int N = atoi(argv[1]), M = atoi(argv[2]), K = atoi(argv[3]);
    const int mode = atoi(argv[4]);   // 0: f16 in / f16 out / f32 compute; 1: f32 in / f32 out (SS); 2: f16 in / f32 out / f32 compute
    rocblas_handle h; rocblas_create_handle(&h);
    void *dW = nullptr, *dX = nullptr, *dC = nullptr, *dD = nullptr;
    const int esz = (mode == 1) ? 4 : 2;
    std::vector<float> wf((size_t) M * K), xf((size_t) N * K);
    for (size_t i = 0; i < wf.size(); i++) wf[i] = ((int) (i * 37 % 199) - 99) / 99.0f;
    for (size_t i = 0; i < xf.size(); i++) xf[i] = ((int) (i * 53 % 197) - 98) / 98.0f;
    if (mode == 1) {
        hipMalloc(&dW, wf.size() * 4); hipMalloc(&dX, xf.size() * 4);
        hipMemcpy(dW, wf.data(), wf.size() * 4, hipMemcpyHostToDevice);
        hipMemcpy(dX, xf.data(), xf.size() * 4, hipMemcpyHostToDevice);
    } else {
        std::vector<h16> w(wf.size()), x(xf.size());
        for (size_t i = 0; i < wf.size(); i++) { w[i] = (h16) wf[i]; wf[i] = (float) w[i]; }
        for (size_t i = 0; i < xf.size(); i++) { x[i] = (h16) xf[i]; xf[i] = (float) x[i]; }
        hipMalloc(&dW, w.size() * 2); hipMalloc(&dX, x.size() * 2);
        hipMemcpy(dW, w.data(), w.size() * 2, hipMemcpyHostToDevice);
        hipMemcpy(dX, x.data(), x.size() * 2, hipMemcpyHostToDevice);
    }
    (void) esz;
    const int osz = (mode == 0) ? 2 : 4;
    hipMalloc(&dC, (size_t) M * N * osz); hipMalloc(&dD, (size_t) M * N * osz);
    hipMemset(dC, 0, (size_t) M * N * osz); hipMemset(dD, 0, (size_t) M * N * osz);
    rocblas_float alpha = 1.f, beta = 0.f;
    const rocblas_datatype in_ty = (mode == 1) ? rocblas_datatype_f32_r : rocblas_datatype_f16_r;
    const rocblas_datatype out_ty = (mode == 0) ? rocblas_datatype_f16_r : rocblas_datatype_f32_r;
    auto go = [&]() {
        return (int) rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_transpose, M, N, K, &alpha,
                                     dW, in_ty, K, dX, in_ty, K, &beta,
                                     dC, out_ty, M, dD, out_ty, M, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    };
    const int st = go();
    hipError_t e = hipDeviceSynchronize();
    printf("mode=%d N=%d M=%d K=%d -> status %d, %s\n", mode, N, M, K, st, e ? hipGetErrorString(e) : "no hip error");
    if (e || st) return 1;
    double worst = 0;
    for (int t = 0; t < (N < 3 ? N : 3); t++) for (int r = 0; r < M; r += 401) {
        double acc = 0;
        for (int k = 0; k < K; k++) acc += (double) wf[(size_t) r * K + k] * (double) xf[(size_t) t * K + k];
        double got;
        if (osz == 2) { h16 v; hipMemcpy(&v, (char *) dD + ((size_t) t * M + r) * 2, 2, hipMemcpyDeviceToHost); got = (double) v; }
        else { float v; hipMemcpy(&v, (char *) dD + ((size_t) t * M + r) * 4, 4, hipMemcpyDeviceToHost); got = v; }
        worst = fmax(worst, fabs(got - acc) / (fabs(acc) + 1e-3));
    }
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    for (int i = 0; i < 2; i++) go();
    hipEventRecord(e0); for (int i = 0; i < 10; i++) go(); hipEventRecord(e1); hipEventSynchronize(e1);
    float t = 0; hipEventElapsedTime(&t, e0, e1);
    printf("   %7.3f ms  %.2f TFLOP/s  %6.1f GB/s of weights   worst rel err %.5f %s\n", t / 10,
           2.0 * M * N * K / (t / 10) / 1e9, (double) M * K * (mode == 1 ? 4 : 2) / (t / 10) / 1e6, worst, worst < 3e-2 ? "ok" : "BAD");
    return 0;
}
