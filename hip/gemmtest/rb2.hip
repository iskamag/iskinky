
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
typedef _Float16 h16;

static int run(rocblas_handle h, const h16 *w, const h16 *x, void *c, int rows, int tokens, int k, int dt16, int reps, double *ms) {
    rocblas_float alpha = 1.f, beta = 0.f;
    const rocblas_datatype dty = dt16 ? rocblas_datatype_f16_r : rocblas_datatype_f32_r;
    auto go = [&]() {
        return rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_transpose, rows, tokens, k,
                               &alpha, w, rocblas_datatype_f16_r, k, x, rocblas_datatype_f16_r, k, &beta,
                               c, dty, rows, c, dty, rows, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    };
    rocblas_status st = go();
    hipError_t e = hipDeviceSynchronize();
    if (e) { printf("   hip sync error %s\n", hipGetErrorString(e)); return 1; }
    if (st != 0) { printf("   rocblas status %d\n", (int) st); return 1; }
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    hipEventRecord(e0);
    for (int i = 0; i < reps; i++) go();
    hipEventRecord(e1); hipEventSynchronize(e1);
    float t = 0; hipEventElapsedTime(&t, e0, e1); *ms = t / reps;
    return 0;
}

int main(int argc, char ** argv) {
    const int onlyN = argc > 1 ? atoi(argv[1]) : 0;
    const int onlyT = argc > 2 ? atoi(argv[2]) : 0;   // -1: f32 out only, 1: f16 out only, 0: both
    const int Mreq = argc > 3 ? atoi(argv[3]) : 2304;
    const int Kreq = argc > 4 ? atoi(argv[4]) : 2304;
    rocblas_handle h; rocblas_create_handle(&h);
    char v[64] = {0}; rocblas_get_version_string(v, sizeof(v)); printf("rocblas %s\n", v);
    const int K = Kreq, M = Mreq, maxN = onlyN ? onlyN : 1024;
    h16 *dW = nullptr, *dX = nullptr; void *dC = nullptr;
    std::vector<h16> w((size_t) M * K), x((size_t) maxN * K);
    for (size_t i = 0; i < w.size(); i++) w[i] = (h16) (((int) (i * 37 % 199) - 99) / 99.0f);
    for (size_t i = 0; i < x.size(); i++) x[i] = (h16) (((int) (i * 53 % 197) - 98) / 98.0f);
    hipMalloc(&dW, w.size() * 2); hipMalloc(&dX, x.size() * 2);
    hipMemcpy(dW, w.data(), w.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dX, x.data(), x.size() * 2, hipMemcpyHostToDevice);
    for (int n : {1, 2, 8, 16, 32, 64, 128, 256, 512, 1024}) {
        if (onlyN && n != onlyN) continue;
        for (int dt16 = 0; dt16 < 2; dt16++) {
            if (onlyT == 1 && dt16 == 0) continue; if (onlyT == -1 && dt16 == 1) continue;
            const size_t cb = (size_t) M * n * (dt16 ? 2 : 4);
            hipMalloc(&dC, cb); hipMemset(dC, 0, cb);
            double ms = 0;
            if (run(h, dW, dX, dC, M, n, K, dt16, 5, &ms)) { printf("N=%4d dt16=%d failed\n", n, dt16); hipFree(dC); dC = nullptr; continue; }
            // correctness: check a few (t, r) entries against a scalar dot product
            double worst = 0;
            for (int t = 0; t < (n < 4 ? n : 3); t++) for (int r = 0; r < M; r += 397) {
                double acc = 0;
                for (int k = 0; k < K; k++) acc += (double) w[(size_t) r * K + k] * (double) x[(size_t) t * K + k];
                double got;
                if (dt16) { h16 v2; hipMemcpy(&v2, (char *) dC + ((size_t) t * M + r) * 2, 2, hipMemcpyDeviceToHost); got = (double) v2; }
                else { float v2; hipMemcpy(&v2, (char *) dC + ((size_t) t * M + r) * 4, 4, hipMemcpyDeviceToHost); got = v2; }
                worst = fmax(worst, fabs(got - acc) / (fabs(acc) + 1e-3));
            }
            const double flop = 2.0 * M * n * K;
            printf("N=%4d dt16=%d : %8.3f ms  %6.2f TFLOP/s  %6.1f GB/s(weights)  worst rel err %.5f %s\n",
                   n, dt16, ms, flop / ms / 1e9, (double) M * K * 2 / ms / 1e6, worst, worst < 3e-2 ? "ok" : "BAD");
            fflush(stdout);
            hipFree(dC); dC = nullptr;
        }
    }
    return 0;
}
