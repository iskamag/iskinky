
#include "../src/kernels.hip"
#include <cstdio>
extern "C" __global__ void probe(void * b0) {
    const uint tid = threadIdx.x, lane = tid & 31;
    float f = (float) (32 - lane);
    int v = (int) (1000 - lane);
    float mx = simd_max(f), mn = simd_min(v);
    // index of the smallest among (lane == 5 ? 3 : 0x7fffffff)
    int c = (lane == 5) ? 3 : 0x7fffffff;
    int cm = simd_min(c);
    int toks = as_type<int>(as_type<float>((int) 12345));
    if (tid == 0) {
        double * o = (double *) b0;
        o[0] = mx; o[1] = mn; o[2] = cm; o[3] = toks;
    }
}
int main() {
    void *d = nullptr; hipMalloc(&d, 1024);
    hipFunction_t f; hipGetFuncBySymbol(&f, (const void *) probe);
    void *args[6] = { &d, &d, &d, &d, &d, &d };
    hipModuleLaunchKernel(f, 1,1,1, 32,1,1, 0, nullptr, args, nullptr);
    auto e = hipDeviceSynchronize();
    double out[4] = {0};
    hipMemcpy(out, d, 32, hipMemcpyDeviceToHost);
    printf("simd_max(float 32..1) = %.1f (want 32)\n", out[0]);
    printf("simd_min(int 1000..969) = %.1f (want 969)\n", out[1]);
    printf("simd_min(index of lane5) = %.1f (want 3)\n", out[2]);
    printf("as_type roundtrip 12345 = %.1f\n", out[3]);
    return (out[0] == 32 && out[1] == 969 && out[2] == 3 && out[3] == 12345) ? 0 : 1;
}
