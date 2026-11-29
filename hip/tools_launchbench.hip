
#include <hip/hip_runtime.h>
#include <dlfcn.h>
#include <cstdio>
#include <ctime>
extern "C" __global__ void nop(void* a, void* b, void* c, void* d, void* e, void* f) {}
int main() {
    hipFunction_t f; hipGetFuncBySymbol(&f, (const void*) nop);
    void *x = nullptr; void* args[6] = {&x,&x,&x,&x,&x,&x};
    const int N = 20000;
    // warm
    for (int i = 0; i < 100; i++) hipModuleLaunchKernel(f, 1,1,1, 32,1,1, 0, nullptr, args, nullptr);
    hipDeviceSynchronize();
    timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < N; i++) hipModuleLaunchKernel(f, 1,1,1, 32,1,1, 0, nullptr, args, nullptr);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    printf("hipModuleLaunchKernel: %.3f us/launch (queueing only, %d launches)\n", ms * 1e3 / N, N);
    hipDeviceSynchronize();
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < N; i++) hipModuleLaunchKernel(f, 1,1,1, 32,1,1, 0, nullptr, args, nullptr);
    hipDeviceSynchronize();
    clock_gettime(CLOCK_MONOTONIC, &t1);
    ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    printf("same + sync:        %.3f us/launch\n", ms * 1e3 / N);
    return 0;
}
