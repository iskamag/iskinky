
#include "../src/hip_gemm.hip"
#include <cstdio>
#include <cstring>

__global__ void k_show(void * b0, void * b1, void * b2, void * b3, void * b4, void * b5) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        unsigned long * o = (unsigned long *) b0;
        o[0] = (unsigned long) b1; o[1] = (unsigned long) b2; o[2] = (unsigned long) b3;
        o[3] = (unsigned long) b4; o[4] = (unsigned long) b5;
        o[5] = 0xdeadbeefull;
    }
}

int main() {
    void *d = nullptr, *e = nullptr;
    printf("malloc out: %s\n", hipGetErrorString(hipMalloc(&d, 4096)));
    printf("malloc in : %s\n", hipGetErrorString(hipMalloc(&e, 4096)));
    printf("d=%p e=%p\n", d, e);
    unsigned long out[6] = {0};
    hipFunction_t f; hipGetFuncBySymbol(&f, (const void *) k_show);

    // module launch with slot pointers
    void *args[6] = { &d, &e, &e, &e, &e, &e };
    auto s = hipModuleLaunchKernel(f, 1,1,1, 32,1,1, 0, nullptr, args, nullptr);
    if (!s) s = hipDeviceSynchronize();
    printf("module launch: %s\n", s ? hipGetErrorString(s) : "ok");
    if (!s) { hipMemcpy(out, d, 48, hipMemcpyDeviceToHost); printf("  got b1..b5 = %lx %lx %lx %lx %lx\n", out[0], out[1], out[2], out[3], out[4]); }

    // friendly API
    memset(out, 0, sizeof out);
    hipMemset(d, 0, 64);
    k_show<<<1, 32>>>(d, e, e, e, e, e);
    s = hipDeviceSynchronize();
    printf("ggl launch  : %s\n", s ? hipGetErrorString(s) : "ok");
    if (!s) { hipMemcpy(out, d, 48, hipMemcpyDeviceToHost); printf("  got b1..b5 = %lx %lx %lx %lx %lx\n", out[0], out[1], out[2], out[3], out[4]); }
    printf("expected e=%lx\n", (unsigned long) e);
    return 0;
}
