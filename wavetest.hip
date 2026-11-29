
#include <hip/hip_runtime.h>
#include <cstdio>
__global__ void k(int* out, unsigned* ws) {
  int v = threadIdx.x;
  out[threadIdx.x] = __shfl_xor_sync(0xffffffffffffffffull, v, 32);
  if (threadIdx.x == 0) {
    *ws = (unsigned)__builtin_amdgcn_wavefrontsize();
  }
}
int main(){
  int *d; unsigned *ws; hipMalloc(&d, 64*sizeof(int)); hipMalloc(&ws, sizeof(unsigned));
  k<<<1,64>>>(d, ws);
  auto e = hipDeviceSynchronize(); if (e) printf("err %s\n", hipGetErrorString(e));
  int h[64]; unsigned w=0; hipMemcpy(h,d,sizeof h,hipMemcpyDeviceToHost); hipMemcpy(&w,ws,4,hipMemcpyDeviceToHost);
  for(int i=0;i<4;i++) printf("%d->%d ", i, h[i]); printf("\n");
  printf("wavefrontsize=%u\n", w);
  return 0;
}
