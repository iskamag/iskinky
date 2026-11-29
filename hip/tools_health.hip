
#include <hip/hip_runtime.h>
#include <cstdio>
__global__ void k(float* o, const float* i) { int t = blockIdx.x*blockDim.x+threadIdx.x; if (t < 64) o[t] = i[t] * 2.0f; }
int main(){
  float h[64]; for (int t=0;t<64;t++) h[t]=t;
  float *o,*i; auto e1 = hipMalloc(&o, 256); auto e2 = hipMalloc(&i, 256);
  if (e1||e2) { printf("malloc failed %d %d\n", e1, e2); return 1; }
  hipMemcpy(i, h, 256, hipMemcpyHostToDevice);
  k<<<1,64>>>(o,i);
  auto e = hipDeviceSynchronize();
  printf("sync: %s\n", hipGetErrorString(e));
  hipMemcpy(h, o, 256, hipMemcpyDeviceToHost);
  printf("ok %f %f\n", h[3], h[63]);
  return 0;
}
