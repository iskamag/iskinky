
#include <hip/hip_runtime.h>
extern "C" __global__ void addk(const float* a, const float* b, float* c, int n){
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i] + (float)threadIdx.x*0.0f;
}
