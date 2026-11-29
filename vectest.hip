
#include <hip/hip_runtime.h>
typedef float v2f __attribute__((ext_vector_type(2)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef _Float16 h16;
typedef _Float16 v2h __attribute__((ext_vector_type(2)));
typedef _Float16 v4h __attribute__((ext_vector_type(4)));
typedef unsigned int uint;
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef char v4c __attribute__((ext_vector_type(4)));
typedef uchar v4uc __attribute__((ext_vector_type(4)));
typedef uint v4u __attribute__((ext_vector_type(4)));
typedef int v4i __attribute__((ext_vector_type(4)));
typedef ushort v4us __attribute__((ext_vector_type(4)));

__device__ inline v4f mk(float a){ v4f r; r.x=a;r.y=a;r.z=a;r.w=a; return r; }
__device__ inline v4f mk(float a,float b,float c,float d){ v4f r; r.x=a;r.y=b;r.z=c;r.w=d; return r; }
__device__ inline v4f mk(v4h h){ return __builtin_convertvector(h, v4f); }
__device__ inline v4f mk(v4c h){ return __builtin_convertvector(h, v4f); }
__device__ inline v4f mk(v4i h){ return __builtin_convertvector(h, v4f); }
__device__ inline v4f mk(v4u h){ return __builtin_convertvector(h, v4f); }
__device__ inline v4f mk(v2f a, v2f b){ v4f r; r.xy = a; r.zw = b; return r; }
__device__ inline v4h mkh(float a){ v4h r; r.x=a;r.y=a;r.z=a;r.w=a; return r; }
__device__ inline v4h mkh(v4f a){ return __builtin_convertvector(a, v4h); }
__device__ inline v4u mku(uint a){ v4u r; r.x=a;r.y=a;r.z=a;r.w=a; return r; }
__device__ inline v4u mku(uint a,uint b,uint c,uint d){ v4u r; r.x=a;r.y=b;r.z=c;r.w=d; return r; }
__device__ inline float dot(v4f a, v4f b){ return __builtin_reduce_add(a*b); }
template<class T, class U> __device__ inline T as_type(U u){ T r; __builtin_memcpy(&r,&u,sizeof(T)); return r; }

__global__ void k(const float* in, float* out, int* iout){
  __shared__ v4f sh[8];
  v4f a = mk(in[threadIdx.x]);
  v4f b = mk(in[0], in[1], in[2], in[3]);
  v4f sums = mk(0.0f);
  sums[0] += 1.5f; sums[2] *= 2.0f;
  sums += a; sums *= 0.5f;
  b += sums;
  v4h h = mkh(1024.0f16);
  v4f hf = mk(h);
  v4u u = mku(0xFu);
  u = (u & mku(1u)) << mku(4u);
  v4f c = mk(__builtin_convertvector(u, v4i)) - mk(16.0f);
  sh[threadIdx.x & 7] = a + b + hf + c;
  __syncthreads();
  out[threadIdx.x] = dot(sh[0], sh[1]) + sums.x + sums.y + sums.z + sums.w;
  out[threadIdx.x] += (float)h.x + (float)(as_type<h16>(0x3c00u));
  iout[threadIdx.x] = as_type<int>(1.0f);
  h16 x = (h16)1.5f;
  h16 y = x * (h16)2.0f;
  out[threadIdx.x] += (float)y;
}
__global__ void kv(float* out){
  int lane = threadIdx.x & 31;
  float v = out[lane];
  // warp reduce
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down(v, o);
  out[lane] = v;
}
int main(){ float *d; hipMalloc(&d, 256); k<<<1,32>>>(d,d,(int*)d); kv<<<1,32>>>(d); hipDeviceSynchronize(); return 0; }
