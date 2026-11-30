
// msl_compat.h - minimal Metal Shading Language compatibility layer for HIP (gfx10/gfx1030, wave32).
// Vectors are clang ext_vector_type so MSL-style arithmetic, indexing and .x/.y/.z/.w work natively.
#pragma once
#include <hip/hip_runtime.h>
#include <math.h>

typedef unsigned int   uint;
typedef unsigned char  uchar;
typedef unsigned short ushort;
typedef unsigned long  ulong;
typedef short          short_;

// ---- scalars
typedef _Float16 h16;

// ---- vectors (MSL names are rewritten by gen.py: float4 -> v4f, half4 -> v4h, ...)
typedef float v2f __attribute__((ext_vector_type(2)));
typedef float v3f __attribute__((ext_vector_type(3)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef _Float16 v2h __attribute__((ext_vector_type(2)));
typedef _Float16 v3h __attribute__((ext_vector_type(3)));
typedef _Float16 v4h __attribute__((ext_vector_type(4)));
typedef uint  v4u  __attribute__((ext_vector_type(4)));
typedef int   v4i  __attribute__((ext_vector_type(4)));
typedef uint  v2u  __attribute__((ext_vector_type(2)));
typedef uint  v3u  __attribute__((ext_vector_type(3)));
typedef char  v4c  __attribute__((ext_vector_type(4)));
typedef uchar v4uc __attribute__((ext_vector_type(4)));
typedef ushort v4us __attribute__((ext_vector_type(4)));
typedef int   v2i  __attribute__((ext_vector_type(2)));

// ---- MSL "packed" (unaligned) vector loads
typedef struct __attribute__((packed)) p_c4_t { char x,y,z,w; __host__ __device__ operator v4c() const { v4c r; r.x=x; r.y=y; r.z=z; r.w=w; return r; } } p_c4;
typedef struct __attribute__((packed)) p_uc4_t { uchar x,y,z,w; __host__ __device__ operator v4uc() const { v4uc r; r.x=x; r.y=y; r.z=z; r.w=w; return r; } } p_uc4;
typedef struct __attribute__((packed)) p_us4_t { ushort x,y,z,w; __host__ __device__ operator v4us() const { v4us r; r.x=x; r.y=y; r.z=z; r.w=w; return r; } } p_us4;
typedef struct __attribute__((packed)) p_us3_t { ushort x,y,z; __host__ __device__ operator v3u() const { v3u r; r.x=x; r.y=y; r.z=z; return r; } } p_us3;
typedef struct __attribute__((packed)) p_u3_t { uint x,y,z; __host__ __device__ operator v3u() const { v3u r; r.x=x; r.y=y; r.z=z; return r; } } p_u3;
typedef struct __attribute__((packed)) p_u3d_t { uint x,y,z; } p_u3d;

// ---- vector constructors (MSL functional casts)
__device__ __forceinline__ v4f mk_v4f(float a){ v4f r; r.x=a; r.y=a; r.z=a; r.w=a; return r; }
__device__ __forceinline__ v4f mk_v4f(float a, float b, float c, float d){ v4f r; r.x=a; r.y=b; r.z=c; r.w=d; return r; }
__device__ __forceinline__ v4f mk_v4f(v4f a, v4f b, v4f c, v4f d){ v4f r; r.x=a.x; r.y=b.y; r.z=c.z; r.w=d.w; return r; }
__device__ __forceinline__ v4f mk_v4f(v4f a){ return a; }
__device__ __forceinline__ v4f mk_v4f(v4h a){ return __builtin_convertvector(a, v4f); }
__device__ __forceinline__ v4f mk_v4f(v4c a){ return __builtin_convertvector(a, v4f); }
__device__ __forceinline__ v4f mk_v4f(v4uc a){ return __builtin_convertvector(a, v4f); }
__device__ __forceinline__ v4f mk_v4f(v4i a){ return __builtin_convertvector(a, v4f); }
__device__ __forceinline__ v4f mk_v4f(v4u a){ return __builtin_convertvector(a, v4f); }
__device__ __forceinline__ v4f mk_v4f(v2f a, v2f b){ v4f r; r.x=a.x; r.y=a.y; r.z=b.x; r.w=b.y; return r; }
__device__ __forceinline__ v4f mk_v4f(v2f a){ v4f r; r.x=a.x; r.y=a.y; r.z=0.f; r.w=0.f; return r; }
__device__ __forceinline__ v2f mk_v2f(float a){ v2f r; r.x=a; r.y=a; return r; }
__device__ __forceinline__ v2f mk_v2f(float a, float b){ v2f r; r.x=a; r.y=b; return r; }
__device__ __forceinline__ v2f mk_v2f(v2h a){ return __builtin_convertvector(a, v2f); }
__device__ __forceinline__ v2f mk_v2f(v2f a){ return a; }
__device__ __forceinline__ v3f mk_v3f(float a){ v3f r; r.x=a; r.y=a; r.z=a; return r; }
__device__ __forceinline__ v3f mk_v3f(float a, float b, float c){ v3f r; r.x=a; r.y=b; r.z=c; return r; }

__device__ __forceinline__ v4h mk_v4h(float a){ v4h r; r.x=(h16)a; r.y=(h16)a; r.z=(h16)a; r.w=(h16)a; return r; }
__device__ __forceinline__ v4h mk_v4h(h16 a){ v4h r; r.x=a; r.y=a; r.z=a; r.w=a; return r; }
__device__ __forceinline__ v4h mk_v4h(float a, float b, float c, float d){ v4h r; r.x=(h16)a; r.y=(h16)b; r.z=(h16)c; r.w=(h16)d; return r; }
__device__ __forceinline__ v4h mk_v4h(v4f a){ return __builtin_convertvector(a, v4h); }
__device__ __forceinline__ v4h mk_v4h(v4c a){ return __builtin_convertvector(__builtin_convertvector(a, v4i), v4h); }
__device__ __forceinline__ v4h mk_v4h(v4uc a){ return __builtin_convertvector(__builtin_convertvector(a, v4i), v4h); }
__device__ __forceinline__ v4h mk_v4h(v4h a){ return a; }
__device__ __forceinline__ v2h mk_v2h(h16 a, h16 b){ v2h r; r.x=a; r.y=b; return r; }
__device__ __forceinline__ v2h mk_v2h(float a, float b){ v2h r; r.x=(h16)a; r.y=(h16)b; return r; }
__device__ __forceinline__ v2h mk_v2h(v2h a){ return a; }
__device__ __forceinline__ v2h mk_v2h(v2f a){ return __builtin_convertvector(a, v2h); }
__device__ __forceinline__ v2h mk_v2h(h16 a){ v2h r; r.x=a; r.y=a; return r; }
__device__ __forceinline__ v4h mk_v4h(v2h a, v2h b){ v4h r; r.x=a.x; r.y=a.y; r.z=b.x; r.w=b.y; return r; }

__device__ __forceinline__ v4u mk_v4u(uint a){ v4u r; r.x=a; r.y=a; r.z=a; r.w=a; return r; }
__device__ __forceinline__ v4u mk_v4u(uint a, uint b, uint c, uint d){ v4u r; r.x=a; r.y=b; r.z=c; r.w=d; return r; }
__device__ __forceinline__ v4u mk_v4u(v4u a){ return a; }
__device__ __forceinline__ v4u mk_v4u(v4uc a){ return __builtin_convertvector(a, v4u); }
__device__ __forceinline__ v4u mk_v4u(v4us a){ return __builtin_convertvector(a, v4u); }
__device__ __forceinline__ v4u mk_v4u(v4i a){ return __builtin_convertvector(a, v4u); }
__device__ __forceinline__ v4i mk_v4i(int a){ v4i r; r.x=a; r.y=a; r.z=a; r.w=a; return r; }
__device__ __forceinline__ v4i mk_v4i(int a, int b, int c, int d){ v4i r; r.x=a; r.y=b; r.z=c; r.w=d; return r; }
__device__ __forceinline__ v4i mk_v4i(v4i a){ return a; }
__device__ __forceinline__ v4i mk_v4i(v4u a){ return __builtin_convertvector(a, v4i); }
__device__ __forceinline__ v4c mk_v4c(v4c a){ return a; }
__device__ __forceinline__ v4c mk_v4c(char a){ v4c r; r.x=a; r.y=a; r.z=a; r.w=a; return r; }
__device__ __forceinline__ v4c mk_v4c(p_c4 a){ v4c r; r.x=a.x; r.y=a.y; r.z=a.z; r.w=a.w; return r; }
__device__ __forceinline__ v4uc mk_v4uc(p_uc4 a){ v4uc r; r.x=a.x; r.y=a.y; r.z=a.z; r.w=a.w; return r; }
__device__ __forceinline__ v4uc mk_v4uc(v4uc a){ return a; }
__device__ __forceinline__ v4us mk_v4us(p_us4 a){ v4us r; r.x=a.x; r.y=a.y; r.z=a.z; r.w=a.w; return r; }
__device__ __forceinline__ v4us mk_v4us(v4us a){ return a; }

// ---- dot, as_type, math helpers
__device__ __forceinline__ float clamp(float x, float a, float b){ return fminf(fmaxf(x, a), b); }
__device__ __forceinline__ int   clamp(int x, int a, int b){ return min(max(x, a), b); }
__device__ __forceinline__ uint  clamp(uint x, uint a, uint b){ return min(max(x, a), b); }
__device__ __forceinline__ v2u mk_v2u(uint a, uint b){ v2u r; r.x=a; r.y=b; return r; }
__device__ __forceinline__ v3u mk_v3u(uint a, uint b, uint c){ v3u r; r.x=a; r.y=b; r.z=c; return r; }
__device__ __forceinline__ v3u mk_v3u(p_u3 a){ v3u r; r.x=a.x; r.y=a.y; r.z=a.z; return r; }
__device__ __forceinline__ v2i mk_v2i(int a, int b){ v2i r; r.x=a; r.y=b; return r; }

__device__ __forceinline__ float dot(v4f a, v4f b){ return a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w; }
__device__ __forceinline__ float dot(v2f a, v2f b){ return a.x*b.x + a.y*b.y; }
__device__ __forceinline__ v4f fma(v4f a, v4f b, v4f c){ return a*b+c; }
__device__ __forceinline__ v4f fma(v4f a, v4f b, float c){ return a*b+c; }
__device__ __forceinline__ v4f fma(v4f a, float b, float c){ return a*b+c; }
__device__ __forceinline__ v4f fma(v4f a, float b, v4f c){ return a*b+c; }
__device__ __forceinline__ v2f fma(v2f a, v2f b, v2f c){ return a*b+c; }
__device__ __forceinline__ v4h fma(v4h a, v4h b, v4h c){ return a*b+c; }
template <typename T, typename U> __device__ __forceinline__ T as_type(U u){ T r; __builtin_memcpy(&r, &u, sizeof(T)); return r; }
__device__ __forceinline__ float rsqrt_(float x){ return rsqrtf(x); }

// ---- warp (wave32) collectives; the metal simdgroup is 32 lanes and so is a gfx10 wavefront
// Metal's simd_*_ reduce over the 32-lane simdgroup AND leave the result in every lane, so these use a
// butterfly (xor) reduction rather than a tree that leaves the total in lane 0 only.
__device__ __forceinline__ float simd_sum(float v){ for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o); return v; }
__device__ __forceinline__ float simd_max(float v){ for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o)); return v; }
__device__ __forceinline__ float simd_min(float v){ for (int o = 16; o > 0; o >>= 1) v = fminf(v, __shfl_xor(v, o)); return v; }
__device__ __forceinline__ int simd_max(int v){ for (int o = 16; o > 0; o >>= 1) v = max(v, __shfl_xor(v, o)); return v; }
__device__ __forceinline__ int simd_min(int v){ for (int o = 16; o > 0; o >>= 1) v = min(v, __shfl_xor(v, o)); return v; }
__device__ __forceinline__ float simd_shuffle(float v, ushort lane){ return __shfl(v, (int)lane); }
__device__ __forceinline__ float simd_shuffle_xor(float v, ushort mask){ return __shfl_xor(v, (int)mask); }
__device__ __forceinline__ int simd_shuffle(int v, ushort lane){ return __shfl(v, (int)lane); }
__device__ __forceinline__ int simd_shuffle_xor(int v, ushort mask){ return __shfl_xor(v, (int)mask); }
__device__ __forceinline__ float simd_broadcast(float v, ushort lane){ return __shfl(v, (int)lane); }
__device__ __forceinline__ float simd_prefix_inclusive_sum(float v){
    float r = v;
    for (int o = 1; o < 32; o <<= 1) { float t = __shfl_up(r, o); if ((threadIdx.x & 31) >= o) r += t; }
    return r;
}
__device__ __forceinline__ float simd_prefix_exclusive_sum(float v){ return simd_prefix_inclusive_sum(v) - v; }

// ---- atomics with MSL spellings
typedef unsigned int atomic_uint;
typedef int atomic_int;
__device__ __forceinline__ uint atomic_fetch_add_explicit(atomic_uint * p, uint v, int order){ (void)order; return atomicAdd(p, v); }
__device__ __forceinline__ uint atomic_fetch_max_explicit(atomic_uint * p, uint v, int order){ (void)order; return atomicMax(p, v); }
__device__ __forceinline__ void atomic_store_explicit(atomic_uint * p, uint v, int order){ (void)order; __atomic_store_n(p, v, __ATOMIC_RELAXED); }
__device__ __forceinline__ uint atomic_load_explicit(atomic_uint * p, int order){ (void)order; return __atomic_load_n(p, __ATOMIC_RELAXED); }
#define memory_order_relaxed 0
#define memory_order_acquire 1
#define memory_order_release 2
#define memory_order_seq_cst 3

// MSL barrier spellings
#define threadgroup_barrier(x) __syncthreads()
#define threadgroup_barrier_device(x) do { __threadfence_block(); __syncthreads(); } while (0)
#define mem_flags__mem_threadgroup 0
