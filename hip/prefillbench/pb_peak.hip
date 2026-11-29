
// pb_peak.hip -- what gfx1030's VALU / LDS pipes actually sustain, with a co-measured
// full-rate integer reference (v_add_u32) so absolute clock drift does not fool us.
// 8 independent chains per loop (ILP=8): throughput, not latency. Round-robin runs.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>

#define NR 20000

__global__ void k_add32(int* out) {
  int c0=1,c1=2,c2=3,c3=4,c4=5,c5=6,c6=7,c7=8;
#pragma unroll 1
  for (int i=0;i<NR;i++) {
    c0+=c1; c1+=c2; c2+=c3; c3+=c4; c4+=c5; c5+=c6; c6+=c7; c7+=c0;
  }
  if (threadIdx.x==0) out[0]=c0+c1+c2+c3+c4+c5+c6+c7;
}
__global__ void k_fma32(float* out) {
  float a=1.0009765625f,b=0.9990234375f,c0=a,c1=a,c2=a,c3=a,c4=a,c5=a,c6=a,c7=a;
#pragma unroll 1
  for (int i=0;i<NR;i++) {
    c0=__fmaf_rn(a,b,c0); c1=__fmaf_rn(a,b,c1); c2=__fmaf_rn(a,b,c2); c3=__fmaf_rn(a,b,c3);
    c4=__fmaf_rn(a,b,c4); c5=__fmaf_rn(a,b,c5); c6=__fmaf_rn(a,b,c6); c7=__fmaf_rn(a,b,c7);
  }
  if (threadIdx.x==0) out[0]=c0+c1+c2+c3+c4+c5+c6+c7;
}
__global__ void k_pkfma(float* out) {
  __half2 a=__float2half2_rn(0.0009765625f);
  __half2 c0=a,c1=a,c2=a,c3=a,c4=a,c5=a,c6=a,c7=a;
#pragma unroll 1
  for (int i=0;i<NR;i++) {
    c0=__hfma2(a,a,c0); c1=__hfma2(a,a,c1); c2=__hfma2(a,a,c2); c3=__hfma2(a,a,c3);
    c4=__hfma2(a,a,c4); c5=__hfma2(a,a,c5); c6=__hfma2(a,a,c6); c7=__hfma2(a,a,c7);
  }
  if (threadIdx.x==0) out[0]=__low2float(c0)+__low2float(c1)+__low2float(c2)+__low2float(c3)
                           +__low2float(c4)+__low2float(c5)+__low2float(c6)+__low2float(c7);
}
__global__ void k_fdot2(float* out) {
  __half2 a=__float2half2_rn(0.0009765625f);
  float c0=0,c1=0,c2=0,c3=0,c4=0,c5=0,c6=0,c7=0;
#pragma unroll 1
  for (int i=0;i<NR;i++) {
    c0=__builtin_amdgcn_fdot2(a,a,c0,0); c1=__builtin_amdgcn_fdot2(a,a,c1,0);
    c2=__builtin_amdgcn_fdot2(a,a,c2,0); c3=__builtin_amdgcn_fdot2(a,a,c3,0);
    c4=__builtin_amdgcn_fdot2(a,a,c4,0); c5=__builtin_amdgcn_fdot2(a,a,c5,0);
    c6=__builtin_amdgcn_fdot2(a,a,c6,0); c7=__builtin_amdgcn_fdot2(a,a,c7,0);
  }
  if (threadIdx.x==0) out[0]=c0+c1+c2+c3+c4+c5+c6+c7;
}
__global__ void k_sdot4(int* out) {
  int a=0x01010101;
  int c0=0,c1=0,c2=0,c3=0,c4=0,c5=0,c6=0,c7=0;
#pragma unroll 1
  for (int i=0;i<NR;i++) {
    c0=__builtin_amdgcn_sdot4(a,a,c0,0); c1=__builtin_amdgcn_sdot4(a,a,c1,0);
    c2=__builtin_amdgcn_sdot4(a,a,c2,0); c3=__builtin_amdgcn_sdot4(a,a,c3,0);
    c4=__builtin_amdgcn_sdot4(a,a,c4,0); c5=__builtin_amdgcn_sdot4(a,a,c5,0);
    c6=__builtin_amdgcn_sdot4(a,a,c6,0); c7=__builtin_amdgcn_sdot4(a,a,c7,0);
  }
  if (threadIdx.x==0) out[0]=c0+c1+c2+c3+c4+c5+c6+c7;
}
__global__ void k_sdot8(int* out) {
  int a=0x01010101, b=0x11111111;
  int c0=0,c1=0,c2=0,c3=0,c4=0,c5=0,c6=0,c7=0;
#pragma unroll 1
  for (int i=0;i<NR;i++) {
    c0=__builtin_amdgcn_sdot8(a,b,c0,0); c1=__builtin_amdgcn_sdot8(a,b,c1,0);
    c2=__builtin_amdgcn_sdot8(a,b,c2,0); c3=__builtin_amdgcn_sdot8(a,b,c3,0);
    c4=__builtin_amdgcn_sdot8(a,b,c4,0); c5=__builtin_amdgcn_sdot8(a,b,c5,0);
    c6=__builtin_amdgcn_sdot8(a,b,c6,0); c7=__builtin_amdgcn_sdot8(a,b,c7,0);
  }
  if (threadIdx.x==0) out[0]=c0+c1+c2+c3+c4+c5+c6+c7;
}
// LDS dword: 8 loads at loop-invariant offsets (no address math in the loop)
__global__ void k_lds32(int* out) {
  __shared__ int sm[256];
  if (threadIdx.x<256) sm[threadIdx.x]=threadIdx.x;
  __syncthreads();
  int b = threadIdx.x & 63;
  int c0=0,c1=0,c2=0,c3=0,c4=0,c5=0,c6=0,c7=0;
#pragma unroll 1
  for (int i=0;i<NR;i++) {
    c0^=sm[b+0]; c1^=sm[b+64]; c2^=sm[b+128]; c3^=sm[b+192];
    c4^=sm[b+32]; c5^=sm[b+96]; c6^=sm[b+160]; c7^=sm[b+224];
  }
  if (threadIdx.x==0) out[0]=c0^c1^c2^c3^c4^c5^c6^c7;
}
// LDS 128-bit: same trick
__global__ void k_lds128(int* out) {
  __shared__ int4 sm[256];
  if (threadIdx.x<256) sm[threadIdx.x]=make_int4(threadIdx.x,1,2,3);
  __syncthreads();
  int b = threadIdx.x & 63;
  int4 c0,c1,c2,c3,c4,c5,c6,c7;
#pragma unroll 1
  for (int i=0;i<NR;i++) {
    c0=sm[b+0]; c1=sm[b+64]; c2=sm[b+128]; c3=sm[b+192];
    c4=sm[b+32]; c5=sm[b+96]; c6=sm[b+160]; c7=sm[b+224];
    c0.x^=c1.x^c2.x^c3.x^c4.x^c5.x^c6.x^c7.x;   /* keep the loads: 8 LDS + 7 XOR per iteration */
  }
  if (threadIdx.x==0) out[0]=c0.x+c1.x+c2.x+c3.x+c4.x+c5.x+c6.x+c7.x;
}

typedef void (*FN)();
static int GRID=0, REP=3;
static float* gf=0; static int* gi=0;
static void L_add32(){ k_add32<<<GRID,256>>>(gi); }
static void L_fma32(){ k_fma32<<<GRID,256>>>(gf); }
static void L_pkfma(){ k_pkfma<<<GRID,256>>>(gf); }
static void L_fdot2(){ k_fdot2<<<GRID,256>>>(gf); }
static void L_sdot4(){ k_sdot4<<<GRID,256>>>(gi); }
static void L_sdot8(){ k_sdot8<<<GRID,256>>>(gi); }
static void L_lds32(){ k_lds32<<<GRID,256>>>(gi); }
static void L_lds128(){ k_lds128<<<GRID,256>>>(gi); }

struct Probe { const char* name; FN fn; double mac; const char* unit; };
static float time_launch(FN f){ hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b);
  f(); hipDeviceSynchronize(); hipEventRecord(a); for(int r=0;r<REP;r++) f();
  hipEventRecord(b); hipEventSynchronize(b); float ms=0; hipEventElapsedTime(&ms,a,b); return ms*1e-3f; }
int main(){
  int dev=0; hipGetDevice(&dev); hipDeviceProp_t pr; hipGetDeviceProperties(&pr,dev);
  printf("device: %s  multiProcessorCount=%d  maxclock=%d MHz  mem %d MHz x %d bit\n",
         pr.name, pr.multiProcessorCount, pr.clockRate/1000, pr.memoryClockRate/1000, pr.memoryBusWidth);
  printf("  if 2 SIMD32/CU and 60 CU: 3840 lanes; effective clock = lane_instr_per_s / 3840\n");
  GRID = pr.multiProcessorCount*8;
  printf("  grid=%d blocks x 256 thr, NR=%d, REP=%d (=%d rounds averaged by min)\n", GRID, NR, REP, 4);
  hipMalloc(&gf,4); hipMalloc(&gi,4);
  Probe P[] = {
    {"v_add_u32", L_add32, 0.0, "-"}, {"v_fma_f32", L_fma32, 1.0, "TMAC/s"},
    {"v_pk_fma_f16", L_pkfma, 2.0, "TMAC/s"}, {"v_dot2_f32_f16", L_fdot2, 2.0, "TMAC/s"},
    {"v_dot4_i32_i8", L_sdot4, 4.0, "TMAC/s"}, {"v_dot8_i32_i4", L_sdot8, 8.0, "TMAC/s"},
    {"ds_read_b32", L_lds32, 0.0, "-"}, {"ds_read_b128", L_lds128, 0.0, "GB/s"},
  };
  int n = sizeof(P)/sizeof(P[0]);
  float best[16]; for(int i=0;i<n;i++) best[i]=1e9f;
  for (int round=0; round<4; round++)
    for (int i=0;i<n;i++){ float s=time_launch(P[i].fn); if(s<best[i]) best[i]=s; }
  double lanes = (double)GRID*256.0;
  for (int i=0;i<n;i++){
    double instr = (double)REP*lanes*(double)NR*8.0;
    double rate = instr/best[i];
    printf("%-15s %9.1f G lane-instr/s  %8.3f %-8s (%.3f ms)  LDS bytes/s=%.1f TB/s\n",
      P[i].name, rate/1e9, rate*P[i].mac/1e12, P[i].unit, best[i]*1e3f/REP, rate*32.0*16.0/2.0/1e12);
  }
  return 0;
}
