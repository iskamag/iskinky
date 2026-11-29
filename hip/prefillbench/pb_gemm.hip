// pb_gemm.hip -- is ~2.21 TMAC/s of quantized GEMM reachable on gfx1030 for the MoE expert shapes?
// Compute-bound microbenchmark: K=2304, N=2304, M=32/64/128/256; weights staged into LDS and
// re-multiplied `reps` times, so the timed loop is LDS+register resident (rate = MACs, not bytes).
// A linear fit over reps separates the streaming (staging) cost from the steady-state MAC rate.
// Every format is packed by the host from quantized fp32 weights and verified against a CPU
// double-precision reference built from the SAME packed bytes.
// Build/run: see README.md.  Variants: see VERDICT.md.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <algorithm>

#define NQ 4      /* lanes spanning N (consecutive)          */
#define MQ 8      /* lanes spanning M (consecutive)          */
#define WAVES 4
#define THREADS (WAVES*32)

enum { F_F16=0, F_F16PK, F_EXPPK, F_EXPDOT, F_Q40D8, F_IQ4, F_Q40S4, F_Q8S4, F_NFMT };
static const char* FN[F_NFMT] = {"f16 + fdot2 (a)","f16 + v_pk_fma_f16","int4->f16 v_pk_fma (b)",
                                 "int4->f16 fdot2 (b2)","q4_0 raw dot8 (d1)","iq4nl->int8 sdot4 (c)",
                                 "q4_0->int8 sdot4 (d2)","q8_0 + sdot4 (e)"};
/* k-values per weight dword, and per activation dword */
/* k-values covered by one 16-byte (int4) LDS read, weights and activations */
static int WK4(int f){ return (f==F_Q8S4) ? 16 : 32; }                    /* b128 = 4 dwords */
static int AK4(int f){ return (f==F_F16||f==F_F16PK||f==F_EXPPK||f==F_EXPDOT) ? 8
                           : (f==F_Q8S4 ? 16 : 32); }
static int NBD(int f){ return 32 / WK4(f) < 1 ? 1 : 32 / WK4(f); }         /* k4-steps per 32-k block */

static const signed char KV_IQ4NL[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
/* int4 nibble order inside a weight dword: expansion-friendly pairs (n0,n1) at bits 0..3 / 16..19 */
static const int PERM4[8] = {0,2,4,6,1,3,5,7};   /* bit-slot m holds k = kbase + PERM4[m] */
static const int PINV[8] = {0,4,1,5,2,6,3,7};   /* inverse of PERM4: k-offset -> bit slot */
/* sdot4-on-nibbles needs the low-nibble bytes (slots 0,2,4,6) to be 4 CONSECUTIVE k, so those two
   formats use a second nibble order: slot -> k */
static const int PERM4B[8] = {0,4,1,5,2,6,3,7};
static const int PINVB[8]  = {0,2,4,6,1,3,5,7};   /* k-offset -> bit slot for PERM4B */
static inline const int* wperm(int fmt){ return (fmt==F_IQ4||fmt==F_Q40S4)? PERM4B : PERM4; }
static inline const int* winv (int fmt){ return (fmt==F_IQ4||fmt==F_Q40S4)? PINVB  : PINV; }

/* ================================================================= host packing */
static inline unsigned f16b(float x){ __half h=__float2half(x); unsigned u=0; memcpy(&u,&h,2); return u; }
static inline float    frnd(float x){ return __half2float(__float2half(x)); }   /* fp16-rounded scale */
struct Packed { std::vector<unsigned> W; std::vector<float> D; int ks=0, kb=0; };

/* quantize one 32-block of a row -> codes (dequant = d*code) */
static float blockquant(int fmt, const float* x, int* code){
  float amax = 0.f; for (int i=0;i<32;i++) amax = std::max(amax, fabsf(x[i]));
  float d;
  if (fmt==F_Q40D8||fmt==F_Q40S4||fmt==F_EXPPK||fmt==F_EXPDOT) { /* Q4_0: value = d*(n-8) */
    d = frnd(amax/8.0f); if (d==0) d=1e-8f;
    for (int i=0;i<32;i++){ int q=(int)lroundf(x[i]/d)+8; code[i]=q<0?0:(q>15?15:q); }
  } else if (fmt==F_IQ4) {                     /* IQ4_NL: 16-entry codebook, d = amax/127 */
    d = frnd(amax/127.0f); if (d==0) d=1e-8f;
    for (int i=0;i<32;i++){ int best=0; double bd=1e30;
      for (int c=0;c<16;c++){ double e=fabs((double)x[i]-(double)d*KV_IQ4NL[c]); if(e<bd){bd=e;best=c;} }
      code[i]=best; }
  } else if (fmt==F_Q8S4) {                    /* Q8_0: int8, d = amax/127 */
    d = frnd(amax/127.0f); if (d==0) d=1e-8f;
    for (int i=0;i<32;i++){ int q=(int)lroundf(x[i]/d); code[i]=q<-127?-127:(q>127?127:q); }
  } else { d = 1.f; for (int i=0;i<32;i++) code[i]=0; }
  return d;
}
/* pack a [N][K] fp32 matrix; W is laid out [kstep][N] (transposed: the kernel's LDS tile order) */
static Packed packW(int fmt, const float* w, int N, int K){
  Packed P; int KS = (fmt==F_F16||fmt==F_F16PK)?2 : (fmt==F_Q8S4?4:8);
  int ks = K/KS, kb = K/32;
  P.W.assign((size_t)ks*N, 0u); P.D.assign((size_t)kb*N, 1.f); P.ks=ks; P.kb=kb;
  int code[32];
  for (int n=0;n<N;n++) for (int b=0;b<kb;b++){
    const float* x = w + (size_t)n*K + b*32;
    float d = (fmt==F_F16||fmt==F_F16PK) ? 1.f : blockquant(fmt, x, code);
    P.D[(size_t)b*N + n] = d;
    for (int s=0;s<32/KS;s++){
      int kstep = b*(32/KS) + s; unsigned dw = 0;
      for (int m=0;m<KS;m++){
        int kk = s*KS + m;                       /* k-offset inside the 32-block */
        unsigned v;
        if (fmt==F_F16||fmt==F_F16PK)      v = f16b(x[kk]);
        else if (fmt==F_Q8S4)              v = (unsigned)(unsigned char)(signed char)code[kk];
        else                               v = (unsigned)code[s*KS + wperm(fmt)[m]]; /* bit-slot m <-> k = 8s+perm[m] */
        if (fmt==F_F16 && (m&1)) dw |= v << 16;
        else if (fmt==F_F16PK && (m&1)) dw |= v << 16;
        else if (fmt==F_F16||fmt==F_F16PK) dw |= v;
        else if (fmt==F_Q8S4)              dw |= v << (8*m);
        else                               dw |= v << (4*m);
      }
      P.W[(size_t)kstep*N + n] = dw;
    }
  }
  return P;
}
/* pack activations [M][K]; int8/int4 paths use the *same* nibble/byte order the kernel expects */
static Packed packA(int fmt, const float* a, int M, int K){
  Packed P; int KS = (fmt==F_F16||fmt==F_F16PK||fmt==F_EXPPK||fmt==F_EXPDOT)?2:4;
  int ks = K/KS, kb = K/32;
  P.W.assign((size_t)ks*M, 0u); P.D.assign((size_t)kb*M, 1.f); P.ks=ks; P.kb=kb;
  int code[32];
  for (int m=0;m<M;m++) for (int b=0;b<kb;b++){
    const float* x = a + (size_t)m*K + b*32;
    if (fmt==F_F16||fmt==F_F16PK||fmt==F_EXPPK||fmt==F_EXPDOT) {
      P.D[(size_t)b*M+m]=1.f;
      for (int s=0;s<16;s++) P.W[(size_t)(b*16+s)*M + m] = f16b(x[2*s]) | (f16b(x[2*s+1])<<16);
    } else if (fmt==F_Q40D8) {          /* int4 nibbles, PERM4 order, same as weights */
      float d = blockquant(fmt, x, code); P.D[(size_t)b*M+m]=d;
      for (int s=0;s<4;s++){ unsigned dw=0;
        for (int t=0;t<8;t++) dw |= (unsigned)(code[s*8+PERM4[t]] ^ 8) << (4*t);  /* -> signed int4 */
        P.W[(size_t)(b*4+s)*M + m] = dw; }
    } else if (fmt==F_Q8S4) {           /* int8, 4 consecutive k per dword */
      float d = blockquant(fmt, x, code); P.D[(size_t)b*M+m]=d;
      for (int s=0;s<8;s++){ unsigned dw=0;
        for (int t=0;t<4;t++) dw |= (unsigned)(unsigned char)(signed char)code[s*4+t] << (8*t);
        P.W[(size_t)(b*8+s)*M + m] = dw; }
    } else {                            /* F_IQ4 / F_Q40S4: dword t = 4 consecutive k (8 dwords/block) */
      float d = blockquant(F_Q8S4, x, code);   /* activations are int8 in both cases */
      P.D[(size_t)b*M+m]=d;
      for (int t=0;t<8;t++){ unsigned dw=0;
        for (int q=0;q<4;q++) dw |= (unsigned)(unsigned char)(signed char)code[t*4+q] << (8*q);
        P.W[(size_t)(b*8+t)*M + m] = dw; }
    }
  }
  return P;
}

/* ================================================================= device */
__device__ __forceinline__ int sdot4(int a,int b,int c){ return __builtin_amdgcn_sdot4(a,b,c,0); }
__device__ __forceinline__ int dot8(int a,int b,int c){ return __builtin_amdgcn_sdot8(a,b,c,0); }
__device__ __forceinline__ float fdot2(__half2 a,__half2 b,float c){ return __builtin_amdgcn_fdot2(a,b,c,0); }
__device__ __forceinline__ __half2 H2(int a,int b){ return __floats2half2_rn((float)a,(float)b); }
__device__ __constant__ signed char KVD[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};

/* 4 int4 nibbles -> 4 int8 codebook entries (v_perm window: 1st arg bytes 4..7, 2nd arg 0..3) */
__device__ __forceinline__ int lut16(int idx,int t0,int t1,int t2,int t3){
  int i3 = idx & 0x07070707;
  int lo = (int)__builtin_amdgcn_perm(t1,t0,i3);
  int hi = (int)__builtin_amdgcn_perm(t3,t2,i3);
  int bt = (idx >> 3) & 0x01010101;          /* code >= 8 selects the high table */
  int msk = (bt << 8) - bt;
  return (hi & msk) | (lo & ~msk);
}
/* Q4_0 nibble -> half2 of (n-8): (w & 0x000F000F) + 0x64006400 gives half(1024+n) exactly;
   the -1032 is folded into the per-block DP correction on the activation side. */
__device__ __forceinline__ __half2 nib2half(int w){
  int h = (w & 0x000F000F) + 0x64006400;      /* half2(1024+n0, 1024+n1), exact */
  __half2 t = *(__half2*)&h;
  return __hadd2(t, __float2half2_rn(-1032.0f));   /* -> half2(n0-8, n1-8) */
}

/* ---------------------------------------------------------------- kernel */
/* grid = (N/NT, M/MW) with NT = WAVES*NQ*NP, MW = MQ*MP.  Lane (nq,mq) owns
   n = bx*NT + wave*NQ*NP + nq + NQ*i (i<NP) and m = by*MW + mq + MQ*j (j<MP).
   Weights and activations live in LDS as int4 (= one 16-byte ds_read_b128 each);
   `reps` re-runs the k loop over the resident tile. */
template<int FMT,int NP,int MP>
__global__ void __launch_bounds__(THREADS) kgemm(
    const int4* __restrict__ Wg, const float* __restrict__ DWg,
    const int4* __restrict__ Ag, const float* __restrict__ DAg,
    float* __restrict__ C, int M, int N, int K, int reps, int KC)
{
  constexpr int NT = WAVES*NQ*NP, MW = MQ*MP;
  constexpr int WK4 = ((FMT==F_F16||FMT==F_F16PK)?8:(FMT==F_Q8S4?16:32));  /* k per 16-byte W read */
  constexpr int AK4 = (FMT==F_F16||FMT==F_F16PK||FMT==F_EXPPK||FMT==F_EXPDOT)?8:(FMT==F_Q40D8?32:16);
  constexpr int NA8 = (AK4==32?1:32/AK4);            /* A int4 reads per 32-k block */
  constexpr bool SCALED = (FMT!=F_F16 && FMT!=F_F16PK);
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int nq = lane % NQ, mq = lane / NQ;
  const int nloc0 = wave*(NQ*NP) + nq, mloc0 = mq;
  const int bx = blockIdx.x, by = blockIdx.y;
  extern __shared__ char smem[];
  int4* sW = (int4*)smem;
  int4* sA = sW + (size_t)(KC/WK4)*NT;
  float* sDW = (float*)(sA + (size_t)(KC/AK4)*MW);
  float* sDA = sDW + (size_t)(KC/32)*NT;

  float facc[NP][MP];
  #pragma unroll
  for (int i=0;i<NP;i++) for (int j=0;j<MP;j++) facc[i][j]=0.f;

  for (int k0=0; k0<K; k0+=KC) {
    /* stage the tile: plain copies, coalesced on n / m */
    for (int t=threadIdx.x; t<(KC/WK4)*NT; t+=THREADS)
      sW[t] = Wg[(size_t)(k0/WK4 + t/NT)*N + bx*NT + (t%NT)];
    for (int t=threadIdx.x; t<(KC/AK4)*MW; t+=THREADS)
      sA[t] = Ag[(size_t)(k0/AK4 + t/MW)*M + by*MW + (t%MW)];
    if (SCALED) {
      for (int t=threadIdx.x; t<(KC/32)*NT; t+=THREADS)
        sDW[t] = DWg[(size_t)(k0/32 + t/NT)*N + bx*NT + (t%NT)];
      for (int t=threadIdx.x; t<(KC/32)*MW; t+=THREADS)
        sDA[t] = DAg[(size_t)(k0/32 + t/MW)*M + by*MW + (t%MW)];
    }
    __syncthreads();
    const int4* wp = sW + nloc0;
    const int4* ap = sA + mloc0;
    for (int r=0;r<reps;r++) {
      const int4* wq = wp; const int4* aq = ap;
      if constexpr (FMT==F_F16 || FMT==F_F16PK) {
        for (int t=0;t<KC/WK4;t++) {
          int4 w[NP], a[MP];
          #pragma unroll
          for (int i=0;i<NP;i++) w[i]=wq[i*NQ];
          #pragma unroll
          for (int j=0;j<MP;j++) a[j]=aq[j*MQ];
          #pragma unroll
          for (int i=0;i<NP;i++) for (int j=0;j<MP;j++) {
            if constexpr (FMT==F_F16) {
              facc[i][j]=fdot2(*(__half2*)&w[i].x,*(__half2*)&a[j].x,facc[i][j]);
              facc[i][j]=fdot2(*(__half2*)&w[i].y,*(__half2*)&a[j].y,facc[i][j]);
              facc[i][j]=fdot2(*(__half2*)&w[i].z,*(__half2*)&a[j].z,facc[i][j]);
              facc[i][j]=fdot2(*(__half2*)&w[i].w,*(__half2*)&a[j].w,facc[i][j]);
            } else {
              __half2 ac = __float2half2_rn(0.f);
              ac=__hfma2(*(__half2*)&w[i].x,*(__half2*)&a[j].x,ac);
              ac=__hfma2(*(__half2*)&w[i].y,*(__half2*)&a[j].y,ac);
              ac=__hfma2(*(__half2*)&w[i].z,*(__half2*)&a[j].z,ac);
              ac=__hfma2(*(__half2*)&w[i].w,*(__half2*)&a[j].w,ac);
              facc[i][j] += __low2float(ac)+__high2float(ac);
            }
          }
          wq += NT; aq += MW;
        }
      }
      else if constexpr (FMT==F_EXPPK || FMT==F_EXPDOT) {
        for (int t=0;t<KC/32;t++) {                    /* 32 k: one weight int4 per n */
          int4 w[NP];
          #pragma unroll
          for (int i=0;i<NP;i++) w[i]=wq[i*NQ];
          float dac[NP][MP];
          #pragma unroll
          for (int i=0;i<NP;i++) for (int j=0;j<MP;j++) dac[i][j]=0.f;
          #pragma unroll
          for (int st=0;st<4;st++) {                   /* 8 k per LDS step (4 half2) */
            int4 a[MP];
            #pragma unroll
            for (int j=0;j<MP;j++) a[j]=aq[j*MQ];
            __half2 ww[NP][4];
            #pragma unroll
            for (int i=0;i<NP;i++){
              int d = (st==0)? w[i].x : (st==1)? w[i].y : (st==2)? w[i].z : w[i].w;
              ww[i][0]=nib2half(d); ww[i][1]=nib2half(d>>4);
              ww[i][2]=nib2half(d>>8); ww[i][3]=nib2half(d>>12);
            }
            #pragma unroll
            for (int i=0;i<NP;i++) for (int j=0;j<MP;j++) {
              if constexpr (FMT==F_EXPDOT) {
                dac[i][j]=fdot2(ww[i][0],*(__half2*)&a[j].x,dac[i][j]);
                dac[i][j]=fdot2(ww[i][1],*(__half2*)&a[j].y,dac[i][j]);
                dac[i][j]=fdot2(ww[i][2],*(__half2*)&a[j].z,dac[i][j]);
                dac[i][j]=fdot2(ww[i][3],*(__half2*)&a[j].w,dac[i][j]);
              } else {
                __half2 ac=__float2half2_rn(0.f);
                ac=__hfma2(ww[i][0],*(__half2*)&a[j].x,ac);
                ac=__hfma2(ww[i][1],*(__half2*)&a[j].y,ac);
                ac=__hfma2(ww[i][2],*(__half2*)&a[j].z,ac);
                ac=__hfma2(ww[i][3],*(__half2*)&a[j].w,ac);
                dac[i][j]+=__low2float(ac)+__high2float(ac);
              }
            }
            aq += MW;
          }
          #pragma unroll
          for (int i=0;i<NP;i++) for (int j=0;j<MP;j++) {
            facc[i][j] += dac[i][j] * sDW[t*NT+nloc0+NQ*i] * sDA[t*MW+mloc0+MQ*j];
          }
          wq += NT;
        }
      }
      else if constexpr (FMT==F_Q40D8) {
        for (int t=0;t<KC/32;t++) {                    /* 32 k = exactly one scale block */
          int4 w[NP], a[MP]; int xw[NP][4];
          #pragma unroll
          for (int i=0;i<NP;i++) { w[i]=wq[i*NQ];
            xw[i][0]=w[i].x^0x88888888; xw[i][1]=w[i].y^0x88888888;
            xw[i][2]=w[i].z^0x88888888; xw[i][3]=w[i].w^0x88888888; }
          #pragma unroll
          for (int j=0;j<MP;j++) a[j]=aq[j*MQ];
          #pragma unroll
          for (int i=0;i<NP;i++) for (int j=0;j<MP;j++) {
            int s = dot8(xw[i][0],a[j].x, dot8(xw[i][1],a[j].y, dot8(xw[i][2],a[j].z, dot8(xw[i][3],a[j].w,0))));
            facc[i][j] += (float)s * sDW[t*NT+nloc0+NQ*i] * sDA[t*MW+mloc0+MQ*j];
          }
          wq += NT; aq += MW;
        }
      }
      else if constexpr (FMT==F_IQ4 || FMT==F_Q40S4) {
        const int T0=*(const int*)(KVD+0), T1=*(const int*)(KVD+4);
        const int T2=*(const int*)(KVD+8), T3=*(const int*)(KVD+12);
        for (int t=0;t<KC/32;t++) {                    /* 32 k = one scale block */
          int4 w[NP]; int e[NP][8];
          #pragma unroll
          for (int i=0;i<NP;i++) { w[i]=wq[i*NQ];
            #pragma unroll
            for (int d=0;d<4;d++){
              int q=(&w[i].x)[d];
              if constexpr (FMT==F_IQ4) {
                e[i][2*d]  = lut16(q & 0x0F0F0F0F, T0,T1,T2,T3);
                e[i][2*d+1]= lut16((q>>4) & 0x0F0F0F0F, T0,T1,T2,T3);
              } else {
                e[i][2*d]  = q & 0x0F0F0F0F;
                e[i][2*d+1]= (q>>4) & 0x0F0F0F0F;
              }
            }
          }
          int4 a0[MP], a1[MP]; int av[MP][8];
          #pragma unroll
          for (int j=0;j<MP;j++) { a0[j]=aq[j*MQ]; a1[j]=aq[MW+j*MQ];
            av[j][0]=a0[j].x; av[j][1]=a0[j].y; av[j][2]=a0[j].z; av[j][3]=a0[j].w;
            av[j][4]=a1[j].x; av[j][5]=a1[j].y; av[j][6]=a1[j].z; av[j][7]=a1[j].w; }
          #pragma unroll
          for (int j=0;j<MP;j++) {
            int sa=0;
            if constexpr (FMT==F_Q40S4) {             /* 8*sum(a) correction for the nibble bias */
              #pragma unroll
              for (int d=0;d<8;d++) sa += sdot4(0x01010101, av[j][d], 0);
            }
            #pragma unroll
            for (int i=0;i<NP;i++) {
              int s = sdot4(e[i][0],av[j][0], sdot4(e[i][1],av[j][1], sdot4(e[i][2],av[j][2], sdot4(e[i][3],av[j][3],
                      sdot4(e[i][4],av[j][4], sdot4(e[i][5],av[j][5], sdot4(e[i][6],av[j][6], sdot4(e[i][7],av[j][7],0))))))));
              if constexpr (FMT==F_Q40S4) s -= 8*sa;
              facc[i][j] += (float)s * sDW[t*NT+nloc0+NQ*i] * sDA[t*MW+mloc0+MQ*j];
            }
          }
          wq += NT; aq += 2*MW;
        }
      }
      else if constexpr (FMT==F_Q8S4) {
        for (int t=0;t<KC/32;t++) {                    /* 2 x 16 k per scale block */
          int s2[NP][MP]; 
          #pragma unroll
          for (int i=0;i<NP;i++) for (int j=0;j<MP;j++) s2[i][j]=0;
          #pragma unroll
          for (int st=0;st<2;st++) {
            int4 w[NP], a[MP];
            #pragma unroll
            for (int i=0;i<NP;i++) w[i]=wq[i*NQ];
            #pragma unroll
            for (int j=0;j<MP;j++) a[j]=aq[j*MQ];
            #pragma unroll
            for (int i=0;i<NP;i++) for (int j=0;j<MP;j++) {
              int q = sdot4(w[i].x,a[j].x, sdot4(w[i].y,a[j].y, sdot4(w[i].z,a[j].z, sdot4(w[i].w,a[j].w, s2[i][j]))));
              s2[i][j] = q;
            }
            wq += NT; aq += MW;
          }
          #pragma unroll
          for (int i=0;i<NP;i++) for (int j=0;j<MP;j++)
            facc[i][j] += (float)s2[i][j] * sDW[t*NT+nloc0+NQ*i] * sDA[t*MW+mloc0+MQ*j];
        }
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int i=0;i<NP;i++) for (int j=0;j<MP;j++)
    C[(size_t)(by*MW + mloc0 + MQ*j)*N + bx*NT + nloc0 + NQ*i] = facc[i][j];
}

/* ================================================================= host harness */
static unsigned rngs = 12345u;
static float frand(){ rngs = rngs*1664525u + 1013904223u; return ((float)((rngs>>9)&0xFFFFFF)/8388608.f - 1.f); }

/* [kstep*rows + r] -> [((kstep/4)*rows + r)*4 + kstep%4]: one 16-byte LDS/global read = 4 ksteps */
static void group4(Packed& P, int rows){
  std::vector<unsigned> o(P.W.size());
  for (int s=0;s<P.ks;s++) for (int r=0;r<rows;r++)
    o[(size_t)((s/4)*rows + r)*4 + (s%4)] = P.W[(size_t)s*rows + r];
  P.W.swap(o);
}
static inline unsigned g4(const Packed& P, int N, int s, int r){ return P.W[(size_t)((s/4)*N + r)*4 + (s%4)]; }

/* decode the PACKED BYTES back to double: the reference is built from what the kernel reads */
static void decW(int fmt, const Packed& P, int N, int K, std::vector<double>& out){
  out.assign((size_t)N*K, 0.0);
  for (int n=0;n<N;n++) for (int k=0;k<K;k++){
    int b=k/32, kk=k%32; double d = P.D[(size_t)b*N+n], v=0;
    if (fmt==F_F16||fmt==F_F16PK){ unsigned w=g4(P,N,k/2,n); unsigned h=(k&1)?(w>>16):(w&0xFFFF);
      __half hh; unsigned short us=(unsigned short)h; memcpy(&hh,&us,2); v=__half2float(hh); }
    else if (fmt==F_Q8S4){ unsigned w=g4(P,N,k/4,n); signed char c=(signed char)((w>>(8*(k%4)))&0xFF); v=d*c; }
    else { unsigned w=g4(P,N,k/8,n); int code=(int)((w>>(4*winv(fmt)[kk%8]))&0xF);
      if (fmt==F_IQ4) v=(double)d*KV_IQ4NL[code]; else v=(double)d*(code-8); }
    out[(size_t)n*K+k]=v;
  }
}
static void decA(int fmt, const Packed& P, int M, int K, std::vector<double>& out){
  out.assign((size_t)M*K, 0.0);
  for (int m=0;m<M;m++) for (int k=0;k<K;k++){
    int b=k/32, d0=(k%32)/8, kk=k%32; double d=P.D[(size_t)b*M+m], v=0;
    if (fmt==F_F16||fmt==F_F16PK||fmt==F_EXPPK||fmt==F_EXPDOT){
      unsigned w=g4(P,M,k/2,m); unsigned h=(k&1)?(w>>16):(w&0xFFFF);
      __half hh; unsigned short us=(unsigned short)h; memcpy(&hh,&us,2); v=__half2float(hh); }
    else if (fmt==F_Q40D8){ unsigned w=g4(P,M,k/8,m); int nib=(int)((w>>(4*PINV[kk%8]))&0xF); v=d*(double)((nib^8)-8); }
    else { unsigned w=g4(P,M,k/4,m); signed char c=(signed char)((w>>(8*(k%4)))&0xFF); v=d*c; }
    (void)d0;
    out[(size_t)m*K+k]=v;
  }
}
static double relerr(const std::vector<float>& c, const std::vector<double>& r, int M, int N){
  double mx=0, den=0; for (size_t i=0;i<r.size();i++) den=std::max(den,fabs(r[i]));
  for (size_t i=0;i<r.size();i++) mx=std::max(mx,fabs((double)c[i]-r[i]));
  return mx/(den>0?den:1);
}

/* ---------------- launchers: one per (format, tile) ---------------- */
typedef void (*LAUNCH)(const void*,const float*,const void*,const float*,float*,int,int,int,int,int,int);
static int g_nth;   /* threads per block */
#define DEFL(F,NPP,MPP) \
  static void LF_##F##_##NPP##_##MPP(const void*W,const float*DW,const void*A,const float*DA,float*C,\
      int M,int N,int K,int reps,int KC,int nsh){ \
    dim3 g(N/(WAVES*NQ*NPP), M/(MQ*MPP)); \
    kgemm<F,NPP,MPP><<<g,THREADS,nsh>>>((const int4*)W,DW,(const int4*)A,DA,C,M,N,K,reps,KC); }
DEFL(F_F16,4,8) DEFL(F_F16,4,4) DEFL(F_F16,2,4)
DEFL(F_F16PK,4,8) DEFL(F_F16PK,4,4)
DEFL(F_EXPPK,4,8) DEFL(F_EXPPK,4,4) DEFL(F_EXPPK,2,4)
DEFL(F_EXPDOT,4,8) DEFL(F_EXPDOT,4,4)
DEFL(F_Q40D8,4,8) DEFL(F_Q40D8,4,4) DEFL(F_Q40D8,2,4)
DEFL(F_IQ4,4,8) DEFL(F_IQ4,4,4) DEFL(F_IQ4,2,4)
DEFL(F_Q40S4,4,8) DEFL(F_Q40S4,4,4)
DEFL(F_Q8S4,4,8) DEFL(F_Q8S4,4,4) DEFL(F_Q8S4,2,4)
struct Variant { int fmt,NP,MP; LAUNCH fn; const void* kern; };
#define ENT(F,NPP,MPP) { F, NPP, MPP, LF_##F##_##NPP##_##MPP, (const void*)&kgemm<F,NPP,MPP> }
static Variant VAR[] = {
  ENT(F_F16,4,8), ENT(F_F16,4,4), ENT(F_F16,2,4),
  ENT(F_F16PK,4,8), ENT(F_F16PK,4,4),
  ENT(F_EXPPK,4,8), ENT(F_EXPPK,4,4), ENT(F_EXPPK,2,4),
  ENT(F_EXPDOT,4,8), ENT(F_EXPDOT,4,4),
  ENT(F_Q40D8,4,8), ENT(F_Q40D8,4,4), ENT(F_Q40D8,2,4),
  ENT(F_IQ4,4,8), ENT(F_IQ4,4,4), ENT(F_IQ4,2,4),
  ENT(F_Q40S4,4,8), ENT(F_Q40S4,4,4),
  ENT(F_Q8S4,4,8), ENT(F_Q8S4,4,4), ENT(F_Q8S4,2,4),
};
static const int NVAR = sizeof(VAR)/sizeof(VAR[0]);
static int nshmem(int fmt,int NP,int MP,int KC){
  int NT=WAVES*NQ*NP, MW=MQ*MP;
  int WK4=(fmt==F_F16||fmt==F_F16PK)?8:(fmt==F_Q8S4?16:32);
  int AK4=(fmt==F_F16||fmt==F_F16PK||fmt==F_EXPPK||fmt==F_EXPDOT)?8:(fmt==F_Q40D8?32:16);
  int n = (KC/WK4)*NT*16 + (KC/AK4)*MW*16;
  if (!(fmt==F_F16||fmt==F_F16PK)) n += (KC/32)*NT*4 + (KC/32)*MW*4;
  return n;
}
static int pickKC(int fmt,int K){
  int kc = (fmt==F_F16||fmt==F_F16PK||fmt==F_EXPPK||fmt==F_EXPDOT) ? 128 : 256;
  while (K % kc) kc /= 2;
  return kc;
}

/* ---------------- analytic instruction budget (validated against the ISA dump) ---------------- */
/* instructions retired per lane per 32-k block */
static double instr_per_block(int fmt,int NP,int MP){
  int AK4=(fmt==F_F16||fmt==F_F16PK||fmt==F_EXPPK||fmt==F_EXPDOT)?8:(fmt==F_Q40D8?32:16);
  int WA = 32/AK4;                       /* A int4 reads per block */
  double i = NP + WA*MP;                  /* LDS reads */
  switch (fmt) {
    case F_F16:  i += 16.0*NP*MP; break;                       /* 16 fdot2 per (i,j) */
    case F_F16PK:i += 16.0*NP*MP + 3.0*NP*MP; break;           /* + promote (hadd2,cvt,add) */
    case F_EXPPK:i += 3.0*NP + 16.0*NP*MP + 2.0*NP*MP; break;  /* 3/ins per half2 expansion, + promote */
    case F_EXPDOT:i += 3.0*NP + 16.0*NP*MP; break;
    case F_Q40D8:i += 4.0*NP + 4.0*NP*MP + 3.0*NP*MP; break;   /* xor, dot8, (cvt+mul+fma) */
    case F_IQ4:  i += 14.0*NP + 8.0*NP*MP + 3.0*NP*MP; break;
    case F_Q40S4:i += 3.0*NP + 8.0*MP + 8.0*NP*MP + 3.0*NP*MP; break;
    case F_Q8S4: i += 2.0*(NP + MP) + 8.0*NP*MP + 3.0*NP*MP; break;
  }
  return i;
}
/* ================================================================= driver */
static float time_launch(const Variant& v, void* W,float* DW,void* A,float* DA,float* C,
                         int M,int N,int K,int reps,int nl, int* regs, int* spill){
  int KC = pickKC(v.fmt,K), nsh = nshmem(v.fmt,v.NP,v.MP,KC);
  v.fn(W,DW,A,DA,C,M,N,K,reps,KC,nsh);
  if (hipGetLastError()!=hipSuccess){ printf("LAUNCH FAIL %s\n", FN[v.fmt]); exit(1); }
  hipDeviceSynchronize();
  if (regs){ hipFuncAttributes a; hipFuncGetAttributes(&a, v.kern); *regs=a.numRegs; *spill=(int)a.localSizeBytes; }
  hipEvent_t e0,e1; hipEventCreate(&e0); hipEventCreate(&e1);
  hipEventRecord(e0);
  for (int r=0;r<nl;r++) v.fn(W,DW,A,DA,C,M,N,K,reps,KC,nsh);
  hipEventRecord(e1); hipEventSynchronize(e1);
  float ms=0; hipEventElapsedTime(&ms,e0,e1);
  return ms/nl;
}
static void* devalloc(size_t n){ void* p=0; if (hipMalloc(&p,n)!=hipSuccess||!p){ printf("OOM %zu\n",n); exit(1);} return p; }

static void do_check(int Mfixed,int N,int K){
  printf("# numeric check: N=%d K=%d M=%s (reference: double matmul of the DECODED packed bytes)\n",
         N,K, Mfixed? "fixed":"2 m-blocks per variant");
  std::vector<float> w((size_t)N*K), a((size_t)512*K);
  for (size_t i=0;i<w.size();i++) w[i]=frand();
  for (size_t i=0;i<a.size();i++) a[i]=frand();
  printf("%-26s %-7s %11s %9s  %s\n","variant","tile","max relerr","tol","verdict");
  int bad=0;
  for (int v=0; v<NVAR; v++){
    Variant& V = VAR[v];
    const int NT = WAVES*NQ*V.NP, MW = MQ*V.MP;
    int Mx = Mfixed? Mfixed : MW*2;
    if ((N%NT)||(Mx%MW)) { printf("%-26s %dx%-2d   skipped (geometry)\n",FN[V.fmt],V.NP,V.MP); continue; }
    Packed PW = packW(V.fmt, w.data(), N, K); group4(PW, N);
    Packed PA = packA(V.fmt, a.data(), Mx, K); group4(PA, Mx);
    void *dW=devalloc(PW.W.size()*4), *dA=devalloc(PA.W.size()*4);
    void *dDW=devalloc(PW.D.size()*4), *dDA=devalloc(PA.D.size()*4);
    void *dC=devalloc((size_t)Mx*N*4);
    hipMemcpy(dW,PW.W.data(),PW.W.size()*4,hipMemcpyHostToDevice);
    hipMemcpy(dA,PA.W.data(),PA.W.size()*4,hipMemcpyHostToDevice);
    hipMemcpy(dDW,PW.D.data(),PW.D.size()*4,hipMemcpyHostToDevice);
    hipMemcpy(dDA,PA.D.data(),PA.D.size()*4,hipMemcpyHostToDevice);
    int KC=pickKC(V.fmt,K), nsh=nshmem(V.fmt,V.NP,V.MP,KC);
    V.fn(dW,(const float*)dDW,dA,(const float*)dDA,(float*)dC,Mx,N,K,1,KC,nsh);
    hipError_t e=hipDeviceSynchronize();
    if (e!=hipSuccess){ printf("%-26s %dx%-2d   LAUNCH ERROR %s\n",FN[V.fmt],V.NP,V.MP,hipGetErrorString(e)); }
    else {
      std::vector<float> Cc((size_t)Mx*N);
      hipMemcpy(Cc.data(),dC,(size_t)Mx*N*4,hipMemcpyDeviceToHost);
      std::vector<double> Wd, Ad; decW(V.fmt,PW,N,K,Wd); decA(V.fmt,PA,Mx,K,Ad);
      std::vector<double> ref((size_t)Mx*N,0.0);
      for (int m=0;m<Mx;m++) for (int n=0;n<N;n++){ double s=0;
        const double* x=&Ad[(size_t)m*K]; const double* y=&Wd[(size_t)n*K];
        for (int k=0;k<K;k++) s += x[k]*y[k];
        ref[(size_t)m*N+n]=s; }
      double err = relerr(Cc,ref,Mx,N);
      double tol = (V.fmt==F_F16PK||V.fmt==F_EXPPK)?5e-3:2e-5;
      printf("%-26s %dx%-2d  %10.2e %9.0e  %s   C[0,0]=%.4f ref=%.4f  C[0,1]=%.4f ref=%.4f\n",
             FN[V.fmt],V.NP,V.MP,err,tol, err<=tol?"ok":"FAIL",
             Cc[0],ref[0],Cc[1],ref[1]);
      if (err>tol) bad++;
    }
    hipFree(dW); hipFree(dA); hipFree(dDW); hipFree(dDA); hipFree(dC);
  }
  printf("# %s\n", bad? "SOME VARIANTS FAILED":"all variants match the reference");
}

/* ================================================================= bench */

/* packer<->decoder self-check: values decoded from the packed BYTES vs what the quantizer intended.
   Host only, no GPU: isolates byte-layout bugs from kernel bugs. */
static void do_selfcheck(){
  const int N=4, M=4, K=64;
  std::vector<float> w((size_t)N*K), a((size_t)M*K);
  for (size_t i=0;i<w.size();i++) w[i]=frand()*3.f;
  for (size_t i=0;i<a.size();i++) a[i]=frand()*3.f;
  printf("# packer<->decoder self-check  N=%d M=%d K=%d\n",N,M,K);
  for (int f=0;f<F_NFMT;f++){
    Packed PW=packW(f,w.data(),N,K); group4(PW,N);
    Packed PA=packA(f,a.data(),M,K); group4(PA,M);
    std::vector<double> Wd,Ad; decW(f,PW,N,K,Wd); decA(f,PA,M,K,Ad);
    int code[32]; double ew=0,ea=0;
    for (int n=0;n<N;n++) for (int b=0;b<K/32;b++){
      const float* x=w.data()+(size_t)n*K+b*32;
      float d = (f==F_F16||f==F_F16PK)?1.f:blockquant(f,x,code);
      for (int i=0;i<32;i++){ double want;
        if (f==F_F16||f==F_F16PK) want=frnd(x[i]);
        else if (f==F_Q8S4) want=(double)d*code[i];
        else if (f==F_IQ4)  want=(double)d*KV_IQ4NL[code[i]];
        else                want=(double)d*(code[i]-8);
        ew=std::max(ew,fabs(Wd[(size_t)n*K+b*32+i]-want)); }
    }
    for (int m=0;m<M;m++) for (int b=0;b<K/32;b++){
      const float* x=a.data()+(size_t)m*K+b*32;
      int qf = (f==F_Q40D8)?F_Q40D8:((f==F_F16||f==F_F16PK||f==F_EXPPK||f==F_EXPDOT)?F_F16:F_Q8S4);
      float d = (qf==F_F16)?1.f:blockquant(qf,x,code);
      for (int i=0;i<32;i++){ double want;
        if (qf==F_F16) want=frnd(x[i]);
        else want=(double)d*code[i];
        ea=std::max(ea,fabs(Ad[(size_t)m*K+b*32+i]-want)); }
    }
    printf("%-26s W err %.3e   A err %.3e\n",FN[f],ew,ea);
  }
}
static void do_bench(int Mlo, int Mhi, int N, int K){
  printf("# MoE expert GEMM: K=%d N=%d, M=%d..%d. weights LDS-resident; reps re-runs the K loop over the\n",K,N,Mlo,Mhi);
  printf("#   resident tile, so a least-squares fit over reps separates the streaming cost (intercept)\n");
  printf("#   from the steady-state MAC rate (slope).  instr/w = analytic budget per weight per rep.\n");
  printf("# RES %-22s tile M    tmac_s_slope tmac_s_MxNxK  gbs_stream  instr/w  MAC/instr  regs spill blocks\n");
  std::vector<float> w((size_t)N*K);
  for (size_t i=0;i<w.size();i++) w[i]=frand();
  int lastfmt=-1; Packed PW; void *dW=0,*dDW=0;
  for (int v=0; v<NVAR; v++){
    Variant& V = VAR[v];
    const int NT = WAVES*NQ*V.NP, MW = MQ*V.MP;
    if (N%NT) continue;
    if (V.fmt!=lastfmt){ if (dW){hipFree(dW);hipFree(dDW);}
      PW = packW(V.fmt, w.data(), N, K); group4(PW,N); lastfmt=V.fmt;
      dW=devalloc(PW.W.size()*4); dDW=devalloc(PW.D.size()*4);
      hipMemcpy(dW,PW.W.data(),PW.W.size()*4,hipMemcpyHostToDevice);
      hipMemcpy(dDW,PW.D.data(),PW.D.size()*4,hipMemcpyHostToDevice); }
    for (int M=Mlo; M<=Mhi; M*=2){
      if (M<MW || M%MW) continue;
      std::vector<float> a((size_t)M*K);
      for (size_t i=0;i<a.size();i++) a[i]=frand();
      Packed PA = packA(V.fmt, a.data(), M, K); group4(PA,M);
      void* dA=devalloc(PA.W.size()*4); void* dDA=devalloc(PA.D.size()*4);
      void* dC=devalloc((size_t)M*N*4);
      hipMemcpy(dA,PA.W.data(),PA.W.size()*4,hipMemcpyHostToDevice);
      hipMemcpy(dDA,PA.D.data(),PA.D.size()*4,hipMemcpyHostToDevice);
      int regs=0, spill=0;
      double mac=(double)M*N*K;                       /* per rep pass */
      int nl = (int)ceil(1.2e9/mac); if (nl<1) nl=1; if (nl>400) nl=400;
      const int RP[4] = {1,2,4,8};
      double t[4], best[4];
      for (int q=0;q<4;q++) best[q]=1e9;
      for (int round=0;round<2;round++)
        for (int q=0;q<4;q++){
          float ms = time_launch(V,(void*)dW,(float*)dDW,(void*)dA,(float*)dDA,(float*)dC,
                                 M,N,K,RP[q],nl,(round==0&&q==0)?&regs:0,(round==0&&q==0)?&spill:0);
              if (ms<best[q]) best[q]=ms;
        }
      for (int q=0;q<4;q++) t[q]=best[q]*1e-3;
      double xm=0,ym=0; for (int q=0;q<4;q++){ xm+=RP[q]; ym+=t[q]; } xm/=4; ym/=4;
      double num=0,den=0; for (int q=0;q<4;q++){ num+=(RP[q]-xm)*(t[q]-ym); den+=(RP[q]-xm)*(RP[q]-xm); }
      double slope=num/den, inter=ym-slope*xm;
      double rate_loop = mac/slope/1e12;
      double rate1 = mac/(t[0])/1e12;
      double wbytes = (double)PW.W.size()*4 + (double)PW.D.size()*4 + (double)PA.W.size()*4 + (double)PA.D.size()*4;
      double gbs = wbytes/t[0]/1e9;
      int KC=pickKC(V.fmt,K);
      double ipb = instr_per_block(V.fmt,V.NP,V.MP);
      double iw = ipb/(32.0*V.NP);
      double mpi = 32.0*V.NP*V.MP/ipb;   /* MACs per instruction */
      double gx = (double)(N/NT)*(M/MW);
      /* independent wall-clock check of one reps=4 launch batch */
      double wc;
      { auto t0=std::chrono::steady_clock::now();
        for (int r=0;r<nl;r++) V.fn((void*)dW,(float*)dDW,(void*)dA,(float*)dDA,(float*)dC,M,N,K,4,KC,nshmem(V.fmt,V.NP,V.MP,KC));
        hipDeviceSynchronize();
        auto t1=std::chrono::steady_clock::now();
        wc = std::chrono::duration<double>(t1-t0).count()/nl; }
      printf("RES %-22s %dx%-2d %-4d %9.3f %11.3f %11.1f %8.3f %7.2f %5d %5d %6.0f  t=[%.4f %.4f %.4f %.4f]ms wc4=%.4f\n",
             FN[V.fmt],V.NP,V.MP,M,rate_loop,rate1,gbs,iw,mpi,regs,spill,gx,
             t[0]*1e3,t[1]*1e3,t[2]*1e3,t[3]*1e3,wc*1e3);
      fflush(stdout);
      hipFree(dA); hipFree(dDA); hipFree(dC);
    }
  }
  if (dW){hipFree(dW);hipFree(dDW);}
}
int main(int argc,char** argv){
  hipDeviceProp_t pr; hipGetDeviceProperties(&pr,0);
  printf("# device %s  multiProcessorCount=%d  maxclock=%d MHz\n",pr.name,pr.multiProcessorCount,pr.clockRate/1000);
  const char* mode = argc>1? argv[1] : "check";
  if (!strcmp(mode,"selfcheck"))   do_selfcheck();
  else if (!strcmp(mode,"check"))  do_check(0, 64, 256);
  else if (!strcmp(mode,"checkwide")) do_check(0, 512, 2304);
  else if (!strcmp(mode,"checkfull")) do_check(128, 2304, 2304);
  else if (!strcmp(mode,"bench"))  do_bench(argc>2?atoi(argv[2]):32, argc>3?atoi(argv[3]):256,
                                            argc>4?atoi(argv[4]):2304, argc>5?atoi(argv[5]):2304);
  else { printf("usage: %s check|checkwide|checkfull|bench [Mlo] [Mhi]\n",argv[0]); return 1; }
  return 0;
}
