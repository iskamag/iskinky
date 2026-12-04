// Prefill attention throughput probe: the k_attn_b_paged / k_attn_b_paged16 tile at real prefill
// shapes, next to the VALU ceilings of its two instruction kinds (v_fma, v_dot2_f32_f16) on this card.
// No model file; one build per row width (fp16, -DKV8).
//
//   cd hip/gemmtest && hipcc -O3 --offload-arch=gfx1030 -I ../../src -I ../../hip -o pattnbench pattnbench.hip && ./pattnbench
//
// Attention numbers are useful FLOPs (keys actually attended: causal, window-clipped), so a tile that
// stages keys it then masks out is charged for what it delivers, not for what it executes. The pool is
// evicted from the Infinity Cache before every timed launch; results are the median of the timed runs.
#include "kernels.hip"
#include "hip_paged.hip"
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>

static void * dev_alloc(size_t n) { void * p = nullptr; if (hipMalloc(&p, n)) { printf("hipMalloc(%zu) failed\n", n); exit(1); } return p; }
static hipFunction_t fn(const void * sym) { hipFunction_t f = nullptr; if (hipGetFuncBySymbol(&f, sym)) { printf("symbol lookup failed\n"); exit(1); } return f; }

// median launch time in ms; `flush` (if given) is written before every launch, outside the timing
static float timed(hipFunction_t f, uint gx, uint gy, uint bx, void ** args, int reps, void * flush, size_t flush_bytes) {
    hipEvent_t s, e; (void) hipEventCreate(&s); (void) hipEventCreate(&e);
    std::vector<float> ms(reps);
    for (int i = -2; i < reps; i++) {
        if (flush) (void) hipMemset(flush, 0x3c, flush_bytes);
        (void) hipEventRecord(s);
        (void) hipModuleLaunchKernel(f, gx, gy, 1, bx, 1, 1, 0, nullptr, args, nullptr);
        (void) hipEventRecord(e);
        (void) hipEventSynchronize(e);
        float m; (void) hipEventElapsedTime(&m, s, e);
        if (i >= 0) ms[i] = m;
    }
    std::sort(ms.begin(), ms.end());
    return ms[reps / 2];
}

// ---- VALU ceilings: independent chains per lane, no memory, no barriers ------------------------------

__global__ void __launch_bounds__(256, 1) probe_fma(float * out, int iters, float a, float b) {
    float c[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) c[k] = threadIdx.x * 1e-7f + k;
    for (int i = 0; i < iters; i++) {
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            #pragma unroll
            for (int k = 0; k < 8; k++) c[k] = fmaf(a, b, c[k]);
            #pragma unroll
            for (int k = 0; k < 8; k++) c[k] = fmaf(b, a, c[k]);
        }
    }
    float s = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) s += c[k];
    if (s == 12345.678f) out[0] = s;
}

__global__ void __launch_bounds__(256, 1) probe_dot2(float * out, int iters, float a, float b) {
    const v2h x = mk_v2h(a, b), y = mk_v2h(b, a);
    float c[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) c[k] = threadIdx.x * 1e-7f + k;
    for (int i = 0; i < iters; i++) {
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            #pragma unroll
            for (int k = 0; k < 8; k++) c[k] = at_fdot2(x, y, c[k]);
            #pragma unroll
            for (int k = 0; k < 8; k++) c[k] = at_fdot2(y, x, c[k]);
        }
    }
    float s = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) s += c[k];
    if (s == 12345.678f) out[0] = s;
}

// one lane-iteration of the tile in registers: 384 dot2 over 6 chains (the score pass), then 24 rescale
// FMA and 32 keys x 24 FMA (the value pass) whose multipliers come from the scores; 6 exp per block
__global__ void __launch_bounds__(256, 1) probe_mix(float * out, int iters, float a, float b, float p) {
    const v2h x = mk_v2h(a, b), y = mk_v2h(b, a);
    float s[6], o[24];
    #pragma unroll
    for (int k = 0; k < 6; k++) s[k] = threadIdx.x * 1e-7f + k;
    #pragma unroll
    for (int k = 0; k < 24; k++) o[k] = 0.f;
    for (int i = 0; i < iters; i++) {
        #pragma unroll
        for (int du = 0; du < 16; du++) {
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                s[0] = at_fdot2(x, y, s[0]); s[1] = at_fdot2(x, y, s[1]); s[2] = at_fdot2(y, x, s[2]);
                s[3] = at_fdot2(y, x, s[3]); s[4] = at_fdot2(x, y, s[4]); s[5] = at_fdot2(y, x, s[5]);
            }
        }
        float pr[6];
        #pragma unroll
        for (int k = 0; k < 6; k++) pr[k] = expf(s[k] * p);
        #pragma unroll
        for (int k = 0; k < 24; k++) o[k] *= pr[0];
        #pragma unroll
        for (int key = 0; key < 32; key++) {
            #pragma unroll
            for (int k = 0; k < 24; k++) o[k] = fmaf(pr[key % 6], s[k % 6], o[k]);
        }
    }
    float t = 0.f;
    #pragma unroll
    for (int k = 0; k < 6; k++) t += s[k];
    #pragma unroll
    for (int k = 0; k < 24; k++) t += o[k];
    if (t == 12345.678f) out[0] = t;
}

// LDS read rate for the tile's two patterns, issued exactly as the tile issues them. The base depends
// on the loop counter so the reads cannot be hoisted out of it. K/V stage: 16 words per wave that both
// half-waves share (the address depends on the key pair only); q rows / probabilities: 2 words per wave
// (one per row group). The rate is wave-instructions per clock per CU at the nominal clock.
template <int PATTERN>
__global__ void __launch_bounds__(256, 1) probe_lds(float * out, int iters) {
    __shared__ int4 buf[1024];
    for (uint i = threadIdx.x; i < 1024; i += 256) { const uint h = i * 2654435761u; buf[i] = make_int4(h, h ^ 0x55u, h ^ 0x0fu, h ^ 0xf0u); }
    __syncthreads();
    const uint kp = threadIdx.x & 15, rg = threadIdx.x >> 4;
    int4 acc = make_int4(0, 0, 0, 0);
    for (int i = 0; i < iters; i++) {
        #pragma unroll 8
        for (uint u = 0; u < 8; u++) {
            const uint base = ((uint) i * 128u + u * 64u) & 1023u;          // 8 units of 64 words, sliding with i
            int4 v;
            if constexpr (PATTERN == 0) v = buf[base + (kp ^ (u & 7))];              // 16 distinct words, both half-waves equal (K, V)
            else if constexpr (PATTERN == 1) v = buf[base + rg * 16u];               // 2 distinct words (q rows, probabilities)
            else v = buf[base + kp + (threadIdx.x >> 5) * 16u];                      // 32 distinct words
            acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
        }
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x12345678) out[0] = 1.f;
}

// ---- paged K/V pool with plausible rows -------------------------------------------------------------------

__global__ void init_pool(kv_t * pool, uint * pt, uint n_pages) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t n = (size_t) n_pages * 2 * NKV * 32 * HD;
    if (i >= n) return;
    if (i < n_pages) pt[i] = (uint) i;
    uint h = (uint) (i * 2654435761ull) ^ (uint) (i >> 32);
    h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
#ifdef KV8
    // code bytes in [-3, 3]; the scale code lives in the low bits of the first eight bytes (kv_vscale)
    pool[i] = (kv_t) ((int) (h % 7u) - 3);
#else
    pool[i] = (kv_t) (h16) (((int) (h % 15u) - 7) * 0.05f);
#endif
}

// WHT-KV4 page blocks (src/hip_kv4.hip): [pid][which][g] -> 2048 B of nibbles (32 rows x 16 words) + 32 fp32 scales
__global__ void init_pool_kv4(uchar * pool, uint * pt, uint n_pages) {
    const size_t words_per_block = KV4_BLK_BYTES / 4, n_blocks = (size_t) n_pages * 2 * NKV;
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_blocks * words_per_block) return;
    if (i < n_pages) pt[i] = (uint) i;
    uint h = (uint) (i * 2654435761ull) ^ (uint) (i >> 32);
    h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
    const size_t w = i % words_per_block;
    uint v;
    if (w < KV4_BLK_WORDS_B / 4) {       // four nibble codes in 4..11: |x| <= 3.5 before the row scale
        v = (h % 8u + 4u) | (((h >> 4) % 8u + 4u) << 4) | ((((h >> 8) % 8u + 4u) | (((h >> 12) % 8u + 4u) << 4)) << 8);
    } else {
        const float f = 0.25f + 0.5f * ((float) (h % 1000u) / 1000.f);
        v = __float_as_uint(f);
    }
    ((uint *) pool)[i] = v;
}

struct Shape { uint T, p0, window; const char * name; };

static double useful_flops(uint T, uint p0, uint window) {
    double keys = 0;
    for (uint t = 0; t < T; t++) {
        double k = p0 + t + 1;
        if (window) k = std::min(k, (double) window);
        keys += k;
    }
    return keys * NH * HD * 4.0;
}

static int attention(int reps, bool kv4) {
    const uint max_pages = 2052;                       // a 64K context plus slack
    const Shape shapes[] = {
        {256, 0, 0, "full T=256 p0=0"},
        {256, 3840, 0, "full T=256 p0=3.8K"},
        {256, 16128, 0, "full T=256 p0=16K"},
        {256, 65280, 0, "full T=256 p0=64K"},
        {256, 65280, 1024, "swa  T=256 p0=64K"},
        {32, 65204, 0, "full T=32  p0=64K"},
    };
    const size_t pool_elems = (size_t) max_pages * 2 * NKV * 32 * HD;
    const size_t pool_bytes = kv4 ? (size_t) max_pages * 2 * NKV * KV4_BLK_BYTES : pool_elems * sizeof(kv_t);
    void * pool = dev_alloc(pool_bytes);
    void * PTd = dev_alloc(max_pages * 4);
    void * PBd = dev_alloc(EXT * NREL * 4);
    void * bargs = dev_alloc(sizeof(PagedBAttnArgs));
    void * flush = dev_alloc(256u << 20);
    {
        std::vector<float> PB(EXT * NREL);
        for (auto & v : PB) v = 0.3f * ((float) (rand() % 2000) / 1000.f - 1.f);
        (void) hipMemcpy(PBd, PB.data(), PB.size() * 4, hipMemcpyHostToDevice);
        const uint threads = 256;
        const size_t total = kv4 ? (size_t) max_pages * 2 * NKV * (KV4_BLK_BYTES / 4) : pool_elems;
        hipFunction_t init = fn(kv4 ? (const void *) init_pool_kv4 : (const void *) init_pool);
        uint n_pages_arg = max_pages;
        void * ipa[3] = {&pool, &PTd, &n_pages_arg};
        (void) hipModuleLaunchKernel(init, (total + threads - 1) / threads, 1, 1, threads, 1, 1, 0, nullptr, ipa, nullptr);
        (void) hipDeviceSynchronize();
    }
    const size_t NH2 = NH * HD, qp_floats = 256 * NH2, rp_floats = 256 * NH * NREL;
    const size_t a_floats = qp_floats + rp_floats + NH + NH2 + 256 * NH2;
    void * Ad = dev_alloc(a_floats * 4);
    {
        std::vector<float> A(a_floats, 0.f);
        for (size_t i = 0; i < qp_floats; i++) A[i] = 0.3f * ((float) (rand() % 2000) / 1000.f - 1.f);   // prepared q rows are fp32
        (void) hipMemcpy(Ad, A.data(), A.size() * 4, hipMemcpyHostToDevice);
    }
#ifdef KV8
    const char * rows = "KV8";
#else
    const char * rows = "fp16";
#endif
    printf("%s prefill attention (%s, page pool), %d reps, L2 evicted before each launch\n",
           kv4 ? "KV4" : rows, kv4 ? "k_attn_b_kv4*" : "k_attn_b_paged*", reps);
    printf("  %-26s %-4s %10s %9s %7s\n", "shape", "QT", "ms", "TFLOPS", "blocks");
    for (const Shape & sh : shapes) {
        if (kv4 && sh.window) continue;                 // sliding-window slots are never KV4
        const uint T = sh.T;
        AttnBArgs ba{};
        ba.T = T; ba.p0 = sh.p0; ba.window = sh.window;
        ba.qp_off = 0; ba.rp_off = (uint) qp_floats; ba.sink_off = (uint) (qp_floats + rp_floats);
        ba.gate_off = ba.sink_off + NH; ba.out_off = ba.gate_off + NH2;
        PagedBAttnArgs bpa{}; bpa.a = ba; bpa.n_pages = max_pages; bpa.slot = 0; bpa.pt_wrap = 0; bpa.min_kpos = 0;
        (void) hipMemcpy(bargs, &bpa, sizeof bpa, hipMemcpyHostToDevice);
        void * zero = nullptr;
        void * pba[9] = {&zero, &PBd, &Ad, &pool, &zero, &bargs, &zero, &zero, &PTd};
        const double fl = useful_flops(T, sh.p0, sh.window);
        for (int qt : {8, 16}) {
            if (qt == 16 && T % 16) continue;
            const uint tiles = (T + qt - 1) / qt, bx = qt == 16 ? 256u : 128u;
            hipFunction_t f = fn((const void *) (kv4 ? (qt == 16 ? k_attn_b_kv4_16 : k_attn_b_kv4)
                                                         : (qt == 16 ? k_attn_b_paged16 : k_attn_b_paged)));
            const float ms = timed(f, tiles, NKV, bx, pba, reps, flush, 256u << 20);
            printf("  %-26s QT%-2d %10.3f %9.2f %7u\n", sh.name, qt, ms, fl / (ms * 1e-3) / 1e12, tiles * NKV);
        }
    }
    hipFree(pool); hipFree(PTd); hipFree(PBd); hipFree(bargs); hipFree(flush); hipFree(Ad);
    return 0;
}

static int probes() {
    hipDeviceProp_t prop; (void) hipGetDeviceProperties(&prop, 0);
    printf("VALU ceilings on %s: %d CUs, engine clock %.0f MHz (nominal)\n", prop.gcnArchName, prop.multiProcessorCount, prop.clockRate / 1000.0);
    float * out = (float *) dev_alloc(4);
    int iters = 1000, iters_mix = 200;
    float a = 0.5f, b = 0.25f, p = 0.01f;
    void * af[4] = {&out, &iters, &a, &b};
    void * am[5] = {&out, &iters_mix, &a, &b, &p};
    const uint blocks = 2 * prop.multiProcessorCount;
    const double lanes = blocks * 256.0;
    // per lane-iteration of the tile: 384 dot2 + 792 fma, 6 exp (the exp are not counted as MACs)
    const double mix_instr = 384 + 24 + 32 * 24, mix_flop = 384 * 4.0 + (24 + 32 * 24) * 2.0;
    struct Probe { const char * name; const void * sym; int iters; double instr; void ** args; double flop_per_instr; } ps[] = {
        {"v_fma", (const void *) probe_fma, iters, 256.0, af, 2.0},
        {"v_dot2_f32_f16", (const void *) probe_dot2, iters, 256.0, af, 4.0},
        {"tile mix (384 dot2, 792 fma)", (const void *) probe_mix, iters_mix, mix_instr, am, mix_flop / mix_instr},
    };
    for (const auto & r : ps) {
        const float ms = timed(fn(r.sym), blocks, 1, 256, r.args, 5, nullptr, 0);
        const double ninstr = lanes * r.iters * r.instr;
        printf("  %-28s %8.3f ms  %7.2f Ginstr/s  %6.2f TFLOPS\n", r.name, ms, ninstr / (ms * 1e-3) / 1e9,
               ninstr * r.flop_per_instr / (ms * 1e-3) / 1e12);
    }
    // ds_read_b128 wave-instructions per CU per clock (2 blocks per CU, 16 waves); the clock is nominal
    const char * names[3] = {"LDS b128, 16 distinct words/half-wave (K, V stage)", "LDS b128, broadcast per row group (q rows)", "LDS b128, 32 distinct words per wave"};
    for (int pat = 0; pat < 3; pat++) {
        const float ms = timed(fn((const void *) (pat == 0 ? probe_lds<0> : pat == 1 ? probe_lds<1> : probe_lds<2>)), blocks, 1, 256, af, 5, nullptr, 0);
        const double ninstr = lanes * iters * 8;
        printf("  %-52s %7.2f G lane-instr/s = %4.2f wave-instr/clk/CU\n", names[pat], ninstr / (ms * 1e-3) / 1e9,
               ninstr / 32.0 / (ms * 1e-3) / 1e9 / prop.multiProcessorCount / (prop.clockRate / 1e6));
    }
    hipFree(out);
    return 0;
}

int main(int argc, char ** argv) {
    probes();
    attention(argc > 1 ? atoi(argv[1]) : 5, false);
    attention(argc > 1 ? atoi(argv[1]) : 5, true);
    return 0;
}
