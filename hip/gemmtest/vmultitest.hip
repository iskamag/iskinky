// Isolated check of the multi-span verify attention (`k_attn_verify_gqa_multi`, `k_attn_verify_kv4_gqa_multi`)
// against the per-span `k_attn_paged_b` / `k_attn_paged_kv4_b` reference the strict path uses, with a
// timing loop at the engine's verify geometry. No model file.
//
//   cd hip/gemmtest && hipcc -O3 --offload-arch=gfx1030 -I ../../src -I ../../hip -o vmulti vmultitest.hip && ./vmulti [--time]
#include "kernels.hip"
#include "hip_paged.hip"
#include <vector>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <chrono>

static uint rng = 0x12345678u;
static uint rnd() { rng = rng * 1664525u + 1013904223u; rng ^= rng >> 13; return rng; }
static float frnd() { return (float) (rnd() % 2000) / 1000.0f - 1.0f; }

static void * dev_alloc(size_t n) { void * p = nullptr; if (hipMalloc(&p, n)) { printf("hipMalloc(%zu) failed\n", n); exit(1); } hipMemset(p, 0, n); return p; }
static hipFunction_t fn(const void * sym) { hipFunction_t f = nullptr; if (hipGetFuncBySymbol(&f, sym)) { printf("symbol lookup failed\n"); exit(1); } return f; }

struct Case { uint pos0, ntok, kps, pt_wrap, is_kv4, n_spans; const char * what; };

static bool run_case(const Case & c) {
    const uint n_pages = 64, slot = 0, slice0 = 0;
    const uint max_slices = c.n_spans * c.ntok;
    const uint tstride = 262144;
    const uint q_off = 0, r_off = q_off + NH * HD, sink_off = r_off + NH * NREL;
    const uint gate_off = sink_off + 64, out_off = gate_off + NH * HD, part_off = out_off + NH * HD;
    const uint qclip_w = 0;
    const uint relclip_w = qclip_w + NH * HD * 4;
    const uint relbias_w = relclip_w + NH * NREL * 4;
    const size_t pb_bytes = relbias_w + EXT * NREL * 4;
    std::vector<float> pb(pb_bytes / 4);
    for (auto & v : pb) v = frnd() * 0.5f;
    void * PBd = dev_alloc(pb_bytes);
    hipMemcpy(PBd, pb.data(), pb_bytes, hipMemcpyHostToDevice);

    std::vector<float> A_in((size_t) max_slices * tstride, 0.0f);
    for (uint s = 0; s < 1; s++) {            // every span gets the same per-token inputs (identical spans)
        float * At = A_in.data() + (size_t) s * tstride;
        for (uint i = 0; i < NH * HD; i++) At[q_off + i] = frnd() * 0.5f;
        for (uint i = 0; i < NH * NREL; i++) At[r_off + i] = frnd() * 0.5f;
        for (uint i = 0; i < NH; i++) At[sink_off + i] = frnd() * 0.5f;
        for (uint i = 0; i < NH * HD; i++) At[gate_off + i] = frnd();
    }
    for (uint s = 1; s < max_slices; s++) memcpy(A_in.data() + (size_t) s * tstride, A_in.data(), tstride * 4);
    void * A_ref = dev_alloc(A_in.size() * 4);
    void * A_new = dev_alloc(A_in.size() * 4);
    void * CTRd = dev_alloc(4096 * 4);
    void * CSd = dev_alloc(256 * 4);

    const size_t pool_elems = (size_t) n_pages * 2 * NKV * 32 * HD;
    std::vector<kv_t> pool(pool_elems);
    for (size_t i = 0; i < pool_elems; i++) {
#ifdef KV8
        pool[i] = (kv_t) (int) (rnd() % 121u) - 60;
#else
        pool[i] = (kv_t) (frnd() * 0.25f);
#endif
    }
    std::vector<uint> pt(n_pages, 0);
    for (uint i = 0; i < n_pages; i++) pt[i] = (i * 7u + 3u) % n_pages;
    void * PTd = dev_alloc(n_pages * 4);
    hipMemcpy(PTd, pt.data(), n_pages * 4, hipMemcpyHostToDevice);

    AttnArgs base{};
    base.q_off = q_off; base.r_off = r_off; base.sink_off = sink_off; base.part_off = part_off;
    base.qclip_w = qclip_w; base.relclip_w = relclip_w; base.relbias_w = relbias_w;
    base.gate_off = gate_off; base.out_off = out_off; base.istr = HD; base.noown = 1;
    base.kdyn_off = -1; base.vdyn_off = -1;

    // Reference: one k_attn_paged[_kv4]_b per span at the verify split geometry (same kps for every token).
    hipMemcpy(A_ref, A_in.data(), A_in.size() * 4, hipMemcpyHostToDevice);
    hipMemset(CTRd, 0, 4096 * 4);
    const uint nkeys_u = c.pos0 + c.ntok;
    const uint nsplit = (nkeys_u + c.kps - 1) / c.kps;
    {
        void * KVp = dev_alloc(pool_elems * sizeof(kv_t));
        hipMemcpy(KVp, pool.data(), pool_elems * sizeof(kv_t), hipMemcpyHostToDevice);
        for (uint sp = 0; sp < 1; sp++) {
            PagedAttnBArgs ba{};
            ba.pa.a = base; ba.pa.n_pages = n_pages; ba.pa.slot = slot; ba.pa.pt_wrap = c.pt_wrap;
            ba.ntok = c.ntok; ba.tstride = tstride; ba.cs_stride = 0; ba.pt_base = 0; ba.pt_stride = n_pages;
            for (uint b = 0; b < c.ntok; b++) {
                uint pos = c.pos0 + b;
                uint fp = 0;
                uint nk = pos + 1 - fp;                   // per token (the span-wide count only for the last one)
                ba.tok[b] = AttnTok{pos, nk, fp, c.kps, (nk + c.kps - 1) / c.kps, 0, 1.0f + 0.1f * logf(max(1.0f, float(pos + 1) / 128.0f)), (1u << 8), 0, b};
            }
            void * ba_d = dev_alloc(sizeof ba);
            hipMemcpy(ba_d, &ba, sizeof ba, hipMemcpyHostToDevice);
            void * A_s = (float *) A_ref + (size_t) (slice0 + sp * c.ntok) * tstride;
            void * izero = nullptr;
            void * ra[10] = {&izero, &PBd, &A_s, &KVp, &CSd, &ba_d, &izero, &CTRd, &PTd, &PTd};
            hipError_t e = hipModuleLaunchKernel(fn((const void *) (c.is_kv4 ? k_attn_paged_kv4_b : k_attn_paged_b)), nsplit, NKV, c.ntok, 128, 1, 1, 0, nullptr, ra, nullptr);
            if (e != hipSuccess) { printf("ref launch failed: %s\n", hipGetErrorString(e)); return false; }
        }
        hipFree(KVp);
    }

    // Candidate: one k_attn_verify[_kv4]_gqa_multi over all spans.
    hipMemcpy(A_new, A_in.data(), A_in.size() * 4, hipMemcpyHostToDevice);
    hipMemset(CTRd, 0, 4096 * 4);
    {
        void * KVp = dev_alloc(pool_elems * sizeof(kv_t));
        hipMemcpy(KVp, pool.data(), pool_elems * sizeof(kv_t), hipMemcpyHostToDevice);
        VerifyAttnMultiArgs va{};
        va.a = base; va.a.ctr = 0; va.n_pages = n_pages; va.slot = slot; va.pt_wrap = c.pt_wrap; va.n_spans = c.n_spans;
        va.tstride = tstride; va.pt_base = 0; va.pt_stride = n_pages; va.is_kv4 = c.is_kv4;
        uint max_ntok = 0;
        for (uint sp = 0; sp < c.n_spans; sp++) {
            va.seq[sp] = 0; va.pos0[sp] = c.pos0; va.ntok[sp] = c.ntok; va.slice0[sp] = slice0 + sp * c.ntok;
            max_ntok = std::max(max_ntok, c.ntok);
            for (uint b = 0; b < c.ntok; b++) {
                va.first_pos[va.slice0[sp] + b] = 0;
                va.tau[va.slice0[sp] + b] = 1.0f + 0.1f * logf(max(1.0f, float(c.pos0 + b + 1) / 128.0f));
            }
            va.first_pos_u[sp] = 0; va.nkeys_u[sp] = nkeys_u; va.kps[sp] = c.kps; va.nsplit[sp] = nsplit;
        }
        void * va_d = dev_alloc(sizeof va);
        hipMemcpy(va_d, &va, sizeof va, hipMemcpyHostToDevice);
        void * izero = nullptr;
        void * ra[10] = {&izero, &PBd, &A_new, &KVp, &CSd, &va_d, &izero, &CTRd, &PTd, &izero};
        hipError_t e = hipModuleLaunchKernel(fn((const void *) (c.is_kv4 ? k_attn_verify_kv4_gqa_multi : k_attn_verify_gqa_multi)), nsplit, NKV, c.n_spans, max_ntok * 32, 1, 1, 0, nullptr, ra, nullptr);
        if (e != hipSuccess) { printf("candidate launch failed: %s\n", hipGetErrorString(e)); return false; }
        if (nsplit > 1) {   // the host's follow-up split merge (`k_attn_verify_combine_multi`)
            void * rc[10] = {&izero, &PBd, &A_new, &izero, &izero, &va_d};
            hipModuleLaunchKernel(fn((const void *) k_attn_verify_combine_multi), NH, c.ntok, c.n_spans, 32, 1, 1, 0, nullptr, rc, nullptr);
        }
        hipFree(KVp);
    }
    hipError_t sync = hipDeviceSynchronize();
    if (sync != hipSuccess) { printf("  %-58s SYNC ERROR %s\n", c.what, hipGetErrorString(sync)); return false; }

    std::vector<float> ref(A_in.size()), got(A_in.size());
    hipMemcpy(ref.data(), A_ref, A_in.size() * 4, hipMemcpyDeviceToHost);
    hipMemcpy(got.data(), A_new, A_in.size() * 4, hipMemcpyDeviceToHost);
    double worst = 0; uint worst_at = 0;
    for (uint s = 0; s < c.ntok; s++) {   // the reference covers span 0; later spans of the candidate are checked by the engine suites
        const float * r = ref.data() + (size_t) s * tstride + out_off;
        const float * g = got.data() + (size_t) s * tstride + out_off;
        double sw = 0;
        for (uint i = 0; i < NH * HD; i++) { double d = fabs(r[i] - g[i]); if (d > sw) sw = d; if (d > worst) { worst = d; worst_at = s * NH * HD + i; } }
        if (sw > 1e-6) printf("slice %u: max|diff|=%.3e\n", s, sw);
    }
    uint ctr_after = 0;
    hipMemcpy(&ctr_after, (char *) CTRd + 64 * 4, 4, hipMemcpyDeviceToHost);  // decode-path counter [1*64+0], untouched
    double span_diff = 0;
    for (uint sp = 1; sp < c.n_spans; sp++) for (uint b = 0; b < c.ntok; b++) {
        const float * g0 = got.data() + (size_t) b * tstride + out_off;
        const float * g1 = got.data() + (size_t) (sp * c.ntok + b) * tstride + out_off;
        uint nd = 0; double md = 0; uint at = 0;
        for (uint i = 0; i < NH * HD; i++) { double d = fabs(g0[i] - g1[i]); if (d > 1e-6) nd++; if (d > md) { md = d; at = i; } }
        span_diff = std::max(span_diff, md);
        if (nd) printf("  span %u tok %u vs span 0: %u elems differ, max %.3e at H=%u d=%u (g0=%.5f g1=%.5f)\n", sp, b, nd, md, at / HD, at % HD, g0[at], g1[at]);
    }
    if (span_diff > 0) printf("  (identical spans differ by %.3e)\n", span_diff);
    // the last token of each span shares the candidate's split structure exactly; earlier tokens differ
    // only by the reference's per-token split count (reassociated merge)
    const bool ok = worst < 3e-5 && ctr_after == 0 && span_diff == 0;
    printf("  %-58s %s (max|diff|=%.3e at %u, ctr[64]=%u)\n", c.what, ok ? "ok" : "DIFF", worst, worst_at, ctr_after);
    hipFree(PBd); hipFree(A_ref); hipFree(A_new); hipFree(CTRd); hipFree(CSd); hipFree(PTd);
    return ok;
}

static void time_case(const Case & c, uint iters) {
    // Timing at the engine's geometry: nsplit x NKV x n_spans blocks, ntok*32 threads, fp16/kv8 pool.
    const uint n_pages = 64, tstride = 262144;
    const uint q_off = 0, r_off = q_off + NH * HD, sink_off = r_off + NH * NREL;
    const uint gate_off = sink_off + 64, out_off = gate_off + NH * HD, part_off = out_off + NH * HD;
    const uint qclip_w = 0, relclip_w = qclip_w + NH * HD * 4, relbias_w = relclip_w + NH * NREL * 4;
    const size_t pb_bytes = relbias_w + EXT * NREL * 4;
    std::vector<float> pb(pb_bytes / 4, 0.1f);
    void * PBd = dev_alloc(pb_bytes); hipMemcpy(PBd, pb.data(), pb_bytes, hipMemcpyHostToDevice);
    std::vector<float> A_in((size_t) c.n_spans * c.ntok * tstride, 0.1f);
    void * Ad = dev_alloc(A_in.size() * 4); hipMemcpy(Ad, A_in.data(), A_in.size() * 4, hipMemcpyHostToDevice);
    void * CTRd = dev_alloc(4096 * 4);
    void * CSd = dev_alloc(256 * 4);
    const size_t pool_elems = (size_t) n_pages * 2 * NKV * 32 * HD;
    void * KVp = dev_alloc(pool_elems * sizeof(kv_t));
    std::vector<uint> pt(n_pages); for (uint i = 0; i < n_pages; i++) pt[i] = i;
    void * PTd = dev_alloc(n_pages * 4); hipMemcpy(PTd, pt.data(), n_pages * 4, hipMemcpyHostToDevice);
    AttnArgs base{}; base.q_off = q_off; base.r_off = r_off; base.sink_off = sink_off; base.part_off = part_off;
    base.qclip_w = qclip_w; base.relclip_w = relclip_w; base.relbias_w = relbias_w; base.gate_off = gate_off; base.out_off = out_off;
    base.istr = HD; base.noown = 1; base.kdyn_off = -1; base.vdyn_off = -1;
    VerifyAttnMultiArgs va{}; va.a = base; va.a.ctr = 0; va.n_pages = n_pages; va.slot = 0; va.pt_wrap = c.pt_wrap; va.n_spans = c.n_spans;
    va.tstride = tstride; va.pt_base = 0; va.pt_stride = n_pages; va.is_kv4 = c.is_kv4;
    const uint nkeys_u = c.pos0 + c.ntok, nsplit = (nkeys_u + c.kps - 1) / c.kps;
    for (uint sp = 0; sp < c.n_spans; sp++) {
        va.seq[sp] = 0; va.pos0[sp] = c.pos0; va.ntok[sp] = c.ntok; va.slice0[sp] = sp * c.ntok;
        for (uint b = 0; b < c.ntok; b++) { va.first_pos[va.slice0[sp] + b] = 0; va.tau[va.slice0[sp] + b] = 1.0f; }
        va.first_pos_u[sp] = 0; va.nkeys_u[sp] = nkeys_u; va.kps[sp] = c.kps; va.nsplit[sp] = nsplit;
    }
    void * va_d = dev_alloc(sizeof va); hipMemcpy(va_d, &va, sizeof va, hipMemcpyHostToDevice);
    void * izero = nullptr;
    void * ra[10] = {&izero, &PBd, &Ad, &KVp, &CSd, &va_d, &izero, &CTRd, &PTd, &izero};
    hipFunction_t f = fn((const void *) (c.is_kv4 ? k_attn_verify_kv4_gqa_multi : k_attn_verify_gqa_multi));
    hipStream_t st; hipStreamCreate(&st);
    for (uint i = 0; i < 5; i++) hipModuleLaunchKernel(f, nsplit, NKV, c.n_spans, c.ntok * 32, 1, 1, 0, st, ra, nullptr);
    hipStreamSynchronize(st);
    // interleave with a dependent chain so the launch latency shows (as in the engine: 54 back-to-back layers)
    auto t0 = std::chrono::steady_clock::now();
    for (uint i = 0; i < iters; i++) hipModuleLaunchKernel(f, nsplit, NKV, c.n_spans, c.ntok * 32, 1, 1, 0, st, ra, nullptr);
    hipStreamSynchronize(st);
    auto t1 = std::chrono::steady_clock::now();
    double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    printf("  T=%u spans=%u kv4=%u pos=%u kps=%u nsplit=%u blocks=%u thr=%u : %.1f us/dispatch (back-to-back)\n",
           c.ntok, c.n_spans, c.is_kv4, c.pos0, c.kps, nsplit, nsplit * NKV * c.n_spans, c.ntok * 32, us);
    hipStreamDestroy(st);
    hipFree(PBd); hipFree(Ad); hipFree(CTRd); hipFree(CSd); hipFree(KVp); hipFree(PTd); hipFree(va_d);
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    hipDeviceProp_t prop; hipGetDeviceProperties(&prop, 0);
    printf("device: %s (%d CUs)\n", prop.name, prop.multiProcessorCount);
    bool ok = true;
    printf("\nmulti-span verify attention vs per-span k_attn_paged[_kv4]_b (sum ntok <= SPEC_MAX_VERIFY)\n");
    ok &= run_case({300, 4, 64, 64, 0, 1, "kv8/fp16 pool, T=4, pos 300, kps 64, 5 splits"});
    fflush(stdout);
    ok &= run_case({300, 8, 32, 64, 0, 1, "kv8/fp16 pool, T=8, pos 300, kps 32, 10 splits"});
    fflush(stdout);
    ok &= run_case({300, 2, 64, 64, 0, 1, "kv8/fp16 pool, T=2 (64 threads), kps 64"});
    fflush(stdout);
    ok &= run_case({300, 5, 64, 64, 0, 1, "kv8/fp16 pool, T=5 (160 threads), kps 64"});
    fflush(stdout);
    ok &= run_case({300, 3, 64, 64, 0, 1, "kv8/fp16 pool, T=3 (96 threads), kps 64"});
    fflush(stdout);
    ok &= run_case({300, 6, 64, 64, 0, 1, "kv8/fp16 pool, T=6 (192 threads), kps 64"});
    fflush(stdout);
    ok &= run_case({300, 7, 64, 64, 0, 1, "kv8/fp16 pool, T=7 (224 threads), kps 64"});
    fflush(stdout);
    ok &= run_case({300, 2, 64, 64, 0, 3, "kv8/fp16 pool, 3 spans x T=2, kps 64"});
    fflush(stdout);
    ok &= run_case({300, 4, 64, 64, 0, 2, "kv8/fp16 pool, 2 spans x T=4, kps 64"});
    fflush(stdout);
    ok &= run_case({300, 2, 64, 64, 0, 4, "kv8/fp16 pool, 4 spans x T=2, kps 64"});
    fflush(stdout);
    ok &= run_case({1100, 4, 128, 33, 0, 2, "kv8/fp16 pool, SWA window, 2 spans x T=4, kps 128"});
    fflush(stdout);
    ok &= run_case({300, 4, 64, 0, 1, 1, "kv4 pool, T=4, pos 300 (full attn), 5 splits"});
    fflush(stdout);
    ok &= run_case({300, 4, 64, 0, 1, 2, "kv4 pool, 2 spans x T=4, 5 splits"});
    fflush(stdout);
    ok &= run_case({100, 6, 128, 0, 1, 1, "kv4 pool, T=6, pos 100 (full attn), 1 split"});
    printf("\n%s\n", ok ? "ALL ok" : "FAILURES");
    if (argc > 1 && strcmp(argv[1], "--time") == 0) {
        printf("\ntiming (fp16/kv8 pool, back-to-back launches):\n");
        for (uint kps : {32u, 64u, 128u}) for (uint nt : {2u, 4u, 8u}) time_case({300, nt, kps, 64, 0, 1}, 400);
    }
    printf("\nALL DONE\n");
    return ok ? 0 : 1;
}
