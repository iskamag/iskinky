// Isolated checks for the paged K/V foundation (src/hip_paged.hip, docs/paged-kv.md). No model file,
// tiny buffers, one kernel per test:
//
//   cd hip/gemmtest && hipcc -O3 --offload-arch=gfx1030 -I ../../erisinky/src -I ../../erisinky/hip -o paged pagedtest.hip
//   ./paged            (in the container: -I /w/erisinky/src -I /w/erisinky/hip)
//
// Covered: page addressing (slot-major, page/offset), k_attn_paged_d against k_attn_d bit for bit at
// nkeys around page and window boundaries, split counts 1..8, sliding-window and full-attention tables,
// the K/V row the owns branch writes, dense->paged->dense round trip (k_page_ingest, k_kvcopy_paged),
// page copy (COW) and the conv-state snapshot/restore used by --loop-cd.
#include "kernels.hip"
#include "hip_paged.hip"
#include <vector>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <array>
#include <string>

// One stream feeds every fixture, and a few of the KV8 tolerance checks are marginal on other data:
// a case that builds a `Fixture` saves `rng` first and restores it after, so it cannot shift the
// cases that follow.
static uint rng = 0x12345678u;
static uint rnd() { rng = rng * 1664525u + 1013904223u; return rng >> 7; }
static float frnd() { return (float) (rnd() % 2000) / 1000.0f - 1.0f; }

static void * dev_alloc(size_t n) { void * p = nullptr; if (hipMalloc(&p, n)) { printf("hipMalloc(%zu) failed\n", n); exit(1); } hipMemset(p, 0, n); return p; }
static hipFunction_t fn(const void * sym) { hipFunction_t f = nullptr; if (hipGetFuncBySymbol(&f, sym)) { printf("symbol lookup failed\n"); exit(1); } return f; }

// the engine's split geometry (Engine::split_kps / nsplit)
static uint split_kps(uint nk) { const uint a = (nk + 255) / 256, b = (nk + 8191) / 8192; return 32 * std::max(a, b); }
static uint nsplit_of(uint nk) { return (nk + split_kps(nk) - 1) / split_kps(nk); }

static bool report(const char * what, bool ok) {
    printf("  %-58s %s\n", what, ok ? "ok" : "MISMATCH");
    return ok;
}

// the first and the worst element two outputs disagree on: what a MISMATCH needs to be diagnosed
static void diff_at(const std::vector<float> & a, const std::vector<float> & b) {
    const size_t n = std::min(a.size(), b.size());
    size_t first = SIZE_MAX, cnt = 0;
    float worst = 0.f, wa = 0.f, wb = 0.f;
    for (size_t i = 0; i < n; i++) if (a[i] != b[i]) {
        if (first == SIZE_MAX) first = i;
        cnt++;
        if (!(fabsf(a[i] - b[i]) <= worst)) { worst = fabsf(a[i] - b[i]); wa = a[i]; wb = b[i]; }
    }
    if (cnt == 0 && a.size() == b.size()) return;
    printf("      [diff] %zu / %zu differ; first at %zu: %.9g vs %.9g; worst |d| %.3g (%.9g vs %.9g)\n",
           cnt, n, first, first < n ? a[first] : 0.f, first < n ? b[first] : 0.f, worst, wa, wb);
}

// ------------------------------------------------------------------------------------------------
// attention: the same fixture drives k_attn_d (dense ring) and k_attn_paged_d (page table)
struct AttnCase { uint pos, nkeys, cap; int pt_wrap; bool dyn; const char * what; };

struct Fixture {
    AttnCase c;
    uint first_pos, kps, nsplit, n_pages;
    std::vector<float> A0, PB;
    std::vector<kv_t> dense, paged;
    std::vector<uint> pt;
    std::vector<float> cs0;
    size_t q_off, k_off, v_off, r_off, sink_off, kdyn_off, part_off, gate_off, out_off;
    size_t a_floats;
    uint qclip_w, relclip_w, relbias_w;
    size_t dense_elems, pool_elems;
    AttnArgs a;
    PagedAttnArgs pa;

    Fixture(const AttnCase & cc) : c(cc) {
        first_pos = c.pos + 1 - c.nkeys;
        kps = split_kps(c.nkeys);
        nsplit = nsplit_of(c.nkeys);
        // one page id per logical page + slack, so a full-attention table never aliases two pages
        n_pages = std::max(40u, c.pos / 32 + 12);
        const size_t NH2 = NH * HD;
        q_off = 0; k_off = q_off + NH2; v_off = k_off + NKV * HD; r_off = v_off + NKV * HD;
        sink_off = r_off + NH * NREL; kdyn_off = sink_off + NH;
        part_off = kdyn_off + (c.dyn ? 32 : 0); gate_off = part_off + (size_t) NH * nsplit * (HD + 2); out_off = gate_off + NH2;
        a_floats = out_off + NH2;
        A0.assign(a_floats, 0.0f);
        for (size_t i = 0; i < NH2; i++) { A0[q_off + i] = frnd(); A0[gate_off + i] = frnd(); }
        for (size_t i = 0; i < NKV * HD; i++) { A0[k_off + i] = frnd(); A0[v_off + i] = frnd(); }
        for (size_t i = 0; i < NH * NREL; i++) A0[r_off + i] = frnd();
        for (size_t i = 0; i < NH; i++) A0[sink_off + i] = frnd();
        if (c.dyn) for (int i = 0; i < 32; i++) A0[kdyn_off + i] = frnd();
        // the engine's *_w offsets are bytes into the parameter buffer
        qclip_w = 0; relclip_w = (uint) (NH2 * 4); relbias_w = (uint) ((NH2 + NH * NREL) * 4);
        PB.assign(relbias_w + EXT * NREL, 0.0f);
        for (size_t i = 0; i < (size_t) NH2; i++) { PB[i] = 0.5f + 0.5f * fabs(frnd()); PB[NH2 + i] = 0.5f + 0.5f * fabs(frnd()); }
        for (size_t i = 0; i < (size_t) EXT * NREL; i++) PB[NH2 + NH * NREL + i] = 0.3f * frnd();

        dense_elems = 2 * (size_t) NKV * c.cap * HD;
        dense.assign(dense_elems, (kv_t) 0);
        pool_elems = (size_t) n_pages * 2 * NKV * 32 * HD;
        paged.assign(pool_elems, (kv_t) 0);
        pt.assign(std::max(256u, c.pos / 32 + 2), 0xFFFFFFFFu);
        const uint first_page = first_pos / 32, last_page = c.pos / 32;
        for (uint page = first_page; page <= last_page; page++) pt[c.pt_wrap ? (page % c.pt_wrap) : page] = (page + 11) % n_pages;
        for (uint p = first_pos; p <= c.pos; p++) {
            const uint page = p / 32, off = p % 32, pid = (page + 11) % n_pages;
            const uint idx = p % c.cap;
            for (uint g = 0; g < NKV; g++) for (uint d = 0; d < HD; d++) {
                const kv_t k = (kv_t) (int) (rnd() % 255u) - 127, v = (kv_t) (int) (rnd() % 255u) - 127;
                dense[(size_t) g * c.cap * HD + (size_t) idx * HD + d] = k;
                dense[(size_t) NKV * c.cap * HD + (size_t) g * c.cap * HD + (size_t) idx * HD + d] = v;
                const size_t base = (((size_t) 0 * n_pages + pid) * 2 * NKV + 0 * NKV + g) * (32 * HD);
                paged[base + (size_t) off * HD + d] = k;
                const size_t basev = (((size_t) 0 * n_pages + pid) * 2 * NKV + 1 * NKV + g) * (32 * HD);
                paged[basev + (size_t) off * HD + d] = v;
            }
        }
        cs0.assign(2 * NKV * HD * 3, 0.0f);
        for (size_t i = 0; i < cs0.size(); i++) cs0[i] = frnd();

        a = AttnArgs{};
        a.pos = c.pos; a.nkeys = c.nkeys; a.first_pos = first_pos; a.ring = 1; a.cap = c.cap;
        a.k_base = 0; a.v_base = NKV * c.cap * HD; a.cs_off = 0;
        a.q_off = (uint) q_off; a.k_off = (uint) k_off; a.v_off = (uint) v_off; a.r_off = (uint) r_off; a.sink_off = (uint) sink_off;
        a.kdyn_off = c.dyn ? (int) kdyn_off : -1; a.vdyn_off = c.dyn ? (int) (kdyn_off + 16) : -1; a.part_off = (uint) part_off;
        a.kconv_w = 0; a.vconv_w = 0; a.qclip_w = qclip_w; a.relclip_w = relclip_w; a.relbias_w = relbias_w; a.tau = 1.0f;
        a.kps = kps; a.nsplit = nsplit; a.ctr = 0; a.gate_off = (uint) gate_off; a.out_off = (uint) out_off;
        a.gstr = c.cap * HD; a.istr = HD; a.idx0 = 0; a.lastbias = 0.0f; a.pad = 0;
        // the conv weights are read from PB+w (4 floats per channel); point them at the end of the bias table
        const size_t conv0 = PB.size();
        a.kconv_w = (uint) (conv0 * 4); a.vconv_w = (uint) ((conv0 + 4 * NKV * HD) * 4);
        PB.resize(conv0 + 8 * (size_t) (NKV * HD), 0.0f);
        for (size_t i = conv0; i < PB.size(); i++) PB[i] = frnd();

        pa = PagedAttnArgs{};
        pa.a = a; pa.a.ring = 0;
        pa.n_pages = n_pages; pa.slot = 0; pa.pt_wrap = c.pt_wrap ? (uint) c.pt_wrap : 0;
        pa.pad = 0;
    }
    static const uint INVALID_LOCAL = 0xFFFFFFFFu;
};

static bool test_attn(const AttnCase & c) {
    printf("%s (pos=%u nkeys=%u first=%u cap=%u split %u x %u)\n", c.what, c.pos, c.nkeys, c.pos + 1 - c.nkeys, c.cap,
           nsplit_of(c.nkeys), split_kps(c.nkeys));
    Fixture F(c);
    const size_t ab = F.A0.size() * 4, pbb = F.PB.size() * 4, kb = F.dense.size() * sizeof(kv_t), pb = F.paged.size() * sizeof(kv_t), csb = F.cs0.size() * 4;
    void * PBd = dev_alloc(pbb), * Ad = dev_alloc(ab), * KVd = dev_alloc(kb), * PGD = dev_alloc(pb), * CSd = dev_alloc(csb);
    void * PTd = dev_alloc(F.pt.size() * 4), * CTRd = dev_alloc(4096 * 4);
    void * a_dev = dev_alloc(sizeof(AttnArgs)), * pa_dev = dev_alloc(sizeof(PagedAttnArgs));
    hipMemcpy(PBd, F.PB.data(), pbb, hipMemcpyHostToDevice);
    hipMemcpy(PTd, F.pt.data(), F.pt.size() * 4, hipMemcpyHostToDevice);
    hipFunction_t fd = fn((const void *) k_attn_d), fp = fn((const void *) k_attn_paged_d);
    void * zero = nullptr;
    void * ad[8] = {&zero, &PBd, &Ad, &KVd, &CSd, &a_dev, &zero, &CTRd};
    void * ap[9] = {&zero, &PBd, &Ad, &PGD, &CSd, &pa_dev, &zero, &CTRd, &PTd};
    const uint g = F.nsplit, gy = NKV;

    hipMemcpy(Ad, F.A0.data(), ab, hipMemcpyHostToDevice);
    hipMemcpy(KVd, F.dense.data(), kb, hipMemcpyHostToDevice);
    hipMemcpy(CSd, F.cs0.data(), csb, hipMemcpyHostToDevice);
    hipMemcpy(a_dev, &F.a, sizeof(AttnArgs), hipMemcpyHostToDevice);
    hipMemset(CTRd, 0, 4096 * 4);
    hipModuleLaunchKernel(fd, g, gy, 1, 128, 1, 1, 0, nullptr, ad, nullptr);
    std::vector<float> A1(F.A0.size()), CS1(F.cs0.size());
    std::vector<kv_t> KV1(F.dense.size());
    hipMemcpy(A1.data(), Ad, ab, hipMemcpyDeviceToHost);
    hipMemcpy(CS1.data(), CSd, csb, hipMemcpyDeviceToHost);
    hipMemcpy(KV1.data(), KVd, kb, hipMemcpyDeviceToHost);

    hipMemcpy(Ad, F.A0.data(), ab, hipMemcpyHostToDevice);
    hipMemcpy(PGD, F.paged.data(), pb, hipMemcpyHostToDevice);
    hipMemcpy(CSd, F.cs0.data(), csb, hipMemcpyHostToDevice);
    hipMemcpy(pa_dev, &F.pa, sizeof(PagedAttnArgs), hipMemcpyHostToDevice);
    hipMemset(CTRd, 0, 4096 * 4);
    hipModuleLaunchKernel(fp, g, gy, 1, 128, 1, 1, 0, nullptr, ap, nullptr);
    if (hipDeviceSynchronize() || hipGetLastError()) { printf("  kernel error: %s\n", hipGetErrorString(hipGetLastError())); return false; }
    std::vector<float> A2(F.A0.size()), CS2(F.cs0.size());
    std::vector<kv_t> P1(F.paged.size());
    hipMemcpy(A2.data(), Ad, ab, hipMemcpyDeviceToHost);
    hipMemcpy(CS2.data(), CSd, csb, hipMemcpyDeviceToHost);
    hipMemcpy(P1.data(), PGD, pb, hipMemcpyDeviceToHost);

    bool ok = true;
    ok &= report("attention + split combine bit-identical to k_attn_d", memcmp(A1.data() + F.out_off, A2.data() + F.out_off, NH * HD * 4) == 0);
    ok &= report("split partials bit-identical", memcmp(A1.data() + F.part_off, A2.data() + F.part_off, (size_t) NH * F.nsplit * (HD + 2) * 4) == 0);
    ok &= report("conv state (K/V conv + dyn) bit-identical", memcmp(CS1.data(), CS2.data(), csb) == 0);
    // the current token's row the owns branch wrote must have the same bytes in both caches
    const uint page = c.pos / 32, off = c.pos % 32, pid = (page + 11) % F.n_pages, idx = c.pos % c.cap;
    bool row = true;
    for (uint g2 = 0; g2 < NKV; g2++) for (uint d = 0; d < HD; d++) {
        const kv_t dk = KV1[(size_t) g2 * c.cap * HD + (size_t) idx * HD + d];
        const kv_t dv = KV1[(size_t) NKV * c.cap * HD + (size_t) g2 * c.cap * HD + (size_t) idx * HD + d];
        const kv_t pk = P1[(((size_t) 0 * F.n_pages + pid) * 2 * NKV + g2) * (32 * HD) + (size_t) off * HD + d];
        const kv_t pv = P1[(((size_t) 0 * F.n_pages + pid) * 2 * NKV + NKV + g2) * (32 * HD) + (size_t) off * HD + d];
        if (dk != pk || dv != pv) row = false;
    }
    ok &= report("written K/V row byte-identical (page vs ring)", row);
    hipFree(PBd); hipFree(Ad); hipFree(KVd); hipFree(PGD); hipFree(CSd); hipFree(PTd); hipFree(CTRd); hipFree(a_dev); hipFree(pa_dev);
    return ok;
}

// ------------------------------------------------------------------------------------------------
// batched decode attention (phase 3b): k_attn_paged_b against k_attn_paged_d, per token. Two tokens
// share one pool and one table buffer at different stripes; token 1 asks for a shorter history, so it
// has fewer splits than the widest token and exercises the early-return and the per-token combine.
static bool test_attn_b(const AttnCase & c) {
    printf("batched decode attention (pos=%u nkeys=%u, 2 tokens)\n", c.pos, c.nkeys);
    Fixture F(c);
    const size_t ab = F.A0.size() * 4, pbb = F.PB.size() * 4, pb = F.paged.size() * sizeof(kv_t), csb = F.cs0.size() * 4;
    const uint ptn = (uint) F.pt.size();
    const uint nk1 = std::max(33u, c.nkeys / 3), fp1 = c.pos + 1 - nk1;
    const uint kps0 = split_kps(c.nkeys), ns0 = nsplit_of(c.nkeys), kps1 = split_kps(nk1), ns1 = nsplit_of(nk1);
    if (ns1 > ns0) { printf("  fixture needs a shorter second token\n"); return false; }

    void * PBd = dev_alloc(pbb), * KVd = dev_alloc(pb), * CSd = dev_alloc(csb * 2), * Ad = dev_alloc(ab * 2);
    void * PGD = dev_alloc(pb), * PTd = dev_alloc(ptn * 4 * 2), * CTRd = dev_alloc(4096 * 4), * ba_dev = dev_alloc(sizeof(PagedAttnBArgs));
    void * pa_dev = dev_alloc(sizeof(PagedAttnArgs));
    hipMemcpy(PBd, F.PB.data(), pbb, hipMemcpyHostToDevice);
    hipMemcpy(PGD, F.paged.data(), pb, hipMemcpyHostToDevice);
    hipMemcpy(PTd, F.pt.data(), ptn * 4, hipMemcpyHostToDevice);
    hipMemcpy((char *) PTd + ptn * 4, F.pt.data(), ptn * 4, hipMemcpyHostToDevice);
    hipFunction_t fd = fn((const void *) k_attn_paged_d), fb = fn((const void *) k_attn_paged_b);
    void * zero = nullptr;

    // ---- reference: one single-token dispatch per token
    std::vector<float> Aref[2], CSref[2];
    std::vector<kv_t> KVref;
    for (int t = 0; t < 2; t++) {
        PagedAttnArgs pa = F.pa;
        if (t == 1) { pa.a.nkeys = nk1; pa.a.first_pos = fp1; pa.a.kps = kps1; pa.a.nsplit = ns1; }
        hipMemcpy(Ad, F.A0.data(), ab, hipMemcpyHostToDevice);
        hipMemcpy(KVd, F.paged.data(), pb, hipMemcpyHostToDevice);
        hipMemcpy(CSd, F.cs0.data(), csb, hipMemcpyHostToDevice);
        hipMemcpy(pa_dev, &pa, sizeof(PagedAttnArgs), hipMemcpyHostToDevice);
        hipMemset(CTRd, 0, 4096 * 4);
        void * a8[9] = {&zero, &PBd, &Ad, &KVd, &CSd, &pa_dev, &zero, &CTRd, &PTd};
        hipModuleLaunchKernel(fd, t == 1 ? ns1 : ns0, NKV, 1, 128, 1, 1, 0, nullptr, a8, nullptr);
        if (hipDeviceSynchronize()) { printf("  single kernel error\n"); return false; }
        Aref[t].assign(F.A0.size(), 0.0f);
        CSref[t].assign(F.cs0.size(), 0.0f);
        KVref.assign(F.paged.size(), (kv_t) 0);
        hipMemcpy(Aref[t].data(), Ad, ab, hipMemcpyDeviceToHost);
        hipMemcpy(CSref[t].data(), CSd, csb, hipMemcpyDeviceToHost);
        hipMemcpy(KVref.data(), KVd, pb, hipMemcpyDeviceToHost);
    }

    // ---- batched: both tokens in one dispatch, two arena slices / conv-state slices / table stripes
    PagedAttnBArgs B{};
    B.pa = F.pa;
    B.ntok = 2; B.tstride = (uint) (ab / 4); B.cs_stride = (uint) (csb / 4); B.pt_base = 0; B.pt_stride = ptn;
    B.tok[0] = AttnTok{c.pos, c.nkeys, F.pa.a.first_pos, kps0, ns0, 0, 1.0f, 0, 0, 0};
    B.tok[1] = AttnTok{c.pos, nk1, fp1, kps1, ns1, 0, 1.0f, 0, 0, 1};
    for (int t = 0; t < 2; t++) {
        hipMemcpy((char *) Ad + t * ab, F.A0.data(), ab, hipMemcpyHostToDevice);
        hipMemcpy((char *) CSd + t * csb, F.cs0.data(), csb, hipMemcpyHostToDevice);
    }
    hipMemcpy(KVd, F.paged.data(), pb, hipMemcpyHostToDevice);
    hipMemcpy(ba_dev, &B, sizeof(B), hipMemcpyHostToDevice);
    hipMemset(CTRd, 0, 4096 * 4);
    void * a9[10] = {&zero, &PBd, &Ad, &KVd, &CSd, &ba_dev, &zero, &CTRd, &PTd, &PTd};
    hipModuleLaunchKernel(fb, ns0, NKV, 2, 128, 1, 1, 0, nullptr, a9, nullptr);
    if (hipDeviceSynchronize() || hipGetLastError()) { printf("  kernel error: %s\n", hipGetErrorString(hipGetLastError())); return false; }

    bool ok = true;
    for (int t = 0; t < 2; t++) {
        const uint sp = t == 0 ? ns0 : ns1;
        std::vector<float> A(F.A0.size());
        std::vector<float> CS(F.cs0.size());
        hipMemcpy(A.data(), (char *) Ad + t * ab, ab, hipMemcpyDeviceToHost);
        hipMemcpy(CS.data(), (char *) CSd + t * csb, csb, hipMemcpyDeviceToHost);
        ok &= report(t == 0 ? "token 0: attention + combine bit-identical" : "token 1 (fewer splits): attention + combine bit-identical",
                     memcmp(A.data() + F.out_off, Aref[t].data() + F.out_off, NH * HD * 4) == 0);
        ok &= report(t == 0 ? "token 0: split partials bit-identical" : "token 1: split partials bit-identical",
                     memcmp(A.data() + F.part_off, Aref[t].data() + F.part_off, (size_t) NH * sp * (HD + 2) * 4) == 0);
        ok &= report(t == 0 ? "token 0: conv state bit-identical" : "token 1: conv state bit-identical",
                     memcmp(CS.data(), CSref[t].data(), csb) == 0);
    }
    // the current token's row: both tokens write the same position, so it must match the single run
    {
        std::vector<kv_t> P(F.paged.size());
        hipMemcpy(P.data(), KVd, pb, hipMemcpyDeviceToHost);
        ok &= report("written K/V row byte-identical to k_attn_paged_d", P == KVref);
    }
    hipFree(PBd); hipFree(KVd); hipFree(CSd); hipFree(Ad); hipFree(PGD); hipFree(PTd); hipFree(CTRd); hipFree(ba_dev); hipFree(pa_dev);
    return ok;
}

// ------------------------------------------------------------------------------------------------
// batched decode attention over a listed page set: the listed batch kernel against the per-token
// listed instantiation with the same list and split geometry, for fp16/KV8 rows and for WHT-KV4
// pages. Two tokens read two different lists at different offsets of one pool buffer, so `sel_off`
// and the packed `slice` are both exercised; token 1 asks for a shorter history and has fewer splits.
static bool test_attn_b_listed(const AttnCase & c, bool kv4) {
    printf("batched listed decode attention (%s, pos=%u, 2 tokens, 2 lists)\n", kv4 ? "WHT-KV4" : "fp16/kv8", c.pos);
    const uint rng_save = rng;
    Fixture F(c);
    rng = rng_save;                                  // this test's fixture must not shift the later ones'
    const size_t ab = F.A0.size() * 4, pbb = F.PB.size() * 4, csb = F.cs0.size() * 4;
    const uint ptn = (uint) F.pt.size();
    // page-aligned first key of each token: the list is the identity over that token's range
    const uint fp0 = ((c.pos + 1 - c.nkeys) / 32) * 32, fp1 = (c.pos * 3 / 4 / 32) * 32;
    const uint n0 = c.pos / 32 + 1 - fp0 / 32, n1 = c.pos / 32 + 1 - fp1 / 32;
    const uint nk0 = n0 * 32, nk1 = n1 * 32;
    const uint kps0 = split_kps(nk0), ns0 = nsplit_of(nk0), kps1 = split_kps(nk1), ns1 = nsplit_of(nk1);
    if (n1 > n0 || ns1 > ns0) { printf("  fixture does not fit\n"); return false; }
    const uint stride = n0 + 1;                      // token 1's list starts past token 0's
    std::vector<uint> lists((size_t) stride * 2, 0);
    for (uint i = 0; i < n0; i++) lists[i] = fp0 / 32 + i;
    for (uint i = 0; i < n1; i++) lists[stride + i] = fp1 / 32 + i;

    // the pool: the fixture's fp16 rows, or random packed WHT-KV4 blocks with sane in-row scales.
    // A local stream: the fill must not shift the shared `rng` any more than the fixture did.
    uint lrng = 0x9e3779b9u;
    auto lrand = [&lrng]() { lrng = lrng * 1664525u + 1013904223u; return lrng >> 7; };
    std::vector<uchar> pool0;
    if (kv4) {
        const size_t blocks = (size_t) F.n_pages * 2 * NKV;
        pool0.assign(blocks * KV4_BLK_BYTES, 0);
        for (size_t blk = 0; blk < blocks; blk++) {
            uchar * p = pool0.data() + blk * KV4_BLK_BYTES;
            for (uint i = 0; i < KV4_BLK_WORDS_B; i++) p[i] = (uchar) (lrand() & 0xFFu);
            float * sc = (float *) (p + KV4_BLK_WORDS_B);
            for (uint r = 0; r < 32; r++) sc[r] = 0.02f + 0.03f * fabsf((float) (lrand() % 2000) / 1000.0f - 1.0f);
        }
    } else {
        const uchar * p = reinterpret_cast<const uchar *>(F.paged.data());
        pool0.assign(p, p + F.paged.size() * sizeof(kv_t));
    }
    const size_t pb = pool0.size();

    void * PBd = dev_alloc(pbb), * KVd = dev_alloc(pb), * CSd = dev_alloc(csb * 2), * Ad = dev_alloc(ab * 2);
    void * PTd = dev_alloc(ptn * 4 * 2), * CTRd = dev_alloc(4096 * 4), * ba_dev = dev_alloc(sizeof(PagedAttnBArgs));
    void * pa_dev = dev_alloc(sizeof(PagedAttnArgs)), * SELd = dev_alloc(stride * 2 * 4), * sp_dev = dev_alloc(sizeof(SparseAttnArgs));
    hipMemcpy(PBd, F.PB.data(), pbb, hipMemcpyHostToDevice);
    hipMemcpy(PTd, F.pt.data(), ptn * 4, hipMemcpyHostToDevice);
    hipMemcpy((char *) PTd + ptn * 4, F.pt.data(), ptn * 4, hipMemcpyHostToDevice);
    hipMemcpy(SELd, lists.data(), lists.size() * 4, hipMemcpyHostToDevice);
    hipFunction_t fd = fn(kv4 ? (const void *) k_attn_paged_kv4_sparse_d : (const void *) k_attn_paged_sparse_d);
    hipFunction_t fb = fn(kv4 ? (const void *) k_attn_paged_kv4_listed_b : (const void *) k_attn_paged_listed_b);
    void * zero = nullptr;
    const uint nk[2] = {nk0, nk1}, fp[2] = {fp0, fp1}, kps[2] = {kps0, kps1}, ns[2] = {ns0, ns1}, nset[2] = {n0, n1};

    // ---- reference: one listed single-token dispatch per token, same list and geometry
    std::vector<float> Aref[2], CSref[2];
    std::vector<uchar> KVref;
    for (int t = 0; t < 2; t++) {
        SparseAttnArgs sa{};
        sa.pa = F.pa;
        sa.pa.a.nkeys = nk[t]; sa.pa.a.first_pos = fp[t]; sa.pa.a.kps = kps[t]; sa.pa.a.nsplit = ns[t];
        sa.n_sel = nset[t]; sa.pps = kps[t] / 32; sa.sel_off = (uint) t * stride; sa.pad0 = 0;
        hipMemcpy(Ad, F.A0.data(), ab, hipMemcpyHostToDevice);
        hipMemcpy(KVd, pool0.data(), pb, hipMemcpyHostToDevice);
        hipMemcpy(CSd, F.cs0.data(), csb, hipMemcpyHostToDevice);
        hipMemcpy(sp_dev, &sa, sizeof(sa), hipMemcpyHostToDevice);
        hipMemset(CTRd, 0, 4096 * 4);
        void * a9[10] = {&zero, &PBd, &Ad, &KVd, &CSd, &sp_dev, &zero, &CTRd, &PTd, &SELd};
        hipModuleLaunchKernel(fd, ns[t], NKV, 1, 128, 1, 1, 0, nullptr, a9, nullptr);
        if (hipDeviceSynchronize()) { printf("  reference kernel error\n"); return false; }
        Aref[t].assign(F.A0.size(), 0.0f);
        CSref[t].assign(F.cs0.size(), 0.0f);
        KVref.assign(pb, 0);
        hipMemcpy(Aref[t].data(), Ad, ab, hipMemcpyDeviceToHost);
        hipMemcpy(CSref[t].data(), CSd, csb, hipMemcpyDeviceToHost);
        hipMemcpy(KVref.data(), KVd, pb, hipMemcpyDeviceToHost);
    }

    // ---- batched: one listed dispatch, two packed readers, each at its own list offset
    PagedAttnBArgs B{};
    B.pa = F.pa;
    B.ntok = 2; B.tstride = (uint) (ab / 4); B.cs_stride = (uint) (csb / 4); B.pt_base = 0; B.pt_stride = ptn;
    for (int t = 0; t < 2; t++) {
        B.tok[t] = AttnTok{c.pos, nk[t], fp[t], kps[t], ns[t], 0, 1.0f, 0, (uint) t * stride, (uint) t};
        hipMemcpy((char *) Ad + t * ab, F.A0.data(), ab, hipMemcpyHostToDevice);
        hipMemcpy((char *) CSd + t * csb, F.cs0.data(), csb, hipMemcpyHostToDevice);
    }
    hipMemcpy(KVd, pool0.data(), pb, hipMemcpyHostToDevice);
    hipMemcpy(ba_dev, &B, sizeof(B), hipMemcpyHostToDevice);
    hipMemset(CTRd, 0, 4096 * 4);
    void * a10[11] = {&zero, &PBd, &Ad, &KVd, &CSd, &ba_dev, &zero, &CTRd, &PTd, &PTd, &SELd};
    hipModuleLaunchKernel(fb, ns0, NKV, 2, 128, 1, 1, 0, nullptr, a10, nullptr);
    if (hipDeviceSynchronize() || hipGetLastError()) { printf("  kernel error: %s\n", hipGetErrorString(hipGetLastError())); return false; }

    bool ok = true;
    for (int t = 0; t < 2; t++) {
        std::vector<float> A(F.A0.size());
        std::vector<float> CS(F.cs0.size());
        hipMemcpy(A.data(), (char *) Ad + t * ab, ab, hipMemcpyDeviceToHost);
        hipMemcpy(CS.data(), (char *) CSd + t * csb, csb, hipMemcpyDeviceToHost);
        ok &= report(t == 0 ? "token 0: listed batch attention + combine bit-identical" : "token 1 (fewer splits): listed batch attention + combine bit-identical",
                     memcmp(A.data() + F.out_off, Aref[t].data() + F.out_off, NH * HD * 4) == 0);
        ok &= report(t == 0 ? "token 0: listed split partials bit-identical" : "token 1: listed split partials bit-identical",
                     memcmp(A.data() + F.part_off, Aref[t].data() + F.part_off, (size_t) NH * ns[t] * (HD + 2) * 4) == 0);
        ok &= report(t == 0 ? "token 0: listed conv state bit-identical" : "token 1: listed conv state bit-identical",
                     memcmp(CS.data(), CSref[t].data(), csb) == 0);
    }
    {
        std::vector<uchar> P(pb);
        hipMemcpy(P.data(), KVd, pb, hipMemcpyDeviceToHost);
        ok &= report("written rows byte-identical to the per-token listed read", P == KVref);
    }
    hipFree(PBd); hipFree(KVd); hipFree(CSd); hipFree(Ad); hipFree(PTd); hipFree(CTRd);
    hipFree(ba_dev); hipFree(pa_dev); hipFree(SELd); hipFree(sp_dev);
    return ok;
}

// Multi-query shared-PID batched decode attention (`k_attn_paged[_kv4]_shared_b` + private listed
// splits + `k_attn_shared_combine_b`) vs single-token `k_attn_paged[_kv4]_d` reference.
// Exercises 3 streams with different lengths, shared pids at different NoPE logical offsets,
// stream-private pages, and tail row writes + conv-state updates, in both fp16/KV8 and WHT-KV4.
static bool test_attn_b_shared(bool kv4) {
    printf("batched shared-PID decode attention (%s, 3 streams, shifted NoPE offsets)\n",
           kv4 ? "WHT-KV4" : "fp16/KV8");
    const uint saved_rng = rng;
    const uint pos[3] = {512, 608 + 5, 384 + 17}; // 17, 20, 13 pages (token 0 is pos%32==0!)
    Fixture F(AttnCase{pos[1], pos[1] + 1, 48 * 32, 0, true, "shared-pid"});
    const uint n_pages = F.n_pages; // >= 40
    rng = saved_rng;

    uint lrng = 0x517cc1b7u;
    auto lrand = [&lrng]() { lrng = lrng * 1664525u + 1013904223u; return lrng >> 7; };
    auto fill_rand_f32 = [&](std::vector<float> & v, float scale) {
        for (float & x : v) x = scale * ((float) (lrand() % 2000) / 1000.0f - 1.0f);
    };

    // Build 3 streams' page tables sharing pids 1..10 at DIFFERENT logical offsets (all pids < n_pages=40):
    //   stream 0 (pos=512, 17 pages): [1..10] at lp 0..9, private [11..16] at lp 10..15, tail 37 at lp 16
    //   stream 1 (pos=613, 20 pages): private [17,18] at lp 0..1, [1..10] at lp 2..11, private [19..25] at lp 12..18, tail 38 at lp 19
    //   stream 2 (pos=401, 13 pages): [1..6] at lp 0..5, private [26..30] at lp 6..10, [9] at lp 11, tail 39 at lp 12
    const uint ptn = 32;
    std::vector<uint> pts(3 * ptn, 0xFFFFFFFFu);
    for (uint lp = 0; lp < 10; lp++) pts[0 * ptn + lp] = 1 + lp;
    for (uint lp = 10; lp < 16; lp++) pts[0 * ptn + lp] = 11 + (lp - 10);
    pts[0 * ptn + 16] = 37;

    pts[1 * ptn + 0] = 17; pts[1 * ptn + 1] = 18;
    for (uint lp = 0; lp < 10; lp++) pts[1 * ptn + 2 + lp] = 1 + lp;
    for (uint lp = 12; lp < 19; lp++) pts[1 * ptn + lp] = 19 + (lp - 12);
    pts[1 * ptn + 19] = 38;

    for (uint lp = 0; lp < 6; lp++) pts[2 * ptn + lp] = 1 + lp;
    for (uint lp = 6; lp < 11; lp++) pts[2 * ptn + lp] = 26 + (lp - 6);
    pts[2 * ptn + 11] = 9;
    pts[2 * ptn + 12] = 39;

    // Place split partials AFTER `F.a_floats` (`out_off + NH2`) so up to 32 splits never overwrite gate_off/out_off!
    const uint part_off_big = (uint) F.a_floats;
    const size_t a_floats = F.a_floats + (size_t) NH * 32 * (HD + 2);
    std::vector<float> A0s[3], CS0s[3];
    for (int t = 0; t < 3; t++) {
        A0s[t] = F.A0;
        A0s[t].resize(a_floats, 0.0f);
        CS0s[t] = F.cs0;
        if (t > 0) {
            fill_rand_f32(A0s[t], 0.5f);
            fill_rand_f32(CS0s[t], 0.25f);
        }
    }

    // Pool bytes (random KV4 blocks or fixture fp16/KV8 pool).
    std::vector<uchar> pool0;
    if (kv4) {
        const size_t blocks = (size_t) n_pages * 2 * NKV;
        pool0.assign(blocks * KV4_BLK_BYTES, 0);
        for (size_t blk = 0; blk < blocks; blk++) {
            uchar * p = pool0.data() + blk * KV4_BLK_BYTES;
            for (uint i = 0; i < KV4_BLK_WORDS_B; i++) p[i] = (uchar) (lrand() & 0xFFu);
            float * sc = (float *) (p + KV4_BLK_WORDS_B);
            for (uint r = 0; r < 32; r++) sc[r] = 0.02f + 0.03f * fabsf((float) (lrand() % 2000) / 1000.0f - 1.0f);
        }
    } else {
        const uchar * p = reinterpret_cast<const uchar *>(F.paged.data());
        pool0.assign(p, p + F.paged.size() * sizeof(kv_t));
    }

    const size_t pbb = F.PB.size() * 4, pb = pool0.size(), ab = a_floats * 4, csb = F.cs0.size() * 4;
    void * PBd = dev_alloc(pbb), * KVd = dev_alloc(pb), * CSd = dev_alloc(csb * 3), * Ad = dev_alloc(ab * 3);
    void * PTd = dev_alloc(pts.size() * 4), * CTRd = dev_alloc(4096 * 4);
    hipMemcpy(PBd, F.PB.data(), pbb, hipMemcpyHostToDevice);
    hipMemcpy(PTd, pts.data(), pts.size() * 4, hipMemcpyHostToDevice);

    // ---- Reference: single-token k_attn_paged[_kv4]_d (contiguous) per stream, plus partial-page
    // listed parity check on stream 0 (`pos = 512`, `pps = 1`, where waves 1..3 have 0 valid keys!).
    hipFunction_t f_ref = fn(kv4 ? (const void *) k_attn_paged_kv4_d : (const void *) k_attn_paged_d);
    hipFunction_t f_sp = fn(kv4 ? (const void *) k_attn_paged_kv4_sparse_d : (const void *) k_attn_paged_sparse_d);
    void * pa_dev = dev_alloc(sizeof(PagedAttnArgs)), * sp_dev = dev_alloc(sizeof(SparseAttnArgs));
    void * SELd = dev_alloc(3 * ptn * 4);
    void * zero = nullptr;

    std::vector<float> Aref[3], CSref[3];
    std::vector<uchar> KVref(pool0);
    bool ok = true;
    for (int t = 0; t < 3; t++) {
        const uint nk = pos[t] + 1;
        const uint kps = 32 * ((nk + 255) / 256);
        const uint nsp = (nk + kps - 1) / kps;
        PagedAttnArgs pa = F.pa;
        pa.n_pages = n_pages; pa.pt_wrap = 0; pa.a.part_off = part_off_big;
        pa.a.pos = pos[t]; pa.a.nkeys = nk; pa.a.first_pos = 0; pa.a.kps = kps; pa.a.nsplit = nsp; pa.a.sp0 = 0;
        pa.a.tau = 1.0f + 0.05f * (float) t; pa.a.pad = 0; pa.a.noown = 0;
        hipMemcpy(Ad, A0s[t].data(), ab, hipMemcpyHostToDevice);
        hipMemcpy(KVd, KVref.data(), pb, hipMemcpyHostToDevice);
        hipMemcpy(CSd, CS0s[t].data(), csb, hipMemcpyHostToDevice);
        hipMemcpy(pa_dev, &pa, sizeof(pa), hipMemcpyHostToDevice);
        hipMemset(CTRd, 0, 4096 * 4);
        void * pt_t = (char *) PTd + (size_t) t * ptn * 4;
        void * a8[9] = {&zero, &PBd, &Ad, &KVd, &CSd, &pa_dev, &zero, &CTRd, &pt_t};
        hipModuleLaunchKernel(f_ref, nsp, NKV, 1, 128, 1, 1, 0, nullptr, a8, nullptr);
        if (hipDeviceSynchronize()) { printf("  ref kernel error\n"); return false; }
        Aref[t].resize(a_floats); CSref[t].resize(F.cs0.size());
        hipMemcpy(Aref[t].data(), Ad, ab, hipMemcpyDeviceToHost);
        hipMemcpy(CSref[t].data(), CSd, csb, hipMemcpyDeviceToHost);
        hipMemcpy(KVref.data(), KVd, pb, hipMemcpyDeviceToHost);

        // Regression test on stream 0 (pos=512 -> pos%32==0, pps=1 -> empty waves 1..3 in tail split!)
        if (t == 0) {
            std::vector<uint> id_list(17);
            for (uint i = 0; i < 17; i++) id_list[i] = i;
            hipMemcpy(SELd, id_list.data(), id_list.size() * 4, hipMemcpyHostToDevice);
            SparseAttnArgs sa{};
            sa.pa = pa;
            sa.pa.a.nkeys = 17 * 32; sa.pa.a.kps = 32; sa.pa.a.nsplit = 17;
            sa.n_sel = 17; sa.pps = 1; sa.sel_off = 0;
            hipMemcpy(Ad, A0s[0].data(), ab, hipMemcpyHostToDevice);
            hipMemcpy(KVd, pool0.data(), pb, hipMemcpyHostToDevice);
            hipMemcpy(CSd, CS0s[0].data(), csb, hipMemcpyHostToDevice);
            hipMemcpy(sp_dev, &sa, sizeof(sa), hipMemcpyHostToDevice);
            hipMemset(CTRd, 0, 4096 * 4);
            void * a9[10] = {&zero, &PBd, &Ad, &KVd, &CSd, &sp_dev, &zero, &CTRd, &pt_t, &SELd};
            hipModuleLaunchKernel(f_sp, 17, NKV, 1, 128, 1, 1, 0, nullptr, a9, nullptr);
            if (hipDeviceSynchronize()) { printf("  sparse partial-page kernel error\n"); return false; }
            std::vector<float> Asp(a_floats);
            hipMemcpy(Asp.data(), Ad, ab, hipMemcpyDeviceToHost);
            float max_d = 0.0f; bool any_nan = false;
            for (uint i = 0; i < NH * HD; i++) {
                float v = Asp[F.out_off + i];
                if (!std::isfinite(v)) any_nan = true;
                max_d = fmaxf(max_d, fabsf(v - Aref[0][F.out_off + i]));
            }
            ok &= report("partial-page pps=1 listed decode matches contiguous (no empty-wave NaN)", !any_nan && max_d < 5e-5f);
            if (any_nan || max_d >= 5e-5f) printf("    max_d=%e any_nan=%d\n", max_d, (int) any_nan);
        }
    }

    // ---- Shared-PID grouped path: shared pids 1..10 (10 descs, pps=4 -> 3 shared splits),
    // private lists per stream + tail page, then k_attn_shared_combine_b.
    std::vector<SharedPageDesc> descs;
    for (uint k = 0; k < 10; k++) {
        SharedPageDesc d{};
        d.pid = 1 + k;
        d.mask = 0b011; // streams 0 and 1
        for (int b = 0; b < 8; b++) d.lpage[b] = 0xFFFFFFFFu;
        d.lpage[0] = k;
        d.lpage[1] = 2 + k;
        if (k < 6) { d.mask |= 0b100; d.lpage[2] = k; }
        if (k == 8) { d.mask |= 0b100; d.lpage[2] = 11; } // pid 9 at lp 11 of stream 2
        descs.push_back(d);
    }
    const uint pps_s = 4, shared_splits = (uint) ((descs.size() + pps_s - 1) / pps_s); // 3
    std::vector<uint> priv[3] = {
        {10, 11, 12, 13, 14, 15, 16},
        {0, 1, 12, 13, 14, 15, 16, 17, 18, 19},
        {6, 7, 8, 9, 10, 12},
    };
    std::vector<uint> sel_all(3 * ptn, 0);
    for (int t = 0; t < 3; t++) {
        for (size_t i = 0; i < priv[t].size(); i++) sel_all[t * ptn + i] = priv[t][i];
    }

    void * DESCd = dev_alloc(descs.size() * sizeof(SharedPageDesc));
    void * sa_dev = dev_alloc(sizeof(SharedAttnBArgs));
    void * ba_dev = dev_alloc(sizeof(PagedAttnBArgs));
    hipMemcpy(DESCd, descs.data(), descs.size() * sizeof(SharedPageDesc), hipMemcpyHostToDevice);
    hipMemcpy(SELd, sel_all.data(), sel_all.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(KVd, pool0.data(), pb, hipMemcpyHostToDevice);
    for (int t = 0; t < 3; t++) {
        hipMemcpy((char *) Ad + t * ab, A0s[t].data(), ab, hipMemcpyHostToDevice);
        hipMemcpy((char *) CSd + t * csb, CS0s[t].data(), csb, hipMemcpyHostToDevice);
    }

    SharedAttnBArgs sa{};
    sa.a = F.pa.a; sa.a.part_off = part_off_big;
    sa.n_pages = n_pages; sa.slot = 0; sa.ntok = 3; sa.tstride = (uint) (ab / 4);
    sa.n_desc = (uint) descs.size(); sa.pps = pps_s; sa.is_kv4 = kv4 ? 1u : 0u;
    PagedAttnBArgs B{};
    B.pa = F.pa; B.pa.n_pages = n_pages; B.pa.pt_wrap = 0; B.pa.a.part_off = part_off_big; B.pa.a.pad = 1;
    B.ntok = 3; B.tstride = (uint) (ab / 4); B.cs_stride = (uint) (csb / 4); B.pt_base = 0; B.pt_stride = ptn;
    uint max_priv_sp = 0;
    for (int t = 0; t < 3; t++) {
        const uint np = (uint) priv[t].size();
        const uint pps_p = 3;
        const uint priv_sp = (np + pps_p - 1) / pps_p;
        max_priv_sp = std::max(max_priv_sp, priv_sp);
        const uint tot_sp = shared_splits + priv_sp;
        const float tau = 1.0f + 0.05f * (float) t;
        sa.slice[t] = (uint) t; sa.pos[t] = pos[t]; sa.total_nsplit[t] = tot_sp; sa.tau[t] = tau;
        B.tok[t] = AttnTok{pos[t], np * 32, 0, pps_p * 32, tot_sp, shared_splits, tau, (uint) ((t + 1) << 8), (uint) (t * ptn), (uint) t};
    }
    hipMemcpy(sa_dev, &sa, sizeof(sa), hipMemcpyHostToDevice);
    hipMemcpy(ba_dev, &B, sizeof(B), hipMemcpyHostToDevice);
    hipMemset(CTRd, 0, 4096 * 4);

    hipFunction_t f_sh = fn(kv4 ? (const void *) k_attn_paged_kv4_shared_b : (const void *) k_attn_paged_shared_b);
    hipFunction_t f_priv = fn(kv4 ? (const void *) k_attn_paged_kv4_listed_b : (const void *) k_attn_paged_listed_b);
    hipFunction_t f_comb = fn((const void *) k_attn_shared_combine_b);
    void * a_sh[9] = {&zero, &PBd, &Ad, &KVd, &CSd, &sa_dev, &zero, &CTRd, &DESCd};
    hipModuleLaunchKernel(f_sh, shared_splits, NKV, 1, 3 * 32, 1, 1, 0, nullptr, a_sh, nullptr);
    void * a_pr[11] = {&zero, &PBd, &Ad, &KVd, &CSd, &ba_dev, &zero, &CTRd, &PTd, &PTd, &SELd};
    hipModuleLaunchKernel(f_priv, max_priv_sp, NKV, 3, 128, 1, 1, 0, nullptr, a_pr, nullptr);
    void * a_cb[6] = {&zero, &PBd, &Ad, &KVd, &CSd, &sa_dev};
    hipModuleLaunchKernel(f_comb, NH, 3, 1, 32, 1, 1, 0, nullptr, a_cb, nullptr);
    if (hipDeviceSynchronize() || hipGetLastError()) {
        printf("  shared kernel error: %s\n", hipGetErrorString(hipGetLastError()));
        return false;
    }

    for (int t = 0; t < 3; t++) {
        std::vector<float> A(a_floats), CS(F.cs0.size());
        hipMemcpy(A.data(), (char *) Ad + t * ab, ab, hipMemcpyDeviceToHost);
        hipMemcpy(CS.data(), (char *) CSd + t * csb, csb, hipMemcpyDeviceToHost);
        float max_d = 0.0f; bool any_nan = false;
        for (uint i = 0; i < NH * HD; i++) {
            float v = A[F.out_off + i];
            if (!std::isfinite(v)) any_nan = true;
            max_d = fmaxf(max_d, fabsf(v - Aref[t][F.out_off + i]));
        }
        char label[96];
        snprintf(label, sizeof(label), "stream %d: shared-PID output matches single-token ref (max_d=%.2e)", t, max_d);
        ok &= report(label, !any_nan && max_d < 5e-5f);
        snprintf(label, sizeof(label), "stream %d: conv state bit-identical", t);
        ok &= report(label, memcmp(CS.data(), CSref[t].data(), csb) == 0);
    }
    {
        std::vector<uchar> P(pb);
        hipMemcpy(P.data(), KVd, pb, hipMemcpyDeviceToHost);
        ok &= report("written tail rows byte-identical to single-token ref", P == KVref);
    }

    hipFree(PBd); hipFree(KVd); hipFree(CSd); hipFree(Ad); hipFree(PTd); hipFree(CTRd);
    hipFree(pa_dev); hipFree(sp_dev); hipFree(SELd); hipFree(DESCd); hipFree(sa_dev); hipFree(ba_dev);
    return ok;
}

// ------------------------------------------------------------------------------------------------
// paged prefill kernels: k_kvprep_paged_b against k_kvprep_b and k_attn_b_paged against k_attn_b.
// Full-attention slots only (the sliding window keeps the dense ring + scratch path).
static bool test_prefill() {
    printf("paged prefill: kv prep and attention vs the dense kernels\n");
    const uint T = 16, p0 = 96, cap = 160, n_pages = 32;
    const size_t NH2 = NH * HD;
    // ---- activation arena: q, k, v, r, qp (fp16), rp, gate, sink, out
    const size_t q_off = 0, k_off = q_off + T * NH2, v_off = k_off + T * NKV * HD, r_off = v_off + T * NKV * HD;
    const size_t qp_off = r_off + T * NH * NREL;
    const size_t rp_off = qp_off + T * NH2 / 2;
    const size_t gate_off = rp_off + T * NH * NREL, sink_off = gate_off + NH2, out_off = sink_off + NH;
    std::vector<float> A(out_off + NH2, 0.0f);
    for (size_t i = 0; i < T * NH2; i++) A[q_off + i] = frnd();
    for (size_t i = 0; i < T * NKV * HD; i++) { A[k_off + i] = frnd(); A[v_off + i] = frnd(); }
    for (size_t i = 0; i < T * NH * NREL; i++) A[r_off + i] = frnd();
    for (size_t i = 0; i < NH2; i++) { A[gate_off + i] = frnd(); A[out_off + i] = 0.0f; }
    for (size_t i = 0; i < NH; i++) A[sink_off + i] = frnd();
    // ---- parameter buffer: clip tables, relative bias, conv weights
    const uint qclip_w = 0, relclip_w = (uint) (NH2 * 4), relbias_w = (uint) ((NH2 + NH * NREL) * 4);
    const size_t conv0 = NH2 + NH * NREL + EXT * NREL;                    // floats
    const uint kconv_w = (uint) (conv0 * 4), vconv_w = (uint) ((conv0 + NKV * HD * 4) * 4);
    std::vector<float> PB(conv0 + 2 * NKV * HD * 4 + 8, 0.0f);
    for (size_t i = 0; i < NH2; i++) PB[i] = 0.5f + 0.5f * fabs(frnd());
    for (size_t i = 0; i < (size_t) NH * NREL; i++) PB[NH2 + i] = 0.5f + 0.5f * fabs(frnd());
    for (size_t i = 0; i < (size_t) EXT * NREL; i++) PB[NH2 + NH * NREL + i] = 0.3f * frnd();
    for (size_t i = conv0; i < PB.size(); i++) PB[i] = frnd();
    // ---- caches: dense ring and page pool hold the same random rows for table pages
    std::vector<kv_t> dense(2 * (size_t) NKV * cap * HD), pool((size_t) n_pages * 2 * NKV * 32 * HD, (kv_t) 0);
    std::vector<uint> pt(n_pages, 0xFFFFFFFFu);
    for (uint p = 0; p <= (p0 + T - 1); p++) pt[p / 32] = p / 32 + 3;
    for (uint p = 0; p < p0 + T; p++) for (uint g = 0; g < NKV; g++) for (uint d = 0; d < HD; d++) {
        const kv_t k = (kv_t) (int) (rnd() % 255u) - 127, v = (kv_t) (int) (rnd() % 255u) - 127;
        dense[(size_t) g * cap * HD + (size_t) p * HD + d] = k;
        dense[(size_t) NKV * cap * HD + (size_t) g * cap * HD + (size_t) p * HD + d] = v;
        const uint pid = p / 32 + 3, off = p % 32;
        pool[(((size_t) pid) * 2 * NKV + g) * (32 * HD) + (size_t) off * HD + d] = k;
        pool[(((size_t) pid) * 2 * NKV + NKV + g) * (32 * HD) + (size_t) off * HD + d] = v;
    }
    std::vector<float> cs(2 * (size_t) NKV * HD * 3);
    for (size_t i = 0; i < cs.size(); i++) cs[i] = 0.25f * frnd();

    void * zero = nullptr;
    void * PBd = dev_alloc(PB.size() * 4), * Ad = dev_alloc(A.size() * 4), * CSd = dev_alloc(cs.size() * 4);
    void * Dd = dev_alloc(dense.size() * sizeof(kv_t)), * Pd = dev_alloc(pool.size() * sizeof(kv_t)), * PTd = dev_alloc(pt.size() * 4);
    void * args = dev_alloc(sizeof(PagedPrepArgs)), * bargs = dev_alloc(sizeof(PagedBAttnArgs));
    hipMemcpy(PBd, PB.data(), PB.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(CSd, cs.data(), cs.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(PTd, pt.data(), pt.size() * 4, hipMemcpyHostToDevice);
    bool ok = true;

    // ---- k_kvprep_b vs k_kvprep_paged_b
    KvPrepArgs ka{};
    ka.T = T; ka.p0 = p0; ka.ring = 0; ka.cap = cap; ka.k_base = 0; ka.v_base = NKV * cap * HD; ka.cs_off = 0;
    ka.q_off = (uint) q_off; ka.k_off = (uint) k_off; ka.v_off = (uint) v_off; ka.r_off = (uint) r_off;
    ka.kdyn_off = -1; ka.vdyn_off = -1; ka.qp_off = (uint) qp_off; ka.rp_off = (uint) rp_off; ka.qhalf = 1;
    ka.kconv_w = kconv_w; ka.vconv_w = vconv_w; ka.qclip_w = qclip_w; ka.relclip_w = relclip_w;
    ka.log_alpha = 0.1f; ka.log_floor = 1000.0f; ka.is_full = 1; ka.kpos0 = 0;
    PagedPrepArgs pa{}; pa.a = ka; pa.n_pages = n_pages; pa.slot = 0; pa.pt_wrap = 0;
    hipMemcpy(Ad, A.data(), A.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(Dd, dense.data(), dense.size() * sizeof(kv_t), hipMemcpyHostToDevice);
    hipMemcpy(CSd, cs.data(), cs.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(args, &pa, sizeof pa, hipMemcpyHostToDevice);
    void * da[6] = {&zero, &PBd, &Ad, &Dd, &CSd, &args};
    hipModuleLaunchKernel(fn((const void *) k_kvprep_b), T, NKV, 1, 128, 1, 1, 0, nullptr, da, nullptr);
    std::vector<float> A1(A.size());
    std::vector<kv_t> D1(dense.size());
    hipMemcpy(A1.data(), Ad, A.size() * 4, hipMemcpyDeviceToHost);
    hipMemcpy(D1.data(), Dd, dense.size() * sizeof(kv_t), hipMemcpyDeviceToHost);

    hipMemcpy(Ad, A.data(), A.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(Pd, pool.data(), pool.size() * sizeof(kv_t), hipMemcpyHostToDevice);
    hipMemcpy(CSd, cs.data(), cs.size() * 4, hipMemcpyHostToDevice);
    void * pda[9] = {&zero, &PBd, &Ad, &Pd, &CSd, &args, &zero, &zero, &PTd};
    hipModuleLaunchKernel(fn((const void *) k_kvprep_paged_b), T, NKV, 1, 128, 1, 1, 0, nullptr, pda, nullptr);
    if (hipDeviceSynchronize() || hipGetLastError()) { printf("  kvprep error: %s\n", hipGetErrorString(hipGetLastError())); return false; }
    std::vector<float> A2(A.size());
    std::vector<kv_t> P1(pool.size());
    hipMemcpy(A2.data(), Ad, A.size() * 4, hipMemcpyDeviceToHost);
    hipMemcpy(P1.data(), Pd, pool.size() * sizeof(kv_t), hipMemcpyDeviceToHost);
    ok &= report("kv prep: Q/R prep bit-identical", memcmp(A1.data() + qp_off, A2.data() + qp_off, (T * NH2 / 2 + T * NH * NREL) * 4) == 0);
    bool kv = true;
    for (uint t = 0; t < T && kv; t++) for (uint g = 0; g < NKV && kv; g++) for (uint d = 0; d < HD; d++) {
        const uint pos = p0 + t, pid = pos / 32 + 3, off = pos % 32;
        const kv_t dk = D1[(size_t) g * cap * HD + (size_t) pos * HD + d];
        const kv_t dv = D1[(size_t) NKV * cap * HD + (size_t) g * cap * HD + (size_t) pos * HD + d];
        const kv_t pk = P1[(((size_t) pid) * 2 * NKV + g) * (32 * HD) + (size_t) off * HD + d];
        const kv_t pv = P1[(((size_t) pid) * 2 * NKV + NKV + g) * (32 * HD) + (size_t) off * HD + d];
        if (dk != pk || dv != pv) kv = false;
    }
    ok &= report("kv prep: every K/V row byte-identical at its page", kv);

    // ---- k_attn_b vs k_attn_b_paged (full attention: window 0, kstart 0)
    AttnBArgs ba{};
    ba.T = T; ba.p0 = p0; ba.ring = 0; ba.cap = cap; ba.k_base = 0; ba.v_base = NKV * cap * HD;
    ba.window = 0; ba.qp_off = (uint) qp_off; ba.rp_off = (uint) rp_off; ba.sink_off = (uint) sink_off;
    ba.gate_off = (uint) gate_off; ba.out_off = (uint) out_off; ba.relbias_w = relbias_w; ba.ghalf = 0; ba.kpos0 = 0;
    PagedBAttnArgs bpa{}; bpa.a = ba; bpa.n_pages = n_pages; bpa.slot = 0; bpa.pt_wrap = 0;
    hipMemcpy(PBd, PB.data(), PB.size() * 4, hipMemcpyHostToDevice);
    // the dense attention runs on the prepared K/V and Q/R (A1/D1); the paged one on its own pool
    hipMemcpy(Ad, A1.data(), A.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(Dd, D1.data(), dense.size() * sizeof(kv_t), hipMemcpyHostToDevice);
    hipMemcpy(args, &ba, sizeof ba, hipMemcpyHostToDevice);
    hipModuleLaunchKernel(fn((const void *) k_attn_b), T / 8, NKV, 1, 128, 1, 1, 0, nullptr, da, nullptr);
    std::vector<float> A3(A.size());
    hipMemcpy(A3.data(), Ad, A.size() * 4, hipMemcpyDeviceToHost);

    hipMemcpy(Ad, A2.data(), A.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(bargs, &bpa, sizeof bpa, hipMemcpyHostToDevice);
    void * pba[9] = {&zero, &PBd, &Ad, &Pd, &zero, &bargs, &zero, &zero, &PTd};
    hipModuleLaunchKernel(fn((const void *) k_attn_b_paged), T / 8, NKV, 1, 128, 1, 1, 0, nullptr, pba, nullptr);
    if (hipDeviceSynchronize() || hipGetLastError()) { printf("  attention error: %s\n", hipGetErrorString(hipGetLastError())); return false; }
    std::vector<float> A4(A.size());
    hipMemcpy(A4.data(), Ad, A.size() * 4, hipMemcpyDeviceToHost);
    ok &= report("prefill attention bit-identical to k_attn_b", memcmp(A3.data() + out_off, A4.data() + out_off, NH2 * 4) == 0);
    hipFree(PBd); hipFree(Ad); hipFree(CSd); hipFree(Dd); hipFree(Pd); hipFree(PTd); hipFree(args); hipFree(bargs);
    return ok;
}

// ------------------------------------------------------------------------------------------------
// ingest / row copy / page copy / page-table set
static bool test_io() {
    printf("dense <-> paged ingest, row copy, page copy\n");
    void * izero = nullptr;
    const uint n = 300, cap = 320, n_pages = 32, n_slots = 2;
    const size_t dense_elems = (size_t) n_slots * 2 * NKV * cap * HD;
    const size_t pool_elems = (size_t) n_slots * n_pages * 2 * NKV * 32 * HD;
    std::vector<kv_t> dense(dense_elems), pool(pool_elems, (kv_t) 0), back(dense_elems, (kv_t) 0);
    for (size_t i = 0; i < dense.size(); i++) dense[i] = (kv_t) (int) (rnd() % 255u) - 127;
    // rows for positions >= n are never ingested; leave them zero so the round trip compares like for like
    for (uint slot = 0; slot < n_slots; slot++) for (uint which = 0; which < 2; which++) for (uint g2 = 0; g2 < NKV; g2++)
        for (uint p = n; p < cap; p++) for (uint d = 0; d < HD; d++)
            dense[((size_t) (slot * 2 + which) * NKV + g2) * cap * HD + (size_t) p * HD + d] = (kv_t) 0;
    std::vector<uint> pt(256, 0xFFFFFFFFu);
    for (uint p = 0; p < n; p++) pt[(p / 32) % 33] = (p / 32) + 5;
    void * D = dev_alloc(dense.size() * sizeof(kv_t)), * P = dev_alloc(pool.size() * sizeof(kv_t)), * PT = dev_alloc(pt.size() * 4);
    void * B = dev_alloc(back.size() * sizeof(kv_t));
    hipMemcpy(D, dense.data(), dense.size() * sizeof(kv_t), hipMemcpyHostToDevice);
    hipMemcpy(PT, pt.data(), pt.size() * 4, hipMemcpyHostToDevice);
    PageIoArgs a{};
    a.n = n; a.pos0 = 0; a.cap = cap; a.ring = 1; a.n_pages = n_pages; a.pt_wrap = 33; a.dir = 0;
    void * args = dev_alloc(sizeof(PageIoArgs));
    hipMemcpy(args, &a, sizeof a, hipMemcpyHostToDevice);
    void * ia[10] = {&izero, &izero, &izero, &D, &izero, &args, &izero, &izero, &P, &PT};
    hipFunction_t fi = fn((const void *) k_page_ingest);
    hipModuleLaunchKernel(fi, n, NKV, n_slots, 128, 1, 1, 0, nullptr, ia, nullptr);
    bool ok = true;
    if (hipDeviceSynchronize() || hipGetLastError()) { printf("  ingest error: %s\n", hipGetErrorString(hipGetLastError())); return false; }
    std::vector<kv_t> got(pool_elems);
    hipMemcpy(got.data(), P, pool.size() * sizeof(kv_t), hipMemcpyDeviceToHost);
    bool eq = true;
    for (uint slot = 0; slot < n_slots; slot++) for (uint p = 0; p < n; p++) {
        const uint pid = (p / 32) + 5, off = p % 32, idx = p % cap;
        for (uint which = 0; which < 2; which++) for (uint g2 = 0; g2 < NKV; g2++) for (uint d = 0; d < HD; d++) {
            const kv_t want = dense[((size_t) (slot * 2 + which) * NKV + g2) * cap * HD + (size_t) idx * HD + d];
            const kv_t have = got[(((size_t) slot * n_pages + pid) * 2 * NKV + which * NKV + g2) * (32 * HD) + (size_t) off * HD + d];
            if (want != have) eq = false;
        }
    }
    ok &= report("dense -> paged addresses and bytes", eq);

    a.dir = 1;
    hipMemcpy(args, &a, sizeof a, hipMemcpyHostToDevice);
    void * ib[10] = {&izero, &izero, &izero, &B, &izero, &args, &izero, &izero, &P, &PT};
    hipModuleLaunchKernel(fi, n, NKV, n_slots, 128, 1, 1, 0, nullptr, ib, nullptr);
    hipDeviceSynchronize();
    std::vector<kv_t> b2(back.size());
    hipMemcpy(b2.data(), B, back.size() * sizeof(kv_t), hipMemcpyDeviceToHost);
    {
        size_t bad = 0, first = 0;
        for (size_t i = 0; i < dense.size(); i++) if (b2[i] != dense[i]) { if (!bad) first = i; bad++; }
        if (bad) printf("    %zu of %zu halfs differ, first at %zu (slot/which/group/row/dim %zu/%zu/%zu/%zu/%zu)\n", bad, dense.size(), first,
                        first / ((size_t) 2 * NKV * cap * HD), (first / ((size_t) NKV * cap * HD)) % 2,
                        (first / ((size_t) cap * HD)) % NKV, (first / HD) % cap, first % HD);
    }
    ok &= report("paged -> dense round trip is byte-identical", memcmp(b2.data(), dense.data(), dense.size() * sizeof(kv_t)) == 0);

    // one-row relocation through k_kvcopy_paged (slot 1, position 137)
    PagedRowArgs r{};
    r.pos = 137; r.cap = cap; r.ring = 1; r.n_pages = n_pages; r.pt_wrap = 33; r.slot = 1; r.dir = 0;
    void * rargs = dev_alloc(sizeof r);
    hipMemcpy(rargs, &r, sizeof r, hipMemcpyHostToDevice);
    hipMemset(B, 0, back.size() * sizeof(kv_t));
    void * ra[10] = {&izero, &izero, &izero, &B, &izero, &rargs, &izero, &izero, &P, &PT};
    hipFunction_t fr = fn((const void *) k_kvcopy_paged);
    // dense row 137 is in the dense template; copy the dense slot-1 row into B first, like a real caller
    for (uint which = 0; which < 2; which++) for (uint g2 = 0; g2 < NKV; g2++)
        hipMemcpy((kv_t *) B + ((size_t) (1 * 2 + which) * NKV + g2) * cap * HD + (size_t) (137 % cap) * HD,
                  dense.data() + ((size_t) (1 * 2 + which) * NKV + g2) * cap * HD + (size_t) (137 % cap) * HD, HD * sizeof(kv_t), hipMemcpyHostToDevice);
    hipModuleLaunchKernel(fr, NKV, 2, 1, 128, 1, 1, 0, nullptr, ra, nullptr);
    hipDeviceSynchronize();
    hipMemcpy(got.data(), P, pool.size() * sizeof(kv_t), hipMemcpyDeviceToHost);
    bool one = true;
    const uint pid = 137 / 32 + 5, off = 137 % 32;
    for (uint which = 0; which < 2; which++) for (uint g2 = 0; g2 < NKV; g2++) for (uint d = 0; d < HD; d++) {
        const kv_t want = dense[((size_t) (1 * 2 + which) * NKV + g2) * cap * HD + (size_t) (137 % cap) * HD + d];
        if (got[(((size_t) 1 * n_pages + pid) * 2 * NKV + which * NKV + g2) * (32 * HD) + (size_t) off * HD + d] != want) one = false;
    }
    ok &= report("k_kvcopy_paged relocates one row exactly", one);

    // page copy: page 5 -> page 17, every slot, both K and V (the COW primitive)
    hipMemcpy(P, got.data(), pool.size() * sizeof(kv_t), hipMemcpyHostToDevice);
    PageCopyArgs cp{};
    cp.n_pages = n_pages; cp.src = 6; cp.dst = 17;
    void * cargs = dev_alloc(sizeof cp);
    hipMemcpy(cargs, &cp, sizeof cp, hipMemcpyHostToDevice);
    void * ca[6] = {&izero, &izero, &izero, &P, &izero, &cargs};
    hipFunction_t fc = fn((const void *) k_page_copy);
    hipModuleLaunchKernel(fc, n_slots, 2 * NKV, 1, 128, 1, 1, 0, nullptr, ca, nullptr);
    hipDeviceSynchronize();
    hipMemcpy(got.data(), P, pool.size() * sizeof(kv_t), hipMemcpyDeviceToHost);
    bool copied = true;
    for (uint slot = 0; slot < n_slots; slot++) for (uint wg = 0; wg < 2 * NKV; wg++)
        for (size_t i = 0; i < 32 * HD; i++) {
            const size_t s = (((size_t) slot * n_pages + 6) * 2 * NKV + wg) * (32 * HD) + i;
            const size_t d = (((size_t) slot * n_pages + 17) * 2 * NKV + wg) * (32 * HD) + i;
            if (got[d] != got[s]) copied = false;
        }
    ok &= report("k_page_copy copies every slot's page exactly", copied);

    // page-table entry write
    PtSetArgs ps{}; ps.idx = 3; ps.pid = 29;
    void * pargs = dev_alloc(sizeof ps);
    hipMemcpy(pargs, &ps, sizeof ps, hipMemcpyHostToDevice);
    void * pa[6] = {&izero, &izero, &izero, &PT, &izero, &pargs};
    hipFunction_t fp = fn((const void *) k_pt_set);
    hipModuleLaunchKernel(fp, 1, 1, 1, 32, 1, 1, 0, nullptr, pa, nullptr);
    hipDeviceSynchronize();
    std::vector<uint> pt2(pt.size());
    hipMemcpy(pt2.data(), PT, pt.size() * 4, hipMemcpyDeviceToHost);
    ok &= report("k_pt_set writes one table entry", pt2[3] == 29 && pt2[2] == 2 + 5);

    // page addressing helper against the host layout (page/offset edges)
    PagedAttnArgs q{};
    q.n_pages = n_pages; q.slot = 1; q.pt_wrap = 33;
    ok &= report("pg_row = [slot][page][2][NKV][32][HD] arithmetic",
                 pg_row(q, pt.data(), 1, 7, 137) == (((size_t) 1 * n_pages + (137 / 32 + 5)) * 2 * NKV + NKV + 7) * (32 * HD) + (size_t) (137 % 32) * HD);

    hipFree(D); hipFree(P); hipFree(PT); hipFree(B); hipFree(args); hipFree(rargs); hipFree(cargs); hipFree(pargs);
    return ok;
}

// ------------------------------------------------------------------------------------------------
#ifdef KV8
// kv8 scale safety: a page copy moves the record whole. The scale is the low bit of each of a row's
// first eight bytes (kernels.hip's kv_vscale), so a copy that dequantises would silently change it.
static float host_kv_scale(uint c) { return (float) (8u + (c & 7u)) * ldexpf(1.0f, (int) (c >> 3) - 20); }

// write scale code `c` into a row's first eight bytes, leaving the payload bits alone
static void set_row_scale(kv_t * row, uint c) {
    for (uint i = 0; i < 8; i++) row[i] = (kv_t) ((row[i] & ~1) | ((c >> (7 - i)) & 1u));
}

static bool test_kv8_copy() {
    printf("kv8 page copy preserves the in-row scale\n");
    const uint n_slots = 2, n_pages = 8;
    const size_t pool_elems = (size_t) n_slots * n_pages * 2 * NKV * 32 * HD;
    std::vector<kv_t> pool(pool_elems, (kv_t) 0), got;
    std::vector<uint> code((size_t) n_slots * 2 * NKV * 32);
    for (uint slot = 0; slot < n_slots; slot++) for (uint wg = 0; wg < 2 * NKV; wg++) for (uint off = 0; off < 32; off++) {
        const uint c = (slot * 37 + wg * 7 + off * 11) & 255u;
        kv_t * row = pool.data() + (((size_t) slot * n_pages + 6) * 2 * NKV + wg) * (32 * HD) + (size_t) off * HD;
        for (uint d = 0; d < HD; d++) row[d] = (kv_t) (int) (rnd() % 255u) - 127;
        set_row_scale(row, c);
        code[(size_t) slot * 2 * NKV * 32 + wg * 32 + off] = c;
    }
    void * P = dev_alloc(pool.size() * sizeof(kv_t));
    void * zero = nullptr;
    hipMemcpy(P, pool.data(), pool.size() * sizeof(kv_t), hipMemcpyHostToDevice);
    PageCopyArgs cp{};
    cp.n_pages = n_pages; cp.src = 6; cp.dst = 3;
    void * cargs = dev_alloc(sizeof cp);
    hipMemcpy(cargs, &cp, sizeof cp, hipMemcpyHostToDevice);
    void * ca[6] = {&zero, &zero, &zero, &P, &zero, &cargs};
    hipModuleLaunchKernel(fn((const void *) k_page_copy), n_slots, 2 * NKV, 1, 128, 1, 1, 0, nullptr, ca, nullptr);
    if (hipDeviceSynchronize() || hipGetLastError()) { printf("  copy error: %s\n", hipGetErrorString(hipGetLastError())); return false; }
    got.resize(pool.size());
    hipMemcpy(got.data(), P, got.size() * sizeof(kv_t), hipMemcpyDeviceToHost);

    bool bytes = true, scales = true;
    for (uint slot = 0; slot < n_slots; slot++) for (uint wg = 0; wg < 2 * NKV; wg++) for (uint off = 0; off < 32; off++) {
        const kv_t * src = got.data() + (((size_t) slot * n_pages + 6) * 2 * NKV + wg) * (32 * HD) + (size_t) off * HD;
        const kv_t * dst = got.data() + (((size_t) slot * n_pages + 3) * 2 * NKV + wg) * (32 * HD) + (size_t) off * HD;
        if (memcmp(src, dst, HD) != 0) bytes = false;
        // decode the code back out of the destination row's first eight bytes and its scale
        uint c = 0;
        for (uint i = 0; i < 8; i++) c |= ((uint) (dst[i] & 1) << (7 - i));
        const uint want = code[(size_t) slot * 2 * NKV * 32 + wg * 32 + off];
        if (c != want || host_kv_scale(c) != host_kv_scale(want) || !(host_kv_scale(c) > 0.0f)) scales = false;
    }
    hipFree(P); hipFree(cargs);
    bool ok = report("page copy is byte-exact over kv8 records", bytes);
    ok &= report("copied rows keep their in-row scale code", scales);
    return ok;
}
#endif

// ------------------------------------------------------------------------------------------------
// conv-state snapshot/restore (k_loopcd_cs, from hip_dec.hip), the paged path's CS backup primitive
static bool test_cs() {
    printf("conv-state snapshot / restore\n");
    const uint n = 2 * NKV * HD * 3;
    std::vector<float> cs(n), bak(n, 0.0f), orig;
    for (uint i = 0; i < n; i++) cs[i] = frnd();
    orig = cs;
    void * CS = dev_alloc(n * 4), * BAK = dev_alloc(n * 4);
    hipMemcpy(CS, cs.data(), n * 4, hipMemcpyHostToDevice);
    CsBakArgs a{}; a.off = 0; a.n = n; a.dir = 0;
    void * args = dev_alloc(sizeof a);
    hipMemcpy(args, &a, sizeof a, hipMemcpyHostToDevice);
    void * zero = nullptr;
    void * aa[9] = {&zero, &zero, &zero, &zero, &CS, &args, &zero, &zero, &BAK};
    hipFunction_t f = fn((const void *) k_loopcd_cs);
    hipModuleLaunchKernel(f, (n + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, aa, nullptr);
    std::vector<float> mid(n);
    for (uint i = 0; i < n; i++) mid[i] = frnd();
    hipMemcpy(CS, mid.data(), n * 4, hipMemcpyHostToDevice);
    a.dir = 1;
    hipMemcpy(args, &a, sizeof a, hipMemcpyHostToDevice);
    hipModuleLaunchKernel(f, (n + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, aa, nullptr);
    hipDeviceSynchronize();
    hipMemcpy(cs.data(), CS, n * 4, hipMemcpyDeviceToHost);
    hipFree(CS); hipFree(BAK); hipFree(args);
    return report("CS snapshot and restore is byte-exact", memcmp(cs.data(), orig.data(), n * 4) == 0);
}

// ------------------------------------------------------------------------------------------------
// SCR / bounded replay primitives: k_page_reloc_rows (raw unaligned row relocation across pages),
// k_kvprep_paged_b skip_kv_write (flags = 1), and k_attn_b_paged min_kpos floor.
static bool test_scr_reloc_and_replay() {
    printf("SCR row relocation and bounded-replay kernel flags\n");
    bool ok = true;
    const uint n_slots = 3, n_pages = 16;
    const size_t pool_elems = (size_t) n_slots * n_pages * 2 * NKV * 32 * HD;
    std::vector<kv_t> pool(pool_elems, (kv_t) 0);
    // Fill source pages (pids 0..4 -> logical pages 0..4, positions 0..128) with deterministic bytes
    for (uint s = 0; s < n_slots; s++) for (uint p = 0; p < 4; p++)
        for (uint wg = 0; wg < 2 * NKV; wg++) for (uint off = 0; off < 32; off++) {
            kv_t * row = pool.data() + (((size_t) s * n_pages + p) * 2 * NKV + wg) * (32 * HD) + (size_t) off * HD;
            for (uint d = 0; d < HD; d++) {
#ifdef KV8
                row[d] = (kv_t) ((int) ((s * 31 + p * 17 + wg * 7 + off * 3 + d) % 251) - 125);
#else
                row[d] = h16(frnd());
#endif
            }
        }
    // Relocate 75 rows from src_pos0=19 (spans pages 0,1,2) -> dst_pos0=45 (spans pages 1,2,3)
    // using disjoint destination pids 8..12.
    std::vector<uint> src_pt(8, 0xffffffffu), dst_pt(8, 0xffffffffu);
    for (uint p = 0; p < 4; p++) src_pt[p] = p;
    for (uint p = 0; p < 5; p++) dst_pt[p] = 8 + p;
    void * P = dev_alloc(pool.size() * sizeof(kv_t));
    void * SPT = dev_alloc(src_pt.size() * 4), * DPT = dev_alloc(dst_pt.size() * 4);
    hipMemcpy(P, pool.data(), pool.size() * sizeof(kv_t), hipMemcpyHostToDevice);
    hipMemcpy(SPT, src_pt.data(), src_pt.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(DPT, dst_pt.data(), dst_pt.size() * 4, hipMemcpyHostToDevice);
    PageRelocArgs ra{};
    ra.n = 75; ra.src_pos0 = 19; ra.dst_pos0 = 45; ra.n_pages = n_pages;
    ra.src_wrap = 0; ra.dst_wrap = 0; ra.n_slots = n_slots;
    void * rargs = dev_alloc(sizeof ra);
    hipMemcpy(rargs, &ra, sizeof ra, hipMemcpyHostToDevice);
    void * zero = nullptr;
    void * args[10] = {&zero, &zero, &zero, &P, &zero, &rargs, &zero, &zero, &SPT, &DPT};
    hipModuleLaunchKernel(fn((const void *) k_page_reloc_rows), ra.n, NKV, n_slots, HD, 1, 1, 0, nullptr, args, nullptr);
    if (hipDeviceSynchronize() || hipGetLastError()) {
        printf("  k_page_reloc_rows error: %s\n", hipGetErrorString(hipGetLastError()));
        return false;
    }
    std::vector<kv_t> got(pool.size());
    hipMemcpy(got.data(), P, got.size() * sizeof(kv_t), hipMemcpyDeviceToHost);
    bool reloc_ok = true;
    for (uint s = 0; s < n_slots; s++) for (uint i = 0; i < ra.n; i++) {
        const uint sp = ra.src_pos0 + i, dp = ra.dst_pos0 + i;
        const uint spid = src_pt[sp / 32], soff = sp % 32;
        const uint dpid = dst_pt[dp / 32], doff = dp % 32;
        for (uint which = 0; which < 2; which++) for (uint g = 0; g < NKV; g++) {
            const kv_t * src = pool.data() + (((size_t) s * n_pages + spid) * 2 * NKV + which * NKV + g) * (32 * HD) + (size_t) soff * HD;
            const kv_t * dst = got.data() + (((size_t) s * n_pages + dpid) * 2 * NKV + which * NKV + g) * (32 * HD) + (size_t) doff * HD;
            if (memcmp(src, dst, HD * sizeof(kv_t)) != 0) reloc_ok = false;
        }
    }
    ok &= report("k_page_reloc_rows unaligned multi-page copy is byte-exact", reloc_ok);

    // k_kvprep_paged_b with flags = 1 (skip_kv_write) must leave KV untouched while matching Q/R
    const uint T = 16, p0 = 64;
    const uint pb_floats = NH * HD + NH * NREL + 2 * NKV * HD * 4 + EXT * NREL;
    std::vector<float> pb_h(pb_floats);
    for (float & x : pb_h) x = 0.25f * frnd();
    const uint a_q = 0, a_k = a_q + T * NH * HD, a_v = a_k + T * NKV * HD, a_r = a_v + T * NKV * HD;
    const uint a_qp0 = a_r + T * NH * NREL, a_rp0 = a_qp0 + T * NH * HD;
    const uint a_qp1 = a_rp0 + T * NH * NREL, a_rp1 = a_qp1 + T * NH * HD;
    const uint a_sink = a_rp1 + T * NH * NREL, a_gate = a_sink + T * NH;
    const uint a_out0 = a_gate + T * NH * HD, a_out1 = a_out0 + T * NH * HD;
    const uint a_tot = a_out1 + T * NH * HD;
    std::vector<float> ah(a_tot, 0.0f), csh(2 * NKV * HD * 3, 0.0f);
    for (uint i = 0; i < a_qp0; i++) ah[i] = 0.5f * frnd();
    for (uint i = a_sink; i < a_out0; i++) ah[i] = 0.5f * frnd();
    for (float & x : csh) x = 0.5f * frnd();
    void * PB = dev_alloc(pb_h.size() * 4), * A = dev_alloc(a_tot * 4), * CS = dev_alloc(csh.size() * 4);
    hipMemcpy(PB, pb_h.data(), pb_h.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(A, ah.data(), a_tot * 4, hipMemcpyHostToDevice);
    hipMemcpy(CS, csh.data(), csh.size() * 4, hipMemcpyHostToDevice);
    KvPrepArgs ka{};
    ka.T = T; ka.p0 = p0; ka.q_off = a_q; ka.k_off = a_k; ka.v_off = a_v; ka.r_off = a_r;
    ka.kdyn_off = -1; ka.vdyn_off = -1; ka.qp_off = a_qp0; ka.rp_off = a_rp0;
    ka.qclip_w = 0; ka.relclip_w = NH * HD * 4;
    ka.kconv_w = (NH * HD + NH * NREL) * 4; ka.vconv_w = (NH * HD + NH * NREL + NKV * HD * 4) * 4;
    ka.log_alpha = 0.1f; ka.log_floor = 128.0f; ka.is_full = 1;
    // Sentinel pattern in page 2 (pid 2) before skip_kv_write
    std::vector<kv_t> before(pool.size());
    hipMemcpy(before.data(), P, before.size() * sizeof(kv_t), hipMemcpyDeviceToHost);
    PagedPrepArgs ppa{}; ppa.a = ka; ppa.n_pages = n_pages; ppa.slot = 0; ppa.pt_wrap = 0; ppa.flags = 1;
    void * ppargs = dev_alloc(sizeof ppa);
    hipMemcpy(ppargs, &ppa, sizeof ppa, hipMemcpyHostToDevice);
    void * ka0[9] = {&zero, &PB, &A, &P, &CS, &ppargs, &zero, &zero, &SPT};
    hipModuleLaunchKernel(fn((const void *) k_kvprep_paged_b), T, NKV, 1, 128, 1, 1, 0, nullptr, ka0, nullptr);
    hipDeviceSynchronize();
    std::vector<kv_t> after(pool.size());
    hipMemcpy(after.data(), P, after.size() * sizeof(kv_t), hipMemcpyDeviceToHost);
    ok &= report("k_kvprep_paged_b flags=1 (skip_kv_write) preserves KV bytes",
                 memcmp(before.data(), after.data(), before.size() * sizeof(kv_t)) == 0);
    // Run again with flags=0 into a_qp1/a_rp1 and confirm Q/R are bit-identical
    ppa.a.qp_off = a_qp1; ppa.a.rp_off = a_rp1; ppa.flags = 0;
    hipMemcpy(ppargs, &ppa, sizeof ppa, hipMemcpyHostToDevice);
    hipModuleLaunchKernel(fn((const void *) k_kvprep_paged_b), T, NKV, 1, 128, 1, 1, 0, nullptr, ka0, nullptr);
    hipDeviceSynchronize();
    hipMemcpy(ah.data(), A, a_tot * 4, hipMemcpyDeviceToHost);
    const bool qr_eq = memcmp(&ah[a_qp0], &ah[a_qp1], T * NH * HD * 4) == 0 &&
                       memcmp(&ah[a_rp0], &ah[a_rp1], T * NH * NREL * 4) == 0;
    ok &= report("k_kvprep_paged_b skip_kv_write produces bit-identical Q/R", qr_eq);

    // k_attn_b_paged min_kpos: page 0 & 1 unmapped (0xffffffff) in bad_pt; min_kpos = 64 must not touch them
    std::vector<uint> bad_pt = src_pt;
    bad_pt[0] = 0xffffffffu; bad_pt[1] = 0xffffffffu;
    void * BPT = dev_alloc(bad_pt.size() * 4);
    hipMemcpy(BPT, bad_pt.data(), bad_pt.size() * 4, hipMemcpyHostToDevice);
    AttnBArgs ba{};
    ba.T = T; ba.p0 = p0; ba.window = EXT; ba.qp_off = a_qp0; ba.rp_off = a_rp0;
    ba.sink_off = a_sink; ba.gate_off = a_gate; ba.out_off = a_out0;
    ba.relbias_w = (NH * HD + NH * NREL + 2 * NKV * HD * 4) * 4;
    PagedBAttnArgs bpa{}; bpa.a = ba; bpa.n_pages = n_pages; bpa.slot = 0; bpa.pt_wrap = 0; bpa.min_kpos = p0;
    void * bpargs = dev_alloc(sizeof bpa);
    hipMemcpy(bpargs, &bpa, sizeof bpa, hipMemcpyHostToDevice);
    void * aa0[9] = {&zero, &PB, &A, &P, &zero, &bpargs, &zero, &zero, &BPT};
    hipModuleLaunchKernel(fn((const void *) k_attn_b_paged), (T + 7) / 8, NKV, 1, 128, 1, 1, 0, nullptr, aa0, nullptr);
    // Compare against a shifted-to-0 reference where page 0 holds the same keys (p0=0, min_kpos=0)
    std::vector<uint> ref_pt(8, 0xffffffffu);
    ref_pt[0] = src_pt[2];
    void * RPT = dev_alloc(ref_pt.size() * 4);
    hipMemcpy(RPT, ref_pt.data(), ref_pt.size() * 4, hipMemcpyHostToDevice);
    bpa.a.p0 = 0; bpa.a.out_off = a_out1; bpa.min_kpos = 0;
    hipMemcpy(bpargs, &bpa, sizeof bpa, hipMemcpyHostToDevice);
    void * aa1[9] = {&zero, &PB, &A, &P, &zero, &bpargs, &zero, &zero, &RPT};
    hipModuleLaunchKernel(fn((const void *) k_attn_b_paged), (T + 7) / 8, NKV, 1, 128, 1, 1, 0, nullptr, aa1, nullptr);
    if (hipDeviceSynchronize() || hipGetLastError()) {
        printf("  k_attn_b_paged min_kpos error: %s\n", hipGetErrorString(hipGetLastError()));
        return false;
    }
    hipMemcpy(ah.data(), A, a_tot * 4, hipMemcpyDeviceToHost);
    ok &= report("k_attn_b_paged min_kpos clamps keys cleanly (bit-identical to p0=0)",
                 memcmp(&ah[a_out0], &ah[a_out1], T * NH * HD * 4) == 0);

    hipFree(P); hipFree(SPT); hipFree(DPT); hipFree(rargs);
    hipFree(PB); hipFree(A); hipFree(CS); hipFree(ppargs); hipFree(BPT); hipFree(RPT); hipFree(bpargs);
    return ok;
}

// ------------------------------------------------------------------------------------------------
// Phase 3c packed prefill kernels: k_packed_kvprep_b, k_packed_state_upd, k_attn_b_packed,
// k_packed_postconv_b against their single-stream paged counterparts, bit for bit (fp16 & -DKV8).
static bool test_packed_prefill() {
    printf("packed prefill: kvprep, state_upd, attn, postconv vs single-stream\n");
    const uint n_seqs = 3;
    const uint seg_seq[3] = {2, 0, 1};        // non-trivial order of stream slots
    const uint seg_p0[3]  = {96, 0, 35};
    const uint seg_len[3] = {13, 7, 20};      // partial 8-token query tiles + cross-page boundaries
    const uint T = seg_len[0] + seg_len[1] + seg_len[2];
    const uint seg_t0[3] = {0, seg_len[0], seg_len[0] + seg_len[1]};
    const uint n_pages = 32, pt_stride = 16;
    const uint cs_stride = (2 * NKV * HD + 2 * E) * 3;
    const size_t NH2 = NH * HD;

    // Arena offsets for T tokens
    const size_t q_off = 0, k_off = q_off + T * NH2, v_off = k_off + T * NKV * HD, r_off = v_off + T * NKV * HD;
    const size_t qp_off = r_off + T * NH * NREL;
    const size_t rp_off = qp_off + T * NH2;
    const size_t gate_off = rp_off + T * NH * NREL;
    const size_t sink_off = gate_off + T * NH2;
    const size_t out_off = sink_off + T * NH;
    const size_t woy_off = out_off + T * NH2;
    const size_t res_off = woy_off + T * E;
    const size_t pc_out_off = res_off + T * E;
    const size_t a_floats = pc_out_off + T * E;

    std::vector<float> A0(a_floats, 0.0f);
    for (size_t i = 0; i < T * NH2; i++) { A0[q_off + i] = frnd(); A0[gate_off + i] = frnd(); }
    for (size_t i = 0; i < T * NKV * HD; i++) { A0[k_off + i] = frnd(); A0[v_off + i] = frnd(); }
    for (size_t i = 0; i < T * NH * NREL; i++) A0[r_off + i] = frnd();
    for (size_t i = 0; i < T * NH; i++) A0[sink_off + i] = frnd();
    for (size_t i = 0; i < T * E; i++) { A0[woy_off + i] = frnd(); A0[res_off + i] = frnd(); }

    const uint qclip_w = 0, relclip_w = (uint) (NH2 * 4), relbias_w = (uint) ((NH2 + NH * NREL) * 4);
    const size_t conv0 = NH2 + NH * NREL + EXT * NREL;
    const uint kconv_w = (uint) (conv0 * 4);
    const uint vconv_w = (uint) ((conv0 + NKV * HD * 4) * 4);
    const uint pconv_w = (uint) ((conv0 + 2 * NKV * HD * 4) * 4);
    std::vector<float> PB(conv0 + 2 * NKV * HD * 4 + E * 4 + 8, 0.0f);
    for (size_t i = 0; i < NH2; i++) PB[i] = 0.5f + 0.5f * fabs(frnd());
    for (size_t i = 0; i < (size_t) NH * NREL; i++) PB[NH2 + i] = 0.5f + 0.5f * fabs(frnd());
    for (size_t i = 0; i < (size_t) EXT * NREL; i++) PB[NH2 + NH * NREL + i] = 0.3f * frnd();
    for (size_t i = conv0; i < PB.size(); i++) PB[i] = frnd();

    std::vector<float> CS0((size_t) n_seqs * cs_stride, 0.0f);
    for (size_t i = 0; i < CS0.size(); i++) CS0[i] = frnd();

    // Disjoint physical pages for each sequence in the shared pool
    std::vector<uint> PT((size_t) n_seqs * pt_stride, 0xFFFFFFFFu);
    uint next_pid = 0;
    for (uint s = 0; s < n_seqs; s++) {
        const uint seq = seg_seq[s];
        const uint last_pg = (seg_p0[s] + seg_len[s] - 1) / 32;
        for (uint pg = 0; pg <= last_pg; pg++) PT[seq * pt_stride + pg] = next_pid++;
    }
    std::vector<kv_t> pool0((size_t) n_pages * 2 * NKV * 32 * HD, (kv_t) 0);
    for (size_t i = 0; i < pool0.size(); i++) pool0[i] = (kv_t) ((int) (rnd() % 255u) - 127);

    // Build META buffer for packed kernels
    std::vector<uint> meta;
    const uint tok_seg_off = (uint) meta.size();
    for (uint s = 0; s < n_seqs; s++) for (uint j = 0; j < seg_len[s]; j++) meta.push_back(s);
    const uint seg_seq_off = (uint) meta.size();
    for (uint s = 0; s < n_seqs; s++) meta.push_back(seg_seq[s]);
    const uint seg_t0_off = (uint) meta.size();
    for (uint s = 0; s < n_seqs; s++) meta.push_back(seg_t0[s]);
    const uint seg_len_off = (uint) meta.size();
    for (uint s = 0; s < n_seqs; s++) meta.push_back(seg_len[s]);
    const uint seg_p0_off = (uint) meta.size();
    for (uint s = 0; s < n_seqs; s++) meta.push_back(seg_p0[s]);
    const uint qtiles_off = (uint) meta.size();
    uint n_qtiles = 0;
    for (uint s = 0; s < n_seqs; s++) {
        for (uint q = 0; q < seg_len[s]; q += AQT) {
            const uint nq = std::min((uint) AQT, seg_len[s] - q);
            meta.push_back(seg_seq[s]);
            meta.push_back(seg_t0[s] + q);
            meta.push_back(seg_p0[s] + q);
            meta.push_back(nq);
            n_qtiles++;
        }
    }

    void * PBd = dev_alloc(PB.size() * 4), * Ad = dev_alloc(A0.size() * 4), * KVd = dev_alloc(pool0.size() * sizeof(kv_t));
    void * CSd = dev_alloc(CS0.size() * 4), * PTd = dev_alloc(PT.size() * 4), * METAd = dev_alloc(meta.size() * 4);
    hipMemcpy(PBd, PB.data(), PB.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(PTd, PT.data(), PT.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(METAd, meta.data(), meta.size() * 4, hipMemcpyHostToDevice);
    void * zero = nullptr;

    // ---- Reference: run single-stream paged kernels on each segment separately
    std::vector<float> Aref = A0, CSref = CS0;
    std::vector<kv_t> KVref = pool0;
    hipMemcpy(KVd, pool0.data(), pool0.size() * sizeof(kv_t), hipMemcpyHostToDevice);
    hipMemcpy(CSd, CS0.data(), CS0.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(Ad, A0.data(), A0.size() * 4, hipMemcpyHostToDevice);
    for (uint s = 0; s < n_seqs; s++) {
        const uint seq = seg_seq[s], t0 = seg_t0[s], len = seg_len[s], p0 = seg_p0[s];
        void * pt_s = (char *) PTd + (size_t) seq * pt_stride * 4;
        PagedPrepArgs pa{};
        pa.a.T = len; pa.a.p0 = p0; pa.a.cs_off = seq * cs_stride;
        pa.a.q_off = (uint) (q_off + t0 * NH2); pa.a.k_off = (uint) (k_off + t0 * NKV * HD);
        pa.a.v_off = (uint) (v_off + t0 * NKV * HD); pa.a.r_off = (uint) (r_off + t0 * NH * NREL);
        pa.a.kdyn_off = -1; pa.a.vdyn_off = -1;
        pa.a.qp_off = (uint) (qp_off + t0 * NH2); pa.a.rp_off = (uint) (rp_off + t0 * NH * NREL);
        pa.a.qhalf = 0; pa.a.kconv_w = kconv_w; pa.a.vconv_w = vconv_w; pa.a.qclip_w = qclip_w; pa.a.relclip_w = relclip_w;
        pa.a.log_alpha = 0.25f; pa.a.log_floor = 128.0f; pa.a.is_full = 1;
        pa.n_pages = n_pages; pa.slot = 0; pa.pt_wrap = 0;
        void * dpa = dev_alloc(sizeof pa); hipMemcpy(dpa, &pa, sizeof pa, hipMemcpyHostToDevice);
        void * a9[9] = {&zero, &PBd, &Ad, &KVd, &CSd, &dpa, &zero, &zero, &pt_s};
        hipModuleLaunchKernel(fn((const void *) k_kvprep_paged_b), len, NKV, 1, 128, 1, 1, 0, nullptr, a9, nullptr);

        StateArgs su{}; su.x_off = pa.a.k_off; su.ldx = NKV * HD; su.cs_off = seq * cs_stride; su.nch = NKV * HD; su.T = len;
        void * dsu = dev_alloc(sizeof su); hipMemcpy(dsu, &su, sizeof su, hipMemcpyHostToDevice);
        void * a6[6] = {&zero, &PBd, &Ad, &KVd, &CSd, &dsu};
        hipModuleLaunchKernel(fn((const void *) k_state_upd), NKV * HD / 256, 1, 1, 256, 1, 1, 0, nullptr, a6, nullptr);
        su.x_off = pa.a.v_off; su.cs_off = seq * cs_stride + NKV * HD * 3;
        hipMemcpy(dsu, &su, sizeof su, hipMemcpyHostToDevice);
        hipModuleLaunchKernel(fn((const void *) k_state_upd), NKV * HD / 256, 1, 1, 256, 1, 1, 0, nullptr, a6, nullptr);

        PagedBAttnArgs ba{};
        ba.a.T = len; ba.a.p0 = p0; ba.a.window = 0;
        ba.a.qp_off = pa.a.qp_off; ba.a.rp_off = pa.a.rp_off;
        ba.a.sink_off = (uint) (sink_off + t0 * NH); ba.a.gate_off = (uint) (gate_off + t0 * NH2);
        ba.a.out_off = (uint) (out_off + t0 * NH2); ba.a.relbias_w = relbias_w;
        ba.n_pages = n_pages; ba.slot = 0; ba.pt_wrap = 0;
        void * dba = dev_alloc(sizeof ba); hipMemcpy(dba, &ba, sizeof ba, hipMemcpyHostToDevice);
        void * aa9[9] = {&zero, &PBd, &Ad, &KVd, &CSd, &dba, &zero, &zero, &pt_s};
        hipModuleLaunchKernel(fn((const void *) k_attn_b_paged), (len + 7) / 8, NKV, 1, 128, 1, 1, 0, nullptr, aa9, nullptr);

        ConvBArgs cv{};
        cv.y_off = (uint) (woy_off + t0 * E); cv.ldy = E;
        cv.res_off = (uint) (res_off + t0 * E); cv.out_off = (uint) (pc_out_off + t0 * E);
        cv.cs_off = seq * cs_stride + 2 * NKV * HD * 3; cv.convw_off = pconv_w; cv.has_res = 1;
        void * dcv = dev_alloc(sizeof cv); hipMemcpy(dcv, &cv, sizeof cv, hipMemcpyHostToDevice);
        void * ac6[6] = {&zero, &PBd, &Ad, &KVd, &CSd, &dcv};
        hipModuleLaunchKernel(fn((const void *) k_postconv_b), E / 256, len, 1, 256, 1, 1, 0, nullptr, ac6, nullptr);

        su.x_off = cv.y_off; su.ldx = E; su.cs_off = cv.cs_off; su.nch = E; su.T = len;
        hipMemcpy(dsu, &su, sizeof su, hipMemcpyHostToDevice);
        hipModuleLaunchKernel(fn((const void *) k_state_upd), E / 256, 1, 1, 256, 1, 1, 0, nullptr, a6, nullptr);
        hipDeviceSynchronize();
        hipFree(dpa); hipFree(dsu); hipFree(dba); hipFree(dcv);
    }
    hipMemcpy(Aref.data(), Ad, A0.size() * 4, hipMemcpyDeviceToHost);
    hipMemcpy(CSref.data(), CSd, CS0.size() * 4, hipMemcpyDeviceToHost);
    hipMemcpy(KVref.data(), KVd, pool0.size() * sizeof(kv_t), hipMemcpyDeviceToHost);

    // ---- Packed: one dispatch per kernel over all 3 segments at once
    hipMemcpy(Ad, A0.data(), A0.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(CSd, CS0.data(), CS0.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(KVd, pool0.data(), pool0.size() * sizeof(kv_t), hipMemcpyHostToDevice);

    PackedKvPrepArgs pka{};
    pka.a.T = T; pka.a.cs_off = 0;
    pka.a.q_off = (uint) q_off; pka.a.k_off = (uint) k_off; pka.a.v_off = (uint) v_off; pka.a.r_off = (uint) r_off;
    pka.a.kdyn_off = -1; pka.a.vdyn_off = -1;
    pka.a.qp_off = (uint) qp_off; pka.a.rp_off = (uint) rp_off; pka.a.qhalf = 0;
    pka.a.kconv_w = kconv_w; pka.a.vconv_w = vconv_w; pka.a.qclip_w = qclip_w; pka.a.relclip_w = relclip_w;
    pka.a.log_alpha = 0.25f; pka.a.log_floor = 128.0f; pka.a.is_full = 1;
    pka.n_pages = n_pages; pka.slot = 0; pka.pt_wrap = 0; pka.cs_stride = cs_stride;
    pka.pt_base = 0; pka.pt_stride = pt_stride;
    pka.tok_seg_off = tok_seg_off; pka.seg_seq_off = seg_seq_off; pka.seg_t0_off = seg_t0_off; pka.seg_p0_off = seg_p0_off;
    void * dpka = dev_alloc(sizeof pka); hipMemcpy(dpka, &pka, sizeof pka, hipMemcpyHostToDevice);
    void * pk10[10] = {&zero, &PBd, &Ad, &KVd, &CSd, &dpka, &zero, &zero, &PTd, &METAd};
    hipModuleLaunchKernel(fn((const void *) k_packed_kvprep_b), T, NKV, 1, 128, 1, 1, 0, nullptr, pk10, nullptr);

    PackedStateArgs psa{};
    psa.a.x_off = (uint) k_off; psa.a.ldx = NKV * HD; psa.a.cs_off = 0; psa.a.nch = NKV * HD;
    psa.cs_stride = cs_stride; psa.seg_seq_off = seg_seq_off; psa.seg_t0_off = seg_t0_off; psa.seg_len_off = seg_len_off;
    void * dpsa = dev_alloc(sizeof psa); hipMemcpy(dpsa, &psa, sizeof psa, hipMemcpyHostToDevice);
    void * ps9[9] = {&zero, &PBd, &Ad, &KVd, &CSd, &dpsa, &zero, &zero, &METAd};
    hipModuleLaunchKernel(fn((const void *) k_packed_state_upd), NKV * HD / 256, n_seqs, 1, 256, 1, 1, 0, nullptr, ps9, nullptr);
    psa.a.x_off = (uint) v_off; psa.a.cs_off = NKV * HD * 3;
    hipMemcpy(dpsa, &psa, sizeof psa, hipMemcpyHostToDevice);
    hipModuleLaunchKernel(fn((const void *) k_packed_state_upd), NKV * HD / 256, n_seqs, 1, 256, 1, 1, 0, nullptr, ps9, nullptr);

    PackedBAttnArgs pba{};
    pba.a.window = 0; pba.a.qp_off = (uint) qp_off; pba.a.rp_off = (uint) rp_off;
    pba.a.sink_off = (uint) sink_off; pba.a.gate_off = (uint) gate_off; pba.a.out_off = (uint) out_off;
    pba.a.relbias_w = relbias_w;
    pba.n_pages = n_pages; pba.slot = 0; pba.pt_wrap = 0;
    pba.pt_base = 0; pba.pt_stride = pt_stride; pba.qtiles_off = qtiles_off;
    void * dpba = dev_alloc(sizeof pba); hipMemcpy(dpba, &pba, sizeof pba, hipMemcpyHostToDevice);
    void * pa10[10] = {&zero, &PBd, &Ad, &KVd, &CSd, &dpba, &zero, &zero, &PTd, &METAd};
    hipModuleLaunchKernel(fn((const void *) k_attn_b_packed), n_qtiles, NKV, 1, 128, 1, 1, 0, nullptr, pa10, nullptr);

    PackedPostConvArgs ppc{};
    ppc.a.y_off = (uint) woy_off; ppc.a.ldy = E; ppc.a.res_off = (uint) res_off; ppc.a.out_off = (uint) pc_out_off;
    ppc.a.cs_off = 2 * NKV * HD * 3; ppc.a.convw_off = pconv_w; ppc.a.has_res = 1;
    ppc.cs_stride = cs_stride; ppc.tok_seg_off = tok_seg_off; ppc.seg_seq_off = seg_seq_off; ppc.seg_t0_off = seg_t0_off;
    void * dppc = dev_alloc(sizeof ppc); hipMemcpy(dppc, &ppc, sizeof ppc, hipMemcpyHostToDevice);
    void * pc9[9] = {&zero, &PBd, &Ad, &KVd, &CSd, &dppc, &zero, &zero, &METAd};
    hipModuleLaunchKernel(fn((const void *) k_packed_postconv_b), E / 256, T, 1, 256, 1, 1, 0, nullptr, pc9, nullptr);

    psa.a.x_off = (uint) woy_off; psa.a.ldx = E; psa.a.cs_off = 2 * NKV * HD * 3; psa.a.nch = E;
    hipMemcpy(dpsa, &psa, sizeof psa, hipMemcpyHostToDevice);
    hipModuleLaunchKernel(fn((const void *) k_packed_state_upd), E / 256, n_seqs, 1, 256, 1, 1, 0, nullptr, ps9, nullptr);

    if (hipDeviceSynchronize() || hipGetLastError()) { printf("  packed kernel error: %s\n", hipGetErrorString(hipGetLastError())); return false; }

    std::vector<float> Agot(A0.size()), CSgot(CS0.size());
    std::vector<kv_t> KVgot(pool0.size());
    hipMemcpy(Agot.data(), Ad, A0.size() * 4, hipMemcpyDeviceToHost);
    hipMemcpy(CSgot.data(), CSd, CS0.size() * 4, hipMemcpyDeviceToHost);
    hipMemcpy(KVgot.data(), KVd, pool0.size() * sizeof(kv_t), hipMemcpyDeviceToHost);

    bool ok = true;
    ok &= report("k_packed_kvprep_b Q/R bit-identical",
                 memcmp(Agot.data() + qp_off, Aref.data() + qp_off, T * NH2 * 4) == 0
                 && memcmp(Agot.data() + rp_off, Aref.data() + rp_off, T * NH * NREL * 4) == 0);
    ok &= report("k_packed_kvprep_b written K/V pages byte-identical", KVgot == KVref);
    ok &= report("k_attn_b_packed output bit-identical",
                 memcmp(Agot.data() + out_off, Aref.data() + out_off, T * NH2 * 4) == 0);
    ok &= report("k_packed_postconv_b output bit-identical",
                 memcmp(Agot.data() + pc_out_off, Aref.data() + pc_out_off, T * E * 4) == 0);
    ok &= report("k_packed_state_upd conv state bit-identical",
                 memcmp(CSgot.data(), CSref.data(), CS0.size() * 4) == 0);

    hipFree(PBd); hipFree(Ad); hipFree(KVd); hipFree(CSd); hipFree(PTd); hipFree(METAd);
    hipFree(dpka); hipFree(dpsa); hipFree(dpba); hipFree(dppc);
    return ok;
}

// ------------------------------------------------------------------------------------------------
// Phase 3c batched GPU argmax (k_argmax_b1/b2) and exact top-k/top-p sampler (k_topk_b/k_sample_topk_b).
static uint cpu_sample_ref(const std::vector<float> & lg, float temp, uint top_k, float top_p, float softcap, ulong & state) {
    const uint n = (uint) lg.size();
    const uint K = std::min(std::max(top_k, 1u), std::min(n, (uint) SAMPLE_MAX_K));
    std::vector<std::pair<float, uint>> v(n);
    for (uint i = 0; i < n; i++) v[i] = {lg[i], i};
    std::partial_sort(v.begin(), v.begin() + K, v.end(), [](const auto & a, const auto & b) {
        return (a.first > b.first) || (a.first == b.first && a.second < b.second);
    });
    if (temp <= 0.0f || K == 1u) return v[0].second;
    std::vector<float> p(K);
    for (uint i = 0; i < K; i++) {
        float x = v[i].first;
        if (softcap > 0.0f) x = softcap * tanhf(x / softcap);
        p[i] = x / temp;
    }
    const float mx = p[0];
    float sum = 0.0f;
    for (uint i = 0; i < K; i++) { p[i] = expf(p[i] - mx); sum += p[i]; }
    float cum = 0.0f, total = 0.0f;
    uint cut = K;
    for (uint i = 0; i < K; i++) {
        p[i] /= sum;
        cum += p[i];
        total += p[i];
        if (cum >= top_p) { cut = i + 1u; break; }
    }
    state += 0x9E3779B97F4A7C15ull;
    ulong z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    float r = float(z >> 40) / float(1u << 24) * total;
    for (uint i = 0; i < cut; i++) { r -= p[i]; if (r <= 0.0f) return v[i].second; }
    return v[cut - 1u].second;
}

static bool test_gpu_sampling() {
    printf("batched GPU argmax & top-k/top-p sampling vs CPU reference\n");
    const uint B = 4, V = 201024;
    const uint part_off = V, topk_off = V + 512, stride = V + 1024;
    std::vector<float> A((size_t) B * stride, 0.0f);
    std::vector<std::vector<float>> lgs(B, std::vector<float>(V));
    for (uint b = 0; b < B; b++) {
        for (uint i = 0; i < V; i++) {
            float x = (b == 3 && i < 400) ? 5.0f : (frnd() * 8.0f);  // stream 3 tests >256 exact bit-equal ties!
            if (b == 0 && (i == 12345 || i == 99999)) x = 25.0f;     // stream 0 tests exact tie-break (lowest id wins)
            lgs[b][i] = x;
            A[(size_t) b * stride + i] = x;
        }
    }
    void * Ad = dev_alloc(A.size() * 4), * TOKSd = dev_alloc(64 * 4), * RNGd = dev_alloc(B * 8);
    hipMemcpy(Ad, A.data(), A.size() * 4, hipMemcpyHostToDevice);
    std::vector<ulong> rng_init = {0x1111ull, 0x2222ull, 0x3333ull, 0x4444ull};
    std::vector<ulong> rng_cpu = rng_init;
    hipMemcpy(RNGd, rng_init.data(), B * 8, hipMemcpyHostToDevice);
    void * zero = nullptr;

    // 1. Batched argmax
    ArgmaxBatchArgs am{};
    am.logits_off = 0; am.n = V; am.part_off = part_off; am.nparts = 128;
    am.tstride = stride; am.ntok = B; am.compact_off = 32;
    for (uint b = 0; b < B; b++) am.out_idx[b] = b * 4 + 1;
    void * dam = dev_alloc(sizeof am); hipMemcpy(dam, &am, sizeof am, hipMemcpyHostToDevice);
    void * a6[6] = {&zero, &zero, &Ad, &zero, &zero, &dam};
    void * a7[7] = {&zero, &zero, &Ad, &zero, &zero, &dam, &TOKSd};
    hipModuleLaunchKernel(fn((const void *) k_argmax_b1), 128, B, 1, 1024, 1, 1, 0, nullptr, a6, nullptr);
    hipModuleLaunchKernel(fn((const void *) k_argmax_b2), B, 1, 1, 32, 1, 1, 0, nullptr, a7, nullptr);
    hipDeviceSynchronize();
    std::vector<int> toks(64, -1);
    hipMemcpy(toks.data(), TOKSd, 64 * 4, hipMemcpyDeviceToHost);
    bool am_ok = true;
    for (uint b = 0; b < B; b++) {
        ulong dummy = 0;
        uint want = cpu_sample_ref(lgs[b], 0.0f, 1, 1.0f, 0.0f, dummy);
        if ((uint) toks[am.out_idx[b]] != want || (uint) toks[am.compact_off + b] != want) am_ok = false;
    }
    bool ok = report("k_argmax_b1/b2 matches CPU argmax (incl. tie-break)", am_ok);

    // 2. GPU top-k + top-p sampling
    const float temps[4] = {0.0f, 0.7f, 1.0f, 0.9f};
    const uint  topks[4] = {1u, 40u, 64u, 64u};
    const float topps[4] = {1.0f, 0.9f, 0.95f, 0.95f};
    TopkLogitsBArgs tk{};
    tk.logits_off = 0; tk.n = V; tk.topk_off = topk_off; tk.tstride = stride; tk.ntok = B;
    for (uint b = 0; b < B; b++) tk.top_k[b] = topks[b];
    void * dtk = dev_alloc(sizeof tk); hipMemcpy(dtk, &tk, sizeof tk, hipMemcpyHostToDevice);
    void * atk6[6] = {&zero, &zero, &Ad, &zero, &zero, &dtk};
    hipModuleLaunchKernel(fn((const void *) k_topk_logits_b), B, 1, 1, 256, 1, 1, 0, nullptr, atk6, nullptr);

    SampleBatchArgs sa{};
    sa.topk_off = topk_off; sa.tstride = stride; sa.ntok = B; sa.compact_off = 40; sa.softcap = 30.0f;
    for (uint b = 0; b < B; b++) {
        sa.s[b] = SampleStream{temps[b], topps[b], topks[b], b * 4 + 2, b, 0};
    }
    void * dsa = dev_alloc(sizeof sa); hipMemcpy(dsa, &sa, sizeof sa, hipMemcpyHostToDevice);
    void * as9[9] = {&zero, &zero, &Ad, &zero, &zero, &dsa, &TOKSd, &zero, &RNGd};
    hipModuleLaunchKernel(fn((const void *) k_sample_topk_b), B, 1, 1, 128, 1, 1, 0, nullptr, as9, nullptr);
    if (hipDeviceSynchronize() || hipGetLastError()) { printf("  sampling kernel error: %s\n", hipGetErrorString(hipGetLastError())); return false; }

    hipMemcpy(toks.data(), TOKSd, 64 * 4, hipMemcpyDeviceToHost);
    std::vector<ulong> rng_gpu(B);
    hipMemcpy(rng_gpu.data(), RNGd, B * 8, hipMemcpyDeviceToHost);
    bool samp_ok = true;
    for (uint b = 0; b < B; b++) {
        uint want = cpu_sample_ref(lgs[b], temps[b], topks[b], topps[b], sa.softcap, rng_cpu[b]);
        if ((uint) toks[sa.s[b].out_idx] != want || (uint) toks[sa.compact_off + b] != want || rng_gpu[b] != rng_cpu[b]) {
            printf("    stream %u mismatch: gpu=%d compact=%d cpu=%u\n", b, toks[sa.s[b].out_idx], toks[sa.compact_off + b], want);
            samp_ok = false;
        }
    }
    ok &= report("k_topk_b + k_sample_topk_b matches CPU SplitMix64 ref", samp_ok);

    hipFree(Ad); hipFree(TOKSd); hipFree(RNGd); hipFree(dam); hipFree(dtk); hipFree(dsa);
    return ok;
}

// ------------------------------------------------------------------------------------------------
// GQA-packed shared-KV verify attention (`k_attn_verify_gqa`, `k_attn_verify_kv4_gqa`, `k_attn_verify_combine`)
// parity against `k_attn_paged_b` and `k_attn_paged_kv4_b` (both nsplit=1 and nsplit>1, SWA & Full, non-zero slice0).
static bool test_verify_gqa() {
    printf("GQA-packed shared-KV verify attention vs k_attn_paged[_kv4]_b\n");
    bool ok = true;
    const uint n_pages = 64, slot = 0, ntok = 6, slice0 = 2;
    const uint max_slices = slice0 + ntok;
    const uint tstride = 262144; // plenty of room for q, rel, sink, gate, out, part (24*8*130=24960)
    const uint q_off = 0, r_off = q_off + NH * HD, sink_off = r_off + NH * NREL;
    const uint gate_off = sink_off + 64, out_off = gate_off + NH * HD, part_off = out_off + NH * HD;

    // Parameter block (qclip, relclip, relbias)
    const uint qclip_w = 0;
    const uint relclip_w = qclip_w + NH * HD * 4;
    const uint relbias_w = relclip_w + NH * NREL * 4;
    const size_t pb_bytes = relbias_w + EXT * NREL * 4;
    std::vector<float> pb(pb_bytes / 4);
    for (size_t i = 0; i < pb.size(); i++) pb[i] = frnd() * 0.5f;
    void * PBd = dev_alloc(pb_bytes);
    hipMemcpy(PBd, pb.data(), pb_bytes, hipMemcpyHostToDevice);

    // Arena inputs for all slices
    std::vector<float> A_in((size_t) max_slices * tstride, 0.0f);
    for (uint s = 0; s < max_slices; s++) {
        float * At = A_in.data() + (size_t) s * tstride;
        for (uint i = 0; i < NH * HD; i++) At[q_off + i] = frnd() * 0.5f;
        for (uint i = 0; i < NH * NREL; i++) At[r_off + i] = frnd() * 0.5f;
        for (uint i = 0; i < NH; i++) At[sink_off + i] = frnd() * 0.5f;
        for (uint i = 0; i < NH * HD; i++) At[gate_off + i] = frnd();
    }
    void * A_ref = dev_alloc(A_in.size() * 4);
    void * A_gqa = dev_alloc(A_in.size() * 4);
    void * CTRd = dev_alloc(1024 * 4);
    void * CSd = dev_alloc(256 * 4);
    void * izero = nullptr;

    // 1. FP16 / KV8 pool (SWA nsplit=1, SWA nsplit=8, Full nsplit=8)
    {
        const size_t pool_elems = (size_t) n_pages * 2 * NKV * 32 * HD;
        std::vector<kv_t> pool(pool_elems);
        for (size_t i = 0; i < pool_elems; i++) {
#ifdef KV8
            pool[i] = (kv_t) (int) (rnd() % 121u) - 60;
#else
            pool[i] = (h16) (frnd() * 0.25f);
#endif
        }
        void * KVd = dev_alloc(pool_elems * sizeof(kv_t));
        hipMemcpy(KVd, pool.data(), pool_elems * sizeof(kv_t), hipMemcpyHostToDevice);

        struct Case { uint pos0, pt_wrap, is_swa, kps_override; const char * name; };
        Case cases[] = {
            {20, 33, 1, 32, "fp16/kv8 SWA short (nsplit=1, slice0=2)"},
            {1100, 33, 1, 128, "fp16/kv8 SWA full window (nsplit=8, slice0=2)"},
            {510, 0, 0, 64, "fp16/kv8 Full 516 keys (nsplit=9, slice0=2)"},
        };
        for (const auto & c : cases) {
            std::vector<uint> pt(n_pages, 0);
            for (uint i = 0; i < n_pages; i++) pt[i] = (i * 7u + 3u) % n_pages;
            void * PTd = dev_alloc(n_pages * 4);
            hipMemcpy(PTd, pt.data(), n_pages * 4, hipMemcpyHostToDevice);

            hipMemcpy(A_ref, A_in.data(), A_in.size() * 4, hipMemcpyHostToDevice);
            hipMemcpy(A_gqa, A_in.data(), A_in.size() * 4, hipMemcpyHostToDevice);
            hipMemset(CTRd, 0, 1024 * 4);

            AttnArgs base{};
            base.q_off = q_off; base.r_off = r_off; base.sink_off = sink_off; base.part_off = part_off;
            base.qclip_w = qclip_w; base.relclip_w = relclip_w; base.relbias_w = relbias_w;
            base.gate_off = gate_off; base.out_off = out_off; base.istr = HD; base.noown = 1;
            base.kdyn_off = -1; base.vdyn_off = -1;

            // Reference: k_attn_paged_b over slices [slice0 .. slice0 + ntok) (shifted base pointer A_ref + slice0 * tstride)
            PagedAttnBArgs ba{};
            ba.pa.a = base; ba.pa.n_pages = n_pages; ba.pa.slot = slot; ba.pa.pt_wrap = c.pt_wrap;
            ba.ntok = ntok; ba.tstride = tstride; ba.cs_stride = 0; ba.pt_base = 0; ba.pt_stride = n_pages;
            uint maxsplit = 1;
            for (uint b = 0; b < ntok; b++) {
                uint pos = c.pos0 + b;
                uint fp = (c.is_swa && pos + 1 > EXT) ? (pos + 1 - EXT) : 0u;
                uint nk = pos + 1 - fp;
                uint kps = c.kps_override;
                uint nsp = (nk + kps - 1) / kps;
                ba.tok[b] = AttnTok{pos, nk, fp, kps, nsp, 0, c.is_swa ? 1.0f : (1.0f + 0.1f * logf(max(1.0f, float(pos + 1) / 128.0f))), (1u << 8), 0, b};
                if (nsp > maxsplit) maxsplit = nsp;
            }
            void * ba_d = dev_alloc(sizeof ba);
            hipMemcpy(ba_d, &ba, sizeof ba, hipMemcpyHostToDevice);
            void * A_ref_s = (float *) A_ref + (size_t) slice0 * tstride;
            void * ra[10] = {&izero, &PBd, &A_ref_s, &KVd, &CSd, &ba_d, &izero, &CTRd, &PTd, &PTd};
            hipError_t e1 = hipModuleLaunchKernel(fn((const void *) k_attn_paged_b), maxsplit, NKV, ntok, 128, 1, 1, 0, nullptr, ra, nullptr);

            // Candidate: k_attn_verify_gqa (+ k_attn_verify_combine if nsplit > 1)
            VerifyAttnArgs va{};
            va.a = base; va.n_pages = n_pages; va.slot = slot; va.pt_wrap = c.pt_wrap;
            va.pos0 = c.pos0; va.ntok = ntok; va.tstride = tstride; va.slice0 = slice0; va.is_kv4 = 0;
            for (uint b = 0; b < ntok; b++) {
                va.first_pos[b] = ba.tok[b].first_pos;
                va.tau[b] = ba.tok[b].tau;
            }
            va.first_pos_u = va.first_pos[0];
            va.nkeys_u = (c.pos0 + ntok) - va.first_pos_u;
            va.kps = c.kps_override;
            va.nsplit = (va.nkeys_u + va.kps - 1) / va.kps;
            void * va_d = dev_alloc(sizeof va);
            hipMemcpy(va_d, &va, sizeof va, hipMemcpyHostToDevice);
            void * ga[9] = {&izero, &PBd, &A_gqa, &KVd, &izero, &va_d, &izero, &izero, &PTd};
            hipError_t e2 = hipModuleLaunchKernel(fn((const void *) k_attn_verify_gqa), va.nsplit, NKV, 1, ntok * 32, 1, 1, 0, nullptr, ga, nullptr);
            hipError_t e3 = hipSuccess;
            if (va.nsplit > 1) {
                void * ca[6] = {&izero, &izero, &A_gqa, &izero, &izero, &va_d};
                e3 = hipModuleLaunchKernel(fn((const void *) k_attn_verify_combine), NH, ntok, 1, 32, 1, 1, 0, nullptr, ca, nullptr);
            }
            hipError_t err = hipDeviceSynchronize();
            if (e1 || e2 || e3 || err) { printf("    hip error: e1=%d e2=%d e3=%d sync=%s\n", (int)e1, (int)e2, (int)e3, hipGetErrorString(err)); ok = false; }

            std::vector<float> h_ref(A_in.size()), h_gqa(A_in.size());
            hipMemcpy(h_ref.data(), A_ref, A_in.size() * 4, hipMemcpyDeviceToHost);
            hipMemcpy(h_gqa.data(), A_gqa, A_in.size() * 4, hipMemcpyDeviceToHost);
            float max_d = 0.0f, max_mag = 0.0f;
            uint n_nan_r = 0, n_nan_g = 0;
            for (uint b = 0; b < ntok; b++) {
                const float * r0 = h_ref.data() + (size_t) (slice0 + b) * tstride + out_off;
                const float * g0 = h_gqa.data() + (size_t) (slice0 + b) * tstride + out_off;
                for (uint i = 0; i < NH * HD; i++) {
                    if (!std::isfinite(r0[i])) n_nan_r++;
                    if (!std::isfinite(g0[i])) n_nan_g++;
                    max_d = std::max(max_d, fabsf(r0[i] - g0[i]));
                    max_mag = std::max(max_mag, fabsf(r0[i]));
                }
            }
            const float * rs0 = h_ref.data() + (size_t) slice0 * tstride + out_off;
            const float * gs0 = h_gqa.data() + (size_t) slice0 * tstride + out_off;
            float tol = 1e-4f * std::max(1.0f, max_mag);
            if (n_nan_r || n_nan_g || max_mag < 1e-4f || max_d >= tol) {
                printf("    diag: r0=[%.4f,%.4f] g0=[%.4f,%.4f] nan_r=%u nan_g=%u\n", rs0[0], rs0[1], gs0[0], gs0[1], n_nan_r, n_nan_g);
            }
            char msg[160];
            snprintf(msg, sizeof msg, "%s (max_diff=%.2e, max_mag=%.2e)", c.name, max_d, max_mag);
            ok &= report(msg, n_nan_r == 0 && n_nan_g == 0 && max_mag > 1e-4f && max_d < tol);
            hipFree(PTd); hipFree(ba_d); hipFree(va_d);
        }
        hipFree(KVd);
    }

    // 2. WHT-KV4 pool (Full nsplit=1 and nsplit=9)
    {
        const size_t kv4_bytes = (size_t) n_pages * 2 * NKV * KV4_BLK_BYTES;
        std::vector<uchar> kv4(kv4_bytes);
        for (size_t blk = 0; blk < (size_t) n_pages * 2 * NKV; blk++) {
            uchar * p = kv4.data() + blk * KV4_BLK_BYTES;
            for (uint i = 0; i < KV4_BLK_WORDS_B; i++) p[i] = (uchar) (rnd() & 0xFFu);
            float * sc = (float *) (p + KV4_BLK_WORDS_B);
            for (uint r = 0; r < 32; r++) sc[r] = 0.02f + 0.03f * fabsf(frnd());
        }
        void * KV4d = dev_alloc(kv4_bytes);
        hipMemcpy(KV4d, kv4.data(), kv4_bytes, hipMemcpyHostToDevice);

        struct Case { uint pos0, kps_override; const char * name; };
        Case cases[] = {
            {20, 32, "WHT-KV4 Full short (nsplit=1, slice0=2)"},
            {510, 64, "WHT-KV4 Full 516 keys (nsplit=9, slice0=2)"},
        };
        for (const auto & c : cases) {
            std::vector<uint> pt(n_pages, 0);
            for (uint i = 0; i < n_pages; i++) pt[i] = (i * 5u + 1u) % n_pages;
            void * PTd = dev_alloc(n_pages * 4);
            hipMemcpy(PTd, pt.data(), n_pages * 4, hipMemcpyHostToDevice);

            hipMemcpy(A_ref, A_in.data(), A_in.size() * 4, hipMemcpyHostToDevice);
            hipMemcpy(A_gqa, A_in.data(), A_in.size() * 4, hipMemcpyHostToDevice);
            hipMemset(CTRd, 0, 1024 * 4);

            AttnArgs base{};
            base.q_off = q_off; base.r_off = r_off; base.sink_off = sink_off; base.part_off = part_off;
            base.qclip_w = qclip_w; base.relclip_w = relclip_w; base.relbias_w = relbias_w;
            base.gate_off = gate_off; base.out_off = out_off; base.istr = HD; base.noown = 1;
            base.kdyn_off = -1; base.vdyn_off = -1;

            PagedAttnBArgs ba{};
            ba.pa.a = base; ba.pa.n_pages = n_pages; ba.pa.slot = slot; ba.pa.pt_wrap = 0;
            ba.ntok = ntok; ba.tstride = tstride; ba.cs_stride = 0; ba.pt_base = 0; ba.pt_stride = n_pages;
            uint maxsplit = 1;
            for (uint b = 0; b < ntok; b++) {
                uint pos = c.pos0 + b;
                uint nk = pos + 1;
                uint kps = c.kps_override;
                uint nsp = (nk + kps - 1) / kps;
                ba.tok[b] = AttnTok{pos, nk, 0, kps, nsp, 0, 1.0f + 0.1f * logf(max(1.0f, float(pos + 1) / 128.0f)), (1u << 8), 0, b};
                if (nsp > maxsplit) maxsplit = nsp;
            }
            void * ba_d = dev_alloc(sizeof ba);
            hipMemcpy(ba_d, &ba, sizeof ba, hipMemcpyHostToDevice);
            void * A_ref_s = (float *) A_ref + (size_t) slice0 * tstride;
            void * ra[10] = {&izero, &PBd, &A_ref_s, &KV4d, &CSd, &ba_d, &izero, &CTRd, &PTd, &PTd};
            hipModuleLaunchKernel(fn((const void *) k_attn_paged_kv4_b), maxsplit, NKV, ntok, 128, 1, 1, 0, nullptr, ra, nullptr);

            VerifyAttnArgs va{};
            va.a = base; va.n_pages = n_pages; va.slot = slot; va.pt_wrap = 0;
            va.pos0 = c.pos0; va.ntok = ntok; va.tstride = tstride; va.slice0 = slice0; va.is_kv4 = 1;
            for (uint b = 0; b < ntok; b++) {
                va.first_pos[b] = 0;
                va.tau[b] = ba.tok[b].tau;
            }
            va.first_pos_u = 0;
            va.nkeys_u = c.pos0 + ntok;
            va.kps = c.kps_override;
            va.nsplit = (va.nkeys_u + va.kps - 1) / va.kps;
            void * va_d = dev_alloc(sizeof va);
            hipMemcpy(va_d, &va, sizeof va, hipMemcpyHostToDevice);
            void * ga[9] = {&izero, &PBd, &A_gqa, &KV4d, &izero, &va_d, &izero, &izero, &PTd};
            hipModuleLaunchKernel(fn((const void *) k_attn_verify_kv4_gqa), va.nsplit, NKV, 1, ntok * 32, 1, 1, 0, nullptr, ga, nullptr);
            if (va.nsplit > 1) {
                void * ca[6] = {&izero, &izero, &A_gqa, &izero, &izero, &va_d};
                hipModuleLaunchKernel(fn((const void *) k_attn_verify_combine), NH, ntok, 1, 32, 1, 1, 0, nullptr, ca, nullptr);
            }
            hipError_t err = hipDeviceSynchronize();
            if (err) { printf("    hip error: %s\n", hipGetErrorString(err)); ok = false; }

            std::vector<float> h_ref(A_in.size()), h_gqa(A_in.size());
            hipMemcpy(h_ref.data(), A_ref, A_in.size() * 4, hipMemcpyDeviceToHost);
            hipMemcpy(h_gqa.data(), A_gqa, A_in.size() * 4, hipMemcpyDeviceToHost);
            float max_d = 0.0f, max_mag = 0.0f;
            for (uint b = 0; b < ntok; b++) {
                const float * r0 = h_ref.data() + (size_t) (slice0 + b) * tstride + out_off;
                const float * g0 = h_gqa.data() + (size_t) (slice0 + b) * tstride + out_off;
                for (uint i = 0; i < NH * HD; i++) {
                    max_d = std::max(max_d, fabsf(r0[i] - g0[i]));
                    max_mag = std::max(max_mag, fabsf(r0[i]));
                }
            }
            char msg[160];
            snprintf(msg, sizeof msg, "%s (max_diff=%.2e, max_mag=%.2e)", c.name, max_d, max_mag);
            ok &= report(msg, max_mag > 1e-4f && max_d < 1e-4f);
            hipFree(PTd); hipFree(ba_d); hipFree(va_d);
        }
        hipFree(KV4d);
    }

    hipFree(PBd); hipFree(A_ref); hipFree(A_gqa); hipFree(CTRd); hipFree(CSd);
    return ok;
}

// ------------------------------------------------------------------------------------------------
// The one prefill tile (src/hip_attn.hip k_attn_b_tile_t): every entry point and row source over the
// same rows, both query-tile widths, and the two page-set kinds.
//   * QT=16 vs QT=8, packed vs single, dense vs paged, KV4 vs KV4: bit for bit on the contiguous range;
//   * a listed read of the identity page list == the contiguous range: bit for bit, also with a
//     sliding window and a key floor (the list bounds are two binary searches; this pins them to the
//     contiguous bounds);
//   * a listed read of a partial page set (pages 1 and 3 absent) == a double-precision reference of
//     the same bytes (window, floor, relative bias), single-stream and packed (a contiguous segment
//     beside a listed one);
//   * KV4 == the reference through the dequantised nibbles, the inverse transform and the gate.
struct TileFx {
    uint T = 40, p0 = 96, n_pages = 8;      // 256 positions: the queries end at 136, partial fit below
    size_t qp_off = 0, rp_off, sink_off, gate_off, out_off, a_floats;
    std::vector<float> A, PB;
    std::vector<kv_t> pool;                 // fp16 / KV8 rows: [page][which][g][off][HD]
    std::vector<uchar> kv4;                 // WHT-KV4 blocks: [page][which][g] -> 2176 B
    std::vector<uint> pt, scale_code;       // pt: [seq][page] -> pid; scale_code: KV8 row scale codes
    TileFx() {
        const size_t NH2 = NH * HD;
        // the gate is per token (the epilogue indexes it [tt][head][dim]); the sink is per token and head
        rp_off = qp_off + T * NH2; sink_off = rp_off + T * NH * NREL; gate_off = sink_off + T * NH; out_off = gate_off + T * NH2;
        a_floats = out_off + T * NH2;
        A.assign(a_floats, 0.f);
        for (size_t i = 0; i < T * NH * NREL; i++) A[rp_off + i] = 0.5f * frnd();
        for (size_t i = 0; i < T * NH; i++) A[sink_off + i] = 0.25f * frnd();
        for (size_t i = 0; i < T * NH2; i++) A[gate_off + i] = frnd();
        // the prepared query rows are fp32 (the prefill kvprep writes fp32; the tile converts to fp16 pairs)
        for (size_t i = 0; i < T * NH2; i++) A[qp_off + i] = 0.3f * frnd();
        PB.assign(EXT * NREL, 0.f);
        for (auto & v : PB) v = 0.2f * frnd();
        const uint n_pos = n_pages * KV_PAGE;
        pool.assign((size_t) n_pages * 2 * NKV * KV_PAGE * HD, (kv_t) 0);
        kv4.assign((size_t) n_pages * 2 * NKV * KV4_BLK_BYTES, 0);
        scale_code.assign((size_t) n_pos * 2 * NKV, 0);
        for (uint pos = 0; pos < n_pos; pos++) for (uint w = 0; w < 2; w++) for (uint g = 0; g < NKV; g++) {
            kv_t * row = pool.data() + ((size_t) (pos / KV_PAGE) * 2 * NKV + w * NKV + g) * (KV_PAGE * HD) + (size_t) (pos % KV_PAGE) * HD;
            uchar * blk = kv4.data() + ((size_t) (pos / KV_PAGE) * 2 * NKV + w * NKV + g) * KV4_BLK_BYTES;
            const uint c = rnd() % 256u;
            scale_code[(pos * 2 + w) * NKV + g] = c;
            uint * words = (uint *) (blk + (pos % KV_PAGE) * 64u);
            for (uint d = 0; d < HD; d++) {
                const float x = 1.5f * frnd();
                int code = (int) (x * 60.f);
                code = std::max(-120, std::min(120, code));
#ifdef KV8
                row[d] = (kv_t) code;
#else
                row[d] = (kv_t) (h16) x;
#endif
                const uint nib = rnd() % 16u;
                if (d & 1u) words[d / 8] |= nib << 4; else words[d / 8] |= nib;
            }
#ifdef KV8
            set_row_scale(row, c);           // the scale bits overwrite the low bit of codes 0..7, as the engine writes them
#endif
            ((float *) (blk + KV4_BLK_WORDS_B))[pos % KV_PAGE] = 0.25f + 0.5f * fabs(frnd());
        }
        pt.assign(2 * n_pages, 0);
        for (uint p = 0; p < n_pages; p++) { pt[p] = p; pt[n_pages + p] = p; }
    }
    const kv_t * row(uint pos, uint w, uint g) const {
        return pool.data() + ((size_t) (pos / KV_PAGE) * 2 * NKV + w * NKV + g) * (KV_PAGE * HD) + (size_t) (pos % KV_PAGE) * HD;
    }
    // the value the tile's stage produces for dim `d` (fp16 after the row's conversion)
    double val(uint pos, uint w, uint g, uint d) const {
#ifdef KV8
        return (double) (h16) ((float) (int8_t) row(pos, w, g)[d] * host_kv_scale(scale_code[(pos * 2 + w) * NKV + g]));
#else
        return (double) row(pos, w, g)[d];
#endif
    }
    double val4(uint pos, uint w, uint g, uint d) const {
        static constexpr float lut[16] = KV4_LUT_VALUES;
        const uchar * blk = kv4.data() + ((size_t) (pos / KV_PAGE) * 2 * NKV + w * NKV + g) * KV4_BLK_BYTES;
        const uint word = ((const uint *) (blk + (pos % KV_PAGE) * 64u))[d / 8];
        const float sc = ((const float *) (blk + KV4_BLK_WORDS_B))[pos % KV_PAGE];
        return (double) (h16) (lut[(word >> ((d & 7u) * 4)) & 0xFu] * sc);
    }
};

// attention of the fixture's rows over a key set (`sel` empty: the contiguous range), o/l or the
// inverse-transformed o/l for KV4; out[T][NH][HD]
static std::vector<double> tile_reference(const TileFx & f, bool kv4, const std::vector<uint> & sel, uint window, uint min_kpos) {
    const size_t NH2 = NH * HD;
    std::vector<double> out((size_t) f.T * NH2, 0.0);
    for (uint tt = 0; tt < f.T; tt++) {
        const uint qpos = f.p0 + tt;
        for (uint H = 0; H < NH; H++) {
            const uint g = H / 3;
            std::vector<double> s;
            std::vector<uint> ks;
            double m = 0.0;                   // the zero-logit sink
            auto add = [&](uint pos) {
                if (pos > qpos || pos < min_kpos || (window && qpos - pos >= window)) return;
                double acc = 0.0;
                for (uint d = 0; d < HD; d++) acc += (double) (h16) f.A[f.qp_off + (size_t) tt * NH2 + H * HD + d] * (kv4 ? f.val4(pos, 0, g, d) : f.val(pos, 0, g, d));
                const uint dist = qpos - pos;
                if (dist < EXT) for (uint r = 0; r < NREL; r++) acc += (double) f.A[f.rp_off + (size_t) tt * NH * NREL + H * NREL + r] * f.PB[dist * NREL + r];
                acc -= f.A[f.sink_off + (size_t) tt * NH + H];
                s.push_back(acc); ks.push_back(pos);
                m = std::max(m, acc);
            };
            if (sel.empty()) { for (uint pos = 0; pos <= qpos; pos++) add(pos); }
            else for (uint pg : sel) { if (pg >= f.n_pages) continue; for (uint off = 0; off < KV_PAGE; off++) add(pg * KV_PAGE + off); }
            double l = exp(-m);
            double o[HD];
            for (uint d = 0; d < HD; d++) o[d] = 0.0;
            for (size_t i = 0; i < s.size(); i++) {
                const double p = exp(s[i] - m);
                l += p;
                for (uint d = 0; d < HD; d++) o[d] += p * (kv4 ? f.val4(ks[i], 1, g, d) : f.val(ks[i], 1, g, d));
            }
            for (uint d = 0; d < HD; d++) o[d] /= l;
            if (kv4) {
                // the normalized Walsh-Hadamard transform (butterflies, then 1/sqrt(128)) and the Rademacher sign
                for (uint len = 1; len < HD; len <<= 1) for (uint i = 0; i < HD; i += 2 * len) for (uint j = 0; j < len; j++) {
                    const double a = o[i + j], b = o[i + len + j];
                    o[i + j] = a + b; o[i + len + j] = a - b;
                }
                for (uint d = 0; d < HD; d++) o[d] = o[d] * (1.0 / std::sqrt((double) HD)) * kv4_rademacher_sign(0, g, d);
            }
            for (uint d = 0; d < HD; d++) out[(size_t) tt * NH2 + H * HD + d] = o[d];
        }
    }
    return out;
}

// the worst element of every eighth token: where a reference comparison breaks
static void compare_debug(const TileFx & f, const std::vector<float> & got, const std::vector<double> & ref) {
    for (uint tt = 0; tt < f.T; tt += 8) {
        double worst = 0.0; uint wd = 0, wH = 0;
        for (uint H = 0; H < NH; H++) for (uint d = 0; d < HD; d++) {
            const size_t i = (size_t) tt * NH * HD + H * HD + d;
            const float expect = (float) ref[i] * (1.0f / (1.0f + expf(-f.A[f.gate_off + i])));
            const double df = fabs((double) expect - got[i]);
            if (!(df <= worst)) { worst = df; wd = d; wH = H; }
        }
        const size_t i = (size_t) tt * NH * HD + wH * HD + wd;
        printf("      [debug] tt=%u qpos=%u: worst |ref - kernel| = %.3g at H=%u d=%u: ref o/l = %.4g, kernel = %.4g\n",
               tt, f.p0 + tt, worst, wH, wd, ref[i], got[i]);
    }
}

static double compare_ref(const TileFx & f, const std::vector<float> & got, const std::vector<double> & ref) {
    double worst = 0.0;
    for (uint tt = 0; tt < f.T; tt++) for (uint H = 0; H < NH; H++) for (uint d = 0; d < HD; d++) {
        const size_t i = (size_t) tt * NH * HD + H * HD + d;
        const float expect = (float) ref[i] * (1.0f / (1.0f + expf(-f.A[f.gate_off + (size_t) tt * NH * HD + H * HD + d])));
        worst = std::max(worst, (double) fabs(expect - got[i]));
    }
    return worst;
}

static bool test_prefill_tile() {
    printf("prefill tile: QT16/QT8, packed/single, dense/paged, KV4, contiguous/listed page sets\n");
    TileFx f;
    const size_t NH2 = NH * HD;
    void * zero = nullptr;
    void * PBd = dev_alloc(f.PB.size() * 4), * Ad = dev_alloc(f.a_floats * 4), * POOLd = dev_alloc(f.pool.size() * sizeof(kv_t));
    void * KV4d = dev_alloc(f.kv4.size()), * PTd = dev_alloc(f.pt.size() * 4), * SELd = dev_alloc(1024 * 4), * METAd = dev_alloc(4096 * 4);
    void * args = dev_alloc(sizeof(PagedBAttnArgs)), * pargs = dev_alloc(sizeof(PackedBAttnArgs));
    hipMemcpy(PBd, f.PB.data(), f.PB.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(POOLd, f.pool.data(), f.pool.size() * sizeof(kv_t), hipMemcpyHostToDevice);
    hipMemcpy(KV4d, f.kv4.data(), f.kv4.size(), hipMemcpyHostToDevice);
    hipMemcpy(PTd, f.pt.data(), f.pt.size() * 4, hipMemcpyHostToDevice);
    std::vector<uint> sel_buf(1024, 0);
    auto upload_sel = [&](const std::vector<uint> & pages, uint at) {
        for (size_t i = 0; i < pages.size(); i++) sel_buf[at + i] = pages[i];
        hipMemcpy(SELd, sel_buf.data(), sel_buf.size() * 4, hipMemcpyHostToDevice);
    };
    auto reset_a = [&]() { hipMemcpy(Ad, f.A.data(), f.a_floats * 4, hipMemcpyHostToDevice); };
    auto read_out = [&]() { std::vector<float> a(f.a_floats); hipMemcpy(a.data(), Ad, f.a_floats * 4, hipMemcpyDeviceToHost); return std::vector<float>(a.begin() + f.out_off, a.begin() + f.out_off + f.T * NH2); };
    // single-stream launch over stream `seq`'s table stripe; `listed` reads sel_buf[sel_off ..] of nkeys keys
    // `t0`: the segment's slice of the arena (its tokens' q / rp / sink / gate rows start there)
    auto single = [&](bool kv4, uint qt, bool listed, uint window, uint min_kpos, uint sel_off, uint nkeys, uint seq, uint t0 = 0, uint p0 = UINT32_MAX) {
        AttnBArgs ba{};
        if (p0 == UINT32_MAX) p0 = f.p0;
        ba.T = f.T; ba.p0 = p0; ba.window = window;
        ba.qp_off = (uint) (f.qp_off + (size_t) t0 * NH2); ba.rp_off = (uint) (f.rp_off + (size_t) t0 * NH * NREL);
        ba.sink_off = (uint) (f.sink_off + (size_t) t0 * NH); ba.gate_off = (uint) (f.gate_off + (size_t) t0 * NH2);
        ba.out_off = (uint) f.out_off; ba.relbias_w = 0; ba.kpos0 = 0;
        PagedBAttnArgs pa{};
        pa.a = ba; pa.n_pages = f.n_pages; pa.slot = 0; pa.pt_wrap = 0; pa.min_kpos = min_kpos; pa.sel_off = sel_off; pa.nkeys = nkeys;
        hipMemcpy(args, &pa, sizeof pa, hipMemcpyHostToDevice);
        void * pt = (char *) PTd + (size_t) seq * f.n_pages * 4;
        void * pool = kv4 ? KV4d : POOLd;
        void * a[9] = {&zero, &PBd, &Ad, &pool, &zero, &args, &zero, &SELd, &pt};
        const void * sym = kv4 ? (qt == 16 ? (const void *) k_attn_b_kv4_16 : (const void *) k_attn_b_kv4)
                               : (qt == 16 ? (const void *) k_attn_b_paged16 : (const void *) k_attn_b_paged);
        reset_a();
        hipModuleLaunchKernel(fn(sym), (f.T + qt - 1) / qt, NKV, 1, qt == 16 ? 256u : 128u, 1, 1, 0, nullptr, a, nullptr);
        if (hipDeviceSynchronize() || hipGetLastError()) printf("  single launch error: %s\n", hipGetErrorString(hipGetLastError()));
        return read_out();
    };
    // dense rings (k_attn_b / k_attn_b_16): the same rows in a position ring of `cap` positions
    auto dense = [&](uint qt) {
        const uint cap = f.n_pages * KV_PAGE;
        std::vector<kv_t> ring(2 * (size_t) NKV * cap * HD);
        for (uint pos = 0; pos < f.p0 + f.T; pos++) for (uint g = 0; g < NKV; g++) for (uint d = 0; d < HD; d++) {
            ring[(size_t) g * cap * HD + (size_t) pos * HD + d] = f.row(pos, 0, g)[d];
            ring[(size_t) NKV * cap * HD + (size_t) g * cap * HD + (size_t) pos * HD + d] = f.row(pos, 1, g)[d];
        }
        void * Dd = dev_alloc(ring.size() * sizeof(kv_t));
        hipMemcpy(Dd, ring.data(), ring.size() * sizeof(kv_t), hipMemcpyHostToDevice);
        AttnBArgs ba{};
        ba.T = f.T; ba.p0 = f.p0; ba.window = 0; ba.cap = cap; ba.k_base = 0; ba.v_base = NKV * cap * HD;
        ba.qp_off = (uint) f.qp_off; ba.rp_off = (uint) f.rp_off; ba.sink_off = (uint) f.sink_off; ba.gate_off = (uint) f.gate_off;
        ba.out_off = (uint) f.out_off; ba.relbias_w = 0; ba.kpos0 = 0;
        hipMemcpy(args, &ba, sizeof ba, hipMemcpyHostToDevice);
        void * a[6] = {&zero, &PBd, &Ad, &Dd, &zero, &args};
        reset_a();
        hipModuleLaunchKernel(fn(qt == 16 ? (const void *) k_attn_b_16 : (const void *) k_attn_b), (f.T + qt - 1) / qt, NKV, 1, qt == 16 ? 256u : 128u, 1, 1, 0, nullptr, a, nullptr);
        if (hipDeviceSynchronize() || hipGetLastError()) printf("  dense launch error: %s\n", hipGetErrorString(hipGetLastError()));
        auto out = read_out();
        hipFree(Dd);
        return out;
    };
    // packed launch over segments {seq, t0, p0, len, sel_off, nkeys, min_kpos}; each segment's tiles
    // get their list offset, key count and floor from META, as the engine passes them
    struct Seg { uint seq, p0, len, sel_off, nkeys, min_kpos; };
    std::vector<uint> meta;
    auto packed = [&](bool kv4, uint qt, uint window, const std::vector<Seg> & segs) {
        meta.clear();
        std::vector<uint> t0(segs.size(), 0);
        uint acc = 0;
        for (size_t i = 0; i < segs.size(); i++) { t0[i] = acc; acc += segs[i].len; }
        std::vector<std::array<uint, 6>> tiles;   // seq, t0, pfirst, nq, sel_off, nkeys
        for (size_t i = 0; i < segs.size(); i++) for (uint q = 0; q < segs[i].len; q += qt)
            tiles.push_back({segs[i].seq, t0[i] + q, segs[i].p0 + q, std::min(qt, segs[i].len - q), segs[i].sel_off, segs[i].nkeys});
        const uint qtiles_off = (uint) meta.size();
        for (auto & t : tiles) for (uint k = 0; k < 4; k++) meta.push_back(t[k]);
        const uint seloff_off = (uint) meta.size();
        for (auto & t : tiles) meta.push_back(t[4]);
        const uint nkeys_off = (uint) meta.size();
        for (auto & t : tiles) meta.push_back(t[5]);
        const uint klo_off = (uint) meta.size();
        for (auto & t : tiles) meta.push_back(segs[0].min_kpos);   // one floor for all segments in these tests
        hipMemcpy(METAd, meta.data(), meta.size() * 4, hipMemcpyHostToDevice);
        AttnBArgs ba{};
        ba.T = acc; ba.window = window; ba.qp_off = (uint) f.qp_off; ba.rp_off = (uint) f.rp_off; ba.sink_off = (uint) f.sink_off;
        ba.gate_off = (uint) f.gate_off; ba.out_off = (uint) f.out_off; ba.relbias_w = 0; ba.kpos0 = 0;
        PackedBAttnArgs pa{};
        pa.a = ba; pa.n_pages = f.n_pages; pa.slot = 0; pa.pt_wrap = 0; pa.pad0 = window ? klo_off : 0;
        pa.pt_base = 0; pa.pt_stride = f.n_pages; pa.qtiles_off = qtiles_off; pa.sel_off0 = seloff_off; pa.nkeys0 = nkeys_off;
        hipMemcpy(pargs, &pa, sizeof pa, hipMemcpyHostToDevice);
        void * pool = kv4 ? KV4d : POOLd;
        void * a[10] = {&zero, &PBd, &Ad, &pool, &zero, &pargs, &zero, &SELd, &PTd, &METAd};
        const void * sym = kv4 ? (qt == 16 ? (const void *) k_attn_b_kv4_packed16 : (const void *) k_attn_b_kv4_packed)
                               : (qt == 16 ? (const void *) k_attn_b_packed16 : (const void *) k_attn_b_packed);
        reset_a();
        hipModuleLaunchKernel(fn(sym), (uint) tiles.size(), NKV, 1, qt == 16 ? 256u : 128u, 1, 1, 0, nullptr, a, nullptr);
        if (hipDeviceSynchronize() || hipGetLastError()) printf("  packed launch error: %s\n", hipGetErrorString(hipGetLastError()));
        return read_out();
    };
    auto cmp = [&](const std::vector<float> & a, const std::vector<float> & b) {
        const bool eq = a.size() == b.size() && memcmp(a.data(), b.data(), a.size() * 4) == 0;
        if (!eq) diff_at(a, b);
        return eq;
    };
    auto same = [&](const std::string & what, const std::vector<float> & a, const std::vector<float> & b) { return report(what.c_str(), cmp(a, b)); };
    // rows [t0, t0 + nt) of an output
    auto rows = [&](const std::vector<float> & v, uint t0, uint nt) {
        return std::vector<float>(v.begin() + (size_t) t0 * NH2, v.begin() + (size_t) (t0 + nt) * NH2);
    };

    bool ok = true;
    const uint last_page = (f.p0 + f.T - 1) / KV_PAGE;               // 4
    std::vector<uint> identity;                                       // 0..=4
    for (uint p = 0; p <= last_page; p++) identity.push_back(p);
    const uint id_keys = identity.size() * KV_PAGE;
    upload_sel(identity, 0);
    std::vector<uint> partial;                                        // the identity list minus pages 1 and 3
    for (uint p = 0; p <= last_page; p++) if (p != 1 && p != 3) partial.push_back(p);
    upload_sel(partial, 256);
    const uint partial_off = 256, partial_keys = partial.size() * KV_PAGE;

    // ---- the contiguous range: every entry point is the same tile
    for (int kv4i = 0; kv4i < 2; kv4i++) {
        const bool kv4 = kv4i != 0;
        const char * n = kv4 ? "KV4" : "paged";
        const auto o8 = single(kv4, 8, false, 0, 0, 0, 0, 0), o16 = single(kv4, 16, false, 0, 0, 0, 0, 0);
        ok &= same(n + std::string(": QT16 tile == QT8 tile"), o16, o8);
        const auto p8 = packed(kv4, 8, 0, {{0, f.p0, f.T, 0, 0, 0}}), p16 = packed(kv4, 16, 0, {{0, f.p0, f.T, 0, 0, 0}});
        ok &= same(n + std::string(": packed == single (QT8)"), p8, o8);
        ok &= same(n + std::string(": packed16 == single (QT16)"), p16, o16);
        // two segments, one per stream slot, each equal to its single-stream run
        std::vector<Seg> two = {{0, f.p0, 24, 0, 0, 0}, {1, f.p0 + 8, 16, 0, 0, 0}};
        const auto ptwo = packed(kv4, 8, 0, two);
        const auto s0 = single(kv4, 8, false, 0, 0, 0, 0, 0), s1 = single(kv4, 8, false, 0, 0, 0, 0, 1, 24, f.p0 + 8);
        bool eq = cmp(rows(ptwo, 0, 24), rows(s0, 0, 24)) && cmp(rows(ptwo, 24, 16), rows(s1, 0, 16));
        ok &= report((n + std::string(": two packed segments == their single-stream runs")).c_str(), eq);

        // ---- the identity page list is the contiguous range, window and floor included
        const auto l8 = single(kv4, 8, true, 0, 0, 0, id_keys, 0), l16 = single(kv4, 16, true, 0, 0, 0, id_keys, 0);
        ok &= same(n + std::string(": listed identity == contiguous (QT8)"), l8, o8);
        ok &= same(n + std::string(": listed identity == contiguous (QT16)"), l16, o16);
        const auto pl = packed(kv4, 8, 0, {{0, f.p0, f.T, 0, id_keys, 0}}), pl16 = packed(kv4, 16, 0, {{0, f.p0, f.T, 0, id_keys, 0}});
        ok &= same(n + std::string(": listed identity, packed == contiguous (QT8)"), pl, o8);
        ok &= same(n + std::string(": listed identity, packed == contiguous (QT16)"), pl16, o16);
        // QT=16 is bit-exact to QT=8 only while kstart_w == 0 (window >= p0 + T); with a shorter window
        // the tile's rows start their key range at different points, so only the listed/contiguous
        // equivalence is asserted per width (the engine never launches QT16 for such a chunk)
        for (uint win : {64u, 100u, 1024u}) {
            const auto c8 = single(kv4, 8, false, win, 0, 0, 0, 0), c16 = single(kv4, 16, false, win, 0, 0, 0, 0);
            const auto w8 = single(kv4, 8, true, win, 0, 0, id_keys, 0), w16 = single(kv4, 16, true, win, 0, 0, id_keys, 0);
            if (win >= f.p0 + f.T) ok &= same(n + std::string(": window ") + std::to_string(win) + ": QT16 == QT8", c16, c8);
            ok &= same(n + std::string(": window ") + std::to_string(win) + ": listed identity == contiguous (QT8)", w8, c8);
            ok &= same(n + std::string(": window ") + std::to_string(win) + ": listed identity == contiguous (QT16)", w16, c16);
        }
        {
            const auto c = single(kv4, 8, false, 0, 65, 0, 0, 0), c16 = single(kv4, 16, false, 0, 65, 0, 0, 0);
            const auto w8 = single(kv4, 8, true, 0, 65, 0, id_keys, 0), w16 = single(kv4, 16, true, 0, 65, 0, id_keys, 0);
            // a floor of 65 falls inside page 2 for the list (key 65 is the first) and is the first key for the range
            ok &= same(n + std::string(": key floor 64/65: QT16 == QT8"), c16, c);
            const bool fl = cmp(c16, w8) && cmp(c16, w16);
            ok &= report((n + std::string(": key floor inside a page: listed (floor 65) == contiguous (floor 65)")).c_str(), fl);
        }
    }

    // ---- a partial page set: deterministic, the same for both widths, then against the reference
    {
        const auto ref = tile_reference(f, false, partial, 0, 0);
        const auto a = single(false, 8, true, 0, 0, partial_off, partial_keys, 0);
        const auto b = single(false, 8, true, 0, 0, partial_off, partial_keys, 0);
        ok &= same("partial set: two identical QT8 launches agree", a, b);
        const auto c = single(false, 16, true, 0, 0, partial_off, partial_keys, 0);
        ok &= same("partial set: QT16 == QT8", c, a);
        const double e = compare_ref(f, a, ref);
        ok &= report("partial set, window 0: QT8 vs double reference (max abs)", e < 2e-5); printf("      %.2e\n", e);
        if (getenv("TILE_REF_DEBUG")) compare_debug(f, a, ref);
        // windows: the listed read keeps the positions, so the window is applied in position space
        for (uint win : {40u, 200u}) {
            const auto refw = tile_reference(f, false, partial, win, 0);
            const auto w8 = single(false, 8, true, win, 0, partial_off, partial_keys, 0), w16 = single(false, 16, true, win, 0, partial_off, partial_keys, 0);
            if (win >= f.p0 + f.T) ok &= same("partial set, window " + std::to_string(win) + ": QT16 == QT8", w16, w8);
            const double ew = compare_ref(f, w8, refw);
            ok &= report(("partial set, window " + std::to_string(win) + ": QT8 vs double reference (max abs)").c_str(), ew < 2e-5); printf("      %.2e\n", ew);
            if (getenv("TILE_REF_DEBUG")) compare_debug(f, w8, refw);
        }
        // packed: a contiguous segment on stream 0 beside a listed one on stream 1 (a window and a floor
        // through META), each equal to its single-stream run on the same arena layout
        std::vector<Seg> mix = {{0, f.p0, 24, 0, 0, 0}, {1, f.p0 + 8, 16, partial_off, partial_keys, 0}};
        const auto pm = packed(false, 8, 200, mix), pm16 = packed(false, 16, 200, mix);
        const auto m0 = single(false, 8, false, 200, 0, 0, 0, 0, 0), m1 = single(false, 8, true, 200, 0, partial_off, partial_keys, 1, 24, f.p0 + 8);
        bool eq = cmp(rows(pm, 0, 24), rows(m0, 0, 24)) && cmp(rows(pm, 24, 16), rows(m1, 0, 16));
        ok &= report("partial set, packed (contiguous + listed segments, window) == single-stream runs", eq);
        const auto m0b = single(false, 16, false, 200, 0, 0, 0, 0, 0), m1b = single(false, 16, true, 200, 0, partial_off, partial_keys, 1, 24, f.p0 + 8);
        eq = cmp(rows(pm16, 0, 24), rows(m0b, 0, 24)) && cmp(rows(pm16, 24, 16), rows(m1b, 0, 16));
        ok &= report("partial set, packed16 (contiguous + listed segments, window) == single-stream runs", eq);
    }
    // ---- the dense rings are the same tile (QT8 and QT16)
    {
        const auto d8 = dense(8), d16 = dense(16), p16 = single(false, 16, false, 0, 0, 0, 0, 0);
        ok &= same("dense: QT16 == QT8", d16, d8);
        ok &= same("dense QT16 == paged QT16 on the same rows", d16, p16);
    }
    // ---- fp16 and KV4 contiguous runs against the double reference (the listed path is the same tile).
    // KV4 goes through the inverse transform, whose fp32 butterflies cancel over 128 dims, so its
    // budget is 5e-5 (a wrong row, page or position is O(1e-2) here, not 1e-5).
    {
        const auto refc = tile_reference(f, false, {}, 0, 0);
        const double ec = compare_ref(f, single(false, 8, false, 0, 0, 0, 0, 0), refc);
        ok &= report("fp16 contiguous QT8 vs double reference (max abs)", ec < 2e-5); printf("      %.2e\n", ec);
        if (getenv("TILE_REF_DEBUG")) compare_debug(f, single(false, 8, false, 0, 0, 0, 0, 0), refc);
        const auto ref = tile_reference(f, true, {}, 0, 0);
        const double e = compare_ref(f, single(true, 16, false, 0, 0, 0, 0, 0), ref);
        ok &= report("KV4 contiguous QT16 vs double reference (max abs)", e < 5e-5); printf("      %.2e\n", e);
        const auto refh = tile_reference(f, true, partial, 100, 0);
        const double eh = compare_ref(f, single(true, 8, true, 100, 0, partial_off, partial_keys, 0), refh);
        ok &= report("KV4 partial + window 100, listed QT8 vs double reference (max abs)", eh < 5e-5); printf("      %.2e\n", eh);
    }
    hipFree(PBd); hipFree(Ad); hipFree(POOLd); hipFree(KV4d); hipFree(PTd); hipFree(SELd); hipFree(METAd); hipFree(args); hipFree(pargs);
    return ok;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    hipDeviceProp_t prop; hipGetDeviceProperties(&prop, 0);
    printf("device: %s (%d CUs)\n", prop.name, prop.multiProcessorCount);
#ifdef KV8
    printf("K/V record: kv8 (kv_t = int8, scale in the row)\n");
#else
    printf("K/V record: fp16 (kv_t = h16)\n");
#endif
    bool ok = true;
    printf("\npaged decode attention vs dense, bit for bit\n");
    ok &= test_attn(AttnCase{2000, 1024, 1024, 33, false, "swa full window, unaligned first page"});
    ok &= test_attn(AttnCase{1056, 1024, 1024, 33, false, "swa window spanning all 33 pages"});
    ok &= test_attn(AttnCase{1056, 1024, 1024, 33, true, "swa window spanning 33 pages, K/V dyn (full layer)"});
    ok &= test_attn(AttnCase{100, 101, 128, 33, false, "short swa window, one split"});
    ok &= test_attn(AttnCase{1000, 33, 64, 33, false, "33 keys across two pages"});
    ok &= test_attn(AttnCase{64, 65, 96, 33, false, "65 keys, nsplit 3"});
    ok &= test_attn(AttnCase{31, 32, 32, 33, false, "32 keys, one page, one split"});
    ok &= test_attn(AttnCase{32, 33, 64, 33, false, "33 keys, page boundary + 1"});
    ok &= test_attn(AttnCase{256, 256, 256, 0, false, "full attention, 8 splits, 8 pages"});
    ok &= test_attn(AttnCase{511, 512, 512, 0, true, "full attention, dyn, 8 splits"});
    ok &= test_attn(AttnCase{100, 101, 128, 0, false, "full attention, one split"});
    ok &= test_attn(AttnCase{4095, 4096, 4096, 0, false, "full attention, 4K, 8 splits, 17 pages each"});
    ok &= test_attn(AttnCase{8191, 8192, 8192, 0, false, "full attention, 8K, 8 splits, all 33 pages staged"});
    ok &= test_attn(AttnCase{10239, 10240, 10240, 0, false, "full attention, 10K, 41 pages, staged"});
    ok &= test_attn(AttnCase{19455, 19456, 19456, 0, false, "full attention, 19K, split wider than the stage (table path)"});
    printf("\n");
    ok &= test_attn_b(AttnCase{2000, 1024, 1024, 33, false, "two tokens"});
    ok &= test_attn_b(AttnCase{1056, 1024, 1024, 0, false, "two tokens, full attention"});
    ok &= test_attn_b(AttnCase{511, 512, 512, 0, false, "two tokens, 512 keys"});
    ok &= test_attn_b_listed(AttnCase{2000, 1024, 1024, 0, false, "two tokens, two lists"}, false);
    ok &= test_attn_b_listed(AttnCase{1023, 512, 1024, 33, false, "two tokens, two lists, sliding window"}, false);
    ok &= test_attn_b_listed(AttnCase{1023, 512, 1024, 0, false, "two tokens, two lists, WHT-KV4"}, true);
    ok &= test_attn_b_shared(false);
    ok &= test_attn_b_shared(true);
    printf("\n");
    ok &= test_prefill();
    printf("\n");
    ok &= test_io();
    printf("\n");
    ok &= test_cs();
    printf("\n");
    ok &= test_scr_reloc_and_replay();
    printf("\n");
    ok &= test_packed_prefill();
    printf("\n");
    ok &= test_prefill_tile();
    printf("\n");
    ok &= test_gpu_sampling();
    printf("\n");
    ok &= test_verify_gqa();
#ifdef KV8
    printf("\n");
    ok &= test_kv8_copy();
#endif
    printf("\n%s\n", ok ? "ALL OK" : "FAILED");
    return ok ? 0 : 1;
}
