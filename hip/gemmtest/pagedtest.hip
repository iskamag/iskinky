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
    B.tok[0] = AttnTok{c.pos, c.nkeys, F.pa.a.first_pos, kps0, ns0, 0, 1.0f, 0};
    B.tok[1] = AttnTok{c.pos, nk1, fp1, kps1, ns1, 0, 1.0f, 0};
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
    printf("\n");
    ok &= test_prefill();
    printf("\n");
    ok &= test_io();
    printf("\n");
    ok &= test_cs();
    printf("\n");
    ok &= test_scr_reloc_and_replay();
#ifdef KV8
    printf("\n");
    ok &= test_kv8_copy();
#endif
    printf("\n%s\n", ok ? "ALL OK" : "FAILED");
    return ok ? 0 : 1;
}
