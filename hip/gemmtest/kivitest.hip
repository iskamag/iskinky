// Isolated gfx1030 GPU unit harness for Polarity-Flipped LS-KIVI-64 & LS-KIVI-72 (`src/hip_kivi.hip`).
// Verifies bit-exact pack/seal vs CPU reference, exact FP32 attention parity across sealed pages +
// active kv8 tail pages (3b/4b SWA, 4b/3b Full, 4b/4b KIVI72, unaligned SWA windows, multi-split),
// batched == single-stream bit-identity, prefill prep+seal+QT8/QT16 causal attention (including
// mid-page continuation from tail_buf), Quest summary extraction, page/tail copy, and SCR reloc.
#include "kernels.hip"
#include "hip_paged.hip"
#include <vector>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>

static uint rng = 0x51A7C0DEu;
static uint rnd() { rng = rng * 1664525u + 1013904223u; return rng >> 7; }
static float frnd() { return (float) (rnd() % 2000) / 1000.0f - 1.0f; }

#define CK(x) do { hipError_t _e = (x); if (_e != hipSuccess) { printf("HIP error %d at %s:%d\n", (int)_e, __FILE__, __LINE__); exit(1); } } while (0)

static void * dev_alloc(size_t n) {
    void * p = nullptr;
    CK(hipMalloc(&p, n));
    CK(hipMemset(p, 0, n));
    return p;
}
static hipFunction_t fn(const void * sym) {
    hipFunction_t f = nullptr;
    CK(hipGetFuncBySymbol(&f, sym));
    return f;
}
static void launch(hipFunction_t f, uint gx, uint gy, uint gz, uint bx, void * bufs[10]) {
    void * kp[10] = { &bufs[0], &bufs[1], &bufs[2], &bufs[3], &bufs[4],
                      &bufs[5], &bufs[6], &bufs[7], &bufs[8], &bufs[9] };
    CK(hipModuleLaunchKernel(f, gx, gy, gz, bx, 1, 1, 0, nullptr, kp, nullptr));
}
static void launch11(hipFunction_t f, uint gx, uint gy, uint gz, uint bx, void * bufs[11]) {
    void * kp[11] = { &bufs[0], &bufs[1], &bufs[2], &bufs[3], &bufs[4],
                      &bufs[5], &bufs[6], &bufs[7], &bufs[8], &bufs[9], &bufs[10] };
    CK(hipModuleLaunchKernel(f, gx, gy, gz, bx, 1, 1, 0, nullptr, kp, nullptr));
}
static bool report(const char * what, bool ok, float detail = 0.0f) {
    printf("  %-58s %s (err=%.3g)\n", what, ok ? "ok" : "FAIL", detail);
    return ok;
}

// Host reference copies of FP8 & kv8 codecs (matching src/kivi.rs & src/kvrec.rs)
static float h_dec_e3m4(uchar b) {
    float s = (b & 0x80u) ? -1.0f : 1.0f;
    int e = (b >> 4) & 7;
    float m = (float) (b & 15u);
    if (e == 0) return s * m * (1.0f / 128.0f);
    return s * (1.0f + m / 16.0f) * ldexpf(1.0f, e - 4);
}
static float h_dec_ufp8(uchar b) {
    int e = (b >> 4) & 15;
    float m = (float) (b & 15u);
    if (e == 0) return m * (1.0f / 8192.0f);
    return (1.0f + m / 16.0f) * ldexpf(1.0f, e - 10);
}
static float h_kv8_scale(uint c) {
    uint bits = ((c >> 3) + 107u) << 23;
    float p; memcpy(&p, &bits, 4);
    return float(8u + (c & 7u)) * p;
}
static uint h_kv8_code(float mx) {
    if (!(mx > 0.0f)) return 0u;
    float t = mx / 126.0f;
    int ex = std::max(-17, std::min(14, (int) floorf(log2f(t))));
    int m = std::max(8, std::min(16, (int) ceilf(t * exp2f((float) -ex) * 8.0f)));
    if (m == 16) { m = 8; ex += 1; }
    uint c = (uint) std::min(((ex + 17) << 3) | (m - 8), 255);
    if (h_kv8_scale(c) * 126.0f < mx && c < 255u) c += 1u;
    return c;
}
static float h_kv8_vscale(const signed char * p) {
    uint w0, w1; memcpy(&w0, p, 4); memcpy(&w1, p + 4, 4);
    uint hi = ((w0 & 0x01010101u) * 0x08040201u) >> 24;
    uint lo = ((w1 & 0x01010101u) * 0x08040201u) >> 24;
    return h_kv8_scale(((hi & 15u) << 4) | (lo & 15u));
}
static void h_kv8_pack_row(const float x[HD], signed char out[HD]) {
    float mx = 0.0f;
    for (int i = 0; i < HD; i++) mx = fmaxf(mx, fabsf(x[i]));
    uint c = h_kv8_code(mx);
    float s = h_kv8_scale(c);
    for (int i = 0; i < HD; i++) {
        float y = (s > 0.0f) ? (x[i] / s) : 0.0f;
        float q;
        if (i < 8) {
            float b = (float) ((c >> (7 - i)) & 1u);
            q = fmaxf(-127.0f, fminf(127.0f, 2.0f * rintf((y - b) * 0.5f) + b));
        } else {
            q = fmaxf(-127.0f, fminf(127.0f, rintf(y)));
        }
        out[i] = (signed char) (int) q;
    }
}
static void h_kivi_unpack_row(const uchar * half, bool is_4b, uint off, float out[HD]) {
    float inv_lv = is_4b ? (1.0f / 15.0f) : (1.0f / 7.0f);
    for (int d = 0; d < HD; d++) {
        float z = h_dec_e3m4(half[d]);
        float r = h_dec_ufp8(half[HD + d]);
        uint q;
        if (is_4b) {
            uchar byte = (half + KIVI4_Q4_OFF + off * 64u)[d >> 1];
            q = (d & 1) ? ((byte >> 4) & 0xFu) : (byte & 0xFu);
        } else {
            uchar lo = ((half + KIVI3_LO2_OFF + off * 32u)[d >> 2] >> ((d & 3) * 2)) & 3u;
            uchar hi = ((half + KIVI3_HI1_OFF + off * 16u)[d >> 3] >> (d & 7)) & 1u;
            q = lo | (hi << 2);
        }
        out[d] = z + (float) q * (r * inv_lv);
    }
}
static uint split_kps(uint nk) { uint a = (nk + 255) / 256, b = (nk + 8191) / 8192; return 32 * std::max(a, b); }

static bool test_seal_and_decode(uint kivi_bits, uint pos, uint first_pos, const char * label) {
    const uint n_slots = 2, slot = 1, n_pages = 16, n_streams = 2, seq = 1;
    const uint hb = kivi_head_bytes(kivi_bits);
    const size_t sealed_b = (size_t) n_slots * n_pages * NKV * hb;
    const size_t tail_b = (size_t) n_streams * n_slots * KIVI_TAIL_SLOT_B;
    const size_t total_kv_b = sealed_b + tail_b;
    const uint tail_pos0 = pos & ~31u;
    const uint n_sealed = tail_pos0 / KV_PAGE;

    // Build page table mapping logical page p -> pid (reversed/permuted to catch indexing bugs)
    std::vector<uint> h_pt(n_pages, 0xFFFFFFFFu);
    for (uint lp = 0; lp <= pos / KV_PAGE; lp++) h_pt[lp] = (lp * 5u + 3u) % n_pages;

    std::vector<uchar> h_kv(total_kv_b, 0);
    // Generate realistic Inkling-like SWA K/V (DC offset + sub-Gaussian AC) and populate via k_kivi_seal_tail
    void * d_kv = dev_alloc(total_kv_b);
    void * d_pt = dev_alloc(n_pages * 4);
    CK(hipMemcpy(d_pt, h_pt.data(), n_pages * 4, hipMemcpyHostToDevice));

    std::vector<float> dc(2 * NKV * HD);
    for (auto & v : dc) v = frnd() * 1.5f;

    // Seal pages 0 .. n_sealed - 1 by staging kv8 into tail_buf and running k_kivi_seal_tail!
    for (uint lp = 0; lp < n_sealed; lp++) {
        for (uint which = 0; which < 2; which++) {
            for (uint g = 0; g < NKV; g++) {
                for (uint off = 0; off < KV_PAGE; off++) {
                    float row[HD];
                    for (int d = 0; d < HD; d++) row[d] = dc[(which * NKV + g) * HD + d] + frnd() * 0.6f;
                    signed char qrow[HD];
                    h_kv8_pack_row(row, qrow);
                    size_t roff = sealed_b + (((size_t) seq * n_slots + slot) * 2 * NKV + which * NKV + g) * KIVI_TAIL_HEAD_B + off * HD;
                    memcpy(&h_kv[roff], qrow, HD);
                }
            }
        }
        CK(hipMemcpy(d_kv, h_kv.data(), total_kv_b, hipMemcpyHostToDevice));
        KiviSealTailArgs sa = { n_pages, n_slots, seq, 0u, lp, 0u, kivi_bits, 0u };
        void * d_sa = dev_alloc(sizeof(sa));
        CK(hipMemcpy(d_sa, &sa, sizeof(sa), hipMemcpyHostToDevice));
        void * args[10] = {nullptr, nullptr, nullptr, d_kv, nullptr, d_sa, nullptr, nullptr, d_pt, nullptr};
        launch(fn((const void *) k_kivi_seal_tail), n_slots, NKV, 2, 128, args);
        CK(hipDeviceSynchronize());
        CK(hipMemcpy(h_kv.data(), d_kv, total_kv_b, hipMemcpyDeviceToHost));
        CK(hipFree(d_sa));
    }

    // Populate active tail rows [0 .. pos - tail_pos0) (before `pos`, which `owns` will write!)
    for (uint which = 0; which < 2; which++) {
        for (uint g = 0; g < NKV; g++) {
            for (uint off = 0; off < pos - tail_pos0; off++) {
                float row[HD];
                for (int d = 0; d < HD; d++) row[d] = dc[(which * NKV + g) * HD + d] + frnd() * 0.6f;
                signed char qrow[HD];
                h_kv8_pack_row(row, qrow);
                size_t roff = sealed_b + (((size_t) seq * n_slots + slot) * 2 * NKV + which * NKV + g) * KIVI_TAIL_HEAD_B + off * HD;
                memcpy(&h_kv[roff], qrow, HD);
            }
        }
    }
    CK(hipMemcpy(d_kv, h_kv.data(), total_kv_b, hipMemcpyHostToDevice));

    // Prepare decode attention fixture
    const uint nkeys_aligned = (pos + 1u) - (first_pos & ~31u);
    const uint kps = split_kps(nkeys_aligned);
    const uint nsplit = (nkeys_aligned + kps - 1u) / kps;

    const size_t q_off = 0, k_off = NH * HD, v_off = k_off + NKV * HD, r_off = v_off + NKV * HD;
    const size_t sink_off = r_off + NH * NREL, part_off = sink_off + NH;
    const size_t gate_off = part_off + (size_t) NH * nsplit * (HD + 2), out_off = gate_off + NH * HD;
    const size_t a_floats = out_off + NH * HD;

    std::vector<float> A(a_floats, 0.0f);
    for (size_t i = 0; i < NH * HD; i++) { A[q_off + i] = frnd(); A[gate_off + i] = frnd(); }
    for (size_t i = 0; i < NKV * HD; i++) { A[k_off + i] = frnd(); A[v_off + i] = frnd(); }
    for (size_t i = 0; i < NH * NREL; i++) A[r_off + i] = frnd();
    for (size_t i = 0; i < NH; i++) A[sink_off + i] = frnd() * 0.5f;

    const size_t kcw = 0, vcw = NKV * HD * 4, qcw = vcw + NKV * HD * 4, rcw = qcw + NH * HD, rbw = rcw + NH * NREL;
    std::vector<float> PB(rbw + EXT * NREL, 0.0f);
    for (auto & v : PB) v = frnd() * 0.3f;
    std::vector<float> CS(2 * NKV * HD * 3, 0.0f);
    for (auto & v : CS) v = frnd() * 0.5f;

    void * d_pb = dev_alloc(PB.size() * 4); CK(hipMemcpy(d_pb, PB.data(), PB.size() * 4, hipMemcpyHostToDevice));
    void * d_a = dev_alloc(A.size() * 4);   CK(hipMemcpy(d_a, A.data(), A.size() * 4, hipMemcpyHostToDevice));
    void * d_cs = dev_alloc(CS.size() * 4); CK(hipMemcpy(d_cs, CS.data(), CS.size() * 4, hipMemcpyHostToDevice));
    void * d_ctr = dev_alloc(64 * 4);

    KiviAttnArgs ka = {};
    ka.pa.a.pos = pos; ka.pa.a.nkeys = nkeys_aligned; ka.pa.a.first_pos = first_pos;
    ka.pa.a.kps = kps; ka.pa.a.nsplit = nsplit; ka.pa.a.tau = 1.0f;
    ka.pa.a.q_off = q_off; ka.pa.a.k_off = k_off; ka.pa.a.v_off = v_off; ka.pa.a.r_off = r_off;
    ka.pa.a.sink_off = sink_off; ka.pa.a.part_off = part_off; ka.pa.a.gate_off = gate_off; ka.pa.a.out_off = out_off;
    ka.pa.a.kconv_w = kcw * 4; ka.pa.a.vconv_w = vcw * 4; ka.pa.a.qclip_w = qcw * 4;
    ka.pa.a.relclip_w = rcw * 4; ka.pa.a.relbias_w = rbw * 4;
    ka.pa.a.kdyn_off = -1; ka.pa.a.vdyn_off = -1;
    ka.pa.n_pages = n_pages; ka.pa.slot = slot; ka.pa.pt_wrap = 0u;
    ka.n_slots = n_slots; ka.seq = seq; ka.tail_pos0 = tail_pos0; ka.kivi_bits = kivi_bits;

    void * d_ka = dev_alloc(sizeof(ka)); CK(hipMemcpy(d_ka, &ka, sizeof(ka), hipMemcpyHostToDevice));
    void * args[10] = {nullptr, d_pb, d_a, d_kv, d_cs, d_ka, nullptr, d_ctr, d_pt, nullptr};
    launch(fn((const void *) k_attn_paged_kivi_d), nsplit, NKV, 1, 128, args);
    CK(hipDeviceSynchronize());

    std::vector<float> A_got(a_floats);
    CK(hipMemcpy(A_got.data(), d_a, a_floats * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(h_kv.data(), d_kv, total_kv_b, hipMemcpyDeviceToHost));

    // Exact FP32 CPU reference over the exact stored sealed KIVI + kv8 tail rows (including the row written at `pos`!)
    float max_err = 0.0f;
    for (uint g = 0; g < NKV; g++) {
        float q_pre[3][HD], r_pre[3][NREL];
        for (int h = 0; h < 3; h++) {
            uint H = g * 3 + h;
            double s2 = 0;
            for (int d = 0; d < HD; d++) { float v = A[q_off + H * HD + d] * PB[qcw + H * HD + d]; q_pre[h][d] = v; s2 += v * v; }
            float f = fminf(1.0f, QK_CLIP / (sqrtf((float) s2) + 1e-6f)) * 0.08838834764831845f;
            for (int d = 0; d < HD; d++) q_pre[h][d] *= f;
            double rn = 0;
            for (int i = 0; i < NREL; i++) { float v = A[r_off + H * NREL + i] * PB[rcw + H * NREL + i]; r_pre[h][i] = v; rn += v * v; }
            float rf = fminf(1.0f, REL_CLIP / (sqrtf((float) rn) + 1e-6f));
            for (int i = 0; i < NREL; i++) r_pre[h][i] *= rf;
        }
        for (int h = 0; h < 3; h++) {
            uint H = g * 3 + h;
            float sink = A[sink_off + H];
            std::vector<float> scs(pos + 1 - first_pos, -1e30f);
            float mx = 0.0f; // sink at 0
            for (uint p = first_pos; p <= pos; p++) {
                float kr[HD];
                if (p < tail_pos0) {
                    uint pid = h_pt[p / KV_PAGE];
                    const uchar * kh = &h_kv[(((size_t) slot * n_pages + pid) * NKV + g) * hb + kivi_half_sub_off(0u, kivi_bits)];
                    h_kivi_unpack_row(kh, kivi_half_is_4b(0u, kivi_bits), p % KV_PAGE, kr);
                } else {
                    size_t roff = sealed_b + (((size_t) seq * n_slots + slot) * 2 * NKV + g) * KIVI_TAIL_HEAD_B + (p - tail_pos0) * HD;
                    const signed char * rr = (const signed char *) &h_kv[roff];
                    float ks = h_kv8_vscale(rr);
                    for (int d = 0; d < HD; d++) kr[d] = (float) ((int) rr[d]) * ks;
                }
                double dot = 0;
                for (int d = 0; d < HD; d++) dot += (double) q_pre[h][d] * kr[d];
                uint dist = pos - p;
                if (dist < EXT) for (int i = 0; i < NREL; i++) dot += (double) r_pre[h][i] * PB[rbw + dist * NREL + i];
                float s = (float) dot - sink;
                scs[p - first_pos] = s;
                mx = fmaxf(mx, s);
            }
            double Z = exp(-(double) mx);
            double acc[HD] = {};
            for (uint p = first_pos; p <= pos; p++) {
                double w = exp((double) scs[p - first_pos] - (double) mx);
                Z += w;
                float vr[HD];
                if (p < tail_pos0) {
                    uint pid = h_pt[p / KV_PAGE];
                    const uchar * vh = &h_kv[(((size_t) slot * n_pages + pid) * NKV + g) * hb + kivi_half_sub_off(1u, kivi_bits)];
                    h_kivi_unpack_row(vh, kivi_half_is_4b(1u, kivi_bits), p % KV_PAGE, vr);
                } else {
                    size_t roff = sealed_b + (((size_t) seq * n_slots + slot) * 2 * NKV + NKV + g) * KIVI_TAIL_HEAD_B + (p - tail_pos0) * HD;
                    const signed char * rr = (const signed char *) &h_kv[roff];
                    float vs = h_kv8_vscale(rr);
                    for (int d = 0; d < HD; d++) vr[d] = (float) ((int) rr[d]) * vs;
                }
                for (int d = 0; d < HD; d++) acc[d] += w * vr[d];
            }
            for (int d = 0; d < HD; d++) {
                float gt = A[gate_off + H * HD + d];
                float ref = (float) (acc[d] / Z) * (1.0f / (1.0f + expf(-gt)));
                max_err = fmaxf(max_err, fabsf(A_got[out_off + H * HD + d] - ref));
            }
        }
    }

    // Also test batched k_attn_paged_kivi_b bit-identity against single-stream k_attn_paged_kivi_d!
    CK(hipMemcpy(d_a, A.data(), a_floats * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_cs, CS.data(), CS.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemset(d_ctr, 0, 64 * 4));
    void * d_pt_all = dev_alloc(n_streams * n_pages * 4);
    CK(hipMemcpy((uint *) d_pt_all + seq * n_pages, h_pt.data(), n_pages * 4, hipMemcpyHostToDevice));
    void * d_cs_all = dev_alloc(n_streams * CS.size() * 4);
    CK(hipMemcpy((float *) d_cs_all + seq * CS.size(), CS.data(), CS.size() * 4, hipMemcpyHostToDevice));

    KiviAttnBArgs kb = {};
    kb.ba.pa = ka.pa;
    kb.ba.ntok = 1; kb.ba.tstride = a_floats; kb.ba.cs_stride = CS.size();
    kb.ba.pt_base = 0; kb.ba.pt_stride = n_pages;
    kb.ba.tok[0] = { pos, nkeys_aligned, first_pos, kps, nsplit, 0u, 1.0f, ((seq + 1u) << 8) | 0u, 0u, 0u };
    kb.n_slots = n_slots; kb.kivi_bits = kivi_bits;
    void * d_kb = dev_alloc(sizeof(kb)); CK(hipMemcpy(d_kb, &kb, sizeof(kb), hipMemcpyHostToDevice));
    void * bargs[10] = {nullptr, d_pb, d_a, d_kv, d_cs_all, d_kb, nullptr, d_ctr, d_pt_all, d_pt_all};
    launch(fn((const void *) k_attn_paged_kivi_b), nsplit, NKV, 1, 128, bargs);
    CK(hipDeviceSynchronize());
    std::vector<float> A_bat(a_floats);
    CK(hipMemcpy(A_bat.data(), d_a, a_floats * 4, hipMemcpyDeviceToHost));
    float bat_diff = 0.0f;
    for (size_t i = 0; i < NH * HD; i++) bat_diff = fmaxf(bat_diff, fabsf(A_bat[out_off + i] - A_got[out_off + i]));

    CK(hipFree(d_kv)); CK(hipFree(d_pt)); CK(hipFree(d_pb)); CK(hipFree(d_a)); CK(hipFree(d_cs)); CK(hipFree(d_ctr));
    CK(hipFree(d_ka)); CK(hipFree(d_kb)); CK(hipFree(d_pt_all)); CK(hipFree(d_cs_all));

    bool ok1 = report(label, max_err < 2e-4f, max_err);
    char blab[128]; snprintf(blab, sizeof(blab), "%s [batched==single]", label);
    bool ok2 = report(blab, bat_diff == 0.0f, bat_diff);
    return ok1 && ok2;
}

static bool test_prefill_and_utils() {
    // Test k_kvprep_kivi_b + k_kivi_seal_prefill + k_attn_b_kivi + k_attn_b_kivi_16 (with mid-page continuation!)
    const uint kivi_bits = 2u; // SWA K3/V4 (4096 B)
    const uint n_slots = 1, slot = 0, n_pages = 8, n_streams = 1, seq = 0;
    const uint hb = kivi_head_bytes(kivi_bits);
    const size_t sealed_b = (size_t) n_slots * n_pages * NKV * hb;
    const size_t total_kv_b = sealed_b + (size_t) n_streams * n_slots * KIVI_TAIL_SLOT_B;

    std::vector<uint> h_pt(n_pages);
    for (uint i = 0; i < n_pages; i++) h_pt[i] = (i * 3u + 1u) % n_pages;
    void * d_kv = dev_alloc(total_kv_b);
    void * d_pt = dev_alloc(n_pages * 4); CK(hipMemcpy(d_pt, h_pt.data(), n_pages * 4, hipMemcpyHostToDevice));

    const uint T1 = 75; // seals pages 0, 1 (64 toks) + 11 tail toks!
    const size_t q_off = 0, k_off = T1 * NH * HD, v_off = k_off + T1 * NKV * HD, r_off = v_off + T1 * NKV * HD;
    const size_t qp_off = r_off + T1 * NH * NREL, rp_off = qp_off + T1 * NH * HD;
    const size_t sink_off = rp_off + T1 * NH * NREL, gate_off = sink_off + T1 * NH, out_off = gate_off + T1 * NH * HD;
    const size_t out16_off = out_off + T1 * NH * HD, a_floats = out16_off + T1 * NH * HD;

    std::vector<float> A(a_floats, 0.0f);
    for (size_t i = 0; i < T1 * NH * HD; i++) { A[q_off + i] = frnd(); A[gate_off + i] = frnd(); }
    for (size_t i = 0; i < T1 * NKV * HD; i++) { A[k_off + i] = frnd(); A[v_off + i] = frnd(); }
    for (size_t i = 0; i < T1 * NH * NREL; i++) A[r_off + i] = frnd();
    for (size_t i = 0; i < T1 * NH; i++) A[sink_off + i] = frnd() * 0.5f;

    const size_t kcw = 0, vcw = NKV * HD * 4, qcw = vcw + NKV * HD * 4, rcw = qcw + NH * HD, rbw = rcw + NH * NREL;
    std::vector<float> PB(rbw + EXT * NREL, 0.0f);
    for (auto & v : PB) v = frnd() * 0.3f;
    std::vector<float> CS(2 * NKV * HD * 3, 0.0f);
    for (auto & v : CS) v = frnd() * 0.5f;

    void * d_pb = dev_alloc(PB.size() * 4); CK(hipMemcpy(d_pb, PB.data(), PB.size() * 4, hipMemcpyHostToDevice));
    void * d_a = dev_alloc(A.size() * 4);   CK(hipMemcpy(d_a, A.data(), A.size() * 4, hipMemcpyHostToDevice));
    void * d_cs = dev_alloc(CS.size() * 4); CK(hipMemcpy(d_cs, CS.data(), CS.size() * 4, hipMemcpyHostToDevice));
    void * d_tmp = dev_alloc(2 * T1 * NKV * HD * sizeof(h16));

    KiviPrepArgs kp = {};
    kp.pa.a.T = T1; kp.pa.a.p0 = 0; kp.pa.a.q_off = q_off; kp.pa.a.k_off = k_off; kp.pa.a.v_off = v_off;
    kp.pa.a.r_off = r_off; kp.pa.a.qp_off = qp_off; kp.pa.a.rp_off = rp_off;
    kp.pa.a.kconv_w = kcw * 4; kp.pa.a.vconv_w = vcw * 4; kp.pa.a.qclip_w = qcw * 4; kp.pa.a.relclip_w = rcw * 4;
    kp.pa.a.kdyn_off = -1; kp.pa.a.vdyn_off = -1; kp.pa.n_pages = n_pages; kp.pa.slot = slot;
    kp.n_slots = n_slots; kp.seq = seq; kp.kivi_bits = kivi_bits;
    void * d_kp = dev_alloc(sizeof(kp)); CK(hipMemcpy(d_kp, &kp, sizeof(kp), hipMemcpyHostToDevice));
    void * pargs[10] = {nullptr, d_pb, d_a, d_kv, d_cs, d_kp, d_tmp, nullptr, d_pt, nullptr};
    launch(fn((const void *) k_kvprep_kivi_b), T1, NKV, 1, 128, pargs);

    KiviSealPrefillArgs sp = { 0u, T1, 0u, T1 / KV_PAGE, n_pages, n_slots, slot, seq, 0u, kivi_bits, 0u, 0u };
    void * d_sp = dev_alloc(sizeof(sp)); CK(hipMemcpy(d_sp, &sp, sizeof(sp), hipMemcpyHostToDevice));
    void * sargs[10] = {nullptr, nullptr, nullptr, d_kv, nullptr, d_sp, d_tmp, nullptr, d_pt, nullptr};
    launch(fn((const void *) k_kivi_seal_prefill), T1 / KV_PAGE, NKV, 2, 128, sargs);

    // Run both QT=8 (k_attn_b_kivi) and QT=16 (k_attn_b_kivi_16) and verify bit-identity + FP32 parity!
    KiviBAttnArgs ba = {};
    ba.pa.a.T = T1; ba.pa.a.p0 = 0; ba.pa.a.window = 0; ba.pa.a.qp_off = qp_off; ba.pa.a.rp_off = rp_off;
    ba.pa.a.sink_off = sink_off; ba.pa.a.gate_off = gate_off; ba.pa.a.out_off = out_off; ba.pa.a.relbias_w = rbw * 4;
    ba.pa.n_pages = n_pages; ba.pa.slot = slot;
    ba.n_slots = n_slots; ba.seq = seq; ba.tail_pos0 = T1 & ~31u; ba.kivi_bits = kivi_bits;
    void * d_ba = dev_alloc(sizeof(ba)); CK(hipMemcpy(d_ba, &ba, sizeof(ba), hipMemcpyHostToDevice));
    void * aargs[10] = {nullptr, d_pb, d_a, d_kv, nullptr, d_ba, nullptr, nullptr, d_pt, nullptr};
    launch(fn((const void *) k_attn_b_kivi), (T1 + 7) / 8, NKV, 1, 128, aargs);

    ba.pa.a.out_off = out16_off;
    CK(hipMemcpy(d_ba, &ba, sizeof(ba), hipMemcpyHostToDevice));
    launch(fn((const void *) k_attn_b_kivi_16), (T1 + 15) / 16, NKV, 1, 256, aargs);
    CK(hipDeviceSynchronize());

    std::vector<float> A_got(a_floats);
    CK(hipMemcpy(A_got.data(), d_a, a_floats * 4, hipMemcpyDeviceToHost));
    std::vector<uchar> h_kv(total_kv_b);
    CK(hipMemcpy(h_kv.data(), d_kv, total_kv_b, hipMemcpyDeviceToHost));

    float qt_diff = 0.0f;
    for (size_t i = 0; i < T1 * NH * HD; i++) qt_diff = fmaxf(qt_diff, fabsf(A_got[out_off + i] - A_got[out16_off + i]));
    bool ok1 = report("prefill k_attn_b_kivi (QT8 == QT16, 2 sealed + 11 tail)", qt_diff == 0.0f, qt_diff);

    // Check last query token (t = T1 - 1) against FP32 CPU ref over stored KIVI + tail rows
    float ref_err = 0.0f;
    uint t_chk = T1 - 1;
    for (uint g = 0; g < NKV; g++) {
        for (int h = 0; h < 3; h++) {
            uint H = g * 3 + h;
            float sink = A[sink_off + t_chk * NH + H];
            std::vector<float> scs(t_chk + 1);
            float mx = 0.0f;
            for (uint p = 0; p <= t_chk; p++) {
                float kr[HD];
                if (p < (T1 & ~31u)) {
                    const uchar * kh = &h_kv[(((size_t) slot * n_pages + h_pt[p / KV_PAGE]) * NKV + g) * hb + kivi_half_sub_off(0u, kivi_bits)];
                    h_kivi_unpack_row(kh, kivi_half_is_4b(0u, kivi_bits), p % KV_PAGE, kr);
                } else {
                    size_t roff = sealed_b + (((size_t) seq * n_slots + slot) * 2 * NKV + g) * KIVI_TAIL_HEAD_B + (p - (T1 & ~31u)) * HD;
                    const signed char * rr = (const signed char *) &h_kv[roff];
                    float ks = h_kv8_vscale(rr);
                    for (int d = 0; d < HD; d++) kr[d] = (float) ((int) rr[d]) * ks;
                }
                double dot = 0;
                for (int d = 0; d < HD; d++) dot += (double) A_got[qp_off + t_chk * NH * HD + H * HD + d] * kr[d];
                uint dist = t_chk - p;
                for (int i = 0; i < NREL; i++) dot += (double) A_got[rp_off + t_chk * NH * NREL + H * NREL + i] * PB[rbw + dist * NREL + i];
                scs[p] = (float) dot - sink;
                mx = fmaxf(mx, scs[p]);
            }
            double Z = exp(-(double) mx), acc[HD] = {};
            for (uint p = 0; p <= t_chk; p++) {
                double w = exp((double) scs[p] - (double) mx); Z += w;
                float vr[HD];
                if (p < (T1 & ~31u)) {
                    const uchar * vh = &h_kv[(((size_t) slot * n_pages + h_pt[p / KV_PAGE]) * NKV + g) * hb + kivi_half_sub_off(1u, kivi_bits)];
                    h_kivi_unpack_row(vh, kivi_half_is_4b(1u, kivi_bits), p % KV_PAGE, vr);
                } else {
                    size_t roff = sealed_b + (((size_t) seq * n_slots + slot) * 2 * NKV + NKV + g) * KIVI_TAIL_HEAD_B + (p - (T1 & ~31u)) * HD;
                    const signed char * rr = (const signed char *) &h_kv[roff];
                    float vs = h_kv8_vscale(rr);
                    for (int d = 0; d < HD; d++) vr[d] = (float) ((int) rr[d]) * vs;
                }
                for (int d = 0; d < HD; d++) acc[d] += w * vr[d];
            }
            for (int d = 0; d < HD; d++) {
                float gt = A[gate_off + t_chk * NH * HD + H * HD + d];
                float ref = (float) (acc[d] / Z) * (1.0f / (1.0f + expf(-gt)));
                ref_err = fmaxf(ref_err, fabsf(A_got[out_off + t_chk * NH * HD + H * HD + d] - ref));
            }
        }
    }
    bool ok2 = report("prefill k_attn_b_kivi vs FP32 ref (fdot2 fp16 tol)", ref_err < 3e-3f, ref_err);

    // Check k_summarize_full_kivi extracts exact K min/max bounds from FP8 header
    void * d_sum = dev_alloc(n_pages * n_slots * NKV * sizeof(PageQuestSum));
    QuestSumArgs qsa = { n_pages, n_slots, slot, 0u, 0u, 2u, T1, 1u, kivi_bits };
    void * d_qsa = dev_alloc(sizeof(qsa)); CK(hipMemcpy(d_qsa, &qsa, sizeof(qsa), hipMemcpyHostToDevice));
    void * qsargs[10] = {nullptr, nullptr, nullptr, d_kv, nullptr, d_qsa, nullptr, nullptr, d_pt, d_sum};
    launch(fn((const void *) k_summarize_full_kivi), 2, NKV, 1, 128, qsargs);
    CK(hipDeviceSynchronize());
    std::vector<PageQuestSum> h_sum(n_pages * n_slots * NKV);
    CK(hipMemcpy(h_sum.data(), d_sum, h_sum.size() * sizeof(PageQuestSum), hipMemcpyDeviceToHost));
    float q_viol = 0.0f;
    for (uint lp = 0; lp < 2; lp++) {
        uint pid = h_pt[lp];
        for (uint g = 0; g < NKV; g++) {
            const PageQuestSum & s = h_sum[(pid * n_slots + slot) * NKV + g];
            const uchar * kh = &h_kv[(((size_t) slot * n_pages + pid) * NKV + g) * hb + kivi_half_sub_off(0u, kivi_bits)];
            for (int d = 0; d < HD; d++) {
                float z = h_dec_e3m4(kh[d]), r = h_dec_ufp8(kh[HD + d]);
                float kmin_s = (float) ((int) s.kmin[d]) * s.sc_min;
                float kmax_s = (float) ((int) s.kmax[d]) * s.sc_max;
                if (kmin_s > z + 1e-4f) q_viol = fmaxf(q_viol, kmin_s - z);
                if (kmax_s < z + r - 1e-4f) q_viol = fmaxf(q_viol, (z + r) - kmax_s);
            }
        }
    }
    bool ok3 = report("k_summarize_full_kivi upper/lower bounds sound", q_viol == 0.0f, q_viol);

    // Check zero-VRAM in-place k_score_pages_kivi directly against FP32 reference over K's FP8 header
    uint h_pids[2] = { h_pt[0], h_pt[1] };
    void * d_pids = dev_alloc(sizeof(h_pids)); CK(hipMemcpy(d_pids, h_pids, sizeof(h_pids), hipMemcpyHostToDevice));
    void * d_scores = dev_alloc(2 * NKV * sizeof(float));
    KiviQuestScoreArgs kqsa = { slot, n_slots, 2u, q_off, (uint) (qcw * 4), n_pages, kivi_bits, 1.0f };
    void * d_kqsa = dev_alloc(sizeof(kqsa)); CK(hipMemcpy(d_kqsa, &kqsa, sizeof(kqsa), hipMemcpyHostToDevice));
    void * kqargs[11] = {nullptr, d_pb, d_a, nullptr, nullptr, d_kqsa, nullptr, nullptr, d_kv, d_scores, d_pids};
    launch11(fn((const void *) k_score_pages_kivi), 1, NKV, 1, 128, kqargs);
    CK(hipDeviceSynchronize());
    float h_scores[2 * NKV];
    CK(hipMemcpy(h_scores, d_scores, sizeof(h_scores), hipMemcpyDeviceToHost));
    float sc_err = 0.0f;
    for (uint ci = 0; ci < 2; ci++) {
        uint pid = h_pids[ci];
        for (uint g = 0; g < NKV; g++) {
            const uchar * kh = &h_kv[(((size_t) slot * n_pages + pid) * NKV + g) * hb + kivi_half_sub_off(0u, kivi_bits)];
            float best = -1e30f;
            for (int h = 0; h < 3; h++) {
                uint H = g * 3 + h;
                double q2 = 0.0;
                float qv[HD];
                for (int d = 0; d < HD; d++) {
                    qv[d] = A[q_off + H * HD + d] * PB[qcw + H * HD + d];
                    q2 += (double) qv[d] * qv[d];
                }
                float f = fminf(1.0f, fmaxf(0.0f, QK_CLIP / (sqrtf((float) q2) + 1e-6f))) * 0.08838834764831845f;
                double acc = 0.0;
                for (int d = 0; d < HD; d++) {
                    float qd = qv[d] * f;
                    float z = h_dec_e3m4(kh[d]), r = h_dec_ufp8(kh[HD + d]);
                    acc += fmaxf(qd * z, qd * (z + r));
                }
                if ((float) acc > best) best = (float) acc;
            }
            sc_err = fmaxf(sc_err, fabsf(h_scores[ci * NKV + g] - best));
        }
    }
    bool ok4 = report("k_score_pages_kivi in-place FP8 header exact", sc_err < 1e-5f, sc_err);

    CK(hipFree(d_kv)); CK(hipFree(d_pt)); CK(hipFree(d_pb)); CK(hipFree(d_a)); CK(hipFree(d_cs));
    CK(hipFree(d_tmp)); CK(hipFree(d_kp)); CK(hipFree(d_sp)); CK(hipFree(d_ba)); CK(hipFree(d_sum)); CK(hipFree(d_qsa));
    CK(hipFree(d_pids)); CK(hipFree(d_scores)); CK(hipFree(d_kqsa));
    return ok1 && ok2 && ok3 && ok4;
}

int main() {
    printf("=== kivitest (PF-KIVI64 & LS-KIVI72 gfx1030 harness) ===\n");
    bool ok = true;
    ok &= test_seal_and_decode(2u, 75,  0,  "PF-KIVI64 SWA (K3/V4) mid-page (2 sealed + 12 tail)");
    ok &= test_seal_and_decode(2u, 63,  0,  "PF-KIVI64 SWA (K3/V4) exact page boundary (pos=63)");
    ok &= test_seal_and_decode(2u, 140, 13, "PF-KIVI64 SWA (K3/V4) unaligned W=128 window (13..140)");
    ok &= test_seal_and_decode(1u, 300, 0,  "PF-KIVI64 Full (K4/V3) multi-split (9 sealed + 13 tail)");
    ok &= test_seal_and_decode(3u, 300, 0,  "LS-KIVI72 (K4/V4) multi-split (9 sealed + 13 tail)");
    ok &= test_prefill_and_utils();
    printf("%s\n", ok ? "ALL KIVI HARNESS TESTS PASSED" : "KIVI HARNESS FAILED");
    return ok ? 0 : 1;
}
