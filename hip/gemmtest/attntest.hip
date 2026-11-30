// Isolated check of the hand-written prefill attention (src/hip_attn.hip, k_attn_b) against
// (a) the kernel it replaces -- the mechanical translation of prefill.metal's k_attn_b, kept below
// verbatim as k_attn_b_ref -- and (b) a double-precision reference of the same arithmetic over the
// same bytes. Tiny buffers, no model file; a kernel that disagrees here must not be wired in.
//
//   cd hip/gemmtest && hipcc -O3 --offload-arch=gfx1030 -I ../../erisinky/src -I ../../erisinky/hip -o attn attntest.hip
//   ./attn          (in the container: -I /w/src -I /w/hip)
//
// Covered: full causal attention, a sliding window narrower than the tile, a non-zero kpos0 (the
// sliding-window scratch the engine hands the kernel), a partial last tile (nq < AQT), p0 > 0, and a
// timing case at a prefill-sized prompt for both kernels.
#include "kernels.hip"
#include <vector>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>

// ------------------------------------------------------------------------------------------------
// the kernel this one replaces (generated from prefill.metal by hip/gen.py before this change)
__device__ __forceinline__ void k_attn_b_ref(const uchar * PB, float * A, kv_t * KV, AttnBArgs & a, v2u tgp, ushort tid) {
    __shared__ h16 qs[AQT * 3][HD];
    __shared__ h16 ks[32][HD];
    __shared__ h16 vs[32][HD];
    __shared__ float ss[AQT * 3][33];
    __shared__ float rs[AQT * 3][NREL];
    __shared__ float sk[AQT * 3];
    __shared__ float alpha[AQT * 3];
    const uint g = tgp.y, t0 = tgp.x * AQT;
    const uint nq = min((uint) AQT, a.T - t0);
    for (uint i = tid; i < AQT * 3 * HD; i += 128) {
        const uint row = i / HD, d = i % HD, tt = row / 3, h = row % 3;
        qs[row][d] = tt < nq ? h16(A[a.qp_off + (t0 + tt) * (NH * HD) + (g * 3 + h) * HD + d]) : h16(0);
    }
    if (tid < AQT * 3 * 4) {
        const uint row = tid / 4, part = tid % 4, tt = row / 3, h = row % 3;
        for (int i = 0; i < 4; i++) rs[row][part * 4 + i] = tt < nq ? A[a.rp_off + (t0 + tt) * (NH * NREL) + (g * 3 + h) * NREL + part * 4 + i] : 0.0f;
    }
    if (tid < AQT * 3) { const uint tt = tid / 3, h = tid % 3; sk[tid] = tt < nq ? A[a.sink_off + (t0 + tt) * NH + g * 3 + h] : 0.0f; }
     const float * relb = ( const float *) (PB + a.relbias_w);
    const uint plast = a.p0 + t0 + nq - 1;
    const uint pfirst = a.p0 + t0;
    const uint kstart = (a.window > 0 && pfirst + 1 > a.window) ? pfirst + 1 - a.window : 0;
    float o[AQT * 3];
    for (int r = 0; r < AQT * 3; r++) o[r] = 0;
    
    float m[AQT * 3], l[AQT * 3];
    for (int r = 0; r < AQT * 3; r++) { m[r] = 0.0f; l[r] = 1.0f; }
    threadgroup_barrier(0);
    for (uint kc = kstart; kc <= plast; kc += 32) {
        const uint nk = min(32u, plast + 1 - kc);
        for (uint i = tid; i < 32 * HD / 4; i += 128) {
            const uint j = i / (HD / 4), d4 = i % (HD / 4);
            const uint p = kc + min(j, nk - 1);
            const uint idx = (uint) ((int) p - a.kpos0);
#ifdef KV8
             const kv_t * krow = KV + a.k_base + (g * a.cap + idx) * HD, * vrow = KV + a.v_base + (g * a.cap + idx) * HD;
            (( v4h *) ks[j])[d4] = mk_v4h(mk_v4f(mk_v4c(*( const p_c4 *) (krow + d4 * 4))) * kv_vscale(krow));
            (( v4h *) vs[j])[d4] = mk_v4h(mk_v4f(mk_v4c(*( const p_c4 *) (vrow + d4 * 4))) * kv_vscale(vrow));
#else
            (( v4h *) ks[j])[d4] = *( const v4h *) (KV + a.k_base + (g * a.cap + idx) * HD + d4 * 4);
            (( v4h *) vs[j])[d4] = *( const v4h *) (KV + a.v_base + (g * a.cap + idx) * HD + d4 * 4);
#endif
        }
        threadgroup_barrier(0);
        
        for (uint i = tid; i < AQT * 3 * 32; i += 128) {
            const uint row = i / 32, j = i % 32, tt = row / 3;
            const uint qp = a.p0 + t0 + tt, kp = kc + j;
            float s = -INFINITY;
            if (j < nk && tt < nq && kp <= qp && (a.window == 0 || qp - kp < a.window)) {
                float acc = 0;
                for (int d4 = 0; d4 < HD / 4; d4++)
                    acc += dot(mk_v4f((( const v4h *) qs[row])[d4]), mk_v4f((( const v4h *) ks[j])[d4]));
                const uint dist = qp - kp;
                if (dist < EXT) for (int r = 0; r < NREL; r++) acc += rs[row][r] * relb[dist * NREL + r];
                s = acc - sk[row];
            }
            ss[row][j] = s;
        }
        threadgroup_barrier(0);
        
        for (int r = 0; r < AQT * 3; r++) {
            float mx = m[r];
            for (uint j = 0; j < nk; j++) mx = max(mx, ss[r][j]);
            const float f = exp(m[r] - mx);
            l[r] *= f; o[r] *= f; m[r] = mx;
        }
        threadgroup_barrier(0);
        for (uint i = tid; i < AQT * 3 * 32; i += 128) { const uint row = i / 32, j = i % 32; ss[row][j] = j < nk ? exp(ss[row][j] - m[row]) : 0.0f; }
        threadgroup_barrier(0);
        for (int r = 0; r < AQT * 3; r++) {
            float acc = 0, ls = 0;
            for (uint j = 0; j < nk; j++) { const float p = ss[r][j]; ls += p; acc += p * float(vs[j][tid]); }
            l[r] += ls; o[r] += acc;
        }
        threadgroup_barrier(0);
    }
    for (int r = 0; r < AQT * 3; r++) {
        const uint tt = r / 3, h = r % 3;
        if (tt < nq) {
            const uint i = (t0 + tt) * (NH * HD) + (g * 3 + h) * HD + tid;
            A[a.out_off + i] = o[r] / l[r] * sigm(A[a.gate_off + i]);
        }
    }
}
// ------------------------------------------------------------------------------------------------
static uint rng = 123456789u;
static uint rnd() { rng = rng * 1664525u + 1013904223u; return rng >> 9; }
static float frnd() { return (float) (rnd() % 2000) / 1000.0f - 1.0f; }

static void * dev_alloc(size_t n) { void * p = nullptr; if (hipMalloc(&p, n)) { printf("hipMalloc(%zu) failed\n", n); exit(1); } return p; }
static hipFunction_t fn(const void * sym) { hipFunction_t f = nullptr; if (hipGetFuncBySymbol(&f, sym)) { printf("symbol lookup failed\n"); exit(1); } return f; }

// the reference kernel behind the same buffer-slot ABI as k_attn_b, so the two can be launched with
// the same argument array
extern "C" __global__ void k_attn_b_ref_k(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    kv_t * KV = (kv_t *) __b3;
    AttnBArgs & a = *(AttnBArgs *) __b5;
    k_attn_b_ref(PB, A, KV, a, mk_v2u(blockIdx.x, blockIdx.y), (ushort) threadIdx.x);
}

struct Case { uint T, p0, window, cap, kpos0; const char * what; };

#ifdef KV8
// host-side decode of a kv8 record: the scale code is the low bit of the first eight bytes
static uint host_kv_code(const kv_t * row) {
    uint c = 0;
    for (uint i = 0; i < 8; i++) c |= ((uint) ((const uchar *) row)[i] & 1u) << (7 - i);
    return c;
}
static float host_kv_scale(uint c) { return (float) (8u + (c & 7u)) * ldexpf(1.0f, (int) (c >> 3) - 20); }
#endif

// everything the kernel reads, laid out the way the engine lays it out
struct Fixture {
    uint T, cap, kpos0;
    std::vector<float> A;        // q rows, rel rows, sinks, gates, outputs
    std::vector<kv_t> KV;        // [k_base | v_base] each NKV * cap * HD cache elements
    std::vector<h16> KVref;      // the same rows as the kernels' staging reads them (double reference)
    std::vector<float> PB;       // relative-bias table: EXT * NREL floats
    AttnBArgs a;
    size_t qp_off, rp_off, sink_off, gate_off, out_off, k_base, v_base;

    Fixture(const Case & c) : T(c.T), cap(c.cap), kpos0(c.kpos0) {
        qp_off = 0;
        rp_off = qp_off + (size_t) T * NH * HD;
        sink_off = rp_off + (size_t) T * NH * NREL;
        gate_off = sink_off + (size_t) T * NH;
        out_off = gate_off + (size_t) T * NH * HD;
        A.assign(out_off + (size_t) T * NH * HD, 0.0f);
        for (size_t i = 0; i < (size_t) T * NH * HD; i++) A[qp_off + i] = frnd();
        for (size_t i = 0; i < (size_t) T * NH * NREL; i++) A[rp_off + i] = frnd();
        for (size_t i = 0; i < (size_t) T * NH; i++) A[sink_off + i] = frnd();
        for (size_t i = 0; i < (size_t) T * NH * HD; i++) A[gate_off + i] = frnd();
        k_base = 0; v_base = (size_t) NKV * cap * HD;
        KV.assign(2 * v_base, (kv_t) 0);
#ifdef KV8
        // valid records: int8 payload, sane in-row scale code (0.0625 .. 0.117)
        for (size_t row = 0; row < KV.size() / HD; row++) {
            kv_t * r = KV.data() + row * HD;
            for (uint d = 0; d < HD; d++) r[d] = (kv_t) ((int) (rnd() % 254u) - 127);
            const uint c = 104 + (uint) (row % 8);
            for (uint i = 0; i < 8; i++) r[i] = (kv_t) ((r[i] & ~1) | ((c >> (7 - i)) & 1u));
        }
#else
        for (size_t i = 0; i < KV.size(); i++) KV[i] = (h16) (2.0f * frnd());
#endif
        KVref.assign(KV.size(), (h16) 0);
        for (size_t row = 0; row < KV.size() / HD; row++) {
            const kv_t * r = KV.data() + row * HD;
            h16 * rr = KVref.data() + row * HD;
#ifdef KV8
            const float s = host_kv_scale(host_kv_code(r));
            for (uint d = 0; d < HD; d++) rr[d] = (h16) ((float) (int) r[d] * s);
#else
            for (uint d = 0; d < HD; d++) rr[d] = (h16) r[d];
#endif
        }
        PB.assign((size_t) EXT * NREL, 0.0f);
        for (size_t i = 0; i < PB.size(); i++) PB[i] = 0.5f * frnd();
        a = AttnBArgs{};
        a.T = T; a.p0 = c.p0; a.ring = 0; a.cap = cap; a.k_base = (uint) k_base; a.v_base = (uint) v_base;
        a.window = c.window; a.qp_off = (uint) qp_off; a.rp_off = (uint) rp_off; a.sink_off = (uint) sink_off;
        a.gate_off = (uint) gate_off; a.out_off = (uint) out_off; a.relbias_w = 0; a.ghalf = 0;
        a.kpos0 = (int) kpos0; a.pad2 = 0;
    }
};

// the arithmetic the kernel has to compute, in double: per query row, the keys [qp+1-window, qp] (or
// [0, qp] without a window) clipped at 0, m seeded with the zero-logit sink, l seeded with 1
static void ref_attn(const Fixture & F, std::vector<double> & out) {
    out.assign((size_t) F.T * NH * HD, 0.0);
    for (uint t = 0; t < F.T; t++) {
        const uint qp = F.a.p0 + t;
        for (uint H = 0; H < NH; H++) {
            const uint g = H / 3;
            const float * rs = &F.A[F.rp_off + (size_t) t * NH * NREL + H * NREL];
            const double sk = F.A[F.sink_off + (size_t) t * NH + H];
            const uint klo = (F.a.window > 0 && qp + 1 > F.a.window) ? qp + 1 - F.a.window : 0;
            std::vector<double> q(HD), s, o(HD, 0.0);
            for (uint d = 0; d < HD; d++) q[d] = (double) (h16) F.A[F.qp_off + (size_t) t * NH * HD + H * HD + d];
            double m = 0.0;
            for (uint kp = klo; kp <= qp; kp++) {
                const size_t idx = (size_t) ((int) kp - F.a.kpos0);
                const h16 * krow = &F.KVref[F.k_base + ((size_t) g * F.cap + idx) * HD];
                double acc = 0.0;
                for (uint d = 0; d < HD; d++) acc += q[d] * (double) krow[d];
                const uint dist = qp - kp;
                if (dist < EXT) for (uint r = 0; r < NREL; r++) acc += (double) rs[r] * (double) F.PB[dist * NREL + r];
                acc -= sk;
                s.push_back(acc);
                m = std::max(m, acc);
            }
            double l = exp(-m);
            for (uint kp = klo; kp <= qp; kp++) {
                const size_t idx = (size_t) ((int) kp - F.a.kpos0);
                const h16 * vrow = &F.KVref[F.v_base + ((size_t) g * F.cap + idx) * HD];
                const double p = exp(s[kp - klo] - m);
                l += p;
                for (uint d = 0; d < HD; d++) o[d] += p * (double) vrow[d];
            }
            for (uint d = 0; d < HD; d++) {
                const size_t i = (size_t) t * NH * HD + H * HD + d;
                out[i] = o[d] / l * (1.0 / (1.0 + exp(-(double) F.A[F.gate_off + i])));
            }
        }
    }
}

static double rel_max(const std::vector<float> & got, const std::vector<float> & ref, size_t n, size_t off) {
    double scale = 0, ma = 0;
    for (size_t i = 0; i < n; i++) scale = std::max(scale, fabs((double) ref[off + i]));
    for (size_t i = 0; i < n; i++) ma = std::max(ma, fabs((double) got[off + i] - ref[off + i]));
    return ma / (scale + 1e-30);
}
static double rel_max(const std::vector<float> & got, const std::vector<double> & ref, size_t n, size_t off) {
    double scale = 0, ma = 0;
    for (size_t i = 0; i < n; i++) scale = std::max(scale, fabs(ref[i]));
    for (size_t i = 0; i < n; i++) ma = std::max(ma, fabs((double) got[off + i] - ref[i]));
    return ma / (scale + 1e-30);
}
static bool report(const char * what, double rel, double limit) {
    const bool good = rel <= limit;
    printf("  %-46s max rel diff = %.2e  %s\n", what, rel, good ? "ok" : "MISMATCH");
    return good;
}

// where does the new kernel's output live relative to the reference: row and dim mapping
static void diag_map(const Fixture & F, const std::vector<float> & got, const std::vector<double> & ref) {
    for (uint t = 0; t < 3; t++) for (uint H = 0; H < 2; H++) {
        const size_t i0 = F.out_off + (size_t) t * NH * HD + H * HD;
        double best = 1e30; uint bt = 0, bH = 0;
        for (uint t2 = 0; t2 < F.T; t2++) for (uint H2 = 0; H2 < NH; H2++) {
            double m = 0;
            for (uint d = 0; d < HD; d++) m = std::max(m, fabs((double) got[i0 + d] - ref[(size_t) t2 * NH * HD + H2 * HD + d]));
            if (m < best) { best = m; bt = t2; bH = H2; }
        }
        printf("    (t=%u,H=%u) best ref row (t=%u,H=%u) maxdiff %.2e | new %.4f %.4f %.4f %.4f ref %.4f %.4f %.4f %.4f\n",
               t, H, bt, bH, best, got[i0], got[i0+1], got[i0+2], got[i0+3],
               ref[(size_t) bt*NH*HD+bH*HD], ref[(size_t) bt*NH*HD+bH*HD+1], ref[(size_t) bt*NH*HD+bH*HD+2], ref[(size_t) bt*NH*HD+bH*HD+3]);
        if (best < 1e-4) {
            printf("      dim map:");
            for (uint d = 0; d < 12; d++) {
                double bm = 1e30; uint bd = 0;
                for (uint d2 = 0; d2 < HD; d2++) { const double m = fabs((double) got[i0 + d] - ref[(size_t) bt*NH*HD+bH*HD+d2]); if (m < bm) { bm = m; bd = d2; } }
                printf(" %u->%u", d, bd);
            }
            printf("\n");
        }
    }
}

static bool test_case(const Case & c) {
    printf("%s (T=%u p0=%u window=%u kpos0=%u)\n", c.what, c.T, c.p0, c.window, c.kpos0);
    Fixture F(c);
    std::vector<float> A0 = F.A;    // the inputs every run starts from

    void * PBd = dev_alloc(F.PB.size() * 4);
    void * Ad = dev_alloc(F.A.size() * 4);
    void * KVd = dev_alloc(F.KV.size() * sizeof(kv_t));
    hipMemcpy(PBd, F.PB.data(), F.PB.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(KVd, F.KV.data(), F.KV.size() * sizeof(kv_t), hipMemcpyHostToDevice);
    hipFunction_t fnew = fn((const void *) k_attn_b), fold = fn((const void *) k_attn_b_ref_k);
    void * a_dev = dev_alloc(sizeof(AttnBArgs));
    hipMemcpy(a_dev, &F.a, sizeof(AttnBArgs), hipMemcpyHostToDevice);
    void * zero = nullptr;
    void * aa[6] = {&zero, &PBd, &Ad, &KVd, &zero, &a_dev};
    const uint gx = (F.T + AQT - 1) / AQT;

    std::vector<float> newout(F.A.size()), oldout(F.A.size());
    hipMemcpy(Ad, A0.data(), A0.size() * 4, hipMemcpyHostToDevice);
    hipModuleLaunchKernel(fold, gx, NKV, 1, 128, 1, 1, 0, nullptr, aa, nullptr);
    hipMemcpy(oldout.data(), Ad, A0.size() * 4, hipMemcpyDeviceToHost);
    hipMemcpy(Ad, A0.data(), A0.size() * 4, hipMemcpyHostToDevice);
    hipModuleLaunchKernel(fnew, gx, NKV, 1, 128, 1, 1, 0, nullptr, aa, nullptr);
    if (hipDeviceSynchronize() || hipGetLastError()) { printf("  kernel error: %s\n", hipGetErrorString(hipGetLastError())); return false; }
    hipMemcpy(newout.data(), Ad, A0.size() * 4, hipMemcpyDeviceToHost);

    const size_t n = (size_t) F.T * NH * HD;
    bool ok = true;
    // the two kernels sum in different orders (fp16 pairs in the dot, a shuffle tree for the row sums),
    // so they agree to fp32 reassociation, not bit for bit; both are held to the double reference below
#ifdef KV8
    // kv8 stages int8 * a row scale: this fixture's ~8-15 magnitude makes the fp16 dot's reassociation
    // ~3e-5 relative, which the old kernel also shows against the double reference. Bit-exact kv8
    // coverage is in pagedtest.hip.
    const double limit = 5e-5;
#else
    const double limit = 1e-5;
#endif
    ok &= report("new vs the kernel it replaces", rel_max(newout, oldout, n, F.out_off), limit);
    std::vector<double> ref;
    ref_attn(F, ref);
    ok &= report("old vs double-precision reference", rel_max(oldout, ref, n, F.out_off), limit);
    ok &= report("new vs double-precision reference", rel_max(newout, ref, n, F.out_off), limit);
    if (getenv("ATTN_DIAG")) diag_map(F, newout, ref);
    // the same argmax inside every output row: the discrete quantity the gates ride on
    uint diff = 0, rows = 0;
    for (uint t = 0; t < F.T; t++) for (uint H = 0; H < NH; H++) {
        const size_t i0 = F.out_off + (size_t) t * NH * HD + H * HD;
        size_t an = 0, ao = 0;
        for (uint d = 1; d < HD; d++) { if (newout[i0 + d] > newout[i0 + an]) an = d; if (oldout[i0 + d] > oldout[i0 + ao]) ao = d; }
        rows++;
        if (an != ao) diff++;
    }
    const bool same = diff == 0;
    printf("  %-46s %u/%u rows differ  %s\n", "argmax per (token, head)", diff, rows, same ? "ok" : "MISMATCH");
    ok &= same;
    hipFree(PBd); hipFree(Ad); hipFree(KVd); hipFree(a_dev);
    return ok;
}

// kernel-level throughput at prefill size, both kernels on the same buffers
static void speed(uint T) {
    Case c{T, 0, 0, T + 64, 0, "timing"};
    Fixture F(c);
    void * PBd = dev_alloc(F.PB.size() * 4), * Ad = dev_alloc(F.A.size() * 4), * KVd = dev_alloc(F.KV.size() * sizeof(kv_t));
    void * a_dev = dev_alloc(sizeof(AttnBArgs));
    hipMemcpy(PBd, F.PB.data(), F.PB.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(Ad, F.A.data(), F.A.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(KVd, F.KV.data(), F.KV.size() * sizeof(kv_t), hipMemcpyHostToDevice);
    hipMemcpy(a_dev, &F.a, sizeof(AttnBArgs), hipMemcpyHostToDevice);
    void * zero = nullptr;
    void * aa[6] = {&zero, &PBd, &Ad, &KVd, &zero, &a_dev};
    const uint gx = (T + AQT - 1) / AQT;
    const double macs = (double) NH * HD * 2 * ((double) T * (T + 1) / 2);
    hipFunction_t fs[2] = {fn((const void *) k_attn_b_ref_k), fn((const void *) k_attn_b)};
    const char * names[2] = {"old k_attn_b", "new k_attn_b_h"};
    printf("\nkernel throughput, T=%u (one kv-group grid slice per NKV, %u blocks, 128 threads)\n", T, gx * NKV);
    for (int k = 0; k < 2; k++) {
        for (int i = 0; i < 3; i++) hipModuleLaunchKernel(fs[k], gx, NKV, 1, 128, 1, 1, 0, nullptr, aa, nullptr);
        hipDeviceSynchronize();
        hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
        const int reps = 20;
        hipEventRecord(e0);
        for (int i = 0; i < reps; i++) hipModuleLaunchKernel(fs[k], gx, NKV, 1, 128, 1, 1, 0, nullptr, aa, nullptr);
        hipEventRecord(e1); hipEventSynchronize(e1);
        float ms = 0; hipEventElapsedTime(&ms, e0, e1);
        const double best = ms / reps;
        printf("  %-16s %8.3f ms  %6.3f TMAC/s\n", names[k], best, macs / (best * 1e-3) / 1e12);
        hipEventDestroy(e0); hipEventDestroy(e1);
    }
    hipFree(PBd); hipFree(Ad); hipFree(KVd); hipFree(a_dev);
}

int main() {
    hipDeviceProp_t prop; hipGetDeviceProperties(&prop, 0);
    printf("device: %s (%d CUs)\n", prop.name, prop.multiProcessorCount);
    bool ok = true;
    printf("\ncorrectness: new kernel vs the old kernel and vs a double-precision reference\n");
    ok &= test_case(Case{64, 0, 0, 64 + 64, 0, "full causal attention"});
    ok &= test_case(Case{64, 0, 16, 64 + 64, 0, "sliding window inside the tile span"});
    ok &= test_case(Case{40, 100, 24, 40 + 96, 68, "p0 > 0, window, non-zero kpos0 (swa scratch)"});
    ok &= test_case(Case{13, 0, 0, 13 + 64, 0, "partial last tile (nq < AQT)"});
    ok &= test_case(Case{96, 0, 35, 96 + 64, 0, "window wider than a tile, odd size"});
    speed(512);
    printf("\n%s\n", ok ? "ALL OK" : "FAILED");
    return ok ? 0 : 1;
}
