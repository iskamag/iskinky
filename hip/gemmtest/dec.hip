
// Microbenchmark + equality test for the hand-written decode kernels in src/hip_dec.hip.
//
// Both the mechanically translated Metal kernels (hip/gemmtest/dec_base.gen.hip, a verbatim snapshot of
// src/kernels.hip at the port's HEAD) and the new ones run on identical random data, then the outputs
// are compared value by value and both are timed over the same launch count. Tiny shapes: no model file.
//
//   build & run (from hip/gemmtest):  hipcc -O3 --offload-arch=gfx1030 -I ../../erisinky/src -o dec dec.hip && ./dec
//
// The MoE cases use the production shapes (E=2304, FF=1152, TOPK=8, all 8 experts routed) so the GB/s
// numbers are directly comparable with `inkling kmoe`.

#include "kernels.hip"              // Metal-derived structs/helpers (and hip_dec.hip); -I <erisinky>/src
#include "dec_base.gen.hip"          // k_mv_base / k_moe_gu_base / k_moe_down_base
#include <vector>
#include <cstdio>
#include <cstring>
#include <cmath>

static uint rng = 12345;
static uint rnd() { rng = rng * 1664525u + 1013904223u; return rng >> 8; }
static float frnd() { return (float)(rnd() % 2000) / 1000.0f - 1.0f; }

// one quantized row of K weights, plausible header values (same generator as test.hip)
static void make_row(std::vector<uchar> & dst, uint wtype, uint k) {
    if (wtype == 12) {
        dst.resize(k / 256 * 144);
        for (uint b = 0; b < k / 256; b++) {
            uchar * p = dst.data() + b * 144;
            *(h16 *) p = (h16) 0.011f;
            *(h16 *) (p + 2) = (h16) 0.007f;
            for (int i = 0; i < 12; i++) p[4 + i] = (uchar) (rnd() & 63);
            for (int i = 0; i < 128; i++) p[16 + i] = (uchar) rnd();
        }
    } else if (wtype == 14) {
        dst.resize(k / 256 * 210);
        for (uint b = 0; b < k / 256; b++) {
            uchar * p = dst.data() + b * 210;
            for (int i = 0; i < 128; i++) p[i] = (uchar) rnd();
            for (int i = 0; i < 64; i++) p[128 + i] = (uchar) rnd();
            for (int i = 0; i < 16; i++) p[192 + i] = (signed char) (rnd() & 63);
            *(h16 *) (p + 208) = (h16) 0.004f;
        }
    } else if (wtype == 8) {
        dst.resize(k / 32 * 34);
        for (uint b = 0; b < k / 32; b++) {
            uchar * p = dst.data() + b * 34;
            *(h16 *) p = (h16) 0.01f;
            for (int i = 0; i < 32; i++) p[2 + i] = (uchar) rnd();
        }
    } else if (wtype == 6) {
        dst.resize(k / 32 * 22);
        for (uint b = 0; b < k / 32; b++) {
            uchar * p = dst.data() + b * 22;
            *(h16 *) p = (h16) 0.01f;
            for (int i = 0; i < 4; i++) p[2 + i] = (uchar) rnd();
            for (int i = 0; i < 16; i++) p[6 + i] = (uchar) rnd();
        }
    } else {
        dst.resize(k * 2);
        for (uint i = 0; i < k; i++) {
            const float v = frnd() * 0.1f;
            uint u; memcpy(&u, &v, 4);
            *(ushort *) (dst.data() + 2 * i) = (ushort) (u >> 16);
        }
    }
}

static void * dev_alloc(size_t n) { void * p = nullptr; if (hipMalloc(&p, n)) { printf("hipMalloc(%zu) failed\n", n); exit(1); } return p; }

static hipFunction_t fn(const void * sym) { hipFunction_t f = nullptr; if (hipGetFuncBySymbol(&f, sym)) { printf("symbol lookup failed\n"); exit(1); } return f; }


// launch `reps` times and return the best wall time of the batch, in ms
struct TimeIt {
    double best = 1e30;
    void run(hipFunction_t f, uint gx, uint gy, uint bx, void ** args, int reps) {
        for (int i = 0; i < reps; i++) { hipModuleLaunchKernel(f, gx, gy, 1, bx, 1, 1, 0, nullptr, args, nullptr); }
        hipDeviceSynchronize();
        hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
        hipEventRecord(e0);
        for (int i = 0; i < reps; i++) { hipModuleLaunchKernel(f, gx, gy, 1, bx, 1, 1, 0, nullptr, args, nullptr); }
        hipEventRecord(e1); hipEventSynchronize(e1);
        float ms = 0; hipEventElapsedTime(&ms, e0, e1);
        best = std::min(best, (double) ms / reps);      // ms per launch
        hipEventDestroy(e0); hipEventDestroy(e1);
    }
    double gbs(size_t bytes) const { return (double) bytes / (best * 1e-3) / 1e9; }
};

static bool compare(const char * what, const float * got, const float * ref, size_t n) {
    double ma = 0, mr = 0, scale = 0; size_t bad = 0, where = 0;
    for (size_t i = 0; i < n; i++) scale = std::max(scale, fabs((double) ref[i]));
    for (size_t i = 0; i < n; i++) {
        const double d = fabs((double) got[i] - (double) ref[i]);
        const double r = d / (fabs((double) ref[i]) + 1e-3);
        if (d > 2e-3 * scale) { if (!bad) where = i; bad++; }     // fp32 reassociation noise scales with |ref|
        if (d > ma) { ma = d; }
        if (r > mr) mr = r;
    }
    printf("  %-22s max_abs %.3e (%.2e of |ref|max)  max_rel %.3e  outliers %zu %s\n", what, ma, ma / (scale + 1e-30), mr, bad, bad ? "MISMATCH" : "ok");
    if (bad) printf("    first outlier at %zu: got %.6f ref %.6f\n", where, got[where], ref[where]);
    return bad == 0;
}

// ------------------------------------------------------------------ MoE gate+up and down
static bool test_moe(uint dn_type) {
    const uint NEXP_T = 8;
    const uint rb_gu = E / 256 * 144, rb_dn = (dn_type == 8 ? FF / 32 * 34 : FF / 32 * 22);
    const size_t gu_bytes = (size_t) NEXP_T * 2 * FF * rb_gu;      // 2304 rows per expert
    const size_t dn_bytes = (size_t) NEXP_T * E * rb_dn;           // 2304 rows per expert
    std::vector<uchar> gu(gu_bytes), dn(dn_bytes), row;
    for (uint e = 0; e < NEXP_T; e++)
        for (uint r = 0; r < 2 * FF; r++) { make_row(row, 12, E); memcpy(gu.data() + ((size_t) e * 2 * FF + r) * rb_gu, row.data(), rb_gu); }
    for (uint e = 0; e < NEXP_T; e++)
        for (uint r = 0; r < E; r++) { make_row(row, dn_type, FF); memcpy(dn.data() + ((size_t) e * E + r) * rb_dn, row.data(), rb_dn); }

    const uint x_off = 0, sel_o = E, act_off = sel_o + 16, out_off = act_off + NEXP_T * FF, res_off = out_off + E;
    const size_t arena_f = res_off + E;
    std::vector<float> arena(arena_f, 0.f);
    for (uint i = 0; i < E; i++) arena[x_off + i] = (float) (h16) frnd();
    for (uint k = 0; k < NEXP_T; k++) { arena[sel_o + k] = (float) k; arena[sel_o + TOPK + k] = 0.125f; }
    for (uint i = 0; i < E; i++) arena[res_off + i] = frnd();
    std::vector<float> convw(E * 4); for (auto & v : convw) v = frnd() * 0.1f;

    void * dW = dev_alloc(gu_bytes), * dN = dev_alloc(dn_bytes), * dA = dev_alloc(arena_f * 4);
    void * dCS = dev_alloc(E * 3 * 4), * dPB = dev_alloc(E * 16), * dArgs = dev_alloc(sizeof(MoeArgs));
    hipMemcpy(dW, gu.data(), gu_bytes, hipMemcpyHostToDevice);
    hipMemcpy(dN, dn.data(), dn_bytes, hipMemcpyHostToDevice);
    hipMemcpy(dA, arena.data(), arena_f * 4, hipMemcpyHostToDevice);
    hipMemcpy(dPB, convw.data(), E * 16, hipMemcpyHostToDevice);
    hipMemset(dCS, 0, E * 3 * 4);

    MoeArgs a; memset(&a, 0, sizeof a);
    a.sel_off = sel_o; a.x_off = x_off; a.act_off = act_off; a.out_off = out_off; a.res_off = (int) res_off;
    a.gu_lo = (uint) (uintptr_t) dW; a.gu_hi = (uint) ((uintptr_t) dW >> 32); a.gu_expert_bytes = 2 * FF * rb_gu; a.gu_row_bytes = rb_gu;
    a.dn_lo = (uint) (uintptr_t) dN; a.dn_hi = (uint) ((uintptr_t) dN >> 32); a.dn_expert_bytes = E * rb_dn; a.dn_row_bytes = rb_dn;
    a.dn_type = dn_type; a.beta = 4.0f; a.lbeta = 25.0f; a.convw_off = 0; a.cs_off = 0; a.wscale = 1.0f; a.eps = 1e-6f;
    hipMemcpy(dArgs, &a, sizeof a, hipMemcpyHostToDevice);

    void * args[6] = { &dW, &dPB, &dA, &dA, &dCS, &dArgs };
    hipFunction_t fgu = fn((const void *) k_moe_gu), fgu_b = fn((const void *) k_moe_gu_base);
    hipFunction_t fdn = fn((const void *) k_moe_down), fdn_b = fn((const void *) k_moe_down_base);

    bool ok = true;
    std::vector<float> act_new(NEXP_T * FF), act_ref(NEXP_T * FF);
    hipMemset((char *) dA + act_off * 4, 0, NEXP_T * FF * 4);
    hipModuleLaunchKernel(fgu_b, FF / 4, NEXP_T, 1, 128, 1, 1, 0, nullptr, args, nullptr);
    hipDeviceSynchronize();
    hipMemcpy(act_ref.data(), (char *) dA + act_off * 4, NEXP_T * FF * 4, hipMemcpyDeviceToHost);
    hipMemset((char *) dA + act_off * 4, 0, NEXP_T * FF * 4);
    hipModuleLaunchKernel(fgu, FF / 4, NEXP_T, 1, 128, 1, 1, 0, nullptr, args, nullptr);
    hipDeviceSynchronize();
    hipMemcpy(act_new.data(), (char *) dA + act_off * 4, NEXP_T * FF * 4, hipMemcpyDeviceToHost);
    ok &= compare("k_moe_gu act", act_new.data(), act_ref.data(), NEXP_T * FF);

    // down: identical CS state for both, then compare outputs
    std::vector<float> out_new(E), out_ref(E);
    hipMemset(dCS, 0, E * 3 * 4); hipMemset((char *) dA + out_off * 4, 0, E * 4);
    hipModuleLaunchKernel(fdn_b, E / 4, 1, 1, 64, 1, 1, 0, nullptr, args, nullptr);
    hipDeviceSynchronize();
    hipMemcpy(out_ref.data(), (char *) dA + out_off * 4, E * 4, hipMemcpyDeviceToHost);
    hipMemset(dCS, 0, E * 3 * 4); hipMemset((char *) dA + out_off * 4, 0, E * 4);
    hipModuleLaunchKernel(fdn, E / 32, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr);
    hipDeviceSynchronize();
    hipMemcpy(out_new.data(), (char *) dA + out_off * 4, E * 4, hipMemcpyDeviceToHost);
    ok &= compare("k_moe_down out", out_new.data(), out_ref.data(), E);

    const size_t per_gu = (size_t) NEXP_T * 2 * FF * rb_gu, per_dn = (size_t) NEXP_T * E * rb_dn;
    TimeIt t1, t2, t3, t4;
    t1.run(fgu_b, FF / 4, NEXP_T, 128, args, 20);
    t2.run(fgu,   FF / 4, NEXP_T, 128, args, 20);
    t3.run(fdn_b, E / 4, 1, 64, args, 20);
    t4.run(fdn,   E / 32, 1, 128, args, 20);
    printf("  k_moe_gu   base %7.1f GB/s (%6.3f ms)   new %7.1f GB/s (%6.3f ms)\n",
           t1.gbs(per_gu), t1.best, t2.gbs(per_gu), t2.best);
    printf("  k_moe_down base %7.1f GB/s (%6.3f ms)   new %7.1f GB/s (%6.3f ms)   [wtype %u]\n",
           t3.gbs(per_dn), t3.best, t4.gbs(per_dn), t4.best, dn_type);
    hipFree(dW); hipFree(dN); hipFree(dA); hipFree(dCS); hipFree(dPB); hipFree(dArgs);
    return ok;
}

// ------------------------------------------------------------------ k_mv segments
static bool test_mv() {
    // three segments: Q4_K 3072x2304 (fp32 out), Q6_K 1024x2304 (post-conv + residual), bf16 128x2304 in PB
    const uint rows_q4 = 3072, rows_q6 = 1024, rows_bf = 128, K = E;
    std::vector<uchar> q4((size_t) rows_q4 * K / 256 * 144), q6((size_t) rows_q6 * K / 256 * 210), row, dummy;
    for (uint r = 0; r < rows_q4; r++) { make_row(row, 12, K); memcpy(q4.data() + r * row.size(), row.data(), row.size()); }
    for (uint r = 0; r < rows_q6; r++) { make_row(row, 14, K); memcpy(q6.data() + r * row.size(), row.data(), row.size()); }
    for (uint r = 0; r < rows_bf; r++) { make_row(row, 30, K); dummy.insert(dummy.end(), row.begin(), row.end()); }

    const uint x_off = 0, o0 = K, o1 = o0 + rows_q4, o2 = o1 + rows_q6, res = o2 + rows_bf, sel_o = res + rows_q6;
    const uint pb_convw = 0, pb_bf = 2048;                       // convw at PB[0], bf16 matrix at PB+2048
    const size_t arena_f = res + rows_q6 + 8;
    std::vector<float> arena(arena_f, 0.f);
    for (uint i = 0; i < K; i++) arena[x_off + i] = (float) (h16) frnd();
    for (uint i = 0; i < rows_q6; i++) arena[res + i] = frnd();
    std::vector<float> pbv(dummy.size() / 4 + 512, 0.f);
    for (int i = 0; i < (int) (rows_q6 * 4); i++) pbv[i] = frnd() * 0.1f;      // convw
    memcpy((char *) pbv.data() + pb_bf, dummy.data(), dummy.size());

    void * dW = dev_alloc(q4.size() + q6.size() + 256);
    void * dPB = dev_alloc(pbv.size() * 4), * dA = dev_alloc(arena_f * 4), * dCS = dev_alloc(rows_q6 * 3 * 4), * dCTR = dev_alloc(4);
    hipMemcpy(dW, q4.data(), q4.size(), hipMemcpyHostToDevice);
    hipMemcpy((char *) dW + q4.size(), q6.data(), q6.size(), hipMemcpyHostToDevice);
    hipMemcpy(dPB, pbv.data(), pbv.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(dA, arena.data(), arena_f * 4, hipMemcpyHostToDevice);
    hipMemset(dCS, 0, rows_q6 * 3 * 4);
    hipMemset(dCTR, 0, 4);

    std::vector<float> bias(128), selref(16);
    for (auto & v : bias) v = frnd() * 0.1f;
    // bias lives in PB too (bf16? it is f32 in PB): put it after the bf16 matrix
    const uint pb_bias = pb_bf + rows_bf * K * 2;
    memcpy((char *) pbv.data() + pb_bias, bias.data(), 512);
    hipMemcpy(dPB, pbv.data(), pbv.size() * 4, hipMemcpyHostToDevice);

    Seg segs[3]; memset(segs, 0, sizeof segs);
    segs[0] = Seg{ 0, 0, K / 256 * 144, 12, rows_q4, K, 0, x_off, -1, -1, -1, 0, o0, 0, -1, 0, 0, 0, 0, 0 };
    segs[1] = Seg{ (uint) q4.size(), 0, K / 256 * 210, 14, rows_q6, K, 0, x_off, -1, -1, -1, 0, o1, 1, (int) res, 0, pb_convw, 0, 0, 0 };
    segs[2] = Seg{ pb_bf, 0, K * 2, 30, rows_bf, K, 0, x_off, -1, -1, -1, 0, o2, 0, -1, 0, 0, 0, 0, 0 };

    auto mk = [&](uint rpb, uint post) {
        MvArgs a; memset(&a, 0, sizeof a); a.nseg = 3; a.eps = 1e-6f;
        uint tg = 0;
        for (int i = 0; i < 3; i++) { a.seg[i] = segs[i]; a.seg[i].tg_start = tg; tg += (segs[i].nrows + rpb - 1) / rpb; }
        a.post = post; a.ctr = 12; a.bias_off = pb_bias; a.sel_off = sel_o; a.wscale = 1.0f;
        return std::make_pair(a, tg);
    };
    auto [ab, tgb] = mk(8, 0);
    auto [an, tgn] = mk(32, 0);
    void * dAb = dev_alloc(sizeof(MvArgs)), * dAn = dev_alloc(sizeof(MvArgs));
    hipMemcpy(dAb, &ab, sizeof ab, hipMemcpyHostToDevice);
    hipMemcpy(dAn, &an, sizeof an, hipMemcpyHostToDevice);
    void * argsb[8] = { &dW, &dPB, &dA, &dA, &dCS, &dAb, &dA, &dCTR };
    void * argsn[8] = { &dW, &dPB, &dA, &dA, &dCS, &dAn, &dA, &dCTR };
    hipFunction_t fmv = fn((const void *) k_mv), fmv_b = fn((const void *) k_mv_base);

    bool ok = true;
    const size_t nout = (size_t) rows_q4 + rows_q6 + rows_bf;
    std::vector<float> out_new(nout), out_ref(nout);
    hipMemset(dCS, 0, rows_q6 * 3 * 4);
    hipModuleLaunchKernel(fmv_b, tgb, 1, 1, 128, 1, 1, 0, nullptr, argsb, nullptr);
    hipDeviceSynchronize();
    hipMemcpy(out_ref.data(), (char *) dA + o0 * 4, nout * 4, hipMemcpyDeviceToHost);
    hipMemset(dCS, 0, rows_q6 * 3 * 4);
    hipModuleLaunchKernel(fmv, tgn, 1, 1, 128, 1, 1, 0, nullptr, argsn, nullptr);
    hipDeviceSynchronize();
    hipMemcpy(out_new.data(), (char *) dA + o0 * 4, nout * 4, hipMemcpyDeviceToHost);
    ok &= compare("k_mv q4k+q6k+bf16", out_new.data(), out_ref.data(), nout);

    // fused router top-k (args.post = 1): the last workgroup runs topk_sg over the bf16 segment's logits
    {
        MvArgs pb_args = mk(8, 1).first, pn_args = mk(32, 1).first;
            void * dPb2 = dev_alloc(sizeof(MvArgs)), * dPn2 = dev_alloc(sizeof(MvArgs));
        hipMemcpy(dPb2, &pb_args, sizeof pb_args, hipMemcpyHostToDevice);
        hipMemcpy(dPn2, &pn_args, sizeof pn_args, hipMemcpyHostToDevice);
        void * ab2[8] = { &dW, &dPB, &dA, &dA, &dCS, &dPb2, &dA, &dCTR };
        void * an2[8] = { &dW, &dPB, &dA, &dA, &dCS, &dPn2, &dA, &dCTR };
        std::vector<float> sel_new(16), sel_ref(16);
        hipMemset(dCTR, 0, 4); hipMemset((char *) dA + sel_o, 0, 16 * 4);
        hipModuleLaunchKernel(fmv_b, tgb, 1, 1, 128, 1, 1, 0, nullptr, ab2, nullptr);
        hipDeviceSynchronize();
        hipMemcpy(sel_ref.data(), (char *) dA + sel_o * 4, 16 * 4, hipMemcpyDeviceToHost);
        hipMemset(dCTR, 0, 4); hipMemset((char *) dA + sel_o, 0, 16 * 4);
        hipModuleLaunchKernel(fmv, tgn, 1, 1, 128, 1, 1, 0, nullptr, an2, nullptr);
        hipDeviceSynchronize();
        hipMemcpy(sel_new.data(), (char *) dA + sel_o * 4, 16 * 4, hipMemcpyDeviceToHost);
        ok &= compare("k_mv router topk", sel_new.data(), sel_ref.data(), 16);
        printf("    sel ref:");
        for (int i = 0; i < 8; i++) printf(" %.0f", sel_ref[i]);
        printf("   w:");
        for (int i = 8; i < 16; i++) printf(" %.4f", sel_ref[i]);
        printf("\n");
        hipFree(dPb2); hipFree(dPn2);
    }
    const size_t bytes = (size_t) rows_q4 * (K / 256 * 144) + (size_t) rows_q6 * (K / 256 * 210) + (size_t) rows_bf * K * 2;
    TimeIt t1, t2;
    t1.run(fmv_b, tgb, 1, 128, argsb, 40);
    t2.run(fmv,   tgn, 1, 128, argsn, 40);
    printf("  k_mv       base %7.1f GB/s (%6.3f ms)   new %7.1f GB/s (%6.3f ms)   [%.1f MiB per pass]\n",
           t1.gbs(bytes), t1.best, t2.gbs(bytes), t2.best, bytes / 1048576.0);
    hipFree(dW); hipFree(dPB); hipFree(dA); hipFree(dCS); hipFree(dCTR); hipFree(dAb); hipFree(dAn);
    return ok;
}


int main(int argc, char ** argv) {
    hipDeviceProp_t prop; hipGetDeviceProperties(&prop, 0);
    printf("device: %s  (%d CUs, %.1f GB/s peak)\n", prop.name, prop.multiProcessorCount, prop.memoryClockRate * 2.0 * prop.memoryBusWidth / 8 / 1e6);
    bool ok = true;
    ok &= test_mv();
    ok &= test_moe(8);
    ok &= test_moe(6);
    printf("%s\n", ok ? "ALL OK" : "FAILED");
    return ok ? 0 : 1;
}
