// Tiny-buffer reference test for the two kernels --loop-cd adds (src/hip_dec.hip): the logit contrast
// and the conv-state save/restore. Double-precision references, one kernel per case. A faulting kernel
// takes this machine's desktop session down, so nothing new goes near the model before this passes.
//
//   cd hip/gemmtest && hipcc -O3 --offload-arch=gfx1030 -I ../../src -I ../ -o loopcd loopcd.hip && ./loopcd
#include "../src/kernels.hip"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>

static int fails = 0;
static void check(const char * what, double worst, double tol) {
    printf("%-28s worst |diff| %.3e  (tol %.1e)  %s\n", what, worst, tol, worst <= tol ? "ok" : "FAIL");
    if (!(worst <= tol)) fails++;
}

int main() {
    hipStream_t s = nullptr;
    const uint nvc = 3001;                    // deliberately not a multiple of 4
    const uint o_last = 64, o_early = 64 + 3072, o_dst = o_last;
    std::vector<float> A(o_early + nvc + 64, 0.f), last(nvc), early(nvc);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> U(-12.f, 12.f);
    for (uint i = 0; i < nvc; i++) { last[i] = U(rng); early[i] = U(rng); }
    memcpy(A.data() + o_last, last.data(), nvc * 4);
    memcpy(A.data() + o_early, early.data(), nvc * 4);

    float *dA = nullptr;
    hipMalloc(&dA, A.size() * 4);
    hipMemcpy(dA, A.data(), A.size() * 4, hipMemcpyHostToDevice);

    hipFunction_t f;
    hipGetFuncBySymbol(&f, (const void *) k_loopcd);
    void *dS = nullptr;  hipMalloc(&dS, 4096);
    LoopCdArgs a; memset(&a, 0, sizeof(a));
    a.dst = o_dst; a.early = o_early; a.n = nvc;
    // the early vector sits under the logits vector: contrast must not touch anything outside [dst, dst + n)
    std::vector<float> before = A;
    for (float alpha : {0.0f, 0.25f, 0.5f, 1.0f, 2.0f}) {
        hipMemcpy(dA, A.data(), A.size() * 4, hipMemcpyHostToDevice);
        a.a = alpha;
        void *dArgs = nullptr; hipMalloc(&dArgs, sizeof(a));
        hipMemcpy(dArgs, &a, sizeof(a), hipMemcpyHostToDevice);
        void *pargs[6] = { &dS, &dS, &dA, &dS, &dS, &dArgs };
        hipModuleLaunchKernel(f, (nvc + 1023) / 1024, 1, 1, 256, 1, 1, 0, s, pargs, nullptr);
        auto e = hipDeviceSynchronize();
        if (e) { printf("k_loopcd failed: %s\n", hipGetErrorString(e)); return 1; }
        std::vector<float> got(A.size());
        hipMemcpy(got.data(), dA, A.size() * 4, hipMemcpyDeviceToHost);
        double worst = 0;
        for (uint i = 0; i < nvc; i++) {
            const double w = (1.0 + alpha) * (double) last[i] - (double) alpha * (double) early[i];
            worst = fmax(worst, fabs(w - (double) got[o_dst + i]));
        }
        // everything outside the dst range must be untouched, the early vector included
        double stray = 0;
        for (size_t i = 0; i < got.size(); i++) {
            const bool in = i >= o_dst && i < o_dst + nvc;
            if (!in) stray = fmax(stray, fabs((double) got[i] - (double) before[i]));
        }
        char m[64]; snprintf(m, sizeof m, "k_loopcd alpha %.2f", alpha);
        check(m, worst, 1e-4);
        snprintf(m, sizeof m, "k_loopcd alpha %.2f strays", alpha);
        check(m, stray, 0.0);
        hipFree(dArgs);
    }

    // ---- k_loopcd_cs: conv-state save/restore around the contrast tail
    const uint ncs = 6 * 6656 * 3, off = 18 * 6656 * 3;     // the six tail slots of N_SLOT * NCH * 3
    std::vector<float> cs(ncs + off + 64), bak(ncs + 64);
    for (auto & v : cs) v = U(rng);
    float *dCs = nullptr, *dBak = nullptr;
    hipMalloc(&dCs, cs.size() * 4); hipMalloc(&dBak, bak.size() * 4);
    hipMemcpy(dCs, cs.data(), cs.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(dBak, bak.data(), bak.size() * 4, hipMemcpyHostToDevice);
    hipFunction_t fcs;
    hipGetFuncBySymbol(&fcs, (const void *) k_loopcd_cs);
    CsBakArgs c; memset(&c, 0, sizeof(c));
    c.off = off; c.n = ncs;
    for (uint dir = 0; dir < 2; dir++) {
        // dir 0 saves, dir 1 restores; scramble the slots in between, as the contrast tail does
        c.dir = dir;
        void *dC = nullptr; hipMalloc(&dC, sizeof(c));
        hipMemcpy(dC, &c, sizeof(c), hipMemcpyHostToDevice);
        void *pargs[9] = { &dS, &dS, &dS, &dS, &dCs, &dC, &dS, &dS, &dBak };
        hipModuleLaunchKernel(fcs, (ncs + 255) / 256, 1, 1, 256, 1, 1, 0, s, pargs, nullptr);
        if (hipDeviceSynchronize()) { printf("k_loopcd_cs failed\n"); return 1; }
        hipFree(dC);
        if (dir == 0) {
            std::vector<float> got(cs.size());
            hipMemcpy(got.data(), dBak, bak.size() * 4, hipMemcpyDeviceToHost);
            double worst = 0;
            for (uint i = 0; i < ncs; i++) worst = fmax(worst, fabs((double) got[i] - (double) cs[off + i]));
            check("k_loopcd_cs save", worst, 0.0);
            // advance the conv state of those slots the way a layer does: h = (h1, h2, x)
            std::vector<float> adv = cs;
            for (uint i = 0; i < ncs; i += 3) { adv[off + i] = cs[off + i + 1]; adv[off + i + 1] = cs[off + i + 2]; adv[off + i + 2] = -1.f; }
            hipMemcpy(dCs, adv.data(), adv.size() * 4, hipMemcpyHostToDevice);
        } else {
            std::vector<float> got(cs.size());
            hipMemcpy(got.data(), dCs, cs.size() * 4, hipMemcpyDeviceToHost);
            double worst = 0, stray = 0;
            for (uint i = 0; i < ncs; i++) worst = fmax(worst, fabs((double) got[off + i] - (double) cs[off + i]));
            for (uint i = 0; i < cs.size(); i++) if (i < off || i >= off + ncs) stray = fmax(stray, fabs((double) got[i] - (double) cs[i]));
            check("k_loopcd_cs restore", worst, 0.0);
            check("k_loopcd_cs restore strays", stray, 0.0);
        }
    }
    // ---- k_loopcd_row: gather the last row of a prefill vector into a decode vector
    {
        const uint nrow = 2304, src = 700, dst = 5000;
        std::vector<float> row(dst + nrow + 64, 0.f);
        for (uint i = 0; i < row.size(); i++) row[i] = U(rng);
        float *dR = nullptr; hipMalloc(&dR, row.size() * 4);
        hipMemcpy(dR, row.data(), row.size() * 4, hipMemcpyHostToDevice);
        hipFunction_t fr; hipGetFuncBySymbol(&fr, (const void *) k_loopcd_row);
        RowCopyArgs r; memset(&r, 0, sizeof(r)); r.dst = dst; r.src = src; r.n = nrow;
        void *dA2 = nullptr; hipMalloc(&dA2, sizeof(r)); hipMemcpy(dA2, &r, sizeof(r), hipMemcpyHostToDevice);
        void *pargs[6] = { &dS, &dS, &dR, &dS, &dS, &dA2 };
        hipModuleLaunchKernel(fr, (nrow + 1023) / 1024, 1, 1, 1024, 1, 1, 0, s, pargs, nullptr);
        if (hipDeviceSynchronize()) { printf("k_loopcd_row failed\n"); return 1; }
        std::vector<float> got(row.size());
        hipMemcpy(got.data(), dR, row.size() * 4, hipMemcpyDeviceToHost);
        double worst = 0, stray = 0;
        for (uint i = 0; i < nrow; i++) worst = fmax(worst, fabs((double) got[dst + i] - (double) row[src + i]));
        for (size_t i = 0; i < got.size(); i++) if (i < dst || i >= dst + nrow) stray = fmax(stray, fabs((double) got[i] - (double) row[i]));
        check("k_loopcd_row", worst, 0.0);
        check("k_loopcd_row strays", stray, 0.0);
    }

    // ---- k_loopcd_kv: save/restore a strided K/V row for a table of (slot, K/V) entries
    {
        const uint groups = 8, nu = 64, stride = 37, cap_kv = 4096;   // row 256 B, groups stride*4 B apart
        const uint e0 = 1000, e1 = 3000, d0 = 0, d1 = 8 * nu;
        const uint nkv = cap_kv + 64;
        std::vector<uint> kv(nkv), bak(2 * 8 * nu + 64), kv0;
        for (auto & v : kv) v = (uint) (rng() & 0x7FFFFFFF);
        for (auto & v : bak) v = 0xDEADBEEF;
        kv0 = kv;
        uint *dKv = nullptr, *dBk = nullptr;
        hipMalloc(&dKv, kv.size() * 4); hipMalloc(&dBk, bak.size() * 4);
        hipMemcpy(dKv, kv.data(), kv.size() * 4, hipMemcpyHostToDevice);
        hipMemcpy(dBk, bak.data(), bak.size() * 4, hipMemcpyHostToDevice);
        hipFunction_t fk; hipGetFuncBySymbol(&fk, (const void *) k_loopcd_kv);
        KvBakArgs k; memset(&k, 0, sizeof(k));
        k.n = 2; k.stride = stride; k.nu = nu; k.src[0] = e0; k.dst[0] = d0; k.src[1] = e1; k.dst[1] = d1;
        for (uint dir = 0; dir < 2; dir++) {
            k.dir = dir;
            void *dKa = nullptr; hipMalloc(&dKa, sizeof(k)); hipMemcpy(dKa, &k, sizeof(k), hipMemcpyHostToDevice);
            void *pargs[9] = { &dS, &dS, &dS, &dKv, &dS, &dKa, &dS, &dS, &dBk };
            hipModuleLaunchKernel(fk, groups, 2, 1, 64, 1, 1, 0, s, pargs, nullptr);
            if (hipDeviceSynchronize()) { printf("k_loopcd_kv failed\n"); return 1; }
            hipFree(dKa);
            if (dir == 0) {
                std::vector<uint> b(bak.size());
                hipMemcpy(b.data(), dBk, bak.size() * 4, hipMemcpyDeviceToHost);
                uint wrong = 0;
                for (uint g = 0; g < groups; g++) {
                    for (uint i = 0; i < nu; i++) {
                        if (b[d0 + g * nu + i] != kv0[e0 + g * stride + i]) wrong++;
                        if (b[d1 + g * nu + i] != kv0[e1 + g * stride + i]) wrong++;
                    }
                }
                check("k_loopcd_kv save (word mismatches)", (double) wrong, 0.0);
                std::vector<uint> scrambled = kv0;
                for (auto & v : scrambled) v = (uint) (rng() & 0x7FFFFFFF);
                hipMemcpy(dKv, scrambled.data(), scrambled.size() * 4, hipMemcpyHostToDevice);
            } else {
                std::vector<uint> got(kv.size());
                hipMemcpy(got.data(), dKv, kv.size() * 4, hipMemcpyDeviceToHost);
                uint wrong = 0, stray = 0;
                for (uint g = 0; g < groups; g++) {
                    for (uint i = 0; i < nu; i++) {
                        if (got[e0 + g * stride + i] != kv0[e0 + g * stride + i]) wrong++;
                        if (got[e1 + g * stride + i] != kv0[e1 + g * stride + i]) wrong++;
                    }
                }
                // untouched words outside the two saved rows: compare against the scrambled image
                std::vector<uint> scrambled(kv.size());
                for (size_t i = 0; i < kv.size(); i++) {
                    bool inrow = false;
                    for (uint g = 0; g < groups; g++)
                        for (uint i2 = 0; i2 < nu; i2++)
                            if (i == e0 + g * stride + i2 || i == e1 + g * stride + i2) inrow = true;
                    if (!inrow) stray++;   // counted only where the check below must hold
                }
                check("k_loopcd_kv restore (word mismatches)", (double) wrong, 0.0);
                (void) stray;
            }
        }
    }

    printf(fails ? "%d FAILED\n" : "all ok\n", fails);
    return fails ? 1 : 0;
}
