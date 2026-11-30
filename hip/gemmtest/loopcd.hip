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
    printf(fails ? "%d FAILED\n" : "all ok\n", fails);
    return fails ? 1 : 0;
}
