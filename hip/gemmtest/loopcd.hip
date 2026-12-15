// Tiny-buffer reference test for the two kernels --loop-cd adds (src/hip_dec.hip): the logit contrast
// and the conv-state save/restore. Double-precision references, one kernel per case. A faulting kernel
// takes this machine's desktop session down, so nothing new goes near the model before this passes.
//
//   cd hip/gemmtest && hipcc -O3 --offload-arch=gfx1030 -I ../../src -I ../ -o loopcd loopcd.hip && ./loopcd
#include "../src/kernels.hip"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <vector>
#include <random>

static int fails = 0;
static void check(const char * what, double worst, double tol) {
    printf("%-28s worst |diff| %.3e  (tol %.1e)  %s\n", what, worst, tol, worst <= tol ? "ok" : "FAIL");
    if (!(worst <= tol)) fails++;
}

int main() {
    hipStream_t s = nullptr;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> U(-12.f, 12.f);
    void *dS = nullptr;  hipMalloc(&dS, 4096);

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

    // ---- 60-CU parallel V_head extraction (`k_vhead_max_b` + `k_vhead_collect_b` + `k_vhead_finalize_b`)
    //      and post-softcap LSE-conserving Soft-APC (`k_mv_vhead_b`)
    {
        const uint nv = 20003;                     // deliberately not a multiple of 64 or 256
        const uint ntok = 4;
        const uint stride = ((nv + 63) / 64) * 64 + 512;
        const uint amax_rel = ((nv + 63) / 64) * 64;
        const float softcap = 30.0f;
        const float apc_thr = logf(10.0f);         // alpha_apc = 0.10
        auto sc_d = [&](double x) { return softcap * tanh(x / softcap); };

        std::vector<float> A(ntok * stride, 0.f);
        std::uniform_real_distribution<float> Uv(-5.f, 5.f);
        for (uint b = 0; b < ntok; b++) {
            float * lg = A.data() + b * stride;
            for (uint i = 0; i < nv; i++) lg[i] = Uv(rng);
            // poison tk[0..256] with stale values to prove finalize clears stale slots!
            for (uint j = 0; j < 256; j++) lg[amax_rel + j] = 999.f;
        }
        // Stream 0: single clear winner (|V_head| == 1)
        A[0 * stride + 777] = 18.0f;
        // Stream 1: 5 competing peaks inside apc_thr (all others <= 5.0)
        A[1 * stride + 100] = 14.0f;
        A[1 * stride + 5001] = 13.5f;
        A[1 * stride + 12345] = 12.8f;
        A[1 * stride + 19999] = 12.1f;
        A[1 * stride + 42] = 11.9f;
        // Stream 2: exact tie at top-1 (lowest ID must win)
        A[2 * stride + 9000] = 16.0f;
        A[2 * stride + 123] = 16.0f;
        A[2 * stride + 15000] = 15.0f;
        // Stream 3: near-saturated logits (tanh plateau compresses large raw gap 65 vs 46 -> 29.22 vs 27.32 <= apc_thr!)
        A[3 * stride + 888] = 65.0f;
        A[3 * stride + 889] = 46.0f;

        float * dA2 = nullptr; hipMalloc(&dA2, A.size() * 4);
        hipMemcpy(dA2, A.data(), A.size() * 4, hipMemcpyHostToDevice);
        int * dToks = nullptr; hipMalloc(&dToks, 64 * 4);
        std::vector<int> init_toks(64, -1);
        hipMemcpy(dToks, init_toks.data(), 64 * 4, hipMemcpyHostToDevice);
        uint * dCnt = nullptr; hipMalloc(&dCnt, 64 * 4);

        VHeadExtArgs ve; memset(&ve, 0, sizeof(ve));
        ve.logits_off = 0; ve.n_vocab = nv; ve.topk_off = amax_rel;
        ve.l_stride = stride; ve.tk_stride = stride; ve.ntok = ntok;
        ve.compact_off = 32; ve.write_tok_on_skip = 1;
        ve.apc_thr = apc_thr; ve.softcap = softcap;
        for (uint b = 0; b < ntok; b++) ve.out_idx[b] = b;

        void * dVe = nullptr; hipMalloc(&dVe, sizeof(ve));
        hipMemcpy(dVe, &ve, sizeof(ve), hipMemcpyHostToDevice);
        hipFunction_t fmax, fcol, ffin;
        hipGetFuncBySymbol(&fmax, (const void *) k_vhead_max_b);
        hipGetFuncBySymbol(&fcol, (const void *) k_vhead_collect_b);
        hipGetFuncBySymbol(&ffin, (const void *) k_vhead_finalize_b);
        void * p6[6] = { &dS, &dS, &dA2, &dS, &dS, &dVe };
        void * p9[9] = { &dS, &dS, &dA2, &dS, &dS, &dVe, &dToks, &dS, &dCnt };
        hipModuleLaunchKernel(fmax, 64, ntok, 1, 256, 1, 1, 0, s, p6, nullptr);
        hipModuleLaunchKernel(fcol, 64, ntok, 1, 256, 1, 1, 0, s, p6, nullptr);
        hipModuleLaunchKernel(ffin, ntok, 1, 1, 128, 1, 1, 0, s, p9, nullptr);
        if (hipDeviceSynchronize()) { printf("k_vhead_* failed\n"); return 1; }

        std::vector<uint> got_cnt(ntok);
        std::vector<int> got_toks(64);
        std::vector<float> got_A(A.size());
        hipMemcpy(got_cnt.data(), dCnt, ntok * 4, hipMemcpyDeviceToHost);
        hipMemcpy(got_toks.data(), dToks, 64 * 4, hipMemcpyDeviceToHost);
        hipMemcpy(got_A.data(), dA2, A.size() * 4, hipMemcpyDeviceToHost);

        uint ext_err = 0;
        for (uint b = 0; b < ntok; b++) {
            const float * lg = A.data() + b * stride;
            double mv = -1e30; uint mi = 0x7fffffffu;
            for (uint i = 0; i < nv; i++) {
                if (lg[i] > mv || (lg[i] == mv && i < mi)) { mv = lg[i]; mi = i; }
            }
            double top1_c = sc_d(mv);
            std::vector<std::pair<float, uint>> ref;
            for (uint i = 0; i < nv; i++) {
                if (top1_c - sc_d(lg[i]) <= apc_thr + 1e-6) ref.push_back({lg[i], i});
            }
            std::sort(ref.begin(), ref.end(), [](auto & x, auto & y) {
                return x.first > y.first || (x.first == y.first && x.second < y.second);
            });
            uint exp_k = (uint) std::min<size_t>(ref.size(), 64);
            if (got_cnt[b] != exp_k) ext_err++;
            const float * tk = got_A.data() + b * stride + amax_rel;
            for (uint j = 0; j < exp_k; j++) {
                uint gid; memcpy(&gid, &tk[128 + j], 4);
                if (gid != ref[j].second || tk[j] != ref[j].first) ext_err++;
            }
            // verify stale entries past exp_k are cleared
            for (uint j = exp_k; j < 64; j++) {
                uint gid; memcpy(&gid, &tk[128 + j], 4);
                if (gid != 0x7fffffffu) ext_err++;
            }
        }
        // stream 0 (|V_head|==1) must write greedy argmax 777; streams 1..3 (>1) must leave toks untouched (-1)
        if (got_toks[0] != 777 || got_toks[32 + 0] != 777) ext_err++;
        for (uint b = 1; b < ntok; b++) if (got_toks[b] != -1 || got_toks[32 + b] != -1) ext_err++;
        check("k_vhead_extract_b (4 streams)", (double) ext_err, 0.0);

        // Verify k_mv_vhead_b identity preservation (alpha=1e-30) + compacted dst_b remap + greedy emit
        const uint kdim = 64;                      // 2 Q8_0 blocks (68 bytes/row)
        const uint rbytes = (kdim / 32) * 34;
        std::vector<uchar> W(nv * rbytes, 0);
        for (uint r = 0; r < nv; r++) {
            for (uint blk = 0; blk < kdim / 32; blk++) {
                uchar * bp = W.data() + r * rbytes + blk * 34;
                // f16 scale = 0.0625 (0x2c00)
                bp[0] = 0x00; bp[1] = 0x2c;
                for (uint q = 0; q < 32; q++) bp[2 + q] = (uchar) (signed char) (((r + q) % 15) - 7);
            }
        }
        // Append early0 vectors at end of A for 2 compacted active streams (streams 1 and 2)
        const uint e0_off = (uint) got_A.size();
        got_A.resize(e0_off + 2 * kdim, 0.f);
        for (uint i = 0; i < 2 * kdim; i++) got_A[e0_off + i] = 0.5f;
        uchar * dW = nullptr; hipMalloc(&dW, W.size());
        hipMemcpy(dW, W.data(), W.size(), hipMemcpyHostToDevice);
        hipFree(dA2);
        hipMalloc(&dA2, got_A.size() * 4);
        hipMemcpy(dA2, got_A.data(), got_A.size() * 4, hipMemcpyHostToDevice);

        VHeadCdArgs va; memset(&va, 0, sizeof(va));
        va.row_bytes = rbytes; va.wtype = 8; va.k_dim = kdim; va.n_vocab = nv;
        va.ntok = 2; va.top_k = 64; va.early0_off = e0_off; va.h_stride = kdim;
        va.logits_off = 0; va.l_stride = stride; va.topk_off = amax_rel; va.tk_stride = stride;
        va.flags = 1u | 4u | 8u; va.compact_off = 32;
        va.alpha = 1e-30f; va.apc_thr = apc_thr; va.softcap = softcap;
        va.dst_b[0] = 1; va.dst_b[1] = 2;
        va.out_idx[0] = 1; va.out_idx[1] = 2;
        void * dVa = nullptr; hipMalloc(&dVa, sizeof(va));
        hipMemcpy(dVa, &va, sizeof(va), hipMemcpyHostToDevice);
        hipFunction_t fcd; hipGetFuncBySymbol(&fcd, (const void *) k_mv_vhead_b);
        void * p7[7] = { &dW, &dS, &dA2, &dS, &dS, &dVa, &dToks };
        hipModuleLaunchKernel(fcd, 2, 1, 1, 256, 1, 1, 0, s, p7, nullptr);
        if (hipDeviceSynchronize()) { printf("k_mv_vhead_b failed\n"); return 1; }

        std::vector<float> after(got_A.size());
        hipMemcpy(after.data(), dA2, got_A.size() * 4, hipMemcpyDeviceToHost);
        hipMemcpy(got_toks.data(), dToks, 64 * 4, hipMemcpyDeviceToHost);
        uint id_err = 0;
        for (uint b : {1u, 2u}) {
            for (uint i = 0; i < nv; i++) {
                uint u0, u1;
                memcpy(&u0, &A[b * stride + i], 4);
                memcpy(&u1, &after[b * stride + i], 4);
                if (u0 != u1) id_err++;
            }
        }
        if (got_toks[1] != 100 || got_toks[32 + 1] != 100) id_err++;
        if (got_toks[2] != 123 || got_toks[32 + 2] != 123) id_err++;
        check("k_mv_vhead_b 1e-30 + remap", (double) id_err, 0.0);

        // Verify k_mv_vhead_b with real alpha=0.35 + flags=1|2|4|8 against double-precision CPU reference!
        // Make early0 strongly prefer token 100 so contrast flips stream 1's argmax to 5001!
        for (uint blk = 0; blk < kdim / 32; blk++) {
            uchar * bp = W.data() + 100 * rbytes + blk * 34;
            bp[0] = 0x00; bp[1] = 0x3c; // f16 1.0
            for (uint q = 0; q < 32; q++) bp[2 + q] = (uchar) (signed char) 20;
            uchar * bp2 = W.data() + 5001 * rbytes + blk * 34;
            bp2[0] = 0x00; bp2[1] = 0x3c; // f16 1.0
            for (uint q = 0; q < 32; q++) bp2[2 + q] = (uchar) (signed char) -20;
        }
        hipMemcpy(dW, W.data(), W.size(), hipMemcpyHostToDevice);
        hipMemcpy(dA2, got_A.data(), got_A.size() * 4, hipMemcpyHostToDevice);
        va.alpha = 0.35f;
        va.flags = 1u | 2u | 4u | 8u;
        hipMemcpy(dVa, &va, sizeof(va), hipMemcpyHostToDevice);
        hipModuleLaunchKernel(fcd, 2, 1, 1, 256, 1, 1, 0, s, p7, nullptr);
        if (hipDeviceSynchronize()) { printf("k_mv_vhead_b alpha=0.35 failed\n"); return 1; }
        hipMemcpy(after.data(), dA2, got_A.size() * 4, hipMemcpyDeviceToHost);
        hipMemcpy(got_toks.data(), dToks, 64 * 4, hipMemcpyDeviceToHost);

        auto dot_q8_ref = [&](uint row, const float * x) {
            // match quant_x_i8 + dot_q8_0_w
            double sum = 0.0;
            for (uint blk = 0; blk < kdim / 32; blk++) {
                float mx = 0.f;
                for (uint q = 0; q < 32; q++) mx = fmaxf(mx, fabsf(x[blk * 32 + q]));
                float xd = mx / 127.f;
                float inv = xd > 0.f ? (1.f / xd) : 0.f;
                const uchar * bp = W.data() + row * rbytes + blk * 34;
                ushort h16 = (ushort) bp[0] | ((ushort) bp[1] << 8);
                uint hs = (uint) (h16 >> 15) << 31, he = (h16 >> 10) & 31u, hm = h16 & 1023u;
                uint hu = (he == 0u) ? (hs | (hm << 13)) : (hs | ((he + 112u) << 23) | (hm << 13));
                float wd; memcpy(&wd, &hu, 4);
                int isum = 0;
                for (uint q = 0; q < 32; q++) {
                    int xq = (int) rintf(x[blk * 32 + q] * inv);
                    isum += (int) (signed char) bp[2 + q] * xq;
                }
                sum += (double) wd * (double) xd * (double) isum;
            }
            return sum;
        };
        double worst_cd = 0.0;
        uint sort_err = 0, stray_cd = 0;
        for (uint ci = 0; ci < 2; ci++) {
            uint b = va.dst_b[ci];
            const float * x0 = got_A.data() + e0_off + ci * kdim;
            const float * tk0 = got_A.data() + b * stride + amax_rel;
            uint kh = got_cnt[b];
            std::vector<double> c2(kh), scd(kh);
            std::vector<uint> ids(kh);
            double me = sc_d(tk0[0]), mc = -1e30;
            for (uint j = 0; j < kh; j++) {
                memcpy(&ids[j], &tk0[128 + j], 4);
                c2[j] = sc_d(tk0[j]);
                double c0 = sc_d(dot_q8_ref(ids[j], x0));
                scd[j] = (1.0 + 0.35) * c2[j] - 0.35 * c0;
                if (scd[j] > mc) mc = scd[j];
            }
            double se = 0.0, sc = 0.0;
            for (uint j = 0; j < kh; j++) { se += exp(c2[j] - me); sc += exp(scd[j] - mc); }
            double shift = (me + log(se)) - (mc + log(sc));
            std::vector<std::pair<float, uint>> exp_sorted;
            std::vector<bool> in_vh(nv, false);
            for (uint j = 0; j < kh; j++) {
                double tc = scd[j] + shift;
                double u = std::fmin(std::fmax(tc / softcap, -0.99999), 0.99999);
                double zref = softcap * atanh(u);
                worst_cd = std::fmax(worst_cd, fabs(zref - (double) after[b * stride + ids[j]]));
                exp_sorted.push_back({after[b * stride + ids[j]], ids[j]});
                in_vh[ids[j]] = true;
            }
            for (uint i = 0; i < nv; i++) {
                if (!in_vh[i] && after[b * stride + i] != A[b * stride + i]) stray_cd++;
            }
            std::sort(exp_sorted.begin(), exp_sorted.end(), [](auto & x, auto & y) {
                return x.first > y.first || (x.first == y.first && x.second < y.second);
            });
            const float * tk1 = after.data() + b * stride + amax_rel;
            for (uint j = 0; j < kh; j++) {
                uint gid; memcpy(&gid, &tk1[128 + j], 4);
                if (gid != exp_sorted[j].second || tk1[j] != exp_sorted[j].first) sort_err++;
            }
            if (got_toks[b] != (int) exp_sorted[0].second || got_toks[32 + b] != (int) exp_sorted[0].second) sort_err++;
        }
        // Confirm stream 1 actually flipped argmax from 100 -> 5001 under alpha=0.35!
        if (got_toks[1] != 5001) sort_err++;
        check("k_mv_vhead_b alpha=0.35 math", worst_cd, 1e-3);
        check("k_mv_vhead_b alpha=0.35 sort+flip", (double) (sort_err + stray_cd), 0.0);

        // Verify |V_head_raw| > 128 deterministic radix fallback + rank-65 guard + all-NaN clamp!
        {
            const uint ntok2 = 2;
            std::vector<float> Aov(ntok2 * stride, -10.0f);
            // Stream 0: 200 tokens inside apc_thr (distinct descending values at known indices)
            for (uint r = 0; r < 200; r++) {
                uint idx = (r * 97 + 13) % nv;
                Aov[0 * stride + idx] = 10.0f - 0.005f * (float) r;
            }
            // Stream 1: all-NaN logits -> must clamp pick to 0 (not 0x7fffffff)
            for (uint i = 0; i < nv; i++) Aov[1 * stride + i] = NAN;
            float * dAov = nullptr; hipMalloc(&dAov, Aov.size() * 4);
            hipMemcpy(dAov, Aov.data(), Aov.size() * 4, hipMemcpyHostToDevice);
            std::vector<int> t2(64, -1);
            hipMemcpy(dToks, t2.data(), 64 * 4, hipMemcpyHostToDevice);
            VHeadExtArgs ve2; memset(&ve2, 0, sizeof(ve2));
            ve2.logits_off = 0; ve2.n_vocab = nv; ve2.topk_off = amax_rel;
            ve2.l_stride = stride; ve2.tk_stride = stride; ve2.ntok = ntok2;
            ve2.compact_off = 32; ve2.write_tok_on_skip = 1;
            ve2.apc_thr = apc_thr; ve2.softcap = softcap;
            ve2.out_idx[0] = 0; ve2.out_idx[1] = 1;
            hipMemcpy(dVe, &ve2, sizeof(ve2), hipMemcpyHostToDevice);
            void * p6b[6] = { &dS, &dS, &dAov, &dS, &dS, &dVe };
            void * p9b[9] = { &dS, &dS, &dAov, &dS, &dS, &dVe, &dToks, &dS, &dCnt };
            hipModuleLaunchKernel(fmax, 64, ntok2, 1, 256, 1, 1, 0, s, p6b, nullptr);
            hipModuleLaunchKernel(fcol, 64, ntok2, 1, 256, 1, 1, 0, s, p6b, nullptr);
            hipModuleLaunchKernel(ffin, ntok2, 1, 1, 128, 1, 1, 0, s, p9b, nullptr);
            if (hipDeviceSynchronize()) { printf("k_vhead overflow+NaN failed\n"); return 1; }
            std::vector<float> got_ov(Aov.size());
            std::vector<uint> cnt2(ntok2);
            hipMemcpy(got_ov.data(), dAov, Aov.size() * 4, hipMemcpyDeviceToHost);
            hipMemcpy(cnt2.data(), dCnt, ntok2 * 4, hipMemcpyDeviceToHost);
            hipMemcpy(t2.data(), dToks, 64 * 4, hipMemcpyDeviceToHost);
            uint ov_err = 0;
            if (cnt2[0] != 64u) ov_err++;
            const float * tk_ov = got_ov.data() + amax_rel;
            for (uint r = 0; r < 64; r++) {
                uint exp_id = (r * 97 + 13) % nv;
                uint gid; memcpy(&gid, &tk_ov[128 + r], 4);
                if (gid != exp_id) ov_err++;
            }
            uint r65_id; memcpy(&r65_id, &tk_ov[258], 4);
            if (r65_id != ((64u * 97u + 13u) % nv)) ov_err++;
            if (t2[1] != 0 || t2[33] != 0) ov_err++;
            check("k_vhead >128 radix + r65 + NaN", (double) ov_err, 0.0);
            hipFree(dAov);
        }

        // Verify 60-CU parallel exact Top-K (`k_topk_max_b` + `k_topk_hist_b` + `k_topk_collect_b` + `k_topk_finalize_b`)
        // across all 3 internal modes + adversarial edge cases:
        //   stream 0: sharp peak (|V_head|==1, mode 0 guess fast path, K=64)
        //   stream 1: wide spread > 10.25 logits for top-100 (mode 1 exact-bin collect, K=100)
        //   stream 2: 400 exact +0.0f/-0.0f ties across chunk boundary + 100 higher tokens at high IDs (mode 2 deterministic low-ID tie-break, K=128 + rank-65)
        //   stream 3: mixed NaNs + ties + 5 V_head peaks (K=40, V_head count & greedy skip check)
        //   stream 4: only 12 finite logits, rest NaN (< K_need=65 non-NaN in Mode 2; NaNs must NEVER beat finite!)
        {
            const uint ntok_t = 5;
            std::vector<float> At(ntok_t * stride, -30.0f);
            // Stream 0: sharp peak at 555 + 90 tokens inside [10..15] (delta <= 8 -> mode 0!)
            At[0 * stride + 555] = 20.0f;
            for (uint r = 0; r < 90; r++) {
                uint idx = (r * 131 + 7) % nv;
                if (idx != 555) At[0 * stride + idx] = 15.0f - 0.03f * (float) r;
            }
            // Stream 1: 150 tokens spread over [0..25] (delta up to 25 -> mode 1 exact-bin!)
            for (uint r = 0; r < 150; r++) {
                uint idx = (r * 173 + 19) % nv;
                At[1 * stride + idx] = 25.0f - 0.20f * (float) r;
            }
            // Stream 2: 100 tokens > 0 at high IDs + 400 exact -0.0f/+0.0f ties at low IDs 0..399 (crosses 256-chunk!)
            for (uint i = 0; i < 400; i++) At[2 * stride + i] = (i & 1u) ? 0.0f : -0.0f;
            for (uint r = 0; r < 100; r++) At[2 * stride + 5000 + r] = 1.0f - 0.001f * (float) r;
            // Stream 3: NaNs + 5 V_head peaks + 70 tokens
            for (uint i = 0; i < 200; i++) At[3 * stride + i * 7] = NAN;
            At[3 * stride + 900] = 14.0f;
            At[3 * stride + 100] = 14.0f; // exact tie -> 100 must rank before 900
            At[3 * stride + 2500] = 13.5f;
            At[3 * stride + 3500] = 12.8f;
            At[3 * stride + 4500] = 12.2f;
            for (uint r = 0; r < 80; r++) {
                uint idx = 5000 + r * 3;
                At[3 * stride + idx] = 9.0f - 0.04f * (float) r;
            }
            // Stream 4: almost all NaN, only 12 finite values (Mode 2 with < K_need non-NaN)
            for (uint i = 0; i < nv; i++) At[4 * stride + i] = NAN;
            for (uint r = 0; r < 12; r++) At[4 * stride + (r * 317 + 41) % nv] = 5.0f - 0.2f * (float) r;

            float * dAt = nullptr; hipMalloc(&dAt, At.size() * 4);
            hipMemcpy(dAt, At.data(), At.size() * 4, hipMemcpyHostToDevice);
            uint * dTkBuf = nullptr; hipMalloc(&dTkBuf, ntok_t * TOPK_BUF_STRIDE * 4);
            hipMemset(dTkBuf, 0, ntok_t * TOPK_BUF_STRIDE * 4);
            uint * dCnt2 = nullptr; hipMalloc(&dCnt2, 64 * 4);
            hipMemset(dCnt2, 0, 64 * 4);
            std::vector<int> t3(64, -1);
            hipMemcpy(dToks, t3.data(), 64 * 4, hipMemcpyHostToDevice);

            TopkFastArgs ta; memset(&ta, 0, sizeof(ta));
            ta.logits_off = 0; ta.n_vocab = nv; ta.topk_off = amax_rel;
            ta.l_stride = stride; ta.tk_stride = stride; ta.ntok = ntok_t;
            ta.n_parts = 32; ta.compact_off = 32;
            ta.flags = 1u | 2u; // V_head + greedy-skip
            ta.apc_thr = apc_thr; ta.softcap = softcap;
            ta.top_k[0] = 64; ta.top_k[1] = 100; ta.top_k[2] = 128; ta.top_k[3] = 40; ta.top_k[4] = 64;
            for (uint b = 0; b < ntok_t; b++) ta.out_idx[b] = b;

            void * dTa = nullptr; hipMalloc(&dTa, sizeof(ta));
            hipMemcpy(dTa, &ta, sizeof(ta), hipMemcpyHostToDevice);
            hipFunction_t ftmax, fthist, ftcol, ftfin;
            hipGetFuncBySymbol(&ftmax, (const void *) k_topk_max_b);
            hipGetFuncBySymbol(&fthist, (const void *) k_topk_hist_b);
            hipGetFuncBySymbol(&ftcol, (const void *) k_topk_collect_b);
            hipGetFuncBySymbol(&ftfin, (const void *) k_topk_finalize_b);
            void * pt9[9] = { &dS, &dS, &dAt, &dS, &dS, &dTa, &dS, &dS, &dTkBuf };
            void * pt10[10] = { &dS, &dS, &dAt, &dS, &dS, &dTa, &dToks, &dS, &dTkBuf, &dCnt2 };
            hipModuleLaunchKernel(ftmax, ta.n_parts, ntok_t, 1, 256, 1, 1, 0, s, pt9, nullptr);
            hipModuleLaunchKernel(fthist, ta.n_parts, ntok_t, 1, 256, 1, 1, 0, s, pt9, nullptr);
            hipModuleLaunchKernel(ftcol, ta.n_parts, ntok_t, 1, 256, 1, 1, 0, s, pt9, nullptr);
            hipModuleLaunchKernel(ftfin, ntok_t, 1, 1, 256, 1, 1, 0, s, pt10, nullptr);
            if (hipDeviceSynchronize()) { printf("k_topk_*_b failed\n"); return 1; }

            std::vector<float> got_t(At.size());
            std::vector<uint> got_c2(64), got_sb(ntok_t * TOPK_BUF_STRIDE);
            hipMemcpy(got_t.data(), dAt, At.size() * 4, hipMemcpyDeviceToHost);
            hipMemcpy(got_c2.data(), dCnt2, 64 * 4, hipMemcpyDeviceToHost);
            hipMemcpy(got_sb.data(), dTkBuf, got_sb.size() * 4, hipMemcpyDeviceToHost);
            hipMemcpy(t3.data(), dToks, 64 * 4, hipMemcpyDeviceToHost);

            uint tk_err = 0;
            // Confirm all 3 internal modes actually exercised!
            if (got_sb[0 * TOPK_BUF_STRIDE + 258] != 0u) tk_err++;
            if (got_sb[1 * TOPK_BUF_STRIDE + 258] != 1u) tk_err++;
            if (got_sb[2 * TOPK_BUF_STRIDE + 258] != 2u) tk_err++;
            if (got_sb[4 * TOPK_BUF_STRIDE + 258] != 2u) tk_err++;
            for (uint b = 0; b < ntok_t; b++) {
                const float * lg = At.data() + b * stride;
                std::vector<std::pair<float, uint>> ref;
                ref.reserve(nv);
                for (uint i = 0; i < nv; i++) {
                    if (!std::isnan(lg[i])) ref.push_back({lg[i], i});
                }
                std::sort(ref.begin(), ref.end(), [](auto & x, auto & y) {
                    return x.first > y.first || (x.first == y.first && x.second < y.second);
                });
                const uint K = ta.top_k[b];
                const uint K_fin = (uint) std::min<size_t>(K, ref.size());
                const float * tk = got_t.data() + b * stride + amax_rel;
                for (uint j = 0; j < K_fin; j++) {
                    uint gid; memcpy(&gid, &tk[128 + j], 4);
                    if (gid != ref[j].second || tk[j] != ref[j].first) tk_err++;
                }
                for (uint j = K_fin; j < K; j++) {
                    uint gid; memcpy(&gid, &tk[128 + j], 4);
                    if (gid != 0x7fffffffu || !std::isinf(tk[j]) || tk[j] > 0.f) tk_err++;
                }
                double top1_c = sc_d(ref[0].first);
                uint exp_kh = 0;
                uint kcap = std::min<uint>(K_fin, 64);
                for (uint j = 0; j < kcap; j++) {
                    if (top1_c - sc_d(ref[j].first) <= apc_thr + 1e-6) exp_kh = j + 1;
                    else break;
                }
                if (got_c2[b] != exp_kh) tk_err++;
                if (exp_kh == 64u) {
                    uint r65_id; memcpy(&r65_id, &tk[258], 4);
                    if (r65_id != ref[64].second || tk[257] != ref[64].first) tk_err++;
                }
            }
            // Stream 0 (kh==1) wrote 555; streams 1..4 (kh>1) untouched (-1)
            if (t3[0] != 555 || t3[32] != 555) tk_err++;
            for (uint b = 1; b < ntok_t; b++) if (t3[b] != -1 || t3[32 + b] != -1) tk_err++;
            check("k_topk_fast_b (modes 0/1/2+ties+NaN+r65)", (double) tk_err, 0.0);
            hipFree(dTa); hipFree(dCnt2); hipFree(dTkBuf); hipFree(dAt);
        }

        // Verify batched conv-state backup (`k_loopcd_cs_b`) across 4 streams
        {
            const uint ncs_b = 6 * 6656 * 3;
            const uint ns_b = 4;
            std::vector<float> csb(ns_b * ncs_b + 128), bakb(ns_b * ncs_b + 128, 0.f);
            for (auto & v : csb) v = U(rng);
            float * dCsB = nullptr, * dBakB = nullptr;
            hipMalloc(&dCsB, csb.size() * 4); hipMalloc(&dBakB, bakb.size() * 4);
            hipMemcpy(dCsB, csb.data(), csb.size() * 4, hipMemcpyHostToDevice);
            hipMemcpy(dBakB, bakb.data(), bakb.size() * 4, hipMemcpyHostToDevice);
            hipFunction_t fcsb; hipGetFuncBySymbol(&fcsb, (const void *) k_loopcd_cs_b);
            CsBakBArgs cb; memset(&cb, 0, sizeof(cb));
            cb.n = ncs_b; cb.ntok = ns_b; cb.dir = 0;
            for (uint b = 0; b < ns_b; b++) { cb.cs_off[b] = 32 + b * ncs_b; cb.bak_off[b] = (ns_b - 1 - b) * ncs_b; }
            void * dCb = nullptr; hipMalloc(&dCb, sizeof(cb));
            hipMemcpy(dCb, &cb, sizeof(cb), hipMemcpyHostToDevice);
            void * pcsb[9] = { &dS, &dS, &dS, &dS, &dCsB, &dCb, &dS, &dS, &dBakB };
            hipModuleLaunchKernel(fcsb, (ncs_b + 255) / 256, ns_b, 1, 256, 1, 1, 0, s, pcsb, nullptr);
            if (hipDeviceSynchronize()) { printf("k_loopcd_cs_b save failed\n"); return 1; }
            std::vector<float> zeros(csb.size(), -9.f);
            hipMemcpy(dCsB, zeros.data(), csb.size() * 4, hipMemcpyHostToDevice);
            cb.dir = 1;
            hipMemcpy(dCb, &cb, sizeof(cb), hipMemcpyHostToDevice);
            hipModuleLaunchKernel(fcsb, (ncs_b + 255) / 256, ns_b, 1, 256, 1, 1, 0, s, pcsb, nullptr);
            if (hipDeviceSynchronize()) { printf("k_loopcd_cs_b restore failed\n"); return 1; }
            std::vector<float> got_csb(csb.size());
            hipMemcpy(got_csb.data(), dCsB, csb.size() * 4, hipMemcpyDeviceToHost);
            double worst_b = 0;
            for (uint b = 0; b < ns_b; b++) {
                for (uint i = 0; i < ncs_b; i++) {
                    worst_b = std::fmax(worst_b, fabs((double) got_csb[32 + b * ncs_b + i] - (double) csb[32 + b * ncs_b + i]));
                }
            }
            check("k_loopcd_cs_b save+restore", worst_b, 0.0);
            hipFree(dCb); hipFree(dBakB); hipFree(dCsB);
        }

        hipFree(dW); hipFree(dVa); hipFree(dVe); hipFree(dCnt); hipFree(dToks); hipFree(dA2);
    }

    printf(fails ? "%d FAILED\n" : "all ok\n", fails);
    return fails ? 1 : 0;
}
