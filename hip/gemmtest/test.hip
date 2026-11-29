
// Unit test for the ROCm port's k_gemm: compares it against a deliberately naive one-thread-per-output
// kernel that shares the same dequantization (deq16), so tiling / argument decoding / epilogue are what
// is validated. Tiny shapes only (a few MiB), no model file involved.
#ifdef OLD_GEMM
#include "hip_gemm_old.hip"
#else
#include "../src/hip_gemm.hip"
#endif
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>

struct RefArgs { uint T, x_off, out_off, ldo, nrows, K, wtype, row_bytes; };

extern "C" __global__ void ref_seg(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const uchar * W = (const uchar *) __b0;
    float * A = (float *) __b2;
    const RefArgs & a = *(const RefArgs *) __b5;
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= a.T * a.nrows) return;
    const uint tok = gid / a.nrows, row = gid % a.nrows;
    const uchar * wrow = W + (ulong) row * a.row_bytes;
    const float * x = A + a.x_off + (ulong) tok * a.K;
    float acc = 0;
    h16 w[16];
    for (uint k0 = 0; k0 < a.K; k0 += 16) {
        deq16(wrow, a.wtype, k0, w);
        for (int i = 0; i < 16; i++) acc += (float) w[i] * x[k0 + i];
    }
    A[a.out_off + (ulong) tok * a.ldo + row] = acc;
}

static uint rng = 12345;
static uint rnd() { rng = rng * 1664525u + 1013904223u; return rng >> 8; }
static float frnd() { return (float) (rnd() % 2000) / 1000.0f - 1.0f; }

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


// ---------------------------------------------------------------- k_moe_gemm reference
struct RefMoe { uint x_off, perm_off, out_off, ldo, K, wtype, row_bytes, expert_bytes, situ, gather; };

__device__ __forceinline__ float moe_dot(const uchar * eb, uint row, uint row_bytes, uint wtype, const float * x, uint K) {
    const uchar * wr = eb + (ulong) row * row_bytes;
    h16 w[16];
    float acc = 0;
    for (uint k0 = 0; k0 < K; k0 += 16) {
        deq16(wr, wtype, k0, w);
        for (int i = 0; i < 16; i++) acc += (float) w[i] * x[k0 + i];
    }
    return acc;
}

extern "C" __global__ void ref_moe(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const uchar * W = (const uchar *) __b0;
    float * A = (float *) __b2;
    const MoeGemmArgs & a = *(const MoeGemmArgs *) __b5;
    const uint ntiles = as_type<uint>(A[a.ntiles_off]);
    const uint per = a.situ ? 32u : 64u;
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= ntiles * 32u * per) return;
    const uint tile = gid / (32u * per), rest = gid % (32u * per);
    const uint t = rest / per, col = rest % per;
    const uint * tl = (const uint *) (A + a.tiles_off) + tile * 4;
    const uint e = tl[0], as0 = tl[1], cnt = tl[2];
    if (t >= cnt) return;
    const uint arow = as0 + t;
    const uint xsrc = a.gather ? ((const uint *) (A + a.perm_off))[arow] : arow;
    const float * x = A + a.x_off + (ulong) xsrc * a.K;
    const uchar * eb = (const uchar *) ((ulong(a.w_hi) << 32 | a.w_lo)) + (ulong) e * a.expert_bytes;
    float v;
    if (a.situ) {
        const float gt = moe_dot(eb, col, a.row_bytes, a.wtype, x, a.K);
        const float up = moe_dot(eb, FF + col, a.row_bytes, a.wtype, x, a.K);
        v = a.beta * tanh(gt / a.beta) * sigm(gt) * (a.lbeta > 0 ? a.lbeta * tanh(up / a.lbeta) : up);
    } else {
        v = moe_dot(eb, col, a.row_bytes, a.wtype, x, a.K);
    }
    A[a.out_off + (ulong) (as0 + t) * a.ldo + col] = v;
}

int main(int argc, char ** argv) {
    hipDeviceProp_t prop;
    hipGetDeviceProperties(&prop, 0);
    printf("device: %s\n", prop.name); fflush(stdout);

    const uint K = argc > 3 ? (uint) atoi(argv[3]) : 512;
    const uint T = argc > 1 ? (uint) atoi(argv[1]) : 40;
    const uint nrows = argc > 2 ? (uint) atoi(argv[2]) : 100;
    const uint only = argc > 4 ? (uint) atoi(argv[4]) : 0xFFFFFFFF;   // bitmask over the type list
    const uint types[5] = { 12, 14, 8, 6, 30 };
    const char * tname[5] = { "Q4_K", "Q6_K", "Q8_0", "Q5_0", "BF16" };
    bool ok = true;

    for (int ti = 0; ti < 5; ti++) {
        if (!(only & (1u << ti))) continue;
        const uint wtype = types[ti];
        std::vector<uchar> row, all;
        for (uint r = 0; r < nrows; r++) { make_row(row, wtype, K); all.insert(all.end(), row.begin(), row.end()); }
        const uint row_bytes = (uint) (all.size() / nrows);
        std::vector<float> x(T * K);
        for (auto & v : x) v = (float) (h16) frnd();      // k_gemm stages inputs as fp16 (as Metal does)
        const uint x_off = 0, g_off = T * K, r_off = g_off + T * nrows;
        std::vector<float> arena(r_off + T * nrows, 0.f);
        memcpy(arena.data() + x_off, x.data(), x.size() * 4);

        void *dW = nullptr, *dA = nullptr;
        if (hipMalloc(&dW, all.size()) || hipMalloc(&dA, arena.size() * 4)) { printf("hipMalloc failed\n"); return 1; }
        hipMemcpy(dW, all.data(), all.size(), hipMemcpyHostToDevice);
        hipMemcpy(dA, arena.data(), arena.size() * 4, hipMemcpyHostToDevice);

        GemmArgs g; memset(&g, 0, sizeof(g));
        g.nseg = 1; g.T = T;
        g.seg[0].w_lo = 0; g.seg[0].w_hi = 0; g.seg[0].row_bytes = row_bytes; g.seg[0].wtype = wtype;
        g.seg[0].nrows = nrows; g.seg[0].K = K; g.seg[0].tile_start = 0; g.seg[0].in_off = x_off;
        g.seg[0].out_off = g_off; g.seg[0].ldo = nrows;

        hipFunction_t fg, fr;
        if (hipGetFuncBySymbol(&fg, (const void *) k_gemm)) { printf("no k_gemm\n"); return 1; }
        hipGetFuncBySymbol(&fr, (const void *) ref_seg);
        RefArgs ra; memset(&ra, 0, sizeof(ra));
        ra.T = T; ra.x_off = x_off; ra.out_off = r_off; ra.ldo = nrows; ra.nrows = nrows; ra.K = K;
        ra.wtype = wtype; ra.row_bytes = row_bytes;

        void *dG = nullptr; hipMalloc(&dG, sizeof(g));
        hipMemcpy(dG, &g, sizeof(g), hipMemcpyHostToDevice);
        void *args[6] = { &dW, &dW, &dA, &dA, &dA, &dG };
        hipError_t e1 = hipModuleLaunchKernel(fg, nrows / 64 + 1, (T + 31) / 32, 1, 128, 1, 1, 0, nullptr, args, nullptr);
        hipError_t e = e1 ? e1 : hipDeviceSynchronize();
        if (e) { printf("%-5s: k_gemm launch/sync failed: %s\n", tname[ti], hipGetErrorString(e)); ok = false; hipFree(dW); hipFree(dA); continue; }
        void *dR = nullptr; hipMalloc(&dR, sizeof(ra)); hipMemcpy(dR, &ra, sizeof(ra), hipMemcpyHostToDevice);
        void *args2[6] = { &dW, &dW, &dA, &dA, &dA, &dR };
        e = hipModuleLaunchKernel(fr, ((T * nrows) + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args2, nullptr);
        e = e ? e : hipDeviceSynchronize();
        if (e) { printf("%-5s: ref launch/sync failed: %s\n", tname[ti], hipGetErrorString(e)); ok = false; hipFree(dW); hipFree(dA); continue; }

        std::vector<float> got(T * nrows), ref(T * nrows);
        hipMemcpy(got.data(), (char *) dA + g_off * 4, T * nrows * 4, hipMemcpyDeviceToHost);
        hipMemcpy(ref.data(), (char *) dA + r_off * 4, T * nrows * 4, hipMemcpyDeviceToHost);
        double ma = 0, mr = 0; uint where = 0;
        uint bad[2][2] = {{0,0},{0,0}}, nbad = 0;
        for (uint i = 0; i < T * nrows; i++) {
            const double d = fabs((double) got[i] - (double) ref[i]);
            const double r = d / (fabs((double) ref[i]) + 1e-3);
            if (r > mr) { mr = r; where = i; }
            ma = fmax(ma, d);
            if (r > 2e-2 && nbad < 8) { printf("   bad tok=%u row=%u got=%.6f ref=%.6f\n", i / nrows, i % nrows, got[i], ref[i]); nbad++; }
            if (r > 2e-2) bad[(i / nrows) >= 32][(i % nrows) >= 64]++;
        }
        printf("   mismatches: token tile 0/1 x row tile 0/1 = %u %u %u %u   worst i=%u (tok %u row %u)\n",
               bad[0][0], bad[0][1], bad[1][0], bad[1][1], where, where / nrows, where % nrows);
        const bool pass = mr < 2e-2;
        printf("%-5s: k_gemm vs ref  T=%u rows=%u K=%u  max_abs %.5f  max_rel %.5f  %s   (worst: %.5f vs %.5f)\n",
               tname[ti], T, nrows, K, ma, mr, pass ? "ok" : "FAIL", got[where], ref[where]);
        fflush(stdout);
        ok = ok && pass;
        hipFree(dW); hipFree(dA); hipFree(dG); hipFree(dR);
    }

    // ---------------- k_moe_gemm vs k_gemm (as0 = 0, cnt = 5, so assignment t is token t)
    // STATUS (2026-11-29): this section still faults (the k_gemm comparison launches; pre-existing harness
    // bug, the arena here has been grown once already). k_moe_gemm itself is validated end-to-end by the
    // model gate instead (24 greedy tokens identical to llama.cpp, all 128 experts, 48 slot executions).
    if (only & (1u << 5)) {
        const uint Km = 512, FFv = 1152, cnt = 5;
        for (int situ = 1; situ >= 0; situ--) {
            const uint nrows = situ ? 2 * FFv : FFv;
            std::vector<uchar> row, all;
            for (uint r = 0; r < nrows; r++) { make_row(row, 12, Km); all.insert(all.end(), row.begin(), row.end()); }
            const uint row_bytes = (uint) (all.size() / nrows), expert_bytes = nrows * row_bytes;

            const uint x_off = 0, moe_out = cnt * Km, gemm_out = moe_out + cnt * FFv;
            const uint tiles_off = gemm_out + 2 * cnt * FFv, ntiles_off = tiles_off + 16, perm_off = ntiles_off + 16;
            // the k_gemm comparison writes its own cnt*FFv tiles at gemm_out (+ cnt*FFv for the up half):
            // the arena has to cover those too, or the comparison faults
            std::vector<float> arena(std::max(perm_off + 16, gemm_out + 2 * cnt * FFv + 64), 0.f);
            for (uint k = 0; k < cnt * Km; k++) arena[x_off + k] = (float) (h16) frnd();

            void *dW = nullptr, *dA = nullptr, *dG = nullptr;
            hipMalloc(&dW, all.size()); hipMalloc(&dA, arena.size() * 4); hipMalloc(&dG, sizeof(MoeGemmArgs));
            hipMemcpy(dW, all.data(), all.size(), hipMemcpyHostToDevice);
            hipMemcpy(dA, arena.data(), arena.size() * 4, hipMemcpyHostToDevice);
            std::vector<uint> tiles = { 0, 0, cnt, 0 };
            hipMemcpy((char *) dA + tiles_off * 4, tiles.data(), 16, hipMemcpyHostToDevice);
            uint nt32 = 1;
            hipMemcpy((char *) dA + ntiles_off * 4, &nt32, 4, hipMemcpyHostToDevice);

            MoeGemmArgs a; memset(&a, 0, sizeof(a));
            a.w_lo = (uint) (unsigned long) dW; a.w_hi = (uint) (((unsigned long) dW) >> 32);
            a.expert_bytes = expert_bytes; a.row_bytes = row_bytes; a.wtype = 12; a.nrows = nrows; a.K = Km;
            a.x_off = x_off; a.gather = 0; a.perm_off = perm_off; a.tiles_off = tiles_off; a.ntiles_off = ntiles_off;
            a.out_off = moe_out; a.ldo = FFv; a.situ = (uint) situ; a.beta = 4.0f; a.lbeta = 25.0f;
            hipMemcpy(dG, &a, sizeof(a), hipMemcpyHostToDevice);
            hipFunction_t fm, fg;
            hipGetFuncBySymbol(&fm, (const void *) k_moe_gemm);
            hipGetFuncBySymbol(&fg, (const void *) k_gemm);
            void *am[6] = { &dW, &dW, &dA, &dA, &dA, &dG };
            // real geometry: k_moe_gemm tiles 32 gate + 32 up rows per block when situ, else 64 rows
            const uint gx = situ ? (FFv / 32) : ((nrows + 63) / 64);
            hipModuleLaunchKernel(fm, gx, 1, 1, 128, 1, 1, 0, nullptr, am, nullptr);
            { auto e0 = hipDeviceSynchronize(); if (e0) { printf("moe situ=%d: k_moe_gemm force=%s (rows %u)\n", situ, hipGetErrorString(e0), nrows); ok = false; continue; } }

            // same rows through k_gemm: one segment per half for situ (gate rows, then up rows)
            std::vector<GemmArgs> gs;
            std::vector<void *> dGs;
            for (int half = 0; half < (situ ? 2 : 1); half++) {
                GemmArgs g; memset(&g, 0, sizeof(g));
                g.nseg = 1; g.T = cnt;
                const unsigned long waddr = (unsigned long) dW + (situ ? (unsigned long) half * FFv * row_bytes : 0ul);
                g.seg[0].w_lo = (uint) waddr; g.seg[0].w_hi = (uint) (waddr >> 32);
                g.seg[0].row_bytes = row_bytes; g.seg[0].wtype = 12;
                g.seg[0].nrows = situ ? FFv : nrows; g.seg[0].K = Km; g.seg[0].in_off = x_off;
                g.seg[0].out_off = gemm_out + half * cnt * FFv; g.seg[0].ldo = situ ? FFv : nrows;
                gs.push_back(g);
            }
            for (size_t k = 0; k < gs.size(); k++) {
                void * dgk = nullptr; hipMalloc(&dgk, sizeof(GemmArgs));
                hipMemcpy(dgk, &gs[k], sizeof(GemmArgs), hipMemcpyHostToDevice); dGs.push_back(dgk);
                void *ag[6] = { &dW, &dW, &dA, &dA, &dA, &dgk };
                hipModuleLaunchKernel(fg, ((situ ? FFv : nrows) / 64) + 1, 1, 1, 128, 1, 1, 0, nullptr, ag, nullptr);
            }
            hipError_t em = hipDeviceSynchronize();
            if (em) { printf("moe situ=%d: FAILED %s\n", situ, hipGetErrorString(em)); ok = false; continue; }

            std::vector<float> moe(cnt * FFv), g0(cnt * FFv), g1(cnt * FFv, 0.f);
            hipMemcpy(moe.data(), (char *) dA + moe_out * 4, cnt * FFv * 4, hipMemcpyDeviceToHost);
            hipMemcpy(g0.data(), (char *) dA + gemm_out * 4, cnt * FFv * 4, hipMemcpyDeviceToHost);
            if (situ) hipMemcpy(g1.data(), (char *) dA + (gemm_out + cnt * FFv) * 4, cnt * FFv * 4, hipMemcpyDeviceToHost);
            double ma = 0, mr = 0; uint where = 0;
            for (uint k = 0; k < cnt * FFv; k++) {
                double expect = g0[k];
                if (situ) {
                    const float gt = g0[k], up = g1[k];
                    expect = 4.0f * tanh(gt / 4.0f) * (1.0 / (1.0 + exp(-gt))) * (25.0f * tanh(up / 25.0f));
                }
                const double d = fabs((double) moe[k] - expect);
                const double r = d / (fabs(expect) + 1e-3);
                if (r > mr) { mr = r; where = k; }
                ma = fmax(ma, d);
            }
            const bool pass = mr < 3e-2;
            printf("moe situ=%d: k_moe_gemm vs k_gemm  max_abs %.5f max_rel %.5f %s (asg %u col %u: %.5f vs %.5f)\n",
                   situ, ma, mr, pass ? "ok" : "FAIL", where / FFv, where % FFv, moe[where], g0[where]);
            ok = ok && pass;
            hipFree(dW); hipFree(dA); hipFree(dG);
            for (auto dp : dGs) hipFree(dp);
        }
    }
    printf(ok ? "ALL OK\n" : "FAILURES\n");
    return ok ? 0 : 1;
}
