
// rocBLAS prefill harness: validates k_f32_to_f16 and the ink_hgemm/ink_hgemm16 entry points on tiny
// buffers (no model file), then times the staged fp16 path against the hand-written FMA MoE GEMM on the
// real per-expert shapes (2304 rows x 2304 K gate/up, 2304 x 1152 down, N = assignments per expert).
#include "../src/hip_prefill.hip"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>

static uint rng = 12345;
static uint rnd() { rng = rng * 1664525u + 1013904223u; return rng >> 8; }
static float frnd() { return (float) (rnd() % 2000) / 1000.0f - 1.0f; }

// Q4_K row: 144 bytes per 256 values, same layout deq16 expects (as hip/gemmtest/test.hip builds it)
static void make_q4k_row(std::vector<uchar> & dst, uint k) {
    dst.resize(k / 256 * 144);
    for (uint b = 0; b < k / 256; b++) {
        uchar * p = dst.data() + b * 144;
        *(h16 *) p = (h16) 0.011f;
        *(h16 *) (p + 2) = (h16) 0.007f;
        for (int i = 0; i < 12; i++) p[4 + i] = (uchar) (rnd() & 63);
        for (int i = 0; i < 128; i++) p[16 + i] = (uchar) rnd();
    }
}

static float ms_of(hipEvent_t a, hipEvent_t b, int reps) { float ms = 0; hipEventElapsedTime(&ms, a, b); return ms / reps; }

// ---------------------------------------------------------------- k_f32_to_f16
static bool test_f2h() {
    const uint rows = 5, K = 68, src_stride = 100, dst_stride = 72, dst_off = 3;
    std::vector<float> arena(16 + rows * src_stride, 0.f);
    for (uint r = 0; r < rows; r++) for (uint c = 0; c < src_stride; c++) arena[16 + r * src_stride + c] = frnd() * 3.f;
    std::vector<h16> host_dst(dst_off + rows * dst_stride + 8, (h16) -1.f);
    void *dA = nullptr, *dD = nullptr;
    hipMalloc(&dA, arena.size() * 4); hipMalloc(&dD, host_dst.size() * 2);
    hipMemcpy(dA, arena.data(), arena.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(dD, host_dst.data(), host_dst.size() * 2, hipMemcpyHostToDevice);
    F2HArgs a; memset(&a, 0, sizeof(a));
    a.src_off = 16; a.dst_off = dst_off; a.k = K; a.rows = rows; a.src_stride = src_stride; a.dst_stride = dst_stride;
    void *dG = nullptr; hipMalloc(&dG, sizeof(a)); hipMemcpy(dG, &a, sizeof(a), hipMemcpyHostToDevice);
    hipFunction_t f; if (hipGetFuncBySymbol(&f, (const void *) k_f32_to_f16)) { printf("k_f32_to_f16: not found\n"); return false; }
    void *args[6] = { &dA, &dA, &dA, &dD, &dA, &dG };
    hipError_t e = hipModuleLaunchKernel(f, (K / 4 + 255) / 256, rows, 1, 256, 1, 1, 0, nullptr, args, nullptr);
    e = e ? e : hipDeviceSynchronize();
    if (e) { printf("k_f32_to_f16: launch failed: %s\n", hipGetErrorString(e)); return false; }
    std::vector<h16> got(host_dst.size());
    hipMemcpy(got.data(), dD, got.size() * 2, hipMemcpyDeviceToHost);
    double worst = 0; uint bad = 0;
    for (uint r = 0; r < rows; r++) for (uint c = 0; c < K; c++) {
        const float expect = (float) (h16) arena[16 + r * src_stride + c];
        const double d = fabs((double) got[dst_off + r * dst_stride + c] - expect);
        worst = fmax(worst, d); if (d > 0) bad++;
    }
    // nothing outside the destination rectangle may be touched
    uint touched = 0;
    for (uint i = 0; i < dst_off; i++) touched += got[i] != (h16) -1.f;
    for (uint i = dst_off + rows * dst_stride; i < got.size(); i++) touched += got[i] != (h16) -1.f;
    for (uint r = 0; r < rows; r++) for (uint c = K; c < dst_stride; c++) touched += got[dst_off + r * dst_stride + c] != (h16) -1.f;
    printf("k_f32_to_f16: %ux%u (src stride %u, dst stride %u + offset %u) max_abs %.7f, %u inexact, %u cells outside the tile written: %s\n",
           rows, K, src_stride, dst_stride, dst_off, worst, bad, touched, (worst == 0.0 && touched == 0) ? "ok" : "FAIL");
    hipFree(dA); hipFree(dD); hipFree(dG);
    return worst == 0.0 && touched == 0;
}

// ---------------------------------------------------------------- ink_hgemm vs a double-precision reference
static bool test_hgemm_at(int dt16, int rows, int tokens, int K);
static bool test_hgemm(int dt16) { return test_hgemm_at(dt16, 100, 7, 64); }
static bool test_hgemm_at(int dt16, const int rows, const int tokens, const int K) {
    const int ldc = rows;
    std::vector<h16> w((size_t) rows * K), x((size_t) tokens * K);
    for (auto & v : w) v = (h16) frnd();
    for (auto & v : x) v = (h16) frnd();
    std::vector<float> ref((size_t) tokens * rows, 0.f);
    for (int t = 0; t < tokens; t++) for (int r = 0; r < rows; r++) {
        double acc = 0;
        for (int k = 0; k < K; k++) acc += (double) w[(size_t) r * K + k] * (double) x[(size_t) t * K + k];
        ref[t * rows + r] = (float) acc;
    }
    void *dW = nullptr, *dX = nullptr, *dC = nullptr;
    const size_t cb = (size_t) tokens * rows * (dt16 ? 2 : 4);
    hipMalloc(&dW, w.size() * 2); hipMalloc(&dX, x.size() * 2); hipMalloc(&dC, cb);
    hipMemcpy(dW, w.data(), w.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dX, x.data(), x.size() * 2, hipMemcpyHostToDevice);
    hipMemset(dC, 0, cb);
    const int st = dt16 ? ink_hgemm16(dW, dX, dC, rows, tokens, K, ldc, nullptr) : ink_hgemm(dW, dX, dC, rows, tokens, K, ldc, nullptr);
    hipDeviceSynchronize();
    double worst = 0;
    if (dt16) {
        std::vector<h16> got((size_t) tokens * rows);
        hipMemcpy(got.data(), dC, cb, hipMemcpyDeviceToHost);
        for (size_t i = 0; i < got.size(); i++) worst = fmax(worst, fabs((double) got[i] - (double) ref[i]));
    } else {
        std::vector<float> got((size_t) tokens * rows);
        hipMemcpy(got.data(), dC, cb, hipMemcpyDeviceToHost);
        for (size_t i = 0; i < got.size(); i++) worst = fmax(worst, fabs((double) got[i] - (double) ref[i]));
    }
    const double tol = dt16 ? 2e-2 : 2e-4;
    printf("%s: rows %5d tokens %4d K %4d status %d max_abs %.7f %s\n", dt16 ? "ink_hgemm16" : "ink_hgemm ", rows, tokens, K, st, worst, worst < tol ? "ok" : "FAIL");
    hipFree(dW); hipFree(dX); hipFree(dC);
    return st == 0 && worst < tol;
}

// ---------------------------------------------------------------- timings
struct Shape { uint rows, K, N; const char * name; };

int main() {
    hipDeviceProp_t prop; hipGetDeviceProperties(&prop, 0);
    printf("device: %s\n", prop.name); fflush(stdout);
    bool ok = true;
    ok = test_f2h() && ok;
    ok = test_hgemm(0) && ok;
    ok = test_hgemm(1) && ok;
    for (int i = 0; i < 4; i++) { const int ns[4] = {8, 16, 32, 64}; ok = test_hgemm_at(1, 2304, ns[i], 2304) && ok; }
    ok = test_hgemm_at(1, 2304, 256, 2304) && ok;
    ok = test_hgemm_at(0, 2304, 16, 2304) && ok;

    // one gate/up expert: 2304 rows x 2304 K Q4_K, one down expert: 2304 rows x 1152 K
    Shape gu[4] = { {2304, 2304, 8, "gu N=8 "}, {2304, 2304, 16, "gu N=16"}, {2304, 2304, 32, "gu N=32"}, {2304, 2304, 64, "gu N=64"} };
    Shape dn[4] = { {2304, 1152, 8, "dn N=8 "}, {2304, 1152, 16, "dn N=16"}, {2304, 1152, 32, "dn N=32"}, {2304, 1152, 64, "dn N=64"} };
    Shape ds[2] = { {5120, 2304, 256, "dense qkv N=256"}, {2304, 2304, 256, "dense wo N=256"} };

    for (int which = 0; which < 2; which++) {
        const uint maxK = 2304, maxN = 256;
        std::vector<uchar> all;
        std::vector<uchar> row;
        make_q4k_row(row, maxK);
        const uint row_bytes = (uint) row.size();
        const uint rows = 2304;
        for (uint r = 0; r < rows; r++) all.insert(all.end(), row.begin(), row.end());
        void *dW = nullptr, *dX = nullptr, *dC = nullptr, *dScr = nullptr;
        hipMalloc(&dW, all.size());
        hipMemcpy(dW, all.data(), all.size(), hipMemcpyHostToDevice);
        std::vector<h16> xv((size_t) maxN * maxK);
        for (auto & v : xv) v = (h16) frnd();
        hipMalloc(&dX, xv.size() * 2);
        hipMemcpy(dX, xv.data(), xv.size() * 2, hipMemcpyHostToDevice);
        hipMalloc(&dC, (size_t) maxN * rows * 4);
        hipMalloc(&dScr, (size_t) maxN * rows * 2);
        // staging scratch for the dequantized weights: [rows][K] fp16
        void *dF16 = nullptr; hipMalloc(&dF16, (size_t) rows * maxK * 2);
        printf("\n-- %s expert tensor, %u rows x %u K, Q4_K row %u bytes --\n", which ? "down" : "gate/up", rows, maxK, row_bytes);

        Shape * list = which ? dn : gu;
        for (int i = 0; i < 4; i++) {
            const Shape s = list[i];
            // stage: dequantize the whole expert tensor into fp16
            DeqArgs da; memset(&da, 0, sizeof(da));
            da.w_lo = 0; da.w_hi = 0;      // k_deq_f16 offsets are relative to the bound weight buffer
            da.row_bytes = row_bytes; da.wtype = 12; da.rows = s.rows; da.k = s.K; da.src_row0 = 0; da.dst_stride = s.K;
            void *dD = nullptr; hipMalloc(&dD, sizeof(da)); hipMemcpy(dD, &da, sizeof(da), hipMemcpyHostToDevice);
            hipFunction_t fdeq; hipGetFuncBySymbol(&fdeq, (const void *) k_deq_f16);
            void *aq[6] = { &dW, &dW, &dF16, &dF16, &dF16, &dD };
            const uint gx = ((s.K / 16) + 255) / 256;
            hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
            const int reps = 20;
            for (int r = 0; r < 3; r++) hipModuleLaunchKernel(fdeq, gx, s.rows, 1, 256, 1, 1, 0, nullptr, aq, nullptr);
            hipDeviceSynchronize(); hipEventRecord(e0);
            for (int r = 0; r < reps; r++) hipModuleLaunchKernel(fdeq, gx, s.rows, 1, 256, 1, 1, 0, nullptr, aq, nullptr);
            hipEventRecord(e1); hipEventSynchronize(e1);
            const double tdeq = ms_of(e0, e1, reps);
            const double bytes = (double) s.rows * row_bytes + (double) s.rows * s.K * 2;
            // gemm
            hipEventRecord(e0);
            for (int r = 0; r < reps; r++) {
                const int st = ink_hgemm16(dF16, dX, dC, s.rows, s.N, s.K, s.rows, nullptr);
                if (st) { printf("gemm failed %d\n", st); return 1; }
            }
            hipEventRecord(e1); hipEventSynchronize(e1);
            const double tg = ms_of(e0, e1, reps);
            const double flop = 2.0 * s.rows * s.N * s.K;
            printf("%s: dequant %7.3f ms (%6.1f GB/s) | rocBLAS f16 out %7.3f ms (%5.2f TFLOP/s, %5.1f GB/s of fp16 weights) | staged total %7.3f ms (%.1f TFLOP/s)\n",
                   s.name, tdeq, bytes / tdeq / 1e6, tg, flop / tg / 1e9, (double) s.rows * s.K * 2 / tg / 1e6, tdeq + tg, flop / (tdeq + tg) / 1e9);
            hipFree(dD);
        }
        hipFree(dW); hipFree(dX); hipFree(dC); hipFree(dScr); hipFree(dF16);
    }
    for (int i = 0; i < 2; i++) {
        const Shape s = ds[i];
        std::vector<uchar> all, row; make_q4k_row(row, s.K);
        for (uint r = 0; r < s.rows; r++) all.insert(all.end(), row.begin(), row.end());
        void *dW = nullptr, *dX = nullptr, *dC = nullptr, *dF16 = nullptr;
        hipMalloc(&dW, all.size()); hipMemcpy(dW, all.data(), all.size(), hipMemcpyHostToDevice);
        std::vector<h16> xv((size_t) s.N * s.K); for (auto & v : xv) v = (h16) frnd();
        hipMalloc(&dX, xv.size() * 2); hipMemcpy(dX, xv.data(), xv.size() * 2, hipMemcpyHostToDevice);
        hipMalloc(&dC, (size_t) s.N * s.rows * 4);
        hipMalloc(&dF16, (size_t) s.rows * s.K * 2);
        DeqArgs da; memset(&da, 0, sizeof(da));
        da.w_lo = 0; da.w_hi = 0;
        da.row_bytes = (uint) row.size(); da.wtype = 12; da.rows = s.rows; da.k = s.K; da.src_row0 = 0; da.dst_stride = s.K;
        void *dD = nullptr; hipMalloc(&dD, sizeof(da)); hipMemcpy(dD, &da, sizeof(da), hipMemcpyHostToDevice);
        hipFunction_t fdeq; hipGetFuncBySymbol(&fdeq, (const void *) k_deq_f16);
        void *aq[6] = { &dW, &dW, &dF16, &dF16, &dF16, &dD };
        const uint gx = ((s.K / 16) + 255) / 256;
        hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
        const int reps = 10;
        for (int r = 0; r < 3; r++) hipModuleLaunchKernel(fdeq, gx, s.rows, 1, 256, 1, 1, 0, nullptr, aq, nullptr);
        hipDeviceSynchronize(); hipEventRecord(e0);
        for (int r = 0; r < reps; r++) hipModuleLaunchKernel(fdeq, gx, s.rows, 1, 256, 1, 1, 0, nullptr, aq, nullptr);
        hipEventRecord(e1); hipEventSynchronize(e1);
        const double tdeq = ms_of(e0, e1, reps);
        hipEventRecord(e0);
        for (int r = 0; r < reps; r++) ink_hgemm(dF16, dX, dC, s.rows, s.N, s.K, s.rows, nullptr);
        hipEventRecord(e1); hipEventSynchronize(e1);
        const double tg = ms_of(e0, e1, reps);
        const double flop = 2.0 * s.rows * s.N * s.K;
        printf("%s: dequant %7.3f ms (%6.1f GB/s) | rocBLAS f32 out %7.3f ms (%5.2f TFLOP/s) | staged total %7.3f ms (%.1f TFLOP/s)\n",
               s.name, tdeq, ((double) s.rows * row.size() + (double) s.rows * s.K * 2) / tdeq / 1e6, tg, flop / tg / 1e9, tdeq + tg, flop / (tdeq + tg) / 1e9);
        hipFree(dW); hipFree(dX); hipFree(dC); hipFree(dF16); hipFree(dD);
    }
    printf("\n%s\n", ok ? "all correctness checks passed" : "FAILURES");
    return ok ? 0 : 1;
}
