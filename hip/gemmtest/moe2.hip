// STATUS (2026-11-29): WIP benchmark harness. It builds and dispatches k_moe_gemm on the real expert
// shapes, but the tile/perm/arena wiring in the harness still faults inside the kernel (it faults with the
// pre-swizzle kernel too, so it is the harness, not the kernel). k_moe_gemm is validated by the model gate
// instead: 24-token greedy output is token-identical to llama.cpp. Fix the arena layout in here before
// trusting any number it prints.

#ifdef OLD_GEMM
#include "hip_gemm_old.hip"
#else
#include "../src/hip_gemm.hip"
#endif
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
static uint rng = 7;
static uint rnd() { rng = rng * 1664525u + 1013904223u; return rng >> 8; }
static float frnd() { return (float) (rnd() % 2000) / 1000.0f - 1.0f; }
static void mk(std::vector<uchar> & dst, uint wtype, uint k) {
    dst.resize(k / 256 * 144);
    for (uint b = 0; b < k / 256; b++) {
        uchar * p = dst.data() + b * 144;
        *(h16 *) p = (h16) 0.011f; *(h16 *) (p + 2) = (h16) 0.007f;
        for (int i = 0; i < 12; i++) p[4 + i] = (uchar) (rnd() & 63);
        for (int i = 0; i < 128; i++) p[16 + i] = (uchar) rnd();
    }
}
struct RefMoe { uint x_off, perm_off, out_off, ldo, K, wtype, row_bytes, expert_bytes, situ, gather; };
extern "C" __global__ void refm(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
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
    h16 w[16];
    auto dot = [&](uint row) {
        const uchar * wr = eb + (ulong) row * a.row_bytes;
        float acc = 0;
        for (uint k0 = 0; k0 < a.K; k0 += 16) { deq16(wr, a.wtype, k0, w); for (int i = 0; i < 16; i++) acc += (float) w[i] * x[k0 + i]; }
        return acc;
    };
    float v;
    if (a.situ) { const float gt = dot(col), up = dot(FF + col); v = a.beta * tanh(gt / a.beta) * sigm(gt) * (a.lbeta > 0 ? a.lbeta * tanh(up / a.lbeta) : up); }
    else v = dot(col);
    A[a.out_off + (ulong) (as0 + t) * a.ldo + col] = v;
}
int main(int argc, char ** argv) {
    const uint t = 4, cnt = 4, K = 512;
    const uint rows_gu = 2 * FF, rows_dn = E;
    std::vector<uchar> gr, gu, dn;
    mk(gr, 12, E); for (uint r = 0; r < rows_gu; r++) gu.insert(gu.end(), gr.begin(), gr.end());
    mk(gr, 12, FF); for (uint r = 0; r < rows_dn; r++) dn.insert(dn.end(), gr.begin(), gr.end());
    const uint rb_gu = (uint) gu.size() / rows_gu, rb_dn = (uint) dn.size() / rows_dn;
    printf("gu expert %.2f MiB (row %u), dn expert %.2f MiB (row %u)\n", gu.size() / 1048576.0, rb_gu, dn.size() / 1048576.0, rb_dn);
    const uint x_off = 0, act_off = t * TOPK * E, yd_off = act_off + t * TOPK * FF, perm_off = yd_off + t * TOPK * E;
    const uint tiles_off = perm_off + t * TOPK, ntiles_off = tiles_off + 8, ref_off = ntiles_off + 8;
    std::vector<float> arena(ref_off + t * TOPK * FF + 64, 0.f);
    for (uint i = 0; i < t * TOPK; i++) arena[perm_off + i] = (float) (i % t);
    for (uint i = 0; i < t * E; i++) arena[x_off + i] = (float) (h16) frnd();
    const uint tl[4] = { 0, 0, cnt, 0 };
    memcpy(&arena[tiles_off], tl, 16);
    const uint n32 = 1; memcpy(&arena[ntiles_off], &n32, 4);
    void *dG = nullptr, *dD = nullptr, *dA = nullptr;
    hipMalloc(&dG, gu.size()); hipMalloc(&dD, dn.size()); hipMalloc(&dA, arena.size() * 4);
    hipMemcpy(dG, gu.data(), gu.size(), hipMemcpyHostToDevice);
    hipMemcpy(dD, dn.data(), dn.size(), hipMemcpyHostToDevice);
    hipMemcpy(dA, arena.data(), arena.size() * 4, hipMemcpyHostToDevice);
    for (int which = 0; which < 2; which++) {
        MoeGemmArgs a; memset(&a, 0, sizeof(a));
        void *dW = which ? dD : dG;
        a.w_lo = (uint) (unsigned long) dW; a.w_hi = (uint) (((unsigned long) dW) >> 32);
        a.expert_bytes = which ? rows_dn * rb_dn : rows_gu * rb_gu; a.row_bytes = which ? rb_dn : rb_gu; a.wtype = 12;
        a.nrows = which ? rows_dn : rows_gu; a.K = which ? FF : E; a.x_off = which ? act_off : x_off; a.gather = which ? 0 : 1;
        a.perm_off = perm_off; a.tiles_off = tiles_off; a.ntiles_off = ntiles_off;
        a.out_off = which ? yd_off : act_off; a.ldo = which ? E : FF; a.situ = which ? 0 : 1; a.beta = 4.0f; a.lbeta = 25.0f;
        void *dga = nullptr; hipMalloc(&dga, sizeof(a)); hipMemcpy(dga, &a, sizeof(a), hipMemcpyHostToDevice);
        hipFunction_t f1, f2;
        hipGetFuncBySymbol(&f1, (const void *) k_moe_gemm);
        hipGetFuncBySymbol(&f2, (const void *) refm);
        void *args[6] = { &dW, &dW, &dA, &dA, &dA, &dga };
        (void) 0;
        const int gx = which ? (int) (E / 64) : (int) (FF / 32);
        // reference first: it uses no shared memory and no swizzle, so a fault here is the harness
        MoeGemmArgs ra = a; ra.out_off = ref_off;
        void *dra = nullptr; hipMalloc(&dra, sizeof(ra)); hipMemcpy(dra, &ra, sizeof(ra), hipMemcpyHostToDevice);
        void *args2[6] = { &dW, &dW, &dA, &dA, &dA, &dra };
        {
            const uint per = which ? 64u : 32u;
            hipError_t er = hipModuleLaunchKernel(f2, (uint) (32 * per + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args2, nullptr);
            er = er ? er : hipDeviceSynchronize();
            printf("  ref kernel: %s\n", er ? hipGetErrorString(er) : "ok"); fflush(stdout);
            if (er) return 1;
        }
        printf("%s: launching k_moe_gemm grid (%d, 1) 128 threads\n", which ? "down" : "gate/up", gx); fflush(stdout);
        hipError_t e = hipModuleLaunchKernel(f1, gx, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr);
        e = e ? e : hipDeviceSynchronize();
        if (e) { printf("  k_moe_gemm failed: %s\n", hipGetErrorString(e)); return 1; }
        const uint n = which ? t * TOPK * E : t * TOPK * FF;
        std::vector<float> got(n), ref(n);
        hipMemcpy(got.data(), (char *) dA + a.out_off * 4, n * 4, hipMemcpyDeviceToHost);
        hipMemcpy(ref.data(), (char *) dA + ref_off * 4, n * 4, hipMemcpyDeviceToHost);
        double worst = 0; uint wi = 0;
        for (uint i = 0; i < n; i++) { const double d = fabs((double) got[i] - (double) ref[i]) / (fabs((double) ref[i]) + 1e-3); if (d > worst) { worst = d; wi = i; } }
        printf("  %s: worst rel %.6f at %u (%.5f vs %.5f) %s\n", which ? "down" : "gate/up", worst, wi, got[wi], ref[wi], worst < 3e-2 ? "ok" : "FAIL");
        hipFree(dga); hipFree(dra);
    }
    return 0;
}
