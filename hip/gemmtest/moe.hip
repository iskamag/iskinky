// STATUS (2026-11-29): WIP benchmark harness. It builds and dispatches k_moe_gemm on the real expert
// shapes, but the tile/perm/arena wiring in the harness still faults inside the kernel (it faults with the
// pre-swizzle kernel too, so it is the harness, not the kernel). k_moe_gemm is validated by the model gate
// instead: 24-token greedy output is token-identical to llama.cpp. Fix the arena layout in here before
// trusting any number it prints.

// MoE prefill throughput harness: builds the real expert-weight shapes (Q4_K, 128 experts) and the
// routing of a chunk of `t` tokens (assignments spread evenly over the experts, tiles cut at 32),
// then times one slot execution of the gate/up + down GEMMs. Multiply by N_SLOT = 48 for a chunk.
// Built twice: with ../src/hip_gemm.hip (current) and with -DOLD_GEMM hip_gemm_old.hip (HEAD).
#ifdef OLD_GEMM
#include "hip_gemm_old.hip"
#else
#include "../src/hip_gemm.hip"
#endif
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>

static uint rng = 987654321u;
static uint rnd() { rng = rng * 1664525u + 1013904223u; return rng >> 8; }

int main(int argc, char ** argv) {
    const uint t = argc > 1 ? (uint) atoi(argv[1]) : 256;    // tokens in the chunk
    const uint nslots = argc > 2 ? (uint) atoi(argv[2]) : 48;
    const uint nassign = t * TOPK;
    const uint rb_gu = E / 256 * 144, rb_dn = FF / 256 * 144;
    const uint rows_gu = 2 * FF, rows_dn = E;
    const size_t gu_bytes = (size_t) NEXP * rows_gu * rb_gu, dn_bytes = (size_t) NEXP * rows_dn * rb_dn;
    printf("t=%u: %u assignments, gu %zu MiB, dn %zu MiB\n", t, nassign, gu_bytes >> 20, dn_bytes >> 20);
    std::vector<uchar> gu(gu_bytes), dn(dn_bytes);
    for (size_t i = 0; i < gu.size(); i += 1296) {   // fill each Q4_K 256-value block with a plausible scale
        if (i + 144 <= gu.size()) { *(h16 *) (gu.data() + i) = (h16) 0.011f; *(h16 *) (gu.data() + i + 2) = (h16) 0.007f; }
    }
    for (size_t i = 0; i < dn.size(); i += 648) {
        if (i + 144 <= dn.size()) { *(h16 *) (dn.data() + i) = (h16) 0.011f; *(h16 *) (dn.data() + i + 2) = (h16) 0.007f; }
    }
    for (size_t i = 3; i < gu.size(); i++) if ((i % 1296) >= 16) gu[i] = (uchar) rnd();
    for (size_t i = 3; i < dn.size(); i++) if ((i % 648) >= 16) dn[i] = (uchar) rnd();

    // routing: assignment counts per expert, tiles of at most 32
    std::vector<uint> tiles;   // (expert, as0, cnt, pad)
    uint as0 = 0;
    for (uint e = 0; e < NEXP; e++) {
        uint cnt = nassign / NEXP + (e < nassign % NEXP ? 1 : 0);
        uint c = 0;
        while (c < cnt) { const uint w = (cnt - c) < 32 ? (cnt - c) : 32; tiles.push_back(e); tiles.push_back(as0 + c); tiles.push_back(w); tiles.push_back(0); c += w; }
        as0 += cnt;
    }
    const uint ntiles = as0 ? (uint) (tiles.size() / 4) : 0;

    // arena: x rows (assignment -> token), fp32 (the FMA kernels read fp32 activations)
    const uint x_off = 0, act_off = t * TOPK * E, yd_off = act_off + t * TOPK * FF, perm_off = yd_off + t * TOPK * E;
    const uint tiles_off = perm_off + t * TOPK, ntiles_off = tiles_off + (uint) tiles.size(), end = ntiles_off + 64;
    std::vector<float> arena(end + 16, 0.f);
    for (uint i = 0; i < t * TOPK; i++) arena[perm_off + i] = (float) (i / TOPK);   // assignment -> token
    for (uint i = 0; i < t * E; i++) arena[x_off + i] = (float) (h16) ((float) (rnd() % 2000) / 1000.0f - 1.0f);
    uint n32 = ntiles;
    memcpy(&arena[ntiles_off], &n32, 4);                      // raw bits: the kernel reads as_type<uint>
    memcpy(&arena[tiles_off], tiles.data(), tiles.size() * 4);

    void *dG = nullptr, *dD = nullptr, *dA = nullptr, *dT = nullptr, *dN = nullptr;
    hipMalloc(&dG, gu_bytes); hipMalloc(&dD, dn_bytes); hipMalloc(&dA, arena.size() * 4);
    hipMalloc(&dT, tiles.size() * 4); hipMalloc(&dN, 4);
    hipMemcpy(dG, gu.data(), gu_bytes, hipMemcpyHostToDevice);
    hipMemcpy(dD, dn.data(), dn_bytes, hipMemcpyHostToDevice);
    hipMemcpy(dA, arena.data(), arena.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(dT, tiles.data(), tiles.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(dN, &n32, 4, hipMemcpyHostToDevice);

    MoeGemmArgs gu_a; memset(&gu_a, 0, sizeof(gu_a));
    gu_a.w_lo = (uint) (unsigned long) dG; gu_a.w_hi = (uint) (((unsigned long) dG) >> 32);
    gu_a.expert_bytes = rows_gu * rb_gu; gu_a.row_bytes = rb_gu; gu_a.wtype = 12; gu_a.nrows = rows_gu; gu_a.K = E;
    gu_a.x_off = x_off; gu_a.gather = 1; gu_a.perm_off = perm_off; gu_a.tiles_off = tiles_off; gu_a.ntiles_off = ntiles_off;
    gu_a.out_off = act_off; gu_a.ldo = FF; gu_a.situ = 1; gu_a.beta = 4.0f; gu_a.lbeta = 25.0f;
    MoeGemmArgs dn_a; memset(&dn_a, 0, sizeof(dn_a));
    dn_a.w_lo = (uint) (unsigned long) dD; dn_a.w_hi = (uint) (((unsigned long) dD) >> 32);
    dn_a.expert_bytes = rows_dn * rb_dn; dn_a.row_bytes = rb_dn; dn_a.wtype = 12; dn_a.nrows = rows_dn; dn_a.K = FF;
    dn_a.x_off = act_off; dn_a.gather = 0; dn_a.perm_off = perm_off; dn_a.tiles_off = tiles_off; dn_a.ntiles_off = ntiles_off;
    dn_a.out_off = yd_off; dn_a.ldo = E; dn_a.situ = 0;


    void *dga = nullptr, *dda = nullptr;
    hipMalloc(&dga, sizeof(gu_a)); hipMemcpy(dga, &gu_a, sizeof(gu_a), hipMemcpyHostToDevice);
    hipMalloc(&dda, sizeof(dn_a)); hipMemcpy(dda, &dn_a, sizeof(dn_a), hipMemcpyHostToDevice);
    hipFunction_t fg, fd;
    hipGetFuncBySymbol(&fg, (const void *) k_moe_gemm);
    hipGetFuncBySymbol(&fd, (const void *) k_moe_gemm);
    void *ag[6] = { &dG, &dG, &dA, &dA, &dA, &dga };
    void *ad[6] = { &dD, &dD, &dA, &dA, &dA, &dda };

    auto pass = [&]() {
        hipModuleLaunchKernel(fg, FF / 32, ntiles, 1, 128, 1, 1, 0, nullptr, ag, nullptr);
        hipModuleLaunchKernel(fd, E / 64, ntiles, 1, 128, 1, 1, 0, nullptr, ad, nullptr);
    };
    pass();
    const hipError_t e0 = hipDeviceSynchronize();
    if (e0) { printf("kernel failed: %s\n", hipGetErrorString(e0)); return 1; }
    hipEvent_t s0, s1; hipEventCreate(&s0); hipEventCreate(&s1);
    const int reps = 5;
    hipEventRecord(s0);
    for (int i = 0; i < reps; i++) pass();
    hipEventRecord(s1); hipEventSynchronize(s1);
    float ms = 0; hipEventElapsedTime(&ms, s0, s1); ms /= reps;
    // useful flops: gate/up = 2*rows_gu*K*nassign, down = 2*rows_dn*FF*nassign  (per slot)
    const double fgu = 2.0 * rows_gu * E * nassign, fdn = 2.0 * rows_dn * FF * nassign;
    printf("  one slot (gu+dn): %8.3f ms  -> %6.2f TFLOP/s useful (%5.2f padded)\n", ms, (fgu + fdn) / ms / 1e9,
           (fgu + fdn) * (ntiles * 32.0 / nassign) / ms / 1e9);
    printf("  chunk estimate (%u slots): %8.1f ms\n", nslots, ms * nslots);
    return 0;
}
