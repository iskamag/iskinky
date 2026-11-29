
#include "../src/kernels.hip"
#include <cstdio>
#include <cstring>
#include <vector>
int main() {
    const uint n = 200058, nparts = 128, nvc = 201024;
    std::vector<float> logits(nvc, 0.5f), part(2 * nparts, 0.f);
    const uint want = 152717;
    logits[want] = 12.0f;
    logits[7] = 9.0f;
    std::vector<int> toks(8, -1);

    // arena layout: [logits | partials]
    const uint logits_off = 0, part_off = nvc, out_index = 3;
    std::vector<float> arena(part_off + 2 * nparts, 0.f);
    memcpy(arena.data() + logits_off, logits.data(), logits.size() * 4);

    void *dA = nullptr, *dT = nullptr, *dS = nullptr;
    hipMalloc(&dA, arena.size() * 4); hipMalloc(&dT, 8 * 4); hipMalloc(&dS, 1 << 16);
    hipMemcpy(dA, arena.data(), arena.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(dT, toks.data(), 8 * 4, hipMemcpyHostToDevice);

    ArgmaxArgs a; memset(&a, 0, sizeof(a));
    a.logits_off = logits_off; a.n = n; a.part_off = part_off; a.nparts = nparts; a.out_index = out_index;
    void *dArgs = nullptr; hipMalloc(&dArgs, sizeof(a)); hipMemcpy(dArgs, &a, sizeof(a), hipMemcpyHostToDevice);

    hipFunction_t f1, f2;
    hipGetFuncBySymbol(&f1, (const void *) k_argmax1);
    hipGetFuncBySymbol(&f2, (const void *) k_argmax2);
    void *args[8] = { &dS, &dS, &dA, &dS, &dS, &dArgs, &dT, &dS };
    hipModuleLaunchKernel(f1, nparts, 1, 1, 1024, 1, 1, 0, nullptr, args, nullptr);
    hipModuleLaunchKernel(f2, 1, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr);
    auto e = hipDeviceSynchronize();
    if (e) { printf("failed: %s\n", hipGetErrorString(e)); return 1; }

    hipMemcpy(part.data(), (char *) dA + part_off * 4, 2 * nparts * 4, hipMemcpyDeviceToHost);
    hipMemcpy(toks.data(), dT, 8 * 4, hipMemcpyDeviceToHost);
    float pmin = 1e9, pmax = -1e9; float best = -1e9; uint btg = 0;
    for (uint i = 0; i < nparts; i++) {
        pmin = fminf(pmin, part[2 * i]); pmax = fmaxf(pmax, part[2 * i]);
        if (part[2 * i] > best) { best = part[2 * i]; btg = i; }
    }
    printf("partials: min %.3f max %.3f (tg %u), idx bits there = %d\n", pmin, pmax, btg, *(int *) &part[2 * btg + 1]);
    printf("toks[%u] = %d (want %u) -> %s\n", out_index, toks[out_index], want, toks[out_index] == (int) want ? "ok" : "FAIL");
    return toks[out_index] == (int) want ? 0 : 1;
}
