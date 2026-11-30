// Prefill attention (k_attn_b) on gfx1030: hand-written replacement for the mechanical translation of
// prefill.metal's k_attn_b. hip/gen.py's hook_attn() turns the generated k_attn_b_impl into a forwarder
// to k_attn_b_h below and includes this file at the end of the generated module, so the exported kernel
// name, the buffer-slot ABI and the launch geometry (grid (ceil(T/8), NKV), 128 threads) are unchanged.
//
// Same arithmetic as the Metal kernel: one block per (8-token query tile, kv group g) -> 24 query rows
// (8 positions x the 3 heads that share this group's keys), K/V staged in LDS as fp16, fp32 online
// softmax over the running max with the zero-logit sink (m = 0, l = 1), relative-position bias clipped
// at dist < EXT, sliding window through a.window, causal bound through kstart, epilogue
// o/l * sigmoid(gate). Only the order of the fp32 sums moved (fp16 pairs in the dot, a shuffle tree
// for the row max/sum).
//
// What changed is the schedule:
//
//  * lane = (query row group rg = tid >> 4, key pair kp = tid & 15). The lane owns rows 3rg+{0,1,2}
//    (one query position, its 3 heads), keys {kp, kp+16} and output dims [8kp, 8kp+8): 6 score
//    registers and 24 value accumulators, all in registers. The 16 lanes of a row group hold that
//    row's 32 keys, so the row max and the row sum are 4-step shuffles inside the group and the
//    online rescale of the accumulators never touches LDS or a barrier.
//  * the score dot runs on the fp16 q/k that are already in LDS, through fdot2 (v_dot2_f32_f16:
//    2 MAC per instruction, fp32 accumulate): per 8 dims 5 ds_read_b128 and 24 fdot2 for 48 MAC =
//    1.66 MAC/instr, against ~0.27 for the fp32 `dot(v4f, v4f)` form (8 converts per 4 MAC).
//  * the value pass is 3 rows x 8 dims per lane: per key one ds_read_b128 for v, 3 LDS broadcasts
//    of p and 24 fp32 FMA, instead of one output dim per thread re-reading LDS for every MAC.
//  * K is staged transposed, [dim unit][key ^ (unit & 7)], so the staging writes and the score reads
//    are bank-conflict free; V stays [key][dim unit], which is what the value pass wants.
//  * two barriers per staged key block: one after the stage, one after the probabilities are
//    written. The softmax and the rescale need none (they are in registers and in-wave shuffles).
#ifndef AT_NK
#define AT_NK   32          // keys staged per block iteration
#endif
#define AT_NU   16          // 16-byte units per key row (HD = 128 halves)
#define AT_NG   16          // lanes per row group = key pairs per staged block

struct AttnStage {
    h16   qs[AQT * 3][HD];        //  6.0 KiB: the 24 query rows, fp16, already scaled+clipped by k_kvprep_b
    int4  ks[AT_NU * AT_NK];      //  8.0 KiB: [dim unit][key ^ (unit & 7)]
    int4  vs[AT_NK * AT_NU];      //  8.0 KiB: [key][dim unit]
    float ss[AQT * 3][AT_NK];     //  3.0 KiB: exp(s - m) of this key block, the value pass's p
    float rs[AQT * 3][NREL];      //  1.5 KiB: relative-position weights of the 24 rows
    float sk[AQT * 3];            //  the per-head sink the scores are offset by
};

__device__ __forceinline__ float at_fdot2(v2h a, v2h b, float c) { return __builtin_amdgcn_fdot2(a, b, c, false); }

// the i-th fp16 pair of a 16-byte LDS unit
__device__ __forceinline__ v2h at_pair(const int4 u, int i) { return *(const v2h *) (((const uint *) &u) + i); }

// one 16-byte unit of K and V: 8 halves of key row `p`
__device__ __forceinline__ void at_stage(AttnStage & S, kv_t * KV, const AttnBArgs & a, uint g, uint kc, uint nk, uint tid) {
    #pragma unroll
    for (uint q = 0; q < AT_NK * AT_NU / 128; q++) {
        const uint i = tid + q * 128, j = i >> 4, du = i & 15;
        const uint p = kc + min(j, nk - 1);
        const uint idx = (uint) ((int) p - a.kpos0);
        int4 k, v;
#ifdef KV8
        const kv_t * kr = KV + a.k_base + (g * a.cap + idx) * HD, * vr = KV + a.v_base + (g * a.cap + idx) * HD;
        const float kf = kv_vscale(kr), vf = kv_vscale(vr);
        #pragma unroll
        for (int w = 0; w < 2; w++) {
            ((v4h *) &k)[w] = mk_v4h(mk_v4f(v4c(*(const p_c4 *) (kr + du * 8 + 4 * w))) * kf);
            ((v4h *) &v)[w] = mk_v4h(mk_v4f(v4c(*(const p_c4 *) (vr + du * 8 + 4 * w))) * vf);
        }
#else
        // two v4h (8 B) reads rather than one 16 B read: the engine only guarantees 8-byte alignment
        // of a K/V row (the kernel this replaces loaded v4h as well)
        const kv_t * kp_ = KV + a.k_base + (g * a.cap + idx) * HD + du * 8;
        const kv_t * vp_ = KV + a.v_base + (g * a.cap + idx) * HD + du * 8;
        #pragma unroll
        for (int w = 0; w < 2; w++) {
            ((v4h *) &k)[w] = *(const v4h *) (kp_ + 4 * w);
            ((v4h *) &v)[w] = *(const v4h *) (vp_ + 4 * w);
        }
#endif
        S.ks[du * AT_NK + (j ^ (du & 7))] = k;
        S.vs[j * AT_NU + du] = v;
    }
}

// query rows, relative-position weights and sinks of the block: identical to the Metal kernel's prologue
__device__ __forceinline__ void at_load(AttnStage & S, const float * A, const AttnBArgs & a, uint g, uint t0, uint nq, uint tid) {
    #pragma unroll
    for (uint q = 0; q < AQT * 3 * AT_NU / 128; q++) {
        const uint i = tid + q * 128, row = i >> 4, du = i & 15, tt = row / 3, h = row % 3;
        const ulong base = (ulong) a.qp_off + (ulong) (t0 + tt) * (NH * HD) + (ulong) (g * 3 + h) * HD + du * 8;
        v4h lo = mk_v4h(0.0f), hi = mk_v4h(0.0f);
        if (tt < nq) { lo = mk_v4h(*(const v4f *) (A + base)); hi = mk_v4h(*(const v4f *) (A + base + 4)); }
        ((v4h *) &S.qs[row][du * 8])[0] = lo;
        ((v4h *) &S.qs[row][du * 8])[1] = hi;
    }
    for (uint i = tid; i < AQT * 3 * NREL; i += 128) {
        const uint row = i / NREL, r = i % NREL, tt = row / 3, h = row % 3;
        S.rs[row][r] = tt < nq ? A[a.rp_off + (t0 + tt) * (NH * NREL) + (g * 3 + h) * NREL + r] : 0.0f;
    }
    if (tid < AQT * 3) { const uint tt = tid / 3, h = tid % 3; S.sk[tid] = tt < nq ? A[a.sink_off + (t0 + tt) * NH + g * 3 + h] : 0.0f; }
}

__device__ __forceinline__ void k_attn_b_h(const uchar * PB, float * A, kv_t * KV, AttnBArgs & a, v2u tgp, ushort tid) {
    __shared__ AttnStage S;
    const uint g = tgp.y, t0 = tgp.x * AQT;
    const uint nq = min((uint) AQT, a.T - t0);
    const uint rg = tid >> 4, kp = tid & (AT_NG - 1), r0 = rg * 3;
    at_load(S, A, a, g, t0, nq, tid);
    const uint plast = a.p0 + t0 + nq - 1, pfirst = a.p0 + t0, qp = pfirst + rg;
    const uint kstart = (a.window > 0 && pfirst + 1 > a.window) ? pfirst + 1 - a.window : 0;
    const float * relb = (const float *) (PB + a.relbias_w);
    float o[3][8], m[3], l[3];
    #pragma unroll
    for (int h = 0; h < 3; h++) { m[h] = 0.0f; l[h] = 1.0f; for (int d = 0; d < 8; d++) o[h][d] = 0.0f; }
    threadgroup_barrier(0);
    for (uint kc = kstart; kc <= plast; kc += AT_NK) {
        const uint nk = min((uint) AT_NK, plast + 1 - kc);
        at_stage(S, KV, a, g, kc, nk, tid);
        threadgroup_barrier(0);
        // ---- 6 scores: 3 rows (one query position, 3 heads) x 2 keys
        float s[3][2];
        #pragma unroll
        for (int h = 0; h < 3; h++) { s[h][0] = 0.0f; s[h][1] = 0.0f; }
        #pragma unroll 4   // 16 unrolled copies spilled the accumulators to scratch (1176 B/lane)
        for (uint du = 0; du < AT_NU; du++) {
            const uint sw = du & 7;
            const int4 k0 = S.ks[du * AT_NK + (kp ^ sw)];
            const int4 k1 = S.ks[du * AT_NK + ((kp + AT_NG) ^ sw)];
            const int4 q0 = *(const int4 *) &S.qs[r0 + 0][du * 8];
            const int4 q1 = *(const int4 *) &S.qs[r0 + 1][du * 8];
            const int4 q2 = *(const int4 *) &S.qs[r0 + 2][du * 8];
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                const v2h ka = at_pair(k0, b), kb = at_pair(k1, b);
                s[0][0] = at_fdot2(at_pair(q0, b), ka, s[0][0]);
                s[0][1] = at_fdot2(at_pair(q0, b), kb, s[0][1]);
                s[1][0] = at_fdot2(at_pair(q1, b), ka, s[1][0]);
                s[1][1] = at_fdot2(at_pair(q1, b), kb, s[1][1]);
                s[2][0] = at_fdot2(at_pair(q2, b), ka, s[2][0]);
                s[2][1] = at_fdot2(at_pair(q2, b), kb, s[2][1]);
            }
        }
        // ---- relative-position bias (clipped at dist < EXT), causal + window mask, sink
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            #pragma unroll
            for (int c = 0; c < 2; c++) {
                const uint kpg = kc + kp + 16 * c;
                const bool ok = (kp + 16 * c < nk) && (rg < nq) && (kpg <= qp) && (a.window == 0 || qp - kpg < a.window);
                float acc = s[h][c];
                const uint dist = qp - kpg;
                if (ok && dist < EXT) {
                    const float * rp = relb + dist * NREL, * rs = S.rs[r0 + h];
                    #pragma unroll
                    for (int u = 0; u < 4; u++) {
                        const v4f rv = *(const v4f *) (rs + 4 * u), bv = *(const v4f *) (rp + 4 * u);
                        acc += rv.x * bv.x; acc += rv.y * bv.y; acc += rv.z * bv.z; acc += rv.w * bv.w;
                    }
                }
                s[h][c] = ok ? acc - S.sk[r0 + h] : -INFINITY;
            }
        }
        // ---- online softmax: row max over the group, rescale of this lane's accumulators
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            float mx = fmaxf(s[h][0], s[h][1]);
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffffffffffull, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffffffffffull, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffffffffffull, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffffffffffull, mx, 8));
            mx = fmaxf(m[h], mx);
            const float f = exp(m[h] - mx);
            l[h] *= f; m[h] = mx;
            #pragma unroll
            for (int d = 0; d < 8; d++) o[h][d] *= f;
        }
        // ---- probabilities of this lane's keys -> LDS for the value pass, row sums through the group
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            const float pa = exp(s[h][0] - m[h]), pb = exp(s[h][1] - m[h]);
            S.ss[r0 + h][kp] = pa;
            S.ss[r0 + h][kp + AT_NG] = pb;
            float t = pa + pb;
            t += __shfl_xor_sync(0xffffffffffffffffull, t, 1);
            t += __shfl_xor_sync(0xffffffffffffffffull, t, 2);
            t += __shfl_xor_sync(0xffffffffffffffffull, t, 4);
            t += __shfl_xor_sync(0xffffffffffffffffull, t, 8);
            l[h] += t;
        }
        threadgroup_barrier(0);
        // ---- value pass: 3 rows x 8 dims per lane, one ds_read_b128 and 24 FMA per key
        #pragma unroll 4
        for (int j = 0; j < AT_NK; j++) {
            const int4 vv = S.vs[j * AT_NU + kp];
            const v4f va = mk_v4f(*(const v4h *) &vv.x), vb = mk_v4f(*(const v4h *) &vv.z);
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                const float p = S.ss[r0 + h][j];
                o[h][0] += p * va.x; o[h][1] += p * va.y; o[h][2] += p * va.z; o[h][3] += p * va.w;
                o[h][4] += p * vb.x; o[h][5] += p * vb.y; o[h][6] += p * vb.z; o[h][7] += p * vb.w;
            }
        }
        threadgroup_barrier(0);
    }
    // ---- epilogue: o/l * sigmoid(gate), the same index arithmetic as the Metal kernel
    #pragma unroll
    for (int h = 0; h < 3; h++) {
        if (rg < nq) {
            const uint i0 = (t0 + rg) * (NH * HD) + (g * 3 + h) * HD + kp * 8;
            #pragma unroll
            for (int d = 0; d < 8; d++) {
                const uint i = i0 + d;
                A[a.out_off + i] = o[h][d] / l[h] * sigm(A[a.gate_off + i]);
            }
        }
    }
}
