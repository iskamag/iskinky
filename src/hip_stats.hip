// On-device softmax summary of one row's logits, for `--logits-dump` on the batched/paged paths
// (`serve-paged`, batch-paged `decode`): log-sum-exp, entropy and the exact top-k, written to a
// fixed `2k+3`-float row so the host reads that instead of n_vocab logits.
//
//   k_logit_stats: grid (ntok, 1, 1), block 256
//     out = A[logits_off + b * tstride], length n; every value is softcapped first
//     (c * tanh(x / c) for cap > 0), which is monotone, so the ranking survives it.
//     Row b of OUT: [lse, h, chosen, k, (logp_0, id_0), ..., (logp_k-1, id_k-1)]
//     with logp = y - lse, `chosen` = logp of `chosen_tok[b]` in that capped space (callers that
//     sample on the device pass 0xFFFFFFFF to skip it).
//
// Included at the end of src/hip_paged.hip (and registered in build.rs rerun-if-changed).
#ifndef HIP_STATS_HIP
#define HIP_STATS_HIP

#define STATS_MAX_K 64u    // logit_dump::MAX_K

struct LogitStatsArgs {
    uint logits_off, n, tstride, out_off;
    uint ntok, k, chosen_off, cap_bits;
    uint pad[2];
};

// Same two-level reduction and tie-break as the top-k selection in src/hip_serve.hip
// (`k_topk_logits_b`): per-partition maximum, then a parallel pass counting `y > m` and `y == m`
// in token-id order. A row on which the model assigns a mass to every token is finite, so an
// infinite maximum is left alone and reported as-is.
extern "C" __global__ void k_logit_stats(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6)
{
    float * A = (float *) __b2;
    const LogitStatsArgs & a = *(const LogitStatsArgs *) __b5;
    const int * chosen_tok = (const int *) __b6;
    const uint b = blockIdx.x;
    const ushort full = (ushort) threadIdx.x, sg = (ushort) (full >> 5), lane = (ushort) (full & 31);
    const uint K = min(a.k, STATS_MAX_K);
    const float cap = as_type<float>(a.cap_bits);
    const float * lg = A + (ulong) b * a.tstride + a.logits_off;

    __shared__ float s_m[8];
    __shared__ float s_s1, s_s2, s_e;
    __shared__ uint s_nc, s_have;
    __shared__ float s_cv[STATS_MAX_K];
    __shared__ uint s_ci[STATS_MAX_K];
    __shared__ float s_row[127];

    if (full == 0) { s_nc = 0u; s_have = 0u; }
    threadgroup_barrier(0);

    // 1. row maximum; sums whose maximum is infinite need no terms (0 * inf would be NaN)
    float mx = -INFINITY;
    for (uint i = full; i < a.n; i += 256) mx = fmaxf(mx, cap > 0.0f ? cap * tanhf(lg[i] / cap) : lg[i]);
    mx = simd_max(mx);
    if (lane == 0) s_m[sg] = mx;
    threadgroup_barrier(0);
    if (full == 0) { float m = -INFINITY; for (uint j = 0; j < 8; j++) m = fmaxf(m, s_m[j]); s_m[0] = m; }
    threadgroup_barrier(0);
    const float m = s_m[0];
    const bool finite = m < INFINITY;
    if (full == 0) { s_s1 = 0.0f; s_s2 = 0.0f; s_e = 0.0f; }
    threadgroup_barrier(0);

    // 2. sum of w = exp(y - m), sum of w * y, pass 1 of the top-k candidate scan
    float s1 = 0.0f, s2 = 0.0f, e = 0.0f;
    for (uint i = full; i < a.n; i += 256) {
        const float y = cap > 0.0f ? cap * tanhf(lg[i] / cap) : lg[i];
        if (finite) {
            const float w = expf(y - m);
            s1 += w;
            s2 += w * y;
            if (w > 0.0f) e += w * (y - m);          // w == 0 would make 0 * -inf a NaN
        }
        if (K > 0 && y > m && atomicAdd(&s_have, 1u) < STATS_MAX_K) {
            const uint p = atomicAdd(&s_nc, 1u);
            if (p < K) { s_cv[p] = y; s_ci[p] = i; }
        }
    }
    if (finite) {
        s1 = simd_sum(s1);
        s2 = simd_sum(s2);
        e = simd_sum(e);
        if (lane == 0) { atomicAdd(&s_s1, s1); atomicAdd(&s_s2, s2); atomicAdd(&s_e, e); }
    }
    threadgroup_barrier(0);

    // 3. fill the remaining candidates from the tokens that tie the maximum, in id order
    if (full == 0 && finite) {
        s_row[0] = m + logf(s_s1);                       // log-sum-exp
        s_row[1] = logf(s_s1) - s_e / s_s1;              // entropy (nats), s_e = sum w ln w
    }
    for (uint t0 = 0; K > 0 && finite && t0 < a.n; t0 += 256) {
        if (s_nc >= K) break;
        const uint i = t0 + full;
        if (i < a.n) {
            const float y = cap > 0.0f ? cap * tanhf(lg[i] / cap) : lg[i];
            if (y == m) {
                const uint p = atomicAdd(&s_nc, 1u);
                if (p < K) { s_cv[p] = y; s_ci[p] = i; }
            }
        }
        threadgroup_barrier(0);
    }

    // 4. descending sort of the <= 64 candidates (one thread: the row is tiny)
    if (full == 0 && finite) {
        const uint nc2 = min(s_nc, K);
        for (uint i = 0; i < nc2; i++) {
            for (uint j = i + 1; j < nc2; j++) {
                const float va = s_cv[i], vb = s_cv[j];
                const uint ia = s_ci[i], ib = s_ci[j];
                const bool swap = f32_to_ord(vb) > f32_to_ord(va) || (f32_to_ord(vb) == f32_to_ord(va) && ib < ia);
                if (swap) { s_cv[i] = vb; s_cv[j] = va; s_ci[i] = ib; s_ci[j] = ia; }
            }
        }
        const int ct = a.chosen_off != 0xFFFFFFFFu ? chosen_tok[b] : -1;
        const float cy = ct >= 0 && (uint) ct < a.n ? (cap > 0.0f ? cap * tanhf(lg[ct] / cap) : lg[ct]) : 0.0f;
        const uint kk = K > 0 ? nc2 : 0u;
        s_row[2] = ct >= 0 ? cy - s_row[0] : 0.0f;
        s_row[3] = (float) kk;
        for (uint i = 0; i < K; i++) {
            const bool have = i < kk;
            s_row[4 + 2 * i] = have ? s_cv[i] - s_row[0] : 0.0f;
            s_row[4 + 2 * i + 1] = have ? as_type<float>(s_ci[i]) : INFINITY;   // absent entry: id +inf
        }
    }
    threadgroup_barrier(0);
    // the whole row (2k+3 <= 131 floats) is staged in LDS so one block-wide copy lands it in OUT
    float * out = A + a.out_off + (ulong) b * (ulong) (2u * a.k + 3u);
    const uint o = full + 3u;
    if (o < 2u * a.k + 3u) out[o] = s_row[o];
}

#endif
