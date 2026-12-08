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

// ================================================================================================
// Per-slot KV quantization probe (`inkling kv-atlas`): in-place WHT-128 Gaussian Lloyd-Max
// (2/3/4-bit with least-squares optimal scale), symmetric int8, or LS-KIVI page fake-quant on fp16
// pages. Never dispatched during production serving; zero effect on any production kernel.
struct FakeQuantArgs {
    uint n_pages, slot, pt_wrap, pos0;
    uint k_bits, v_bits, pad0, pad1;
};

__device__ __constant__ float ATLAS_KV2_LUT[4] = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};
__device__ __constant__ float ATLAS_KV3_LUT[8] = {
    -2.1519457f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519457f
};
__device__ __constant__ float ATLAS_KV4_LUT[16] = {
    -2.73258948f, -2.06901712f, -1.61804628f, -1.25623110f,
    -0.94234037f, -0.65675905f, -0.38804826f, -0.12839502f,
     0.12839502f,  0.38804826f,  0.65675905f,  0.94234037f,
     1.25623110f,  1.61804628f,  2.06901712f,  2.73258948f
};

__device__ __forceinline__ float atlas_rademacher_sign(uint slot, uint g, uint d) {
    uint h = (slot * 2654435761u) ^ (g * 2246822519u) ^ (d * 3266489917u);
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    return (h & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float atlas_wht128_tg(float x, ushort tid, ushort sg, ushort lane, float * sh) {
    float o;
    o = simd_shuffle_xor(x, 1);  x = (lane & 1)  ? (o - x) : (x + o);
    o = simd_shuffle_xor(x, 2);  x = (lane & 2)  ? (o - x) : (x + o);
    o = simd_shuffle_xor(x, 4);  x = (lane & 4)  ? (o - x) : (x + o);
    o = simd_shuffle_xor(x, 8);  x = (lane & 8)  ? (o - x) : (x + o);
    o = simd_shuffle_xor(x, 16); x = (lane & 16) ? (o - x) : (x + o);
    sh[tid] = x;
    threadgroup_barrier(0);
    const float a0 = sh[lane];
    const float a1 = sh[32u + lane];
    const float a2 = sh[64u + lane];
    const float a3 = sh[96u + lane];
    const float b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
    float r;
    if (sg == 0)      r = b0 + b2;
    else if (sg == 1) r = b1 + b3;
    else if (sg == 2) r = b0 - b2;
    else              r = b1 - b3;
    threadgroup_barrier(0);
    return r * 0.08838834764831845f;
}

// Grid = (ntok, NKV, 2), block = 128. Slot 3 = fp16 paged KV pool, 5 = FakeQuantArgs, 8 = ptab.
extern "C" __global__ void k_kv_fakequant_paged(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
    void * __b5, void * __b6, void * __b7, void * __b8)
{
#ifndef KV8
    const FakeQuantArgs & a = *(const FakeQuantArgs *) __b5;
    const uint is_v = blockIdx.z;
    const uint bits = is_v ? a.v_bits : a.k_bits;
    if (bits == 0u) return;
    const uint pos = a.pos0 + blockIdx.x;
    const uint g = blockIdx.y;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31;
    const uint * pt = (const uint *) __b8;
    const uint pid = pt[pg_index(pos / KV_PAGE, a.pt_wrap)];
    const uint off = pos % KV_PAGE;
    kv_t * KV = (kv_t *) __b3;
    const ulong base = (((ulong) a.slot * a.n_pages + pid) * 2 * NKV + (is_v ? (NKV + g) : g)) * (ulong) (KV_PAGE * HD) + (ulong) off * HD;
    const float x = (float) KV[base + tid];
    __shared__ float r4[4], r4b[4], wsh[HD];

    if (bits == 8u) {
        const float sm = simd_max(fabsf(x));
        if (lane == 0) r4[sg] = sm;
        threadgroup_barrier(0);
        const float mx = fmaxf(fmaxf(r4[0], r4[1]), fmaxf(r4[2], r4[3]));
        const float sc = mx / 127.0f;
        const float xh = (sc > 0.0f) ? (clamp(rintf(x / sc), -127.0f, 127.0f) * sc) : 0.0f;
        KV[base + tid] = (h16) xh;
        return;
    }

    const float sign = atlas_rademacher_sign(a.slot, g, tid);
    const float y = atlas_wht128_tg(x * sign, tid, sg, lane, wsh);
    const float s2 = simd_sum(y * y);
    if (lane == 0) r4[sg] = s2;
    threadgroup_barrier(0);
    const float norm2 = r4[0] + r4[1] + r4[2] + r4[3];
    const float inv_rms = (norm2 > 1e-24f) ? rsqrtf(norm2 * (1.0f / (float) HD)) : 0.0f;
    const float z = y * inv_rms;
    const float az = fabsf(z);

    float c = 0.0f;
    if (bits == 2u) {
        uint mag = (uint) (az >= 0.9815988f);
        uint q = (z >= 0.0f) ? (2u + mag) : (1u - mag);
        c = ATLAS_KV2_LUT[q];
    } else if (bits == 3u) {
        uint mag = (uint) (az >= 0.5005497f) + (uint) (az >= 1.0499573f) + (uint) (az >= 1.7479275f);
        uint q = (z >= 0.0f) ? (4u + mag) : (3u - mag);
        c = ATLAS_KV3_LUT[q];
    } else if (bits == 4u) {
        uint mag = (uint) (az >= 0.2582217f) + (uint) (az >= 0.5224037f) + (uint) (az >= 0.7995498f)
                 + (uint) (az >= 1.0992858f) + (uint) (az >= 1.4371388f) + (uint) (az >= 1.8435318f)
                 + (uint) (az >= 2.4008034f);
        uint q = (z >= 0.0f) ? (8u + mag) : (7u - mag);
        c = ATLAS_KV4_LUT[q];
    }
    const float syc = simd_sum(y * c);
    const float scc = simd_sum(c * c);
    if (lane == 0) { r4[sg] = syc; r4b[sg] = scc; }
    threadgroup_barrier(0);
    const float dot_yc = r4[0] + r4[1] + r4[2] + r4[3];
    const float dot_cc = r4b[0] + r4b[1] + r4b[2] + r4b[3];
    const float sc = (norm2 > 1e-24f && dot_cc > 0.0f) ? (dot_yc / dot_cc) : 0.0f;
    const float yh = c * sc;
    const float xh = atlas_wht128_tg(yh, tid, sg, lane, wsh) * sign;
    KV[base + tid] = (h16) xh;
#endif
}

__device__ __forceinline__ float kivi_q_fp8(float x, int e_bits, int m_bits, int bias) {
    const float sgn = (x < 0.0f) ? -1.0f : 1.0f;
    const float ax = fabsf(x);
    const int emax = (1 << e_bits) - 1;
    const int min_exp = 1 - bias;
    const int max_exp = emax - bias;
    const float min_norm = ldexpf(1.0f, min_exp);
    if (ax < min_norm) {
        const float sub_step = ldexpf(1.0f, min_exp - m_bits);
        return sgn * rintf(ax / sub_step) * sub_step;
    }
    int e = (int) floorf(log2f(ax + 1e-30f));
    if (e < min_exp) e = min_exp;
    if (e > max_exp) e = max_exp;
    const float step = ldexpf(1.0f, e - m_bits);
    float q = rintf(ax / step) * step;
    const float max_val = (2.0f - ldexpf(1.0f, -m_bits)) * ldexpf(1.0f, max_exp);
    if (q > max_val) q = max_val;
    return sgn * q;
}

// Page-channel LS-KIVI fake-quantization for `inkling kv-atlas` (`INK_ATLAS_MODE=kivi`).
// Grid = (n_sealed_pages, NKV, 2), block = 128 (1 thread = 1 channel d across all 32 tokens of the page).
extern "C" __global__ void k_kv_fakequant_kivi_page(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
    void * __b5, void * __b6, void * __b7, void * __b8)
{
#ifndef KV8
    const FakeQuantArgs & a = *(const FakeQuantArgs *) __b5;
    const uint is_v = blockIdx.z;
    const uint raw_code = is_v ? a.v_bits : a.k_bits;
    const uint code = raw_code & 0x3Fu;
    if (code < 10u) return;
    const bool use_fp8_self = (raw_code & 0x80u) != 0u;
    const uint pg = a.pos0 + blockIdx.x;
    const uint g = blockIdx.y;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31;
    const uint * pt = (const uint *) __b8;
    const uint pid = pt[pg_index(pg, a.pt_wrap)];
    kv_t * KV = (kv_t *) __b3;
    const ulong base = (((ulong) a.slot * a.n_pages + pid) * 2 * NKV + (is_v ? (NKV + g) : g)) * (ulong) (KV_PAGE * HD) + (ulong) tid;

    float x[KV_PAGE];
    float mn = 1e30f, mx = -1e30f, xsum = 0.0f;
    #pragma unroll
    for (int t = 0; t < KV_PAGE; t++) {
        const float v = (float) KV[base + (ulong) t * HD];
        x[t] = v;
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
        xsum += v;
    }

    __shared__ float sh_rng[HD];
    __shared__ float r4[4], r4b[4];
    const float raw_rng = mx - mn;

    int lv = 15;
    float alpha = 0.95f;
    int ls_iters = 1;
    bool fp16_meta = false;

    if (code == 34u) {
        sh_rng[tid] = raw_rng;
        threadgroup_barrier(0);
        uint rank = 0;
        for (uint j = 0; j < HD; j++) {
            const float rj = sh_rng[j];
            if (rj > raw_rng || (rj == raw_rng && j < tid)) rank++;
        }
        threadgroup_barrier(0);
        if (rank < 64u) { lv = 15; alpha = 0.95f; ls_iters = 1; }
        else            { lv = 7;  alpha = 0.85f; ls_iters = 2; }
    } else if (code == 12u) { lv = 3;  alpha = 0.75f; ls_iters = 2; }
    else if (code == 15u)   { lv = 4;  alpha = 0.80f; ls_iters = 2; }
    else if (code == 13u)   { lv = 7;  alpha = 0.85f; ls_iters = 2; }
    else if (code == 21u)   { lv = 10; alpha = 0.90f; ls_iters = 2; }
    else if (code == 14u)   { lv = 15; alpha = 0.95f; ls_iters = 1; }
    else if (code == 22u)   { lv = 21; alpha = 0.97f; ls_iters = 1; }
    else if (code == 25u)   { lv = 31; alpha = 0.98f; ls_iters = 1; }
    else if (code == 36u)   { lv = 15; alpha = 1.00f; ls_iters = 0; fp16_meta = true; }
    else return;

    const float flv = (float) lv;
    const float xm = xsum * (1.0f / (float) KV_PAGE);
    const float mid = 0.5f * (mn + mx);
    const float half = 0.5f * raw_rng * alpha + 1e-12f;
    float z = mid - half;
    float s = (2.0f * half) / flv;

    for (int it = 0; it < ls_iters; it++) {
        float qsum = 0.0f;
        float qs[KV_PAGE];
        const float inv_s = 1.0f / fmaxf(s, 1e-8f);
        #pragma unroll
        for (int t = 0; t < KV_PAGE; t++) {
            const float q = clamp(rintf((x[t] - z) * inv_s), 0.0f, flv);
            qs[t] = q;
            qsum += q;
        }
        const float qm = qsum * (1.0f / (float) KV_PAGE);
        float q2 = 0.0f, qx = 0.0f;
        #pragma unroll
        for (int t = 0; t < KV_PAGE; t++) {
            const float qd = qs[t] - qm;
            q2 += qd * qd;
            qx += qd * (x[t] - xm);
        }
        if (q2 > 1e-8f) {
            const float s_new = fmaxf(qx / q2, 1e-8f);
            z = xm - s_new * qm;
            s = s_new;
        }
    }

    const float rng = s * flv;
    float z_q = z, rng_q = rng;
    if (fp16_meta) {
        z_q = (float) (h16) z;
        rng_q = (float) (h16) rng;
    } else if (use_fp8_self) {
        z_q = kivi_q_fp8(z, 3, 4, 4);
        rng_q = kivi_q_fp8(fmaxf(rng, 0.0f), 4, 4, 10);
    } else {
        const float zm_w = simd_max(fabsf(z));
        const float rm_w = simd_max(rng);
        if (lane == 0) { r4[sg] = zm_w; r4b[sg] = rm_w; }
        threadgroup_barrier(0);
        const float zm = (float) (h16) (fmaxf(fmaxf(r4[0], r4[1]), fmaxf(r4[2], r4[3])) + 1e-12f);
        const float rm = (float) (h16) (fmaxf(fmaxf(r4b[0], r4b[1]), fmaxf(r4b[2], r4b[3])) + 1e-12f);
        threadgroup_barrier(0);
        z_q = (zm > 0.0f) ? (clamp(rintf(z / zm * 127.0f), -127.0f, 127.0f) * (zm / 127.0f)) : 0.0f;
        rng_q = (rm > 0.0f) ? (clamp(rintf(rng / rm * 255.0f), 1.0f, 255.0f) * (rm / 255.0f)) : 0.0f;
    }

    const float s_q = fmaxf(rng_q / flv, 1e-8f);
    const float inv_sq = 1.0f / s_q;
    #pragma unroll
    for (int t = 0; t < KV_PAGE; t++) {
        const float qf = clamp(rintf((x[t] - z_q) * inv_sq), 0.0f, flv);
        KV[base + (ulong) t * HD] = (h16) (z_q + qf * s_q);
    }
#endif
}

#endif
