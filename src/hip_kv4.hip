// Hybrid WHT-KV4 (full-attention slots) + Quest per-page summaries + paged sparse decode attention.
//
// In hybrid mode (`--kv4`), the 40 SWA slots stay 8-bit (`--kv8`), while the 8 full-attention slots
// store 128-dim K and V rows orthogonally rotated by `Q_{slot,g} = H_128 * D_{slot,g}` and quantised
// to 16-level symmetric uniform 4-bit nibbles (`(q - 7.5) * sc`) with an fp32 scale:
//   [slot][pid][which (0=K,1=V)][g (0..7)] -> 2176 B = words[32][16] (2048 B) + scales[32] (128 B).
// One page per slot is 34,816 B (34 KiB). Because `Q_{slot,g}` does not depend on token position,
// KV4 pages keep NoPE position independence across SCR relocation, prefix/chunk sharing and disk IO.
//
// Paged sparse attention (`--sparse-topk K`) works for fp16, `--kv8`, and `--kv4` full-attention
// slots (both resident and `--kv-disk` tiered): `k_summarize_full_*` builds a 264-byte Quest min/max
// summary per (slot, page, g), `k_score_pages_quest` scores candidate pages on GPU, and
// `k_attn_paged[_kv4]_sparse_d` attends over an arbitrary sorted list of logical page indices.
// Included at the end of `src/hip_paged.hip`; registered in `build.rs` `rerun-if-changed`.
#ifndef HIP_KV4_HIP
#define HIP_KV4_HIP

#define KV4_ROW_WORDS      16u
#define KV4_BLK_WORDS_B    2048u
#define KV4_BLK_BYTES      2176u

// Deterministic per-(slot, g, d) Rademacher sign in {-1, +1}; matches src/kv4.rs::rademacher_sign.
__device__ __host__ __forceinline__ float kv4_rademacher_sign(uint slot, uint g, uint d) {
    uint h = (slot * 2654435761u) ^ (g * 2246822519u) ^ (d * 3266489917u);
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    return (h & 1u) ? -1.0f : 1.0f;
}

// Normalized 128-point Walsh-Hadamard transform across 128 threads (4 wave32s, 1 dim/thread).
// Symmetric & self-inverse: H_128^T = H_128, H_128 * H_128 = I.
__device__ __forceinline__ float kv4_wht128_tg(float x, ushort tid, ushort sg, ushort lane, float * sh) {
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
    return r * 0.08838834764831845f; // 1 / sqrt(128)
}

__device__ __forceinline__ uchar * kv4_blk_ptr(uchar * KV4, uint n_pages, uint pid, uint slot, uint which, uint g) {
    const ulong idx = ((ulong) slot * (ulong) n_pages + (ulong) pid) * (ulong) (2u * NKV) + (ulong) (which * NKV + g);
    return KV4 + idx * (ulong) KV4_BLK_BYTES;
}

__device__ __forceinline__ const uchar * kv4_blk_cptr(const uchar * KV4, uint n_pages, uint pid, uint slot, uint which, uint g) {
    const ulong idx = ((ulong) slot * (ulong) n_pages + (ulong) pid) * (ulong) (2u * NKV) + (ulong) (which * NKV + g);
    return KV4 + idx * (ulong) KV4_BLK_BYTES;
}

// Quantize & pack one rotated 128-dim vector (1 dim/thread) into 16 uint32 + fp32 scale,
// returning the dequantized rotated value so decode's `owns` path matches stored bytes exactly.
__device__ __forceinline__ float kv4_pack_row(float val, uint * dst_words, float * dst_scale,
                                              ushort tid, ushort sg, ushort lane, float * red4) {
    const float am = simd_max(fabsf(val));
    if (lane == 0) red4[sg] = am;
    threadgroup_barrier(0);
    const float mx = fmaxf(fmaxf(red4[0], red4[1]), fmaxf(red4[2], red4[3]));
    threadgroup_barrier(0);
    if (!(mx > 0.0f)) {
        if ((tid & 7u) == 0u) dst_words[tid >> 3] = 0x88888888u;
        if (tid == 0) *dst_scale = 0.0f;
        return 0.0f;
    }
    const float sc = fmaxf(mx / 7.5f, 1e-7f);
    const int qi = clamp((int) floorf(val / sc + 8.0f), 0, 15);
    const uint q = (uint) qi;
    uint w = q << ((tid & 7u) * 4u);
    w |= (uint) simd_shuffle_xor((int) w, 1);
    w |= (uint) simd_shuffle_xor((int) w, 2);
    w |= (uint) simd_shuffle_xor((int) w, 4);
    if ((tid & 7u) == 0u) dst_words[tid >> 3] = w;
    if (tid == 0) *dst_scale = sc;
    return (float(qi) - 7.5f) * sc;
}

// Dot 32 dims (pp*32 .. pp*32+31) of rotated 4-bit K against qs4[0..2][pp*8..pp*8+7].
__device__ __forceinline__ void kv4_dot_k32(const uint * words, float sc, ushort pp,
                                            const v4f qs4[3][HD / 4], float acc[3]) {
    if (sc == 0.0f) return;
    const uint4 w4 = *(const uint4 *) (words + pp * 4u);
    const uint ws[4] = {w4.x, w4.y, w4.z, w4.w};
    float lacc[3] = {0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const uint u = ws[i];
        const v4f k0 = mk_v4f(float(int(u & 0xFu)) - 7.5f, float(int((u >> 4) & 0xFu)) - 7.5f,
                              float(int((u >> 8) & 0xFu)) - 7.5f, float(int((u >> 12) & 0xFu)) - 7.5f);
        const v4f k1 = mk_v4f(float(int((u >> 16) & 0xFu)) - 7.5f, float(int((u >> 20) & 0xFu)) - 7.5f,
                              float(int((u >> 24) & 0xFu)) - 7.5f, float(int((u >> 28) & 0xFu)) - 7.5f);
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            lacc[h] += dot(qs4[h][pp * 8 + i * 2 + 0], k0) + dot(qs4[h][pp * 8 + i * 2 + 1], k1);
        }
    }
    #pragma unroll
    for (int h = 0; h < 3; h++) acc[h] += lacc[h] * sc;
}

__device__ __forceinline__ v4f kv4_load_v4(const uint * words, float sc, ushort lane) {
    const ushort u = ((const ushort *) words)[lane];
    return mk_v4f(float(int(u & 0xFu)) - 7.5f, float(int((u >> 4) & 0xFu)) - 7.5f,
                  float(int((u >> 8) & 0xFu)) - 7.5f, float(int((u >> 12) & 0xFu)) - 7.5f) * sc;
}

// ================================================================================================
// 1. Prefill K/V prep for WHT-KV4 full-attention slots: rotates Q into A[qp_off] and packs rotated
//    4-bit K/V into the KV4 page pool (slot 3). Uses the exact same PagedPrepArgs as k_kvprep_paged_b.
extern "C" __global__ void k_kvprep_kv4_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7, void * __b8) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    uchar * KV4 = (uchar *) __b3;
    float * CS = (float *) __b4;
    PagedPrepArgs & pa = *(PagedPrepArgs *) __b5;
    const uint * pt = (const uint *) __b8;
    KvPrepArgs & a = pa.a;

    __shared__ float red[4][8];
    __shared__ float wsh[HD];
    const uint t = blockIdx.x, g = blockIdx.y, pos = a.p0 + t;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31;
    const float tau = a.is_full ? 1.0f + a.log_alpha * log(max(1.0f, float(pos + 1) / a.log_floor)) : 1.0f;
    const float * qclip = (const float *) (PB + a.qclip_w);

    float q[3];
    for (int h = 0; h < 3; h++) {
        const uint H = g * 3 + h, qi = t * (NH * HD) + H * HD + tid;
        q[h] = ((a.qhalf & 2) ? float(((const h16 *) (A + a.q_off))[qi]) : A[a.q_off + qi]) * qclip[H * HD + tid];
    }
    const uint c = g * HD + tid;
    float kv[2];
    const float scl = a.kdyn_off >= 0 ? (1.0f / 3.0f) : 0.4472135954999579f;
    for (int which = 0; which < 2; which++) {
        const uint xo = which == 0 ? a.k_off : a.v_off;
        const float * hh = CS + a.cs_off + (which * NKV * HD + c) * 3;
        const float * w = (const float *) (PB + (which == 0 ? a.kconv_w : a.vconv_w)) + c * 4;
        float x[4];
        for (int j = 0; j < 4; j++) { const int tt = int(t) - 3 + j; x[j] = tt >= 0 ? A[xo + tt * (NKV * HD) + c] : hh[3 + tt]; }
        float acc = w[0] * x[0] + w[1] * x[1] + w[2] * x[2] + w[3] * x[3];
        const int dyn = which == 0 ? a.kdyn_off : a.vdyn_off;
        if (dyn >= 0) { const float * tp = A + dyn + t * 32 + g * 4; acc += tp[0] * x[3] + tp[1] * x[2] + tp[2] * x[1] + tp[3] * x[0]; }
        kv[which] = (x[3] + acc) * scl;
    }
    float r = 0;
    if (tid < 48) {
        const uint h = tid / 16, i = tid % 16, H = g * 3 + h;
        r = A[a.r_off + t * (NH * NREL) + H * NREL + i] * ((const float *) (PB + a.relclip_w))[H * NREL + i];
    }
    float rn = r * r;
    rn += simd_shuffle_xor(rn, 1); rn += simd_shuffle_xor(rn, 2); rn += simd_shuffle_xor(rn, 4); rn += simd_shuffle_xor(rn, 8);
    {
        const float s0 = simd_sum(q[0] * q[0]), s1 = simd_sum(q[1] * q[1]), s2 = simd_sum(q[2] * q[2]);
        const float s3 = simd_sum(kv[0] * kv[0]), s4 = simd_sum(kv[1] * kv[1]);
        if (lane == 0) { red[sg][0] = s0; red[sg][1] = s1; red[sg][2] = s2; red[sg][3] = s3; red[sg][4] = s4; }
    }
    threadgroup_barrier(0);
    float tot[5];
    for (int i = 0; i < 5; i++) tot[i] = red[0][i] + red[1][i] + red[2][i] + red[3][i];

    const float sign = kv4_rademacher_sign(pa.slot, g, tid);
    for (int h = 0; h < 3; h++) {
        const float f = clamp(QK_CLIP / (sqrt(tot[h]) + 1e-6f), 0.0f, 1.0f) * tau * 0.08838834764831845f;
        const float qr = kv4_wht128_tg(q[h] * f * sign, tid, sg, lane, wsh);
        if (a.qhalf & 1) ((h16 *) (A + a.qp_off))[t * (NH * HD) + (g * 3 + h) * HD + tid] = h16(qr);
        else A[a.qp_off + t * (NH * HD) + (g * 3 + h) * HD + tid] = qr;
    }
    if (tid < 48) A[a.rp_off + t * (NH * NREL) + (g * 3 + tid / 16) * NREL + tid % 16] = r * clamp(REL_CLIP / (sqrt(rn) + 1e-6f), 0.0f, 1.0f) * tau;

    if ((pa.flags & 1u) == 0u) {
        const float kf = clamp(QK_CLIP / (sqrt(tot[3]) + 1e-6f), 0.0f, 1.0f), vf = rsqrt(tot[4] / HD + 1e-6f);
        const float kr = kv4_wht128_tg(kv[0] * kf * sign, tid, sg, lane, wsh);
        const float vr = kv4_wht128_tg(kv[1] * vf * sign, tid, sg, lane, wsh);
        const uint page = pos / KV_PAGE, off = pos % KV_PAGE;
        const uint pid = pt[pg_index(page, pa.pt_wrap)];
        uchar * kb = kv4_blk_ptr(KV4, pa.n_pages, pid, pa.slot, 0u, g);
        uchar * vb = kv4_blk_ptr(KV4, pa.n_pages, pid, pa.slot, 1u, g);
        __shared__ float r4[4];
        kv4_pack_row(kr, (uint *) (kb + off * 64u), ((float *) (kb + KV4_BLK_WORDS_B)) + off, tid, sg, lane, r4);
        kv4_pack_row(vr, (uint *) (vb + off * 64u), ((float *) (vb + KV4_BLK_WORDS_B)) + off, tid, sg, lane, r4);
    }
}

// ================================================================================================
// 2. Prefill full-attention over WHT-KV4 pages: rotated Q is already in A[qp_off], K/V stay rotated
//    through fdot2 + softmax + V accumulate, and only the <= 24 final output rows are inverse-WHT'd.
template <int QT, int TH>
__device__ __forceinline__ void at_stage_kv4_t(AttnStageT<QT> & S, const uchar * KV4, const PagedBRow & pb, uint g, uint kc, uint nk, uint tid) {
    #pragma unroll
    for (uint q = 0; q < AT_NK * AT_NU / TH; q++) {
        const uint i = tid + q * TH, j = i >> 4, du = i & 15;
        const uint p = kc + min(j, nk - 1);
        const uint page = p / KV_PAGE, off = p % KV_PAGE;
        const uint pid = pb.pt[pg_index(page, pb.wrap)];
        const uchar * kb = kv4_blk_cptr(KV4, pb.n_pages, pid, pb.slot, 0u, g);
        const uchar * vb = kv4_blk_cptr(KV4, pb.n_pages, pid, pb.slot, 1u, g);
        const float ksc = ((const float *) (kb + KV4_BLK_WORDS_B))[off];
        const float vsc = ((const float *) (vb + KV4_BLK_WORDS_B))[off];
        const uint kw = ((const uint *) (kb + off * 64u))[du];
        const uint vw = ((const uint *) (vb + off * 64u))[du];
        int4 k, v;
        ((v4h *) &k)[0] = mk_v4h(mk_v4f(float(int(kw & 0xFu)) - 7.5f, float(int((kw >> 4) & 0xFu)) - 7.5f,
                                        float(int((kw >> 8) & 0xFu)) - 7.5f, float(int((kw >> 12) & 0xFu)) - 7.5f) * ksc);
        ((v4h *) &k)[1] = mk_v4h(mk_v4f(float(int((kw >> 16) & 0xFu)) - 7.5f, float(int((kw >> 20) & 0xFu)) - 7.5f,
                                        float(int((kw >> 24) & 0xFu)) - 7.5f, float(int((kw >> 28) & 0xFu)) - 7.5f) * ksc);
        ((v4h *) &v)[0] = mk_v4h(mk_v4f(float(int(vw & 0xFu)) - 7.5f, float(int((vw >> 4) & 0xFu)) - 7.5f,
                                        float(int((vw >> 8) & 0xFu)) - 7.5f, float(int((vw >> 12) & 0xFu)) - 7.5f) * vsc);
        ((v4h *) &v)[1] = mk_v4h(mk_v4f(float(int((vw >> 16) & 0xFu)) - 7.5f, float(int((vw >> 20) & 0xFu)) - 7.5f,
                                        float(int((vw >> 24) & 0xFu)) - 7.5f, float(int((vw >> 28) & 0xFu)) - 7.5f) * vsc);
        S.ks[du * AT_NK + (j ^ (du & 7))] = k;
        S.vs[j * AT_NU + du] = v;
    }
}

template <int QT, int TH>
__device__ __forceinline__ void k_attn_b_kv4_tile_t(
    const uchar * PB, float * A, const uchar * KV4, const AttnBArgs & a,
    uint g, uint t0, uint nq, uint pfirst, ushort tid, const PagedBRow & pb, uint min_kpos)
{
    __shared__ AttnStageT<QT> S;
    const uint rg = tid >> 4, kp = tid & (AT_NG - 1), r0 = rg * 3;

    at_load_t<QT, TH>(S, A, a, g, t0, nq, tid);
    const uint plast = pfirst + nq - 1, qp = pfirst + rg;
    const uint kstart_w = (a.window > 0 && pfirst + 1 > a.window) ? pfirst + 1 - a.window : 0;
    const uint kstart = kstart_w > min_kpos ? kstart_w : min_kpos;
    const float * relb = (const float *) (PB + a.relbias_w);

    float o[3][8], m[3], l[3];
    #pragma unroll
    for (int h = 0; h < 3; h++) { m[h] = 0.0f; l[h] = 1.0f; for (int d = 0; d < 8; d++) o[h][d] = 0.0f; }
    threadgroup_barrier(0);

    for (uint kc = kstart; kc <= plast; kc += AT_NK) {
        const uint nk = min((uint) AT_NK, plast + 1 - kc);
        at_stage_kv4_t<QT, TH>(S, KV4, pb, g, kc, nk, tid);
        threadgroup_barrier(0);
        float s[3][2];
        #pragma unroll
        for (int h = 0; h < 3; h++) { s[h][0] = 0.0f; s[h][1] = 0.0f; }
        #pragma unroll 4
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
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            #pragma unroll
            for (int c = 0; c < 2; c++) {
                const uint kpg = kc + kp + 16 * c;
                const bool ok = (kp + 16 * c < nk) && (rg < nq) && (kpg <= qp) && (kpg >= min_kpos) && (a.window == 0 || qp - kpg < a.window);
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
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            const float pa_ = exp(s[h][0] - m[h]), pb_ = exp(s[h][1] - m[h]);
            S.ss[r0 + h][kp] = pa_;
            S.ss[r0 + h][kp + 16] = pb_;
            float ls = pa_ + pb_;
            ls += __shfl_xor_sync(0xffffffffffffffffull, ls, 1);
            ls += __shfl_xor_sync(0xffffffffffffffffull, ls, 2);
            ls += __shfl_xor_sync(0xffffffffffffffffull, ls, 4);
            ls += __shfl_xor_sync(0xffffffffffffffffull, ls, 8);
            l[h] += ls;
        }
        threadgroup_barrier(0);
        #pragma unroll 4
        for (int j = 0; j < AT_NK; j++) {
            const int4 v = S.vs[j * AT_NU + kp];
            const v4f va = mk_v4f(*(const v4h *) &v.x), vb = mk_v4f(*(const v4h *) &v.z);
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                const float p = S.ss[r0 + h][j];
                o[h][0] += p * va.x; o[h][1] += p * va.y; o[h][2] += p * va.z; o[h][3] += p * va.w;
                o[h][4] += p * vb.x; o[h][5] += p * vb.y; o[h][6] += p * vb.z; o[h][7] += p * vb.w;
            }
        }
        threadgroup_barrier(0);
    }

    float * obuf = (float *) S.ks;
    float * wsh_base = (float *) S.vs;
    const uint ngrp = TH / 128u;
    const uint grp = tid >> 7;
    const ushort ltid = (ushort) (tid & 127u), lsg = ltid >> 5, llane = ltid & 31u;
    float * wsh = wsh_base + grp * HD;
    const float sign = kv4_rademacher_sign(pb.slot, g, ltid);
    for (int h = 0; h < 3; h++) {
        if (rg < nq) {
            const float inv_l = 1.0f / l[h];
            #pragma unroll
            for (int d = 0; d < 8; d++) obuf[rg * HD + kp * 8 + d] = o[h][d] * inv_l;
        }
        threadgroup_barrier(0);
        const uint H = g * 3 + h;
        for (uint tt0 = 0; tt0 < nq; tt0 += ngrp) {
            const uint tt = tt0 + grp;
            const float in_v = (tt < nq) ? obuf[tt * HD + ltid] : 0.0f;
            const float val = kv4_wht128_tg(in_v, ltid, lsg, llane, wsh) * sign;
            if (tt < nq) {
                const ulong gi = (ulong) (t0 + tt) * (NH * HD) + (ulong) H * HD + ltid;
                const float gt = a.ghalf ? float(((const h16 *) (A + a.gate_off))[gi]) : A[a.gate_off + gi];
                A[a.out_off + gi] = val * sigm(gt);
            }
        }
        threadgroup_barrier(0);
    }
}

__device__ __forceinline__ void k_attn_b_kv4_tile(
    const uchar * PB, float * A, const uchar * KV4, const AttnBArgs & a,
    uint g, uint t0, uint nq, uint pfirst, ushort tid, const PagedBRow & pb, uint min_kpos)
{
    k_attn_b_kv4_tile_t<AQT, 128>(PB, A, KV4, a, g, t0, nq, pfirst, tid, pb, min_kpos);
}

extern "C" __global__ void k_attn_b_kv4(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7, void * __b8) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    const uchar * KV4 = (const uchar *) __b3;
    PagedBAttnArgs & pa = *(PagedBAttnArgs *) __b5;
    const uint * pt = (const uint *) __b8;
    const AttnBArgs & a = pa.a;
    const uint g = blockIdx.y, t0 = blockIdx.x * AQT, nq = min((uint) AQT, a.T - t0);
    PagedBRow pb;
    pb.pt = pt; pb.n_pages = pa.n_pages; pb.slot = pa.slot; pb.wrap = pa.pt_wrap;
    k_attn_b_kv4_tile(PB, A, KV4, a, g, t0, nq, a.p0 + t0, (ushort) threadIdx.x, pb, pa.min_kpos);
}

// 16-query-token WHT-KV4 prefill attention (256 threads = 8 waves, halves K/V DRAM & KV4 dequant; bit-identical!)
extern "C" __global__ void __launch_bounds__(256, 1) k_attn_b_kv4_16(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7, void * __b8) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    const uchar * KV4 = (const uchar *) __b3;
    PagedBAttnArgs & pa = *(PagedBAttnArgs *) __b5;
    const uint * pt = (const uint *) __b8;
    const AttnBArgs & a = pa.a;
    const uint g = blockIdx.y, t0 = blockIdx.x * 16u, nq = min(16u, a.T - t0);
    PagedBRow pb;
    pb.pt = pt; pb.n_pages = pa.n_pages; pb.slot = pa.slot; pb.wrap = pa.pt_wrap;
    k_attn_b_kv4_tile_t<16, 256>(PB, A, KV4, a, g, t0, nq, a.p0 + t0, (ushort) threadIdx.x, pb, pa.min_kpos);
}

// Packed multi-sequence WHT-KV4 K/V prep (bit-exact against k_kvprep_kv4_b). Grid: (T, NKV, 1), block 128.
extern "C" __global__ void k_packed_kvprep_kv4_b(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
    void * __b5, void * __b6, void * __b7, void * __b8, void * __b9)
{
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    uchar * KV4 = (uchar *) __b3;
    float * CS = (float *) __b4;
    const PackedKvPrepArgs & pa = *(const PackedKvPrepArgs *) __b5;
    const KvPrepArgs & a = pa.a;
    const uint * ptab = (const uint *) __b8;
    const uint * META = (const uint *) __b9;

    __shared__ float red[4][8];
    __shared__ float wsh[HD];
    __shared__ float r4[4];
    const uint t = blockIdx.x, g = blockIdx.y;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31;

    const uint s = META[pa.tok_seg_off + t];
    const uint seq = META[pa.seg_seq_off + s];
    const uint st0 = META[pa.seg_t0_off + s];
    const uint sp0 = META[pa.seg_p0_off + s];
    const int lt = (int) (t - st0);
    const uint pos = sp0 + (t - st0);
    const uint cs_base = seq * pa.cs_stride + a.cs_off;
    const uint * pt = ptab + pa.pt_base + seq * pa.pt_stride;

    const float tau = a.is_full ? 1.0f + a.log_alpha * log(max(1.0f, float(pos + 1) / a.log_floor)) : 1.0f;
    const float * qclip = (const float *) (PB + a.qclip_w);
    float q[3];
    for (int h = 0; h < 3; h++) {
        const uint H = g * 3 + h, qi = t * (NH * HD) + H * HD + tid;
        q[h] = ((a.qhalf & 2) ? float(((const h16 *) (A + a.q_off))[qi]) : A[a.q_off + qi]) * qclip[H * HD + tid];
    }
    const uint c = g * HD + tid;
    float kv[2];
    const float scl = a.kdyn_off >= 0 ? (1.0f / 3.0f) : 0.4472135954999579f;
    for (int which = 0; which < 2; which++) {
        const uint xo = which == 0 ? a.k_off : a.v_off;
        const float * hh = CS + cs_base + (which * NKV * HD + c) * 3;
        const float * w = (const float *) (PB + (which == 0 ? a.kconv_w : a.vconv_w)) + c * 4;
        float x[4];
        for (int j = 0; j < 4; j++) {
            const int ltt = lt - 3 + j;
            x[j] = ltt >= 0 ? A[xo + (uint) ((int) t - 3 + j) * (NKV * HD) + c] : hh[3 + ltt];
        }
        float acc = w[0] * x[0] + w[1] * x[1] + w[2] * x[2] + w[3] * x[3];
        const int dyn = which == 0 ? a.kdyn_off : a.vdyn_off;
        if (dyn >= 0) {
            const float * tp = A + dyn + t * 32 + g * 4;
            acc += tp[0] * x[3] + tp[1] * x[2] + tp[2] * x[1] + tp[3] * x[0];
        }
        kv[which] = (x[3] + acc) * scl;
    }
    float r = 0;
    if (tid < 48) {
        const uint h = tid / 16, i = tid % 16, H = g * 3 + h;
        r = A[a.r_off + t * (NH * NREL) + H * NREL + i] * ((const float *) (PB + a.relclip_w))[H * NREL + i];
    }
    float rn = r * r;
    rn += simd_shuffle_xor(rn, 1); rn += simd_shuffle_xor(rn, 2); rn += simd_shuffle_xor(rn, 4); rn += simd_shuffle_xor(rn, 8);
    {
        const float s0 = simd_sum(q[0] * q[0]), s1 = simd_sum(q[1] * q[1]), s2 = simd_sum(q[2] * q[2]);
        const float s3 = simd_sum(kv[0] * kv[0]), s4 = simd_sum(kv[1] * kv[1]);
        if (lane == 0) { red[sg][0] = s0; red[sg][1] = s1; red[sg][2] = s2; red[sg][3] = s3; red[sg][4] = s4; }
    }
    threadgroup_barrier(0);
    float tot[5];
    for (int i = 0; i < 5; i++) tot[i] = red[0][i] + red[1][i] + red[2][i] + red[3][i];

    const float sign = kv4_rademacher_sign(pa.slot, g, tid);
    for (int h = 0; h < 3; h++) {
        const float f = clamp(QK_CLIP / (sqrt(tot[h]) + 1e-6f), 0.0f, 1.0f) * tau * 0.08838834764831845f;
        const float qr = kv4_wht128_tg(q[h] * f * sign, tid, sg, lane, wsh);
        if (a.qhalf & 1) ((h16 *) (A + a.qp_off))[t * (NH * HD) + (g * 3 + h) * HD + tid] = h16(qr);
        else A[a.qp_off + t * (NH * HD) + (g * 3 + h) * HD + tid] = qr;
    }
    if (tid < 48) A[a.rp_off + t * (NH * NREL) + (g * 3 + tid / 16) * NREL + tid % 16] = r * clamp(REL_CLIP / (sqrt(rn) + 1e-6f), 0.0f, 1.0f) * tau;

    const float kf = clamp(QK_CLIP / (sqrt(tot[3]) + 1e-6f), 0.0f, 1.0f), vf = rsqrt(tot[4] / HD + 1e-6f);
    const float kr = kv4_wht128_tg(kv[0] * kf * sign, tid, sg, lane, wsh);
    const float vr = kv4_wht128_tg(kv[1] * vf * sign, tid, sg, lane, wsh);
    const uint page = pos / KV_PAGE, off = pos % KV_PAGE;
    const uint pid = pt[pg_index(page, pa.pt_wrap)];
    uchar * kb = kv4_blk_ptr(KV4, pa.n_pages, pid, pa.slot, 0u, g);
    uchar * vb = kv4_blk_ptr(KV4, pa.n_pages, pid, pa.slot, 1u, g);
    kv4_pack_row(kr, (uint *) (kb + off * 64u), ((float *) (kb + KV4_BLK_WORDS_B)) + off, tid, sg, lane, r4);
    kv4_pack_row(vr, (uint *) (vb + off * 64u), ((float *) (vb + KV4_BLK_WORDS_B)) + off, tid, sg, lane, r4);
}

// Packed multi-sequence WHT-KV4 prefill attention (bit-exact against k_attn_b_kv4). Grid: (n_qtiles, NKV, 1), block 128.
extern "C" __global__ void k_attn_b_kv4_packed(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
    void * __b5, void * __b6, void * __b7, void * __b8, void * __b9)
{
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    const uchar * KV4 = (const uchar *) __b3;
    const PackedBAttnArgs & pa = *(const PackedBAttnArgs *) __b5;
    const uint * ptab = (const uint *) __b8;
    const uint * META = (const uint *) __b9;
    const uint * qt = META + pa.qtiles_off + blockIdx.x * 4;
    const uint seq = qt[0], t0 = qt[1], pfirst = qt[2], nq = qt[3];
    const uint min_kpos = (pa.a.window > 0 && pa.pad0 != 0) ? META[pa.pad0 + blockIdx.x] : 0;
    PagedBRow pb;
    pb.pt = ptab + pa.pt_base + seq * pa.pt_stride;
    pb.n_pages = pa.n_pages;
    pb.slot = pa.slot;
    pb.wrap = pa.pt_wrap;
    k_attn_b_kv4_tile(PB, A, KV4, pa.a, blockIdx.y, t0, nq, pfirst, (ushort) threadIdx.x, pb, min_kpos);
}

// 16-query-token packed WHT-KV4 prefill attention (256 threads = 8 waves, halves K/V DRAM & KV4 dequant; bit-identical!)
extern "C" __global__ void __launch_bounds__(256, 1) k_attn_b_kv4_packed16(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
    void * __b5, void * __b6, void * __b7, void * __b8, void * __b9)
{
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    const uchar * KV4 = (const uchar *) __b3;
    const PackedBAttnArgs & pa = *(const PackedBAttnArgs *) __b5;
    const uint * ptab = (const uint *) __b8;
    const uint * META = (const uint *) __b9;
    const uint * qt = META + pa.qtiles_off + blockIdx.x * 4;
    const uint seq = qt[0], t0 = qt[1], pfirst = qt[2], nq = qt[3];
    const uint min_kpos = (pa.a.window > 0 && pa.pad0 != 0) ? META[pa.pad0 + blockIdx.x] : 0;
    PagedBRow pb;
    pb.pt = ptab + pa.pt_base + seq * pa.pt_stride;
    pb.n_pages = pa.n_pages;
    pb.slot = pa.slot;
    pb.wrap = pa.pt_wrap;
    k_attn_b_kv4_tile_t<16, 256>(PB, A, KV4, pa.a, blockIdx.y, t0, nq, pfirst, (ushort) threadIdx.x, pb, min_kpos);
}

// ================================================================================================
// 3. Decode attention over WHT-KV4 pages (dense full-attention & sparse page-list variants).
//    Zero WHT in the inner key loop: Q is rotated once at entry, K dots and V sums run in rotated
//    space, and the final combined O/L is inverse-WHT'd once (in last_tg when pad==0, or in
//    k_attn_combine_kv4 when pad==1).
struct CombineKv4Args { CombineArgs c; uint slot, pad0, pad1, pad2; };
struct SparseAttnArgs { PagedAttnArgs pa; uint n_sel, pps, sel_off, pad0; };

__device__ __forceinline__ void k_attn_paged_kv4_core(
    const uchar * PB, float * A, uchar * KV4, const uint * ptab, const uint * sel_pages,
    float * CS, PagedAttnArgs & pa, uint n_sel, uint pps, uint sel_off, bool is_sparse,
    atomic_uint * CTR, v2u tgp, ushort tid, ushort sg, ushort lane)
{
    AttnArgs & a = pa.a;
    __shared__ v4f qs4[3][HD / 4];
    __shared__ float rs[3][NREL];
    __shared__ float kc[HD], vc[HD];
    __shared__ float red[4][8];
    __shared__ float wsh[HD];
    const uint sp = tgp.x, g = tgp.y;

    const uint j0 = is_sparse ? (sp * pps * KV_PAGE) : (sp * a.kps);
    const uint total_j = is_sparse ? (n_sel * KV_PAGE) : a.nkeys;
    const uint j1 = min(total_j, j0 + (is_sparse ? (pps * KV_PAGE) : a.kps));
    const bool owns = (j1 == total_j) && a.noown == 0;
    const float * qclip = (const float *) (PB + a.qclip_w);

    float q[3];
    for (int h = 0; h < 3; h++) { const uint H = g * 3 + h; q[h] = A[a.q_off + H * HD + tid] * qclip[H * HD + tid]; }
    float kx = 0, vx = 0;
    if (owns) {
        const uint c = g * HD + tid;
        const float scl = a.kdyn_off >= 0 ? (1.0f / 3.0f) : 0.4472135954999579f;
        for (int which = 0; which < 2; which++) {
            const uint ch = which * (NKV * HD) + c;
            const float * w = (const float *) (PB + (which == 0 ? a.kconv_w : a.vconv_w)) + c * 4;
            float * hh = CS + a.cs_off + ch * 3;
            const float x = A[(which == 0 ? a.k_off : a.v_off) + c], h0 = hh[0], h1 = hh[1], h2 = hh[2];
            float acc = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x;
            const int dyn = which == 0 ? a.kdyn_off : a.vdyn_off;
            if (dyn >= 0) { const float * t = A + dyn + g * 4; acc += t[0] * x + t[1] * h2 + t[2] * h1 + t[3] * h0; }
            hh[0] = h1; hh[1] = h2; hh[2] = x;
            if (which == 0) kx = (x + acc) * scl; else vx = (x + acc) * scl;
        }
    }
    float r = 0;
    if (tid < 48) {
        const uint h = tid / 16, i = tid % 16, H = g * 3 + h;
        r = A[a.r_off + H * NREL + i] * ((const float *) (PB + a.relclip_w))[H * NREL + i];
    }
    float rn = r * r;
    rn += simd_shuffle_xor(rn, 1); rn += simd_shuffle_xor(rn, 2); rn += simd_shuffle_xor(rn, 4); rn += simd_shuffle_xor(rn, 8);
    {
        const float s0 = simd_sum(q[0] * q[0]), s1 = simd_sum(q[1] * q[1]), s2 = simd_sum(q[2] * q[2]);
        const float s3 = simd_sum(kx * kx), s4 = simd_sum(vx * vx);
        if (lane == 0) { red[sg][0] = s0; red[sg][1] = s1; red[sg][2] = s2; red[sg][3] = s3; red[sg][4] = s4; }
    }
    threadgroup_barrier(0);
    float tot[5];
    for (int i = 0; i < 5; i++) tot[i] = red[0][i] + red[1][i] + red[2][i] + red[3][i];

    const uint rslot = (pa.pad > 0u) ? (pa.pad - 1u) : pa.slot;
    const float sign = kv4_rademacher_sign(rslot, g, tid);
    for (int h = 0; h < 3; h++) {
        const float f = clamp(QK_CLIP / (sqrt(tot[h]) + 1e-6f), 0.0f, 1.0f) * a.tau * 0.08838834764831845f;
        ((float *) qs4[h])[tid] = kv4_wht128_tg(q[h] * f * sign, tid, sg, lane, wsh);
    }
    if (tid < 48) rs[tid / 16][tid % 16] = r * clamp(REL_CLIP / (sqrt(rn) + 1e-6f), 0.0f, 1.0f) * a.tau;
    if (owns) {
        const float kf = clamp(QK_CLIP / (sqrt(tot[3]) + 1e-6f), 0.0f, 1.0f), vf = rsqrt(tot[4] / HD + 1e-6f);
        const float kr = kv4_wht128_tg(kx * kf * sign, tid, sg, lane, wsh);
        const float vr = kv4_wht128_tg(vx * vf * sign, tid, sg, lane, wsh);
        const uint page = a.pos / KV_PAGE, off = a.pos % KV_PAGE;
        const uint pid = ptab[pg_index(page, pa.pt_wrap)];
        uchar * kb = kv4_blk_ptr(KV4, pa.n_pages, pid, pa.slot, 0u, g);
        uchar * vb = kv4_blk_ptr(KV4, pa.n_pages, pid, pa.slot, 1u, g);
        __shared__ float r4[4];
        kc[tid] = kv4_pack_row(kr, (uint *) (kb + off * 64u), ((float *) (kb + KV4_BLK_WORDS_B)) + off, tid, sg, lane, r4);
        vc[tid] = kv4_pack_row(vr, (uint *) (vb + off * 64u), ((float *) (vb + KV4_BLK_WORDS_B)) + off, tid, sg, lane, r4);
    }
    float sink[3];
    for (int h = 0; h < 3; h++) sink[h] = A[a.sink_off + g * 3 + h];
    threadgroup_barrier(0);
    const float * relb = (const float *) (PB + a.relbias_w);

    const ushort kk = lane / 4, pp = lane % 4;
    float m[3] = {-INFINITY, -INFINITY, -INFINITY}, l[3] = {0, 0, 0};
    v4f o[3] = {0, 0, 0};
    v4f rl[3];
    for (int h = 0; h < 3; h++) rl[h] = *(const v4f *) (&rs[h][pp * 4]);

    for (uint jb = j0 + sg * 8; jb < j1; jb += 32) {
        const uint j = jb + kk;
        const uint jc = min(j, j1 - 1);
        const uint page = is_sparse ? sel_pages[sel_off + (jc / KV_PAGE)] : ((a.first_pos + jc) / KV_PAGE);
        const uint off = is_sparse ? (jc % KV_PAGE) : ((a.first_pos + jc) % KV_PAGE);
        const uint p = page * KV_PAGE + off;
        const bool valid = (j < j1) && (p <= a.pos);

        float acc[3] = {0, 0, 0};
        if (valid) {
            if (p == a.pos && owns) {
                for (int c = 0; c < 8; c++) {
                    const v4f kf = *(const v4f *) (&kc[pp * 32 + c * 4]);
                    for (int h = 0; h < 3; h++) acc[h] += dot(qs4[h][pp * 8 + c], kf);
                }
            } else {
                const uint pid = ptab[pg_index(page, pa.pt_wrap)];
                const uchar * kb = kv4_blk_cptr(KV4, pa.n_pages, pid, pa.slot, 0u, g);
                const float ksc = ((const float *) (kb + KV4_BLK_WORDS_B))[off];
                kv4_dot_k32((const uint *) (kb + off * 64u), ksc, pp, qs4, acc);
            }
            const uint d = a.pos - p;
            if (d < EXT) {
                const v4f bb = *(const v4f *) (relb + d * NREL + pp * 4);
                for (int h = 0; h < 3; h++) acc[h] += dot(rl[h], bb);
            }
            if (a.lastbias != 0.0f && p == a.pos) for (int h = 0; h < 3; h++) acc[h] += a.lastbias * 0.25f;
        }
        float pr[3], sc_[3];
        for (int h = 0; h < 3; h++) {
            float t = acc[h];
            t += simd_shuffle_xor(t, 1); t += simd_shuffle_xor(t, 2);
            t = valid ? t - sink[h] : -INFINITY;
            const float mx = max(m[h], simd_max(t));
            if (mx == -INFINITY) {
                sc_[h] = 0.0f;
                pr[h] = 0.0f;
            } else {
                sc_[h] = (m[h] == -INFINITY) ? 0.0f : exp(m[h] - mx);
                pr[h] = valid ? exp(t - mx) : 0.0f;
                l[h] = l[h] * sc_[h] + simd_sum(pr[h]) * 0.25f;
                m[h] = mx;
                o[h] *= sc_[h];
            }
        }
        for (ushort q = 0; q < 8; q++) {
            const uint jq = jb + q;
            if (jq >= j1) break;
            const uint pq_page = is_sparse ? sel_pages[sel_off + (jq / KV_PAGE)] : ((a.first_pos + jq) / KV_PAGE);
            const uint pq_off = is_sparse ? (jq % KV_PAGE) : ((a.first_pos + jq) % KV_PAGE);
            const uint pq = pq_page * KV_PAGE + pq_off;
            if (pq > a.pos) continue;
            v4f v;
            if (pq == a.pos && owns) {
                v = *(const v4f *) (&vc[lane * 4]);
            } else {
                const uint pid = ptab[pg_index(pq_page, pa.pt_wrap)];
                const uchar * vb = kv4_blk_cptr(KV4, pa.n_pages, pid, pa.slot, 1u, g);
                const float vsc = ((const float *) (vb + KV4_BLK_WORDS_B))[pq_off];
                v = kv4_load_v4((const uint *) (vb + pq_off * 64u), vsc, lane);
            }
            for (int h = 0; h < 3; h++) o[h] += simd_shuffle(pr[h], q * 4) * v;
        }
    }

    __shared__ float ms_[4][3], ls_[4][3];
    __shared__ v4f os_[4][3][32];
    if (lane == 0) for (int h = 0; h < 3; h++) { ms_[sg][h] = m[h]; ls_[sg][h] = l[h]; }
    for (int h = 0; h < 3; h++) os_[sg][h][lane] = o[h];
    threadgroup_barrier(0);
    for (int h = 0; h < 3; h++) {
        float M = -INFINITY;
        for (int s2 = 0; s2 < 4; s2++) M = max(M, ms_[s2][h]);
        float L = 0, O = 0;
        for (int s2 = 0; s2 < 4; s2++) {
            if (ms_[s2][h] != -INFINITY) {
                const float w = exp(ms_[s2][h] - M);
                L += w * ls_[s2][h];
                O += w * ((const float *) os_[s2][h])[tid];
            }
        }
        float * P = A + a.part_off + ((g * 3 + h) * a.nsplit + a.sp0 + sp) * (HD + 2);
        if (tid == 0) { P[0] = M; P[1] = L; }
        P[2 + tid] = O;
    }

    __shared__ uint flag;
    if (a.pad == 0 && last_tg(CTR + a.ctr + g, a.nsplit, tid, &flag)) {
        for (int h = 0; h < 3; h++) {
            const uint H = g * 3 + h;
            const float * P = A + a.part_off + H * a.nsplit * (HD + 2);
            float M = 0.0f;
            for (uint s2 = 0; s2 < a.nsplit; s2++) M = max(M, P[s2 * (HD + 2)]);
            float L = exp(-M), O = 0;
            for (uint s2 = 0; s2 < a.nsplit; s2++) {
                const float ms = P[s2 * (HD + 2)];
                if (ms != -INFINITY) {
                    const float w = exp(ms - M);
                    L += w * P[s2 * (HD + 2) + 1];
                    O += w * P[s2 * (HD + 2) + 2 + tid];
                }
            }
            const float unrot = kv4_wht128_tg(O / L, tid, sg, lane, wsh) * sign;
            const uint i = H * HD + tid;
            A[a.out_off + i] = unrot * sigm(A[a.gate_off + i]);
        }
    }
}

extern "C" __global__ void k_attn_paged_kv4_d(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7, void * __b8) {
    PagedAttnArgs & pa = *(PagedAttnArgs *) __b5;
    k_attn_paged_kv4_core((const uchar *) __b1, (float *) __b2, (uchar *) __b3, (const uint *) __b8, nullptr,
                          (float *) __b4, pa, 0u, 0u, 0u, false, (atomic_uint *) __b7,
                          mk_v2u(blockIdx.x, blockIdx.y), (ushort) threadIdx.x, (ushort) (threadIdx.x >> 5), (ushort) (threadIdx.x & 31));
}

extern "C" __global__ void k_attn_paged_kv4_sparse_d(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7, void * __b8, void * __b9) {
    SparseAttnArgs & sa = *(SparseAttnArgs *) __b5;
    k_attn_paged_kv4_core((const uchar *) __b1, (float *) __b2, (uchar *) __b3, (const uint *) __b8, (const uint *) __b9,
                          (float *) __b4, sa.pa, sa.n_sel, sa.pps, sa.sel_off, true, (atomic_uint *) __b7,
                          mk_v2u(blockIdx.x, blockIdx.y), (ushort) threadIdx.x, (ushort) (threadIdx.x >> 5), (ushort) (threadIdx.x & 31));
}

// Deferred split-K combine for KV4 (used when pad==1, e.g. --kv-disk tiered or sparse): grid = (NH, 1, 1), block = 128.
extern "C" __global__ void k_attn_combine_kv4(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    float * A = (float *) __b2;
    const CombineKv4Args & ca = *(const CombineKv4Args *) __b5;
    const CombineArgs & a = ca.c;
    const uint H = blockIdx.x, g = H / 3u;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31;
    __shared__ float wsh[HD];
    const float * P = A + a.part_off + H * a.nsplit * (HD + 2);
    float M = 0.0f;
    for (uint s = 0; s < a.nsplit; s++) M = max(M, P[s * (HD + 2)]);
    float L = exp(-M), O = 0.0f;
    for (uint s = 0; s < a.nsplit; s++) {
        const float ms = P[s * (HD + 2)];
        if (ms != -INFINITY) {
            const float w = exp(ms - M);
            L += w * P[s * (HD + 2) + 1];
            O += w * P[s * (HD + 2) + 2 + tid];
        }
    }
    const float unrot = kv4_wht128_tg(O / L, tid, sg, lane, wsh) * kv4_rademacher_sign(ca.slot, g, tid);
    const uint i = H * HD + tid;
    A[a.out_off + i] = unrot * sigm(A[a.gate_off + i]);
}

// ================================================================================================
// 4. Sparse paged decode attention for fp16 and --kv8 full-attention pools (resident & --kv-disk):
//    Same split-K / softmax / load math as k_attn_paged_d, iterating over selected logical pages
//    sel_pages[sel_off .. sel_off + n_sel).
extern "C" __global__ void k_attn_paged_sparse_d(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7, void * __b8, void * __b9) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    kv_t * KV = (kv_t *) __b3;
    float * CS = (float *) __b4;
    SparseAttnArgs & sa = *(SparseAttnArgs *) __b5;
    atomic_uint * CTR = (atomic_uint *) __b7;
    const uint * ptab = (const uint *) __b8;
    const uint * sel_pages = (const uint *) __b9;
    PagedAttnArgs & pa = sa.pa;
    AttnArgs & a = pa.a;

    __shared__ v4f qs4[3][HD / 4];
    __shared__ float rs[3][NREL];
    __shared__ float kc[HD], vc[HD];
    __shared__ float red[4][8];
    const uint sp = blockIdx.x, g = blockIdx.y;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31;
    const uint total_j = sa.n_sel * KV_PAGE;
    const uint j0 = sp * sa.pps * KV_PAGE, j1 = min(total_j, j0 + sa.pps * KV_PAGE);
    const bool owns = (j1 == total_j) && a.noown == 0;
    const float * qclip = (const float *) (PB + a.qclip_w);

    float q[3];
    for (int h = 0; h < 3; h++) { const uint H = g * 3 + h; q[h] = A[a.q_off + H * HD + tid] * qclip[H * HD + tid]; }
    float kx = 0, vx = 0;
    if (owns) {
        const uint c = g * HD + tid;
        const float scl = a.kdyn_off >= 0 ? (1.0f / 3.0f) : 0.4472135954999579f;
        for (int which = 0; which < 2; which++) {
            const uint ch = which * (NKV * HD) + c;
            const float * w = (const float *) (PB + (which == 0 ? a.kconv_w : a.vconv_w)) + c * 4;
            float * hh = CS + a.cs_off + ch * 3;
            const float x = A[(which == 0 ? a.k_off : a.v_off) + c], h0 = hh[0], h1 = hh[1], h2 = hh[2];
            float acc = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x;
            const int dyn = which == 0 ? a.kdyn_off : a.vdyn_off;
            if (dyn >= 0) { const float * t = A + dyn + g * 4; acc += t[0] * x + t[1] * h2 + t[2] * h1 + t[3] * h0; }
            hh[0] = h1; hh[1] = h2; hh[2] = x;
            if (which == 0) kx = (x + acc) * scl; else vx = (x + acc) * scl;
        }
    }
    float r = 0;
    if (tid < 48) {
        const uint h = tid / 16, i = tid % 16, H = g * 3 + h;
        r = A[a.r_off + H * NREL + i] * ((const float *) (PB + a.relclip_w))[H * NREL + i];
    }
    float rn = r * r;
    rn += simd_shuffle_xor(rn, 1); rn += simd_shuffle_xor(rn, 2); rn += simd_shuffle_xor(rn, 4); rn += simd_shuffle_xor(rn, 8);
    {
        const float s0 = simd_sum(q[0] * q[0]), s1 = simd_sum(q[1] * q[1]), s2 = simd_sum(q[2] * q[2]);
        const float s3 = simd_sum(kx * kx), s4 = simd_sum(vx * vx);
        const float s5 = simd_max(fabs(kx)), s6 = simd_max(fabs(vx));
        if (lane == 0) { red[sg][0] = s0; red[sg][1] = s1; red[sg][2] = s2; red[sg][3] = s3; red[sg][4] = s4; red[sg][5] = s5; red[sg][6] = s6; }
    }
    threadgroup_barrier(0);
    float tot[5];
    for (int i = 0; i < 5; i++) tot[i] = red[0][i] + red[1][i] + red[2][i] + red[3][i];
    for (int h = 0; h < 3; h++) {
        const float f = clamp(QK_CLIP / (sqrt(tot[h]) + 1e-6f), 0.0f, 1.0f) * a.tau * 0.08838834764831845f;
        ((float *) qs4[h])[tid] = q[h] * f;
    }
    if (tid < 48) rs[tid / 16][tid % 16] = r * clamp(REL_CLIP / (sqrt(rn) + 1e-6f), 0.0f, 1.0f) * a.tau;
    if (owns) {
        const float kf = clamp(QK_CLIP / (sqrt(tot[3]) + 1e-6f), 0.0f, 1.0f), vf = rsqrt(tot[4] / HD + 1e-6f);
        const float k = kx * kf, v = vx * vf;
        const ulong kb = pg_row(pa, ptab, 0, g, a.pos);
        const ulong vb = pg_row(pa, ptab, 1, g, a.pos);
#ifdef KV8
        const uint ck = kv_code(max(max(red[0][5], red[1][5]), max(red[2][5], red[3][5])) * kf);
        const uint cv = kv_code(max(max(red[0][6], red[1][6]), max(red[2][6], red[3][6])) * vf);
        const float sk = kv_scale(ck), sv = kv_scale(cv);
        const float qk = kv_quant(k, sk, ck, tid), qv = kv_quant(v, sv, cv, tid);
        kc[tid] = qk * sk; vc[tid] = qv * sv;
        KV[kb + tid] = (kv_t) (int) qk;
        KV[vb + tid] = (kv_t) (int) qv;
#else
        kc[tid] = k; vc[tid] = v;
        KV[kb + tid] = (h16) ((double) kx * (double) kf);
        KV[vb + tid] = (h16) ((double) vx * (double) vf);
#endif
    }
    float sink[3];
    for (int h = 0; h < 3; h++) sink[h] = A[a.sink_off + g * 3 + h];
    threadgroup_barrier(0);
    const float * relb = (const float *) (PB + a.relbias_w);

    const ushort kk = lane / 4, pp = lane % 4;
    float m[3] = {-INFINITY, -INFINITY, -INFINITY}, l[3] = {0, 0, 0};
    v4f o[3] = {0, 0, 0};
    v4f rl[3];
    for (int h = 0; h < 3; h++) rl[h] = *(const v4f *) (&rs[h][pp * 4]);

    for (uint jb = j0 + sg * 8; jb < j1; jb += 32) {
        const uint j = jb + kk;
        const uint jc = min(j, j1 - 1);
        const uint page = sel_pages[sa.sel_off + (jc / KV_PAGE)];
        const uint off = jc % KV_PAGE;
        const uint p = page * KV_PAGE + off;
        const bool valid = (j < j1) && (p <= a.pos);

        float acc[3] = {0, 0, 0};
        if (valid) {
            if (p == a.pos && owns) {
                for (int c = 0; c < 8; c++) {
                    const v4f kf = *(const v4f *) (&kc[pp * 32 + c * 4]);
                    for (int h = 0; h < 3; h++) acc[h] += dot(qs4[h][pp * 8 + c], kf);
                }
            } else {
                const uint pid = ptab[pg_index(page, pa.pt_wrap)];
                const ulong kbase = (((ulong) pa.slot * pa.n_pages + pid) * 2 * NKV + g) * (ulong) (KV_PAGE * HD) + (ulong) off * HD;
#ifdef KV8
                const kv_t * krow = KV + kbase;
                const p_c4 * kr = (const p_c4 *) (krow + pp * 32);
                for (int c = 0; c < 8; c++) {
                    const v4f kf = mk_v4f(mk_v4c(kr[c]));
                    for (int h = 0; h < 3; h++) acc[h] += dot(qs4[h][pp * 8 + c], kf);
                }
                const float ks = kv_vscale(krow);
                for (int h = 0; h < 3; h++) acc[h] *= ks;
#else
                const v4h * kr = (const v4h *) (KV + kbase + pp * 32);
                for (int c = 0; c < 8; c++) {
                    const v4f kf = mk_v4f(kr[c]);
                    for (int h = 0; h < 3; h++) acc[h] += dot(qs4[h][pp * 8 + c], kf);
                }
#endif
            }
            const uint d = a.pos - p;
            if (d < EXT) {
                const v4f bb = *(const v4f *) (relb + d * NREL + pp * 4);
                for (int h = 0; h < 3; h++) acc[h] += dot(rl[h], bb);
            }
            if (a.lastbias != 0.0f && p == a.pos) for (int h = 0; h < 3; h++) acc[h] += a.lastbias * 0.25f;
        }
        float pr[3], sc_[3];
        for (int h = 0; h < 3; h++) {
            float t = acc[h];
            t += simd_shuffle_xor(t, 1); t += simd_shuffle_xor(t, 2);
            t = valid ? t - sink[h] : -INFINITY;
            const float mx = max(m[h], simd_max(t));
            if (mx == -INFINITY) {
                sc_[h] = 0.0f;
                pr[h] = 0.0f;
            } else {
                sc_[h] = (m[h] == -INFINITY) ? 0.0f : exp(m[h] - mx);
                pr[h] = valid ? exp(t - mx) : 0.0f;
                l[h] = l[h] * sc_[h] + simd_sum(pr[h]) * 0.25f;
                m[h] = mx;
                o[h] *= sc_[h];
            }
        }
#ifdef KV8
        {
            float vsc = 1.0f;
            if (valid && !(p == a.pos && owns)) {
                const uint pid = ptab[pg_index(page, pa.pt_wrap)];
                const ulong vbase = (((ulong) pa.slot * pa.n_pages + pid) * 2 * NKV + NKV + g) * (ulong) (KV_PAGE * HD) + (ulong) off * HD;
                vsc = kv_vscale(KV + vbase);
            }
            for (int h = 0; h < 3; h++) pr[h] *= vsc;
        }
#endif
        for (ushort q = 0; q < 8; q++) {
            const uint jq = jb + q;
            if (jq >= j1) break;
            const uint pq_page = sel_pages[sa.sel_off + (jq / KV_PAGE)];
            const uint pq_off = jq % KV_PAGE;
            const uint pq = pq_page * KV_PAGE + pq_off;
            if (pq > a.pos) continue;
            v4f v;
            if (pq == a.pos && owns) {
                v = *(const v4f *) (&vc[lane * 4]);
            } else {
                const uint pid = ptab[pg_index(pq_page, pa.pt_wrap)];
                const ulong vr = (((ulong) pa.slot * pa.n_pages + pid) * 2 * NKV + NKV + g) * (ulong) (KV_PAGE * HD) + (ulong) pq_off * HD + lane * 4;
#ifdef KV8
                v = mk_v4f(mk_v4c(*(const p_c4 *) (KV + vr)));
#else
                v = mk_v4f(*(const v4h *) (KV + vr));
#endif
            }
            for (int h = 0; h < 3; h++) o[h] += simd_shuffle(pr[h], q * 4) * v;
        }
    }

    __shared__ float ms_[4][3], ls_[4][3];
    __shared__ v4f os_[4][3][32];
    if (lane == 0) for (int h = 0; h < 3; h++) { ms_[sg][h] = m[h]; ls_[sg][h] = l[h]; }
    for (int h = 0; h < 3; h++) os_[sg][h][lane] = o[h];
    threadgroup_barrier(0);
    for (int h = 0; h < 3; h++) {
        float M = -INFINITY;
        for (int s2 = 0; s2 < 4; s2++) M = max(M, ms_[s2][h]);
        float L = 0, O = 0;
        for (int s2 = 0; s2 < 4; s2++) {
            if (ms_[s2][h] != -INFINITY) {
                const float w = exp(ms_[s2][h] - M);
                L += w * ls_[s2][h];
                O += w * ((const float *) os_[s2][h])[tid];
            }
        }
        float * P = A + a.part_off + ((g * 3 + h) * a.nsplit + a.sp0 + sp) * (HD + 2);
        if (tid == 0) { P[0] = M; P[1] = L; }
        P[2 + tid] = O;
    }

    __shared__ uint flag;
    if (a.pad == 0 && last_tg(CTR + a.ctr + g, a.nsplit, tid, &flag)) {
        for (int h = 0; h < 3; h++) {
            const uint H = g * 3 + h;
            const float * P = A + a.part_off + H * a.nsplit * (HD + 2);
            float M = 0.0f;
            for (uint s2 = 0; s2 < a.nsplit; s2++) M = max(M, P[s2 * (HD + 2)]);
            float L = exp(-M), O = 0;
            for (uint s2 = 0; s2 < a.nsplit; s2++) {
                const float ms = P[s2 * (HD + 2)];
                if (ms != -INFINITY) {
                    const float w = exp(ms - M);
                    L += w * P[s2 * (HD + 2) + 1];
                    O += w * P[s2 * (HD + 2) + 2 + tid];
                }
            }
            const uint i = H * HD + tid;
            A[a.out_off + i] = O / L * sigm(A[a.gate_off + i]);
        }
    }
}

// ================================================================================================
// 5. Quest per-page summaries (264 B per (slot, page, g)) & GPU candidate page scorer.
//    Stored min/max bounds are conservative (floor for min, ceil for max) so Quest score is a
//    guaranteed upper bound on every token dot product inside the page.
struct PageQuestSum {
    signed char kmin[128];
    signed char kmax[128];
    float sc_min;
    float sc_max;
};

struct QuestSumArgs { uint n_pages, max_pages, slot, pt_wrap, page0, n_todo, n_pos, is_kv4; };
struct QuestScoreArgs { uint slot, max_pages, cand_start, n_cand, q_off, qclip_w, is_kv4, pad; float tau; uint pad1[3]; };

// Build Quest summaries for logical pages [page0, page0 + n_todo) of one full-attention slot.
// Slot 3 = KV pool (fp16/kv8 or kv4), slot 8 = ptab, slot 9 = PageQuestSum[n_full][max_pages][NKV].
// Grid = (n_todo, NKV, 1), block = 128.
extern "C" __global__ void k_summarize_full_pages(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7, void * __b8, void * __b9) {
    const QuestSumArgs & a = *(const QuestSumArgs *) __b5;
    const uint * ptab = (const uint *) __b8;
    PageQuestSum * SUM = (PageQuestSum *) __b9;
    const uint idx = blockIdx.x, g = blockIdx.y;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31;
    if (idx >= a.n_todo) return;
    const uint page = a.page0 + idx;
    const uint p0 = page * KV_PAGE;
    const uint cnt = (a.n_pos > p0) ? min((uint) KV_PAGE, a.n_pos - p0) : 0u;
    const uint pid = ptab[pg_index(page, a.pt_wrap)];

    float kmin = 1e30f, kmax = -1e30f;
    if (a.is_kv4) {
        const uchar * kb = kv4_blk_cptr((const uchar *) __b3, a.n_pages, pid, a.slot, 0u, g);
        const float * scs = (const float *) (kb + KV4_BLK_WORDS_B);
        for (uint off = 0; off < cnt; off++) {
            const float sc = scs[off];
            const uint w = ((const uint *) (kb + off * 64u))[tid >> 3];
            const int q = int((w >> ((tid & 7u) * 4u)) & 0xFu);
            const float val = (sc == 0.0f) ? 0.0f : (float(q) - 7.5f) * sc;
            kmin = fminf(kmin, val);
            kmax = fmaxf(kmax, val);
        }
    } else {
        const kv_t * KV = (const kv_t *) __b3;
        const ulong base = (((ulong) a.slot * a.n_pages + pid) * 2 * NKV + g) * (ulong) (KV_PAGE * HD);
        for (uint off = 0; off < cnt; off++) {
            const kv_t * row = KV + base + (ulong) off * HD;
#ifdef KV8
            const float val = float((int) row[tid]) * kv_vscale(row);
#else
            const float val = float(row[tid]);
#endif
            kmin = fminf(kmin, val);
            kmax = fmaxf(kmax, val);
        }
    }
    if (cnt == 0u) { kmin = 0.0f; kmax = 0.0f; }

    __shared__ float rmin[4], rmax[4];
    const float amin = simd_max(fabsf(kmin)), amax = simd_max(fabsf(kmax));
    if (lane == 0) { rmin[sg] = amin; rmax[sg] = amax; }
    threadgroup_barrier(0);
    const float sc_min = fmaxf(fmaxf(fmaxf(rmin[0], rmin[1]), fmaxf(rmin[2], rmin[3])) / 127.0f, 1e-7f);
    const float sc_max = fmaxf(fmaxf(fmaxf(rmax[0], rmax[1]), fmaxf(rmax[2], rmax[3])) / 127.0f, 1e-7f);

    PageQuestSum * dst = SUM + ((ulong) a.slot * (ulong) a.max_pages + (ulong) page) * NKV + g;
    dst->kmin[tid] = (signed char) clamp((int) floorf(kmin / sc_min), -127, 127);
    dst->kmax[tid] = (signed char) clamp((int) ceilf(kmax / sc_max), -127, 127);
    if (tid == 0) {
        dst->sc_min = sc_min;
        dst->sc_max = sc_max;
    }
}

// Score candidate pages [cand_start, cand_start + n_cand) using Quest upper bounds.
// Slot 1 = PB, 2 = A, 5 = QuestScoreArgs, 8 = SUM, 9 = SCORES[n_cand * NKV] (float).
// Grid = (n_cand, NKV, 1), block = 128.
extern "C" __global__ void k_score_pages_quest(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7, void * __b8, void * __b9) {
    const uchar * PB = (const uchar *) __b1;
    const float * A = (const float *) __b2;
    const QuestScoreArgs & a = *(const QuestScoreArgs *) __b5;
    const PageQuestSum * SUM = (const PageQuestSum *) __b8;
    float * SCORES = (float *) __b9;
    const uint ci = blockIdx.x, g = blockIdx.y;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31;
    if (ci >= a.n_cand) return;

    __shared__ float red[4][3];
    __shared__ float wsh[HD];
    const float * qclip = (const float *) (PB + a.qclip_w);
    float q[3];
    for (int h = 0; h < 3; h++) {
        const uint H = g * 3 + h;
        q[h] = A[a.q_off + H * HD + tid] * qclip[H * HD + tid];
    }
    for (int h = 0; h < 3; h++) {
        const float s = simd_sum(q[h] * q[h]);
        if (lane == 0) red[sg][h] = s;
    }
    threadgroup_barrier(0);
    const float sign = a.is_kv4 ? kv4_rademacher_sign(a.slot, g, tid) : 1.0f;
    for (int h = 0; h < 3; h++) {
        const float tot = red[0][h] + red[1][h] + red[2][h] + red[3][h];
        const float f = clamp(QK_CLIP / (sqrt(tot) + 1e-6f), 0.0f, 1.0f) * a.tau * 0.08838834764831845f;
        q[h] *= f;
        if (a.is_kv4) q[h] = kv4_wht128_tg(q[h] * sign, tid, sg, lane, wsh);
    }
    // Wait for all waves to finish reading red[][] before reusing it for page-score reduction
    // (kv4_wht128_tg has internal barriers, but the fp16/--kv8 path has none).
    threadgroup_barrier(0);

    const uint page = a.cand_start + ci;
    const PageQuestSum * s = SUM + ((ulong) a.slot * (ulong) a.max_pages + (ulong) page) * NKV + g;
    const float kmin = float((int) s->kmin[tid]) * s->sc_min;
    const float kmax = float((int) s->kmax[tid]) * s->sc_max;
    for (int h = 0; h < 3; h++) {
        const float term = fmaxf(q[h] * kmin, q[h] * kmax);
        const float sum_w = simd_sum(term);
        if (lane == 0) red[sg][h] = sum_w;
    }
    threadgroup_barrier(0);
    if (tid == 0) {
        const float s0 = red[0][0] + red[1][0] + red[2][0] + red[3][0];
        const float s1 = red[0][1] + red[1][1] + red[2][1] + red[3][1];
        const float s2 = red[0][2] + red[1][2] + red[2][2] + red[3][2];
        SCORES[ci * NKV + g] = fmaxf(fmaxf(s0, s1), s2);
    }
}

struct QuestSelectArgs {
    uint total_pages, sink_pages, cand_start, n_cand, top_k, sel_off, pad0, pad1;
};

// Zero-sync GPU top-K page selector after `k_score_pages_quest` (bit-identical tie-breaking to CPU
// `sparse::select_pages`, sorted ascending output). Supports `n_cand <= 4096` (up to 128K ctx).
// Slot 5 = QuestSelectArgs, Slot 8 = SCORES[n_cand * NKV], Slot 9 = SEL (u32 array).
// Grid = (1, 1, 1), block = 256.
extern "C" __global__ void k_select_sparse_pages_gpu(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                                     void * __b6, void * __b7, void * __b8, void * __b9) {
    const QuestSelectArgs & a = *(const QuestSelectArgs *) __b5;
    const float * SCORES = (const float *) __b8;
    uint * SEL = (uint *) __b9 + a.sel_off;
    const uint tid = threadIdx.x;
    const uint sg = tid >> 5, lane = tid & 31u;

    __shared__ float sc[4096];
    __shared__ uchar picked[4096];
    __shared__ float wv[8];
    __shared__ uint wi[8];

    const uint nc = min(a.n_cand, 4096u);
    for (uint ci = tid; ci < nc; ci += 256u) {
        float mx = -INFINITY;
        const float * row = SCORES + (ulong) ci * NKV;
        #pragma unroll
        for (uint g = 0u; g < NKV; g++) mx = fmaxf(mx, row[g]);
        sc[ci] = mx;
        picked[ci] = 0u;
    }
    threadgroup_barrier(0);

    const uint k_pick = min(a.top_k, nc);
    for (uint k = 0u; k < k_pick; k++) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint ci = tid; ci < nc; ci += 256u) {
            const float v = sc[ci];
            if (v > bv || (v == bv && ci < bi)) {
                bv = v;
                bi = ci;
            }
        }
        // Wave-32 argmax reduction (lowest index wins ties)
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const uint oi = (uint) simd_shuffle_xor((int) bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            wv[sg] = bv;
            wi[sg] = bi;
        }
        threadgroup_barrier(0);
        if (tid == 0u) {
            float gv = wv[0];
            uint gi = wi[0];
            #pragma unroll
            for (uint w = 1u; w < 8u; w++) {
                if (wv[w] > gv || (wv[w] == gv && wi[w] < gi)) {
                    gv = wv[w];
                    gi = wi[w];
                }
            }
            if (gi < nc) {
                picked[gi] = 1u;
                sc[gi] = -INFINITY;
            }
        }
        threadgroup_barrier(0);
    }

    if (tid == 0u) {
        uint out = 0u;
        for (uint p = 0u; p < a.sink_pages; p++) SEL[out++] = p;
        for (uint ci = 0u; ci < nc; ci++) {
            if (picked[ci]) SEL[out++] = a.cand_start + ci;
        }
        for (uint p = a.cand_start + nc; p < a.total_pages; p++) SEL[out++] = p;
    }
}

// ================================================================================================
// 6. KV4 raw page copy (COW / prefix sharing), row relocation (SCR), and --loop-cd prefill backup.
extern "C" __global__ void k_kv4_page_copy(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    uchar * P = (uchar *) __b3;
    const PageCopyArgs & a = *(const PageCopyArgs *) __b5;
    const uint slot = blockIdx.x, wg = blockIdx.y;
    const ulong sidx = ((ulong) slot * a.n_pages + a.src) * (2u * NKV) + wg;
    const ulong didx = ((ulong) slot * a.n_pages + a.dst) * (2u * NKV) + wg;
    const uint * src = (const uint *) (P + sidx * KV4_BLK_BYTES);
    uint * dst = (uint *) (P + didx * KV4_BLK_BYTES);
    for (uint i = threadIdx.x; i < KV4_BLK_BYTES / 4u; i += blockDim.x) dst[i] = src[i];
}

extern "C" __global__ void k_kv4_reloc_rows(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                            void * __b6, void * __b7, void * __b8, void * __b9) {
    uchar * P = (uchar *) __b3;
    const PageRelocArgs & a = *(const PageRelocArgs *) __b5;
    const uint * src_pt = (const uint *) __b8;
    const uint * dst_pt = (const uint *) __b9;
    const uint i = blockIdx.x, g = blockIdx.y, slot = blockIdx.z, tid = threadIdx.x;
    if (i >= a.n || slot >= a.n_slots || tid >= KV4_ROW_WORDS) return;
    const uint sp = a.src_pos0 + i, dp = a.dst_pos0 + i;
    const uint spid = src_pt[pg_index(sp / KV_PAGE, a.src_wrap)], soff = sp % KV_PAGE;
    const uint dpid = dst_pt[pg_index(dp / KV_PAGE, a.dst_wrap)], doff = dp % KV_PAGE;
    #pragma unroll
    for (uint which = 0; which < 2; which++) {
        const uchar * sb = kv4_blk_cptr(P, a.n_pages, spid, slot, which, g);
        uchar * db = kv4_blk_ptr(P, a.n_pages, dpid, slot, which, g);
        ((uint *) (db + doff * 64u))[tid] = ((const uint *) (sb + soff * 64u))[tid];
        if (tid == 0) ((float *) (db + KV4_BLK_WORDS_B))[doff] = ((const float *) (sb + KV4_BLK_WORDS_B))[soff];
    }
}

// --loop-cd prefill backup for a KV4 full-attention tail slot: 68 bytes per (group, K|V).
// dst[e] is a byte offset into BAK; each entry holds NKV * 68 B.
extern "C" __global__ void k_loopcd_kv4_paged(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                              void * __b6, void * __b7, void * __b8, void * __b9) {
    const KvBakPagedArgs & a = *(const KvBakPagedArgs *) __b5;
    uchar * KV4 = (uchar *) __b3;
    uchar * BAK = (uchar *) __b8;
    const uint * pt = (const uint *) __b9;
    const uint e = blockIdx.y, g = blockIdx.x, tid = threadIdx.x;
    if (e >= a.n || tid >= 17u) return;
    const uint which = e & 1u, s = a.slot[e];
    const uint page = a.pos / KV_PAGE, off = a.pos % KV_PAGE;
    const uint pid = pt[pg_index(page, a.pt_wrap)];
    uchar * blk = kv4_blk_ptr(KV4, a.n_pages, pid, s, which, g);
    uint * b = (uint *) (BAK + (ulong) a.dst[e] + (ulong) g * 68u);
    if (tid < 16u) {
        uint * p = ((uint *) (blk + off * 64u)) + tid;
        if (a.dir) *p = b[tid]; else b[tid] = *p;
    } else {
        float * p = ((float *) (blk + KV4_BLK_WORDS_B)) + off;
        float * bf = (float *) (b + 16u);
        if (a.dir) *p = *bf; else *bf = *p;
    }
}

#endif
