// Hybrid WHT-KV4 (full-attention slots) + Quest per-page summaries + paged sparse decode attention.
//
// In hybrid mode (`--kv4`), the 40 SWA slots stay 8-bit (`--kv8`), while the 8 full-attention slots
// store 128-dim K and V rows orthogonally rotated by `Q_{slot,g} = H_128 * D_{slot,g}` and quantised
// to a 16-level symmetric Gaussian Lloyd-Max 4-bit codebook (`KV4_LUT[q] * sc`) with least-squares
// optimal fp32 scale `sc = dot(y, c) / dot(c, c)`:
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

// Exact 16-level symmetric Lloyd-Max codebook for N(0, 1) (MSE = 0.009501, SQNR = 20.22 dB).
// Matches `src/kv4.rs::KV4_LUT` bit-for-bit. Fits in one 64-byte constant cache line on gfx1030.
#define KV4_LUT_VALUES { \
    -2.73258948f, -2.06901712f, -1.61804628f, -1.25623110f, \
    -0.94234037f, -0.65675905f, -0.38804826f, -0.12839502f, \
     0.12839502f,  0.38804826f,  0.65675905f,  0.94234037f, \
     1.25623110f,  1.61804628f,  2.06901712f,  2.73258948f  \
}
__device__ __constant__ float KV4_LUT[16] = KV4_LUT_VALUES;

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

// Quantize & pack one rotated 128-dim vector (1 dim/thread) into 16 uint32 + fp32 scale using
// the 16-level Gaussian Lloyd-Max codebook and least-squares optimal scale `sc = dot(y, c) / dot(c, c)`.
// Returns the dequantized rotated value so decode's `owns` path matches stored bytes exactly.
__device__ __forceinline__ float kv4_pack_row(float val, uint * dst_words, float * dst_scale,
                                              ushort tid, ushort sg, ushort lane, float * red4) {
    const float s2_w = simd_sum(val * val);
    if (lane == 0) red4[sg] = s2_w;
    threadgroup_barrier(0);
    const float s2 = red4[0] + red4[1] + red4[2] + red4[3];
    threadgroup_barrier(0);
    if (!(s2 > 0.0f)) {
        if ((tid & 7u) == 0u) dst_words[tid >> 3] = 0x88888888u;
        if (tid == 0) *dst_scale = 0.0f;
        return 0.0f;
    }
    const float rms = fmaxf(sqrtf(s2 * (1.0f / 128.0f)), 1e-7f);
    const float z = val / rms;
    const float az = fabsf(z);
    // Branchless 7-threshold optimal Gaussian decision boundaries (midpoints of positive KV4_LUT).
    const uint mag = (uint) (az >= 0.25822164f)
                   + (uint) (az >= 0.52240365f)
                   + (uint) (az >= 0.79954971f)
                   + (uint) (az >= 1.09928573f)
                   + (uint) (az >= 1.43713869f)
                   + (uint) (az >= 1.84353170f)
                   + (uint) (az >= 2.40080330f);
    const uint q = (z >= 0.0f) ? (8u + mag) : (7u - mag);
    const float c = KV4_LUT[q];

    // Exact least-squares optimal scale: minimizes ||val - sc * c||_2^2 and removes norm shrinkage.
    const float yc_w = simd_sum(val * c);
    if (lane == 0) red4[sg] = yc_w;
    threadgroup_barrier(0);
    const float yc = red4[0] + red4[1] + red4[2] + red4[3];
    threadgroup_barrier(0);

    const float cc_w = simd_sum(c * c);
    if (lane == 0) red4[sg] = cc_w;
    threadgroup_barrier(0);
    const float cc = red4[0] + red4[1] + red4[2] + red4[3];
    threadgroup_barrier(0);

    const float sc = (cc > 0.0f) ? fmaxf(yc / cc, 0.0f) : rms;
    uint w = q << ((tid & 7u) * 4u);
    w |= (uint) simd_shuffle_xor((int) w, 1);
    w |= (uint) simd_shuffle_xor((int) w, 2);
    w |= (uint) simd_shuffle_xor((int) w, 4);
    if ((tid & 7u) == 0u) dst_words[tid >> 3] = w;
    if (tid == 0) *dst_scale = sc;
    return c * sc;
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
        const v4f k0 = mk_v4f(KV4_LUT[u & 0xFu], KV4_LUT[(u >> 4) & 0xFu],
                              KV4_LUT[(u >> 8) & 0xFu], KV4_LUT[(u >> 12) & 0xFu]);
        const v4f k1 = mk_v4f(KV4_LUT[(u >> 16) & 0xFu], KV4_LUT[(u >> 20) & 0xFu],
                              KV4_LUT[(u >> 24) & 0xFu], KV4_LUT[(u >> 28) & 0xFu]);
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
    return mk_v4f(KV4_LUT[u & 0xFu], KV4_LUT[(u >> 4) & 0xFu],
                  KV4_LUT[(u >> 8) & 0xFu], KV4_LUT[(u >> 12) & 0xFu]) * sc;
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
        __shared__ float r4[4];
        if ((pa.flags & 2u) != 0u) {
            // INK_LOOP_KV reader pass: write 68-byte WHT-KV4 rows (16 uint words + fp32 scale) into
            // the activation arena scratch (bound at slot 3) instead of the owner's pages.
            const uint idx = (uint) ((int) pos - a.kpos0);
            uchar * kb = KV4 + (ulong) a.k_base * sizeof(kv_t) + (ulong) (g * a.cap + idx) * 68u;
            uchar * vb = KV4 + (ulong) a.v_base * sizeof(kv_t) + (ulong) (g * a.cap + idx) * 68u;
            kv4_pack_row(kr, (uint *) kb, (float *) (kb + 64u), tid, sg, lane, r4);
            kv4_pack_row(vr, (uint *) vb, (float *) (vb + 64u), tid, sg, lane, r4);
        } else {
            const uint page = pos / KV_PAGE, off = pos % KV_PAGE;
            const uint pid = pt[pg_index(page, pa.pt_wrap)];
            uchar * kb = kv4_blk_ptr(KV4, pa.n_pages, pid, pa.slot, 0u, g);
            uchar * vb = kv4_blk_ptr(KV4, pa.n_pages, pid, pa.slot, 1u, g);
            kv4_pack_row(kr, (uint *) (kb + off * 64u), ((float *) (kb + KV4_BLK_WORDS_B)) + off, tid, sg, lane, r4);
            kv4_pack_row(vr, (uint *) (vb + off * 64u), ((float *) (vb + KV4_BLK_WORDS_B)) + off, tid, sg, lane, r4);
        }
    }
}

// ================================================================================================
// 2. Prefill full-attention over WHT-KV4 pages: the row policy of the one prefill tile
//    (src/hip_attn.hip k_attn_b_tile_t). Rotated Q is already in A[qp_off], K/V stay rotated through
//    fdot2 + softmax + V accumulate, and only the <= 48 final output rows are inverse-WHT'd.
template <> struct Rows<ROWS_KV4> {
    // the nibble word (8 dims) and the row scale of one unit; `key` is a key index (see Rows<ROWS_PAGED>)
    template <int QT, int TH, bool LISTED>
    static __device__ __forceinline__ void fetch(KvUnit & u, kv_t * KV, const AttnBArgs & a, const float * A, const PagedBRow * pb, uint g, uint key, uint du) {
        const uchar * KV4 = (const uchar *) KV;
        const uint page = LISTED ? pb->sel[pb->sel_off + (key >> 5)] : (key >> 5), off = key & 31u;
        const uint pos = (page << 5) | off;
        // INK_LOOP_KV reader pass: chunk's own WHT-KV4 rows live in the activation arena scratch
        // (68 bytes per row: 16 uint nibble words + 1 fp32 scale); older rows come from the pool.
        if (a.cap2 != 0u && pos >= a.p0_2) {
            const uint lp = pos - a.p0_2;
            const uchar * kr = ((const uchar *) A) + (ulong) a.k2 * sizeof(kv_t) + (ulong) (g * a.cap2 + lp) * 68u;
            const uchar * vr = ((const uchar *) A) + (ulong) a.v2 * sizeof(kv_t) + (ulong) (g * a.cap2 + lp) * 68u;
            u.k.x = ((const uint *) kr)[du];
            u.v.x = ((const uint *) vr)[du];
            u.a = *(const float *) (kr + 64u);
            u.b = *(const float *) (vr + 64u);
            return;
        }
        const uint pid = pb->pt[pg_index(page, pb->wrap)];
        const uchar * rbuf;
        uint rnp, rpid;
        hot_resolve((ulong) pb->hot_desc, pb->slot, pid, KV4, pb->n_pages, rbuf, rnp, rpid);
        const uchar * kb = kv4_blk_cptr(rbuf, rnp, rpid, pb->slot, 0u, g);
        const uchar * vb = kv4_blk_cptr(rbuf, rnp, rpid, pb->slot, 1u, g);
        u.k.x = ((const uint *) (kb + off * 64u))[du];
        u.v.x = ((const uint *) (vb + off * 64u))[du];
        u.a = ((const float *) (kb + KV4_BLK_WORDS_B))[off];
        u.b = ((const float *) (vb + KV4_BLK_WORDS_B))[off];
    }
    // KV4_LUT[q] * scale for 8 nibbles, as fp16 pairs
    template <int QT> static __device__ __forceinline__ void store(AttnStageT<QT> & S, const KvUnit & u, uint j, uint du) {
        int4 k, v;
        ((v4h *) &k)[0] = mk_v4h(mk_v4f(KV4_LUT[u.k.x & 0xFu], KV4_LUT[(u.k.x >> 4) & 0xFu],
                                        KV4_LUT[(u.k.x >> 8) & 0xFu], KV4_LUT[(u.k.x >> 12) & 0xFu]) * u.a);
        ((v4h *) &k)[1] = mk_v4h(mk_v4f(KV4_LUT[(u.k.x >> 16) & 0xFu], KV4_LUT[(u.k.x >> 20) & 0xFu],
                                        KV4_LUT[(u.k.x >> 24) & 0xFu], KV4_LUT[(u.k.x >> 28) & 0xFu]) * u.a);
        ((v4h *) &v)[0] = mk_v4h(mk_v4f(KV4_LUT[u.v.x & 0xFu], KV4_LUT[(u.v.x >> 4) & 0xFu],
                                        KV4_LUT[(u.v.x >> 8) & 0xFu], KV4_LUT[(u.v.x >> 12) & 0xFu]) * u.b);
        ((v4h *) &v)[1] = mk_v4h(mk_v4f(KV4_LUT[(u.v.x >> 16) & 0xFu], KV4_LUT[(u.v.x >> 20) & 0xFu],
                                        KV4_LUT[(u.v.x >> 24) & 0xFu], KV4_LUT[(u.v.x >> 28) & 0xFu]) * u.b);
        S.ks[du * AT_NK + (j ^ (du & 7))] = k;
        S.vs[j * AT_NU + du] = v;
    }
    // epilogue: o/l through the inverse transform (S.ks / S.vs as scratch), then * sigmoid(gate)
    template <int QT, int TH>
    static __device__ __forceinline__ void finish(AttnStageT<QT> & S, float * A, const AttnBArgs & a, uint g, uint t0, uint nq,
                                                  const PagedBRow * pb, ushort tid, const float (&o)[3][8], const float * m, const float * l) {
        const uint rg = tid >> 4, kp = tid & (AT_NG - 1);
        float * obuf = (float *) S.ks;
        float * wsh_base = (float *) S.vs;
        const uint ngrp = TH / 128u;
        const uint grp = tid >> 7;
        const ushort ltid = (ushort) (tid & 127u), lsg = ltid >> 5, llane = ltid & 31u;
        float * wsh = wsh_base + grp * HD;
        const float sign = kv4_rademacher_sign(pb->slot, g, ltid);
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
};

// one block per (QT-token query tile, kv group) over WHT-KV4 pages; a listed page set when `nkeys != 0`
template <int QT, int TH>
__device__ __forceinline__ void k_attn_b_kv4_launch(void * __b1, void * __b2, void * __b3, void * __b5, void * __b7, void * __b8) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    const uchar * KV4 = (const uchar *) __b3;
    PagedBAttnArgs & pa = *(PagedBAttnArgs *) __b5;
    const uint * pt = (const uint *) __b8;
    const AttnBArgs & a = pa.a;
    PagedBRow pb;
    pb.pt = pt; pb.sel = (const uint *) __b7; pb.n_pages = pa.n_pages; pb.slot = pa.slot; pb.wrap = pa.pt_wrap;
    pb.sel_off = sel_resolve_group(pa.sel_off, pa.nkeys, blockIdx.y); pb.nkeys = pa.nkeys;
    pb.hot_desc = (const void *) ((ulong) pa.pad[0] | ((ulong) pa.pad[1] << 32));
    k_attn_b_tile_body<QT, TH, ROWS_KV4>(PB, A, (kv_t *) KV4, pa.a, mk_v2u(blockIdx.x, blockIdx.y), (ushort) threadIdx.x, &pb, pa.min_kpos);
}

extern "C" __global__ void k_attn_b_kv4(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7, void * __b8) {
    k_attn_b_kv4_launch<AQT, 128>(__b1, __b2, __b3, __b5, __b7, __b8);
}

// 16-query-token WHT-KV4 prefill attention (256 threads = 8 waves, halves K/V DRAM & KV4 dequant; bit-identical!)
extern "C" __global__ void __launch_bounds__(256, 1) k_attn_b_kv4_16(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7, void * __b8) {
    k_attn_b_kv4_launch<16, 256>(__b1, __b2, __b3, __b5, __b7, __b8);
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
    const uint sp0_raw = META[pa.seg_p0_off + s];
    const bool skip_full = (sp0_raw & 0x80000000u) != 0u;
    const uint sp0 = sp0_raw & 0x7fffffffu;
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
    if (a.is_full && skip_full) return;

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

// Packed multi-sequence WHT-KV4 prefill attention (bit-exact against k_attn_b_kv4; a listed tile
// when its stream has a page set, per-tile META like k_attn_b_packed). Grid: (n_qtiles, NKV, 1), block 128.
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
    pb.sel = (const uint *) __b7;
    pb.n_pages = pa.n_pages;
    pb.slot = pa.slot;
    pb.wrap = pa.pt_wrap;
    pb.nkeys = pa.sel_off0 ? META[pa.nkeys0 + blockIdx.x] : 0;
    pb.sel_off = pa.sel_off0 ? sel_resolve_group(META[pa.sel_off0 + blockIdx.x], pb.nkeys, blockIdx.y) : 0;
    pb.hot_desc = (const void *) ((ulong) pa.pad[0] | ((ulong) pa.pad[1] << 32));
    k_attn_b_tile_dispatch<AQT, 128, ROWS_KV4>(PB, A, (kv_t *) KV4, pa.a, blockIdx.y, t0, nq, pfirst, (ushort) threadIdx.x, &pb, min_kpos);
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
    pb.sel = (const uint *) __b7;
    pb.n_pages = pa.n_pages;
    pb.slot = pa.slot;
    pb.wrap = pa.pt_wrap;
    pb.nkeys = pa.sel_off0 ? META[pa.nkeys0 + blockIdx.x] : 0;
    pb.sel_off = pa.sel_off0 ? sel_resolve_group(META[pa.sel_off0 + blockIdx.x], pb.nkeys, blockIdx.y) : 0;
    pb.hot_desc = (const void *) ((ulong) pa.pad[0] | ((ulong) pa.pad[1] << 32));
    k_attn_b_tile_dispatch<16, 256, ROWS_KV4>(PB, A, (kv_t *) KV4, pa.a, blockIdx.y, t0, nq, pfirst, (ushort) threadIdx.x, &pb, min_kpos);
}

// ================================================================================================
// 3. Decode attention over WHT-KV4 pages (dense full-attention & sparse page-list variants).
//    Zero WHT in the inner key loop: Q is rotated once at entry, K dots and V sums run in rotated
//    space, and the final combined O/L is inverse-WHT'd once (in last_tg when pad==0, or in
//    k_attn_combine_kv4 when pad==1).
struct CombineKv4Args { CombineArgs c; uint slot, pad0, pad1, pad2; };
struct SparseAttnArgs { PagedAttnArgs pa; uint n_sel, pps, sel_off, pad0; };

// One KV4 decode implementation for both page sets: LISTED reads `sel_pages[sel_off + i/32]` as
// the page of key index `i`; otherwise the key position is `first_pos + i`. `a.nkeys`/`a.kps` are
// key counts for both instantiations, like `k_attn_paged_d_impl`: the sparse wrapper is the one
// place that turns pages into keys.
template <bool LISTED, bool HAS_LOCAL = false>
__device__ __forceinline__ void k_attn_paged_kv4_core(
    const uchar * PB, float * A, uchar * KV4, const uint * ptab, const uint * sel_pages,
    float * CS, PagedAttnArgs & pa, uint sel_off,
    atomic_uint * CTR, v2u tgp, ushort tid, ushort sg, ushort lane,
    const uchar * LOCAL = nullptr)
{
    AttnArgs & a = pa.a;
    __shared__ v4f qs4[3][HD / 4];
    __shared__ float rs[3][NREL];
    __shared__ float kc[HD], vc[HD];
    __shared__ float red[4][8];
    __shared__ float wsh[HD];
    const uint sp = tgp.x, g = tgp.y;
    if (LISTED) sel_off = sel_resolve_group(sel_off, a.nkeys, g);
    const SteinTok * stein_tok = LISTED ? pa_stein_tok(pa, g) : nullptr;

    const uint j0 = sp * a.kps;
    const uint total_j = a.nkeys;
    const uint j1 = min(total_j, j0 + a.kps);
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
        const uint page = LISTED ? sel_pages[sel_off + (jc / KV_PAGE)] : ((a.first_pos + jc) / KV_PAGE);
        const uint off = LISTED ? (jc % KV_PAGE) : ((a.first_pos + jc) % KV_PAGE);
        const uint p = page * KV_PAGE + off;
        const bool valid = (j < j1) && (p <= a.pos) && (!LISTED || p >= a.first_pos);

        float acc[3] = {0, 0, 0};
        if (valid) {
            const bool klocal = HAS_LOCAL && pa.local_n != 0u && p == a.pos;
            if (p == a.pos && owns && !klocal) {
                for (int c = 0; c < 8; c++) {
                    const v4f kf = *(const v4f *) (&kc[pp * 32 + c * 4]);
                    for (int h = 0; h < 3; h++) acc[h] += dot(qs4[h][pp * 8 + c], kf);
                }
            } else if (klocal) {
                const uchar * kr = LOCAL + ((ulong) pa.local_idx * 2u * NKV + g) * pa.local_row_bytes;
                const float ksc = *(const float *) (kr + 64u);
                kv4_dot_k32((const uint *) kr, ksc, pp, qs4, acc);
            } else {
                const uint pid = ptab[pg_index(page, pa.pt_wrap)];
                const uchar * rbuf;
                uint rnp, rpid;
                hot_resolve(pa_hot_desc(pa), pa.slot, pid, KV4, pa.n_pages, rbuf, rnp, rpid);
                const uchar * kb = kv4_blk_cptr(rbuf, rnp, rpid, pa.slot, 0u, g);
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
            const uint pq_page = LISTED ? sel_pages[sel_off + (jq / KV_PAGE)] : ((a.first_pos + jq) / KV_PAGE);
            const uint pq_off = LISTED ? (jq % KV_PAGE) : ((a.first_pos + jq) % KV_PAGE);
            const uint pq = pq_page * KV_PAGE + pq_off;
            if (pq > a.pos || pq < a.first_pos) continue;
            v4f v;
            const bool vlocal = HAS_LOCAL && pa.local_n != 0u && pq == a.pos;
            if (pq == a.pos && owns && !vlocal) {
                v = *(const v4f *) (&vc[lane * 4]);
            } else if (vlocal) {
                const uchar * vr = LOCAL + ((ulong) pa.local_idx * 2u * NKV + NKV + g) * pa.local_row_bytes;
                const float vsc = *(const float *) (vr + 64u);
                v = kv4_load_v4((const uint *) vr, vsc, lane);
            } else {
                const uint pid = ptab[pg_index(pq_page, pa.pt_wrap)];
                const uchar * rbuf;
                uint rnp, rpid;
                hot_resolve(pa_hot_desc(pa), pa.slot, pid, KV4, pa.n_pages, rbuf, rnp, rpid);
                const uchar * vb = kv4_blk_cptr(rbuf, rnp, rpid, pa.slot, 1u, g);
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
        stein_fold_token(stein_tok, sp, a.sp0, h, tid, M, L, O);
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
    k_attn_paged_kv4_core<false>((const uchar *) __b1, (float *) __b2, (uchar *) __b3, (const uint *) __b8, nullptr,
                          (float *) __b4, pa, 0u, (atomic_uint *) __b7,
                          mk_v2u(blockIdx.x, blockIdx.y), (ushort) threadIdx.x, (ushort) (threadIdx.x >> 5), (ushort) (threadIdx.x & 31));
}

extern "C" __global__ void k_attn_paged_kv4_sparse_d(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7, void * __b8, void * __b9) {
    SparseAttnArgs & sa = *(SparseAttnArgs *) __b5;
    PagedAttnArgs pa = sa.pa;
    pa.a.nkeys = sa.n_sel * KV_PAGE;
    pa.a.kps = sa.pps * KV_PAGE;
    k_attn_paged_kv4_core<true>((const uchar *) __b1, (float *) __b2, (uchar *) __b3, (const uint *) __b8, (const uint *) __b9,
                          (float *) __b4, pa, sa.sel_off, (atomic_uint *) __b7,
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
// 4. Sparse paged decode attention for fp16 and --kv8 full-attention pools: the listed instantiation
//    of `k_attn_paged_d_impl`. `sel_pages[sel_off .. sel_off + n_sel)` is the ascending page set.
extern "C" __global__ void k_attn_paged_sparse_d(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7, void * __b8, void * __b9) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    kv_t * KV = (kv_t *) __b3;
    float * CS = (float *) __b4;
    SparseAttnArgs & sa = *(SparseAttnArgs *) __b5;
    atomic_uint * CTR = (atomic_uint *) __b7;
    const uint * ptab = (const uint *) __b8;
    const uint * sel_pages = (const uint *) __b9;
    PagedAttnArgs pa = sa.pa;
    pa.a.nkeys = sa.n_sel * KV_PAGE;
    pa.a.kps = sa.pps * KV_PAGE;
    k_attn_paged_d_impl<true>(PB, A, KV, ptab, sel_pages, sa.sel_off, CS, pa, CTR,
                              mk_v2u(blockIdx.x, blockIdx.y), (ushort) threadIdx.x, (ushort) (threadIdx.x >> 5), (ushort) (threadIdx.x & 31));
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

struct QuestSumArgs { uint n_pages, n_slots, slot, pt_wrap, page0, n_todo, n_pos, key_by_pid, is_kv4; };
struct QuestScoreArgs { uint slot, n_slots, n_cand, q_off, qclip_w, is_kv4; float tau; uint pad0; };

// Build Quest summaries for logical pages [page0, page0 + n_todo) of one full-attention slot.
// A summary belongs to the page: keyed by pid (key_by_pid) or by logical page (disk tier). An
// unmapped page has no rows and is skipped.
// Slot 3 = KV pool (fp16/kv8 or kv4), slot 8 = ptab, slot 9 = PageQuestSum[n_pages][n_slots][NKV].
// Grid = (n_todo, NKV, 1), block = 128.
extern "C" __global__ void k_summarize_full_pages(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7, void * __b8, void * __b9) {
    const QuestSumArgs & a = *(const QuestSumArgs *) __b5;
    const uint * ptab = (const uint *) __b8;
    PageQuestSum * SUM = (PageQuestSum *) __b9;
    const uint idx = blockIdx.x, g = blockIdx.y;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31;
    if (idx >= a.n_todo) return;
    // Direct pid-list mode (`pt_wrap == 0xFFFFFFFFu`): slot 8 holds `n_todo` physical pids of
    // complete KV_PAGE-token pages to summarize by pid without re-sweeping a stream's table.
    const bool direct_pids = (a.pt_wrap == 0xFFFFFFFFu);
    const uint page = a.page0 + idx;
    const uint p0 = page * KV_PAGE;
    const uint cnt = direct_pids ? (uint) KV_PAGE : ((a.n_pos > p0) ? min((uint) KV_PAGE, a.n_pos - p0) : 0u);
    const uint pid = direct_pids ? ptab[idx] : ptab[pg_index(page, a.pt_wrap)];
    if (pid == 0xFFFFFFFFu) return;
    const uint key = (direct_pids || a.key_by_pid) ? pid : page;

    float kmin = 1e30f, kmax = -1e30f;
    if (a.is_kv4) {
        const uchar * kb = kv4_blk_cptr((const uchar *) __b3, a.n_pages, pid, a.slot, 0u, g);
        const float * scs = (const float *) (kb + KV4_BLK_WORDS_B);
        for (uint off = 0; off < cnt; off++) {
            const float sc = scs[off];
            const uint w = ((const uint *) (kb + off * 64u))[tid >> 3];
            const uint q = (w >> ((tid & 7u) * 4u)) & 0xFu;
            const float val = (sc == 0.0f) ? 0.0f : KV4_LUT[q] * sc;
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

    PageQuestSum * dst = SUM + ((ulong) key * (ulong) a.n_slots + (ulong) a.slot) * NKV + g;
    dst->kmin[tid] = (signed char) clamp((int) floorf(kmin / sc_min), -127, 127);
    dst->kmax[tid] = (signed char) clamp((int) ceilf(kmax / sc_max), -127, 127);
    if (tid == 0) {
        dst->sc_min = sc_min;
        dst->sc_max = sc_max;
    }
}

// Score dense mapped candidate pages using Quest upper bounds (hole-free: host passes only mapped
// summary keys on slot 10 — physical pids when pool-resident, logical pages in disk-tier mode).
// Slot 1 = PB, 2 = A, 5 = QuestScoreArgs, 8 = SUM, 9 = SCORES[n_cand * NKV] (float), 10 = KEYS[n_cand].
// Grid = (ceil(n_cand / QS_CHUNK), NKV, 1), block = 128. The query scale/norm/WHT is independent of
// the candidate, so a block prepares it once and scores QS_CHUNK pages with it (at 64K the old
// per-candidate grid repeated that prep ~2000x per group).
#define QS_CHUNK 32
extern "C" __global__ void k_score_pages_quest(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7, void * __b8, void * __b9, void * __b10) {
    const uchar * PB = (const uchar *) __b1;
    const float * A = (const float *) __b2;
    const QuestScoreArgs & a = *(const QuestScoreArgs *) __b5;
    const PageQuestSum * SUM = (const PageQuestSum *) __b8;
    float * SCORES = (float *) __b9;
    const uint * KEYS = (const uint *) __b10;
    const uint ci0 = blockIdx.x * QS_CHUNK, g = blockIdx.y;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31;
    if (ci0 >= a.n_cand) return;
    const uint ci1 = min(a.n_cand, ci0 + QS_CHUNK);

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

    for (uint ci = ci0; ci < ci1; ci++) {
        const uint key = KEYS[ci];
        const PageQuestSum * s = SUM + ((ulong) key * (ulong) a.n_slots + (ulong) a.slot) * NKV + g;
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
        threadgroup_barrier(0);          // red[][] is reused by the next candidate
    }
}

struct QuestSelectArgs {
    uint n_mapped, n_sinks, n_cand, top_k, sel_off, prefetch_k, pf_off, pad2;
};

// Zero-sync GPU top-K (and optional dual-topK prefetch) page selector after `k_score_pages_quest` /
// `k_score_pages_kivi` (bit-identical tie-breaking to CPU `sparse::select_mapped_dual`, sorted ascending).
// Supports `n_cand <= 4096` (up to 128K ctx).
// Hole-free: slot 10 (`MAPPED[0..n_mapped)`) holds the ascending mapped logical pages partitioned as
// `[sinks (0..n_sinks) | cands (n_sinks..n_sinks+n_cand) | recent (n_sinks+n_cand..n_mapped)]`.
// When `prefetch_k > top_k`, writes `[count, pf_page_0, ...]` into `SEL_BASE + pf_off` (`top_k..prefetch_k`).
// Slot 5 = QuestSelectArgs, Slot 8 = SCORES[n_cand * NKV], Slot 9 = SEL_BASE (u32 array), Slot 10 = MAPPED.
// Grid = (1, 1, 1), block = 256.
extern "C" __global__ void k_select_sparse_pages_gpu(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                                     void * __b6, void * __b7, void * __b8, void * __b9, void * __b10) {
    const QuestSelectArgs & a = *(const QuestSelectArgs *) __b5;
    const float * SCORES = (const float *) __b8;
    uint * SEL_BASE = (uint *) __b9;
    uint * SEL = SEL_BASE + a.sel_off;
    const uint * MAPPED = (const uint *) __b10;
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
    const uint k_wide = (a.prefetch_k > a.top_k) ? min(a.prefetch_k, nc) : k_pick;
    for (uint k = 0u; k < k_wide; k++) {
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
                picked[gi] = (k < k_pick) ? 1u : 2u;
                sc[gi] = -INFINITY;
            }
        }
        threadgroup_barrier(0);
    }

    if (tid == 0u) {
        uint out = 0u;
        for (uint i = 0u; i < a.n_sinks; i++) SEL[out++] = MAPPED[i];
        for (uint ci = 0u; ci < nc; ci++) {
            if (picked[ci] == 1u) SEL[out++] = MAPPED[a.n_sinks + ci];
        }
        for (uint i = a.n_sinks + a.n_cand; i < a.n_mapped; i++) SEL[out++] = MAPPED[i];
        if (a.prefetch_k > a.top_k) {
            uint * PF = SEL_BASE + a.pf_off;
            uint pcnt = 0u;
            for (uint ci = 0u; ci < nc; ci++) {
                if (picked[ci] == 2u) PF[1u + pcnt++] = MAPPED[a.n_sinks + ci];
            }
            PF[0] = pcnt;
        }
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

// INK_LOOP_KV `l02` packed prefill backup/restore for KV4 full-attention slots: 68 bytes per (t, g).
// Grid = (T, NKV, n_entries), block = 32 (17 active lanes: 16 uint words + 1 fp32 scale).
extern "C" __global__ void k_loopkv_bak_kv4_packed(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
    void * __b5, void * __b6, void * __b7, void * __b8, void * __b9)
{
    uchar * KV4 = (uchar *) __b3;
    const PackedKvBakArgs & a = *(const PackedKvBakArgs *) __b5;
    uchar * BAK = (uchar *) __b6;
    const uint * ptab = (const uint *) __b8;
    const uint * META = (const uint *) __b9;
    const uint t = blockIdx.x, g = blockIdx.y, e = blockIdx.z, tid = threadIdx.x;
    if (e >= a.n_entries || tid >= 17u) return;
    const uint s = META[a.tok_seg_off + t];
    const uint seq = META[a.seg_seq_off + s];
    const uint pos = (META[a.seg_p0_off + s] & 0x7fffffffu) + (t - META[a.seg_t0_off + s]);
    const uint which = e & 1u, slot = a.slot[e];
    const uint * pt = ptab + a.pt_base + seq * a.pt_stride;
    const uint page = pos / KV_PAGE, off = pos % KV_PAGE;
    const uint pid = pt[pg_index(page, a.pt_wrap)];
    uchar * blk = kv4_blk_ptr(KV4, a.n_pages, pid, slot, which, g);
    uint * b = (uint *) (BAK + (ulong) a.dst[e] + (ulong) (t * NKV + g) * a.row_bytes);
    if (tid < 16u) {
        uint * p = ((uint *) (blk + off * 64u)) + tid;
        if (a.dir) *p = b[tid]; else b[tid] = *p;
    } else {
        float * p = ((float *) (blk + KV4_BLK_WORDS_B)) + off;
        float * bf = (float *) (b + 16u);
        if (a.dir) *p = *bf; else *bf = *p;
    }
}

// ================================================================================================
// 6. Per-slot KV quantization probe (`inkling kv-atlas`): in-place WHT-128 Gaussian Lloyd-Max
//    (2/3/4-bit with least-squares optimal scale) or symmetric int8 fake-quant on fp16 pages.
//    Never dispatched during production serving; zero effect on any production kernel.
struct FakeQuantArgs {
    uint n_pages, slot, pt_wrap, pos0;
    uint k_bits, v_bits, pad0, pad1;
};

__device__ __constant__ float KV2_LUT[4] = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};
__device__ __constant__ float KV3_LUT[8] = {
    -2.1519457f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519457f
};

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

    const float sign = kv4_rademacher_sign(a.slot, g, tid);
    const float y = kv4_wht128_tg(x * sign, tid, sg, lane, wsh);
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
        c = KV2_LUT[q];
    } else if (bits == 3u) {
        uint mag = (uint) (az >= 0.5005497f) + (uint) (az >= 1.0499573f) + (uint) (az >= 1.7479275f);
        uint q = (z >= 0.0f) ? (4u + mag) : (3u - mag);
        c = KV3_LUT[q];
    } else if (bits == 4u) {
        uint mag = (uint) (az >= 0.2582217f) + (uint) (az >= 0.5224037f) + (uint) (az >= 0.7995498f)
                 + (uint) (az >= 1.0992858f) + (uint) (az >= 1.4371388f) + (uint) (az >= 1.8435318f)
                 + (uint) (az >= 2.4008034f);
        uint q = (z >= 0.0f) ? (8u + mag) : (7u - mag);
        c = KV4_LUT[q];
    }
    const float syc = simd_sum(y * c);
    const float scc = simd_sum(c * c);
    if (lane == 0) { r4[sg] = syc; r4b[sg] = scc; }
    threadgroup_barrier(0);
    const float dot_yc = r4[0] + r4[1] + r4[2] + r4[3];
    const float dot_cc = r4b[0] + r4b[1] + r4b[2] + r4b[3];
    const float sc = (norm2 > 1e-24f && dot_cc > 0.0f) ? (dot_yc / dot_cc) : 0.0f;
    const float yh = c * sc;
    const float xh = kv4_wht128_tg(yh, tid, sg, lane, wsh) * sign;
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
// `a.pos0` holds the first sealed logical page index `pg0`.
// Mode codes (low 6 bits = code & 0x3F; bit 6 = fp16 tail; bit 7 = self-contained fp8 metadata):
//   12: 4-lvl (2.0b, 40B/row)   15: 5-lvl (2.5b, 48B/row)  13: 8-lvl (3.0b, 56B/row)
//   21: 11-lvl (3.5b, 64B/row)  14: 16-lvl (4.0b, 72B/row) 22: 22-lvl (4.5b, 80B/row)
//   25: 32-lvl (5.0b, 88B/row)  34: WF 64x4b+64x3b (64B)   36: raw KIVI-4b fp16-meta (80B)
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
        // Per-page channel water-fill: top 64 channels by range get 4b (16-lvl), bottom 64 get 3b (8-lvl)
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
        // comp8: int8 z + uint8 rng with 1 fp16 master scale each across the 128 channels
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
