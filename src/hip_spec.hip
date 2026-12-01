// Hand-written HIP kernels for lossless speculative verification on paged KV:
//   - k_verify_kvprep     : sequential 4-tap K/V short-conv + norm + paged KV write (fp16/kv8/kv4)
//                           over T <= 8 consecutive tokens of one sequence, recording raw inputs
//                           into spec_hist for exact rollback to any accepted prefix 1..=T.
//   - k_verify_postconv   : sequential 4-tap post-conv (+ optional residual) over T <= 8 tokens,
//                           recording raw inputs into spec_hist for exact CS rollback.
//   - k_spec_cs_restore   : restore all 48 slots' 3-tap conv state to exact position (pos + acc)
//                           from the pre-verify CS snapshot + spec_hist[0..acc].
//   - k_attn_paged_kv4_b  : batched decode attention over WHT-KV4 full-attention pages (for both
//                           verify_batch and multi-stream step_batch under --kv4).
//
// Included by src/hip_paged.hip after src/hip_kv4.hip.

#ifndef INKLING_HIP_SPEC_INCLUDED
#define INKLING_HIP_SPEC_INCLUDED

#define SPEC_MAX_T 8u
#define SPEC_N_SLOT 48u
#define SPEC_NCH (2u * NKV * HD + 2u * E)

struct VerifyKvPrepArgs {
    uint ntok, tstride, pos0, n_pages, slot, pt_wrap;
    uint k_off, v_off, kconv_w, vconv_w, cs_off;
    int kdyn_off, vdyn_off;
    uint is_kv4, save_hist, hist_slot, pad;
};

// Grid = (NKV, 1, 1), block = 128.
// Slot 1 = PB, 2 = A (batched arena), 3 = KV pool, 4 = CS, 5 = VerifyKvPrepArgs,
// 8 = ptab (single sequence's table), 9 = HIST ([48][8][NCH] floats, optional when save_hist != 0).
extern "C" __global__ void k_verify_kvprep(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                           void * __b6, void * __b7, void * __b8, void * __b9) {
    const uchar * PB = (const uchar *) __b1;
    const float * A = (const float *) __b2;
    float * CS = (float *) __b4;
    const VerifyKvPrepArgs & a = *(const VerifyKvPrepArgs *) __b5;
    const uint * ptab = (const uint *) __b8;
    float * HIST = (float *) __b9;

    __shared__ float red[4][4];
    __shared__ float wsh[HD];

    const uint g = blockIdx.x;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31;
    const uint c = g * HD + tid;
    const float scl = (a.kdyn_off >= 0) ? (1.0f / 3.0f) : 0.4472135954999579f;
    const float * kw = (const float *) (PB + a.kconv_w) + c * 4;
    const float * vw = (const float *) (PB + a.vconv_w) + c * 4;

    float * khp = CS + a.cs_off + c * 3;
    float * vhp = CS + a.cs_off + (NKV * HD + c) * 3;
    float kh0 = khp[0], kh1 = khp[1], kh2 = khp[2];
    float vh0 = vhp[0], vh1 = vhp[1], vh2 = vhp[2];

    const float rsign = a.is_kv4 ? kv4_rademacher_sign(a.slot, g, tid) : 1.0f;

    for (uint b = 0; b < a.ntok; b++) {
        const float * Ab = A + (ulong) b * a.tstride;
        const float xk = Ab[a.k_off + c];
        const float xv = Ab[a.v_off + c];
        if (a.save_hist) {
            const ulong hbase = ((ulong) a.hist_slot * SPEC_MAX_T + b) * SPEC_NCH;
            HIST[hbase + c] = xk;
            HIST[hbase + NKV * HD + c] = xv;
        }
        float ak = kw[0] * kh0 + kw[1] * kh1 + kw[2] * kh2 + kw[3] * xk;
        float av = vw[0] * vh0 + vw[1] * vh1 + vw[2] * vh2 + vw[3] * xv;
        if (a.kdyn_off >= 0) {
            const float * tk = Ab + a.kdyn_off + g * 4;
            const float * tv = Ab + a.vdyn_off + g * 4;
            ak += tk[0] * xk + tk[1] * kh2 + tk[2] * kh1 + tk[3] * kh0;
            av += tv[0] * xv + tv[1] * vh2 + tv[2] * vh1 + tv[3] * vh0;
        }
        kh0 = kh1; kh1 = kh2; kh2 = xk;
        vh0 = vh1; vh1 = vh2; vh2 = xv;

        const float kx = (xk + ak) * scl;
        const float vx = (xv + av) * scl;

        const float sk2 = simd_sum(kx * kx), sv2 = simd_sum(vx * vx);
        const float skm = simd_max(fabsf(kx)), svm = simd_max(fabsf(vx));
        if (lane == 0) {
            red[sg][0] = sk2;
            red[sg][1] = sv2;
            red[sg][2] = skm;
            red[sg][3] = svm;
        }
        threadgroup_barrier(0);
        const float totk = red[0][0] + red[1][0] + red[2][0] + red[3][0];
        const float totv = red[0][1] + red[1][1] + red[2][1] + red[3][1];
        const float kf = clamp(QK_CLIP / (sqrt(totk) + 1e-6f), 0.0f, 1.0f);
        const float vf = rsqrt(totv / HD + 1e-6f);
        const float k = kx * kf;
        const float v = vx * vf;

        const uint pos = a.pos0 + b;
        const uint page = pos / KV_PAGE, off = pos % KV_PAGE;
        const uint pid = ptab[pg_index(page, a.pt_wrap)];

        if (a.is_kv4) {
            const float kr = kv4_wht128_tg(k * rsign, tid, sg, lane, wsh);
            const float vr = kv4_wht128_tg(v * rsign, tid, sg, lane, wsh);
            const float km_s = simd_max(fabsf(kr)), vm_s = simd_max(fabsf(vr));
            if (lane == 0) { red[sg][0] = km_s; red[sg][1] = vm_s; }
            threadgroup_barrier(0);
            const float kamax = fmaxf(fmaxf(red[0][0], red[1][0]), fmaxf(red[2][0], red[3][0]));
            const float vamax = fmaxf(fmaxf(red[0][1], red[1][1]), fmaxf(red[2][1], red[3][1]));
            const float ksc = kamax * (1.0f / 7.5f), vsc = vamax * (1.0f / 7.5f);
            const float kinv = (ksc > 0.0f) ? (1.0f / ksc) : 0.0f;
            const float vinv = (vsc > 0.0f) ? (1.0f / vsc) : 0.0f;
            const uint kq = (uint) clamp((int) rintf(kr * kinv + 7.5f), 0, 15);
            const uint vq = (uint) clamp((int) rintf(vr * vinv + 7.5f), 0, 15);
            uint kw4 = kq << ((tid & 7u) * 4u);
            kw4 |= (uint) simd_shuffle_xor((int) kw4, 1);
            kw4 |= (uint) simd_shuffle_xor((int) kw4, 2);
            kw4 |= (uint) simd_shuffle_xor((int) kw4, 4);
            uint vw4 = vq << ((tid & 7u) * 4u);
            vw4 |= (uint) simd_shuffle_xor((int) vw4, 1);
            vw4 |= (uint) simd_shuffle_xor((int) vw4, 2);
            vw4 |= (uint) simd_shuffle_xor((int) vw4, 4);
            uchar * kblk = kv4_blk_ptr((uchar *) __b3, a.n_pages, pid, a.slot, 0u, g);
            uchar * vblk = kv4_blk_ptr((uchar *) __b3, a.n_pages, pid, a.slot, 1u, g);
            if ((tid & 7u) == 0u) {
                ((uint *) (kblk + off * 64u))[tid >> 3] = kw4;
                ((uint *) (vblk + off * 64u))[tid >> 3] = vw4;
            }
            if (tid == 0) {
                ((float *) (kblk + KV4_BLK_WORDS_B))[off] = ksc;
                ((float *) (vblk + KV4_BLK_WORDS_B))[off] = vsc;
            }
        } else {
            kv_t * KV = (kv_t *) __b3;
            const ulong kb = (((ulong) a.slot * a.n_pages + pid) * 2 * NKV + g) * (ulong) (KV_PAGE * HD) + (ulong) off * HD;
            const ulong vb = (((ulong) a.slot * a.n_pages + pid) * 2 * NKV + NKV + g) * (ulong) (KV_PAGE * HD) + (ulong) off * HD;
#ifdef KV8
            const uint ck = kv_code(max(max(red[0][2], red[1][2]), max(red[2][2], red[3][2])) * kf);
            const uint cv = kv_code(max(max(red[0][3], red[1][3]), max(red[2][3], red[3][3])) * vf);
            const float sk = kv_scale(ck), sv = kv_scale(cv);
            KV[kb + tid] = (kv_t) (int) kv_quant(k, sk, ck, tid);
            KV[vb + tid] = (kv_t) (int) kv_quant(v, sv, cv, tid);
#else
            KV[kb + tid] = (h16) ((double) kx * (double) kf);
            KV[vb + tid] = (h16) ((double) vx * (double) vf);
#endif
        }
        threadgroup_barrier(0);
    }

    khp[0] = kh0; khp[1] = kh1; khp[2] = kh2;
    vhp[0] = vh0; vhp[1] = vh1; vhp[2] = vh2;
}

struct VerifyPostConvArgs {
    uint ntok, tstride, in_off, out_off, convw_off, cs_off;
    int res_off;
    uint save_hist, hist_slot, hist_ch_off, pad0, pad1;
};

// Grid = (E / 256, 1, 1), block = 256.
// Slot 1 = PB, 2 = A (batched arena), 4 = CS, 5 = VerifyPostConvArgs, 8 = HIST (optional).
extern "C" __global__ void k_verify_postconv(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                             void * __b6, void * __b7, void * __b8) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    float * CS = (float *) __b4;
    const VerifyPostConvArgs & a = *(const VerifyPostConvArgs *) __b5;
    float * HIST = (float *) __b8;

    const uint row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= E) return;

    float * hp = CS + a.cs_off + row * 3;
    const float * w = (const float *) (PB + a.convw_off) + row * 4;
    float h0 = hp[0], h1 = hp[1], h2 = hp[2];
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    for (uint b = 0; b < a.ntok; b++) {
        float * Ab = A + (ulong) b * a.tstride;
        float y;
        if (a.pad0 != 0u) {
            const float * dp = A + a.pad0 + (ulong) b * (TOPK * E) + row;
            y = ((dp[0 * E] + dp[1 * E]) + (dp[2 * E] + dp[3 * E]))
              + ((dp[4 * E] + dp[5 * E]) + (dp[6 * E] + dp[7 * E]));
        } else {
            y = Ab[a.in_off + row];
        }
        if (a.save_hist) {
            HIST[((ulong) a.hist_slot * SPEC_MAX_T + b) * SPEC_NCH + a.hist_ch_off + row] = y;
        }
        const float conv = w0 * h0 + w1 * h1 + w2 * h2 + w3 * y;
        h0 = h1; h1 = h2; h2 = y;
        float v = (y + conv) * 0.4472135954999579f;
        if (a.res_off >= 0) v = Ab[a.res_off + row] + v;
        Ab[a.out_off + row] = v;
    }

    hp[0] = h0; hp[1] = h1; hp[2] = h2;
}

struct SpecCsRestoreArgs {
    uint cs_base, acc, n_total, pad;
};

struct CopyF32Args {
    uint src_off, dst_off, n, pad;
};

// Generic device-to-device float slice copy: dst[dst_off + i] = src[src_off + i].
// Grid = ((n + 255) / 256, 1, 1), block = 256. Slot 2 = dst, 5 = CopyF32Args, 8 = src.
extern "C" __global__ void k_copy_f32(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                      void * __b6, void * __b7, void * __b8) {
    float * dst = (float *) __b2;
    const float * src = (const float *) __b8;
    const CopyF32Args & a = *(const CopyF32Args *) __b5;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < a.n) dst[a.dst_off + i] = src[a.src_off + i];
}

// Restore all 48 slots' 3-tap conv state to exact position (pos0 + acc) from cs_pre + HIST[0..acc).
// Grid = ((N_SLOT * NCH + 255) / 256, 1, 1), block = 256.
// Slot 4 = CS, 5 = SpecCsRestoreArgs, 8 = cs_pre ([48 * NCH * 3] floats), 9 = HIST ([48 * 8 * NCH] floats).
extern "C" __global__ void k_spec_cs_restore(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                             void * __b6, void * __b7, void * __b8, void * __b9) {
    float * CS = (float *) __b4;
    const SpecCsRestoreArgs & a = *(const SpecCsRestoreArgs *) __b5;
    const float * PRE = (const float *) __b8;
    const float * HIST = (const float *) __b9;

    const uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= a.n_total) return;

    const uint slot = idx / SPEC_NCH;
    const uint ch = idx % SPEC_NCH;
    float h0 = PRE[idx * 3 + 0];
    float h1 = PRE[idx * 3 + 1];
    float h2 = PRE[idx * 3 + 2];
    for (uint b = 0; b < a.acc; b++) {
        h0 = h1;
        h1 = h2;
        h2 = HIST[((ulong) slot * SPEC_MAX_T + b) * SPEC_NCH + ch];
    }
    float * dst = CS + a.cs_base + idx * 3;
    dst[0] = h0;
    dst[1] = h1;
    dst[2] = h2;
}

// Batched decode attention over WHT-KV4 full-attention pages (mirrors k_attn_paged_b).
// Grid = (max splits, NKV, tokens), block = 128.
extern "C" __global__ void k_attn_paged_kv4_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                              void * __b6, void * __b7, void * __b8, void * __b9) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    uchar * KV4 = (uchar *) __b3;
    float * CS = (float *) __b4;
    PagedAttnBArgs & B = *(PagedAttnBArgs *) __b5;
    atomic_uint * CTR = (atomic_uint *) __b7;
    const uint tok = blockIdx.z;
    const AttnTok & T = B.tok[tok];
    if (blockIdx.x >= T.nsplit) return;
    const uint par = T.par & 1u;
    const uint sm = (T.par >> 8) & 0xFFu;
    const uint seq = sm ? (sm - 1u) : tok;
    const uint * ptab = (const uint *) (par ? __b9 : __b8);
    PagedAttnArgs pa = B.pa;
    pa.a.pos = T.pos; pa.a.nkeys = T.nkeys; pa.a.first_pos = T.first_pos; pa.a.kps = T.kps;
    pa.a.nsplit = T.nsplit; pa.a.sp0 = T.sp0; pa.a.tau = T.tau;
    pa.a.ctr = B.pa.a.ctr + tok * MVB_CTR_STRIDE;
    k_attn_paged_kv4_core(PB, A + tok * B.tstride, KV4, ptab + B.pt_base + seq * B.pt_stride, nullptr,
                          CS + seq * B.cs_stride, pa, 0u, 0u, 0u, false, CTR,
                          mk_v2u(blockIdx.x, blockIdx.y), (ushort) threadIdx.x, (ushort) (threadIdx.x >> 5), (ushort) (threadIdx.x & 31));
}

#include "hip_dspark.hip"

#endif
