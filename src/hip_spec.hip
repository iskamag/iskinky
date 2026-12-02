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

// Grid = (NKV, 2, 1), block = 128 (`blockIdx.y == 0` processes K, `blockIdx.y == 1` processes V).
// Splitting K and V doubles CU parallelism (8 -> 16 WGs) and halves per-WG work & VGPRs.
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

    __shared__ float red[4][2];
    __shared__ float wsh[HD];

    const uint g = blockIdx.x;
    const uint is_v = blockIdx.y;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31;
    const uint c = g * HD + tid;
    const float scl = (a.kdyn_off >= 0) ? (1.0f / 3.0f) : 0.4472135954999579f;
    const float * cw = (const float *) (PB + (is_v ? a.vconv_w : a.kconv_w)) + c * 4;
    const uint x_off = is_v ? a.v_off : a.k_off;
    const int dyn_off = is_v ? a.vdyn_off : a.kdyn_off;
    const uint ch_base = is_v ? (NKV * HD) : 0u;

    float * hp = CS + a.cs_off + (ch_base + c) * 3;
    float h0 = hp[0], h1 = hp[1], h2 = hp[2];
    const float cw0 = cw[0], cw1 = cw[1], cw2 = cw[2], cw3 = cw[3];

    const float rsign = a.is_kv4 ? kv4_rademacher_sign(a.slot, g, tid) : 1.0f;

    for (uint b = 0; b < a.ntok; b++) {
        const float * Ab = A + (ulong) b * a.tstride;
        const float x = Ab[x_off + c];
        if (a.save_hist) {
            const ulong hbase = ((ulong) a.hist_slot * SPEC_MAX_T + b) * SPEC_NCH;
            HIST[hbase + ch_base + c] = x;
        }
        float ax = cw0 * h0 + cw1 * h1 + cw2 * h2 + cw3 * x;
        if (dyn_off >= 0) {
            const float * td = Ab + dyn_off + g * 4;
            ax += td[0] * x + td[1] * h2 + td[2] * h1 + td[3] * h0;
        }
        h0 = h1; h1 = h2; h2 = x;

        const float vx = (x + ax) * scl;
        const float s2 = simd_sum(vx * vx);
#ifdef KV8
        const float sm = simd_max(fabsf(vx));
#endif
        if (lane == 0) {
            red[sg][0] = s2;
#ifdef KV8
            red[sg][1] = sm;
#endif
        }
        threadgroup_barrier(0);
        const float tot = red[0][0] + red[1][0] + red[2][0] + red[3][0];
        const float f = is_v ? rsqrt(tot / HD + 1e-6f) : clamp(QK_CLIP / (sqrt(tot) + 1e-6f), 0.0f, 1.0f);
        const float val = vx * f;

        const uint pos = a.pos0 + b;
        const uint page = pos / KV_PAGE, off = pos % KV_PAGE;
        const uint pid = ptab[pg_index(page, a.pt_wrap)];

        if (a.is_kv4) {
            const float vr = kv4_wht128_tg(val * rsign, tid, sg, lane, wsh);
            const float am_s = simd_max(fabsf(vr));
            if (lane == 0) red[sg][0] = am_s;
            threadgroup_barrier(0);
            const float amax = fmaxf(fmaxf(red[0][0], red[1][0]), fmaxf(red[2][0], red[3][0]));
            const float sc = amax * (1.0f / 7.5f);
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            const uint q = (uint) clamp((int) rintf(vr * inv + 7.5f), 0, 15);
            uint w4 = q << ((tid & 7u) * 4u);
            w4 |= (uint) simd_shuffle_xor((int) w4, 1);
            w4 |= (uint) simd_shuffle_xor((int) w4, 2);
            w4 |= (uint) simd_shuffle_xor((int) w4, 4);
            uchar * blk = kv4_blk_ptr((uchar *) __b3, a.n_pages, pid, a.slot, is_v, g);
            if ((tid & 7u) == 0u) ((uint *) (blk + off * 64u))[tid >> 3] = w4;
            if (tid == 0) ((float *) (blk + KV4_BLK_WORDS_B))[off] = sc;
        } else {
            kv_t * KV = (kv_t *) __b3;
            const ulong base = (((ulong) a.slot * a.n_pages + pid) * 2 * NKV + (is_v ? (NKV + g) : g)) * (ulong) (KV_PAGE * HD) + (ulong) off * HD;
#ifdef KV8
            const uint ck = kv_code(max(max(red[0][1], red[1][1]), max(red[2][1], red[3][1])) * f);
            const float sk = kv_scale(ck);
            KV[base + tid] = (kv_t) (int) kv_quant(val, sk, ck, tid);
#else
            KV[base + tid] = (h16) ((double) vx * (double) f);
#endif
        }
        threadgroup_barrier(0);
    }

    hp[0] = h0; hp[1] = h1; hp[2] = h2;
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

struct ThinkUpdArgs {
    uint ntok, tok_open, n_close, pad;
    uint tok_idx[16];
    uint seq_id[16];
    uint close_toks[12];
};

// GPU-stream-ordered `<|content_thinking|>` state update (pipeline-safe under 2-step greedy/sampled decode).
// Reads TOKS[tok_idx[b]] on the GPU stream after any preceding argmax/sample write, updates state[seq_id[b]],
// and writes the resulting bitmask into bits[0] for `k_add_bias_f32` (mode=2).
// Grid = (1, 1, 1), block = 32. Slot 5 = ThinkUpdArgs, 6 = TOKS (i32*), 8 = state (uint*), 9 = bits (uint*).
extern "C" __global__ void k_think_upd(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                       void * __b6, void * __b7, void * __b8, void * __b9) {
    const ThinkUpdArgs & a = *(const ThinkUpdArgs *) __b5;
    const uint * TOKS = (const uint *) __b6;
    uint * state = (uint *) __b8;
    uint * bits = (uint *) __b9;
    if (threadIdx.x == 0) {
        uint mask = 0u;
        for (uint b = 0u; b < a.ntok; ++b) {
            uint tok = TOKS[a.tok_idx[b]];
            uint seq = a.seq_id[b];
            uint st = state[seq];
            if (tok == a.tok_open) {
                st = 1u;
            } else {
                for (uint c = 0u; c < a.n_close; ++c) {
                    if (tok == a.close_toks[c]) { st = 0u; break; }
                }
            }
            state[seq] = st;
            if (st) mask |= (1u << b);
        }
        bits[0] = mask;
    }
}

struct AddBiasArgs {
    uint out_off, bias_off, tstride, ntok, dim, mask_lo, mask_hi, mode_off;
};

// Static `.qualia` residual bias injection: A[t * tstride + out_off + i] += B[bias_off + i].
// mode = mode_off & 3:
//   0 = unconditional (all t < ntok)
//   1 = 64-bit inline mask in (mask_lo, mask_hi) indexed by gt = t + (mode_off >> 2)
//   2 = uint32_t bitset in __b9 indexed by gt = t + (mode_off >> 2)
// Grid = ((dim + 255) / 256, ntok, 1), block = 256. Slot 2 = A (f32), 5 = AddBiasArgs, 8 = B (f32), 9 = optional bitset.
extern "C" __global__ void k_add_bias_f32(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                          void * __b6, void * __b7, void * __b8, void * __b9) {
    float * A = (float *) __b2;
    const AddBiasArgs & a = *(const AddBiasArgs *) __b5;
    const float * B = (const float *) __b8;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint t = blockIdx.y;
    if (i < a.dim && t < a.ntok) {
        const uint mode = a.mode_off & 3u;
        if (mode != 0u) {
            const uint gt = t + (a.mode_off >> 2);
            if (mode == 1u) {
                uint word = (gt < 32u) ? a.mask_lo : a.mask_hi;
                if (((word >> (gt & 31u)) & 1u) == 0u) return;
            } else {
                const uint * bits = (const uint *) __b9;
                if (((bits[gt >> 5] >> (gt & 31u)) & 1u) == 0u) return;
            }
        }
        A[(ulong) t * a.tstride + a.out_off + i] += B[a.bias_off + i];
    }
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
