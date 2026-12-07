// Hand-written HIP kernels for Inkling-2-Mini native DSpark speculative drafter
// (3-layer dense block-8 drafter + per-layer ctx_mix KV injection + rank-256 Markov RNN head).
//
// Included by src/hip_spec.hip (compiled into both fp16 and kv8 kernel .so builds).

#ifndef INKLING_HIP_DSPARK_INCLUDED
#define INKLING_HIP_DSPARK_INCLUDED

#define DS_E        2304u
#define DS_FF       9216u
#define DS_NH       24u
#define DS_NKV      8u
#define DS_HD       128u
#define DS_RANK     256u
#define DS_SWA_RING 1056u   // >= 1025 + 8

// Symmetric per-head int8 KV layout for DSpark's 3-layer draft KV cache:
// Each (token, head) stores 128 int8 values + 1 float32 scale = 132 bytes (4-byte aligned).
// K and V are stored side-by-side: [slot][2 (K/V)][NKV][132 B] -> 2112 B / token / layer.
#define DS_KV_HEAD_STRIDE 132u
#define DS_KV_TOK_STRIDE  (2u * DS_NKV * DS_KV_HEAD_STRIDE)

__device__ __forceinline__ float ds_bf16_f32(ushort b) {
    uint u = ((uint) b) << 16;
    return __uint_as_float(u);
}

// ----------------------------------------------------------------------------
// 1. Copy tapped target hidden states (from packed prefill or strided verify)
// ----------------------------------------------------------------------------
struct DsCopyTapsArgs {
    uint ntok, src_off, src_stride, dst_off;
};

// Grid = (ntok, (DS_E + 255) / 256, 1), block = 256.
// Slots: 0 = src (f32), 1 = dst (f32), 2 = DsCopyTapsArgs.
extern "C" __global__ void k_dspark_copy_taps(void * __b0, void * __b1, void * __b2) {
    const float * src = (const float *) __b0;
    float * dst = (float *) __b1;
    const DsCopyTapsArgs & a = *(const DsCopyTapsArgs *) __b2;
    const uint t = blockIdx.x;
    const uint c = blockIdx.y * blockDim.x + threadIdx.x;
    if (t >= a.ntok || c >= DS_E) return;
    dst[(ulong) a.dst_off + (ulong) t * DS_E + c] = src[(ulong) a.src_off + (ulong) t * a.src_stride + c];
}

// ----------------------------------------------------------------------------
// 2. Mix 4 target tap vectors + RMSNorm -> [ntok, DS_E]
// ----------------------------------------------------------------------------
struct DsCtxMixArgs {
    uint ntok, out_off, tap_cap;
    float eps;
};

// Grid = (ntok, 1, 1), block = 256.
// Slots: 0 = taps ([4 * tap_cap * DS_E] f32), 1 = mix_w ([4] f32), 2 = norm_w ([DS_E] f32),
//        3 = out ([ntok * DS_E] f32), 4 = DsCtxMixArgs.
extern "C" __global__ void k_dspark_ctx_mix(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4) {
    const float * taps = (const float *) __b0;
    const float * mw = (const float *) __b1;
    const float * nw = (const float *) __b2;
    float * out = (float *) __b3;
    const DsCtxMixArgs & a = *(const DsCtxMixArgs *) __b4;
    const uint t = blockIdx.x;
    const uint tid = threadIdx.x;
    const uint sg = tid >> 5, lane = tid & 31;
    if (t >= a.ntok) return;

    const float w0 = mw[0], w1 = mw[1], w2 = mw[2], w3 = mw[3];
    const ulong tap_stride = (ulong) a.tap_cap * DS_E;
    const float * p0 = taps + 0 * tap_stride + (ulong) t * DS_E;
    const float * p1 = taps + 1 * tap_stride + (ulong) t * DS_E;
    const float * p2 = taps + 2 * tap_stride + (ulong) t * DS_E;
    const float * p3 = taps + 3 * tap_stride + (ulong) t * DS_E;

    __shared__ float buf[DS_E];
    __shared__ float red[8];

    float ss = 0.0f;
    for (uint c = tid; c < DS_E; c += 256) {
        float v = w0 * p0[c] + w1 * p1[c] + w2 * p2[c] + w3 * p3[c];
        buf[c] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(0);
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; i++) tot += red[i];
        red[0] = rsqrtf(tot / (float) DS_E + a.eps);
    }
    threadgroup_barrier(0);
    const float inv = red[0];
    float * dst = out + (ulong) a.out_off + (ulong) t * DS_E;
    for (uint c = tid; c < DS_E; c += 256) {
        dst[c] = buf[c] * inv * nw[c];
    }
}

// ----------------------------------------------------------------------------
// 3. Build DSpark input block [anchor_normed, mask_0, ..., mask_{k-1}]
// ----------------------------------------------------------------------------
struct DsBuildInpArgs {
    uint emb_lo, emb_hi, row_bytes, ty;
    uint anchor_tok, n_blk;
    float eps;
    uint pad;
};

// Grid = (n_blk, 1, 1), block = 256.
// Slots: 0 = target_W (u8), 1 = tok_norm_w ([DS_E] f32), 2 = mask_embd ([7 * DS_E] f32),
//        3 = out ([n_blk * DS_E] f32), 4 = DsBuildInpArgs.
extern "C" __global__ void k_dspark_build_inp(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4) {
    const uchar * W = (const uchar *) __b0;
    const uchar * tok_norm = (const uchar *) __b1;
    const float * mask = (const float *) __b2;
    float * out = (float *) __b3;
    const DsBuildInpArgs & a = *(const DsBuildInpArgs *) __b4;

    const uint slot = blockIdx.x;
    const uint tid = threadIdx.x;
    if (slot >= a.n_blk) return;

    if (slot == 0u) {
        int tok_id = (int) a.anchor_tok;
        EmbedArgs ea;
        ea.emb_lo = a.emb_lo;
        ea.emb_hi = a.emb_hi;
        ea.row_bytes = a.row_bytes;
        ea.norm_off = 0u;
        ea.out0 = 0u;
        ea.out1 = 0u;
        ea.tok_index = 0u;
        ea.ty = a.ty;
        ea.eps = a.eps;
        k_embed_impl(W, tok_norm, out, ea, &tok_id, 0u, (ushort) tid, (ushort) (tid >> 5), (ushort) (tid & 31));
    } else {
        const float * src = mask + (ulong) (slot - 1u) * DS_E;
        float * dst = out + (ulong) slot * DS_E;
        for (uint c = tid; c < DS_E; c += 256) {
            dst[c] = src[c];
        }
    }
}

// ----------------------------------------------------------------------------
// 4. RMSNorm (with optional residual add) for [ntok, DS_E]
// ----------------------------------------------------------------------------
struct DsRmsNormArgs {
    uint ntok, in_off, out_off, has_res;
    uint res_off;
    float eps;
};

// Grid = (ntok, 1, 1), block = 256.
// Slots: 0 = x (f32, in/out if has_res), 1 = norm_w ([DS_E] f32), 2 = out (f32), 3 = res (f32), 4 = DsRmsNormArgs.
extern "C" __global__ void k_dspark_rmsnorm(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4) {
    float * x = (float *) __b0;
    const float * w = (const float *) __b1;
    float * out = (float *) __b2;
    const float * res = (const float *) __b3;
    const DsRmsNormArgs & a = *(const DsRmsNormArgs *) __b4;
    const uint t = blockIdx.x;
    const uint tid = threadIdx.x;
    const uint sg = tid >> 5, lane = tid & 31;
    if (t >= a.ntok) return;

    __shared__ float red[8];
    float * xp = x + (ulong) a.in_off + (ulong) t * DS_E;
    const float * rp = res + (ulong) a.res_off + (ulong) t * DS_E;
    float ss = 0.0f;
    for (uint c = tid; c < DS_E; c += 256) {
        float v = xp[c];
        if (a.has_res) {
            v += rp[c];
            xp[c] = v;
        }
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(0);
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; i++) tot += red[i];
        red[0] = rsqrtf(tot / (float) DS_E + a.eps);
    }
    threadgroup_barrier(0);
    const float inv = red[0];
    float * dst = out + (ulong) a.out_off + (ulong) t * DS_E;
    for (uint c = tid; c < DS_E; c += 256) {
        dst[c] = xp[c] * inv * w[c];
    }
}

// ----------------------------------------------------------------------------
// 5. Quantize [ntok, K] f32 -> q8_0 activations (i8 + per-32 f32 scale)
// ----------------------------------------------------------------------------
struct DsQuantI8Args {
    uint ntok, K, in_off, pad;
};

// Grid = (ntok, K / 32, 1), block = 32.
// Slots: 0 = x (f32), 1 = xq (i8), 2 = xd (f32), 3 = DsQuantI8Args.
extern "C" __global__ void k_dspark_quant_i8(void * __b0, void * __b1, void * __b2, void * __b3) {
    const float * x = (const float *) __b0;
    signed char * xq = (signed char *) __b1;
    float * xd = (float *) __b2;
    const DsQuantI8Args & a = *(const DsQuantI8Args *) __b3;
    const uint t = blockIdx.x;
    const uint b = blockIdx.y;
    const uint lane = threadIdx.x;
    const uint nb = a.K >> 5;
    if (t >= a.ntok || b >= nb) return;

    const float v = x[(ulong) a.in_off + (ulong) t * a.K + (b << 5) + lane];
    const float mx = simd_max(fabsf(v));
    const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
    if (lane == 0) xd[(ulong) t * nb + b] = mx > 0.0f ? (mx / 127.0f) : 0.0f;
    xq[(ulong) t * a.K + (b << 5) + lane] = (signed char) min(max(__float2int_rn(v * inv), -127), 127);
}

// ----------------------------------------------------------------------------
// 6. Multi-token Q8_0 dp4a GEMM (also supports Q6_K/F16/BF16 for shared lm_head)
//    [ntok, K] x [N, K]^T -> [ntok, N] f32
// ----------------------------------------------------------------------------
struct DsMmArgs {
    uint ntok, N, K, out_off;
    uint out_stride, add_res, res_off, wtype;
    uint w_lo, w_hi, row_bytes, in_off;
};

// Grid = ((N + 3) / 4, (ntok + 7) / 8, 1), block = 128 (4 waves -> 4 output rows per WG).
// Slots: 0 = W (bytes), 1 = x_f32 (f32), 2 = xq (i8), 3 = xd (f32), 4 = out (f32), 5 = res (f32), 6 = DsMmArgs.
extern "C" __global__ void k_dspark_mm(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6) {
    const uchar * W_base = (const uchar *) __b0;
    const float * xf = (const float *) __b1;
    const signed char * xq = (const signed char *) __b2;
    const float * xd = (const float *) __b3;
    float * out = (float *) __b4;
    const float * res = (const float *) __b5;
    const DsMmArgs & a = *(const DsMmArgs *) __b6;

    const uint wave = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31;
    const uint row = blockIdx.x * 4u + wave;
    if (row >= a.N) return;

    const uint t0 = blockIdx.y * 8u;
    const uint nt = min(8u, a.ntok - t0);
    const ulong w_off = ((ulong) a.w_hi << 32) | (ulong) a.w_lo;
    const uchar * wrow = W_base + w_off + (ulong) row * (ulong) a.row_bytes;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    if (a.wtype == 8u) {
        // Fast Q8_0 dp4a: reads each 34-byte weight block ONCE across all nt <= 8 tokens!
        // Constant-bound #pragma unroll keeps acc[8] in registers (no VGPR indexing/spill).
        const uint nb = a.K >> 5;
        #pragma unroll 2
        for (uint b = lane; b < nb; b += 32u) {
            const uchar * blk = wrow + (ulong) b * 34u;
            const float wd = (float) (*(const h16 *) blk);
            const int w0 = *(const int *) (blk +  2), w1 = *(const int *) (blk +  6);
            const int w2 = *(const int *) (blk + 10), w3 = *(const int *) (blk + 14);
            const int w4 = *(const int *) (blk + 18), w5 = *(const int *) (blk + 22);
            const int w6 = *(const int *) (blk + 26), w7 = *(const int *) (blk + 30);

            #pragma unroll
            for (uint ti = 0; ti < 8u; ti++) {
                if (ti >= nt) break;
                const uint t = t0 + ti;
                const signed char * xb = xq + (ulong) t * a.K + (b << 5);
                int isum = 0;
                isum = __builtin_amdgcn_sdot4(w0, *(const int *) (xb +  0), isum, false);
                isum = __builtin_amdgcn_sdot4(w1, *(const int *) (xb +  4), isum, false);
                isum = __builtin_amdgcn_sdot4(w2, *(const int *) (xb +  8), isum, false);
                isum = __builtin_amdgcn_sdot4(w3, *(const int *) (xb + 12), isum, false);
                isum = __builtin_amdgcn_sdot4(w4, *(const int *) (xb + 16), isum, false);
                isum = __builtin_amdgcn_sdot4(w5, *(const int *) (xb + 20), isum, false);
                isum = __builtin_amdgcn_sdot4(w6, *(const int *) (xb + 24), isum, false);
                isum = __builtin_amdgcn_sdot4(w7, *(const int *) (xb + 28), isum, false);
                acc[ti] += wd * xd[(ulong) t * nb + b] * (float) isum;
            }
        }
    } else if (a.wtype == 14u) {
        // Q6_K fallback (e.g. Q4_K_M target output.weight)
        const uint nb = a.K >> 8;
        const uchar * wp[1] = { wrow };
        for (uint ti = 0; ti < nt; ti++) {
            const uint t = t0 + ti;
            float s[1] = { 0.0f };
            dot_q6k_w<1>(wp, (int) nb, xf + (ulong) a.in_off + (ulong) t * a.K, lane, s);
            acc[ti] = s[0];
        }
    } else if (a.wtype == 1u) {
        // F16 fallback
        const h16 * wh = (const h16 *) wrow;
        for (uint k = lane; k < a.K; k += 32u) {
            const float wv = (float) wh[k];
            for (uint ti = 0; ti < nt; ti++) {
                acc[ti] += wv * xf[(ulong) a.in_off + (ulong) (t0 + ti) * a.K + k];
            }
        }
    } else {
        // BF16 fallback
        const ushort * wb = (const ushort *) wrow;
        for (uint k = lane; k < a.K; k += 32u) {
            const float wv = ds_bf16_f32(wb[k]);
            for (uint ti = 0; ti < nt; ti++) {
                acc[ti] += wv * xf[(ulong) a.in_off + (ulong) (t0 + ti) * a.K + k];
            }
        }
    }

    for (uint ti = 0; ti < nt; ti++) {
        float s = simd_sum(acc[ti]);
        if (lane == 0) {
            const uint t = t0 + ti;
            ulong oidx = (ulong) a.out_off + (ulong) t * a.out_stride + row;
            if (a.add_res) s += res[(ulong) a.res_off + (ulong) t * a.out_stride + row];
            out[oidx] = s;
        }
    }
}

// ----------------------------------------------------------------------------
// 6b. Fused Q8_0 FFN gate + up + SwiGLU:
//     Reads `xq`/`xd` ONCE per 32-value block for both `W_gate` and `W_up`,
//     computes `silu(gate) * up` in registers, writes directly to `out`.
//     Replaces 3 dispatches (`mm(gate)` + `mm(up)` + `swiglu`) & eliminates `up_buf` DRAM traffic.
// ----------------------------------------------------------------------------
struct DsGateUpArgs {
    uint ntok, N, K, row_bytes;
};

// Grid = ((N + 3) / 4, (ntok + 7) / 8, 1), block = 128 (4 waves -> 4 output rows per WG).
// Slots: 0 = W_gate (u8), 1 = W_up (u8), 2 = xq (i8), 3 = xd (f32), 4 = out (f32), 5 = DsGateUpArgs.
extern "C" __global__ void k_dspark_gate_up_swiglu(void * __b0, void * __b1, void * __b2,
                                                    void * __b3, void * __b4, void * __b5) {
    const uchar * Wg = (const uchar *) __b0;
    const uchar * Wu = (const uchar *) __b1;
    const signed char * xq = (const signed char *) __b2;
    const float * xd = (const float *) __b3;
    float * out = (float *) __b4;
    const DsGateUpArgs & a = *(const DsGateUpArgs *) __b5;

    const uint wave = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31;
    const uint row = blockIdx.x * 4u + wave;
    if (row >= a.N) return;

    const uint t0 = blockIdx.y * 8u;
    const uint nt = min(8u, a.ntok - t0);
    const uint nb = a.K >> 5;
    const uchar * wg_row = Wg + (ulong) row * (ulong) a.row_bytes;
    const uchar * wu_row = Wu + (ulong) row * (ulong) a.row_bytes;

    float accg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float accu[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    #pragma unroll 2
    for (uint b = lane; b < nb; b += 32u) {
        const uchar * bg = wg_row + (ulong) b * 34u;
        const uchar * bu = wu_row + (ulong) b * 34u;
        const float wdg = (float) (*(const h16 *) bg);
        const float wdu = (float) (*(const h16 *) bu);
        const int g0 = *(const int *) (bg +  2), g1 = *(const int *) (bg +  6);
        const int g2 = *(const int *) (bg + 10), g3 = *(const int *) (bg + 14);
        const int g4 = *(const int *) (bg + 18), g5 = *(const int *) (bg + 22);
        const int g6 = *(const int *) (bg + 26), g7 = *(const int *) (bg + 30);
        const int u0 = *(const int *) (bu +  2), u1 = *(const int *) (bu +  6);
        const int u2 = *(const int *) (bu + 10), u3 = *(const int *) (bu + 14);
        const int u4 = *(const int *) (bu + 18), u5 = *(const int *) (bu + 22);
        const int u6 = *(const int *) (bu + 26), u7 = *(const int *) (bu + 30);

        #pragma unroll
        for (uint ti = 0; ti < 8u; ti++) {
            if (ti >= nt) break;
            const uint t = t0 + ti;
            const signed char * xb = xq + (ulong) t * a.K + (b << 5);
            const int x0 = *(const int *) (xb +  0), x1 = *(const int *) (xb +  4);
            const int x2 = *(const int *) (xb +  8), x3 = *(const int *) (xb + 12);
            const int x4 = *(const int *) (xb + 16), x5 = *(const int *) (xb + 20);
            const int x6 = *(const int *) (xb + 24), x7 = *(const int *) (xb + 28);
            int sg = 0, su = 0;
            sg = __builtin_amdgcn_sdot4(g0, x0, sg, false); su = __builtin_amdgcn_sdot4(u0, x0, su, false);
            sg = __builtin_amdgcn_sdot4(g1, x1, sg, false); su = __builtin_amdgcn_sdot4(u1, x1, su, false);
            sg = __builtin_amdgcn_sdot4(g2, x2, sg, false); su = __builtin_amdgcn_sdot4(u2, x2, su, false);
            sg = __builtin_amdgcn_sdot4(g3, x3, sg, false); su = __builtin_amdgcn_sdot4(u3, x3, su, false);
            sg = __builtin_amdgcn_sdot4(g4, x4, sg, false); su = __builtin_amdgcn_sdot4(u4, x4, su, false);
            sg = __builtin_amdgcn_sdot4(g5, x5, sg, false); su = __builtin_amdgcn_sdot4(u5, x5, su, false);
            sg = __builtin_amdgcn_sdot4(g6, x6, sg, false); su = __builtin_amdgcn_sdot4(u6, x6, su, false);
            sg = __builtin_amdgcn_sdot4(g7, x7, sg, false); su = __builtin_amdgcn_sdot4(u7, x7, su, false);
            const float xsc = xd[(ulong) t * nb + b];
            accg[ti] += wdg * xsc * (float) sg;
            accu[ti] += wdu * xsc * (float) su;
        }
    }

    for (uint ti = 0; ti < nt; ti++) {
        const float gt = simd_sum(accg[ti]);
        const float up = simd_sum(accu[ti]);
        if (lane == 0) {
            const uint t = t0 + ti;
            out[(ulong) t * a.N + row] = (gt / (1.0f + expf(-gt))) * up;
        }
    }
}

// ----------------------------------------------------------------------------
// 7. Per-head RMSNorm + NeoX RoPE (and optional symmetric i8 draft KV write)
// ----------------------------------------------------------------------------
struct DsQkRopeKvArgs {
    uint ntok, n_heads, pos0, is_kv_write;
    uint kv_cap, is_swa, kv_layer_off_bytes;
    float eps;
    float rope_theta;
    uint pad0, pad1, pad2;
};

// Grid = (ntok, n_heads, 1), block = 128 (4 waves).
// Slots: 0 = K_or_Q (f32), 1 = head_norm_w ([128] f32), 2 = V (f32), 3 = KV (u8), 4 = DsQkRopeKvArgs,
//        5 = ptab (const uint*, paged Layer-1 logical-page -> physical-page table when is_kv_write && !is_swa).
extern "C" __global__ void k_dspark_qk_rope_kv(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    float * X = (float *) __b0;
    const float * nw = (const float *) __b1;
    const float * V = (const float *) __b2;
    uchar * KV = (uchar *) __b3;
    const DsQkRopeKvArgs & a = *(const DsQkRopeKvArgs *) __b4;
    const uint * ptab = (const uint *) __b5;

    const uint t = blockIdx.x;
    const uint h = blockIdx.y;
    const uint tid = threadIdx.x;
    const uint sg = tid >> 5, lane = tid & 31;
    if (t >= a.ntok || h >= a.n_heads) return;

    __shared__ float sh[DS_HD];
    __shared__ float red[4];

    const ulong base = ((ulong) t * a.n_heads + h) * DS_HD;
    const float xv = X[base + tid];
    float ss = simd_sum(xv * xv);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(0);
    if (tid == 0) red[0] = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) DS_HD + a.eps);
    threadgroup_barrier(0);
    sh[tid] = xv * red[0] * nw[tid];
    threadgroup_barrier(0);

    // NeoX split-half RoPE: pair (i, i + 64) for i in 0..64.
    const uint half = DS_HD >> 1;
    const uint i = (tid < half) ? tid : (tid - half);
    const float pos = (float) (a.pos0 + t);
    const float inv_freq = powf(a.rope_theta, -2.0f * (float) i / (float) DS_HD);
    const float ang = pos * inv_freq;
    const float c = cosf(ang), s = sinf(ang);
    const float x0 = sh[i], x1 = sh[i + half];
    const float krot = (tid < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);

    if (!a.is_kv_write) {
        X[base + tid] = krot;
        return;
    }

    const float vval = V[base + tid];
    const float km = simd_max(fabsf(krot));
    const float vm = simd_max(fabsf(vval));
    __shared__ float red_v[4];
    threadgroup_barrier(0);
    if (lane == 0) {
        red[sg] = km;
        red_v[sg] = vm;
    }
    threadgroup_barrier(0);
    const float kmax = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    const float vmax = fmaxf(fmaxf(red_v[0], red_v[1]), fmaxf(red_v[2], red_v[3]));
    const float ksc = kmax > 0.0f ? (kmax / 127.0f) : 0.0f;
    const float vsc = vmax > 0.0f ? (vmax / 127.0f) : 0.0f;
    const float kinv = kmax > 0.0f ? (127.0f / kmax) : 0.0f;
    const float vinv = vmax > 0.0f ? (127.0f / vmax) : 0.0f;

    const uint pos_i = a.pos0 + t;
    if (!a.is_swa && pos_i >= a.kv_cap) return;
    const uint slot = a.is_swa
        ? (pos_i % DS_SWA_RING)
        : (ptab[pos_i >> 5] * 32u + (pos_i & 31u));

    uchar * tok_ptr = KV + (ulong) a.kv_layer_off_bytes + (ulong) slot * DS_KV_TOK_STRIDE;
    uchar * kptr = tok_ptr + (ulong) h * DS_KV_HEAD_STRIDE;
    uchar * vptr = tok_ptr + (ulong) (DS_NKV + h) * DS_KV_HEAD_STRIDE;

    ((signed char *) kptr)[tid] = (signed char) min(max(__float2int_rn(krot * kinv), -127), 127);
    ((signed char *) vptr)[tid] = (signed char) min(max(__float2int_rn(vval * vinv), -127), 127);
    if (tid == 0) {
        *(float *) (kptr + DS_HD) = ksc;
        *(float *) (vptr + DS_HD) = vsc;
    }
}

// ----------------------------------------------------------------------------
// 8. Non-causal block attention over [ctx_lo .. ctx_len) (i8 KV) + [0 .. n_blk) (f32 K/V)
//    GQA-grouped (3 Q-heads/wave) + block-shared (n_blk waves/WG) + wave32 4-dim/lane
//    (ZERO barriers inside KV loop!) + Split-K across ctx_len for O(ctx/32) long-context scaling.
// ----------------------------------------------------------------------------
#define DS_ATTN_MAX_SPLITS  32u
#define DS_ATTN_PART_STRIDE (DS_HD + 2u)

struct DsAttnArgs {
    uint n_blk, ctx_lo, ctx_len, is_swa;
    uint kv_layer_off_bytes;
    float scale;
    uint n_splits, pad1;
};

// Stage 1: Grid = (n_splits, DS_NKV, 1), block = n_blk * 32.
// Slots: 0 = Q, 1 = K_blk, 2 = V_blk, 3 = KV, 4 = out, 5 = part, 6 = DsAttnArgs, 7 = ptab (full layer).
extern "C" __global__ void k_dspark_attn_p1(void * __b0, void * __b1, void * __b2, void * __b3,
                                            void * __b4, void * __b5, void * __b6, void * __b7) {
    const float * Q = (const float *) __b0;
    const float * Kb = (const float *) __b1;
    const float * Vb = (const float *) __b2;
    const uchar * KV = (const uchar *) __b3;
    float * out = (float *) __b4;
    float * part = (float *) __b5;
    const DsAttnArgs & a = *(const DsAttnArgs *) __b6;
    const uint * ptab = (const uint *) __b7;

    const uint sp = blockIdx.x;
    const uint kvh = blockIdx.y;
    const uint qb = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31;
    if (qb >= a.n_blk || kvh >= DS_NKV || sp >= a.n_splits) return;

    const uint qh0 = kvh * 3u;
    const uint d0 = lane * 4u;
    const v4f vq0 = *(const v4f *) (Q + ((ulong) qb * DS_NH + qh0 + 0u) * DS_HD + d0);
    const v4f vq1 = *(const v4f *) (Q + ((ulong) qb * DS_NH + qh0 + 1u) * DS_HD + d0);
    const v4f vq2 = *(const v4f *) (Q + ((ulong) qb * DS_NH + qh0 + 2u) * DS_HD + d0);
    const float q00 = vq0.x * a.scale, q01 = vq0.y * a.scale, q02 = vq0.z * a.scale, q03 = vq0.w * a.scale;
    const float q10 = vq1.x * a.scale, q11 = vq1.y * a.scale, q12 = vq1.z * a.scale, q13 = vq1.w * a.scale;
    const float q20 = vq2.x * a.scale, q21 = vq2.y * a.scale, q22 = vq2.z * a.scale, q23 = vq2.w * a.scale;

    float m0 = -1e30f, l0 = 0.0f, a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f, a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float m2 = -1e30f, l2 = 0.0f, a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;

    const uint ctx_n = (a.ctx_len > a.ctx_lo) ? (a.ctx_len - a.ctx_lo) : 0u;
    const uint chunk = (ctx_n + a.n_splits - 1u) / a.n_splits;
    const uint p_lo = a.ctx_lo + min(sp * chunk, ctx_n);
    const uint p_hi = a.ctx_lo + min((sp + 1u) * chunk, ctx_n);

    const uchar * kv_layer = KV + (ulong) a.kv_layer_off_bytes;

    for (uint pos = p_lo; pos < p_hi; pos++) {
        const uint slot = a.is_swa
            ? (pos % DS_SWA_RING)
            : (ptab[pos >> 5] * 32u + (pos & 31u));
        const uchar * tok_ptr = kv_layer + (ulong) slot * DS_KV_TOK_STRIDE;
        const uchar * kptr = tok_ptr + (ulong) kvh * DS_KV_HEAD_STRIDE;
        const uchar * vptr = tok_ptr + (ulong) (DS_NKV + kvh) * DS_KV_HEAD_STRIDE;
        const float ksc = *(const float *) (kptr + DS_HD);
        const float vsc = *(const float *) (vptr + DS_HD);
        const int kp = *(const int *) (kptr + d0);
        const int vp = *(const int *) (vptr + d0);
        const float k0 = (float) (signed char) (kp);
        const float k1 = (float) (signed char) (kp >> 8);
        const float k2 = (float) (signed char) (kp >> 16);
        const float k3 = (float) (signed char) (kp >> 24);
        const float v0 = (float) (signed char) (vp);
        const float v1 = (float) (signed char) (vp >> 8);
        const float v2 = (float) (signed char) (vp >> 16);
        const float v3 = (float) (signed char) (vp >> 24);

        const float s0 = simd_sum(q00 * k0 + q01 * k1 + q02 * k2 + q03 * k3) * ksc;
        const float mn0 = fmaxf(m0, s0);
        const float al0 = expf(m0 - mn0), pr0 = expf(s0 - mn0), pv0 = pr0 * vsc;
        a00 = a00 * al0 + pv0 * v0; a01 = a01 * al0 + pv0 * v1;
        a02 = a02 * al0 + pv0 * v2; a03 = a03 * al0 + pv0 * v3;
        l0 = l0 * al0 + pr0; m0 = mn0;

        const float s1 = simd_sum(q10 * k0 + q11 * k1 + q12 * k2 + q13 * k3) * ksc;
        const float mn1 = fmaxf(m1, s1);
        const float al1 = expf(m1 - mn1), pr1 = expf(s1 - mn1), pv1 = pr1 * vsc;
        a10 = a10 * al1 + pv1 * v0; a11 = a11 * al1 + pv1 * v1;
        a12 = a12 * al1 + pv1 * v2; a13 = a13 * al1 + pv1 * v3;
        l1 = l1 * al1 + pr1; m1 = mn1;

        const float s2 = simd_sum(q20 * k0 + q21 * k1 + q22 * k2 + q23 * k3) * ksc;
        const float mn2 = fmaxf(m2, s2);
        const float al2 = expf(m2 - mn2), pr2 = expf(s2 - mn2), pv2 = pr2 * vsc;
        a20 = a20 * al2 + pv2 * v0; a21 = a21 * al2 + pv2 * v1;
        a22 = a22 * al2 + pv2 * v2; a23 = a23 * al2 + pv2 * v3;
        l2 = l2 * al2 + pr2; m2 = mn2;
    }

    if (sp == 0u) {
        for (uint kb = 0; kb < a.n_blk; kb++) {
            const ulong base = ((ulong) kb * DS_NKV + kvh) * DS_HD + d0;
            const v4f vk = *(const v4f *) (Kb + base);
            const v4f vv = *(const v4f *) (Vb + base);

            const float s0 = simd_sum(q00 * vk.x + q01 * vk.y + q02 * vk.z + q03 * vk.w);
            const float mn0 = fmaxf(m0, s0);
            const float al0 = expf(m0 - mn0), pr0 = expf(s0 - mn0);
            a00 = a00 * al0 + pr0 * vv.x; a01 = a01 * al0 + pr0 * vv.y;
            a02 = a02 * al0 + pr0 * vv.z; a03 = a03 * al0 + pr0 * vv.w;
            l0 = l0 * al0 + pr0; m0 = mn0;

            const float s1 = simd_sum(q10 * vk.x + q11 * vk.y + q12 * vk.z + q13 * vk.w);
            const float mn1 = fmaxf(m1, s1);
            const float al1 = expf(m1 - mn1), pr1 = expf(s1 - mn1);
            a10 = a10 * al1 + pr1 * vv.x; a11 = a11 * al1 + pr1 * vv.y;
            a12 = a12 * al1 + pr1 * vv.z; a13 = a13 * al1 + pr1 * vv.w;
            l1 = l1 * al1 + pr1; m1 = mn1;

            const float s2 = simd_sum(q20 * vk.x + q21 * vk.y + q22 * vk.z + q23 * vk.w);
            const float mn2 = fmaxf(m2, s2);
            const float al2 = expf(m2 - mn2), pr2 = expf(s2 - mn2);
            a20 = a20 * al2 + pr2 * vv.x; a21 = a21 * al2 + pr2 * vv.y;
            a22 = a22 * al2 + pr2 * vv.z; a23 = a23 * al2 + pr2 * vv.w;
            l2 = l2 * al2 + pr2; m2 = mn2;
        }
    }

    if (a.n_splits == 1u) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const float inv2 = (l2 > 0.0f) ? (1.0f / l2) : 0.0f;
        *(v4f *) (out + ((ulong) qb * DS_NH + qh0 + 0u) * DS_HD + d0) = mk_v4f(a00 * inv0, a01 * inv0, a02 * inv0, a03 * inv0);
        *(v4f *) (out + ((ulong) qb * DS_NH + qh0 + 1u) * DS_HD + d0) = mk_v4f(a10 * inv1, a11 * inv1, a12 * inv1, a13 * inv1);
        *(v4f *) (out + ((ulong) qb * DS_NH + qh0 + 2u) * DS_HD + d0) = mk_v4f(a20 * inv2, a21 * inv2, a22 * inv2, a23 * inv2);
    } else {
        const ulong pbase0 = (((ulong) sp * a.n_blk + qb) * DS_NH + (qh0 + 0u)) * DS_ATTN_PART_STRIDE;
        const ulong pbase1 = (((ulong) sp * a.n_blk + qb) * DS_NH + (qh0 + 1u)) * DS_ATTN_PART_STRIDE;
        const ulong pbase2 = (((ulong) sp * a.n_blk + qb) * DS_NH + (qh0 + 2u)) * DS_ATTN_PART_STRIDE;
        *(v4f *) (part + pbase0 + d0) = mk_v4f(a00, a01, a02, a03);
        *(v4f *) (part + pbase1 + d0) = mk_v4f(a10, a11, a12, a13);
        *(v4f *) (part + pbase2 + d0) = mk_v4f(a20, a21, a22, a23);
        if (lane == 0u) {
            part[pbase0 + DS_HD] = m0; part[pbase0 + DS_HD + 1u] = l0;
            part[pbase1 + DS_HD] = m1; part[pbase1 + DS_HD + 1u] = l1;
            part[pbase2 + DS_HD] = m2; part[pbase2 + DS_HD + 1u] = l2;
        }
    }
}

// Stage 2 (when n_splits > 1): Grid = (n_blk, DS_NH, 1), block = 128.
// Slots: 0 = part, 1 = out, 2 = DsAttnArgs.
extern "C" __global__ void k_dspark_attn_p2(void * __b0, void * __b1, void * __b2) {
    const float * part = (const float *) __b0;
    float * out = (float *) __b1;
    const DsAttnArgs & a = *(const DsAttnArgs *) __b2;

    const uint qb = blockIdx.x;
    const uint qh = blockIdx.y;
    const uint tid = threadIdx.x;
    if (qb >= a.n_blk || qh >= DS_NH) return;

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (uint sp = 0; sp < a.n_splits; sp++) {
        const ulong pbase = (((ulong) sp * a.n_blk + qb) * DS_NH + qh) * DS_ATTN_PART_STRIDE;
        const float ls = part[pbase + DS_HD + 1u];
        if (ls <= 0.0f) continue;
        const float ms = part[pbase + DS_HD];
        const float mn = fmaxf(m, ms);
        const float al = expf(m - mn);
        const float be = expf(ms - mn);
        acc = acc * al + part[pbase + tid] * be;
        l = l * al + ls * be;
        m = mn;
    }

    out[((ulong) qb * DS_NH + qh) * DS_HD + tid] = (l > 0.0f) ? (acc / l) : 0.0f;
}

// ----------------------------------------------------------------------------
// 9. SwiGLU: gate[i] = silu(gate[i]) * up[i]
// ----------------------------------------------------------------------------
struct DsElemArgs {
    uint n, pad0, pad1, pad2;
};

// Grid = ((n + 255) / 256, 1, 1), block = 256.
// Slots: 0 = gate (in/out), 1 = up, 2 = DsElemArgs.
extern "C" __global__ void k_dspark_swiglu(void * __b0, void * __b1, void * __b2) {
    float * g = (float *) __b0;
    const float * u = (const float *) __b1;
    const DsElemArgs & a = *(const DsElemArgs *) __b2;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n) return;
    const float x = g[i];
    g[i] = (x / (1.0f + expf(-x))) * u[i];
}

// ----------------------------------------------------------------------------
// 10. Markov RNN joint projection + gated state update (BF16 [768, 5120])
// ----------------------------------------------------------------------------
struct DsJointRnnArgs {
    uint hidden_off, f_rnn_off, zero_state, prev_tok_idx;
    uint n_vocab, pad0, pad1, pad2;
};

// Grid = (DS_RANK=256, 1, 1), block = 32 (1 wave per r in 0..256).
// Double-buffered state (`state_in` -> `state_out`) prevents cross-block read/write race!
// Reads `w1_table[prev_toks[prev_tok_idx] * DS_RANK + k]` directly from zero-copy pinned Host RAM
// so all K greedy Markov steps chain in ONE command buffer with zero host-GPU round-trips!
// Slots: 0 = joint_proj (BF16), 1 = joint_bias (f32), 2 = state_in (f32 [256]), 3 = state_out (f32 [256]),
//        4 = w1_table (BF16 [n_vocab, 256] pinned host), 5 = hidden (f32), 6 = f_rnn (f32),
//        7 = markov_out (f32 [256]), 8 = DsJointRnnArgs, 9 = prev_toks (u32 [8]).
extern "C" __global__ void k_dspark_joint_rnn(void * __b0, void * __b1, void * __b2, void * __b3,
                                              void * __b4, void * __b5, void * __b6, void * __b7,
                                              void * __b8, void * __b9) {
    const ushort * W = (const ushort *) __b0;
    const float * bias = (const float *) __b1;
    const float * state_in = (const float *) __b2;
    float * state_out = (float *) __b3;
    const ushort * W1_tbl = (const ushort *) __b4;
    const float * hidden_base = (const float *) __b5;
    const float * f_rnn_base = (const float *) __b6;
    float * markov_out = (float *) __b7;
    const DsJointRnnArgs & a = *(const DsJointRnnArgs *) __b8;
    const uint * prev_toks = (const uint *) __b9;

    const uint r = blockIdx.x;
    const uint lane = threadIdx.x;
    if (r >= DS_RANK) return;

    const uint ptok = min(prev_toks[a.prev_tok_idx], a.n_vocab - 1u);
    const ushort * w1_prev = W1_tbl + (ulong) ptok * DS_RANK;
    const float * hid = hidden_base + a.hidden_off;
    const float * frnn = f_rnn_base + a.f_rnn_off;

    const uint K = 2u * DS_RANK + 2u * DS_E; // 5120
    const ushort * w0 = W + (ulong) (r) * K;
    const ushort * w1 = W + (ulong) (r + DS_RANK) * K;
    const ushort * w2 = W + (ulong) (r + 2u * DS_RANK) * K;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    if (!a.zero_state) {
        for (uint k = lane; k < DS_RANK; k += 32u) {
            const float x = state_in[k];
            s0 += ds_bf16_f32(w0[k]) * x;
            s1 += ds_bf16_f32(w1[k]) * x;
            s2 += ds_bf16_f32(w2[k]) * x;
        }
    }
    for (uint k = lane; k < DS_RANK; k += 32u) {
        const float x = ds_bf16_f32(w1_prev[k]);
        const uint kk = DS_RANK + k;
        s0 += ds_bf16_f32(w0[kk]) * x;
        s1 += ds_bf16_f32(w1[kk]) * x;
        s2 += ds_bf16_f32(w2[kk]) * x;
    }
    for (uint k = lane; k < DS_E; k += 32u) {
        const float x = hid[k];
        const uint kk = 2u * DS_RANK + k;
        s0 += ds_bf16_f32(w0[kk]) * x;
        s1 += ds_bf16_f32(w1[kk]) * x;
        s2 += ds_bf16_f32(w2[kk]) * x;
    }
    for (uint k = lane; k < DS_E; k += 32u) {
        const float x = frnn[k];
        const uint kk = 2u * DS_RANK + DS_E + k;
        s0 += ds_bf16_f32(w0[kk]) * x;
        s1 += ds_bf16_f32(w1[kk]) * x;
        s2 += ds_bf16_f32(w2[kk]) * x;
    }

    s0 = simd_sum(s0);
    s1 = simd_sum(s1);
    s2 = simd_sum(s2);
    if (lane == 0) {
        const float gate = 1.0f / (1.0f + expf(-(s0 + bias[r])));
        const float cand = tanhf(s1 + bias[r + DS_RANK]);
        const float st_old = a.zero_state ? 0.0f : state_in[r];
        state_out[r] = cand + gate * (st_old - cand);
        markov_out[r] = tanhf(s2 + bias[r + 2u * DS_RANK]);
    }
}

// ----------------------------------------------------------------------------
// 11. Persistent fused Markov logits + online-softmax argmax1:
//     `markov_w2` is symmetric per-row int8 (260 B/row). Launching 128 blocks x 256 threads
//     quantizes `markov[256]` only 128 times (vs 50,256x), fuses argmax1 directly in registers,
//     and skips writing `step_logits` in greedy mode (`write_logits == 0`, -8 MB DRAM/round).
// ----------------------------------------------------------------------------
#define DS_W2_ROW_BYTES (DS_RANK + 4u)

struct DsMarkovLogitsArgs {
    uint n_vocab, base_off;
    float softcap;
    uint write_logits;
};

// Grid = (128, 1, 1), block = 256 (8 waves/WG -> 1024 waves total).
// Slots: 0 = markov_w2_i8, 1 = markov_w2_b, 2 = markov (f32 [256]), 3 = base_logits (f32),
//        4 = out_logits (f32, written iff write_logits != 0), 5 = DsMarkovLogitsArgs,
//        6 = part_val (f32 [128]), 7 = part_idx (u32 [128]), 8 = part_z (f32 [128]).
extern "C" __global__ void k_dspark_markov_logits(void * __b0, void * __b1, void * __b2,
                                                  void * __b3, void * __b4, void * __b5,
                                                  void * __b6, void * __b7, void * __b8) {
    const uchar * W2 = (const uchar *) __b0;
    const float * b2 = (const float *) __b1;
    const float * mk = (const float *) __b2;
    const float * base = (const float *) __b3;
    float * out = (float *) __b4;
    const DsMarkovLogitsArgs & a = *(const DsMarkovLogitsArgs *) __b5;
    float * pv = (float *) __b6;
    uint * pi = (uint *) __b7;
    float * pz = (float *) __b8;

    const uint tid = threadIdx.x;
    const uint wave = tid >> 5;
    const uint lane = tid & 31;

    __shared__ signed char mq[DS_RANK];
    __shared__ float red[8];
    const float mv = mk[tid];
    const float wm = simd_max(fabsf(mv));
    if (lane == 0) red[wave] = wm;
    threadgroup_barrier(0);
    float mmax = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; w++) mmax = fmaxf(mmax, red[w]);
    const float msc = (mmax > 0.0f) ? (mmax / 127.0f) : 0.0f;
    const float minv = (mmax > 0.0f) ? (127.0f / mmax) : 0.0f;
    mq[tid] = (signed char) min(max(__float2int_rn(mv * minv), -127), 127);
    threadgroup_barrier(0);

    const int m0 = *(const int *) (mq + lane * 8u);
    const int m1 = *(const int *) (mq + lane * 8u + 4u);
    const uint stride = gridDim.x * 8u;
    float bv = -1e38f;
    uint bi = 0u;
    float bz = 0.0f;

    for (uint row = blockIdx.x * 8u + wave; row < a.n_vocab; row += stride) {
        const uchar * wr = W2 + (ulong) row * DS_W2_ROW_BYTES;
        const float wsc = *(const float *) (wr + DS_RANK);
        const int * w4 = (const int *) (wr + lane * 8u);
        int isum = __builtin_amdgcn_sdot4(w4[0], m0, 0, false);
        isum = __builtin_amdgcn_sdot4(w4[1], m1, isum, false);
        const float acc = simd_sum((float) isum) * (wsc * msc);
        if (lane == 0) {
            float v = base[(ulong) a.base_off + row] + acc + b2[row];
            if (a.softcap > 0.0f) v = a.softcap * tanhf(v / a.softcap);
            if (a.write_logits) out[row] = v;
            if (v > bv || (v == bv && row < bi)) {
                bz = (v - bv < 12.0f) ? (bz * __expf(bv - v) + 1.0f) : 1.0f;
                bv = v;
                bi = row;
            } else if (bv - v < 12.0f) {
                bz += __expf(v - bv);
            }
        }
    }

    __shared__ float sv[8];
    __shared__ uint si[8];
    __shared__ float sz[8];
    if (lane == 0) {
        sv[wave] = bv;
        si[wave] = bi;
        sz[wave] = bz;
    }
    threadgroup_barrier(0);
    if (tid == 0) {
        float tv = sv[0];
        uint ti = si[0];
        float tz = sz[0];
        for (int w = 1; w < 8; w++) {
            const float ov = sv[w];
            const uint oi = si[w];
            const float oz = sz[w];
            const float mx = fmaxf(tv, ov);
            const float z = ((mx - tv < 12.0f) ? (tz * __expf(tv - mx)) : 0.0f)
                          + ((mx - ov < 12.0f) ? (oz * __expf(ov - mx)) : 0.0f);
            if (ov > tv || (ov == tv && oi < ti)) {
                tv = ov;
                ti = oi;
            }
            tz = z;
        }
        pv[blockIdx.x] = tv;
        pi[blockIdx.x] = ti;
        pz[blockIdx.x] = tz;
    }
}

#define DS_MK_MAX_B 16u

struct DsMarkovBatchArgs {
    uint n_vocab, n_items;
    float softcap;
    uint nparts;
    uint mk_off[DS_MK_MAX_B];
    uint base_off[DS_MK_MAX_B];
    uint out_idx[DS_MK_MAX_B];
};

// Batched rank-256 Markov logits + online argmax/Z across up to `DS_MK_MAX_B` (16) streams in ONE
// pass over `markov_w2` (52 MiB int8 -> up to 16x bandwidth savings at B=16..40!).
// Grid = (nparts, 1, 1), block = 256 (8 waves/WG).
// Slots: 0 = markov_w2_i8, 1 = markov_w2_b, 2 = markov_buf ([B][256] f32), 3 = base_logits,
//        4 = DsMarkovBatchArgs, 5 = pv ([B][nparts]), 6 = pi ([B][nparts]), 7 = pz ([B][nparts]).
extern "C" __global__ void k_dspark_markov_logits_b(void * __b0, void * __b1, void * __b2,
                                                    void * __b3, void * __b4, void * __b5,
                                                    void * __b6, void * __b7) {
    const uchar * W2 = (const uchar *) __b0;
    const float * b2 = (const float *) __b1;
    const float * mk_all = (const float *) __b2;
    const float * base = (const float *) __b3;
    const DsMarkovBatchArgs & a = *(const DsMarkovBatchArgs *) __b4;
    float * pv_all = (float *) __b5;
    uint * pi_all = (uint *) __b6;
    float * pz_all = (float *) __b7;

    const uint nb = min(a.n_items, DS_MK_MAX_B);
    if (nb == 0u) return;
    const uint tid = threadIdx.x;
    const uint wave = tid >> 5;
    const uint lane = tid & 31u;

    __shared__ signed char mq[DS_MK_MAX_B][DS_RANK];
    __shared__ float msc[DS_MK_MAX_B];
    __shared__ float red[8];

    for (uint b = 0u; b < nb; b++) {
        const float mv = mk_all[a.mk_off[b] + tid];
        const float wm = simd_max(fabsf(mv));
        if (lane == 0u) red[wave] = wm;
        threadgroup_barrier(0);
        float mmax = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++) mmax = fmaxf(mmax, red[w]);
        const float sc = (mmax > 0.0f) ? (mmax / 127.0f) : 0.0f;
        const float inv = (mmax > 0.0f) ? (127.0f / mmax) : 0.0f;
        mq[b][tid] = (signed char) min(max(__float2int_rn(mv * inv), -127), 127);
        if (tid == 0u) msc[b] = sc;
        threadgroup_barrier(0);
    }

    int m0[DS_MK_MAX_B], m1[DS_MK_MAX_B];
    float bv[DS_MK_MAX_B], bz[DS_MK_MAX_B];
    uint bi[DS_MK_MAX_B];
    for (uint b = 0u; b < nb; b++) {
        m0[b] = *(const int *) (mq[b] + lane * 8u);
        m1[b] = *(const int *) (mq[b] + lane * 8u + 4u);
        bv[b] = -1e38f;
        bi[b] = 0u;
        bz[b] = 0.0f;
    }

    const uint stride = gridDim.x * 8u;
    for (uint row = blockIdx.x * 8u + wave; row < a.n_vocab; row += stride) {
        const uchar * wr = W2 + (ulong) row * DS_W2_ROW_BYTES;
        const float wsc = *(const float *) (wr + DS_RANK);
        const int * w4 = (const int *) (wr + lane * 8u);
        const int w0 = w4[0], w1 = w4[1];
        const float bias_r = (lane == 0u) ? b2[row] : 0.0f;
        for (uint b = 0u; b < nb; b++) {
            int isum = __builtin_amdgcn_sdot4(w0, m0[b], 0, false);
            isum = __builtin_amdgcn_sdot4(w1, m1[b], isum, false);
            const float acc = simd_sum((float) isum) * (wsc * msc[b]);
            if (lane == 0u) {
                float v = base[(ulong) a.base_off[b] + row] + acc + bias_r;
                if (a.softcap > 0.0f) v = a.softcap * tanhf(v / a.softcap);
                if (v > bv[b] || (v == bv[b] && row < bi[b])) {
                    bz[b] = (v - bv[b] < 12.0f) ? (bz[b] * __expf(bv[b] - v) + 1.0f) : 1.0f;
                    bv[b] = v;
                    bi[b] = row;
                } else if (bv[b] - v < 12.0f) {
                    bz[b] += __expf(v - bv[b]);
                }
            }
        }
    }

    __shared__ float sv[8];
    __shared__ uint si[8];
    __shared__ float sz[8];
    for (uint b = 0u; b < nb; b++) {
        if (lane == 0u) {
            sv[wave] = bv[b];
            si[wave] = bi[b];
            sz[wave] = bz[b];
        }
        threadgroup_barrier(0);
        if (tid == 0u) {
            float tv = sv[0];
            uint ti = si[0];
            float tz = sz[0];
            for (int w = 1; w < 8; w++) {
                const float ov = sv[w];
                const uint oi = si[w];
                const float oz = sz[w];
                const float mx = fmaxf(tv, ov);
                const float z = ((mx - tv < 12.0f) ? (tz * __expf(tv - mx)) : 0.0f)
                              + ((mx - ov < 12.0f) ? (oz * __expf(ov - mx)) : 0.0f);
                if (ov > tv || (ov == tv && oi < ti)) {
                    tv = ov;
                    ti = oi;
                }
                tz = z;
            }
            const ulong off = (ulong) a.out_idx[b] * a.nparts + blockIdx.x;
            pv_all[off] = tv;
            pi_all[off] = ti;
            pz_all[off] = tz;
        }
        threadgroup_barrier(0);
    }
}

// ----------------------------------------------------------------------------
// 12. Fast 2-stage GPU argmax + online-softmax top-1 probability over [n_vocab] f32 logits
//     (lowest index wins ties; skips expf when bv - v >= 12.0f -> <1 us overhead)
// ----------------------------------------------------------------------------
struct DsArgmaxArgs {
    uint n_vocab, nparts, out_idx, pad1;
};

// Stage 1: Grid = (nparts, 1, 1), block = 256.
// Slots: 0 = logits (f32), 1 = part_val (f32 [nparts]), 2 = part_idx (u32 [nparts]),
//        3 = part_z (f32 [nparts]), 4 = DsArgmaxArgs.
extern "C" __global__ void k_dspark_argmax1(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4) {
    const float * lg = (const float *) __b0;
    float * pv = (float *) __b1;
    uint * pi = (uint *) __b2;
    float * pz = (float *) __b3;
    const DsArgmaxArgs & a = *(const DsArgmaxArgs *) __b4;

    const uint tid = threadIdx.x;
    const uint stride = a.nparts * 256u;
    float bv = -1e38f;
    uint bi = 0u;
    float bz = 0.0f;
    for (uint i = blockIdx.x * 256u + tid; i < a.n_vocab; i += stride) {
        const float v = lg[i];
        if (v > bv || (v == bv && i < bi)) {
            bz = (v - bv < 12.0f) ? (bz * __expf(bv - v) + 1.0f) : 1.0f;
            bv = v;
            bi = i;
        } else if (bv - v < 12.0f) {
            bz += __expf(v - bv);
        }
    }
    __shared__ float sv[256];
    __shared__ uint si[256];
    __shared__ float sz[256];
    sv[tid] = bv;
    si[tid] = bi;
    sz[tid] = bz;
    threadgroup_barrier(0);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            const float ov = sv[tid + s];
            const uint oi = si[tid + s];
            const float oz = sz[tid + s];
            const float mx = fmaxf(sv[tid], ov);
            const float z = ((mx - sv[tid] < 12.0f) ? (sz[tid] * __expf(sv[tid] - mx)) : 0.0f)
                          + ((mx - ov < 12.0f) ? (oz * __expf(ov - mx)) : 0.0f);
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
            sz[tid] = z;
        }
        threadgroup_barrier(0);
    }
    if (tid == 0) {
        pv[blockIdx.x] = sv[0];
        pi[blockIdx.x] = si[0];
        pz[blockIdx.x] = sz[0];
    }
}

// Stage 2: Grid = (1, 1, 1), block = 128 (nparts <= 128).
// Slots: 0 = part_val, 1 = part_idx, 2 = part_z, 3 = out_tok (u32 [8]), 4 = out_prob (f32 [8]), 5 = DsArgmaxArgs.
extern "C" __global__ void k_dspark_argmax2(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const float * pv = (const float *) __b0;
    const uint * pi = (const uint *) __b1;
    const float * pz = (const float *) __b2;
    uint * out_tok = (uint *) __b3;
    float * out_prob = (float *) __b4;
    const DsArgmaxArgs & a = *(const DsArgmaxArgs *) __b5;

    const uint tid = threadIdx.x;
    __shared__ float sv[128];
    __shared__ uint si[128];
    __shared__ float sz[128];
    if (tid < a.nparts) {
        sv[tid] = pv[tid];
        si[tid] = pi[tid];
        sz[tid] = pz[tid];
    } else {
        sv[tid] = -1e38f;
        si[tid] = 0xFFFFFFFFu;
        sz[tid] = 0.0f;
    }
    threadgroup_barrier(0);
    for (uint s = 64u; s > 0u; s >>= 1) {
        if (tid < s) {
            const float ov = sv[tid + s];
            const uint oi = si[tid + s];
            const float oz = sz[tid + s];
            const float mx = fmaxf(sv[tid], ov);
            const float z = ((mx - sv[tid] < 12.0f) ? (sz[tid] * __expf(sv[tid] - mx)) : 0.0f)
                          + ((mx - ov < 12.0f) ? (oz * __expf(ov - mx)) : 0.0f);
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
            sz[tid] = z;
        }
        threadgroup_barrier(0);
    }
    if (tid == 0) {
        ((float *) __b0)[0] = sv[0];
        out_tok[a.out_idx] = si[0];
        out_prob[a.out_idx] = (sz[0] > 0.0f) ? (1.0f / sz[0]) : 0.0f;
    }
}

// ----------------------------------------------------------------------------
// 13. Fast GPU top-candidate filter for stochastic Markov sampling
//     Collects all vocab entries within `margin` of global max_val[0] (usually <256 of 200k),
//     eliminating 4 MB/round PCIe copies and 1M-float CPU scans during stochastic drafting.
// ----------------------------------------------------------------------------
struct DsTopCandArgs {
    uint n_vocab, max_out;
    float margin;
    uint pad;
};

// Grid = (128, 1, 1), block = 256.
// Slots: 0 = logits (f32), 1 = max_val (f32 [1]), 2 = cand_idx (u32 [max_out]),
//        3 = cand_val (f32 [max_out]), 4 = cand_cnt (u32 [1]), 5 = DsTopCandArgs.
extern "C" __global__ void k_dspark_top_cand(void * __b0, void * __b1, void * __b2,
                                             void * __b3, void * __b4, void * __b5) {
    const float * lg = (const float *) __b0;
    const float * max_val = (const float *) __b1;
    uint * cand_idx = (uint *) __b2;
    float * cand_val = (float *) __b3;
    uint * cand_cnt = (uint *) __b4;
    const DsTopCandArgs & a = *(const DsTopCandArgs *) __b5;

    const float thresh = max_val[0] - a.margin;
    const uint stride = gridDim.x * 256u;
    for (uint i = blockIdx.x * 256u + threadIdx.x; i < a.n_vocab; i += stride) {
        const float v = lg[i];
        if (v >= thresh) {
            const uint pos = atomicAdd(cand_cnt, 1u);
            if (pos < a.max_out) {
                cand_idx[pos] = i;
                cand_val[pos] = v;
            }
        }
    }
}

#endif
