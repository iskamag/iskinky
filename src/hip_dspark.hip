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
        const uint nb = a.K >> 5;
        for (uint b = lane; b < nb; b += 32u) {
            const uchar * blk = wrow + (ulong) b * 34u;
            const float wd = (float) (*(const h16 *) blk);
            int wi[8];
            #pragma unroll
            for (int i = 0; i < 8; i++) wi[i] = *(const int *) (blk + 2 + 4 * i);

            for (uint ti = 0; ti < nt; ti++) {
                const uint t = t0 + ti;
                const signed char * xb = xq + (ulong) t * a.K + (b << 5);
                int isum = 0;
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    isum = __builtin_amdgcn_sdot4(wi[i], *(const int *) (xb + 4 * i), isum, false);
                }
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
// Slots: 0 = K_or_Q (f32), 1 = head_norm_w ([128] f32), 2 = V (f32), 3 = KV (u8), 4 = DsQkRopeKvArgs.
extern "C" __global__ void k_dspark_qk_rope_kv(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4) {
    float * X = (float *) __b0;
    const float * nw = (const float *) __b1;
    const float * V = (const float *) __b2;
    uchar * KV = (uchar *) __b3;
    const DsQkRopeKvArgs & a = *(const DsQkRopeKvArgs *) __b4;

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
    const uint slot = a.is_swa ? (pos_i % DS_SWA_RING) : pos_i;
    if (!a.is_swa && slot >= a.kv_cap) return;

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
// ----------------------------------------------------------------------------
struct DsAttnArgs {
    uint n_blk, ctx_lo, ctx_len, is_swa;
    uint kv_layer_off_bytes;
    float scale;
    uint pad0, pad1;
};

// Grid = (n_blk, DS_NH, 1), block = 128.
// Slots: 0 = Q, 1 = K_blk, 2 = V_blk, 3 = KV, 4 = out, 5 = DsAttnArgs.
extern "C" __global__ void k_dspark_attn(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const float * Q = (const float *) __b0;
    const float * Kb = (const float *) __b1;
    const float * Vb = (const float *) __b2;
    const uchar * KV = (const uchar *) __b3;
    float * out = (float *) __b4;
    const DsAttnArgs & a = *(const DsAttnArgs *) __b5;

    const uint qb = blockIdx.x;
    const uint qh = blockIdx.y;
    const uint tid = threadIdx.x;
    const uint sg = tid >> 5, lane = tid & 31;
    if (qb >= a.n_blk || qh >= DS_NH) return;

    const uint kvh = qh / (DS_NH / DS_NKV);
    const float qv = Q[((ulong) qb * DS_NH + qh) * DS_HD + tid] * a.scale;

    __shared__ float red[4];

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    const uchar * kv_layer = KV + (ulong) a.kv_layer_off_bytes;

    for (uint pos = a.ctx_lo; pos < a.ctx_len; pos++) {
        const uint slot = a.is_swa ? (pos % DS_SWA_RING) : pos;
        const uchar * tok_ptr = kv_layer + (ulong) slot * DS_KV_TOK_STRIDE;
        const uchar * kptr = tok_ptr + (ulong) kvh * DS_KV_HEAD_STRIDE;
        const uchar * vptr = tok_ptr + (ulong) (DS_NKV + kvh) * DS_KV_HEAD_STRIDE;
        const float ksc = *(const float *) (kptr + DS_HD);
        const float vsc = *(const float *) (vptr + DS_HD);
        const float kv = (float) ((const signed char *) kptr)[tid] * ksc;
        const float vv = (float) ((const signed char *) vptr)[tid] * vsc;

        float dot = simd_sum(qv * kv);
        if (lane == 0) red[sg] = dot;
        threadgroup_barrier(0);
        const float score = red[0] + red[1] + red[2] + red[3];

        const float m_new = fmaxf(m, score);
        const float alpha = expf(m - m_new);
        const float p = expf(score - m_new);
        acc = acc * alpha + p * vv;
        l = l * alpha + p;
        m = m_new;
        threadgroup_barrier(0);
    }

    for (uint kb = 0; kb < a.n_blk; kb++) {
        const ulong base = ((ulong) kb * DS_NKV + kvh) * DS_HD + tid;
        const float kv = Kb[base];
        const float vv = Vb[base];

        float dot = simd_sum(qv * kv);
        if (lane == 0) red[sg] = dot;
        threadgroup_barrier(0);
        const float score = red[0] + red[1] + red[2] + red[3];

        const float m_new = fmaxf(m, score);
        const float alpha = expf(m - m_new);
        const float p = expf(score - m_new);
        acc = acc * alpha + p * vv;
        l = l * alpha + p;
        m = m_new;
        threadgroup_barrier(0);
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
// 11. Markov output bias + softcap(base_logits + w2 @ markov + b, 30.0)
// ----------------------------------------------------------------------------
struct DsMarkovLogitsArgs {
    uint n_vocab, base_off;
    float softcap;
    uint pad;
};

// Grid = ((n_vocab + 3) / 4, 1, 1), block = 128 (4 waves -> 4 vocab rows per WG).
// Slots: 0 = markov_w2 (BF16), 1 = markov_w2_b (f32), 2 = markov (f32 [256]),
//        3 = base_logits (f32), 4 = out_logits (f32), 5 = DsMarkovLogitsArgs.
extern "C" __global__ void k_dspark_markov_logits(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const ushort * W2 = (const ushort *) __b0;
    const float * b2 = (const float *) __b1;
    const float * mk = (const float *) __b2;
    const float * base = (const float *) __b3;
    float * out = (float *) __b4;
    const DsMarkovLogitsArgs & a = *(const DsMarkovLogitsArgs *) __b5;

    __shared__ float msh[DS_RANK];
    for (uint i = threadIdx.x; i < DS_RANK; i += 128u) msh[i] = mk[i];
    threadgroup_barrier(0);

    const uint wave = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31;
    const uint row = blockIdx.x * 4u + wave;
    if (row >= a.n_vocab) return;

    const ushort * wr = W2 + (ulong) row * DS_RANK;
    float acc = 0.0f;
    const uint * wr4 = (const uint *) (wr + lane * 8u);
    const float * mp = msh + lane * 8u;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        uint p = wr4[i];
        acc += ds_bf16_f32((ushort) (p & 0xFFFFu)) * mp[2 * i]
             + ds_bf16_f32((ushort) (p >> 16)) * mp[2 * i + 1];
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        float v = base[(ulong) a.base_off + row] + acc + b2[row];
        if (a.softcap > 0.0f) v = a.softcap * tanhf(v / a.softcap);
        out[row] = v;
    }
}

// ----------------------------------------------------------------------------
// 12. Fast 2-stage GPU argmax over [n_vocab] f32 logits (lowest index wins ties)
// ----------------------------------------------------------------------------
struct DsArgmaxArgs {
    uint n_vocab, nparts, out_idx, pad1;
};

// Stage 1: Grid = (nparts, 1, 1), block = 256.
// Slots: 0 = logits (f32), 1 = part_val (f32 [nparts]), 2 = part_idx (u32 [nparts]), 3 = DsArgmaxArgs.
extern "C" __global__ void k_dspark_argmax1(void * __b0, void * __b1, void * __b2, void * __b3) {
    const float * lg = (const float *) __b0;
    float * pv = (float *) __b1;
    uint * pi = (uint *) __b2;
    const DsArgmaxArgs & a = *(const DsArgmaxArgs *) __b3;

    const uint tid = threadIdx.x;
    const uint stride = a.nparts * 256u;
    float bv = -1e38f;
    uint bi = 0u;
    for (uint i = blockIdx.x * 256u + tid; i < a.n_vocab; i += stride) {
        const float v = lg[i];
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    __shared__ float sv[256];
    __shared__ uint si[256];
    sv[tid] = bv;
    si[tid] = bi;
    threadgroup_barrier(0);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            const float ov = sv[tid + s];
            const uint oi = si[tid + s];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        threadgroup_barrier(0);
    }
    if (tid == 0) {
        pv[blockIdx.x] = sv[0];
        pi[blockIdx.x] = si[0];
    }
}

// Stage 2: Grid = (1, 1, 1), block = 128 (nparts <= 128).
// Slots: 0 = part_val, 1 = part_idx, 2 = out_tok (u32 [1]), 3 = DsArgmaxArgs.
extern "C" __global__ void k_dspark_argmax2(void * __b0, void * __b1, void * __b2, void * __b3) {
    const float * pv = (const float *) __b0;
    const uint * pi = (const uint *) __b1;
    uint * out_tok = (uint *) __b2;
    const DsArgmaxArgs & a = *(const DsArgmaxArgs *) __b3;

    const uint tid = threadIdx.x;
    __shared__ float sv[128];
    __shared__ uint si[128];
    if (tid < a.nparts) {
        sv[tid] = pv[tid];
        si[tid] = pi[tid];
    } else {
        sv[tid] = -1e38f;
        si[tid] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(0);
    for (uint s = 64u; s > 0u; s >>= 1) {
        if (tid < s) {
            const float ov = sv[tid + s];
            const uint oi = si[tid + s];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        threadgroup_barrier(0);
    }
    if (tid == 0) out_tok[a.out_idx] = si[0];
}

#endif
