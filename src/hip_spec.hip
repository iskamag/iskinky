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
    uint is_kv4, save_hist, hist_slot, slice0;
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

    const float rsign = (a.is_kv4 == 1u) ? kv4_rademacher_sign(a.slot, g, tid) : 1.0f;

    for (uint b = 0; b < a.ntok; b++) {
        const uint sb = a.slice0 + b;
        const float * Ab = A + (ulong) sb * a.tstride;
        const float x = Ab[x_off + c];
        if (a.save_hist) {
            const ulong hbase = ((ulong) a.hist_slot * SPEC_MAX_T + sb) * SPEC_NCH;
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
        const float sm = simd_max(fabsf(vx));
        if (lane == 0) {
            red[sg][0] = s2;
            red[sg][1] = sm;
        }
        threadgroup_barrier(0);
        const float tot = red[0][0] + red[1][0] + red[2][0] + red[3][0];
        const float f = is_v ? rsqrt(tot / HD + 1e-6f) : clamp(QK_CLIP / (sqrt(tot) + 1e-6f), 0.0f, 1.0f);
        const float val = vx * f;

        const uint pos = a.pos0 + b;
        const uint page = pos / KV_PAGE, off = pos % KV_PAGE;
        const uint pid = ptab[pg_index(page, a.pt_wrap)];

        if (a.is_kv4 >= 2u) {
            const uint kivi_bits = (a.is_kv4 >> 2) & 3u;
            const uint n_slots = (a.is_kv4 >> 4) & 0xFFu;
            const uint seq = a.is_kv4 >> 12;
            const uint trow = pos - (a.pos0 & ~31u);
            const uint ck = kivi_kv8_code(max(max(red[0][1], red[1][1]), max(red[2][1], red[3][1])) * f);
            const float sk = kivi_kv8_scale(ck);
            kivi_tail_row_ptr((uchar *) __b3, n_slots, a.n_pages, kivi_bits, seq, a.slot, is_v, g, trow)[tid]
                = (signed char) (int) kivi_kv8_quant(val, sk, ck, tid);
        } else if (a.is_kv4 == 1u) {
            const float vr = kv4_wht128_tg(val * rsign, tid, sg, lane, wsh);
            __shared__ float r4[4];
            uchar * blk = kv4_blk_ptr((uchar *) __b3, a.n_pages, pid, a.slot, is_v, g);
            kv4_pack_row(vr, (uint *) (blk + off * 64u), ((float *) (blk + KV4_BLK_WORDS_B)) + off, tid, sg, lane, r4);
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
    uint save_hist, hist_slot, hist_ch_off, pad0, slice0;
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
        const uint sb = a.slice0 + b;
        float * Ab = A + (ulong) sb * a.tstride;
        float y;
        if (a.pad0 != 0u) {
            const float * dp = A + a.pad0 + (ulong) sb * (TOPK * E) + row;
            y = ((dp[0 * E] + dp[1 * E]) + (dp[2 * E] + dp[3 * E]))
              + ((dp[4 * E] + dp[5 * E]) + (dp[6 * E] + dp[7 * E]));
        } else {
            y = Ab[a.in_off + row];
        }
        if (a.save_hist) {
            HIST[((ulong) a.hist_slot * SPEC_MAX_T + sb) * SPEC_NCH + a.hist_ch_off + row] = y;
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
    uint cs_base, acc, n_total, slice0;
    uint hist_stride, pad0, pad1, pad2;
};

struct VerifyHistSlabArgs {
    uint hist_slot, hist_stride, total_t, src_off;
    uint ch_off, n_ch, pad0, pad1;
};

// Save one contiguous `[total_t, n_ch]` conv-input slab (K, V, WO, or FFN) from BArena `A[src_off]`
// into `HIST[hist_slot][0..total_t][ch_off..ch_off+n_ch]` for exact wide-verify CS rollback.
// Grid = ((n_ch + 255) / 256, total_t, 1), block = 256. Slot 2 = A, 5 = VerifyHistSlabArgs, 8 = HIST.
extern "C" __global__ void k_verify_hist_save_slab(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                                   void * __b6, void * __b7, void * __b8) {
    const float * A = (const float *) __b2;
    const VerifyHistSlabArgs & a = *(const VerifyHistSlabArgs *) __b5;
    float * HIST = (float *) __b8;
    const uint c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint t = blockIdx.y;
    if (c < a.n_ch && t < a.total_t) {
        const ulong dst = ((ulong) a.hist_slot * a.hist_stride + t) * SPEC_NCH + a.ch_off + c;
        HIST[dst] = A[(ulong) a.src_off + (ulong) t * a.n_ch + c];
    }
}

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

struct CopyRowsF32Args {
    uint src_off, src_stride, dst_off, dim, rows, pad;
};

// Strided row gather for the dev probe: dst[dst_off + r*dim + i] = src[src_off + r*src_stride + i].
// Rows land packed, so one contiguous host read flushes a whole tap. `src_stride = 0` broadcasts row 0
// (single-token decode steps). Grid = ((dim + 255) / 256, rows, 1), block = 256. Slot 2 = dst,
// 5 = CopyRowsF32Args, 8 = src.
extern "C" __global__ void k_copy_rows_f32(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                           void * __b6, void * __b7, void * __b8) {
    float * dst = (float *) __b2;
    const float * src = (const float *) __b8;
    const CopyRowsF32Args & a = *(const CopyRowsF32Args *) __b5;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint r = blockIdx.y;
    if (i < a.dim && r < a.rows) dst[a.dst_off + r * a.dim + i] = src[a.src_off + r * a.src_stride + i];
}

struct ThinkUpdArgs {
    uint ntok, tok_open, n_close, pad;
    uint tok_idx[64];
    uint seq_id[64];
    uint close_toks[12];
};

// GPU-stream-ordered `<|content_thinking|>` state update (pipeline-safe under 2-step greedy/sampled decode).
// Reads TOKS[tok_idx[b]] on the GPU stream after any preceding argmax/sample write, updates state[seq_id[b]],
// and writes the resulting 64-bit mask into bits[0..2] for `k_add_bias_f32` (mode=2).
// Grid = (1, 1, 1), block = 32. Slot 5 = ThinkUpdArgs, 6 = TOKS (i32*), 8 = state (uint*), 9 = bits (uint*).
extern "C" __global__ void k_think_upd(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                       void * __b6, void * __b7, void * __b8, void * __b9) {
    const ThinkUpdArgs & a = *(const ThinkUpdArgs *) __b5;
    const uint * TOKS = (const uint *) __b6;
    uint * state = (uint *) __b8;
    uint * bits = (uint *) __b9;
    if (threadIdx.x == 0) {
        uint mask0 = 0u, mask1 = 0u;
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
            if (st) {
                if (b < 32u) mask0 |= (1u << b);
                else mask1 |= (1u << (b - 32u));
            }
        }
        bits[0] = mask0;
        bits[1] = mask1;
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

// ============================================================================
// `.qualia v2` (`QUALIA02`) steering & self-gating kernels
// ============================================================================

struct TopkStridedArgs {
    uint logits_off, bias_off, sel_off, tstride, ntok;
    float wscale;
    uint pad[2];
};

// Standalone top-k router selection on strided decode/batch/verify arena slices when a
// `RouterLogit` bias or `RouteSoft` gate runs between router matvec and top-k.
// Grid = (ntok, 1, 1), block = 32. Slot 1 = PB, 2 = A, 5 = TopkStridedArgs.
extern "C" __global__ void k_topk_strided(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    const TopkStridedArgs & a = *(const TopkStridedArgs *) __b5;
    const uint t = blockIdx.x;
    if (t >= a.ntok) return;
    topk_sg(A + (ulong) t * a.tstride, PB, a.logits_off, a.bias_off, a.sel_off, a.wscale, (ushort) threadIdx.x);
}

struct RouteSoftArgs {
    uint rlog_off, param_off, gate_off, tstride, ntok, n_exp, pad[2];
};

// Evaluate a `RouteSoft` gate per token:
//   s[t] = max_{j < n_exp} sigmoid(gamma_j * (rlog[t, e_j] - theta_j))
// Param buffer (__b8) stores `n_exp` triples of (uint e, float theta, float gamma) at `param_off`.
// Grid = (ntok, 1, 1), block = 32. Slot 2 = A, 5 = RouteSoftArgs, 8 = params, 9 = gate_vals.
extern "C" __global__ void k_route_soft_mask(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                             void * __b6, void * __b7, void * __b8, void * __b9) {
    const float * A = (const float *) __b2;
    const RouteSoftArgs & a = *(const RouteSoftArgs *) __b5;
    const uint * P = (const uint *) __b8 + a.param_off;
    float * G = (float *) __b9;
    const uint t = blockIdx.x;
    if (t >= a.ntok) return;
    const float * rlog = A + (ulong) t * a.tstride + a.rlog_off;
    float mx = 0.0f;
    for (uint j = threadIdx.x; j < a.n_exp; j += 32u) {
        const uint e = P[j * 3u + 0u];
        const float theta = __uint_as_float(P[j * 3u + 1u]);
        const float gamma = __uint_as_float(P[j * 3u + 2u]);
        const float s = sigm(gamma * (rlog[e] - theta));
        mx = fmaxf(mx, s);
    }
    mx = simd_max(mx);
    if (threadIdx.x == 0u) G[a.gate_off + t] = mx;
}

struct ProbeGateArgs {
    uint in_off, param_off, gate_off, tstride, ntok, dim;
    float theta, gamma;
};

// Evaluate a linear `CtrlProbe` (dim 64) or `ResProbe` (dim 2304) gate per token:
//   s[t] = sigmoid(gamma * (dot(w, x[t]) - theta))
// Grid = (ntok, 1, 1), block = 256. Slot 2 = A, 5 = ProbeGateArgs, 8 = params, 9 = gate_vals.
extern "C" __global__ void k_probe_gate_f32(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                            void * __b6, void * __b7, void * __b8, void * __b9) {
    const float * A = (const float *) __b2;
    const ProbeGateArgs & a = *(const ProbeGateArgs *) __b5;
    const float * W = (const float *) __b8 + a.param_off;
    float * G = (float *) __b9;
    const uint t = blockIdx.x;
    if (t >= a.ntok) return;
    const float * x = A + (ulong) t * a.tstride + a.in_off;
    float acc = 0.0f;
    for (uint i = threadIdx.x; i < a.dim; i += 256u) acc += W[i] * x[i];
    __shared__ float sh[8];
    const float dotv = tg_sum(acc, sh, (ushort)(threadIdx.x >> 5), (ushort)(threadIdx.x & 31u), 8);
    if (threadIdx.x == 0u) G[a.gate_off + t] = sigm(a.gamma * (dotv - a.theta));
}

struct GatedBiasArgs {
    uint out_off, bias_off, gate_off, tstride, ntok, dim, mask_lo, mask_hi, mode_off, pad;
};

// Gated `.qualia` bias injection: A[t * tstride + out_off + i] += G[gate_off + t] * B[bias_off + i],
// with optional `<|content_thinking|>` mask (`mode_off & 3`: 0=none, 1=64-bit inline, 2=bitset in __b9).
// Grid = ((dim + 255) / 256, ntok, 1), block = 256.
// Slot 2 = A, 5 = GatedBiasArgs, 8 = B, 9 = optional think bitset, 10 = gate_vals.
extern "C" __global__ void k_gated_bias_f32(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                            void * __b6, void * __b7, void * __b8, void * __b9, void * __b10) {
    float * A = (float *) __b2;
    const GatedBiasArgs & a = *(const GatedBiasArgs *) __b5;
    const float * B = (const float *) __b8;
    const float * G = (const float *) __b10;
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
        A[(ulong) t * a.tstride + a.out_off + i] += G[a.gate_off + t] * B[a.bias_off + i];
    }
}

struct ScaleF32Args {
    uint out_off, tstride, ntok, dim;
    float scale;
    uint pad[3];
};

// In-place scalar multiply for `.qualia` `CTRLSCALE`: A[t * tstride + out_off + i] *= scale.
// Grid = ((dim + 255) / 256, ntok, 1), block = 256. Slot 2 = A, 5 = ScaleF32Args.
extern "C" __global__ void k_scale_f32(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    float * A = (float *) __b2;
    const ScaleF32Args & a = *(const ScaleF32Args *) __b5;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint t = blockIdx.y;
    if (i < a.dim && t < a.ntok) {
        A[(ulong) t * a.tstride + a.out_off + i] *= a.scale;
    }
}

struct BlendF32Args {
    uint dst_off, src_off, n, pad;
    float a, b, pad2[2];
};

// In-place linear blend for tiled-GEMM --loop-cd pre-LM-head contrast:
// A[dst_off + i] = a * A[dst_off + i] + b * A[src_off + i].
// Grid = ((n + 255) / 256, 1, 1), block = 256. Slot 2 = A, 5 = BlendF32Args.
extern "C" __global__ void k_blend_f32(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    float * A = (float *) __b2;
    const BlendF32Args & args = *(const BlendF32Args *) __b5;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < args.n) {
        A[args.dst_off + i] = args.a * A[args.dst_off + i] + args.b * A[args.src_off + i];
    }
}

struct LowRankArgs {
    uint x_off, a_off, b_off, out_off, tstride, ntok, dim, r, gate_off, has_gate, pad[2];
};

// Low-rank residual adapter (`r <= 64`): out[t] += s * B^T (A x[t]).
// Grid = (ntok, 1, 1), block = 256. Slot 2 = A, 5 = LowRankArgs, 8 = lr_buf, 9 = optional gate_vals.
extern "C" __global__ void k_lowrank_add_f32(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                             void * __b6, void * __b7, void * __b8, void * __b9) {
    float * A = (float *) __b2;
    const LowRankArgs & a = *(const LowRankArgs *) __b5;
    const float * LR = (const float *) __b8;
    const uint t = blockIdx.x;
    if (t >= a.ntok) return;
    const float s = a.has_gate ? ((const float *) __b9)[a.gate_off + t] : 1.0f;
    if (s == 0.0f) return;
    const float * x = A + (ulong) t * a.tstride + a.x_off;
    float * out = A + (ulong) t * a.tstride + a.out_off;
    const float * Amat = LR + a.a_off;
    const float * Bmat = LR + a.b_off;

    __shared__ float tmp[64];
    __shared__ float sh[8];
    const uint tid = threadIdx.x;
    const ushort sg = (ushort)(tid >> 5), lane = (ushort)(tid & 31u);
    for (uint k = 0u; k < a.r; k++) {
        const float * ak = Amat + (ulong) k * a.dim;
        float acc = 0.0f;
        for (uint i = tid; i < a.dim; i += 256u) acc += ak[i] * x[i];
        const float d = tg_sum(acc, sh, sg, lane, 8);
        if (tid == 0u) tmp[k] = d * s;
        __syncthreads();
    }
    for (uint i = tid; i < a.dim; i += 256u) {
        float sum = 0.0f;
        for (uint k = 0u; k < a.r; k++) sum += Bmat[(ulong) k * a.dim + i] * tmp[k];
        out[i] += sum;
    }
}

struct LogitBiasArgs {
    uint logits_off, tstride, ntok, n_pairs;
};

// Sparse pre-softmax additive logit bias: A[t * tstride + logits_off + tok_j] += delta_j.
// Grid = ((n_pairs + 255) / 256, ntok, 1), block = 256. Slot 2 = A, 5 = LogitBiasArgs, 8 = pairs.
extern "C" __global__ void k_add_logit_bias_f32(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                                void * __b6, void * __b7, void * __b8) {
    float * A = (float *) __b2;
    const LogitBiasArgs & a = *(const LogitBiasArgs *) __b5;
    const uint * P = (const uint *) __b8;
    const uint j = blockIdx.x * blockDim.x + threadIdx.x;
    const uint t = blockIdx.y;
    if (j < a.n_pairs && t < a.ntok) {
        const uint tok = P[j * 2u + 0u];
        const float delta = __uint_as_float(P[j * 2u + 1u]);
        A[(ulong) t * a.tstride + a.logits_off + tok] += delta;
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
    const uint hs = a.hist_stride ? a.hist_stride : SPEC_MAX_T;
    for (uint b = 0; b < a.acc; b++) {
        h0 = h1;
        h1 = h2;
        h2 = HIST[((ulong) slot * hs + (a.slice0 + b)) * SPEC_NCH + ch];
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
    const AttnTok & T = paged_attn_tok(B, tok);
    if (blockIdx.x >= T.nsplit - T.sp0) return;
    const uint par = T.par & 1u;
    const uint sm = (T.par >> 8) & 0xFFu;
    const uint seq = sm ? (sm - 1u) : tok;
    const uint * ptab = (const uint *) (par ? __b9 : __b8);
    PagedAttnArgs pa;
    float * Abase = paged_attn_b_setup(A, B, T, tok, pa);
    k_attn_paged_kv4_core<false>(PB, Abase, KV4, ptab + B.pt_base + (ulong) seq * B.pt_stride, nullptr,
                          CS + (ulong) seq * B.cs_stride, pa, 0u, CTR,
                          mk_v2u(blockIdx.x, blockIdx.y), (ushort) threadIdx.x, (ushort) (threadIdx.x >> 5), (ushort) (threadIdx.x & 31));
}

// The listed instantiation of the KV4 token block: the token's page list is at slot 10, `sel_off`
// pages in. `nkeys`/`kps` are key counts, exactly as in the contiguous instantiation and in the fp16
// listed kernel; the host builds `nkeys` from the list's whole pages.
extern "C" __global__ void k_attn_paged_kv4_listed_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                                     void * __b6, void * __b7, void * __b8, void * __b9, void * __b10) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    uchar * KV4 = (uchar *) __b3;
    float * CS = (float *) __b4;
    PagedAttnBArgs & B = *(PagedAttnBArgs *) __b5;
    atomic_uint * CTR = (atomic_uint *) __b7;
    const uint tok = blockIdx.z;
    const AttnTok & T = paged_attn_tok(B, tok);
    if (blockIdx.x >= T.nsplit - T.sp0) return;
    const uint par = T.par & 1u;
    const uint sm = (T.par >> 8) & 0xFFu;
    const uint seq = sm ? (sm - 1u) : tok;
    const uint * ptab = (const uint *) (par ? __b9 : __b8);
    PagedAttnArgs pa;
    float * Abase = paged_attn_b_setup(A, B, T, tok, pa);
    k_attn_paged_kv4_core<true>(PB, Abase, KV4, ptab + B.pt_base + (ulong) seq * B.pt_stride,
                          (const uint *) __b10, CS + (ulong) seq * B.cs_stride, pa, T.sel_off, CTR,
                          mk_v2u(blockIdx.x, blockIdx.y), (ushort) threadIdx.x, (ushort) (threadIdx.x >> 5), (ushort) (threadIdx.x & 31));
}

// INK_LOOP_KV late-reader variants of `k_attn_paged_kv4[_listed]_b`: slot 6 holds per-token
// 68-byte WHT-KV4 diagonal rows written by `k_verify_kvprep_multi` (`is_local != 0`).
extern "C" __global__ void k_loopkv_attn_kv4_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                               void * __b6, void * __b7, void * __b8, void * __b9) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    uchar * KV4 = (uchar *) __b3;
    float * CS = (float *) __b4;
    PagedAttnBArgs & B = *(PagedAttnBArgs *) __b5;
    atomic_uint * CTR = (atomic_uint *) __b7;
    const uint tok = blockIdx.z;
    const AttnTok & T = paged_attn_tok(B, tok);
    if (blockIdx.x >= T.nsplit - T.sp0) return;
    const uint par = T.par & 1u;
    const uint sm = (T.par >> 8) & 0xFFu;
    const uint seq = sm ? (sm - 1u) : tok;
    const uint * ptab = (const uint *) (par ? __b9 : __b8);
    PagedAttnArgs pa = B.pa;
    pa.local_idx = T.slice;
    pa.a.pos = T.pos; pa.a.nkeys = T.nkeys; pa.a.first_pos = T.first_pos; pa.a.kps = T.kps;
    pa.a.nsplit = T.nsplit; pa.a.sp0 = T.sp0; pa.a.tau = T.tau;
    pa.a.ctr = B.pa.a.ctr + T.slice * MVB_CTR_STRIDE;
    k_attn_paged_kv4_core<false, true>(PB, A + (ulong) T.slice * B.tstride, KV4, ptab + B.pt_base + (ulong) seq * B.pt_stride, nullptr,
                          CS + (ulong) seq * B.cs_stride, pa, 0u, CTR,
                          mk_v2u(blockIdx.x, blockIdx.y), (ushort) threadIdx.x, (ushort) (threadIdx.x >> 5), (ushort) (threadIdx.x & 31),
                          (const uchar *) __b6);
}

extern "C" __global__ void k_loopkv_attn_kv4_listed_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                                      void * __b6, void * __b7, void * __b8, void * __b9, void * __b10) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    uchar * KV4 = (uchar *) __b3;
    float * CS = (float *) __b4;
    PagedAttnBArgs & B = *(PagedAttnBArgs *) __b5;
    atomic_uint * CTR = (atomic_uint *) __b7;
    const uint tok = blockIdx.z;
    const AttnTok & T = paged_attn_tok(B, tok);
    if (blockIdx.x >= T.nsplit - T.sp0) return;
    const uint par = T.par & 1u;
    const uint sm = (T.par >> 8) & 0xFFu;
    const uint seq = sm ? (sm - 1u) : tok;
    const uint * ptab = (const uint *) (par ? __b9 : __b8);
    PagedAttnArgs pa = B.pa;
    pa.local_idx = T.slice;
    pa.a.pos = T.pos; pa.a.nkeys = T.nkeys; pa.a.first_pos = T.first_pos; pa.a.kps = T.kps;
    pa.a.nsplit = T.nsplit; pa.a.sp0 = T.sp0; pa.a.tau = T.tau;
    pa.a.ctr = B.pa.a.ctr + T.slice * MVB_CTR_STRIDE;
    paged_attn_b_stein(B, T, pa);
    k_attn_paged_kv4_core<true, true>(PB, A + (ulong) T.slice * B.tstride, KV4, ptab + B.pt_base + (ulong) seq * B.pt_stride,
                          (const uint *) __b10, CS + (ulong) seq * B.cs_stride, pa, T.sel_off, CTR,
                          mk_v2u(blockIdx.x, blockIdx.y), (ushort) threadIdx.x, (ushort) (threadIdx.x >> 5), (ushort) (threadIdx.x & 31),
                          (const uchar *) __b6);
}

// ============================================================================
// GQA-Packed Shared-KV Speculative Verify Attention (1x KV DRAM read + 1x KV4
// dequant shared across all `ntok` verify waves in 8 KiB LDS; 100% lossless).
// ============================================================================

struct VerifyAttnArgs {
    AttnArgs a;
    uint n_pages, slot, pt_wrap, pos0;
    uint ntok, tstride, slice0, first_pos_u;
    uint nkeys_u, kps, nsplit, is_kv4;
    uint first_pos[8];
    float tau[8];
};

// Register-only normalized 128-point WHT across 1 wave32 (lane owns dims 4*lane .. 4*lane+3).
// Exact Kronecker factorization H_128 = H_32 (cross-lane) x H_4 (in-lane), bit-identical to kv4_wht128_tg.
__device__ __forceinline__ v4f kv4_wht128_wave(v4f x, ushort lane) {
    const float a0 = x.x + x.y, a1 = x.x - x.y;
    const float a2 = x.z + x.w, a3 = x.z - x.w;
    v4f v = mk_v4f(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    #pragma unroll
    for (int bit = 1; bit < 32; bit <<= 1) {
        const v4f o = mk_v4f(
            simd_shuffle_xor(v.x, bit),
            simd_shuffle_xor(v.y, bit),
            simd_shuffle_xor(v.z, bit),
            simd_shuffle_xor(v.w, bit));
        v = (lane & bit) ? (o - v) : (v + o);
    }
    return v * 0.08838834764831845f; // 1 / sqrt(128)
}

template <int FMT>
__device__ __forceinline__ void k_attn_verify_gqa_impl(
    const uchar * PB, float * A, const void * KV_raw, const uint * ptab, const VerifyAttnArgs & va)
{
    constexpr bool IS_KV4 = (FMT == 1);
    constexpr bool IS_KIVI = (FMT == 2);
    const uint kivi_bits = IS_KIVI ? ((va.is_kv4 >> 2) & 3u) : 0u;
    const uint kivi_nslots = IS_KIVI ? ((va.is_kv4 >> 4) & 0xFFu) : 0u;
    const uint kivi_seq = IS_KIVI ? (va.is_kv4 >> 12) : 0u;
    const uint kivi_tail_pos0 = va.pos0 & ~31u;
    const AttnArgs & a = va.a;
    __shared__ v4f ks[8][32];
    __shared__ v4f vs[8][32];
    __shared__ ulong pgs[PG_STAGE];

    const uint sp = blockIdx.x, g = blockIdx.y;
    const uint tid = threadIdx.x;
    const uint nthreads = blockDim.x;
    const uint qb = tid >> 5;
    const ushort lane = (ushort) (tid & 31u);

    const uint j0 = sp * va.kps;
    const uint j1 = min(va.nkeys_u, j0 + va.kps);
    if (j0 >= j1) return;

    const uint pg0 = (va.first_pos_u + j0) / KV_PAGE;
    const uint npages = (va.first_pos_u + j1 - 1u) / KV_PAGE - pg0 + 1u;
    const uint npg = (npages <= PG_STAGE) ? npages : 0u;
    const uint woff = NKV * (KV_PAGE * HD);
    for (uint t = tid; t < npg; t += nthreads) {
        const uint pid = ptab[pg_index(pg0 + t, va.pt_wrap)];
        if (IS_KIVI) {
            pgs[t] = (ulong) pid;
        } else if (IS_KV4) {
            pgs[t] = ((((ulong) va.slot * (ulong) va.n_pages + (ulong) pid) * (ulong) (2u * NKV) + (ulong) g) * (ulong) KV4_BLK_BYTES);
        } else {
            pgs[t] = (((ulong) va.slot * (ulong) va.n_pages + (ulong) pid) * (ulong) (2u * NKV) + (ulong) g) * (ulong) (KV_PAGE * HD);
        }
    }

    float * At = A + (ulong) (va.slice0 + qb) * va.tstride;
    const uint qpos = va.pos0 + qb;
    const uint q_first = va.first_pos[qb];
    const float q_tau = va.tau[qb];
    const float * qclip = (const float *) (PB + a.qclip_w);
    const float * relclip = (const float *) (PB + a.relclip_w);
    const float * relb = (const float *) (PB + a.relbias_w);

    const v4f sg4 = IS_KV4 ? mk_v4f(
        kv4_rademacher_sign(va.slot, g, lane * 4u + 0u),
        kv4_rademacher_sign(va.slot, g, lane * 4u + 1u),
        kv4_rademacher_sign(va.slot, g, lane * 4u + 2u),
        kv4_rademacher_sign(va.slot, g, lane * 4u + 3u)) : mk_v4f(1.0f, 1.0f, 1.0f, 1.0f);

    v4f q[3];
    #pragma unroll
    for (int h = 0; h < 3; h++) {
        const uint H = g * 3u + (uint) h;
        const v4f qv = *(const v4f *) (At + a.q_off + H * HD + lane * 4u);
        const v4f qc = *(const v4f *) (qclip + H * HD + lane * 4u);
        const v4f prod = qv * qc;
        const float s2 = simd_sum(dot(prod, prod));
        const float f = clamp(QK_CLIP / (sqrt(s2) + 1e-6f), 0.0f, 1.0f) * q_tau * 0.08838834764831845f;
        v4f qh = prod * f;
        if (IS_KV4) qh = kv4_wht128_wave(qh * sg4, lane);
        q[h] = qh;
    }

    float r[3];
    #pragma unroll
    for (int h = 0; h < 3; h++) {
        const uint H = g * 3u + (uint) h;
        const float rv = (lane < 16u) ? (At[a.r_off + H * NREL + lane] * relclip[H * NREL + lane]) : 0.0f;
        float rn = rv * rv;
        rn += simd_shuffle_xor(rn, 1);
        rn += simd_shuffle_xor(rn, 2);
        rn += simd_shuffle_xor(rn, 4);
        rn += simd_shuffle_xor(rn, 8);
        r[h] = (lane < 16u) ? (rv * clamp(REL_CLIP / (sqrt(rn) + 1e-6f), 0.0f, 1.0f) * q_tau) : 0.0f;
    }

    float sink[3];
    #pragma unroll
    for (int h = 0; h < 3; h++) sink[h] = At[a.sink_off + g * 3u + (uint) h];

    threadgroup_barrier(0);

    float m[3] = {-INFINITY, -INFINITY, -INFINITY};
    float l[3] = {0.0f, 0.0f, 0.0f};
    v4f o[3] = {mk_v4f(0.0f, 0.0f, 0.0f, 0.0f), mk_v4f(0.0f, 0.0f, 0.0f, 0.0f), mk_v4f(0.0f, 0.0f, 0.0f, 0.0f)};

    const kv_t * KV = (const kv_t *) KV_raw;
    const uchar * KV4 = (const uchar *) KV_raw;

    for (uint jb = j0; jb < j1; jb += 8u) {
        const uint nk = min(8u, j1 - jb);
        for (uint idx = tid; idx < nk * 32u; idx += nthreads) {
            const uint kr = idx >> 5;
            const ushort kl = (ushort) (idx & 31u);
            const uint p = va.first_pos_u + jb + kr;
            const uint page = p / KV_PAGE, off = p % KV_PAGE;
            const uint pi = page - pg0;
            if (IS_KIVI) {
                if (p >= kivi_tail_pos0) {
                    const uint trow = p - kivi_tail_pos0;
                    if (trow < KIVI_TAIL_ROWS) {
                        const signed char * krow = kivi_tail_row_cptr(KV4, kivi_nslots, va.n_pages, kivi_bits, kivi_seq, va.slot, 0u, g, trow);
                        const signed char * vrow = kivi_tail_row_cptr(KV4, kivi_nslots, va.n_pages, kivi_bits, kivi_seq, va.slot, 1u, g, trow);
                        ks[kr][kl] = mk_v4f(mk_v4c(((const p_c4 *) krow)[kl])) * kivi_kv8_vscale(krow);
                        vs[kr][kl] = mk_v4f(mk_v4c(((const p_c4 *) vrow)[kl])) * kivi_kv8_vscale(vrow);
                    } else {
                        ks[kr][kl] = mk_v4f(0.0f, 0.0f, 0.0f, 0.0f);
                        vs[kr][kl] = mk_v4f(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                } else {
                    const uint pid = (pi < npg) ? (uint) pgs[pi] : ptab[pg_index(page, va.pt_wrap)];
                    const uchar * kh = kivi_half_cptr(KV4, va.n_pages, pid, va.slot, 0u, g, kivi_bits);
                    const uchar * vh = kivi_half_cptr(KV4, va.n_pages, pid, va.slot, 1u, g, kivi_bits);
                    ks[kr][kl] = kivi_load_v4_half(kh, kivi_half_is_4b(0u, kivi_bits), off, kl);
                    vs[kr][kl] = kivi_load_v4_half(vh, kivi_half_is_4b(1u, kivi_bits), off, kl);
                }
            } else if (IS_KV4) {
                const ulong kb_off = (pi < npg) ? pgs[pi]
                    : ((((ulong) va.slot * (ulong) va.n_pages + (ulong) ptab[pg_index(page, va.pt_wrap)]) * (ulong) (2u * NKV) + (ulong) g) * (ulong) KV4_BLK_BYTES);
                const uchar * kb = KV4 + kb_off;
                const uchar * vb = kb + (ulong) (NKV * KV4_BLK_BYTES);
                const float ksc = ((const float *) (kb + KV4_BLK_WORDS_B))[off];
                const float vsc = ((const float *) (vb + KV4_BLK_WORDS_B))[off];
                ks[kr][kl] = kv4_load_v4((const uint *) (kb + off * 64u), ksc, kl);
                vs[kr][kl] = kv4_load_v4((const uint *) (vb + off * 64u), vsc, kl);
            } else {
                const ulong pg_base = (pi < npg) ? pgs[pi]
                    : ((((ulong) va.slot * (ulong) va.n_pages + (ulong) ptab[pg_index(page, va.pt_wrap)]) * (ulong) (2u * NKV) + (ulong) g) * (ulong) (KV_PAGE * HD));
                const kv_t * krow = KV + pg_base + (ulong) off * HD;
                const kv_t * vrow = KV + pg_base + (ulong) woff + (ulong) off * HD;
#ifdef KV8
                const float ksc = kv_vscale(krow);
                const float vsc = kv_vscale(vrow);
                ks[kr][kl] = mk_v4f(mk_v4c(((const p_c4 *) krow)[kl])) * ksc;
                vs[kr][kl] = mk_v4f(mk_v4c(((const p_c4 *) vrow)[kl])) * vsc;
#else
                ks[kr][kl] = mk_v4f(((const v4h *) krow)[kl]);
                vs[kr][kl] = mk_v4f(((const v4h *) vrow)[kl]);
#endif
            }
        }
        threadgroup_barrier(0);

        for (uint kr = 0u; kr < nk; kr++) {
            const uint p = va.first_pos_u + jb + kr;
            if (p < q_first || p > qpos) continue;
            const v4f kv = ks[kr][lane];
            const v4f vv = vs[kr][lane];
            const uint dist = qpos - p;
            const float rb = (dist < EXT && lane < 16u) ? relb[dist * NREL + lane] : 0.0f;
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                const float acc = dot(q[h], kv) + r[h] * rb;
                const float score = simd_sum(acc) - sink[h];
                const float mx = max(m[h], score);
                const float sc = exp(m[h] - mx);
                const float pr = exp(score - mx);
                l[h] = l[h] * sc + pr;
                m[h] = mx;
                o[h] = o[h] * sc + vv * pr;
            }
        }
        threadgroup_barrier(0);
    }

    if (va.nsplit == 1u) {
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            const uint H = g * 3u + (uint) h;
            const float M = max(0.0f, m[h]);
            const float w = (m[h] == -INFINITY) ? 0.0f : exp(m[h] - M);
            const float L = exp(-M) + w * l[h];
            v4f out4 = o[h] * (w / L);
            if (IS_KV4) out4 = kv4_wht128_wave(out4, lane) * sg4;
            const v4f gt = *(const v4f *) (At + a.gate_off + H * HD + lane * 4u);
            *(v4f *) (At + a.out_off + H * HD + lane * 4u) = out4 * mk_v4f(sigm(gt.x), sigm(gt.y), sigm(gt.z), sigm(gt.w));
        }
    } else {
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            const uint H = g * 3u + (uint) h;
            float * P = At + a.part_off + (H * va.nsplit + sp) * (HD + 2u);
            if (lane == 0u) { P[0] = m[h]; P[1] = l[h]; }
            const uint d0 = 2u + lane * 4u;
            P[d0 + 0u] = o[h].x;
            P[d0 + 1u] = o[h].y;
            P[d0 + 2u] = o[h].z;
            P[d0 + 3u] = o[h].w;
        }
    }
}

// Grid = (nsplit, NKV, 1), block = ntok * 32. Slot 1 = PB, 2 = A, 3 = KV, 5 = VerifyAttnArgs, 8 = ptab.
extern "C" __global__ void k_attn_verify_gqa(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                             void * __b6, void * __b7, void * __b8) {
    k_attn_verify_gqa_impl<0>((const uchar *) __b1, (float *) __b2, __b3, (const uint *) __b8, *(const VerifyAttnArgs *) __b5);
}

// Grid = (nsplit, NKV, 1), block = ntok * 32. Slot 1 = PB, 2 = A, 3 = KV4, 5 = VerifyAttnArgs, 8 = ptab.
extern "C" __global__ void k_attn_verify_kv4_gqa(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                                 void * __b6, void * __b7, void * __b8) {
    k_attn_verify_gqa_impl<1>((const uchar *) __b1, (float *) __b2, __b3, (const uint *) __b8, *(const VerifyAttnArgs *) __b5);
}

// Grid = (nsplit, NKV, 1), block = ntok * 32. Slot 1 = PB, 2 = A, 3 = KIVI, 5 = VerifyAttnArgs, 8 = ptab.
extern "C" __global__ void k_attn_verify_kivi_gqa(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                                  void * __b6, void * __b7, void * __b8) {
    k_attn_verify_gqa_impl<2>((const uchar *) __b1, (float *) __b2, __b3, (const uint *) __b8, *(const VerifyAttnArgs *) __b5);
}

// Atomic-free split-K combine for `k_attn_verify[_kv4]_gqa` when `nsplit > 1`.
// Grid = (NH, ntok, 1), block = 32 (1 wave32 per (head, token), 4 dims/lane).
// Slot 2 = A, 5 = VerifyAttnArgs.
extern "C" __global__ void k_attn_verify_combine(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    float * A = (float *) __b2;
    const VerifyAttnArgs & va = *(const VerifyAttnArgs *) __b5;
    const AttnArgs & a = va.a;
    const uint H = blockIdx.x;
    const uint qb = blockIdx.y;
    const ushort lane = (ushort) threadIdx.x;

    float * At = A + (ulong) (va.slice0 + qb) * va.tstride;
    const float * P = At + a.part_off + H * va.nsplit * (HD + 2u);
    float M = 0.0f;
    for (uint s = 0u; s < va.nsplit; s++) M = max(M, P[s * (HD + 2u)]);
    float L = exp(-M);
    v4f O = mk_v4f(0.0f, 0.0f, 0.0f, 0.0f);
    const uint d0 = 2u + lane * 4u;
    for (uint s = 0u; s < va.nsplit; s++) {
        const float ms = P[s * (HD + 2u)];
        if (ms != -INFINITY) {
            const float w = exp(ms - M);
            L += w * P[s * (HD + 2u) + 1u];
            const float * Ps = P + s * (HD + 2u) + d0;
            O += mk_v4f(Ps[0], Ps[1], Ps[2], Ps[3]) * w;
        }
    }
    v4f out4 = O * (1.0f / L);
    if (va.is_kv4 == 1u) {
        const uint g = H / 3u;
        const v4f sg4 = mk_v4f(
            kv4_rademacher_sign(va.slot, g, lane * 4u + 0u),
            kv4_rademacher_sign(va.slot, g, lane * 4u + 1u),
            kv4_rademacher_sign(va.slot, g, lane * 4u + 2u),
            kv4_rademacher_sign(va.slot, g, lane * 4u + 3u));
        out4 = kv4_wht128_wave(out4, lane) * sg4;
    }
    const v4f gt = *(const v4f *) (At + a.gate_off + H * HD + lane * 4u);
    *(v4f *) (At + a.out_off + H * HD + lane * 4u) = out4 * mk_v4f(sigm(gt.x), sigm(gt.y), sigm(gt.z), sigm(gt.w));
}

// ============================================================================
// Multi-Span Packed Speculative Verify Kernels (`grid.z` / `grid.y` = n_spans)
// Eliminates B x per-layer launch bubbles & runs all swarm streams in parallel!
// ============================================================================

struct VerifyKvPrepMultiArgs {
    uint n_spans, tstride, n_pages, slot, pt_wrap, pt_base, pt_stride;
    uint k_off, v_off, kconv_w, vconv_w;
    int kdyn_off, vdyn_off;
    uint is_kv4, save_hist, hist_slot, is_local, row_bytes, pad0, pad1;
    uint seq[8], pos0[8], ntok[8], slice0[8], cs_off[8];
};

// Grid = (NKV, 2, n_spans), block = 128.
// Slot 1 = PB, 2 = A, 3 = KV pool, 4 = CS, 5 = VerifyKvPrepMultiArgs, 6 = local reader rows,
// 8 = ptab_base, 9 = HIST.
extern "C" __global__ void k_verify_kvprep_multi(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                                 void * __b6, void * __b7, void * __b8, void * __b9) {
    const uchar * PB = (const uchar *) __b1;
    const float * A = (const float *) __b2;
    float * CS = (float *) __b4;
    const VerifyKvPrepMultiArgs & a = *(const VerifyKvPrepMultiArgs *) __b5;
    const uint sp_i = blockIdx.z;
    if (sp_i >= a.n_spans) return;
    const uint * ptab = (const uint *) __b8 + a.pt_base + a.seq[sp_i] * a.pt_stride;
    kv_t * LOCAL = (kv_t *) __b6;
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

    float * hp = CS + a.cs_off[sp_i] + (ch_base + c) * 3;
    float h0 = hp[0], h1 = hp[1], h2 = hp[2];
    const float cw0 = cw[0], cw1 = cw[1], cw2 = cw[2], cw3 = cw[3];
    const float rsign = (a.is_kv4 == 1u) ? kv4_rademacher_sign(a.slot, g, tid) : 1.0f;

    const uint ntok_i = a.ntok[sp_i];
    const uint slice0_i = a.slice0[sp_i];
    const uint pos0_i = a.pos0[sp_i];

    for (uint b = 0; b < ntok_i; b++) {
        const uint sb = slice0_i + b;
        const float * Ab = A + (ulong) sb * a.tstride;
        const float x = Ab[x_off + c];
        if (a.save_hist) {
            const ulong hbase = ((ulong) a.hist_slot * SPEC_MAX_T + sb) * SPEC_NCH;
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
        const float sm = simd_max(fabsf(vx));
        if (lane == 0) {
            red[sg][0] = s2;
            red[sg][1] = sm;
        }
        threadgroup_barrier(0);
        const float tot = red[0][0] + red[1][0] + red[2][0] + red[3][0];
        const float f = is_v ? rsqrt(tot / HD + 1e-6f) : clamp(QK_CLIP / (sqrt(tot) + 1e-6f), 0.0f, 1.0f);
        const float val = vx * f;

        const uint pos = pos0_i + b;
        const uint page = pos / KV_PAGE, off = pos % KV_PAGE;
        const uint pid = ptab[pg_index(page, a.pt_wrap)];

        if (a.is_kv4 >= 2u) {
            const uint kivi_bits = (a.is_kv4 >> 2) & 3u;
            const uint n_slots = (a.is_kv4 >> 4) & 0xFFu;
            const uint ck = kivi_kv8_code(max(max(red[0][1], red[1][1]), max(red[2][1], red[3][1])) * f);
            const float sk = kivi_kv8_scale(ck);
            const signed char qv = (signed char) (int) kivi_kv8_quant(val, sk, ck, tid);
            if (a.is_local) {
                const ulong lrow = ((ulong) (slice0_i + b) * 2u * NKV + (is_v ? NKV : 0u) + g) * a.row_bytes;
                ((signed char *) __b6 + lrow)[tid] = qv;
            } else {
                const uint trow = pos - (pos0_i & ~31u);
                kivi_tail_row_ptr((uchar *) __b3, n_slots, a.n_pages, kivi_bits, a.seq[sp_i], a.slot, is_v, g, trow)[tid] = qv;
            }
        } else if (a.is_kv4 == 1u) {
            const float vr = kv4_wht128_tg(val * rsign, tid, sg, lane, wsh);
            __shared__ float r4[4];
            if (a.is_local) {
                const ulong lrow = ((ulong) (slice0_i + b) * 2u * NKV + (is_v ? NKV : 0u) + g) * a.row_bytes;
                uchar * dst = ((uchar *) __b6) + lrow;
                kv4_pack_row(vr, (uint *) dst, (float *) (dst + 64u), tid, sg, lane, r4);
            } else {
                uchar * blk = kv4_blk_ptr((uchar *) __b3, a.n_pages, pid, a.slot, is_v, g);
                kv4_pack_row(vr, (uint *) (blk + off * 64u), ((float *) (blk + KV4_BLK_WORDS_B)) + off, tid, sg, lane, r4);
            }
        } else {
            kv_t * KV = (kv_t *) __b3;
            const ulong base = (((ulong) a.slot * a.n_pages + pid) * 2 * NKV + (is_v ? (NKV + g) : g)) * (ulong) (KV_PAGE * HD) + (ulong) off * HD;
            // A late loop-KV reader keeps this chunk's rows beside the block: the pool must retain
            // the owner's rows for earlier tokens in the same verify block (docs/loop-kv.md).
            const ulong lrow = ((ulong) (slice0_i + b) * 2u * NKV + (is_v ? NKV : 0u) + g) * a.row_bytes;
            kv_t * dst = a.is_local ? LOCAL + lrow / sizeof(kv_t) : KV + base;
#ifdef KV8
            const uint ck = kv_code(max(max(red[0][1], red[1][1]), max(red[2][1], red[3][1])) * f);
            const float sk = kv_scale(ck);
            dst[tid] = (kv_t) (int) kv_quant(val, sk, ck, tid);
#else
            dst[tid] = (h16) ((double) vx * (double) f);
#endif
        }
        threadgroup_barrier(0);
    }

    hp[0] = h0; hp[1] = h1; hp[2] = h2;
}

struct VerifyPostConvMultiArgs {
    uint n_spans, tstride, in_off, out_off, convw_off;
    int res_off;
    uint save_hist, hist_slot, hist_ch_off, pad0;
    uint ntok[64], slice0[64], cs_off[64];
};

// Grid = (E / 32, n_spans, 1), block = 32.
// Slot 1 = PB, 2 = A, 4 = CS, 5 = VerifyPostConvMultiArgs, 8 = HIST.
extern "C" __global__ void k_verify_postconv_multi(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                                   void * __b6, void * __b7, void * __b8) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    float * CS = (float *) __b4;
    const VerifyPostConvMultiArgs & a = *(const VerifyPostConvMultiArgs *) __b5;
    float * HIST = (float *) __b8;

    const uint row = blockIdx.x * blockDim.x + threadIdx.x;
    const uint sp_i = blockIdx.y;
    if (row >= E || sp_i >= a.n_spans) return;

    float * hp = CS + a.cs_off[sp_i] + row * 3;
    const float * w = (const float *) (PB + a.convw_off) + row * 4;
    float h0 = hp[0], h1 = hp[1], h2 = hp[2];
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    const uint ntok_i = a.ntok[sp_i];
    const uint slice0_i = a.slice0[sp_i];

    for (uint b = 0; b < ntok_i; b++) {
        const uint sb = slice0_i + b;
        float * Ab = A + (ulong) sb * a.tstride;
        float y;
        if (a.pad0 != 0u) {
            const float * dp = A + a.pad0 + (ulong) sb * (TOPK * E) + row;
            y = ((dp[0 * E] + dp[1 * E]) + (dp[2 * E] + dp[3 * E]))
              + ((dp[4 * E] + dp[5 * E]) + (dp[6 * E] + dp[7 * E]));
        } else {
            y = Ab[a.in_off + row];
        }
        if (a.save_hist) {
            HIST[((ulong) a.hist_slot * SPEC_MAX_T + sb) * SPEC_NCH + a.hist_ch_off + row] = y;
        }
        const float conv = w0 * h0 + w1 * h1 + w2 * h2 + w3 * y;
        h0 = h1; h1 = h2; h2 = y;
        float v = (y + conv) * 0.4472135954999579f;
        if (a.res_off >= 0) v = Ab[a.res_off + row] + v;
        Ab[a.out_off + row] = v;
    }

    hp[0] = h0; hp[1] = h1; hp[2] = h2;
}

struct VerifyAttnMultiArgs {
    AttnArgs a;
    uint n_pages, slot, pt_wrap, n_spans;
    uint tstride, pt_base, pt_stride, is_kv4;
    uint seq[8], pos0[8], ntok[8], slice0[8];
    uint first_pos_u[8], nkeys_u[8], kps[8], nsplit[8];
    uint first_pos[8];
    float tau[8];
    uint sel_stride;
    uint n_sel[8];
    uint stein_lo, stein_hi;
};

template <int FMT>
__device__ __forceinline__ void k_attn_verify_gqa_multi_impl(
    const uchar * PB, float * A, const void * KV_raw, const uint * ptab_all, const uint * sel_all, const VerifyAttnMultiArgs & va)
{
    constexpr bool IS_KV4 = (FMT == 1);
    constexpr bool IS_KIVI = (FMT == 2);
    const uint kivi_bits = IS_KIVI ? ((va.is_kv4 >> 2) & 3u) : 0u;
    const uint kivi_nslots = IS_KIVI ? ((va.is_kv4 >> 4) & 0xFFu) : 0u;
    const AttnArgs & a = va.a;
    __shared__ v4f ks[8][32];
    __shared__ v4f vs[8][32];
    __shared__ ulong pgs[PG_STAGE];

    const uint sp = blockIdx.x, g = blockIdx.y, sp_i = blockIdx.z;
    if (sp_i >= va.n_spans || sp >= va.nsplit[sp_i]) return;

    const uint tid = threadIdx.x;
    const uint nthreads = blockDim.x;
    const uint qb = tid >> 5;
    const ushort lane = (ushort) (tid & 31u);

    const uint kps_i = va.kps[sp_i];
    const uint nkeys_i = va.nkeys_u[sp_i];
    const uint fpu_i = va.first_pos_u[sp_i];
    const uint n_sel_raw = va.n_sel[sp_i];
    const bool sel_per_g = (n_sel_raw & 0x80000000u) != 0u;
    const uint n_sel_i = n_sel_raw & 0x7FFFFFFFu;
    const bool is_sparse = (n_sel_i != 0u);
    const uint * sel_sp = is_sparse ? (sel_all + (ulong) sp_i * va.sel_stride + (sel_per_g ? (ulong) g * n_sel_i : 0ull)) : nullptr;
    const ulong stein_base = ((ulong) va.stein_lo) | (((ulong) va.stein_hi) << 32);
    const SteinTok * stein_tok = (sel_per_g && stein_base != 0ull) ? (((const SteinTok *) stein_base) + (ulong) sp_i * NKV + g) : nullptr;
    const uint j0 = sp * kps_i;
    const uint j1 = min(nkeys_i, j0 + kps_i);
    if (j0 >= j1) return;

    const uint * ptab = ptab_all + va.pt_base + va.seq[sp_i] * va.pt_stride;
    const uint pg0 = is_sparse ? (j0 / KV_PAGE) : ((fpu_i + j0) / KV_PAGE);
    const uint npages = is_sparse ? ((j1 - 1u) / KV_PAGE - pg0 + 1u) : ((fpu_i + j1 - 1u) / KV_PAGE - pg0 + 1u);
    const uint npg = (npages <= PG_STAGE) ? npages : 0u;
    const uint woff = NKV * (KV_PAGE * HD);
    for (uint t = tid; t < npg; t += nthreads) {
        const uint lp = is_sparse ? sel_sp[pg0 + t] : (pg0 + t);
        const uint pid = ptab[pg_index(lp, va.pt_wrap)];
        if (IS_KIVI) {
            pgs[t] = (ulong) pid;
        } else if (IS_KV4) {
            pgs[t] = ((((ulong) va.slot * (ulong) va.n_pages + (ulong) pid) * (ulong) (2u * NKV) + (ulong) g) * (ulong) KV4_BLK_BYTES);
        } else {
            pgs[t] = (((ulong) va.slot * (ulong) va.n_pages + (ulong) pid) * (ulong) (2u * NKV) + (ulong) g) * (ulong) (KV_PAGE * HD);
        }
    }

    const uint ntok_i = va.ntok[sp_i];
    const bool active = (qb < ntok_i);
    const uint sb = va.slice0[sp_i] + (active ? qb : 0u);
    float * At = A + (ulong) sb * va.tstride;
    const uint qpos = va.pos0[sp_i] + (active ? qb : 0u);
    const uint q_first = va.first_pos[sb];
    const float q_tau = va.tau[sb];
    const float * qclip = (const float *) (PB + a.qclip_w);
    const float * relclip = (const float *) (PB + a.relclip_w);
    const float * relb = (const float *) (PB + a.relbias_w);

    const v4f sg4 = IS_KV4 ? mk_v4f(
        kv4_rademacher_sign(va.slot, g, lane * 4u + 0u),
        kv4_rademacher_sign(va.slot, g, lane * 4u + 1u),
        kv4_rademacher_sign(va.slot, g, lane * 4u + 2u),
        kv4_rademacher_sign(va.slot, g, lane * 4u + 3u)) : mk_v4f(1.0f, 1.0f, 1.0f, 1.0f);

    v4f q[3];
    float r[3] = {0.0f, 0.0f, 0.0f};
    float sink[3] = {0.0f, 0.0f, 0.0f};
    if (active) {
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            const uint H = g * 3u + (uint) h;
            const v4f qv = *(const v4f *) (At + a.q_off + H * HD + lane * 4u);
            const v4f qc = *(const v4f *) (qclip + H * HD + lane * 4u);
            const v4f prod = qv * qc;
            const float s2 = simd_sum(dot(prod, prod));
            const float f = clamp(QK_CLIP / (sqrt(s2) + 1e-6f), 0.0f, 1.0f) * q_tau * 0.08838834764831845f;
            v4f qh = prod * f;
            if (IS_KV4) qh = kv4_wht128_wave(qh * sg4, lane);
            q[h] = qh;
        }
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            const uint H = g * 3u + (uint) h;
            const float rv = (lane < 16u) ? (At[a.r_off + H * NREL + lane] * relclip[H * NREL + lane]) : 0.0f;
            float rn = rv * rv;
            rn += simd_shuffle_xor(rn, 1);
            rn += simd_shuffle_xor(rn, 2);
            rn += simd_shuffle_xor(rn, 4);
            rn += simd_shuffle_xor(rn, 8);
            r[h] = (lane < 16u) ? (rv * clamp(REL_CLIP / (sqrt(rn) + 1e-6f), 0.0f, 1.0f) * q_tau) : 0.0f;
        }
        #pragma unroll
        for (int h = 0; h < 3; h++) sink[h] = At[a.sink_off + g * 3u + (uint) h];
    }

    threadgroup_barrier(0);

    float m[3] = {-INFINITY, -INFINITY, -INFINITY};
    float l[3] = {0.0f, 0.0f, 0.0f};
    v4f o[3] = {mk_v4f(0.0f, 0.0f, 0.0f, 0.0f), mk_v4f(0.0f, 0.0f, 0.0f, 0.0f), mk_v4f(0.0f, 0.0f, 0.0f, 0.0f)};

    const kv_t * KV = (const kv_t *) KV_raw;
    const uchar * KV4 = (const uchar *) KV_raw;

    for (uint jb = j0; jb < j1; jb += 8u) {
        const uint nk = min(8u, j1 - jb);
        for (uint idx = tid; idx < nk * 32u; idx += nthreads) {
            const uint kr = idx >> 5;
            const ushort kl = (ushort) (idx & 31u);
            const uint vk = jb + kr;
            const uint vpage = is_sparse ? (vk / KV_PAGE) : ((fpu_i + vk) / KV_PAGE);
            const uint off = is_sparse ? (vk % KV_PAGE) : ((fpu_i + vk) % KV_PAGE);
            const uint pi = vpage - pg0;
            const uint lp = is_sparse ? sel_sp[vpage] : vpage;
            if (IS_KIVI) {
                const uint p_abs = lp * KV_PAGE + off;
                const uint kivi_tail_pos0 = va.pos0[sp_i] & ~31u;
                if (p_abs >= kivi_tail_pos0) {
                    const uint trow = p_abs - kivi_tail_pos0;
                    if (trow < KIVI_TAIL_ROWS) {
                        const signed char * krow = kivi_tail_row_cptr(KV4, kivi_nslots, va.n_pages, kivi_bits, va.seq[sp_i], va.slot, 0u, g, trow);
                        const signed char * vrow = kivi_tail_row_cptr(KV4, kivi_nslots, va.n_pages, kivi_bits, va.seq[sp_i], va.slot, 1u, g, trow);
                        ks[kr][kl] = mk_v4f(mk_v4c(((const p_c4 *) krow)[kl])) * kivi_kv8_vscale(krow);
                        vs[kr][kl] = mk_v4f(mk_v4c(((const p_c4 *) vrow)[kl])) * kivi_kv8_vscale(vrow);
                    } else {
                        ks[kr][kl] = mk_v4f(0.0f, 0.0f, 0.0f, 0.0f);
                        vs[kr][kl] = mk_v4f(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                } else {
                    const uint pid = (pi < npg) ? (uint) pgs[pi] : ptab[pg_index(lp, va.pt_wrap)];
                    const uchar * kh = kivi_half_cptr(KV4, va.n_pages, pid, va.slot, 0u, g, kivi_bits);
                    const uchar * vh = kivi_half_cptr(KV4, va.n_pages, pid, va.slot, 1u, g, kivi_bits);
                    ks[kr][kl] = kivi_load_v4_half(kh, kivi_half_is_4b(0u, kivi_bits), off, kl);
                    vs[kr][kl] = kivi_load_v4_half(vh, kivi_half_is_4b(1u, kivi_bits), off, kl);
                }
            } else if (IS_KV4) {
                const ulong kb_off = (pi < npg) ? pgs[pi]
                    : ((((ulong) va.slot * (ulong) va.n_pages + (ulong) ptab[pg_index(lp, va.pt_wrap)]) * (ulong) (2u * NKV) + (ulong) g) * (ulong) KV4_BLK_BYTES);
                const uchar * kb = KV4 + kb_off;
                const uchar * vb = kb + (ulong) (NKV * KV4_BLK_BYTES);
                const float ksc = ((const float *) (kb + KV4_BLK_WORDS_B))[off];
                const float vsc = ((const float *) (vb + KV4_BLK_WORDS_B))[off];
                ks[kr][kl] = kv4_load_v4((const uint *) (kb + off * 64u), ksc, kl);
                vs[kr][kl] = kv4_load_v4((const uint *) (vb + off * 64u), vsc, kl);
            } else {
                const ulong pg_base = (pi < npg) ? pgs[pi]
                    : ((((ulong) va.slot * (ulong) va.n_pages + (ulong) ptab[pg_index(lp, va.pt_wrap)]) * (ulong) (2u * NKV) + (ulong) g) * (ulong) (KV_PAGE * HD));
                const kv_t * krow = KV + pg_base + (ulong) off * HD;
                const kv_t * vrow = KV + pg_base + (ulong) woff + (ulong) off * HD;
#ifdef KV8
                const float ksc = kv_vscale(krow);
                const float vsc = kv_vscale(vrow);
                ks[kr][kl] = mk_v4f(mk_v4c(((const p_c4 *) krow)[kl])) * ksc;
                vs[kr][kl] = mk_v4f(mk_v4c(((const p_c4 *) vrow)[kl])) * vsc;
#else
                ks[kr][kl] = mk_v4f(((const v4h *) krow)[kl]);
                vs[kr][kl] = mk_v4f(((const v4h *) vrow)[kl]);
#endif
            }
        }
        threadgroup_barrier(0);

        if (active) {
            for (uint kr = 0u; kr < nk; kr++) {
                const uint vk = jb + kr;
                const uint p = is_sparse
                    ? (sel_sp[vk / KV_PAGE] * KV_PAGE + (vk % KV_PAGE))
                    : (fpu_i + vk);
                if (p < q_first || p > qpos) continue;
                const v4f kv = ks[kr][lane];
                const v4f vv = vs[kr][lane];
                const uint dist = qpos - p;
                const float rb = (dist < EXT && lane < 16u) ? relb[dist * NREL + lane] : 0.0f;
                #pragma unroll
                for (int h = 0; h < 3; h++) {
                    const float acc = dot(q[h], kv) + r[h] * rb;
                    const float score = simd_sum(acc) - sink[h];
                    const float mx = max(m[h], score);
                    const float sc = exp(m[h] - mx);
                    const float pr = exp(score - mx);
                    l[h] = l[h] * sc + pr;
                    m[h] = mx;
                    o[h] = o[h] * sc + vv * pr;
                }
            }
        }
        threadgroup_barrier(0);
    }

    if (!active) return;
    if (sp == 0u && stein_tok != nullptr) {
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            const float lb = stein_tok->l_bg[h];
            if (lb > -1e20f) {
                const float M2 = max(m[h], lb);
                const float w_old = (m[h] == -INFINITY) ? 0.0f : exp(m[h] - M2);
                const float w_bg = exp(lb - M2);
                const v4f vbg = *(const v4f *) (&stein_tok->v_bg[h][lane * 4u]);
                l[h] = l[h] * w_old + w_bg;
                o[h] = o[h] * w_old + vbg * w_bg;
                m[h] = M2;
            }
        }
    }
    const uint nsplit_i = va.nsplit[sp_i];
    if (nsplit_i == 1u) {
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            const uint H = g * 3u + (uint) h;
            const float M = max(0.0f, m[h]);
            const float w = (m[h] == -INFINITY) ? 0.0f : exp(m[h] - M);
            const float L = exp(-M) + w * l[h];
            v4f out4 = o[h] * (w / L);
            if (IS_KV4) out4 = kv4_wht128_wave(out4, lane) * sg4;
            const v4f gt = *(const v4f *) (At + a.gate_off + H * HD + lane * 4u);
            *(v4f *) (At + a.out_off + H * HD + lane * 4u) = out4 * mk_v4f(sigm(gt.x), sigm(gt.y), sigm(gt.z), sigm(gt.w));
        }
    } else {
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            const uint H = g * 3u + (uint) h;
            float * P = At + a.part_off + (H * nsplit_i + sp) * (HD + 2u);
            if (lane == 0u) { P[0] = m[h]; P[1] = l[h]; }
            const uint d0 = 2u + lane * 4u;
            P[d0 + 0u] = o[h].x;
            P[d0 + 1u] = o[h].y;
            P[d0 + 2u] = o[h].z;
            P[d0 + 3u] = o[h].w;
        }
    }
}

// Grid = (max_nsplit, NKV, n_spans), block = max_ntok * 32. Slot 1=PB, 2=A, 3=KV, 5=VerifyAttnMultiArgs, 8=ptab_all, 9=SEL.
extern "C" __global__ void k_attn_verify_gqa_multi(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                                   void * __b6, void * __b7, void * __b8, void * __b9) {
    k_attn_verify_gqa_multi_impl<0>((const uchar *) __b1, (float *) __b2, __b3, (const uint *) __b8, (const uint *) __b9, *(const VerifyAttnMultiArgs *) __b5);
}

// Grid = (max_nsplit, NKV, n_spans), block = max_ntok * 32. Slot 1=PB, 2=A, 3=KV4, 5=VerifyAttnMultiArgs, 8=ptab_all, 9=SEL.
extern "C" __global__ void k_attn_verify_kv4_gqa_multi(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                                       void * __b6, void * __b7, void * __b8, void * __b9) {
    k_attn_verify_gqa_multi_impl<1>((const uchar *) __b1, (float *) __b2, __b3, (const uint *) __b8, (const uint *) __b9, *(const VerifyAttnMultiArgs *) __b5);
}

// Grid = (max_nsplit, NKV, n_spans), block = max_ntok * 32. Slot 1=PB, 2=A, 3=KIVI, 5=VerifyAttnMultiArgs, 8=ptab_all, 9=SEL.
extern "C" __global__ void k_attn_verify_kivi_gqa_multi(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                                        void * __b6, void * __b7, void * __b8, void * __b9) {
    k_attn_verify_gqa_multi_impl<2>((const uchar *) __b1, (float *) __b2, __b3, (const uint *) __b8, (const uint *) __b9, *(const VerifyAttnMultiArgs *) __b5);
}

// Grid = (NH, max_ntok, n_spans), block = 32. Slot 2=A, 5=VerifyAttnMultiArgs.
extern "C" __global__ void k_attn_verify_combine_multi(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    float * A = (float *) __b2;
    const VerifyAttnMultiArgs & va = *(const VerifyAttnMultiArgs *) __b5;
    const AttnArgs & a = va.a;
    const uint H = blockIdx.x;
    const uint qb = blockIdx.y;
    const uint sp_i = blockIdx.z;
    if (sp_i >= va.n_spans || va.nsplit[sp_i] <= 1u || qb >= va.ntok[sp_i]) return;
    const ushort lane = (ushort) threadIdx.x;

    const uint nsplit_i = va.nsplit[sp_i];
    float * At = A + (ulong) (va.slice0[sp_i] + qb) * va.tstride;
    const float * P = At + a.part_off + H * nsplit_i * (HD + 2u);
    float M = 0.0f;
    for (uint s = 0u; s < nsplit_i; s++) M = max(M, P[s * (HD + 2u)]);
    float L = exp(-M);
    v4f O = mk_v4f(0.0f, 0.0f, 0.0f, 0.0f);
    const uint d0 = 2u + lane * 4u;
    for (uint s = 0u; s < nsplit_i; s++) {
        const float ms = P[s * (HD + 2u)];
        if (ms != -INFINITY) {
            const float w = exp(ms - M);
            L += w * P[s * (HD + 2u) + 1u];
            const float * Ps = P + s * (HD + 2u) + d0;
            O += mk_v4f(Ps[0], Ps[1], Ps[2], Ps[3]) * w;
        }
    }
    v4f out4 = O * (1.0f / L);
    if (va.is_kv4 == 1u) {
        const uint g = H / 3u;
        const v4f sg4 = mk_v4f(
            kv4_rademacher_sign(va.slot, g, lane * 4u + 0u),
            kv4_rademacher_sign(va.slot, g, lane * 4u + 1u),
            kv4_rademacher_sign(va.slot, g, lane * 4u + 2u),
            kv4_rademacher_sign(va.slot, g, lane * 4u + 3u));
        out4 = kv4_wht128_wave(out4, lane) * sg4;
    }
    const v4f gt = *(const v4f *) (At + a.gate_off + H * HD + lane * 4u);
    *(v4f *) (At + a.out_off + H * HD + lane * 4u) = out4 * mk_v4f(sigm(gt.x), sigm(gt.y), sigm(gt.z), sigm(gt.w));
}

// ============================================================================
// Multi-Query Shared-PID Batched Decode Attention (MoE-over-memory read grouping):
// Every physical full-attention page shared by >=2 streams in a decode batch is
// read from VRAM and dequantized ONCE into 8 KiB LDS per KV group, then dotted
// simultaneously against every stream whose page table maps it (at its own NoPE
// logical page `lpage[qb]`). Private pages + tail row write run through the
// existing listed batched kernel with `sp0 = shared_splits` and `pad = 1`,
// followed by `k_attn_shared_combine_b`.
// ============================================================================

struct SharedPageDesc {
    uint pid;
    uint mask;
    uint lpage[8];
};

struct SharedAttnBArgs {
    AttnArgs a;
    uint n_pages, slot, ntok, tstride;
    uint n_desc, pps, is_kv4, pad;
    uint slice[8];
    uint pos[8];
    uint total_nsplit[8];
    float tau[8];
};

template <int FMT>
__device__ __forceinline__ void k_attn_paged_shared_b_impl(
    const uchar * PB, float * A, const void * KV_raw, const SharedPageDesc * DESCS, const SharedAttnBArgs & sa)
{
    constexpr bool IS_KV4 = (FMT == 1);
    constexpr bool IS_KIVI = (FMT == 2);
    const uint kivi_bits = IS_KIVI ? ((sa.is_kv4 >> 2) & 3u) : 0u;
    const AttnArgs & a = sa.a;
    __shared__ v4f ks[8][32];
    __shared__ v4f vs[8][32];

    const uint sp = blockIdx.x, g = blockIdx.y;
    const uint tid = threadIdx.x;
    const uint nthreads = blockDim.x;
    const uint qb = tid >> 5;
    const ushort lane = (ushort) (tid & 31u);

    const uint pi0 = sp * sa.pps;
    const uint pi1 = min(sa.n_desc, pi0 + sa.pps);
    if (pi0 >= pi1) return;
    // Block-uniform barrier safety: all waves participate in `threadgroup_barrier(0)` even if
    // launched wider than `sa.ntok * 32`; only active waves (`active_q`) read/write query state.
    const bool active_q = qb < sa.ntok;
    const uint qb_safe = active_q ? qb : 0u;

    float * At = A + (ulong) sa.slice[qb_safe] * sa.tstride;
    const uint qpos = sa.pos[qb_safe];
    const float q_tau = sa.tau[qb_safe];
    const float * qclip = (const float *) (PB + a.qclip_w);
    const float * relclip = (const float *) (PB + a.relclip_w);
    const float * relb = (const float *) (PB + a.relbias_w);

    const v4f sg4 = IS_KV4 ? mk_v4f(
        kv4_rademacher_sign(sa.slot, g, lane * 4u + 0u),
        kv4_rademacher_sign(sa.slot, g, lane * 4u + 1u),
        kv4_rademacher_sign(sa.slot, g, lane * 4u + 2u),
        kv4_rademacher_sign(sa.slot, g, lane * 4u + 3u)) : mk_v4f(1.0f, 1.0f, 1.0f, 1.0f);

    v4f q[3];
    #pragma unroll
    for (int h = 0; h < 3; h++) {
        const uint H = g * 3u + (uint) h;
        const v4f qv = *(const v4f *) (At + a.q_off + H * HD + lane * 4u);
        const v4f qc = *(const v4f *) (qclip + H * HD + lane * 4u);
        const v4f prod = qv * qc;
        const float s2 = simd_sum(dot(prod, prod));
        const float f = clamp(QK_CLIP / (sqrt(s2) + 1e-6f), 0.0f, 1.0f) * q_tau * 0.08838834764831845f;
        v4f qh = prod * f;
        if (IS_KV4) qh = kv4_wht128_wave(qh * sg4, lane);
        q[h] = qh;
    }

    float r[3];
    #pragma unroll
    for (int h = 0; h < 3; h++) {
        const uint H = g * 3u + (uint) h;
        const float rv = (lane < 16u) ? (At[a.r_off + H * NREL + lane] * relclip[H * NREL + lane]) : 0.0f;
        float rn = rv * rv;
        rn += simd_shuffle_xor(rn, 1);
        rn += simd_shuffle_xor(rn, 2);
        rn += simd_shuffle_xor(rn, 4);
        rn += simd_shuffle_xor(rn, 8);
        r[h] = (lane < 16u) ? (rv * clamp(REL_CLIP / (sqrt(rn) + 1e-6f), 0.0f, 1.0f) * q_tau) : 0.0f;
    }

    float sink[3];
    #pragma unroll
    for (int h = 0; h < 3; h++) sink[h] = At[a.sink_off + g * 3u + (uint) h];

    float m[3] = {-INFINITY, -INFINITY, -INFINITY};
    float l[3] = {0.0f, 0.0f, 0.0f};
    v4f o[3] = {mk_v4f(0.0f, 0.0f, 0.0f, 0.0f), mk_v4f(0.0f, 0.0f, 0.0f, 0.0f), mk_v4f(0.0f, 0.0f, 0.0f, 0.0f)};

    const kv_t * KV = (const kv_t *) KV_raw;
    const uchar * KV4 = (const uchar *) KV_raw;
    const uint woff = NKV * (KV_PAGE * HD);

    for (uint pi = pi0; pi < pi1; pi++) {
        const SharedPageDesc & desc = DESCS[pi];
        const uint pid = desc.pid;
        const bool mine = active_q && (((desc.mask >> qb) & 1u) != 0u);
        const uint my_lp = active_q ? desc.lpage[qb] : 0u;

        const ulong base_kv4 = IS_KV4
            ? ((((ulong) sa.slot * (ulong) sa.n_pages + (ulong) pid) * (ulong) (2u * NKV) + (ulong) g) * (ulong) KV4_BLK_BYTES)
            : 0ul;
        const ulong base_kv = IS_KV4
            ? 0ul
            : ((((ulong) sa.slot * (ulong) sa.n_pages + (ulong) pid) * (ulong) (2u * NKV) + (ulong) g) * (ulong) (KV_PAGE * HD));

        for (uint off0 = 0u; off0 < KV_PAGE; off0 += 8u) {
            for (uint idx = tid; idx < 8u * 32u; idx += nthreads) {
                const uint kr = idx >> 5;
                const ushort kl = (ushort) (idx & 31u);
                const uint off = off0 + kr;
                if (IS_KIVI) {
                    const uchar * kh = kivi_half_cptr(KV4, sa.n_pages, pid, sa.slot, 0u, g, kivi_bits);
                    const uchar * vh = kivi_half_cptr(KV4, sa.n_pages, pid, sa.slot, 1u, g, kivi_bits);
                    ks[kr][kl] = kivi_load_v4_half(kh, kivi_half_is_4b(0u, kivi_bits), off, kl);
                    vs[kr][kl] = kivi_load_v4_half(vh, kivi_half_is_4b(1u, kivi_bits), off, kl);
                } else if (IS_KV4) {
                    const uchar * kb = KV4 + base_kv4;
                    const uchar * vb = kb + (ulong) (NKV * KV4_BLK_BYTES);
                    const float ksc = ((const float *) (kb + KV4_BLK_WORDS_B))[off];
                    const float vsc = ((const float *) (vb + KV4_BLK_WORDS_B))[off];
                    ks[kr][kl] = kv4_load_v4((const uint *) (kb + off * 64u), ksc, kl);
                    vs[kr][kl] = kv4_load_v4((const uint *) (vb + off * 64u), vsc, kl);
                } else {
                    const kv_t * krow = KV + base_kv + (ulong) off * HD;
                    const kv_t * vrow = KV + base_kv + (ulong) woff + (ulong) off * HD;
#ifdef KV8
                    const float ksc = kv_vscale(krow);
                    const float vsc = kv_vscale(vrow);
                    ks[kr][kl] = mk_v4f(mk_v4c(((const p_c4 *) krow)[kl])) * ksc;
                    vs[kr][kl] = mk_v4f(mk_v4c(((const p_c4 *) vrow)[kl])) * vsc;
#else
                    ks[kr][kl] = mk_v4f(((const v4h *) krow)[kl]);
                    vs[kr][kl] = mk_v4f(((const v4h *) vrow)[kl]);
#endif
                }
            }
            threadgroup_barrier(0);

            if (mine) {
                const uint p_base = my_lp * KV_PAGE + off0;
                for (uint kr = 0u; kr < 8u; kr++) {
                    const uint p = p_base + kr;
                    const v4f kv = ks[kr][lane];
                    const v4f vv = vs[kr][lane];
                    const uint dist = qpos - p;
                    const float rb = (dist < EXT && lane < 16u) ? relb[dist * NREL + lane] : 0.0f;
                    #pragma unroll
                    for (int h = 0; h < 3; h++) {
                        const float acc = dot(q[h], kv) + r[h] * rb;
                        const float score = simd_sum(acc) - sink[h];
                        const float mx = max(m[h], score);
                        const float sc = (m[h] == -INFINITY) ? 0.0f : exp(m[h] - mx);
                        const float pr = exp(score - mx);
                        l[h] = l[h] * sc + pr;
                        m[h] = mx;
                        o[h] = o[h] * sc + vv * pr;
                    }
                }
            }
            threadgroup_barrier(0);
        }
    }

    if (!active_q) return;
    const uint nsplit_q = sa.total_nsplit[qb];
    #pragma unroll
    for (int h = 0; h < 3; h++) {
        const uint H = g * 3u + (uint) h;
        float * P = At + a.part_off + (H * nsplit_q + sp) * (HD + 2u);
        if (lane == 0u) { P[0] = m[h]; P[1] = l[h]; }
        const uint d0 = 2u + lane * 4u;
        P[d0 + 0u] = o[h].x;
        P[d0 + 1u] = o[h].y;
        P[d0 + 2u] = o[h].z;
        P[d0 + 3u] = o[h].w;
    }
}

// Grid = (shared_splits, NKV, 1), block = ntok * 32.
// Slot 1 = PB, 2 = A, 3 = KV, 5 = SharedAttnBArgs, 8 = SharedPageDesc[n_desc].
extern "C" __global__ void k_attn_paged_shared_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                                 void * __b6, void * __b7, void * __b8) {
    k_attn_paged_shared_b_impl<0>((const uchar *) __b1, (float *) __b2, __b3, (const SharedPageDesc *) __b8,
                                  *(const SharedAttnBArgs *) __b5);
}

// Grid = (shared_splits, NKV, 1), block = ntok * 32.
// Slot 1 = PB, 2 = A, 3 = KV4, 5 = SharedAttnBArgs, 8 = SharedPageDesc[n_desc].
extern "C" __global__ void k_attn_paged_kv4_shared_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                                     void * __b6, void * __b7, void * __b8) {
    k_attn_paged_shared_b_impl<1>((const uchar *) __b1, (float *) __b2, __b3, (const SharedPageDesc *) __b8,
                                  *(const SharedAttnBArgs *) __b5);
}

// Grid = (shared_splits, NKV, 1), block = ntok * 32.
// Slot 1 = PB, 2 = A, 3 = KIVI, 5 = SharedAttnBArgs, 8 = SharedPageDesc[n_desc].
extern "C" __global__ void k_attn_paged_kivi_shared_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                                      void * __b6, void * __b7, void * __b8) {
    k_attn_paged_shared_b_impl<2>((const uchar *) __b1, (float *) __b2, __b3, (const SharedPageDesc *) __b8,
                                  *(const SharedAttnBArgs *) __b5);
}

// Atomic-free split-K combine for shared + private splits of `k_attn_paged[_kv4|_kivi]_shared_b`.
// Grid = (NH, ntok, 1), block = 32 (1 wave32 per (head, token), 4 dims/lane).
// Slot 2 = A, 5 = SharedAttnBArgs.
extern "C" __global__ void k_attn_shared_combine_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    float * A = (float *) __b2;
    const SharedAttnBArgs & sa = *(const SharedAttnBArgs *) __b5;
    const AttnArgs & a = sa.a;
    const uint H = blockIdx.x;
    const uint qb = blockIdx.y;
    if (qb >= sa.ntok) return;
    const ushort lane = (ushort) threadIdx.x;

    const uint nsplit_i = sa.total_nsplit[qb];
    float * At = A + (ulong) sa.slice[qb] * sa.tstride;
    const float * P = At + a.part_off + H * nsplit_i * (HD + 2u);
    float M = 0.0f;
    for (uint s = 0u; s < nsplit_i; s++) M = max(M, P[s * (HD + 2u)]);
    float L = exp(-M);
    v4f O = mk_v4f(0.0f, 0.0f, 0.0f, 0.0f);
    const uint d0 = 2u + lane * 4u;
    for (uint s = 0u; s < nsplit_i; s++) {
        const float ms = P[s * (HD + 2u)];
        if (ms != -INFINITY) {
            const float w = exp(ms - M);
            L += w * P[s * (HD + 2u) + 1u];
            const float * Ps = P + s * (HD + 2u) + d0;
            O += mk_v4f(Ps[0], Ps[1], Ps[2], Ps[3]) * w;
        }
    }
    v4f out4 = O * (1.0f / L);
    if (sa.is_kv4 == 1u) {
        const uint g = H / 3u;
        const v4f sg4 = mk_v4f(
            kv4_rademacher_sign(sa.slot, g, lane * 4u + 0u),
            kv4_rademacher_sign(sa.slot, g, lane * 4u + 1u),
            kv4_rademacher_sign(sa.slot, g, lane * 4u + 2u),
            kv4_rademacher_sign(sa.slot, g, lane * 4u + 3u));
        out4 = kv4_wht128_wave(out4, lane) * sg4;
    }
    const v4f gt = *(const v4f *) (At + a.gate_off + H * HD + lane * 4u);
    *(v4f *) (At + a.out_off + H * HD + lane * 4u) = out4 * mk_v4f(sigm(gt.x), sigm(gt.y), sigm(gt.z), sigm(gt.w));
}

#include "hip_dspark.hip"

#endif
