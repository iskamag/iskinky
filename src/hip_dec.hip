#pragma once
// Hand-written decode kernels for the ROCm port (gfx1030, wave32, 64 KiB LDS/workgroup).
//
// These replace three mechanically translated Metal kernels, with the *same* numerics (same
// dequantization, fp32 accumulation, same epilogues) and the same buffer-slot ABI, but organised
// around what the card is good at. `hip/gen.py` appends `#include "hip_dec.hip"` to the generated
// kernels, so the Metal-derived layouts (block_q4_K, block_q6_K, block_q8_0, block_q5_0), the
// argument structs (Seg, MvArgs, MoeArgs) and the shared helpers (mv_epilogue, topk_sg, last_tg,
// simd_*, h16) are already in scope here.
//
// Why the layouts below: a decode step is 2.2 GiB of weight reads against ~4 ms of DRAM time, so the
// only thing that matters is fetching the quantized weights at full bandwidth. The translated kernels
// give each lane 1/4 of a superblock's activations and read the nibbles as four 2-byte loads per
// 8 bytes, which leaves the L1/L2 to coalesce; here each lane owns one 32-bit word of `qs` per
// superblock, so a weight fetch is a single fully coalesced 128-byte wave transaction per superblock
// per row, and the per-row activation vector is read as float4 (and reused across the rows a wave
// owns).
//
//   k_mv        segmented matvec: segments of Q4_K / Q6_K / bf16 rows, optional post-conv epilogue,
//               optional fused router top-k. 16 rows per 128-thread workgroup (4 per wave).
//   k_moe_gu    gate+up for TOPK routed experts, Q4_K, SiTU. 2 columns (4 rows) per wave.
//   k_moe_down  down projection of TOPK experts (Q8_0/Q5_0) + top-k weighted sum, post-conv and
//               residual. 4 rows per wave, all TOPK experts in every row pass.

// ------------------------------------------------------------------------------------------------
// deq16 with the parameter buffer's fp16 type. Type 1 needs no codebook: the source row already holds
// the 16 halves the prefill GEMM's tile wants, so it is two 16-byte copies. (Type 30, bf16, still goes
// through the generated deq16; hand-written kernels call this wrapper instead.)
__device__ __forceinline__ void deq16_any(const uchar * row, uint wtype, uint k0, h16 * out) {
    if (wtype == 1) {
        *(v4u *)(out + 0) = *(const v4u *)(row + 2 * k0);
        *(v4u *)(out + 8) = *(const v4u *)(row + 2 * k0 + 16);
        return;
    }
    deq16(row, wtype, k0, out);
}

// Read-only-capable mv_epilogue wrapper: `S.epi == 3` computes the exact 4-tap post-conv + residual
// without mutating `CS` (used by post-real-tail Read-Only Lazy Contrast Coda).
__device__ __forceinline__ void mv_epilogue_ro(Seg & S, uint row, float y, float * A, float * CS, const uchar * PB) {
    if (S.epi == 0) { A[S.out_off + row] = y; return; }
    float * h = CS + S.cs_off + row * 3;
    const float * w = (const float *) (PB + S.convw_off) + row * 4;
    const float h0 = h[0], h1 = h[1], h2 = h[2];
    const float conv = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * y;
    if (S.epi != 3) { h[0] = h1; h[1] = h2; h[2] = y; }
    float o = (y + conv) * 0.4472135954999579f;
    if (S.res_off >= 0) o += A[S.res_off + row];
    A[S.out_off + row] = o;
}

// ------------------------------------------------------------------------------------------------
// Q4_K superblock = 144 B: d(f16) dmin(f16) scales[12] qs[128]  -> 256 weights.
// `qs` is consumed in eight 32-byte groups; byte o of group g holds weight g*64+o in its low nibble
// and weight g*64+32+o in its high nibble, with a 6-bit (scale, min) pair per 32 weights.
//
// Lane l of a wave owns qs word l = bytes 4l..4l+3, i.e. g = l/8, q = 4*(l%8):
//   low nibbles  -> weights g*64 + q + 0..3          (activation xa)
//   high nibbles -> weights g*64 + 32 + q + 0..3     (activation xb)
// which is exactly the (sc[2g], min[2g]) and (sc[2g+1], min[2g+1]) pair, so one lane needs four
// 6-bit fields of the superblock header and nothing else.

// 6-bit (scale, min) of the two sub-blocks a lane needs, branchlessly: `hi ? .. : ..` is a select,
// not a divergent branch (lanes 0-15 of a wave take the other path than 16-31, and a branch here
// costs the whole wave a re-convergence on every superblock of every row).
__device__ __forceinline__ void k4_scale_min_pair(uint g, uint hy, uint hz, uint hw, float & sc0, float & m0, float & sc1, float & m1) {
    const uint j = 2 * g;                       // sub-blocks 2g (low nibbles) and 2g+1 (high nibbles)
    const bool hi = j >= 4;
    const uint sh = 8 * (j & 3u);               // scales[0..3] -> hy, [4..7] -> hz, [8..11] -> hw
    const uint a = ((hi ? hw : hy) >> sh) & 0xFFFFu;             // scale bytes of both sub-blocks
    const uint b = ((hi ? hy : hz) >> sh) & 0xFFFFu;             // scale high bits / min bytes
    const uint c = (hz >> sh) & 0xFFFFu;                         // min high bits (only the `hi` form)
    const uint l0 = a & 0x3Fu, l1 = (a >> 8) & 0x3Fu, n0 = b & 0x3Fu, n1 = (b >> 8) & 0x3Fu;
    const uint h0 = (a & 0xFu) | ((b & 0xC0u) >> 2), h1 = ((a >> 8) & 0xFu) | (((b >> 8) & 0xC0u) >> 2);
    const uint h2 = ((a >> 4) & 0xFu) | ((c & 0xC0u) >> 2), h3 = ((a >> 12) & 0xFu) | (((c >> 8) & 0xC0u) >> 2);
    sc0 = (float)(hi ? h0 : l0);
    sc1 = (float)(hi ? h1 : l1);
    m0  = (float)(hi ? h2 : n0);
    m1  = (float)(hi ? h3 : n1);
}

// x . (four packed nibbles): one lane's share of a 32-weight sub-block
__device__ __forceinline__ float nib_dot(v4f x, uint q) {
    return x.x * (float)(q & 0xFu)
         + x.y * (float)((q >> 8) & 0xFu)
         + x.z * (float)((q >> 16) & 0xFu)
         + x.w * (float)((q >> 24) & 0xFu);
}

template <int NR>
__device__ __forceinline__ void dot_q4k_w(const uchar * const * wp, int nb, const float * x, uint lane, float * acc) {
    const uint g = lane >> 3, q = (lane & 7u) << 2;
    for (int ib = 0; ib < nb; ib++) {
        const float * xs = x + ib * 256 + g * 64 + q;
        const v4f xa = *(const v4f *)xs;              // weights g*64 + q + 0..3
        const v4f xb = *(const v4f *)(xs + 32);       // weights g*64 + 32 + q + 0..3
        const float sa = xa.x + xa.y + xa.z + xa.w;
        const float sb = xb.x + xb.y + xb.z + xb.w;
        #pragma unroll
        for (int r = 0; r < NR; r++) {
            const uchar * b = wp[r] + ib * 144;
            const uint4 h = *(const uint4 *)b;                      // d, dmin, scales[12] in one load
            const uint u = *(const uint *)(b + 16 + 4 * lane);
            const h16 dh = as_type<h16>((ushort)(h.x & 0xFFFFu)), dmh = as_type<h16>((ushort)(h.x >> 16));
            const float d = (float)dh, dm = (float)dmh;
            float sc0, m0, sc1, m1;
            k4_scale_min_pair(g, h.y, h.z, h.w, sc0, m0, sc1, m1);
            const float lo = nib_dot(xa, u & 0x0f0f0f0fu);
            const float hi = nib_dot(xb, (u >> 4) & 0x0f0f0f0fu);
            acc[r] += d * (sc0 * lo + sc1 * hi) - dm * (m0 * sa + m1 * sb);
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Q6_K superblock = 210 B: ql[128] qh[64] scales[16](i8) d(f16)  -> 256 weights, two 128-weight
// halves. In each half, ql byte l (l = 0..31) contributes four weights, at positions l, l+32, l+64,
// l+96, scaled by the int8 scales[l/16], [l/16 + 2], [+4], [+6] and with 2 qh bits added to each.
//
// Lane l takes the two l-values 2*(l%16), 2*(l%16)+1 of half l/16: three 16-bit ql/qh loads (the
// wave covers the whole 128-byte ql of a superblock in one transaction) and four float2 activation
// loads, for 8 weights.

template <int NR>
__device__ __forceinline__ void dot_q6k_w(const uchar * const * wp, int nb, const float * x, uint lane, float * acc) {
    const uint h = lane >> 4, j = lane & 15u, k = 2 * j;
    for (int ib = 0; ib < nb; ib++) {
        const float * xs = x + ib * 256 + h * 128;
        const v2f x0 = *(const v2f *)(xs + k);
        const v2f x1 = *(const v2f *)(xs + 32 + k);
        const v2f x2 = *(const v2f *)(xs + 64 + k);
        const v2f x3 = *(const v2f *)(xs + 96 + k);
        #pragma unroll
        for (int r = 0; r < NR; r++) {
            const uchar * b = wp[r] + ib * 210;
            const uint qa = *(const ushort *)(b + 64 * h + k);          // ql[k], ql[k+1]
            const uint qb = *(const ushort *)(b + 64 * h + 32 + k);     // ql[k+32], ql[k+33]
            const uint qh = *(const ushort *)(b + 128 + 32 * h + k);    // qh[k], qh[k+1]
            const uchar * sc = b + 192 + 8 * h;      // 8 scale bytes per 128-weight half
            const uint is = j >> 3;
            const float s0 = (float)(signed char)sc[is], s1 = (float)(signed char)sc[is + 2];
            const float s2 = (float)(signed char)sc[is + 4], s3 = (float)(signed char)sc[is + 6];
            const float d = (float)*(const h16 *)(b + 208);
            float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                const uint ql0 = (qa >> (8 * i)) & 0xFFu, ql1 = (qb >> (8 * i)) & 0xFFu, hb = (qh >> (8 * i)) & 0xFFu;
                const float v0 = (float)(int)((ql0 & 0xFu) | ((hb & 0x03u) << 4)) - 32.0f;
                const float v1 = (float)(int)((ql1 & 0xFu) | ((hb & 0x0Cu) << 2)) - 32.0f;
                const float v2 = (float)(int)((ql0 >> 4)   | (hb & 0x30u))       - 32.0f;
                const float v3 = (float)(int)((ql1 >> 4)   | ((hb & 0xC0u) >> 2)) - 32.0f;
                const float e0 = i ? x0.y : x0.x, e1 = i ? x1.y : x1.x;
                const float e2 = i ? x2.y : x2.x, e3 = i ? x3.y : x3.x;
                t0 += e0 * v0; t1 += e1 * v1; t2 += e2 * v2; t3 += e3 * v3;
            }
            acc[r] += d * (s0 * t0 + s1 * t1 + s2 * t2 + s3 * t3);
        }
    }
}

// ------------------------------------------------------------------------------------------------
// bf16 rows (wtype 30, the parameter buffer): 256 values per wave step, 8 per lane, as two 16-byte
// weight loads and two float4 activation loads -- the same shape as the Metal dot_bf16.
template <int NR>
__device__ __forceinline__ void dot_bf16_w(const uchar * const * wp, int K, const float * x, uint lane, float * acc) {
    #pragma unroll 2
    for (int i = lane * 8; i < K; i += 256) {
        const v4f xa = *(const v4f *)(x + i), xb = *(const v4f *)(x + i + 4);
        #pragma unroll
        for (int r = 0; r < NR; r++) {
            const v4us a = *(const v4us *)(wp[r] + 2 * i);
            const v4us b = *(const v4us *)(wp[r] + 2 * i + 8);
            const v4f wa = mk_v4f(as_type<float>(uint(a.x) << 16), as_type<float>(uint(a.y) << 16),
                                  as_type<float>(uint(a.z) << 16), as_type<float>(uint(a.w) << 16));
            const v4f wb = mk_v4f(as_type<float>(uint(b.x) << 16), as_type<float>(uint(b.y) << 16),
                                  as_type<float>(uint(b.z) << 16), as_type<float>(uint(b.w) << 16));
            acc[r] += dot(xa, wa) + dot(xb, wb);
        }
    }
}

// ------------------------------------------------------------------------------------------------
// fp16 rows (wtype 1, the parameter buffer): the same 8-values-per-lane layout as dot_bf16_w, but
// gfx1030 dots fp16 pairs at 2 MAC/instr (v_dot2_f32_f16) where bf16 has no dot instruction. The fp32
// activation vector is rounded to fp16 once per step and reused by every row of the wave; each row
// keeps two accumulator chains so the four fdot2 per row are not one dependency chain.
__device__ __forceinline__ float d_fdot2(v2h a, v2h b, float c) { return __builtin_amdgcn_fdot2(a, b, c, false); }

template <int NR>
__device__ __forceinline__ void dot_f16_w(const uchar * const * wp, int K, const float * x, uint lane, float * acc) {
    float lo[NR] = {}, hi[NR] = {};
    #pragma unroll 2
    for (int i = lane * 8; i < K; i += 256) {
        const v2h xa0 = mk_v2h(*(const v2f *)(x + i)), xa1 = mk_v2h(*(const v2f *)(x + i + 2));
        const v2h xb0 = mk_v2h(*(const v2f *)(x + i + 4)), xb1 = mk_v2h(*(const v2f *)(x + i + 6));
        #pragma unroll
        for (int r = 0; r < NR; r++) {
            const v4u w = *(const v4u *)(wp[r] + 2 * i);     // one 16-byte weight fetch per row
            lo[r] = d_fdot2(as_type<v2h>(w.x), xa0, lo[r]);
            lo[r] = d_fdot2(as_type<v2h>(w.y), xa1, lo[r]);
            hi[r] = d_fdot2(as_type<v2h>(w.z), xb0, hi[r]);
            hi[r] = d_fdot2(as_type<v2h>(w.w), xb1, hi[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < NR; r++) acc[r] += lo[r] + hi[r];
}

// ------------------------------------------------------------------------------------------------
// Q8_0 rows with int8 activations (dp4a).
//
// Q8_0 is 34 B / 32 values: fp16 d + 32 int8, so a dot is eight `sdot4` (V_DOT4_I32_I8: 4 int8 MACs in
// one instruction) once the activation vector has been staged as int8 with one scale per 32 values --
// the same q8_1-style layout llama.cpp uses for its int8 dots (d = max|x| / 127). Feeding fp32
// activations instead would cost ~8x the instructions for the same bytes; Q8_0 at 8.5 bpw is DRAM-bound
// (fmtbench: 472 GMAC/s = 502 GB/s), and it is 1.67 GB of the 2.47 GB a decode token reads.
//
// The staging is per workgroup (one read of the activation vector) and the branch is uniform because a
// workgroup serves one segment.
#define XQ_MAX 4096          // K <= 3072 in this model (2304 for E, 3072 for attn_output)

__device__ __forceinline__ void quant_x_i8(const float * x, uint K, signed char * xq, float * xd, uint tid, uint nthr) {
    for (uint b = tid; b < K / 32; b += nthr) {
        const float * xb = x + b * 32;
        float mx = 0;
        #pragma unroll
        for (int i = 0; i < 32; i++) mx = fmaxf(mx, fabsf(xb[i]));
        const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
        xd[b] = mx > 0.0f ? mx / 127.0f : 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; i++) xq[b * 32 + i] = (signed char) min(max(__float2int_rn(xb[i] * inv), -127), 127);
    }
}

// one Q8_0 row: lane l owns block b = l, l + 32, ..., so a wave reads 32 consecutive 34-byte blocks
// (1088 B) in one sweep and the staged activation block once per row.
template <int NR>
__device__ __forceinline__ void dot_q8_0_w(const uchar * const * wp, int nb, const signed char * xq, const float * xd, uint lane, float * acc) {
    // blocks outer, rows inner: the NR row loads of one activation block are independent, so a wave keeps
    // several 34-byte fetches in flight instead of walking one row's blocks in sequence. Each row still
    // accumulates its blocks in ascending b, so the sums and their addition order are unchanged.
    float s[NR] = {};
    #pragma unroll 2
    for (int b = lane; b < nb; b += 32) {
        const signed char * xb = xq + b * 32;
        const float xdb = xd[b];
        #pragma unroll
        for (int rr = 0; rr < NR; rr++) {
            const uchar * blk = wp[rr] + b * 34;
            int isum = 0;
            #pragma unroll
            for (int i = 0; i < 8; i++)
                isum = __builtin_amdgcn_sdot4(*(const int *)(blk + 2 + 4 * i), *(const int *)(xb + 4 * i), isum, false);
            s[rr] += (float)*(const h16 *)blk * xdb * (float)isum;
        }
    }
    #pragma unroll
    for (int rr = 0; rr < NR; rr++) acc[rr] += s[rr];
}

// one dot for whichever format the segment carries (uniform per workgroup)
template <int NR>
__device__ __forceinline__ void mv_dot(const Seg & S, const uchar * const * wp, const float * x,
                                      const signed char * xq, const float * xd, uint lane, float * sumf) {
    if (S.wtype == 12) dot_q4k_w<NR>(wp, S.K / 256, x, lane, sumf);
    else if (S.wtype == 14) dot_q6k_w<NR>(wp, S.K / 256, x, lane, sumf);
    else if (S.wtype == 8) dot_q8_0_w<NR>(wp, S.K / 32, xq, xd, lane, sumf);
    else if (S.wtype == 1) dot_f16_w<NR>(wp, S.K, x, lane, sumf);
    else dot_bf16_w<NR>(wp, S.K, x, lane, sumf);
}

// ------------------------------------------------------------------------------------------------
// segmented matvec (attention projections, router, lm_head). 128 threads, 16 rows per workgroup; a dispatch
// that hosts a fused k_mix is launched with 768 threads but still maps its rows to 4 waves (see args.pad).
#define DMV_NSG 4
#define DMV_NR 8

// Counters for the fused FFN mix (Engine::layer, opt-in via INK_FUSE_MIX): block 0 of the consuming
// k_mv_mix publishes DMV_MIX_F, the other blocks spin on it, and the last block to finish resets it.
#define DMV_MIX_F 13
#define DMV_MIX_D 14

// FUSE=false is the plain matvec (its shared memory stays at 4.2 KB, which the big dispatches need for
// occupancy); FUSE=true is the same body plus the FFN mix on block 0, exported as k_mv_mix and used only
// for the router/controller launches (4-8 workgroups), where the extra 3.5 KB of shared memory is free.
template <bool FUSE>
__device__ __forceinline__ void k_mv_body(void * __b0, void * __b1, void * __b2, void * __b3,
                                         void * __b4, void * __b5, void * __b6, void * __b7) {
    const uchar * W = (const uchar *)__b0;
    const uchar * PB = (const uchar *)__b1;
    float * A = (float *)__b2;
    float * CS = (float *)__b4;
    MvArgs & args = *(MvArgs *)__b5;
    atomic_uint * CTR = (atomic_uint *)__b7;
    __shared__ uint flag;
    const uint tg = blockIdx.x, ntg = gridDim.x;
    const uint sg = threadIdx.x >> 5, lane = threadIdx.x & 31;

    uint si = 0;
    while (si + 1 < args.nseg && tg >= args.seg[si + 1].tg_start) si++;
    Seg & S = args.seg[si];
    // pad0 carries this segment's rows per wave (0 = the default 8). A layer's projections are short
    // segments of a big matrix: lm_head (201024 rows) has plenty of workgroups at 8 rows/wave, while
    // `wo` (2304 rows) would only get 72 of them - 288 waves on the whole card - and run at 124 GB/s
    // instead of ~400. Four rows/wave for those costs nothing on the long segments.
    const uint nr = S.pad0 ? S.pad0 : DMV_NR;
    // args.pad != 0: this dispatch carries the layer's FFN mix (a MixJob in __b3, 768 threads; k_mv_mix).
    // Block 0 computes it while the other blocks wait, then the matvec reads the vector it produced. The
    // whole 768-thread block is required: k_mix_impl reduces over 24 threadgroup barriers. The matvec itself
    // still uses DMV_NSG waves, so block 0's share of it (after the mix) stays 1/grid.
    if (FUSE && args.pad != 0) {
        if (tg == 0) {
            k_mix_impl(PB, A, (MixJob *)__b3, mk_v2u(0u, 0u), (ushort)threadIdx.x, sg, lane);
            __syncthreads();
            if (threadIdx.x == 0) { __threadfence(); atomicExch(CTR + DMV_MIX_F, 1u); }
        } else {
            if (threadIdx.x == 0) while (atomicAdd(CTR + DMV_MIX_F, 0u) == 0u) {}
            __syncthreads();
            __threadfence();
        }
    }
    const uint row0 = (tg - S.tg_start) * (DMV_NSG * nr) + sg * nr;
    const bool matvec = sg < DMV_NSG;
    // Q8_0 rows are dotted against int8 activations (see quant_x_i8); one workgroup serves one segment,
    // so the branch and the barrier are uniform.
    __shared__ signed char xq[XQ_MAX];
    __shared__ float xd[XQ_MAX / 32];
    if (S.wtype == 8) {
        quant_x_i8(A + S.in_off, S.K, xq, xd, threadIdx.x, blockDim.x);
        __syncthreads();
    }
    if (matvec && row0 < S.nrows) {
        const ulong wbase = ulong(S.w_hi) << 32 | S.w_lo;
        const uchar * base = (S.wtype == 30 || S.wtype == 1) ? PB : W;
        const uchar * wp[DMV_NR];
        #pragma unroll
        for (int rr = 0; rr < DMV_NR; rr++) {
            const uint r2 = (rr < nr) && (row0 + rr < S.nrows) ? row0 + rr : S.nrows - 1;
            wp[rr] = base + wbase + (ulong)r2 * S.row_bytes;
        }
        float sumf[DMV_NR] = {};
        const float * x = A + S.in_off;
        if (nr == DMV_NR) mv_dot<DMV_NR>(S, wp, x, xq, xd, lane, sumf);
        else if (nr == 4) mv_dot<4>(S, wp, x, xq, xd, lane, sumf);
        else mv_dot<2>(S, wp, x, xq, xd, lane, sumf);
        if (S.epi == 2) {
            // fp16 output, rows (row0, row0+1) and (row0+2, row0+3) as half2 pairs
            h16 * oh = (h16 *)(A + S.out_off);
            for (uint p = 0; p < nr; p += 2) {
                const float y0 = simd_sum(sumf[p]), y1 = simd_sum(sumf[p + 1]);
                if (lane == 0) {
                    if (row0 + p + 1 < S.nrows) *(v2h *)(oh + row0 + p) = mk_v2h((h16)y0, (h16)y1);
                    else if (row0 + p < S.nrows) oh[row0 + p] = (h16)y0;
                }
            }
        } else {
            for (uint rr = 0; rr < nr; rr++) {
                const float y = simd_sum(sumf[rr]);
                if (lane == 0 && row0 + rr < S.nrows) mv_epilogue_ro(S, row0 + rr, y, A, CS, PB);
            }
        }
    }
    // fused router top-k, once per step (the last workgroup of the dispatches that asked for it)
    if (args.post == 1 && last_tg(CTR + args.ctr, ntg, sg * 32 + lane, &flag) && sg == 0)
        topk_sg(A, PB, args.seg[0].out_off, args.bias_off, args.sel_off, args.wscale, lane);
    // every block is past the mix's spin here: reset its flag for the next dispatch
    if (FUSE && args.pad != 0 && last_tg(CTR + DMV_MIX_D, ntg, sg * 32 + lane, &flag) && sg == 0)
        atomicExch(CTR + DMV_MIX_F, 0u);
}

extern "C" __global__ void k_mv(void * __b0, void * __b1, void * __b2, void * __b3,
                                void * __b4, void * __b5, void * __b6, void * __b7) {
    k_mv_body<false>(__b0, __b1, __b2, __b3, __b4, __b5, __b6, __b7);
}

extern "C" __global__ void k_mv_mix(void * __b0, void * __b1, void * __b2, void * __b3,
                                    void * __b4, void * __b5, void * __b6, void * __b7) {
    k_mv_body<true>(__b0, __b1, __b2, __b3, __b4, __b5, __b6, __b7);
}

// ------------------------------------------------------------------------------------------------
// k_ctrl_apply with fp16 gain/forget matrices (wtype 1). Same job list, epilogue and reductions as the
// generated kernel in kernels.hip (and the same bf16 -> f32 numerics when the weights were bf16); the
// 8-weight channel dot runs on fdot2. Decode only: prefill's controller GEMMs go through k_gemm_p.
extern "C" __global__ void k_ctrl_apply_f16(void * __b0, void * __b1, void * __b2, void * __b3,
                                            void * __b4, void * __b5, void * __b6, void * __b7) {
    const uchar * PB = (const uchar *)__b1;
    float * A = (float *)__b2;
    CtrlArgs & a = *(CtrlArgs *)__b5;
    atomic_uint * CTR = (atomic_uint *)__b7;
    const v3u tg = mk_v3u(blockIdx.x, blockIdx.y, blockIdx.z);
    const v3u ntg = mk_v3u(gridDim.x, gridDim.y, gridDim.z);
    const ushort tid = ((ushort)threadIdx.x), sg = ((ushort)(threadIdx.x >> 5)), lane = ((ushort)(threadIdx.x & 31));
    __shared__ float sh[32];
    __shared__ uint flag;
    CtrlJob & J = a.job[tg.y];
    const uint tok = tg.z;
    const ulong toff = (ulong)tok * a.tstride;
    const uint ch = tg.x * 32 + sg * 4 + lane / 8;
    const uint p = lane % 8;
    float g[8];
    for (int i = 0; i < 8; i++) g[i] = A[J.out_off + tok * 64 + p * 8 + i];
    const v4u ga = *(const v4u *)(PB + J.gain_off + ch * 128 + p * 16);
    const v4u fa = *(const v4u *)(PB + J.forget_off + ch * 128 + p * 16);
    const v2f q0 = mk_v2f(g[0], g[1]), q1 = mk_v2f(g[2], g[3]);
    const v2f q2 = mk_v2f(g[4], g[5]), q3 = mk_v2f(g[6], g[7]);
    const v2f ha0 = mk_v2f(as_type<v2h>(ga.x)), ha1 = mk_v2f(as_type<v2h>(ga.y));
    const v2f ha2 = mk_v2f(as_type<v2h>(ga.z)), ha3 = mk_v2f(as_type<v2h>(ga.w));
    const v2f hf0 = mk_v2f(as_type<v2h>(fa.x)), hf1 = mk_v2f(as_type<v2h>(fa.y));
    const v2f hf2 = mk_v2f(as_type<v2h>(fa.z)), hf3 = mk_v2f(as_type<v2h>(fa.w));
    float dg = (ha0.x * q0.x + ha0.y * q0.y) + (ha1.x * q1.x + ha1.y * q1.y)
             + (ha2.x * q2.x + ha2.y * q2.y) + (ha3.x * q3.x + ha3.y * q3.y);
    float df = (hf0.x * q0.x + hf0.y * q0.y) + (hf1.x * q1.x + hf1.y * q1.y)
             + (hf2.x * q2.x + hf2.y * q2.y) + (hf3.x * q3.x + hf3.y * q3.y);
    dg += simd_shuffle_xor(dg, 1); dg += simd_shuffle_xor(dg, 2); dg += simd_shuffle_xor(dg, 4);
    df += simd_shuffle_xor(df, 1); df += simd_shuffle_xor(df, 2); df += simd_shuffle_xor(df, 4);
    float o = 0;
    if (p == 0) {
        const float u = A[J.u_off + toff + ch], m = A[J.m_off + toff + ch];
        o = u - tanh(df) * u + tanh(dg) * m;
        A[J.res_out + toff + ch] = o;
    }
    const float ss = tg_sum(o * o, sh, sg, lane, 8);
    if (tid == 0) A[J.ss_off + tok * 128 + tg.x] = ss;
    if (J.norm_w >= 0 && last_tg(CTR + J.ctr, ntg.x, tid, &flag)) {
        float t = 0;
        for (uint i = 0; i < ntg.x; i++) t += A[J.ss_off + tok * 128 + i];
        const float r = rsqrt(t / E + 1e-6f);
        const float * w = (const float *)(PB + J.norm_w);
        for (uint i = tid; i < E; i += 256) A[J.res_out + toff + i] *= r * w[i];
    }
}

// ------------------------------------------------------------------------------------------------
// IQ4_XS rows (136 B / 256 values, hip_dec.hip's k_moe_gu variant).
//
// Header: fp16 d, u16 scales_h, u8 scales_l[4], then 128 B qs. Eight 32-value sub-blocks; sub-block ib
// is scaled by d * (ls(ib) - 32) and its 16 qs bytes hold value j in the low nibble and value j+16 in
// the high one, both through the 16-entry codebook (see deq16_iq4xs for the layout).
//
// Lane l owns qs bytes 4l..4l+3 = sub-block ib = l/4, columns j = 4*(l%4)..+3, so it needs the four
// activations x[ib*32 + j .. +3] (low nibbles) and x[ib*32 + 32/2 + j .. +3] (high nibbles): two float4
// loads that every row of the wave reuses. Per 8 weights a row costs one 8-byte header load, one qs
// dword, two codebook lookups and eight fp32 FMAs, i.e. ~3 instructions per weight against a 16
// instruction/weight budget at DRAM peak (IQ4_XS is 0.531 B/weight).
template <int NR>
__device__ __forceinline__ void dot_iq4xs_w(const uchar * const * wp, int nb, const float * x, uint lane, float * acc) {
    const uint ib = lane >> 2, j = (lane & 3u) << 2;
    for (int b = 0; b < nb; b++) {
        const float * xs = x + b * 256 + ib * 32 + j;
        const v4f xa = *(const v4f *) xs;              // weights ib*32 + j + 0..3
        const v4f xb = *(const v4f *) (xs + 16);       // weights ib*32 + 16 + j + 0..3
        #pragma unroll
        for (int r = 0; r < NR; r++) {
            const uchar * blk = wp[r] + b * 136;
            const uint2 h = *(const uint2 *) blk;                          // d | scales_h, scales_l
            const uint sl = (h.y >> (8 * (ib >> 1))) & 0xFFu;
            const int ls = (int)(((sl >> (4 * (ib & 1))) & 0xFu) | (((h.x >> (16 + 2 * ib)) & 3u) << 4));
            const float d = (float)as_type<h16>((ushort)(h.x & 0xFFFFu)) * (float)(ls - 32);
            uint u; __builtin_memcpy(&u, blk + 8 + 4 * lane, 4);
            const float lo = dot(xa, mk_v4f(as_type<v4c>(iq4_lut16((int)(u & 0x0F0F0F0Fu)))));
            const float hi = dot(xb, mk_v4f(as_type<v4c>(iq4_lut16((int)((u >> 4) & 0x0F0F0F0Fu)))));
            acc[r] += d * (lo + hi);
        }
    }
}

// ------------------------------------------------------------------------------------------------
// fused expert gate+up (Q4_K or IQ4_XS) + SiTU. One wave per 2 columns: rows i and i+1 of `gate_up` are the
// gate halves, rows FF+i and FF+i+1 the up halves; activations are read once per column pair.
#define GU_COLS 1

__device__ __forceinline__ float situ(float gt, float up, const MoeArgs & a) {
    return a.beta * tanh(gt / a.beta) * sigm(gt) * (a.lbeta > 0 ? a.lbeta * tanh(up / a.lbeta) : up);
}

extern "C" __global__ void k_moe_gu(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    float * A = (float *)__b2;
    const MoeArgs & a = *(const MoeArgs *)__b5;
    const uint sg = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const uint k = blockIdx.y;
    const int e = (int)A[a.sel_off + k];
    const uint i0 = (blockIdx.x * nw + sg) * GU_COLS;
    if (i0 >= FF) return;
    const ulong base = (ulong(a.gu_hi) << 32 | a.gu_lo) + (ulong)e * a.gu_expert_bytes;
    const uchar * wp[2 * GU_COLS];
    #pragma unroll
    for (int c = 0; c < GU_COLS; c++) {
        const uint col = (i0 + c < FF) ? i0 + c : FF - 1;
        wp[c] = (const uchar *)base + (ulong)col * a.gu_row_bytes;
        wp[GU_COLS + c] = (const uchar *)base + (ulong)(FF + col) * a.gu_row_bytes;
    }
    float acc[2 * GU_COLS] = {};
    // one type per tensor, so the branch is uniform across the whole dispatch
    if (a.gu_type == 23) dot_iq4xs_w<2 * GU_COLS>(wp, E / 256, A + a.x_off, lane, acc);
    else dot_q4k_w<2 * GU_COLS>(wp, E / 256, A + a.x_off, lane, acc);
    #pragma unroll
    for (int c = 0; c < GU_COLS; c++) {
        const float gt = simd_sum(acc[c]), up = simd_sum(acc[GU_COLS + c]);
        if (lane == 0 && i0 + c < FF) A[a.act_off + k * FF + i0 + c] = situ(gt, up, a);
    }
}

// ------------------------------------------------------------------------------------------------
// expert down projection (Q8_0 / Q5_0 / IQ4_NL) + top-k weighted sum + post-conv + residual.
// A wave owns DN_RW output rows and walks all TOPK experts x 36 32-weight blocks (288 = 9*32 items),
// so the activation block of one (expert, block) is loaded once for DN_RW rows (the translated kernel
// reloads it per 2 rows). Block 34 B / 22 B reads are 16-byte chunks, as in the Metal down_rows.
#define DN_RW 8        // maximum rows per wave; the engine picks 4 (default) or 8 (INK_STRICT_PARITY)
#define DN_MAX 8

// IQ4_NL against staged int8 activations: eight sdot4 per 32 weights (the codebook lookup still has
// to be done per row, but the activation side is free and 4x smaller than the fp32 xv[8]).
__device__ __forceinline__ float dn_row_iq4nl_i8(const uchar * rowp, int b, const signed char * xb, float xs) {
    const uchar * bq = rowp + b * 18;
    int isum = 0;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        uint u; __builtin_memcpy(&u, bq + 2 + 4 * i, 4);
        isum = __builtin_amdgcn_sdot4(iq4_lut16((int)(u & 0x0F0F0F0Fu)), *(const int *)(xb + 4 * i), isum, false);
        isum = __builtin_amdgcn_sdot4(iq4_lut16((int)((u >> 4) & 0x0F0F0F0Fu)), *(const int *)(xb + 16 + 4 * i), isum, false);
    }
    return (float)*(const h16 *)bq * xs * (float)isum;
}

__device__ __forceinline__ float dn_row(const uchar * rowp, uint type, int b, const v4f (&xv)[8]) {
    float sum = 0;
    if (type == 8) {
        const uchar * bq = rowp + b * 34;
        const p_c4 * q = (const p_c4 *)(bq + 2);
        #pragma unroll
        for (int i = 0; i < 8; i++) sum += dot(xv[i], mk_v4f(mk_v4c(q[i])));
        sum *= (float)*(const h16 *)bq;
    } else if (type == 20) {
        // IQ4_NL: 18 B / 32 values = fp16 d + 16 packed nibbles; j and j+16 come from one qs byte
        // (low/high nibble), and xv[i] / xv[4 + i] are the matching four activations.
        const uchar * bq = rowp + b * 18;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            uint u; __builtin_memcpy(&u, bq + 2 + 4 * i, 4);
            const v4f lo = mk_v4f(as_type<v4c>(iq4_lut16((int)(u & 0x0F0F0F0Fu))));
            const v4f hi = mk_v4f(as_type<v4c>(iq4_lut16((int)((u >> 4) & 0x0F0F0F0Fu))));
            sum += dot(xv[i], lo) + dot(xv[4 + i], hi);
        }
        sum *= (float)*(const h16 *)bq;
    } else {
        const uchar * bq = rowp + b * 22;
        const uint qh = *(const uint *)(bq + 2);
        const p_uc4 * qs = (const p_uc4 *)(bq + 6);
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const v4uc q = mk_v4uc(qs[i]);
            const uint hl = qh >> (4 * i), hh = qh >> (4 * i + 16);
            const v4f lo = mk_v4f(mk_v4i(mk_v4u(q & 0x0Fu) |
                          (mk_v4u(hl & 1u, (hl >> 1) & 1u, (hl >> 2) & 1u, (hl >> 3) & 1u) << 4))) - 16.0f;
            const v4f hi = mk_v4f(mk_v4i(mk_v4u(q >> 4) |
                          (mk_v4u(hh & 1u, (hh >> 1) & 1u, (hh >> 2) & 1u, (hh >> 3) & 1u) << 4))) - 16.0f;
            sum += dot(xv[i], lo) + dot(xv[4 + i], hi);
        }
        sum *= (float)*(const h16 *)bq;
    }
    return sum;
}

// the body of the down projection, over one token; the batched twin shifts A and CS into the token's
// slice and calls this, so the single-token and batched paths cannot diverge
__device__ __forceinline__ void k_moe_down_body(const uchar * PB, float * A, float * CS, const MoeArgs & a, uint sg, uint lane, uint nw) {
    const uint nr = a.pad0 ? a.pad0 : DN_RW;      // rows per wave for this dispatch (see MoeArgs.pad0)
    const uint row0 = (blockIdx.x * nw + sg) * nr;
    const ulong base = ulong(a.dn_hi) << 32 | a.dn_lo;
    float acc[DN_MAX] = {};
    // IQ4_NL: the SiTU activations of the TOPK experts (36 KB of fp32) are read once per workgroup and
    // every 32-value block is touched by many rows, so stage them as int8 (36 KB -> 9 KB) + one scale
    // per block, exactly as k_mv does for Q8_0. The nibble codebook still has to be looked up per row.
    __shared__ signed char x8[TOPK * FF];
    __shared__ float xs[TOPK * FF / 32];
    const bool iq8 = a.dn_type == 20 && a.pad1 == 0;   // pad1 = INK_STRICT_PARITY (exact fp32 activations)
    if (iq8) {
        const float * xsrc = A + a.act_off;
        for (uint b = threadIdx.x; b < TOPK * FF / 32; b += blockDim.x) {
            float mx = 0;
            #pragma unroll
            for (int i = 0; i < 32; i++) mx = fmaxf(mx, fabsf(xsrc[b * 32 + i]));
            const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
            xs[b] = mx > 0.0f ? mx / 127.0f : 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; i++) x8[b * 32 + i] = (signed char) min(max(__float2int_rn(xsrc[b * 32 + i] * inv), -127), 127);
        }
        __syncthreads();
    }
    for (int s = 0; s < 9; s++) {
        const int f = lane + 32 * s, k = f / 36, b = f % 36;
        const float wk = A[a.sel_off + TOPK + k];
        const int e = (int)A[a.sel_off + k];
        const uchar * eb = (const uchar *)base + (ulong)e * a.dn_expert_bytes;
        if (iq8) {
            const signed char * xb = x8 + f * 32;
            const float xsc = xs[f];
            for (uint r = 0; r < nr; r++)
                acc[r] += wk * dn_row_iq4nl_i8(eb + (ulong)(row0 + r) * a.dn_row_bytes, b, xb, xsc);
        } else {
        const v4f * xp = (const v4f *)(A + a.act_off + k * FF + b * 32);
        v4f xv[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) xv[i] = xp[i];      // one 32-weight block, reused by every row
        for (uint r = 0; r < nr; r++)
            acc[r] += wk * dn_row(eb + (ulong)(row0 + r) * a.dn_row_bytes, a.dn_type, b, xv);
        }
    }
    for (uint r = 0; r < nr; r++) {
        const float y = simd_sum(acc[r]);
        if (lane == 0) {
            const uint row = row0 + r;
            if (row >= E) continue;
            if (a.pad2 == 1u) {
                A[a.out_off + row] = y;
            } else {
                float * h = CS + a.cs_off + row * 3;
                const float * w = (const float *)(PB + a.convw_off) + row * 4;
                const float h0 = h[0], h1 = h[1], h2 = h[2];
                const float conv = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * y;
                if (a.pad2 != 2u) { h[0] = h1; h[1] = h2; h[2] = y; }
                A[a.out_off + row] = A[a.res_off + row] + (y + conv) * 0.4472135954999579f;
            }
        }
    }
}

extern "C" __global__ void k_moe_down(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const uchar * PB = (const uchar *)__b1;
    float * A = (float *)__b2;
    float * CS = (float *)__b4;
    const MoeArgs & a = *(const MoeArgs *)__b5;
    k_moe_down_body(PB, A, CS, a, threadIdx.x >> 5, threadIdx.x & 31, blockDim.x >> 5);
}

// ------------------------------------------------------------------------------------------------
// Loop-wise contrastive decoding (--loop-cd, decode path only).
//
// `z = (1 + a) * z_last - a * z_early` is applied in place on the final logits vector, so the argmax
// kernel, the sampler and the host-side read all see the same contrasted distribution (the softcap is
// monotone, so capping afterwards is equivalent to capping each side). One thread owns four entries;
// n (the vocabulary) is not a multiple of four, so the last partial group falls back to scalars.
struct LoopCdArgs { uint dst, early, n; float a; uint pad[3]; };

extern "C" __global__ void k_loopcd(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    float * A = (float *)__b2;
    const LoopCdArgs & a = *(const LoopCdArgs *)__b5;
    const uint i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const float s = 1.0f + a.a;
    if (i + 4 <= a.n) {
        const v4f d = *(const v4f *)(A + a.dst + i) * s - *(const v4f *)(A + a.early + i) * a.a;
        *(v4f *)(A + a.dst + i) = d;
        return;
    }
    for (uint j = i; j < a.n; j++) A[a.dst + j] = A[a.dst + j] * s - A[a.early + j] * a.a;
}

// Fused --loop-cd lm_head: reads output.weight once for both the final post-tail vector (`seg.in_off`)
// and the deferred contrast post-tail vector (`early_off`), and folds `y_last * (1 + alpha) - y_early * alpha`
// in registers before writing `seg.out_off`. Bit-identical to running two k_mv dispatches + k_loopcd.
struct LoopCdMvArgs { Seg seg; uint early_off, n_vocab, ntok, tstride; float alpha; uint pad[3]; };

template <int NR>
__device__ __forceinline__ void dot_q8_0_2(const uchar * const * wp, int nb,
                                           const signed char * xq0, const float * xd0,
                                           const signed char * xq1, const float * xd1,
                                           uint lane, float * acc0, float * acc1) {
    float s0[NR] = {}, s1[NR] = {};
    #pragma unroll 2
    for (int b = lane; b < nb; b += 32) {
        const signed char * xb0 = xq0 + b * 32;
        const signed char * xb1 = xq1 + b * 32;
        const float d0 = xd0[b], d1 = xd1[b];
        #pragma unroll
        for (int rr = 0; rr < NR; rr++) {
            const uchar * blk = wp[rr] + b * 34;
            const float wd = (float)*(const h16 *)blk;
            int i0 = 0, i1 = 0;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                const int w = *(const int *)(blk + 2 + 4 * i);
                i0 = __builtin_amdgcn_sdot4(w, *(const int *)(xb0 + 4 * i), i0, false);
                i1 = __builtin_amdgcn_sdot4(w, *(const int *)(xb1 + 4 * i), i1, false);
            }
            s0[rr] += wd * d0 * (float)i0;
            s1[rr] += wd * d1 * (float)i1;
        }
    }
    #pragma unroll
    for (int rr = 0; rr < NR; rr++) { acc0[rr] += s0[rr]; acc1[rr] += s1[rr]; }
}

template <int NR>
__device__ __forceinline__ void dot_q6k_2(const uchar * const * wp, int nb, const float * x0, const float * x1,
                                          uint lane, float * acc0, float * acc1) {
    const uint h = lane >> 4, j = lane & 15u, k = 2 * j;
    for (int ib = 0; ib < nb; ib++) {
        const float * xp0 = x0 + ib * 256 + h * 128 + k;
        const float * xp1 = x1 + ib * 256 + h * 128 + k;
        const v2f a0 = *(const v2f *)(xp0),      a1 = *(const v2f *)(xp0 + 32);
        const v2f a2 = *(const v2f *)(xp0 + 64), a3 = *(const v2f *)(xp0 + 96);
        const v2f b0 = *(const v2f *)(xp1),      b1 = *(const v2f *)(xp1 + 32);
        const v2f b2 = *(const v2f *)(xp1 + 64), b3 = *(const v2f *)(xp1 + 96);
        #pragma unroll
        for (int r = 0; r < NR; r++) {
            const uchar * b = wp[r] + ib * 210;
            const uint qa = *(const ushort *)(b + 64 * h + k);
            const uint qb = *(const ushort *)(b + 64 * h + 32 + k);
            const uint qh = *(const ushort *)(b + 128 + 32 * h + k);
            const uchar * sc = b + 192 + 8 * h;
            const uint is = j >> 3;
            const float s0 = (float)(signed char)sc[is], s1 = (float)(signed char)sc[is + 2];
            const float s2 = (float)(signed char)sc[is + 4], s3 = (float)(signed char)sc[is + 6];
            const float d = (float)*(const h16 *)(b + 208);
            const uint i0 = (qa & 0xFFu), i1 = (qb & 0xFFu), i2 = (qh & 0xFFu);
            const uint i3 = (qa >> 8) & 0xFFu, i4 = (qb >> 8) & 0xFFu, i5 = (qh >> 8) & 0xFFu;
            const float v00 = (float)(int)((i0 & 0xFu) | ((i2 & 0x03u) << 4)) - 32.0f;
            const float v01 = (float)(int)((i1 & 0xFu) | ((i2 & 0x0Cu) << 2)) - 32.0f;
            const float v02 = (float)(int)((i0 >> 4)   | (i2 & 0x30u))       - 32.0f;
            const float v03 = (float)(int)((i1 >> 4)   | ((i2 & 0xC0u) >> 2)) - 32.0f;
            const float v10 = (float)(int)((i3 & 0xFu) | ((i5 & 0x03u) << 4)) - 32.0f;
            const float v11 = (float)(int)((i4 & 0xFu) | ((i5 & 0x0Cu) << 2)) - 32.0f;
            const float v12 = (float)(int)((i3 >> 4)   | (i5 & 0x30u))       - 32.0f;
            const float v13 = (float)(int)((i4 >> 4)   | ((i5 & 0xC0u) >> 2)) - 32.0f;
            acc0[r] += d * (s0 * (a0.x * v00 + a0.y * v10) + s1 * (a1.x * v01 + a1.y * v11)
                          + s2 * (a2.x * v02 + a2.y * v12) + s3 * (a3.x * v03 + a3.y * v13));
            acc1[r] += d * (s0 * (b0.x * v00 + b0.y * v10) + s1 * (b1.x * v01 + b1.y * v11)
                          + s2 * (b2.x * v02 + b2.y * v12) + s3 * (b3.x * v03 + b3.y * v13));
        }
    }
}

extern "C" __global__ void k_mv_loopcd(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const uchar * W = (const uchar *)__b0;
    float * A = (float *)__b2;
    const LoopCdMvArgs & a = *(const LoopCdMvArgs *)__b5;
    const Seg & S = a.seg;
    const uint tg = blockIdx.x, sg = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint nr = S.pad0 ? S.pad0 : DMV_NR;
    const uint row0 = tg * (DMV_NSG * nr) + sg * nr;
    __shared__ signed char xq0[XQ_MAX], xq1[XQ_MAX];
    __shared__ float xd0[XQ_MAX / 32], xd1[XQ_MAX / 32];
    const bool blend_q8 = (S.wtype == 8 && a.pad[0] == 1u);
    if (blend_q8) {
        const float * x0 = A + S.in_off;
        const float * x1 = A + a.early_off;
        const float scale = 1.0f + a.alpha;
        for (uint b = threadIdx.x; b < S.K / 32; b += blockDim.x) {
            float bv[32];
            float mx = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; i++) {
                const float v = scale * x0[b * 32 + i] - a.alpha * x1[b * 32 + i];
                bv[i] = v;
                mx = fmaxf(mx, fabsf(v));
            }
            const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
            xd0[b] = mx > 0.0f ? mx / 127.0f : 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; i++) {
                xq0[b * 32 + i] = (signed char) min(max(__float2int_rn(bv[i] * inv), -127), 127);
            }
        }
        __syncthreads();
    } else if (S.wtype == 8) {
        quant_x_i8(A + S.in_off, S.K, xq0, xd0, threadIdx.x, blockDim.x);
        quant_x_i8(A + a.early_off, S.K, xq1, xd1, threadIdx.x, blockDim.x);
        __syncthreads();
    }
    if (row0 >= S.nrows) return;
    const ulong wbase = ulong(S.w_hi) << 32 | S.w_lo;
    const uchar * wp[DMV_NR];
    #pragma unroll
    for (int rr = 0; rr < DMV_NR; rr++) {
        const uint r2 = (rr < nr) && (row0 + rr < S.nrows) ? row0 + rr : S.nrows - 1;
        wp[rr] = W + wbase + (ulong)r2 * S.row_bytes;
    }
    float acc0[DMV_NR] = {}, acc1[DMV_NR] = {};
    if (blend_q8) {
        if (nr == DMV_NR) dot_q8_0_w<DMV_NR>(wp, S.K / 32, xq0, xd0, lane, acc0);
        else if (nr == 4) dot_q8_0_w<4>(wp, S.K / 32, xq0, xd0, lane, acc0);
        else dot_q8_0_w<2>(wp, S.K / 32, xq0, xd0, lane, acc0);
        for (uint rr = 0; rr < nr; rr++) {
            const float y0 = simd_sum(acc0[rr]);
            if (lane == 0 && row0 + rr < S.nrows) A[S.out_off + row0 + rr] = y0;
        }
        return;
    }
    if (S.wtype == 8) {
        if (nr == DMV_NR) dot_q8_0_2<DMV_NR>(wp, S.K / 32, xq0, xd0, xq1, xd1, lane, acc0, acc1);
        else if (nr == 4) dot_q8_0_2<4>(wp, S.K / 32, xq0, xd0, xq1, xd1, lane, acc0, acc1);
        else dot_q8_0_2<2>(wp, S.K / 32, xq0, xd0, xq1, xd1, lane, acc0, acc1);
    } else {
        const float * x0 = A + S.in_off, * x1 = A + a.early_off;
        if (nr == DMV_NR) dot_q6k_2<DMV_NR>(wp, S.K / 256, x0, x1, lane, acc0, acc1);
        else if (nr == 4) dot_q6k_2<4>(wp, S.K / 256, x0, x1, lane, acc0, acc1);
        else dot_q6k_2<2>(wp, S.K / 256, x0, x1, lane, acc0, acc1);
    }
    const float scale = 1.0f + a.alpha;
    for (uint rr = 0; rr < nr; rr++) {
        const float y0 = simd_sum(acc0[rr]);
        const float y1 = simd_sum(acc1[rr]);
        if (lane == 0 && row0 + rr < S.nrows) {
            const uint row = row0 + rr;
            A[S.out_off + row] = (row < a.n_vocab) ? (y0 * scale - y1 * a.alpha) : y0;
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Lazy Soft-APC V_head cardinality check (`k_vhead_check_b`):
// Given top-K descending `(raw_logit, bitcast_u32_id)` produced by `k_topk_logits_b` for `ntok`
// streams, counts `K_head = |{v : softcap(z_e[v]) >= softcap(z_e[0]) - apc_thr}|` (capped at 64),
// writes `K_head` to both pinned host buffer `cnt[b]` (`__b8`) and `((uint*)tk)[256]` (for
// `k_sample_topk_b` lazy skip), and when `write_tok_on_skip != 0 && K_head <= 1` writes the
// exact greedy argmax `id[0]` directly to `toks[out_idx[b]]` (and `compact_off + b`).
// Grid = (ntok, 1, 1), block = 64. Slots: __b2 = A, __b5 = args, __b6 = TOKS, __b8 = vhead_cnt_buf.
struct VHeadCheckArgs {
    uint n_vocab, ntok, top_k, topk_off;
    uint tk_stride, compact_off, write_tok_on_skip, pad0;
    float apc_thr, softcap;
    uint pad1, pad2;
    uint out_idx[64];
};

__device__ __forceinline__ float vhead_softcap(float x, float cap) {
    return (cap > 0.0f) ? (cap * tanhf(x / cap)) : x;
}

__device__ __forceinline__ float vhead_inv_softcap(float y, float cap) {
    if (cap <= 0.0f) return y;
    const float u = fminf(fmaxf(y / cap, -0.99999f), 0.99999f);
    return cap * atanhf(u);
}

__device__ __forceinline__ uint vhead_f32_to_ord(float x) {
    if (x != x) return 0u;
    const uint u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// ------------------------------------------------------------------------------------------------
// 60-CU Parallel V_head Extraction (`k_vhead_max_b` + `k_vhead_collect_b` + `k_vhead_finalize_b`):
// Replaces single-WG 6-pass `k_topk_logits_b` (~0.8-3.5 ms) for all greedy and Eager Soft-APC
// callers with a 64-WG parallel L2-cached pass (~0.03 ms):
//   tk[0..128]   = candidate logits (sorted top K_head after finalize, padded with -INFINITY)
//   tk[128..256] = candidate token IDs (as uint bits, padded with 0x7fffffffu)
//   ((uint*)tk)[256] = atomic count during collect -> final K_head <= 64 after finalize
//   tk[260..324] = 64 partial max values from k_vhead_max_b
//   tk[324..388] = 64 partial max IDs from k_vhead_max_b
struct VHeadExtArgs {
    uint logits_off, n_vocab, topk_off, l_stride;
    uint tk_stride, ntok, compact_off, write_tok_on_skip;
    float apc_thr, softcap;
    uint pad0, pad1;
    uint out_idx[64];
};

// Grid = (64, ntok, 1), block = 256. Slots: __b2 = A, __b5 = args.
extern "C" __global__ void k_vhead_max_b(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5)
{
    float * A = (float *) __b2;
    const VHeadExtArgs & a = *(const VHeadExtArgs *) __b5;
    const uint p = blockIdx.x;
    const uint b = blockIdx.y;
    if (b >= a.ntok || p >= 64u) return;
    const uint tid = threadIdx.x;
    const uint sg = tid >> 5u, lane = tid & 31u;
    const float * lg = A + (ulong) b * a.l_stride + a.logits_off;
    float * tk = A + (ulong) b * a.tk_stride + a.topk_off;

    const uint chunk = (a.n_vocab + 63u) >> 6u;
    const uint i0 = p * chunk;
    const uint i1 = min(a.n_vocab, i0 + chunk);

    float mv = -INFINITY;
    uint  mi = 0x7fffffffu;
    for (uint i = i0 + tid; i < i1; i += 256u) {
        const float v = lg[i];
        if (v > mv || (v == mv && i < mi)) { mv = v; mi = i; }
    }
    #pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1u) {
        const float ov = __shfl_xor(mv, off, 32);
        const uint  oi = __shfl_xor(mi, off, 32);
        if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
    }
    __shared__ float smv[8];
    __shared__ uint  smi[8];
    if (lane == 0u) { smv[sg] = mv; smi[sg] = mi; }
    __syncthreads();
    if (tid == 0u) {
        float bv = smv[0]; uint bi = smi[0];
        #pragma unroll
        for (uint w = 1u; w < 8u; w++) {
            if (smv[w] > bv || (smv[w] == bv && smi[w] < bi)) { bv = smv[w]; bi = smi[w]; }
        }
        tk[260u + p] = bv;
        tk[324u + p] = __uint_as_float(bi);
        if (p == 0u) ((uint *) tk)[256u] = 1u;
    }
}

// Grid = (64, ntok, 1), block = 256. Slots: __b2 = A, __b5 = args.
extern "C" __global__ void k_vhead_collect_b(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5)
{
    float * A = (float *) __b2;
    const VHeadExtArgs & a = *(const VHeadExtArgs *) __b5;
    const uint p = blockIdx.x;
    const uint b = blockIdx.y;
    if (b >= a.ntok || p >= 64u) return;
    const uint tid = threadIdx.x;
    const uint sg = tid >> 5u, lane = tid & 31u;
    const float * lg = A + (ulong) b * a.l_stride + a.logits_off;
    float * tk = A + (ulong) b * a.tk_stride + a.topk_off;

    __shared__ float smv[2];
    __shared__ uint  smi[2];
    __shared__ float s_top1_v;
    __shared__ uint  s_top1_id;

    if (tid < 64u) {
        float mv = tk[260u + tid];
        uint  mi = __float_as_uint(tk[324u + tid]);
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = __shfl_xor(mv, off, 32);
            const uint  oi = __shfl_xor(mi, off, 32);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { smv[sg] = mv; smi[sg] = mi; }
    }
    __syncthreads();
    if (tid == 0u) {
        float bv = smv[0]; uint bi = smi[0];
        if (smv[1] > bv || (smv[1] == bv && smi[1] < bi)) { bv = smv[1]; bi = smi[1]; }
        s_top1_v = bv;
        s_top1_id = bi;
        if (p == 0u) {
            tk[0] = bv;
            tk[128u] = __uint_as_float(bi);
        }
    }
    __syncthreads();

    const float top1_v = s_top1_v;
    const uint  top1_id = s_top1_id;
    const float top1_c = vhead_softcap(top1_v, a.softcap);
    float z_lo;
    if (a.softcap > 0.0f) {
        const float thr_c = top1_c - a.apc_thr;
        z_lo = (thr_c <= -a.softcap + 1e-2f) ? -INFINITY : vhead_inv_softcap(thr_c - 1e-3f, a.softcap);
    } else {
        z_lo = top1_v - a.apc_thr - 1e-3f;
    }

    const uint chunk = (a.n_vocab + 63u) >> 6u;
    const uint i0 = p * chunk;
    const uint i1 = min(a.n_vocab, i0 + chunk);
    uint * cnt_ptr = &((uint *) tk)[256u];
    for (uint i = i0 + tid; i < i1; i += 256u) {
        const float v = lg[i];
        if (v >= z_lo && i != top1_id) {
            if ((top1_c - vhead_softcap(v, a.softcap)) <= a.apc_thr) {
                const uint slot = atomicAdd(cnt_ptr, 1u);
                if (slot < 128u) {
                    tk[slot] = v;
                    tk[128u + slot] = __uint_as_float(i);
                }
            }
        }
    }
}

// Grid = (ntok, 1, 1), block = 128. Slots: __b2 = A, __b5 = args, __b6 = TOKS, __b8 = vhead_cnt_buf.
extern "C" __global__ void k_vhead_finalize_b(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
    void * __b5, void * __b6, void * __b7, void * __b8)
{
    float * A = (float *) __b2;
    const VHeadExtArgs & a = *(const VHeadExtArgs *) __b5;
    int * toks = (int *) __b6;
    uint * cnt_out = (uint *) __b8;
    const uint b = blockIdx.x;
    if (b >= a.ntok) return;
    const uint tid = threadIdx.x;
    float * tk = A + (ulong) b * a.tk_stride + a.topk_off;

    const uint raw_n = ((uint *) tk)[256u];
    const uint n = min(raw_n, 128u);
    if (n <= 1u) {
        if (tid >= 1u && tid < 64u) {
            tk[tid] = -INFINITY;
            tk[128u + tid] = __uint_as_float(0x7fffffffu);
        }
        if (tid == 0u) {
            cnt_out[b] = n;
            ((uint *) tk)[256u] = n;
            tk[257u] = -INFINITY;
            ((uint *) tk)[258u] = 0x7fffffffu;
            if (a.write_tok_on_skip != 0u) {
                const uint id0 = __float_as_uint(tk[128u]);
                const int pick = (id0 < a.n_vocab) ? (int) id0 : 0;
                toks[a.out_idx[b]] = pick;
                if (a.compact_off != 0xFFFFFFFFu) toks[a.compact_off + b] = pick;
            }
        }
        return;
    }

    __shared__ float sv[128];
    __shared__ uint  si[128];
    __shared__ uint  rhist[256];
    __shared__ uint  rpref, rrem, rncand;
    uint sort_n = n;
    if (raw_n > 128u) {
        // Rare overflow fallback (`|V_head_raw| > 128`, e.g. flat/saturated logits or tiny `alpha_apc`):
        // run deterministic 4-pass radix top-65 selection over `lg[0..n_vocab]` so rank 1..65 are
        // exact and free of cross-WG `atomicAdd` race conditions.
        const float * lg = A + (ulong) b * a.l_stride + a.logits_off;
        const uint K_sel = min(65u, a.n_vocab);
        if (tid == 0u) { rpref = 0u; rrem = K_sel; }
        __syncthreads();
        for (int pass = 0; pass < 4; pass++) {
            const uint shift = (uint) (24 - pass * 8);
            const uint pref = rpref;
            rhist[tid] = 0u;
            rhist[128u + tid] = 0u;
            __syncthreads();
            for (uint i = tid; i < a.n_vocab; i += 128u) {
                const uint u = vhead_f32_to_ord(lg[i]);
                if (pass == 0 || (u >> (shift + 8u)) == pref) {
                    atomicAdd(&rhist[(u >> shift) & 255u], 1u);
                }
            }
            __syncthreads();
            if (tid == 0u) {
                uint acc = 0u, cb = 0u;
                for (int bi = 255; bi >= 0; bi--) {
                    const uint c = rhist[bi];
                    if (acc + c >= rrem) { cb = (uint) bi; break; }
                    acc += c;
                }
                rpref = (pref << 8u) | cb;
                rrem -= acc;
            }
            __syncthreads();
        }
        const uint thresh32 = rpref;
        if (tid == 0u) rncand = 0u;
        __syncthreads();
        for (uint i = tid; i < a.n_vocab; i += 128u) {
            const float v = lg[i];
            if (vhead_f32_to_ord(v) > thresh32) {
                const uint p = atomicAdd(&rncand, 1u);
                if (p < 128u) { sv[p] = v; si[p] = i; }
            }
        }
        __syncthreads();
        for (uint base = 0u; base < a.n_vocab; base += 128u) {
            if (rncand >= 128u) break;
            const uint i = base + tid;
            if (i < a.n_vocab) {
                const float v = lg[i];
                if (vhead_f32_to_ord(v) == thresh32) {
                    const uint p = atomicAdd(&rncand, 1u);
                    if (p < 128u) { sv[p] = v; si[p] = i; }
                }
            }
            __syncthreads();
        }
        sort_n = min(rncand, 128u);
        if (tid >= sort_n) { sv[tid] = -INFINITY; si[tid] = 0x7fffffffu; }
    } else if (tid < n) {
        sv[tid] = tk[tid];
        si[tid] = __float_as_uint(tk[128u + tid]);
    } else {
        sv[tid] = -INFINITY;
        si[tid] = 0x7fffffffu;
    }
    __syncthreads();

    for (uint k = 2u; k <= 128u; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            const uint ixj = tid ^ j;
            if (ixj > tid) {
                const bool asc = ((tid & k) == 0u);
                const float va = sv[tid], vb = sv[ixj];
                const uint  ia = si[tid], ib = si[ixj];
                const bool a_better = (va > vb) || (va == vb && ia < ib);
                if (asc ? !a_better : a_better) {
                    sv[tid] = vb; si[tid] = ib;
                    sv[ixj] = va; si[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    const uint kh = min(sort_n, 64u);
    if (tid < 64u) {
        tk[tid] = (tid < kh) ? sv[tid] : -INFINITY;
        tk[128u + tid] = __uint_as_float((tid < kh) ? si[tid] : 0x7fffffffu);
    }
    if (tid == 0u) {
        cnt_out[b] = kh;
        ((uint *) tk)[256u] = kh;
        // Record rank-65 (highest untouched logit outside V_head) when |V_head_raw| > 64 so
        // k_mv_vhead_b greedy argmax stays exact against full-vocab argmax.
        if (sort_n > 64u && si[64] < a.n_vocab) {
            tk[257u] = sv[64];
            ((uint *) tk)[258u] = si[64];
        } else {
            tk[257u] = -INFINITY;
            ((uint *) tk)[258u] = 0x7fffffffu;
        }
    }
}

extern "C" __global__ void k_vhead_check_b(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
    void * __b5, void * __b6, void * __b7, void * __b8)
{
    float * A = (float *) __b2;
    const VHeadCheckArgs & a = *(const VHeadCheckArgs *) __b5;
    int * toks = (int *) __b6;
    uint * cnt_out = (uint *) __b8;
    const uint b = blockIdx.x;
    if (b >= a.ntok) return;
    const uint tid = threadIdx.x;
    const uint K_full = min(max(a.top_k, 1u), 128u);
    const uint K_tk = min(K_full, 64u);
    float * tk = A + (ulong) b * a.tk_stride + a.topk_off;

    __shared__ float sh_c2[64];
    __shared__ uint  sh_id[64];
    if (tid < K_tk) {
        sh_c2[tid] = vhead_softcap(tk[tid], a.softcap);
        sh_id[tid] = __float_as_uint(tk[128u + tid]);
    } else if (tid < 64u) {
        sh_c2[tid] = -INFINITY;
        sh_id[tid] = 0x7fffffffu;
    }
    __syncthreads();

    if (tid == 0u) {
        const float top1_c = sh_c2[0];
        uint kh = 0u;
        for (uint j = 0u; j < K_tk; j++) {
            if (sh_id[j] < a.n_vocab && (top1_c - sh_c2[j]) <= a.apc_thr) {
                kh = j + 1u;
            } else {
                break;
            }
        }
        cnt_out[b] = kh;
        ((uint *) tk)[256u] = kh;
        if (kh == 64u && K_full > 64u) {
            const uint id64 = __float_as_uint(tk[128u + 64u]);
            tk[257u] = (id64 < a.n_vocab) ? tk[64u] : -INFINITY;
            ((uint *) tk)[258u] = (id64 < a.n_vocab) ? id64 : 0x7fffffffu;
        } else {
            tk[257u] = -INFINITY;
            ((uint *) tk)[258u] = 0x7fffffffu;
        }
        if (a.write_tok_on_skip != 0u && kh <= 1u) {
            const int pick = (sh_id[0] < a.n_vocab) ? (int) sh_id[0] : 0;
            toks[a.out_idx[b]] = pick;
            if (a.compact_off != 0xFFFFFFFFu) toks[a.compact_off + b] = pick;
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Post-softcap LSE-Conserving Soft-APC LoopCD over `V_head` (`k_mv_vhead_b`):
// Given top-K descending `(raw_logit, bitcast_u32_id)` extracted by `k_topk_logits_b` from Pass-2
// logits `z_e`, computes `V_head = {v : c_e(v) >= c_e(top1) - apc_thr}` (`|V_head| <= 64`, 100% of
// real Inkling tokens). When `|V_head| <= 1` (or `alpha == 0`), exits immediately as a bit-exact
// no-op. Otherwise dots ONLY the `K_head` rows of `output.weight` (~37 KiB vs 490 MiB) against
// `early0`, applies LSE-conserving CFG contrast in post-softcap space
// `s_tilde = s_cd + (LSE(c_e|V_head) - LSE(s_cd|V_head))`, preserves bit-exact logits when
// `|s_tilde - c_e| < 1e-12` (identity self-checks `alpha=1e-30`, `pass=2`), and scatters
// `inv_softcap(s_tilde)` back to `logits[id]` (and optionally re-sorts `topk` / writes argmax).
//
// `flags`: bit 0 = scatter `logits[id]`, bit 1 = re-sort `tk[0..top_k]`,
//          bit 2 = write greedy argmax to `toks[out_idx[b]]` & `compact_off + db`,
//          bit 3 = use `dst_b[b]` to index `logits`/`topk`/`compact` (compacted lazy CB #2).
// Grid = (ntok, 1, 1), block = 256 (8 waves of 32 lanes). Slots: __b0 = W, __b2 = A, __b5 = args, __b6 = TOKS.
struct VHeadCdArgs {
    uint w_lo, w_hi, row_bytes, wtype;
    uint k_dim, n_vocab, ntok, top_k;
    uint early0_off, h_stride, logits_off, l_stride;
    uint topk_off, tk_stride, flags, compact_off;
    float alpha, apc_thr, softcap;
    uint pad0;
    uchar dst_b[64];
    uint out_idx[64];
};

extern "C" __global__ void k_mv_vhead_b(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6)
{
    const uchar * W = (const uchar *) __b0;
    float * A = (float *) __b2;
    const VHeadCdArgs & a = *(const VHeadCdArgs *) __b5;
    int * toks = (int *) __b6;
    const uint b = blockIdx.x;
    if (b >= a.ntok) return;
    const uint db = ((a.flags & 8u) != 0u) ? (uint) a.dst_b[b] : b;
    const uint tid = threadIdx.x;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint K_tk = min(max(a.top_k, 1u), 128u);
    float * tk = A + (ulong) db * a.tk_stride + a.topk_off;

    __shared__ float sh_c2[128];
    __shared__ float sh_c0[128];
    __shared__ float sh_val[128];
    __shared__ uint  sh_id[128];
    __shared__ uint  sh_khead;
    __shared__ signed char xq0[XQ_MAX];
    __shared__ float       xd0[XQ_MAX / 32];

    if (tid < 128u) {
        if (tid < K_tk) {
            const float raw = tk[tid];
            sh_val[tid] = raw;
            sh_c2[tid] = vhead_softcap(raw, a.softcap);
            sh_id[tid] = __float_as_uint(tk[128u + tid]);
        } else {
            sh_val[tid] = -INFINITY;
            sh_c2[tid] = -INFINITY;
            sh_id[tid] = 0x7fffffffu;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        const float top1_c = sh_c2[0];
        uint kh = 0u;
        const uint kcap = min(K_tk, 64u);
        for (uint j = 0u; j < kcap; j++) {
            if (sh_id[j] < a.n_vocab && (top1_c - sh_c2[j]) <= a.apc_thr) {
                kh = j + 1u;
            } else {
                break;
            }
        }
        sh_khead = kh;
        if ((kh <= 1u || a.alpha == 0.0f) && (a.flags & 4u) != 0u) {
            const int pick = (sh_id[0] < a.n_vocab) ? (int) sh_id[0] : 0;
            toks[a.out_idx[b]] = pick;
            if (a.compact_off != 0xFFFFFFFFu) toks[a.compact_off + db] = pick;
        }
    }
    __syncthreads();

    const uint K_head = sh_khead;
    if (K_head <= 1u || a.alpha == 0.0f) return;

    const float * x0 = A + (ulong) b * a.h_stride + a.early0_off;
    if (a.wtype == 8u) {
        quant_x_i8(x0, a.k_dim, xq0, xd0, tid, blockDim.x);
        __syncthreads();
    }

    const ulong wbase = (ulong(a.w_hi) << 32) | a.w_lo;
    for (uint j = sg; j < K_head; j += 8u) {
        const uint row_id = sh_id[j];
        const uchar * wp[1] = { W + wbase + (ulong) row_id * a.row_bytes };
        float acc0[1] = {0.0f};
        if (a.wtype == 8u) {
            dot_q8_0_w<1>(wp, a.k_dim / 32u, xq0, xd0, lane, acc0);
        } else if (a.wtype == 14u) {
            dot_q6k_w<1>(wp, a.k_dim / 256u, x0, lane, acc0);
        } else if (a.wtype == 12u) {
            dot_q4k_w<1>(wp, a.k_dim / 256u, x0, lane, acc0);
        }
        const float r0 = simd_sum(acc0[0]);
        if (lane == 0u) {
            sh_c0[j] = vhead_softcap(r0, a.softcap);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        const float s1 = 1.0f + a.alpha;
        float scd[64];
        float me = sh_c2[0], mc = -INFINITY;
        for (uint j = 0u; j < K_head; j++) {
            const float v = s1 * sh_c2[j] - a.alpha * sh_c0[j];
            scd[j] = v;
            if (v > mc) mc = v;
        }
        float se = 0.0f, sc = 0.0f;
        for (uint j = 0u; j < K_head; j++) {
            se += expf(sh_c2[j] - me);
            sc += expf(scd[j] - mc);
        }
        const float shift = (me + logf(se)) - (mc + logf(sc));
        float max_st = -INFINITY;
        float max_delta = 0.0f;
        for (uint j = 0u; j < K_head; j++) {
            scd[j] += shift;
            if (scd[j] > max_st) max_st = scd[j];
            const float d = fabsf(scd[j] - sh_c2[j]);
            if (d > max_delta) max_delta = d;
        }
        const float extra = (a.softcap > 0.0f && max_delta >= 1e-12f && max_st > (a.softcap - 0.01f))
            ? (max_st - (a.softcap - 0.01f)) : 0.0f;
        float * lg = A + (ulong) db * a.l_stride + a.logits_off;
        float best_val = -INFINITY;
        uint best_id = sh_id[0];
        for (uint j = 0u; j < K_head; j++) {
            const float target_c = scd[j] - extra;
            // Bit-exact identity preservation for `alpha -> 0` (`1e-30`) and `cd_pass == 2` (`c0 == c2`):
            // avoid `atanhf(tanhf(x))` 1-ULP round-trip when contrast delta is identically zero.
            const float z_new = (fabsf(target_c - sh_c2[j]) < 1e-12f)
                ? sh_val[j]
                : vhead_inv_softcap(target_c, a.softcap);
            sh_val[j] = z_new;
            if ((a.flags & 1u) != 0u) {
                lg[sh_id[j]] = z_new;
            }
            if (z_new > best_val || (z_new == best_val && sh_id[j] < best_id)) {
                best_val = z_new;
                best_id = sh_id[j];
            }
        }
        if ((a.flags & 4u) != 0u) {
            if (K_head == 64u) {
                const uint r65_id = ((const uint *) tk)[258u];
                if (r65_id < a.n_vocab) {
                    const float r65_v = tk[257u];
                    if (r65_v > best_val || (r65_v == best_val && r65_id < best_id)) {
                        best_val = r65_v;
                        best_id = r65_id;
                    }
                }
            }
            const int pick = (best_id < a.n_vocab) ? (int) best_id : 0;
            toks[a.out_idx[b]] = pick;
            if (a.compact_off != 0xFFFFFFFFu) toks[a.compact_off + db] = pick;
        }
    }
    __syncthreads();

    if ((a.flags & 2u) != 0u) {
        for (uint k = 2u; k <= 128u; k <<= 1u) {
            for (uint j = k >> 1u; j > 0u; j >>= 1u) {
                if (tid < 128u) {
                    const uint ixj = tid ^ j;
                    if (ixj > tid) {
                        const bool asc = ((tid & k) == 0u);
                        const float va = sh_val[tid], vb = sh_val[ixj];
                        const uint ia = sh_id[tid], ib = sh_id[ixj];
                        const bool a_better = (va > vb) || (va == vb && ia < ib);
                        if (asc ? !a_better : a_better) {
                            sh_val[tid] = vb; sh_id[tid] = ib;
                            sh_val[ixj] = va; sh_id[ixj] = ia;
                        }
                    }
                }
                __syncthreads();
            }
        }
        if (tid < K_tk) {
            tk[tid] = sh_val[tid];
            tk[128u + tid] = __uint_as_float(sh_id[tid]);
        }
    }
}

// The contrast tail re-runs layers 18..24 at the same position, and their K/V conv state (a 3-tap ring,
// shifted by every layer it runs through) is per slot, so it advances a second time. Saving the tail
// slots' conv state before the contrast tail and putting it back before the real tail keeps the real
// tail bit-identical to a step without --loop-cd. dir = 0 saves (cs -> backup), dir = 1 restores.
struct CsBakArgs { uint off, n, dir, pad; };

extern "C" __global__ void k_loopcd_cs(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                       void * __b6, void * __b7, void * __b8) {
    float * CS = (float *)__b4;
    float * BAK = (float *)__b8;
    const CsBakArgs & a = *(const CsBakArgs *)__b5;
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= a.n) return;
    if (a.dir) CS[a.off + gid] = BAK[gid]; else BAK[gid] = CS[a.off + gid];
}

// --loop-cd on the prefill path: the snapshot of its last token lives in the prefill arena as the last row
// of a per-token vector, so the contrast tail (which runs the decode path) needs it gathered into a decode
// vector first. n = E floats.
struct RowCopyArgs { uint dst, src, n, pad; };

extern "C" __global__ void k_loopcd_row(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    float * A = (float *)__b2;
    const RowCopyArgs & a = *(const RowCopyArgs *)__b5;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < a.n) A[a.dst + i] = A[a.src + i];
}

// The prefill's last token has already written its K/V (and advanced the conv state) by the time the
// contrast tail can run -- the tail slots' keys for the earlier tokens of the chunk only exist once the
// real tail has run. So the tail slots' K/V row at that position is saved and put back around the
// contrast tail, exactly like the conv state. One table entry is a (slot, K or V) pair; the row of one kv
// group is `nu` uints, and the groups are `stride` uints apart (cap * HD kv_t elements). dir = 0 saves,
// dir = 1 restores; the KV buffer is bound where a kernel normally finds it (slot 3), the backup in slot 8.
struct KvBakArgs { uint n, dir, stride, nu; uint src[24]; uint dst[24]; };

extern "C" __global__ void k_loopcd_kv(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                       void * __b6, void * __b7, void * __b8) {
    const KvBakArgs & a = *(const KvBakArgs *)__b5;
    uint * KV = (uint *)__b3;
    uint * BAK = (uint *)__b8;
    const uint e = blockIdx.y, g = blockIdx.x, i = threadIdx.x;
    if (e >= a.n || i >= a.nu) return;
    const uint s = a.src[e] + g * a.stride + i, d = a.dst[e] + g * a.nu + i;
    if (a.dir) KV[s] = BAK[d]; else BAK[d] = KV[s];
}

// ================================================================================================
// Batched decode twins (docs/multi-stream.md, phase 3b).
//
// A batched decode step runs one token per sequence: T independent tokens through the *decode* kernels.
// Each twin keeps a token's arithmetic exactly as the single-token kernel computes it -- same terms,
// same order, same warp reduction -- and only changes where that token's data lives:
//
//   * every activation offset is relative to the start of the token's arena slice (`tok * tstride`),
//     and the slice has the single-token `Arena` layout, so the hosts share every arena offset;
//   * the conv state is per sequence too (`tok * cs_stride`);
//   * a per-token cross-block counter lives at `MVB_CTR_STRIDE * tok` in the engine's counter buffer.
//
// `mv_epilogue` and `topk_sg` are called with a shifted `A`/`CS`, so their bodies are untouched. The
// MoE gate+up twin unions the tokens' experts into one tile list (a weight row is fetched once and
// dotted against every token assigned to that expert); the down twin is per token because its
// top-k-weighted sum runs in routing-slot order, which an expert order would reassociate.
#define MVB_NT 4             // sequences per dispatch: narrow register tile width
#define MVB_MAX_NT 8         // max tokens per verify dispatch (block-8 speculative verification)
#define MAX_BATCH 64         // max concurrent decode streams per gigabatch dispatch
#define MVB_CTR_STRIDE 64    // counter slots per token in `Engine::ctr`

struct MvBArgs { MvArgs a; uint ntok, tstride, cs_stride, pad; };
struct MoeBArgs { MoeArgs a; uint ntok, tstride, cs_stride, as_off, tiles_off, ntiles_off, pad; };
struct TileArgs { uint ntok, tstride, sel_off, as_off, tiles_off, ntiles_off, pad[2]; };

// ------------------------------------------------------------------------------------------------
// the dots, with a token loop inside the block loop so one weight fetch feeds every token

template <int NR, int NT, int NW>
__device__ __forceinline__ void dot_q4k_bt(const uchar * const * wp, int nb, const float * const * xs, uint lane, uint nt, float acc[NT][NW]) {
    const uint g = lane >> 3, q = (lane & 7u) << 2;
    for (int ib = 0; ib < nb; ib++) {
        #pragma unroll
        for (int r = 0; r < NR; r++) {
            const uchar * b = wp[r] + ib * 144;
            const uint4 h = *(const uint4 *) b;
            const uint u = *(const uint *)(b + 16 + 4 * lane);
            const h16 dh = as_type<h16>((ushort)(h.x & 0xFFFFu)), dmh = as_type<h16>((ushort)(h.x >> 16));
            const float d = (float)dh, dm = (float)dmh;
            float sc0, m0, sc1, m1;
            k4_scale_min_pair(g, h.y, h.z, h.w, sc0, m0, sc1, m1);
            #pragma unroll
            for (int t = 0; t < NT; t++) {
                if (t >= nt) break;
                const float * xp = xs[t] + ib * 256 + g * 64 + q;
                const v4f xa = *(const v4f *) xp, xb = *(const v4f *) (xp + 32);
                const float sa = xa.x + xa.y + xa.z + xa.w;
                const float sb = xb.x + xb.y + xb.z + xb.w;
                const float lo = nib_dot(xa, u & 0x0f0f0f0fu);
                const float hi = nib_dot(xb, (u >> 4) & 0x0f0f0f0fu);
                acc[t][r] += d * (sc0 * lo + sc1 * hi) - dm * (m0 * sa + m1 * sb);
            }
        }
    }
}

template <int NR, int NT, int NW>
__device__ __forceinline__ void dot_q6k_bt(const uchar * const * wp, int nb, const float * const * xs, uint lane, uint nt, float acc[NT][NW]) {
    const uint h = lane >> 4, j = lane & 15u, k = 2 * j;
    for (int ib = 0; ib < nb; ib++) {
        #pragma unroll
        for (int r = 0; r < NR; r++) {
            const uchar * b = wp[r] + ib * 210;
            const uint qa = *(const ushort *)(b + 64 * h + k);
            const uint qb = *(const ushort *)(b + 64 * h + 32 + k);
            const uint qh = *(const ushort *)(b + 128 + 32 * h + k);
            const uchar * sc = b + 192 + 8 * h;
            const uint is = j >> 3;
            const float s0 = (float)(signed char)sc[is], s1 = (float)(signed char)sc[is + 2];
            const float s2 = (float)(signed char)sc[is + 4], s3 = (float)(signed char)sc[is + 6];
            const float d = (float)*(const h16 *)(b + 208);
            const uint i0 = (qa & 0xFFu), i1 = (qb & 0xFFu), i2 = (qh & 0xFFu);
            const uint i3 = (qa >> 8) & 0xFFu, i4 = (qb >> 8) & 0xFFu, i5 = (qh >> 8) & 0xFFu;
            const float v00 = (float)(int)((i0 & 0xFu) | ((i2 & 0x03u) << 4)) - 32.0f;
            const float v01 = (float)(int)((i1 & 0xFu) | ((i2 & 0x0Cu) << 2)) - 32.0f;
            const float v02 = (float)(int)((i0 >> 4)   | (i2 & 0x30u))       - 32.0f;
            const float v03 = (float)(int)((i1 >> 4)   | ((i2 & 0xC0u) >> 2)) - 32.0f;
            const float v10 = (float)(int)((i3 & 0xFu) | ((i5 & 0x03u) << 4)) - 32.0f;
            const float v11 = (float)(int)((i4 & 0xFu) | ((i5 & 0x0Cu) << 2)) - 32.0f;
            const float v12 = (float)(int)((i3 >> 4)   | (i5 & 0x30u))       - 32.0f;
            const float v13 = (float)(int)((i4 >> 4)   | ((i5 & 0xC0u) >> 2)) - 32.0f;
            #pragma unroll
            for (int t = 0; t < NT; t++) {
                if (t >= nt) break;
                const float * xp = xs[t] + ib * 256 + h * 128 + k;
                const v2f x0 = *(const v2f *)(xp), x1 = *(const v2f *)(xp + 32);
                const v2f x2 = *(const v2f *)(xp + 64), x3 = *(const v2f *)(xp + 96);
                float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                t0 += x0.x * v00; t0 += x0.y * v10;
                t1 += x1.x * v01; t1 += x1.y * v11;
                t2 += x2.x * v02; t2 += x2.y * v12;
                t3 += x3.x * v03; t3 += x3.y * v13;
                acc[t][r] += d * (s0 * t0 + s1 * t1 + s2 * t2 + s3 * t3);
            }
        }
    }
}

template <int NR, int NT, int NW>
__device__ __forceinline__ void dot_q8_0_bt(const uchar * const * wp, int nb, const signed char xq[][XQ_MAX], const float xd[][XQ_MAX / 32],
                                            uint lane, uint nt, float acc[NT][NW]) {
    #pragma unroll 2
    for (int b = lane; b < nb; b += 32) {
        #pragma unroll
        for (int rr = 0; rr < NR; rr++) {
            const uchar * blk = wp[rr] + b * 34;
            const float wd = (float)*(const h16 *)blk;
            int w[8];
            #pragma unroll
            for (int i = 0; i < 8; i++) w[i] = *(const int *)(blk + 2 + 4 * i);
            #pragma unroll
            for (int t = 0; t < NT; t++) {
                if (t >= nt) break;
                const signed char * xb = xq[t] + b * 32;
                int isum = 0;
                #pragma unroll
                for (int i = 0; i < 8; i++)
                    isum = __builtin_amdgcn_sdot4(w[i], *(const int *)(xb + 4 * i), isum, false);
                acc[t][rr] += wd * xd[t][b] * (float)isum;
            }
        }
    }
}

template <int NR, int NT, int NW>
__device__ __forceinline__ void dot_f16_bt(const uchar * const * wp, int K, const float * const * xs, uint lane, uint nt, float acc[NT][NW]) {
    float lo[NT][NR], hi[NT][NR];
    #pragma unroll
    for (int t = 0; t < NT; t++) for (int r = 0; r < NR; r++) { lo[t][r] = 0; hi[t][r] = 0; }
    #pragma unroll 2
    for (int i = lane * 8; i < K; i += 256) {
        v2h xa0[NT], xa1[NT], xb0[NT], xb1[NT];
        #pragma unroll
        for (int t = 0; t < NT; t++) {
            if (t >= nt) break;
            const float * x = xs[t] + i;
            xa0[t] = mk_v2h(*(const v2f *)(x)); xa1[t] = mk_v2h(*(const v2f *)(x + 2));
            xb0[t] = mk_v2h(*(const v2f *)(x + 4)); xb1[t] = mk_v2h(*(const v2f *)(x + 6));
        }
        #pragma unroll
        for (int r = 0; r < NR; r++) {
            const v4u w = *(const v4u *)(wp[r] + 2 * i);
            #pragma unroll
            for (int t = 0; t < NT; t++) {
                if (t >= nt) break;
                lo[t][r] = d_fdot2(as_type<v2h>(w.x), xa0[t], lo[t][r]);
                lo[t][r] = d_fdot2(as_type<v2h>(w.y), xa1[t], lo[t][r]);
                hi[t][r] = d_fdot2(as_type<v2h>(w.z), xb0[t], hi[t][r]);
                hi[t][r] = d_fdot2(as_type<v2h>(w.w), xb1[t], hi[t][r]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; t++) for (int r = 0; r < NR; r++) acc[t][r] += lo[t][r] + hi[t][r];
}

template <int NR, int NT, int NW>
__device__ __forceinline__ void dot_bf16_bt(const uchar * const * wp, int K, const float * const * xs, uint lane, uint nt, float acc[NT][NW]) {
    #pragma unroll 2
    for (int i = lane * 8; i < K; i += 256) {
        #pragma unroll
        for (int r = 0; r < NR; r++) {
            const v4us a = *(const v4us *)(wp[r] + 2 * i);
            const v4us b = *(const v4us *)(wp[r] + 2 * i + 8);
            const v4f wa = mk_v4f(as_type<float>(uint(a.x) << 16), as_type<float>(uint(a.y) << 16),
                                  as_type<float>(uint(a.z) << 16), as_type<float>(uint(a.w) << 16));
            const v4f wb = mk_v4f(as_type<float>(uint(b.x) << 16), as_type<float>(uint(b.y) << 16),
                                  as_type<float>(uint(b.z) << 16), as_type<float>(uint(b.w) << 16));
            #pragma unroll
            for (int t = 0; t < NT; t++) {
                if (t >= nt) break;
                const float * x = xs[t] + i;
                const v4f xa = *(const v4f *)(x), xb = *(const v4f *)(x + 4);
                acc[t][r] += dot(xa, wa) + dot(xb, wb);
            }
        }
    }
}

template <int NR, int NT, int NW>
__device__ __forceinline__ void mv_dot_b(const Seg & S, const uchar * const * wp, const float * const * xs, uint lane, uint nt,
                                         const signed char xq[][XQ_MAX], const float xd[][XQ_MAX / 32], float acc[NT][NW]) {
    if (S.wtype == 12) dot_q4k_bt<NR, NT>(wp, S.K / 256, xs, lane, nt, acc);
    else if (S.wtype == 14) dot_q6k_bt<NR, NT>(wp, S.K / 256, xs, lane, nt, acc);
    else if (S.wtype == 8) dot_q8_0_bt<NR, NT>(wp, S.K / 32, xq, xd, lane, nt, acc);
    else if (S.wtype == 1) dot_f16_bt<NR, NT>(wp, S.K, xs, lane, nt, acc);
    else dot_bf16_bt<NR, NT>(wp, S.K, xs, lane, nt, acc);
}

// Stream slot index for batch token `t`: 0 in byte `t` defaults to `t` (backwards-compatible),
// non-zero byte `v` maps to stream slot `v - 1`. Allows continuous batching to decode any active
// subset of streams without moving conv states.
__device__ __forceinline__ uint mvb_seq(uint map, uint t) {
    if (t >= 4u) return t;
    const uint v = (map >> (t * 8u)) & 0xFFu;
    return v ? (v - 1u) : t;
}

__device__ __forceinline__ uint mvb_seq8(uint map_lo, uint map_hi, uint t) {
    const uint v = (t < 4u)
        ? ((map_lo >> (t * 8u)) & 0xFFu)
        : ((map_hi >> ((t - 4u) * 8u)) & 0xFFu);
    return v ? (v - 1u) : t;
}

// ------------------------------------------------------------------------------------------------
// segmented matvec over T tokens: body of k_mv with the token loop inside the block loop
extern "C" __global__ void k_mv_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7) {
    const uchar * W = (const uchar *)__b0;
    const uchar * PB = (const uchar *)__b1;
    float * A = (float *)__b2;
    float * CS = (float *)__b4;
    MvBArgs & B = *(MvBArgs *)__b5;
    MvArgs & args = B.a;
    atomic_uint * CTR = (atomic_uint *)__b7;
    __shared__ uint flag;
    const uint tg = blockIdx.x, ntg = gridDim.x;
    const uint sg = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint nt = B.ntok;

    uint si = 0;
    while (si + 1 < args.nseg && tg >= args.seg[si + 1].tg_start) si++;
    Seg & S = args.seg[si];
    const uint nr = S.pad0 ? S.pad0 : DMV_NR;
    const uint row0 = (tg - S.tg_start) * (DMV_NSG * nr) + sg * nr;
    const bool matvec = sg < DMV_NSG;
    __shared__ signed char xq[MVB_NT][XQ_MAX];
    __shared__ float xd[MVB_NT][XQ_MAX / 32];
    if (S.wtype == 8) {
        for (uint t = 0; t < nt; t++) quant_x_i8(A + S.in_off + t * B.tstride, S.K, xq[t], xd[t], threadIdx.x, blockDim.x);
        __syncthreads();
    }
    if (matvec && row0 < S.nrows) {
        const ulong wbase = ulong(S.w_hi) << 32 | S.w_lo;
        const uchar * base = (S.wtype == 30 || S.wtype == 1) ? PB : W;
        const uchar * wp[DMV_NR];
        #pragma unroll
        for (int rr = 0; rr < DMV_NR; rr++) {
            const uint r2 = (rr < nr) && (row0 + rr < S.nrows) ? row0 + rr : S.nrows - 1;
            wp[rr] = base + wbase + (ulong)r2 * S.row_bytes;
        }
        const float * xs[MVB_NT];
        #pragma unroll
        for (int t = 0; t < MVB_NT; t++) if (t < nt) xs[t] = A + S.in_off + t * B.tstride;
        float sumf[MVB_NT][DMV_NR] = {};
        if (nr == DMV_NR) mv_dot_b<DMV_NR, MVB_NT, DMV_NR>(S, wp, xs, lane, nt, xq, xd, sumf);
        else if (nr == 4) mv_dot_b<4, MVB_NT, DMV_NR>(S, wp, xs, lane, nt, xq, xd, sumf);
        else mv_dot_b<2, MVB_NT, DMV_NR>(S, wp, xs, lane, nt, xq, xd, sumf);
        for (uint t = 0; t < nt; t++) {
            float * At = A + t * B.tstride;
            if (S.epi == 2) {
                h16 * oh = (h16 *)(At + S.out_off);
                for (uint p = 0; p < nr; p += 2) {
                    const float y0 = simd_sum(sumf[t][p]), y1 = simd_sum(sumf[t][p + 1]);
                    if (lane == 0) {
                        if (row0 + p + 1 < S.nrows) *(v2h *)(oh + row0 + p) = mk_v2h((h16)y0, (h16)y1);
                        else if (row0 + p < S.nrows) oh[row0 + p] = (h16)y0;
                    }
                }
            } else {
                for (uint rr = 0; rr < nr; rr++) {
                    const float y = simd_sum(sumf[t][rr]);
                    if (lane == 0 && row0 + rr < S.nrows) mv_epilogue_ro(S, row0 + rr, y, At, CS + mvb_seq(B.pad, t) * B.cs_stride, PB);
                }
            }
        }
    }
    // fused router top-k, once per token (the last workgroup of the dispatch that asked for it)
    if (args.post == 1 && last_tg(CTR + args.ctr, ntg, sg * 32 + lane, &flag) && sg == 0) {
        for (uint t = 0; t < nt; t++)
            topk_sg(A + t * B.tstride, PB, args.seg[0].out_off, args.bias_off, args.sel_off, args.wscale, lane);
    }
}

// Batched fused --loop-cd lm_head: reads output.weight once across all `ntok` streams' (last, early)
// hidden-state pairs and folds `y_last * (1 + alpha) - y_early * alpha` per stream into `logits`.
#define LM_XQ_MAX 3072

template <int NR>
__device__ __forceinline__ void dot_q8_0_cd_b(const uchar * const * wp, int nb,
                                              const signed char xq[][LM_XQ_MAX], const float xd[][LM_XQ_MAX / 32],
                                              uint lane, uint nt, float acc0[MVB_NT][DMV_NR], float acc1[MVB_NT][DMV_NR]) {
    float s0[MVB_NT][NR], s1[MVB_NT][NR];
    #pragma unroll
    for (int t = 0; t < MVB_NT; t++) for (int r = 0; r < NR; r++) { s0[t][r] = 0; s1[t][r] = 0; }
    #pragma unroll 2
    for (int b = lane; b < nb; b += 32) {
        #pragma unroll
        for (int rr = 0; rr < NR; rr++) {
            const uchar * blk = wp[rr] + b * 34;
            const float wd = (float)*(const h16 *)blk;
            int w[8];
            #pragma unroll
            for (int i = 0; i < 8; i++) w[i] = *(const int *)(blk + 2 + 4 * i);
            #pragma unroll
            for (int t = 0; t < MVB_NT; t++) {
                if (t >= nt) break;
                const signed char * xb0 = xq[2 * t + 0] + b * 32;
                const signed char * xb1 = xq[2 * t + 1] + b * 32;
                int i0 = 0, i1 = 0;
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    i0 = __builtin_amdgcn_sdot4(w[i], *(const int *)(xb0 + 4 * i), i0, false);
                    i1 = __builtin_amdgcn_sdot4(w[i], *(const int *)(xb1 + 4 * i), i1, false);
                }
                s0[t][rr] += wd * xd[2 * t + 0][b] * (float)i0;
                s1[t][rr] += wd * xd[2 * t + 1][b] * (float)i1;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MVB_NT; t++) for (int rr = 0; rr < NR; rr++) { acc0[t][rr] += s0[t][rr]; acc1[t][rr] += s1[t][rr]; }
}

extern "C" __global__ void k_mv_loopcd_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const uchar * W = (const uchar *)__b0;
    float * A = (float *)__b2;
    const LoopCdMvArgs & a = *(const LoopCdMvArgs *)__b5;
    const Seg & S = a.seg;
    const uint tg = blockIdx.x, sg = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint nt = a.ntok;
    const uint nr = S.pad0 ? S.pad0 : DMV_NR;
    const uint row0 = tg * (DMV_NSG * nr) + sg * nr;
    __shared__ signed char xq[2 * MVB_NT][LM_XQ_MAX];
    __shared__ float xd[2 * MVB_NT][LM_XQ_MAX / 32];
    if (S.wtype == 8) {
        for (uint t = 0; t < nt; t++) {
            quant_x_i8(A + t * a.tstride + S.in_off, S.K, xq[2 * t + 0], xd[2 * t + 0], threadIdx.x, blockDim.x);
            quant_x_i8(A + t * a.tstride + a.early_off, S.K, xq[2 * t + 1], xd[2 * t + 1], threadIdx.x, blockDim.x);
        }
        __syncthreads();
    }
    if (row0 >= S.nrows) return;
    const ulong wbase = ulong(S.w_hi) << 32 | S.w_lo;
    const uchar * wp[DMV_NR];
    #pragma unroll
    for (int rr = 0; rr < DMV_NR; rr++) {
        const uint r2 = (rr < nr) && (row0 + rr < S.nrows) ? row0 + rr : S.nrows - 1;
        wp[rr] = W + wbase + (ulong)r2 * S.row_bytes;
    }
    float acc0[MVB_NT][DMV_NR] = {}, acc1[MVB_NT][DMV_NR] = {};
    if (S.wtype == 8) {
        if (nr == DMV_NR) dot_q8_0_cd_b<DMV_NR>(wp, S.K / 32, xq, xd, lane, nt, acc0, acc1);
        else if (nr == 4) dot_q8_0_cd_b<4>(wp, S.K / 32, xq, xd, lane, nt, acc0, acc1);
        else dot_q8_0_cd_b<2>(wp, S.K / 32, xq, xd, lane, nt, acc0, acc1);
    } else {
        const float * xs0[MVB_NT], * xs1[MVB_NT];
        #pragma unroll
        for (int t = 0; t < MVB_NT; t++) if (t < nt) {
            xs0[t] = A + t * a.tstride + S.in_off;
            xs1[t] = A + t * a.tstride + a.early_off;
        }
        if (nr == DMV_NR) {
            dot_q6k_bt<DMV_NR, MVB_NT, DMV_NR>(wp, S.K / 256, xs0, lane, nt, acc0);
            dot_q6k_bt<DMV_NR, MVB_NT, DMV_NR>(wp, S.K / 256, xs1, lane, nt, acc1);
        } else if (nr == 4) {
            dot_q6k_bt<4, MVB_NT, DMV_NR>(wp, S.K / 256, xs0, lane, nt, acc0);
            dot_q6k_bt<4, MVB_NT, DMV_NR>(wp, S.K / 256, xs1, lane, nt, acc1);
        } else {
            dot_q6k_bt<2, MVB_NT, DMV_NR>(wp, S.K / 256, xs0, lane, nt, acc0);
            dot_q6k_bt<2, MVB_NT, DMV_NR>(wp, S.K / 256, xs1, lane, nt, acc1);
        }
    }
    const float scale = 1.0f + a.alpha;
    for (uint t = 0; t < nt; t++) {
        float * At = A + t * a.tstride;
        for (uint rr = 0; rr < nr; rr++) {
            const float y0 = simd_sum(acc0[t][rr]);
            const float y1 = simd_sum(acc1[t][rr]);
            if (lane == 0 && row0 + rr < S.nrows) {
                const uint row = row0 + rr;
                At[S.out_off + row] = (row < a.n_vocab) ? (y0 * scale - y1 * a.alpha) : y0;
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Zero-LDS batched Q8_0 fast path: pre-quantize each unique input slice once into `BatchDec.buf`,
// then stream Q8_0 rows at NR=1 row/wave (4 rows/WG, 0 LDS, ~28 VGPRs) for full CU occupancy.
struct MvQuantBArgs {
    uint nslot, ntok, tstride, xq_off;
    uint xd_off, pad0, pad1, pad2;
    uint in_off[4];
    uint K[4];
};
struct MvQ8BArgs { MvBArgs b; uint xq_off, xd_off, pad0, pad1; };

extern "C" __global__ void k_mv_quant_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    float * A = (float *)__b2;
    const MvQuantBArgs & a = *(const MvQuantBArgs *)__b5;
    const uint b = blockIdx.x;
    const uint t = blockIdx.y;
    const uint s = blockIdx.z;
    const uint lane = threadIdx.x;
    if (s >= a.nslot || t >= a.ntok) return;
    const uint nb = a.K[s] >> 5;
    if (b >= nb) return;
    const ulong idx = (ulong)t * a.tstride + (b << 5) + lane;
    float v = A[idx + a.in_off[s]];
    if (a.pad0 == 1u && s == 0u) {
        const float alpha = __uint_as_float(a.pad1);
        v = (1.0f + alpha) * v - alpha * A[idx + a.in_off[1]];
    }
    const float mx = simd_max(fabsf(v));
    const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
    const uint xq_ts = a.pad2 ? a.pad2 : MVB_MAX_NT;
    signed char * xq = (signed char *)(A + a.xq_off) + (ulong)(s * xq_ts + t) * XQ_MAX;
    float * xd = A + a.xd_off + (ulong)(s * xq_ts + t) * (XQ_MAX / 32);
    if (lane == 0) xd[b] = mx > 0.0f ? (mx / 127.0f) : 0.0f;
    xq[(b << 5) + lane] = (signed char) min(max(__float2int_rn(v * inv), -127), 127);
}

// Zero-LDS batched Q8_0 segmented matvec: 2 sequential rows/wave (8 rows/WG) with <=56 VGPRs
// up to NT=32 (12-20 waves/SIMD on RDNA2, 0 LDS, 1x Q8_0 weight read across up to 32 streams).
template <int NT>
__device__ __forceinline__ void k_mv_q8_b_impl(void * __b0, void * __b1, void * __b2, void * __b4, void * __b5) {
    const uchar * W = (const uchar *)__b0;
    const uchar * PB = (const uchar *)__b1;
    float * A = (float *)__b2;
    float * CS = (float *)__b4;
    const MvQ8BArgs & Q = *(const MvQ8BArgs *)__b5;
    const MvBArgs & B = Q.b;
    const MvArgs & args = B.a;
    const uint tg = blockIdx.x;
    const uint sg = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31;
    const uint nt = B.ntok;

    uint si = 0;
    while (si + 1 < args.nseg && tg >= args.seg[si + 1].tg_start) si++;
    Seg S = args.seg[si];
    const uint row0 = (tg - S.tg_start) * 8u + sg * 2u;
    if (row0 >= S.nrows) return;

    const ulong wbase = ulong(S.w_hi) << 32 | S.w_lo;
    const uint nb = S.K >> 5;
    const uint qslot = S.pad0;
    const uint xq_ts = (Q.pad1 & 0xFFFFu) ? (Q.pad1 & 0xFFFFu) : MVB_MAX_NT;
    const bool seq_ptr_mode = (Q.pad1 & 0x80000000u) != 0u;
    const uint * seq_ptr = seq_ptr_mode ? (const uint *)(((ulong)Q.pad0 << 32) | (ulong)B.pad) : nullptr;
    const signed char * xq_s = (const signed char *)(A + Q.xq_off) + (ulong)(qslot * xq_ts) * XQ_MAX;
    const float * xd_s = A + Q.xd_off + (ulong)(qslot * xq_ts) * (XQ_MAX / 32);

    #pragma unroll
    for (uint r = 0; r < 2; r++) {
        const uint row = row0 + r;
        if (row >= S.nrows) break;
        const uchar * wp = W + wbase + (ulong)row * S.row_bytes;
        float acc[NT] = {};
        #pragma unroll 2
        for (uint b = lane; b < nb; b += 32) {
            const uchar * blk = wp + b * 34;
            const float wd = (float)*(const h16 *)blk;
            const int u0 = *(const int *)(blk +  2), u1 = *(const int *)(blk +  6);
            const int u2 = *(const int *)(blk + 10), u3 = *(const int *)(blk + 14);
            const int u4 = *(const int *)(blk + 18), u5 = *(const int *)(blk + 22);
            const int u6 = *(const int *)(blk + 26), u7 = *(const int *)(blk + 30);
            #pragma unroll
            for (uint t = 0; t < NT; t++) {
                if (t >= nt) break;
                const signed char * xb = xq_s + (ulong)t * XQ_MAX + (b << 5);
                const int4 x0 = *(const int4 *)(xb +  0);
                const int4 x1 = *(const int4 *)(xb + 16);
                int s = 0;
                s = __builtin_amdgcn_sdot4(u0, x0.x, s, false);
                s = __builtin_amdgcn_sdot4(u1, x0.y, s, false);
                s = __builtin_amdgcn_sdot4(u2, x0.z, s, false);
                s = __builtin_amdgcn_sdot4(u3, x0.w, s, false);
                s = __builtin_amdgcn_sdot4(u4, x1.x, s, false);
                s = __builtin_amdgcn_sdot4(u5, x1.y, s, false);
                s = __builtin_amdgcn_sdot4(u6, x1.z, s, false);
                s = __builtin_amdgcn_sdot4(u7, x1.w, s, false);
                acc[t] += wd * xd_s[(ulong)t * (XQ_MAX / 32) + b] * (float)s;
            }
        }
        for (uint t = 0; t < nt; t++) {
            const float y = simd_sum(acc[t]);
            if (lane == 0) {
                float * At = A + (ulong)t * B.tstride;
                const uint seq = seq_ptr ? seq_ptr[t] : mvb_seq8(B.pad, Q.pad0, t);
                float * CSt = CS + (ulong)seq * B.cs_stride;
                mv_epilogue_ro(S, row, y, At, CSt, PB);
            }
        }
    }
}

extern "C" __global__ void k_mv_q8_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    k_mv_q8_b_impl<4>(__b0, __b1, __b2, __b4, __b5);
}

extern "C" __global__ void k_mv_q8_b8(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    k_mv_q8_b_impl<8>(__b0, __b1, __b2, __b4, __b5);
}

extern "C" __global__ void __launch_bounds__(128) k_mv_q8_b16(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    k_mv_q8_b_impl<16>(__b0, __b1, __b2, __b4, __b5);
}

extern "C" __global__ void __launch_bounds__(128) k_mv_q8_b32(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    k_mv_q8_b_impl<32>(__b0, __b1, __b2, __b4, __b5);
}

template <int NT>
__device__ __forceinline__ void k_mv_loopcd_q8_b_impl(void * __b0, void * __b2, void * __b5) {
    const uchar * W = (const uchar *)__b0;
    float * A = (float *)__b2;
    const LoopCdMvArgs & a = *(const LoopCdMvArgs *)__b5;
    const Seg & S = a.seg;
    const uint row = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint lane = threadIdx.x & 31;
    const uint nt = a.ntok;
    if (row >= S.nrows) return;

    const uchar * wp = W + (ulong(S.w_hi) << 32 | S.w_lo) + (ulong)row * S.row_bytes;
    const uint nb = S.K >> 5;
    const signed char * xq0_s = (const signed char *)(A + a.pad[0]);
    const signed char * xq1_s = xq0_s + (ulong)MVB_MAX_NT * XQ_MAX;
    const float * xd0_s = A + a.pad[1];
    const float * xd1_s = xd0_s + (ulong)MVB_MAX_NT * (XQ_MAX / 32);

    float acc0[NT] = {}, acc1[NT] = {};
    #pragma unroll 2
    for (uint b = lane; b < nb; b += 32) {
        const uchar * blk = wp + b * 34;
        const float wd = (float)*(const h16 *)blk;
        const int w0 = *(const int *)(blk + 2);
        const int w1 = *(const int *)(blk + 6);
        const int w2 = *(const int *)(blk + 10);
        const int w3 = *(const int *)(blk + 14);
        const int w4 = *(const int *)(blk + 18);
        const int w5 = *(const int *)(blk + 22);
        const int w6 = *(const int *)(blk + 26);
        const int w7 = *(const int *)(blk + 30);
        #pragma unroll
        for (uint t = 0; t < NT; t++) {
            if (t >= nt) break;
            const signed char * xb0 = xq0_s + (ulong)t * XQ_MAX + (b << 5);
            const signed char * xb1 = xq1_s + (ulong)t * XQ_MAX + (b << 5);
            int i0 = 0, i1 = 0;
            i0 = __builtin_amdgcn_sdot4(w0, *(const int *)(xb0 +  0), i0, false);
            i1 = __builtin_amdgcn_sdot4(w0, *(const int *)(xb1 +  0), i1, false);
            i0 = __builtin_amdgcn_sdot4(w1, *(const int *)(xb0 +  4), i0, false);
            i1 = __builtin_amdgcn_sdot4(w1, *(const int *)(xb1 +  4), i1, false);
            i0 = __builtin_amdgcn_sdot4(w2, *(const int *)(xb0 +  8), i0, false);
            i1 = __builtin_amdgcn_sdot4(w2, *(const int *)(xb1 +  8), i1, false);
            i0 = __builtin_amdgcn_sdot4(w3, *(const int *)(xb0 + 12), i0, false);
            i1 = __builtin_amdgcn_sdot4(w3, *(const int *)(xb1 + 12), i1, false);
            i0 = __builtin_amdgcn_sdot4(w4, *(const int *)(xb0 + 16), i0, false);
            i1 = __builtin_amdgcn_sdot4(w4, *(const int *)(xb1 + 16), i1, false);
            i0 = __builtin_amdgcn_sdot4(w5, *(const int *)(xb0 + 20), i0, false);
            i1 = __builtin_amdgcn_sdot4(w5, *(const int *)(xb1 + 20), i1, false);
            i0 = __builtin_amdgcn_sdot4(w6, *(const int *)(xb0 + 24), i0, false);
            i1 = __builtin_amdgcn_sdot4(w6, *(const int *)(xb1 + 24), i1, false);
            i0 = __builtin_amdgcn_sdot4(w7, *(const int *)(xb0 + 28), i0, false);
            i1 = __builtin_amdgcn_sdot4(w7, *(const int *)(xb1 + 28), i1, false);
            acc0[t] += wd * xd0_s[t * (XQ_MAX / 32) + b] * (float)i0;
            acc1[t] += wd * xd1_s[t * (XQ_MAX / 32) + b] * (float)i1;
        }
    }
    const float scale = 1.0f + a.alpha;
    for (uint t = 0; t < nt; t++) {
        const float y0 = simd_sum(acc0[t]);
        const float y1 = simd_sum(acc1[t]);
        if (lane == 0) {
            float * At = A + (ulong)t * a.tstride;
            At[S.out_off + row] = (row < a.n_vocab) ? (y0 * scale - y1 * a.alpha) : y0;
        }
    }
}

extern "C" __global__ void k_mv_loopcd_q8_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    k_mv_loopcd_q8_b_impl<4>(__b0, __b2, __b5);
}

extern "C" __global__ void k_mv_loopcd_q8_b8(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    k_mv_loopcd_q8_b_impl<8>(__b0, __b2, __b5);
}

// Batched F16 segmented matvec (router + loop controller down): NR rows/WG x 4 waves split-K
// (128 threads, stride 1024 -> 3..5 iterations/wave). NR=4 for NT<=8, NR=2 for NT=16 (0 spills!).
template <int NT, int NR = 4>
__device__ __forceinline__ void k_mv_f16_b_impl(void * __b1, void * __b2, void * __b5, void * __b7) {
    const uchar * PB = (const uchar *)__b1;
    float * A = (float *)__b2;
    const MvBArgs & B = *(const MvBArgs *)__b5;
    const MvArgs & args = B.a;
    atomic_uint * CTR = (atomic_uint *)__b7;
    __shared__ uint flag;
    __shared__ float wsum[4][NR][NT];
    const uint tg = blockIdx.x, ntg = gridDim.x;
    const uint tid = threadIdx.x;
    const uint wave = tid >> 5, lane = tid & 31;
    const uint nt = B.ntok;

    uint si = 0;
    while (si + 1 < args.nseg && tg >= args.seg[si + 1].tg_start) si++;
    const Seg & S = args.seg[si];
    const uint row0 = (tg - S.tg_start) * (uint)NR;
    if (row0 < S.nrows) {
        const uchar * base = PB + (ulong(S.w_hi) << 32 | S.w_lo);
        const uchar * wp[NR];
        #pragma unroll
        for (uint r = 0; r < NR; r++) {
            const uint rr = (row0 + r < S.nrows) ? (row0 + r) : (S.nrows - 1);
            wp[r] = base + (ulong)rr * S.row_bytes;
        }
        float acc[NR][NT];
        #pragma unroll
        for (uint r = 0; r < NR; r++)
            #pragma unroll
            for (uint t = 0; t < NT; t++) acc[r][t] = 0.0f;

        #pragma unroll 2
        for (uint i = tid * 8; i < S.K; i += 1024) {
            v4u wv[NR];
            #pragma unroll
            for (uint r = 0; r < NR; r++) wv[r] = *(const v4u *)(wp[r] + 2 * i);
            #pragma unroll
            for (uint t = 0; t < NT; t++) {
                if (t >= nt) break;
                const float * x = A + (ulong)t * B.tstride + S.in_off + i;
                const v4f xa = *(const v4f *)(x + 0);
                const v4f xb = *(const v4f *)(x + 4);
                const v2h x0 = mk_v2h(mk_v2f(xa.x, xa.y));
                const v2h x1 = mk_v2h(mk_v2f(xa.z, xa.w));
                const v2h x2 = mk_v2h(mk_v2f(xb.x, xb.y));
                const v2h x3 = mk_v2h(mk_v2f(xb.z, xb.w));
                #pragma unroll
                for (uint r = 0; r < NR; r++) {
                    acc[r][t] = d_fdot2(as_type<v2h>(wv[r].x), x0, acc[r][t]);
                    acc[r][t] = d_fdot2(as_type<v2h>(wv[r].y), x1, acc[r][t]);
                    acc[r][t] = d_fdot2(as_type<v2h>(wv[r].z), x2, acc[r][t]);
                    acc[r][t] = d_fdot2(as_type<v2h>(wv[r].w), x3, acc[r][t]);
                }
            }
        }
        #pragma unroll
        for (uint r = 0; r < NR; r++) {
            #pragma unroll
            for (uint t = 0; t < NT; t++) {
                if (t >= nt) break;
                const float s = simd_sum(acc[r][t]);
                if (lane == 0) wsum[wave][r][t] = s;
            }
        }
        __syncthreads();
        if (wave < (uint)NR && lane < nt && row0 + wave < S.nrows) {
            A[(ulong)lane * B.tstride + S.out_off + row0 + wave] =
                wsum[0][wave][lane] + wsum[1][wave][lane] + wsum[2][wave][lane] + wsum[3][wave][lane];
        }
    }
    if (args.post == 1 && last_tg(CTR + args.ctr, ntg, (ushort)tid, &flag)) {
        for (uint t = wave; t < nt; t += 4)
            topk_sg(A + (ulong)t * B.tstride, PB, args.seg[0].out_off, args.bias_off, args.sel_off, args.wscale, lane);
    }
}

extern "C" __global__ void __launch_bounds__(128) k_mv_f16_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7) {
    k_mv_f16_b_impl<4, 4>(__b1, __b2, __b5, __b7);
}

extern "C" __global__ void __launch_bounds__(128) k_mv_f16_b8(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7) {
    k_mv_f16_b_impl<8, 4>(__b1, __b2, __b5, __b7);
}

extern "C" __global__ void __launch_bounds__(128) k_mv_f16_b16(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7) {
    k_mv_f16_b_impl<16, 2>(__b1, __b2, __b5, __b7);
}

// High-occupancy small-M F16 GEMM for packed prefill/gigadecode router (`128x2304`) and loop
// controller down (`64x4608`, split input `in2`): NR=2 rows/WG x 4 waves split-K across `K`,
// `NT` tokens/WG (`grid = (row_tiles, ceil(T/NT), 1)`). Replaces CU-starved `k_gemm_p` (1..6 WGs)
// with 64..512 WGs across 60 CUs, 0 spills, 512 B LDS, exact same `GemmArgs` ABI.
template <int NT, int NR = 2>
__device__ __forceinline__ void k_gemm_f16_sm_impl(void * __b0, void * __b1, void * __b2, void * __b5) {
    const uchar * W = (const uchar *) __b0;
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    const GemmArgs & args = *(const GemmArgs *) __b5;
    __shared__ float wsum[4][NR][NT];

    uint si = 0;
    while (si + 1 < args.nseg && blockIdx.x >= args.seg[si + 1].tile_start) si++;
    const GSeg & G = args.seg[si];
    const uint row0 = (blockIdx.x - G.tile_start) * (uint) NR;
    const uint tok0 = blockIdx.y * (uint) NT;
    if (row0 >= G.nrows || tok0 >= args.T) return;
    const uint nt = min((uint) NT, args.T - tok0);
    const uint tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;

    const uchar * base = (G.wsrc ? PB : W) + (ulong(G.w_hi) << 32 | G.w_lo);
    const uchar * wp[NR];
    #pragma unroll
    for (uint r = 0; r < NR; r++) {
        const uint rr = (row0 + r < G.nrows) ? (row0 + r) : (G.nrows - 1);
        wp[r] = base + (ulong) rr * G.row_bytes;
    }
    const uint K = G.K;
    const uint Kx = G.in2 ? (K >> 1) : K;
    const float * xin0 = A + G.in_off;
    const float * xin1 = G.in2 ? (A + G.in2) : nullptr;

    float acc[NR][NT];
    #pragma unroll
    for (uint r = 0; r < NR; r++)
        #pragma unroll
        for (uint t = 0; t < NT; t++) acc[r][t] = 0.0f;

    #pragma unroll 2
    for (uint i = tid * 8u; i < K; i += 1024u) {
        v4u wv[NR];
        #pragma unroll
        for (uint r = 0; r < NR; r++) wv[r] = *(const v4u *) (wp[r] + (ulong) i * 2u);
        const bool second = (xin1 != nullptr) && (i >= Kx);
        const float * xbase = second ? xin1 : xin0;
        const uint xi = second ? (i - Kx) : i;
        #pragma unroll
        for (uint t = 0; t < NT; t++) {
            if (t >= nt) break;
            const float * x = xbase + (ulong) (tok0 + t) * Kx + xi;
            const v4f xa = *(const v4f *) (x + 0);
            const v4f xb = *(const v4f *) (x + 4);
            const v2h x0 = mk_v2h(mk_v2f(xa.x, xa.y));
            const v2h x1 = mk_v2h(mk_v2f(xa.z, xa.w));
            const v2h x2 = mk_v2h(mk_v2f(xb.x, xb.y));
            const v2h x3 = mk_v2h(mk_v2f(xb.z, xb.w));
            #pragma unroll
            for (uint r = 0; r < NR; r++) {
                acc[r][t] = d_fdot2(as_type<v2h>(wv[r].x), x0, acc[r][t]);
                acc[r][t] = d_fdot2(as_type<v2h>(wv[r].y), x1, acc[r][t]);
                acc[r][t] = d_fdot2(as_type<v2h>(wv[r].z), x2, acc[r][t]);
                acc[r][t] = d_fdot2(as_type<v2h>(wv[r].w), x3, acc[r][t]);
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < NR; r++) {
        #pragma unroll
        for (uint t = 0; t < NT; t++) {
            if (t >= nt) break;
            const float s = simd_sum(acc[r][t]);
            if (lane == 0) wsum[wave][r][t] = s;
        }
    }
    __syncthreads();
    if (wave < (uint) NR && lane < nt && row0 + wave < G.nrows) {
        A[G.out_off + (ulong) (tok0 + lane) * G.ldo + row0 + wave] =
            wsum[0][wave][lane] + wsum[1][wave][lane] + wsum[2][wave][lane] + wsum[3][wave][lane];
    }
}

extern "C" __global__ void __launch_bounds__(128) k_gemm_f16_sm8(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    k_gemm_f16_sm_impl<8, 2>(__b0, __b1, __b2, __b5);
}

extern "C" __global__ void __launch_bounds__(128) k_gemm_f16_sm16(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    k_gemm_f16_sm_impl<16, 2>(__b0, __b1, __b2, __b5);
}

// ------------------------------------------------------------------------------------------------
// k_ctrl_apply with fp16 gain/forget matrices, over T tokens. Same body and numerics as
// k_ctrl_apply_f16; the ss/ctrlg slots live inside the token's slice here, so `toff` replaces the
// single-token `tok * 128` / `tok * 64` strides.
extern "C" __global__ void k_ctrl_apply_f16_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7) {
    const uchar * PB = (const uchar *)__b1;
    float * A = (float *)__b2;
    CtrlArgs & a = *(CtrlArgs *)__b5;
    atomic_uint * CTR = (atomic_uint *)__b7;
    const v3u tg = mk_v3u(blockIdx.x, blockIdx.y, blockIdx.z);
    const v3u ntg = mk_v3u(gridDim.x, gridDim.y, gridDim.z);
    const ushort tid = ((ushort)threadIdx.x), sg = ((ushort)(threadIdx.x >> 5)), lane = ((ushort)(threadIdx.x & 31));
    __shared__ float sh[32];
    __shared__ uint flag;
    CtrlJob & J = a.job[tg.y];
    const uint tok = tg.z;
    const ulong toff = (ulong)tok * a.tstride;
    const uint ch = tg.x * 32 + sg * 4 + lane / 8;
    const uint p = lane % 8;
    float g[8];
    for (int i = 0; i < 8; i++) g[i] = A[J.out_off + toff + p * 8 + i];
    const v4u ga = *(const v4u *)(PB + J.gain_off + ch * 128 + p * 16);
    const v4u fa = *(const v4u *)(PB + J.forget_off + ch * 128 + p * 16);
    const v2f q0 = mk_v2f(g[0], g[1]), q1 = mk_v2f(g[2], g[3]);
    const v2f q2 = mk_v2f(g[4], g[5]), q3 = mk_v2f(g[6], g[7]);
    const v2f ha0 = mk_v2f(as_type<v2h>(ga.x)), ha1 = mk_v2f(as_type<v2h>(ga.y));
    const v2f ha2 = mk_v2f(as_type<v2h>(ga.z)), ha3 = mk_v2f(as_type<v2h>(ga.w));
    const v2f hf0 = mk_v2f(as_type<v2h>(fa.x)), hf1 = mk_v2f(as_type<v2h>(fa.y));
    const v2f hf2 = mk_v2f(as_type<v2h>(fa.z)), hf3 = mk_v2f(as_type<v2h>(fa.w));
    float dg = (ha0.x * q0.x + ha0.y * q0.y) + (ha1.x * q1.x + ha1.y * q1.y)
             + (ha2.x * q2.x + ha2.y * q2.y) + (ha3.x * q3.x + ha3.y * q3.y);
    float df = (hf0.x * q0.x + hf0.y * q0.y) + (hf1.x * q1.x + hf1.y * q1.y)
             + (hf2.x * q2.x + hf2.y * q2.y) + (hf3.x * q3.x + hf3.y * q3.y);
    dg += simd_shuffle_xor(dg, 1); dg += simd_shuffle_xor(dg, 2); dg += simd_shuffle_xor(dg, 4);
    df += simd_shuffle_xor(df, 1); df += simd_shuffle_xor(df, 2); df += simd_shuffle_xor(df, 4);
    float o = 0;
    if (p == 0) {
        const float u = A[J.u_off + toff + ch], m = A[J.m_off + toff + ch];
        o = u - tanh(df) * u + tanh(dg) * m;
        A[J.res_out + toff + ch] = o;
    }
    const float ss = tg_sum(o * o, sh, sg, lane, 8);
    if (tid == 0) A[J.ss_off + toff + tg.x] = ss;
    if (J.norm_w >= 0 && last_tg(CTR + tok * MVB_CTR_STRIDE + J.ctr, ntg.x, tid, &flag)) {
        float t = 0;
        for (uint i = 0; i < ntg.x; i++) t += A[J.ss_off + toff + i];
        const float r = rsqrt(t / E + 1e-6f);
        const float * w = (const float *)(PB + J.norm_w);
        for (uint i = tid; i < E; i += 256) A[J.res_out + toff + i] *= r * w[i];
    }
}

// ------------------------------------------------------------------------------------------------
// expert gate+up over T tokens, one expert per tile: the routing tile list (k_moe_tiles_dec_b) groups
// the tokens' assignments by expert, so a Q4_K/IQ4_XS row is fetched once and dotted against every
// token assigned to it. Per-assignment output into act[tok][k], exactly as the single-token kernel.
template <int NR, int NT, int NW>
__device__ __forceinline__ void dot_iq4xs_ab(const uchar * const * wp, int nb, const float * const * xs, uint lane, uint nt, float acc[NT][NW]) {
    const uint ib = lane >> 2, j = (lane & 3u) << 2;
    for (int b = 0; b < nb; b++) {
        #pragma unroll
        for (int r = 0; r < NR; r++) {
            const uchar * blk = wp[r] + b * 136;
            const uint2 h = *(const uint2 *) blk;
            const uint sl = (h.y >> (8 * (ib >> 1))) & 0xFFu;
            const int ls = (int)(((sl >> (4 * (ib & 1))) & 0xFu) | (((h.x >> (16 + 2 * ib)) & 3u) << 4));
            const float d = (float)as_type<h16>((ushort)(h.x & 0xFFFFu)) * (float)(ls - 32);
            uint u; __builtin_memcpy(&u, blk + 8 + 4 * lane, 4);
            const v4f wlo = mk_v4f(as_type<v4c>(iq4_lut16((int)(u & 0x0F0F0F0Fu))));
            const v4f whi = mk_v4f(as_type<v4c>(iq4_lut16((int)((u >> 4) & 0x0F0F0F0Fu))));
            #pragma unroll
            for (int t = 0; t < NT; t++) {
                if (t >= nt) break;
                const float * xp = xs[t] + b * 256 + ib * 32 + j;
                acc[t][r] += d * (dot(*(const v4f *) xp, wlo) + dot(*(const v4f *) (xp + 16), whi));
            }
        }
    }
}

template <int NR, int NT, int NW>
__device__ __forceinline__ void dot_q4k_ab(const uchar * const * wp, int nb, const float * const * xs, uint lane, uint nt, float acc[NT][NW]) {
    const uint g = lane >> 3, q = (lane & 7u) << 2;
    for (int ib = 0; ib < nb; ib++) {
        #pragma unroll
        for (int r = 0; r < NR; r++) {
            const uchar * b = wp[r] + ib * 144;
            const uint4 h = *(const uint4 *) b;
            const uint u = *(const uint *)(b + 16 + 4 * lane);
            const h16 dh = as_type<h16>((ushort)(h.x & 0xFFFFu)), dmh = as_type<h16>((ushort)(h.x >> 16));
            const float d = (float)dh, dm = (float)dmh;
            float sc0, m0, sc1, m1;
            k4_scale_min_pair(g, h.y, h.z, h.w, sc0, m0, sc1, m1);
            #pragma unroll
            for (int t = 0; t < NT; t++) {
                if (t >= nt) break;
                const float * xp = xs[t] + ib * 256 + g * 64 + q;
                const v4f xa = *(const v4f *) xp, xb = *(const v4f *) (xp + 32);
                const float sa = xa.x + xa.y + xa.z + xa.w;
                const float sb = xb.x + xb.y + xb.z + xb.w;
                const float lo = nib_dot(xa, u & 0x0f0f0f0fu);
                const float hi = nib_dot(xb, (u >> 4) & 0x0f0f0f0fu);
                acc[t][r] += d * (sc0 * lo + sc1 * hi) - dm * (m0 * sa + m1 * sb);
            }
        }
    }
}

template <int NT>
__device__ __forceinline__ void k_moe_gu_b_impl(void * __b2, void * __b5) {
    float * A = (float *)__b2;
    MoeBArgs & B = *(MoeBArgs *)__b5;
    const MoeArgs & a = B.a;
    const uint sg = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const uint bid = blockIdx.y;
    const uint ntiles = ((const uint *)(A + B.ntiles_off))[0];
    if (bid >= ntiles) return;
    const uint * tr = (const uint *)(A + B.tiles_off) + bid * 3;
    const uint e = tr[0], as0 = tr[1], cnt = tr[2];
    const uint i0 = (blockIdx.x * nw + sg) * GU_COLS;
    if (i0 >= FF) return;
    const ulong base = (ulong(a.gu_hi) << 32 | a.gu_lo) + (ulong)e * a.gu_expert_bytes;
    const uchar * wp[2 * GU_COLS];
    #pragma unroll
    for (int c = 0; c < GU_COLS; c++) {
        const uint col = (i0 + c < FF) ? i0 + c : FF - 1;
        wp[c] = (const uchar *)base + (ulong)col * a.gu_row_bytes;
        wp[GU_COLS + c] = (const uchar *)base + (ulong)(FF + col) * a.gu_row_bytes;
    }
    const uint * as = (const uint *)(A + B.as_off) + as0;
    for (uint t0 = 0; t0 < cnt; t0 += NT) {
        const uint c_rem = min((uint)NT, cnt - t0);
        const float * xs[NT];
        #pragma unroll
        for (int t = 0; t < NT; t++) if (t < (int)c_rem) xs[t] = A + a.x_off + (ulong)(as[t0 + t] / TOPK) * B.tstride;
        float acc[NT][2 * GU_COLS] = {};
        if (a.gu_type == 23) dot_iq4xs_ab<2 * GU_COLS, NT, 2 * GU_COLS>(wp, E / 256, xs, lane, c_rem, acc);
        else dot_q4k_ab<2 * GU_COLS, NT, 2 * GU_COLS>(wp, E / 256, xs, lane, c_rem, acc);
        #pragma unroll
        for (int c = 0; c < GU_COLS; c++) {
            if (i0 + c >= FF) continue;
            for (uint t = 0; t < c_rem; t++) {
                const float gt = simd_sum(acc[t][c]), up = simd_sum(acc[t][GU_COLS + c]);
                if (lane == 0) {
                    const uint id = as[t0 + t];
                    A[a.act_off + (ulong)(id / TOPK) * B.tstride + (id % TOPK) * FF + i0 + c] = situ(gt, up, a);
                }
            }
        }
    }
}

extern "C" __global__ void k_moe_gu_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    k_moe_gu_b_impl<4>(__b2, __b5);
}

extern "C" __global__ void k_moe_gu_b8(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    k_moe_gu_b_impl<8>(__b2, __b5);
}

// Routing tile list of one batched decode/verify step: 128-thread parallel LDS histogram + wave scan
// grouping arbitrary (T x TOPK) assignments by expert ID 0..NEXP-1.
extern "C" __global__ void k_moe_tiles_dec_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    float * A = (float *)__b2;
    const TileArgs & t = *(const TileArgs *)__b5;
    const uint tid = threadIdx.x;
    const uint sg = tid >> 5, lane = tid & 31;
    __shared__ uint cnt[NEXP];
    __shared__ uint off[NEXP];
    __shared__ uint wsum_c[4];
    __shared__ uint wsum_a[4];

    cnt[tid] = 0u;
    __syncthreads();

    const uint n = t.ntok * TOPK;
    for (uint i = tid; i < n; i += 128u) {
        const uint tok = i / TOPK, k = i % TOPK;
        const uint e = (uint)(int)A[t.sel_off + (ulong)tok * t.tstride + k];
        atomicAdd(&cnt[e], 1u);
    }
    __syncthreads();

    const uint c = cnt[tid];
    const uint act = c > 0u ? 1u : 0u;
    uint sc = c, sa = act;
    #pragma unroll
    for (uint d = 1; d < 32; d <<= 1) {
        const uint vc = __shfl_up(sc, d, 32);
        const uint va = __shfl_up(sa, d, 32);
        if (lane >= d) { sc += vc; sa += va; }
    }
    if (lane == 31) { wsum_c[sg] = sc; wsum_a[sg] = sa; }
    __syncthreads();

    uint wc = 0u, wa = 0u;
    #pragma unroll
    for (uint w = 0; w < 4; w++) {
        if (w < sg) { wc += wsum_c[w]; wa += wsum_a[w]; }
    }
    const uint my_off = wc + sc - c;
    const uint my_tile = wa + sa - act;
    off[tid] = my_off;
    if (act) {
        uint * tiles = (uint *)(A + t.tiles_off);
        tiles[my_tile * 3 + 0] = tid;
        tiles[my_tile * 3 + 1] = my_off;
        tiles[my_tile * 3 + 2] = c;
    }
    if (tid == NEXP - 1) {
        ((uint *)(A + t.ntiles_off))[0] = my_tile + act;
    }
    __syncthreads();

    for (uint i = tid; i < n; i += 128u) {
        const uint tok = i / TOPK, k = i % TOPK;
        const uint e = (uint)(int)A[t.sel_off + (ulong)tok * t.tstride + k];
        const uint dst = atomicAdd(&off[e], 1u);
        ((uint *)(A + t.as_off))[dst] = i;
    }
}

// ------------------------------------------------------------------------------------------------
// Fast int8-activation (`sdot4`) expert gate+up for speculative verify (`IQ4_XS`):
// pre-quantized x lives at `a.norm_off` (xq, stride XQ_MAX) and `a.ss_off` (xd, stride XQ_MAX/32).
// 2 rows/wave (8 rows/WG -> 144 X-blocks, halves xq_s L2 traffic & empty-tile WG dispatch overhead).
template <int NT>
__device__ __forceinline__ void k_moe_gu_verify_b_impl(void * __b2, void * __b5) {
    float * A = (float *)__b2;
    const MoeBArgs & B = *(const MoeBArgs *)__b5;
    const MoeArgs & a = B.a;
    const uint sg = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const uint bid = blockIdx.y;
    const uint ntiles = ((const uint *)(A + B.ntiles_off))[0];
    if (bid >= ntiles) return;
    const uint * tr = (const uint *)(A + B.tiles_off) + bid * 3;
    const uint e = tr[0], as0 = tr[1], cnt = tr[2];
    const uint col0 = (blockIdx.x * nw + sg) * 2u;
    if (col0 >= FF) return;

    const ulong base = (ulong(a.gu_hi) << 32 | a.gu_lo) + (ulong)e * a.gu_expert_bytes;
    const uchar * wg0 = (const uchar *)base + (ulong)col0 * a.gu_row_bytes;
    const uchar * wg1 = wg0 + a.gu_row_bytes;
    const uchar * wu0 = (const uchar *)base + (ulong)(FF + col0) * a.gu_row_bytes;
    const uchar * wu1 = wu0 + a.gu_row_bytes;
    const uint * as = (const uint *)(A + B.as_off) + as0;
    const signed char * xq_s = (const signed char *)(A + (uint)a.norm_off);
    const float * xd_s = A + (uint)a.ss_off;

    const uint ib = lane >> 2, j = (lane & 3u) << 2;
    for (uint t0 = 0; t0 < cnt; t0 += NT) {
        const uint c_rem = min((uint)NT, cnt - t0);
        uint tok_id[NT];
        #pragma unroll
        for (uint t = 0; t < NT; t++) tok_id[t] = (t < c_rem) ? (as[t0 + t] / TOPK) : 0u;

        float acc0[NT] = {}, acc1[NT] = {};
        // Gate rows (col0, col0 + 1): load xq/xd ONCE per token across both rows!
        for (uint b = 0; b < E / 256; b++) {
            const uint sb = (b << 3) + ib;
            const uchar * b0 = wg0 + b * 136;
            const uchar * b1 = wg1 + b * 136;
            const uint2 h0 = *(const uint2 *)b0;
            const uint2 h1 = *(const uint2 *)b1;
            const uint sl0 = (h0.y >> (8 * (ib >> 1))) & 0xFFu;
            const uint sl1 = (h1.y >> (8 * (ib >> 1))) & 0xFFu;
            const int ls0 = (int)(((sl0 >> (4 * (ib & 1))) & 0xFu) | (((h0.x >> (16 + 2 * ib)) & 3u) << 4));
            const int ls1 = (int)(((sl1 >> (4 * (ib & 1))) & 0xFu) | (((h1.x >> (16 + 2 * ib)) & 3u) << 4));
            const float d0 = (float)as_type<h16>((ushort)(h0.x & 0xFFFFu)) * (float)(ls0 - 32);
            const float d1 = (float)as_type<h16>((ushort)(h1.x & 0xFFFFu)) * (float)(ls1 - 32);
            uint u0, u1;
            __builtin_memcpy(&u0, b0 + 8 + 4 * lane, 4);
            __builtin_memcpy(&u1, b1 + 8 + 4 * lane, 4);
            const int w0lo = iq4_lut16((int)(u0 & 0x0F0F0F0Fu));
            const int w0hi = iq4_lut16((int)((u0 >> 4) & 0x0F0F0F0Fu));
            const int w1lo = iq4_lut16((int)(u1 & 0x0F0F0F0Fu));
            const int w1hi = iq4_lut16((int)((u1 >> 4) & 0x0F0F0F0Fu));
            #pragma unroll
            for (uint t = 0; t < NT; t++) {
                if (t >= c_rem) break;
                const uint tok = tok_id[t];
                const signed char * xb = xq_s + (ulong)tok * XQ_MAX + (sb << 5) + j;
                const int xlo = *(const int *)xb;
                const int xhi = *(const int *)(xb + 16);
                const float xdv = xd_s[tok * (XQ_MAX / 32) + sb];
                int i0 = __builtin_amdgcn_sdot4(w0lo, xlo, 0, false);
                i0 = __builtin_amdgcn_sdot4(w0hi, xhi, i0, false);
                int i1 = __builtin_amdgcn_sdot4(w1lo, xlo, 0, false);
                i1 = __builtin_amdgcn_sdot4(w1hi, xhi, i1, false);
                acc0[t] += d0 * xdv * (float)i0;
                acc1[t] += d1 * xdv * (float)i1;
            }
        }
        float gt0[NT], gt1[NT];
        #pragma unroll
        for (uint t = 0; t < NT; t++) {
            if (t < c_rem) {
                gt0[t] = simd_sum(acc0[t]);
                gt1[t] = simd_sum(acc1[t]);
            }
            acc0[t] = 0.0f;
            acc1[t] = 0.0f;
        }
        // Up rows (FF + col0, FF + col0 + 1)
        for (uint b = 0; b < E / 256; b++) {
            const uint sb = (b << 3) + ib;
            const uchar * b0 = wu0 + b * 136;
            const uchar * b1 = wu1 + b * 136;
            const uint2 h0 = *(const uint2 *)b0;
            const uint2 h1 = *(const uint2 *)b1;
            const uint sl0 = (h0.y >> (8 * (ib >> 1))) & 0xFFu;
            const uint sl1 = (h1.y >> (8 * (ib >> 1))) & 0xFFu;
            const int ls0 = (int)(((sl0 >> (4 * (ib & 1))) & 0xFu) | (((h0.x >> (16 + 2 * ib)) & 3u) << 4));
            const int ls1 = (int)(((sl1 >> (4 * (ib & 1))) & 0xFu) | (((h1.x >> (16 + 2 * ib)) & 3u) << 4));
            const float d0 = (float)as_type<h16>((ushort)(h0.x & 0xFFFFu)) * (float)(ls0 - 32);
            const float d1 = (float)as_type<h16>((ushort)(h1.x & 0xFFFFu)) * (float)(ls1 - 32);
            uint u0, u1;
            __builtin_memcpy(&u0, b0 + 8 + 4 * lane, 4);
            __builtin_memcpy(&u1, b1 + 8 + 4 * lane, 4);
            const int w0lo = iq4_lut16((int)(u0 & 0x0F0F0F0Fu));
            const int w0hi = iq4_lut16((int)((u0 >> 4) & 0x0F0F0F0Fu));
            const int w1lo = iq4_lut16((int)(u1 & 0x0F0F0F0Fu));
            const int w1hi = iq4_lut16((int)((u1 >> 4) & 0x0F0F0F0Fu));
            #pragma unroll
            for (uint t = 0; t < NT; t++) {
                if (t >= c_rem) break;
                const uint tok = tok_id[t];
                const signed char * xb = xq_s + (ulong)tok * XQ_MAX + (sb << 5) + j;
                const int xlo = *(const int *)xb;
                const int xhi = *(const int *)(xb + 16);
                const float xdv = xd_s[tok * (XQ_MAX / 32) + sb];
                int i0 = __builtin_amdgcn_sdot4(w0lo, xlo, 0, false);
                i0 = __builtin_amdgcn_sdot4(w0hi, xhi, i0, false);
                int i1 = __builtin_amdgcn_sdot4(w1lo, xlo, 0, false);
                i1 = __builtin_amdgcn_sdot4(w1hi, xhi, i1, false);
                acc0[t] += d0 * xdv * (float)i0;
                acc1[t] += d1 * xdv * (float)i1;
            }
        }
        #pragma unroll
        for (uint t = 0; t < NT; t++) {
            if (t >= c_rem) break;
            const float up0 = simd_sum(acc0[t]);
            const float up1 = simd_sum(acc1[t]);
            if (lane == 0) {
                const uint id = as[t0 + t];
                float * dst = A + a.act_off + (ulong)(id / TOPK) * B.tstride + (id % TOPK) * FF + col0;
                dst[0] = situ(gt0[t], up0, a);
                dst[1] = situ(gt1[t], up1, a);
            }
        }
    }
}

extern "C" __global__ void k_moe_gu_verify_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    k_moe_gu_verify_b_impl<4>(__b2, __b5);
}

extern "C" __global__ void k_moe_gu_verify_b8(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    k_moe_gu_verify_b_impl<8>(__b2, __b5);
}

// Pre-quantize all `ntok * TOPK * FF` SiTU activations ONCE per layer into `xq_off`/`xd_off`
// so `k_moe_down_verify_b` needs 0 bytes LDS and does zero redundant per-WG quantization.
// Grid = (FF/32, TOPK, ntok), block = 32.
struct MoeQuantActArgs { uint ntok, tstride, act_off, xq_off, xd_off, pad[3]; };

extern "C" __global__ void k_moe_quant_act_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    float * A = (float *)__b2;
    const MoeQuantActArgs & a = *(const MoeQuantActArgs *)__b5;
    const uint b = blockIdx.x, k = blockIdx.y, tok = blockIdx.z, lane = threadIdx.x;
    if (tok >= a.ntok) return;
    const uint id = tok * TOPK + k;
    const float v = A[(ulong)tok * a.tstride + a.act_off + k * FF + (b << 5) + lane];
    const float mx = simd_max(fabsf(v));
    const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
    signed char * xq = (signed char *)(A + a.xq_off) + (ulong)id * FF + (b << 5);
    float * xd = A + a.xd_off + (ulong)id * (FF / 32);
    if (lane == 0) xd[b] = mx > 0.0f ? (mx / 127.0f) : 0.0f;
    xq[lane] = (signed char) min(max(__float2int_rn(v * inv), -127), 127);
}

// ------------------------------------------------------------------------------------------------
// Expert-grouped tiled IQ4_NL down projection for speculative verify (`T = 1..=8`):
// 0 bytes LDS (reads pre-quantized SiTU activations from `a.norm_off`/`a.ss_off`),
// 4 rows/wave (16 rows/WG -> 144 X-blocks), writes `wk * y` into `A[out_off + id * E + row]`
// (zero atomics; summed deterministically in routing-slot order by `k_verify_postconv`).
template <int NT>
__device__ __forceinline__ void k_moe_down_verify_b_impl(void * __b2, void * __b5) {
    float * A = (float *)__b2;
    const MoeBArgs & B = *(const MoeBArgs *)__b5;
    const MoeArgs & a = B.a;
    const uint bid = blockIdx.y;
    const uint ntiles = ((const uint *)(A + B.ntiles_off))[0];
    if (bid >= ntiles) return;

    const uint * tr = (const uint *)(A + B.tiles_off) + bid * 3;
    const uint e = tr[0], as0 = tr[1], cnt = tr[2];
    const uint * as = (const uint *)(A + B.as_off) + as0;

    const uint sg = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint row0 = (blockIdx.x * 4u + sg) * 4u;
    if (row0 >= E) return;

    const signed char * xq_all = (const signed char *)(A + (uint)a.norm_off);
    const float * xd_all = A + (uint)a.ss_off;
    const ulong base = (ulong(a.dn_hi) << 32 | a.dn_lo) + (ulong)e * a.dn_expert_bytes;
    for (uint t0 = 0; t0 < cnt; t0 += NT) {
        const uint c_rem = min((uint)NT, cnt - t0);
        uint ids[NT];
        float wks[NT];
        #pragma unroll
        for (uint t = 0; t < NT; t++) {
            if (t < c_rem) {
                const uint id = as[t0 + t];
                ids[t] = id;
                wks[t] = A[(ulong)(id / TOPK) * B.tstride + a.sel_off + TOPK + (id % TOPK)];
            } else {
                ids[t] = 0u;
                wks[t] = 0.0f;
            }
        }
        #pragma unroll
        for (uint r = 0; r < 4; r++) {
            const uint row = row0 + r;
            const uchar * rp = (const uchar *)base + (ulong)row * a.dn_row_bytes;
            float acc[NT] = {};
            for (uint b = lane; b < (FF / 32); b += 32) {
                const uchar * bq = rp + b * 18;
                const float wd = (float)*(const h16 *)bq;
                int wlo[4], whi[4];
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    uint u; __builtin_memcpy(&u, bq + 2 + 4 * i, 4);
                    wlo[i] = iq4_lut16((int)(u & 0x0F0F0F0Fu));
                    whi[i] = iq4_lut16((int)((u >> 4) & 0x0F0F0F0Fu));
                }
                #pragma unroll
                for (uint t = 0; t < NT; t++) {
                    if (t >= c_rem) break;
                    const uint id = ids[t];
                    const signed char * xb = xq_all + (ulong)id * FF + (b << 5);
                    int isum = 0;
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        isum = __builtin_amdgcn_sdot4(wlo[i], *(const int *)(xb + 4 * i), isum, false);
                        isum = __builtin_amdgcn_sdot4(whi[i], *(const int *)(xb + 16 + 4 * i), isum, false);
                    }
                    acc[t] += wd * xd_all[(ulong)id * (FF / 32) + b] * (float)isum;
                }
            }
            for (uint t = 0; t < c_rem; t++) {
                const float y = simd_sum(acc[t]);
                if (lane == 0) {
                    A[a.out_off + (ulong)ids[t] * E + row] = wks[t] * y;
                }
            }
        }
    }
}

extern "C" __global__ void k_moe_down_verify_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    k_moe_down_verify_b_impl<4>(__b2, __b5);
}

extern "C" __global__ void k_moe_down_verify_b8(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    k_moe_down_verify_b_impl<8>(__b2, __b5);
}

// ------------------------------------------------------------------------------------------------
// expert down over T tokens: the single kernel's body, per token (its top-k sum runs in routing-slot
// order, so the token axis is the only thing that changes).
extern "C" __global__ void k_moe_down_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const uchar * PB = (const uchar *)__b1;
    float * A = (float *)__b2;
    float * CS = (float *)__b4;
    MoeBArgs & B = *(MoeBArgs *)__b5;
    const uint tok = blockIdx.y;
    if (tok >= B.ntok) return;
    const uint sg = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    k_moe_down_body(PB, A + tok * B.tstride, CS + mvb_seq(B.pad, tok) * B.cs_stride, B.a, sg, lane, nw);
}
