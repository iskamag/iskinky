// Prefill GEMMs for the ROCm port of erisinky.
//
// The Metal originals (prefill.metal k_gemm / k_moe_gemm) use simdgroup_matrix and Metal Performance
// Primitives tensor units; gfx1030 has no matrix cores, so these are plain-FMA equivalents with the
// same numerical contract (fp16 operands, fp32 accumulation, weights dequantized on the fly with the
// generated deq16), the same buffer-slot ABI and the same tile mapping:
//
//   k_gemm      one block per (64-row tile of a segment, 32-token tile), 128 threads
//   k_moe_gemm  one block per (64-row tile, entry of the expert tile list), 128 threads
//
// Each thread owns 8 rows x 2 tokens (16 fp32 accumulators). Per K step of 64 the block stages the
// dequantized weight tile and the fp16 input tile in shared memory, so every dequantized weight is
// reused across 32 tokens.
//
// The tiles are LDS-swizzled (see wat/xat below). A row of a tile is GBK = 64 halves = 128 B, i.e.
// exactly the width of the 32 banks, so the plain [row][k] layout put the 8 rows a warp reads for one
// K position (rows 8 apart in the weight tile, 2 apart in the input tile) on the same bank: an 8-way
// conflict on every weight load, which is what made these kernels run at ~0.7 TFLOP/s. Rotating the
// 8-half group inside each row by a per-row key spreads those reads over the banks and keeps the
// 16-byte alignment a v4h load needs.

#include "kernels.hip"

#define GBM 64
#define GBN 32
#define GBK 64

struct GemmStage {
    h16 sa[GBM * GBK];
    h16 sb[GBN * GBK];
    float sc[GBN * GBM];   // tile of the MoE GEMM, for the gate/up pairing of the SiTU epilogue
};

// shared-memory addressing of the two tiles: a row is GBK = 64 halves = 128 B = the full bank width,
// so a warp reading the same K position of 8 rows that are 8 apart (weights) or 2 apart (inputs) lands
// on one bank group 8 / 4 times. Rotating the 8-byte (4-half, one v4h) group inside each row by a
// per-row key spreads those reads over the banks, and a 4-half group keeps the 8-byte alignment a
// v4h access needs:
//  * weights: a warp's threads read rows 8 apart, so the key is the 8-row group index (distinct)
//  * inputs:  a warp's threads read rows 2 apart, so the key is the row index mod 8 (distinct too)
__device__ __forceinline__ h16 * wat(h16 * sa, uint row, uint k) {
    return sa + row * GBK + ((((k >> 2) ^ ((row >> 3) & 7)) & 15) << 2) + (k & 3);
}
__device__ __forceinline__ h16 * xat(h16 * sb, uint row, uint k) {
    return sb + row * GBK + ((((k >> 2) ^ (row & 7)) & 15) << 2) + (k & 3);
}

// 16 halves (four v4h groups) at logical column k of `row`, through a tile's swizzle
__device__ __forceinline__ void put16(h16 * tile, uint row, uint k, const h16 * v, bool weights) {
    for (int g = 0; g < 4; g++) {
        h16 * d = weights ? wat(tile, row, k + 4 * g) : xat(tile, row, k + 4 * g);
        *(v4h *) d = *(const v4h *) (v + 4 * g);
    }
}

// dequantize the 32 weights of `row` at columns {16*a, 16*a+32} of the current K step
__device__ __forceinline__ void stage_weights(h16 * sa, uint tid, const uchar * wrow, uint wtype, uint k0, uint K, bool valid) {
    const uint wr = tid / 2, wh = tid % 2;
    __attribute__((aligned(16))) h16 tmp[16];
    for (int half = 0; half < 2; half++) {
        const uint k = k0 + 16 * wh + 32 * half;
        if (valid && k + 16 <= K) deq16(wrow, wtype, k, tmp);
        else for (int i = 0; i < 16; i++) tmp[i] = (h16) 0;
        put16(sa, wr, k, tmp, true);
    }
}

// stage 16 fp16 values of every token row of the tile (tokens are one contiguous row of K floats,
// or two half-width rows when the segment splits its input: columns [0,Kx) and [Kx,K))
__device__ __forceinline__ void stage_inputs(h16 * sb, uint tid, const float * base, uint row_stride, uint koff,
                                             uint K, uint ntok, uint tok0, uint T) {
    const uint xt = tid / 4, xk = (tid % 4) * 16;
    const uint t = tok0 + xt;
    __attribute__((aligned(16))) h16 tmp[16];
    if (t < T) {
        const float * row = base + (ulong) t * row_stride + koff;
        for (int i = 0; i < 16; i++) {
            const uint k = koff + xk + i;
            tmp[i] = (h16) (k < K ? row[xk + i] : 0.0f);
        }
    } else {
        for (int i = 0; i < 16; i++) tmp[i] = (h16)0;
    }
    put16(sb, xt, xk, tmp, false);
}

// `live`: token columns of the tile that hold an assignment (the MoE tiles are cut at 32 but usually
// hold fewer, so the warps that own the empty columns would otherwise run the whole loop for nothing)
__device__ __forceinline__ void gemm_accum(const GemmStage & S, uint tid, uint live, v4f acc[2][8]) {
    const uint rg = tid % 8, tg = tid / 8;
    const uint r0 = rg * 8, t0 = tg * 2;
    if (t0 >= live) return;
    h16 * sa = (h16 *) S.sa, *sb = (h16 *) S.sb;
    const bool two = t0 + 1 < live;
    for (uint kk = 0; kk + 4 <= GBK; kk += 4) {
        const v4f x0 = mk_v4f(*(const v4h *) xat(sb, t0 + 0, kk));
        const v4f x1 = two ? mk_v4f(*(const v4h *) xat(sb, t0 + 1, kk)) : mk_v4f(0.0f);
        for (int r = 0; r < 8; r++) {
            const v4f wv = mk_v4f(*(const v4h *) wat(sa, r0 + r, kk));
            acc[0][r] = fma(wv, x0, acc[0][r]);
            acc[1][r] = fma(wv, x1, acc[1][r]);
        }
    }
}

__device__ __forceinline__ float hsum(v4f v) { return v.x + v.y + v.z + v.w; }

// ------------------------------------------------------------------------------------ k_gemm
extern "C" __global__ void k_gemm(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const uchar * W = (const uchar *) __b0;
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    const GemmArgs & args = *(const GemmArgs *) __b5;
    __shared__ GemmStage S;

    uint si = 0;
    while (si + 1 < args.nseg && blockIdx.x >= args.seg[si + 1].tile_start) si++;
    const GSeg & G = args.seg[si];
    const uint tid = threadIdx.x;
    const uint r0 = (blockIdx.x - G.tile_start) * GBM, t0 = blockIdx.y * GBN;
    const uint T = args.T, K = G.K;
    const uchar * wb = (G.wsrc ? PB : W) + (ulong(G.w_hi) << 32 | G.w_lo);
    const uint Kx = G.in2 ? K / 2 : K;
    const float * xin = A + G.in_off;
    const float * xin2 = A + G.in2;
    const uint live = T - t0 < GBN ? T - t0 : GBN;

    v4f acc[2][8];
    for (int t = 0; t < 2; t++) for (int r = 0; r < 8; r++) acc[t][r] = mk_v4f(0.0f);

    for (uint k0 = 0; k0 < K; k0 += GBK) {
        const uint wr = tid / 2;
        const bool wvalid = (r0 + wr) < G.nrows;
        const uchar * wrow = wb + (ulong) (wvalid ? r0 + wr : G.nrows - 1) * G.row_bytes;
        stage_weights(S.sa, tid, wrow, G.wtype, k0, K, wvalid);
        const bool second = G.in2 && k0 >= Kx;
        stage_inputs(S.sb, tid, second ? xin2 : xin, Kx, second ? k0 - Kx : k0, Kx, GBN, t0, T);
        __syncthreads();
        gemm_accum(S, tid, live, acc);
        __syncthreads();
    }
    const uint rg = tid % 8, tg = tid / 8;
    for (int t = 0; t < 2; t++) {
        for (int r = 0; r < 8; r++) {
            const uint tok = t0 + tg * 2 + t, row = r0 + rg * 8 + r;
            if (tok < T && row < G.nrows) A[G.out_off + (ulong) tok * G.ldo + row] = hsum(acc[t][r]);
        }
    }
}

// -------------------------------------------------------------------------------- k_moe_gemm
extern "C" __global__ void k_moe_gemm(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const uchar * W = (const uchar *) __b0;
    float * A = (float *) __b2;
    const MoeGemmArgs & a = *(const MoeGemmArgs *) __b5;
    __shared__ GemmStage S;

    const uint ntiles = as_type<uint>(A[a.ntiles_off]);
    if (blockIdx.y >= ntiles) return;
    const uint * tl = (const uint *) (A + a.tiles_off) + blockIdx.y * 4;
    const uint e = tl[0], as0 = tl[1], cnt = tl[2];
    const uint * perm = (const uint *) (A + a.perm_off);
    const uint tid = threadIdx.x;
    const uint i0 = blockIdx.x;
    const uchar * ebase = (const uchar *) (ulong(a.w_hi) << 32 | a.w_lo) + (ulong) e * a.expert_bytes;

    // row of this thread's 8-row group (situ: 32 gate rows + the matching 32 up rows)
    const uint wr = tid / 2;
    const uint row = a.situ ? (wr < 32 ? i0 * 32 + wr : FF + i0 * 32 + (wr - 32)) : i0 * GBM + wr;

    v4f acc[2][8];
    for (int t = 0; t < 2; t++) for (int r = 0; r < 8; r++) acc[t][r] = mk_v4f(0.0f);

    for (uint k0 = 0; k0 < a.K; k0 += GBK) {
        stage_weights(S.sa, tid, ebase + (ulong) row * a.row_bytes, a.wtype, k0, a.K, true);
        // input rows are gathered assignments: token t of the tile is assignment as0+t
        const uint xt = tid / 4, xk = (tid % 4) * 16;
        {
            __attribute__((aligned(16))) h16 tmp[16];
            const uint t = xt;
            if (t < cnt) {
                const uint arow = as0 + t;
                const uint xsrc = a.gather ? perm[arow] : arow;
                const float * xrow = A + a.x_off + (ulong) xsrc * a.K + k0;
                for (int i = 0; i < 16; i++) tmp[i] = (h16)(k0 + xk + i < a.K ? xrow[xk + i] : 0.0f);
            } else {
                for (int i = 0; i < 16; i++) tmp[i] = (h16)0;
            }
            put16(S.sb, xt, xk, tmp, false);
        }
        __syncthreads();
        gemm_accum(S, tid, cnt, acc);
        __syncthreads();
    }

    const uint rg = tid % 8, tg = tid / 8;
    if (a.situ) {
        // a thread's 8 rows are either 8 gate rows or 8 up rows (the tile holds 32 gate + 32 up rows),
        // so pair them through the shared tile exactly like the Metal kernel's `sc`
        float * sc = S.sc;
        for (int t = 0; t < 2; t++) {
            const uint asg = tg * 2 + t;
            if (asg >= GBN) continue;
            for (int r = 0; r < 8; r++) sc[asg * GBM + rg * 8 + r] = hsum(acc[t][r]);
        }
        __syncthreads();
        for (uint i = tid; i < GBN * 32; i += 128) {
            const uint t = i / 32, col = i % 32;
            if (t < cnt) {
                const float gt = sc[t * GBM + col], up = sc[t * GBM + 32 + col];
                const float act = a.beta * tanh(gt / a.beta) * sigm(gt) * (a.lbeta > 0 ? a.lbeta * tanh(up / a.lbeta) : up);
                A[a.out_off + (ulong) (as0 + t) * a.ldo + i0 * 32 + col] = act;
            }
        }
    } else {
        for (int t = 0; t < 2; t++) {
            for (int r = 0; r < 8; r++) {
                const uint asg = tg * 2 + t;
                const uint col = i0 * GBM + rg * 8 + r;
                if (asg < cnt) A[a.out_off + (ulong) (as0 + asg) * a.ldo + col] = hsum(acc[t][r]);
            }
        }
    }
}
