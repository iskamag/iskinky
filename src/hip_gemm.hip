// Prefill GEMMs for iskinky (ROCm/HIP).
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
        if (valid && k + 16 <= K) deq16_any(wrow, wtype, k, tmp);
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

// ================================================================================================
// fp16 tile consumer, scheduled the way hip/prefillbench measured it (pb_gemm.hip variant (a): 5.5
// TMAC/s at M=32, 7.3 at M=64, 11.7 at M=256, compute-bound). The arithmetic and the numbers are the
// same as the two kernels above -- deq16 still produces the fp16 weight tile, the activation tile is
// still converted from the arena -- but the consumer is replaced:
//
//  * lane (nq = lane % 4, mq = lane / 4) owns NP = 4 output rows x PM token columns, so the whole k
//    reduction is inside the lane: no shuffles, no cross-lane reduce;
//  * block = 4 waves = 128 threads = PNROW = 64 rows x MW = 8*PM token columns;
//  * weights and activations are staged in LDS as [kstep][row] 16-byte units, so one kstep (8 k) is
//    one ds_read_b128 per operand; a lane's weight reads are a broadcast within the wave (its rows are
//    4 apart) and its activation reads are 8 consecutive 16-byte units: no bank conflicts either way;
//  * the K loop is unrolled over a whole PKC = 128-half tile, so the block pays one barrier per staged
//    tile instead of one per 32-k step. The fp16 pairs go through fdot2 (v_dot2_f32_f16: 2 MAC per
//    instruction, fp32 accumulate) instead of 4 v_fma_f32 after an fp16 -> fp32 convert. Per 8-k step
//    per lane: 4 + PM LDS reads and 16*PM fdot2 for 32*PM MAC = 1.86 MAC/instr at PM=4, against 1.0
//    for the FMA form.
//
// Same numerics as before up to fp32 reassociation (fdot2 adds each product pair into one fp32
// accumulator where the FMA form kept four per output and summed them at the end).
#define PNROW 128          // rows per block (= 4 waves x 4 lanes x 8 rows)
#define PNP   8            // rows per lane
#define PNQ   4
#define PMQ   8
#define PNCOL 32           // token columns per block (4 per lane)
#define PKC   64           // halves of K staged per tile: 128 rows x 64 halves = 16 KB
#define PKCS  (PKC / 8)
#define PT    128

struct PfStage {
    int4 w[PNROW * PKCS];      // [kstep][block row], 8 halves each
    int4 a[PNCOL * PKCS];      // [kstep][token column]
    float sc[64 * PNCOL];      // gate half of the SiTU tile
};
// the same two tiles without the SiTU scratch: a dense block never pairs a gate row with an up row,
// and 8 KB of dead shared memory is the difference between two and three blocks on a CU
struct PfStageD {
    int4 w[PNROW * PKCS];
    int4 a[PNCOL * PKCS];
};

__device__ __forceinline__ float fdot2(v2h a, v2h b, float c) { return __builtin_amdgcn_fdot2(a, b, c, false); }

// block row R -> weight row of the expert: the SiTU tile holds `split` gate rows and, `gap` rows further
// down the expert's weight block, the `split` up rows that pair with them
__device__ __forceinline__ uint prow(uint R, uint row0, uint split, uint gap) {
    return R < split ? row0 + R : row0 + R + gap;
}

// dequantise the PKC-half weight tile of the block's PNROW rows: 16 consecutive k of one row land in
// the two 16-byte LDS units of that kstep pair
__device__ __forceinline__ void pstage_w(int4 * sw, uint tid, const uchar * wb, uint row0, uint nrows,
                                         uint row_bytes, uint wtype, uint split, uint gap, uint k0, uint K) {
    constexpr int C = PKC / 16;
    for (int t = tid; t < PNROW * C; t += PT) {
        const uint R = (uint) t / C, kk = (uint) (t % C) * 16;
        const uint r = prow(R, row0, split, gap);
        const bool ok = r < nrows && k0 + kk + 16 <= K;
        const uchar * wrow = wb + (ulong) (ok ? r : nrows - 1) * row_bytes;
        __attribute__((aligned(16))) h16 tmp[16];
        if (ok) deq16_any(wrow, wtype, k0 + kk, tmp);
        else for (int i = 0; i < 16; i++) tmp[i] = (h16) 0;
        const uint ks = kk / 8;
        *(int4 *) &sw[(ks + 0) * PNROW + R] = *(const int4 *) tmp;
        *(int4 *) &sw[(ks + 1) * PNROW + R] = *(const int4 *) (tmp + 8);
    }
}

// stage the tile's token columns: column `col` is row `as0 + col` of `base`, or `perm[as0 + col]` when
// the rows are gathered assignments; columns past `live` stay zero
__device__ __forceinline__ void pstage_x(int4 * sa, uint tid, const float * base, uint stride, uint koff,
                                         uint kx, uint live, const uint * perm, uint as0) {
    constexpr int C = PKC / 16;
    const int4 zero = make_int4(0, 0, 0, 0);
    for (int t = tid; t < PNCOL * C; t += PT) {
        const uint col = (uint) t / C, kk = (uint) (t % C) * 16;
        const uint ks = kk / 8;
        if (col < live && koff + kk + 16 <= kx) {
            const uint src = perm ? perm[as0 + col] : as0 + col;
            const float4 * r4 = (const float4 *) (base + (ulong) src * stride + koff + kk);
            const float4 v0 = r4[0], v1 = r4[1], v2 = r4[2], v3 = r4[3];
            __attribute__((aligned(16))) h16 tmp[16] = {
                (h16)v0.x, (h16)v0.y, (h16)v0.z, (h16)v0.w,
                (h16)v1.x, (h16)v1.y, (h16)v1.z, (h16)v1.w,
                (h16)v2.x, (h16)v2.y, (h16)v2.z, (h16)v2.w,
                (h16)v3.x, (h16)v3.y, (h16)v3.z, (h16)v3.w
            };
            *(int4 *) &sa[(ks + 0) * PNCOL + col] = *(const int4 *) tmp;
            *(int4 *) &sa[(ks + 1) * PNCOL + col] = *(const int4 *) (tmp + 8);
        } else if (col < live) {
            const uint src = perm ? perm[as0 + col] : as0 + col;
            const float * row = base + (ulong) src * stride + koff;
            __attribute__((aligned(16))) h16 tmp[16];
            for (int i = 0; i < 16; i++) tmp[i] = (h16) (koff + kk + i < kx ? row[kk + i] : 0.0f);
            *(int4 *) &sa[(ks + 0) * PNCOL + col] = *(const int4 *) tmp;
            *(int4 *) &sa[(ks + 1) * PNCOL + col] = *(const int4 *) (tmp + 8);
        } else {
            *(int4 *) &sa[(ks + 0) * PNCOL + col] = zero;
            *(int4 *) &sa[(ks + 1) * PNCOL + col] = zero;
        }
    }
}


// stage the tile's token columns from a staged fp16 slab (one 16-byte copy per kstep pair, no convert)
__device__ __forceinline__ void pstage_xh(int4 * sa, uint tid, const h16 * xh, uint K, uint k0, uint live,
                                          const uint * perm, uint as0) {
    constexpr int C = PKC / 16;
    const int4 zero = make_int4(0, 0, 0, 0);
    for (int t = tid; t < PNCOL * C; t += PT) {
        const uint col = (uint) t / C, kk = (uint) (t % C) * 16;
        const uint ks = kk / 8;
        if (col < live) {
            const uint src = perm ? perm[as0 + col] : as0 + col;
            const h16 * p = xh + (ulong) src * K + k0 + kk;
            *(int4 *) &sa[(ks + 0) * PNCOL + col] = *(const int4 *) (p + 0);
            *(int4 *) &sa[(ks + 1) * PNCOL + col] = *(const int4 *) (p + 8);
        } else {
            *(int4 *) &sa[(ks + 0) * PNCOL + col] = zero;
            *(int4 *) &sa[(ks + 1) * PNCOL + col] = zero;
        }
    }
}

// the unrolled K loop over the staged tile: PNP rows x 4 columns per lane, every reduction in-lane
__device__ __forceinline__ void pgemm_tile(const int4 * w0, const int4 * a0, uint nloc0, uint mloc0, float acc[PNP][4]) {
    const int4 * wp = w0 + nloc0;
    const int4 * ap = a0 + mloc0;
    #pragma unroll
    for (int ks = 0; ks < PKCS; ks++) {
        int4 wv[PNP], av[4];
        #pragma unroll
        for (int i = 0; i < PNP; i++) wv[i] = wp[ks * PNROW + PNQ * i];
        #pragma unroll
        for (int j = 0; j < 4; j++) av[j] = ap[ks * PNCOL + PMQ * j];
        #pragma unroll
        for (int i = 0; i < PNP; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                acc[i][j] = fdot2(*(const v2h *) &wv[i].x, *(const v2h *) &av[j].x, acc[i][j]);
                acc[i][j] = fdot2(*(const v2h *) &wv[i].y, *(const v2h *) &av[j].y, acc[i][j]);
                acc[i][j] = fdot2(*(const v2h *) &wv[i].z, *(const v2h *) &av[j].z, acc[i][j]);
                acc[i][j] = fdot2(*(const v2h *) &wv[i].w, *(const v2h *) &av[j].w, acc[i][j]);
            }
    }
}

// ------------------------------------------------------------------------------------ k_gemm_p
// Same ABI and segment list as k_gemm; 128 rows x 32 tokens per block now, so each token's activation
// tile is read by half as many blocks.
extern "C" __global__ void __launch_bounds__(PT) k_gemm_p(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const uchar * W = (const uchar *) __b0;
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    const GemmArgs & args = *(const GemmArgs *) __b5;
    __shared__ PfStageD S;

    uint si = 0;
    while (si + 1 < args.nseg && blockIdx.x >= args.seg[si + 1].tile_start) si++;
    const GSeg & G = args.seg[si];
    const uint tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const uint nq = lane % PNQ, mq = lane / PNQ;
    const uint nloc0 = wave * (PNQ * PNP) + nq, mloc0 = mq;
    const uint row0 = (blockIdx.x - G.tile_start) * PNROW, tok0 = blockIdx.y * PNCOL;
    const uint T = args.T, K = G.K;
    const uchar * wb = (G.wsrc ? PB : W) + (ulong(G.w_hi) << 32 | G.w_lo);
    const uint Kx = G.in2 ? K / 2 : K;
    const float * xin = A + G.in_off, * xin2 = G.in2 ? A + G.in2 : nullptr;
    // pad0 is the staged slab's offset in halves plus one; 0 (the default) means nothing was staged
    const h16 * XH = args.pad0 ? (const h16 *) __b3 + (args.pad0 - 1) : nullptr;
    const uint live = (T > tok0 && T - tok0 < PNCOL) ? T - tok0 : PNCOL;

    float acc[PNP][4];
    #pragma unroll
    for (int i = 0; i < PNP; i++) for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;

    for (uint k0 = 0; k0 < K; k0 += PKC) {
        pstage_w(S.w, tid, wb, row0, G.nrows, G.row_bytes, G.wtype, PNROW, 0, k0, K);
        if (XH) pstage_xh(S.a, tid, XH, K, k0, live, nullptr, tok0);
        else {
            const bool second = xin2 && k0 >= Kx;
            pstage_x(S.a, tid, second ? xin2 : xin, Kx, second ? k0 - Kx : k0, Kx, live, nullptr, tok0);
        }
        __syncthreads();
        if (mloc0 < live) pgemm_tile(S.w, S.a, nloc0, mloc0, acc);
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < PNP; i++) {
        const uint r = row0 + nloc0 + PNQ * i;
        if (r >= G.nrows) continue;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint tok = tok0 + mloc0 + PMQ * j;
            if (tok < T) A[G.out_off + (ulong) tok * G.ldo + r] = acc[i][j];
        }
    }
}

// -------------------------------------------------------------------------------- k_moe_gemm_p
// Same ABI and tile list as k_moe_gemm: 128 rows x up to 32 assignments per block (the SiTU tile is 64
// gate rows and the 64 up rows that pair with them, so grid.x is FF/64).
extern "C" __global__ void __launch_bounds__(PT) k_moe_gemm_p(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const uchar * W = (const uchar *) __b0;
    float * A = (float *) __b2;
    const MoeGemmArgs & a = *(const MoeGemmArgs *) __b5;
    __shared__ PfStage S;

    const uint ntiles = as_type<uint>(A[a.ntiles_off]);
    if (blockIdx.y >= ntiles) return;
    const uint * tl = (const uint *) (A + a.tiles_off) + blockIdx.y * 4;
    const uint e = tl[0], as0 = tl[1], cnt = tl[2];
    const uint * perm = a.gather ? (const uint *) (A + a.perm_off) : nullptr;
    // pad is the staged slab's offset in halves plus one; 0 (the default) means nothing was staged
    const h16 * XH = a.pad ? (const h16 *) __b3 + (a.pad - 1) : nullptr;
    const uint tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const uint nq = lane % PNQ, mq = lane / PNQ;
    const uint nloc0 = wave * (PNQ * PNP) + nq, mloc0 = mq;
    const uint i0 = blockIdx.x;
    const uchar * ebase = (const uchar *) (ulong(a.w_hi) << 32 | a.w_lo) + (ulong) e * a.expert_bytes;
    const uint half = PNROW / 2;                          // 64 gate rows + 64 up rows when situ
    const uint row0 = a.situ ? i0 * half : i0 * PNROW;
    const uint split = a.situ ? half : PNROW, gap = a.situ ? FF - half : 0;
    const uint live = cnt < PNCOL ? cnt : PNCOL;

    float acc[PNP][4];
    #pragma unroll
    for (int i = 0; i < PNP; i++) for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;

    for (uint k0 = 0; k0 < a.K; k0 += PKC) {
        pstage_w(S.w, tid, ebase, row0, a.nrows, a.row_bytes, a.wtype, split, gap, k0, a.K);
        if (XH) pstage_xh(S.a, tid, XH, a.K, k0, live, perm, as0);
        else pstage_x(S.a, tid, A + a.x_off, a.K, k0, a.K, live, perm, as0);
        __syncthreads();
        if (mloc0 < live) pgemm_tile(S.w, S.a, nloc0, mloc0, acc);
        __syncthreads();
    }

    if (a.situ) {
        // gate rows (block rows < half) hand their tile to the up rows through S.sc
        #pragma unroll
        for (int i = 0; i < PNP; i++) {
            const uint R = nloc0 + PNQ * i;
            if (R >= half) continue;
            #pragma unroll
            for (int j = 0; j < 4; j++) S.sc[R * PNCOL + mloc0 + PMQ * j] = acc[i][j];
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < PNP; i++) {
            const uint R = nloc0 + PNQ * i;
            if (R < half) continue;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const uint m = mloc0 + PMQ * j;
                if (m >= cnt) continue;
                const float gt = S.sc[(R - half) * PNCOL + m], up = acc[i][j];
                const float act = a.beta * tanh(gt / a.beta) * sigm(gt) * (a.lbeta > 0 ? a.lbeta * tanh(up / a.lbeta) : up);
                A[a.out_off + (ulong) (as0 + m) * a.ldo + i0 * half + (R - half)] = act;
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < PNP; i++) {
            const uint col = row0 + nloc0 + PNQ * i;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const uint m = mloc0 + PMQ * j;
                if (m < cnt) A[a.out_off + (ulong) (as0 + m) * a.ldo + col] = acc[i][j];
            }
        }
    }
}

// ------------------------------------------------------------------------------------ k_moe_down_p
// The expert down GEMM, scheduled on its own instead of sharing k_moe_gemm_p's tile. Same ABI, tile
// list and arithmetic (deq16's fp16 weights, fdot2, the same k order, so the results are bit-identical
// to k_moe_gemm_p with situ = 0); what changes is the stage:
//
//  * no SiTU scratch tile. The 8 KB `sc` tile of the shared stage exists to pair a block's gate rows
//    with its up rows, which a down block never does -- it was a third of the stage for nothing.
//  * 256 rows (8 waves, 256 threads) instead of 128, and KC = 48 halves per barrier instead of 64:
//    256 x 48 halves of weights (24 KB) + 32 x 48 halves of activations (3 KB) = 27 KB, so two blocks
//    stay resident per CU (16 waves) and each block pays 24 barriers over K = 1152 instead of 18 over
//    a stage that only allows one and a half blocks.
//
// Down is the one expert GEMM whose K (1152) is short enough that the per-tile prologue and the
// barrier matter: 3.63 ms per layer execution against 5.43 for the 128-row shared tile, on the real
// routing (chunk 1024, 892-token prompt, 284 tiles).
#define DNROW 256
#define DNKCS 6                                   /* KC = 48 halves per staged tile */
#define DNPT  256

struct DnStage {
    int4 w[DNROW * DNKCS];
    int4 a[PNCOL * DNKCS];
};

// the DNROW x 48 weight tile: 16 consecutive k of a row fill the two 16-byte units of a kstep pair
__device__ __forceinline__ void dnstage_w(DnStage & S, uint tid, const uchar * wb, uint row0, uint nrows,
                                          uint row_bytes, uint wtype, uint k0, uint K) {
    constexpr int C = DNKCS / 2;                  /* 16-k chunks per tile */
    for (int t = tid; t < DNROW * C; t += DNPT) {
        const uint R = (uint) t / C, kk = (uint) (t % C) * 16;
        const uint r = row0 + R;
        const bool ok = r < nrows && k0 + kk + 16 <= K;
        const uchar * wrow = wb + (ulong) (ok ? r : nrows - 1) * row_bytes;
        __attribute__((aligned(16))) h16 tmp[16];
        if (ok) deq16_any(wrow, wtype, k0 + kk, tmp);
        else for (int i = 0; i < 16; i++) tmp[i] = (h16) 0;
        const uint ks = kk / 8;
        *(int4 *) &S.w[(ks + 0) * DNROW + R] = *(const int4 *) tmp;
        *(int4 *) &S.w[(ks + 1) * DNROW + R] = *(const int4 *) (tmp + 8);
    }
}

// the tile's token columns from the staged fp16 slab (column = assignment, gathered through `perm`)
__device__ __forceinline__ void dnstage_xh(DnStage & S, uint tid, const h16 * xh, uint K, uint k0, uint live,
                                           const uint * perm, uint as0) {
    constexpr int C = DNKCS / 2;
    const int4 zero = make_int4(0, 0, 0, 0);
    for (int t = tid; t < PNCOL * C; t += DNPT) {
        const uint col = (uint) t / C, kk = (uint) (t % C) * 16;
        const uint ks = kk / 8;
        if (col < live) {
            const uint src = perm ? perm[as0 + col] : as0 + col;
            const h16 * p = xh + (ulong) src * K + k0 + kk;
            *(int4 *) &S.a[(ks + 0) * PNCOL + col] = *(const int4 *) (p + 0);
            *(int4 *) &S.a[(ks + 1) * PNCOL + col] = *(const int4 *) (p + 8);
        } else {
            *(int4 *) &S.a[(ks + 0) * PNCOL + col] = zero;
            *(int4 *) &S.a[(ks + 1) * PNCOL + col] = zero;
        }
    }
}

// PNP rows x NCOL columns per lane, every reduction in-lane, one LDS read per operand per kstep.
// NCOL is the number of the lane's PMQ-strided column groups that hold a live assignment: v_perm has to
// run on the whole 32-column tile (the staged columns past `live` are zeros), and a lane whose columns
// are dead would still burn the same fdot2s. The behaviour is uniform per warp (live, not the lane,
// decides NCOL), so the branch costs one predicate.
template <int NCOL>
__device__ __forceinline__ void dngemm_tile(const DnStage & S, uint nloc0, uint mloc0, float acc[PNP][4]) {
    const int4 * wp = S.w + nloc0;
    const int4 * ap = S.a + mloc0;
    #pragma unroll
    for (int ks = 0; ks < DNKCS; ks++) {
        int4 wv[PNP], av[NCOL];
        #pragma unroll
        for (int i = 0; i < PNP; i++) wv[i] = wp[ks * DNROW + PNQ * i];
        #pragma unroll
        for (int j = 0; j < NCOL; j++) av[j] = ap[ks * PNCOL + PMQ * j];
        #pragma unroll
        for (int i = 0; i < PNP; i++)
            #pragma unroll
            for (int j = 0; j < NCOL; j++) {
                acc[i][j] = fdot2(*(const v2h *) &wv[i].x, *(const v2h *) &av[j].x, acc[i][j]);
                acc[i][j] = fdot2(*(const v2h *) &wv[i].y, *(const v2h *) &av[j].y, acc[i][j]);
                acc[i][j] = fdot2(*(const v2h *) &wv[i].z, *(const v2h *) &av[j].z, acc[i][j]);
                acc[i][j] = fdot2(*(const v2h *) &wv[i].w, *(const v2h *) &av[j].w, acc[i][j]);
            }
    }
}

// number of the lane's column groups (columns mloc0 + PMQ*j) that hold a live assignment
__device__ __forceinline__ uint dngroups(uint live) { return (live + PMQ - 1) / PMQ > 4 ? 4 : (live + PMQ - 1) / PMQ; }

extern "C" __global__ void __launch_bounds__(DNPT) k_moe_down_p(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    float * A = (float *) __b2;
    const MoeGemmArgs & a = *(const MoeGemmArgs *) __b5;
    __shared__ DnStage S;

    const uint ntiles = as_type<uint>(A[a.ntiles_off]);
    if (blockIdx.y >= ntiles) return;
    const uint * tl = (const uint *) (A + a.tiles_off) + blockIdx.y * 4;
    const uint e = tl[0], as0 = tl[1], cnt = tl[2];
    const uint * perm = a.gather ? (const uint *) (A + a.perm_off) : nullptr;
    // pad is the staged slab's offset in halves plus one; 0 (the default) means nothing was staged
    const h16 * XH = a.pad ? (const h16 *) __b3 + (a.pad - 1) : nullptr;
    const uint tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const uint nq = lane % PNQ, mq = lane / PNQ;
    const uint nloc0 = wave * (PNQ * PNP) + nq, mloc0 = mq;
    const uint row0 = blockIdx.x * DNROW;
    const uchar * ebase = (const uchar *) (ulong(a.w_hi) << 32 | a.w_lo) + (ulong) e * a.expert_bytes;
    const uint live = cnt < PNCOL ? cnt : PNCOL;

    float acc[PNP][4];
    #pragma unroll
    for (int i = 0; i < PNP; i++) for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;

    for (uint k0 = 0; k0 < a.K; k0 += DNKCS * 8) {
        dnstage_w(S, tid, ebase, row0, a.nrows, a.row_bytes, a.wtype, k0, a.K);
        // the staging slab is always written for this GEMM (K = FF is a multiple of 64); the arena path
        // is the same fallback k_moe_gemm_p takes when the scratch allocation failed
        if (XH) dnstage_xh(S, tid, XH, a.K, k0, live, perm, as0);
        else pstage_x(S.a, tid, A + a.x_off, a.K, k0, a.K, live, perm, as0);
        __syncthreads();
        if (mloc0 < live) {
            const uint g = dngroups(live);
            if (g >= 4) dngemm_tile<4>(S, nloc0, mloc0, acc);
            else if (g == 3) dngemm_tile<3>(S, nloc0, mloc0, acc);
            else if (g == 2) dngemm_tile<2>(S, nloc0, mloc0, acc);
            else dngemm_tile<1>(S, nloc0, mloc0, acc);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < PNP; i++) {
        const uint col = row0 + nloc0 + PNQ * i;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint m = mloc0 + PMQ * j;
            if (m < cnt) A[a.out_off + (ulong) (as0 + m) * a.ldo + col] = acc[i][j];
        }
    }
}

// ================================================================================================
// int8 weight x int8 activation prefill GEMM (V_DOT4_I32_I8), the fused counterpart of k_gemm /
// k_moe_gemm.  Same tile geometry, same thread mapping, same output contract as the fp16 kernels
// above, so a segment list can be split between them and the fallback stays bit-identical:
//
//   k_gemm_q      one block per (64-row tile of a segment, 32-token tile), 128 threads
//   k_moe_gemm_q  one block per (64-row tile, entry of the expert tile list), 128 threads
//
// A thread keeps 8 rows x 2 tokens, but the k loop now runs `sdot4`: 8 rows x 2 tokens x 8 dwords =
// 128 dot instructions per 32-k block for 512 MACs (4 MAC/instr; the fp16 kernel needs ~2.2
// instructions per MAC because it converts every half to fp32 first).  Weights are expanded to int8
// once per tile through the 16-entry IQ4 codebook (2 v_perm + a byte blend per 4 nibbles) and the
// per-32-block scale is applied to the int32 block sum, so no fp16 weight ever materialises:
// measured 10.9 TMAC/s at K/N = 2304/2304 M=256 on this card (hip/prefillbench, variant c) against
// ~0.3 TMAC/s for the fp16 FMA path.
//
// Weights and activations are int8 in LDS, 64-byte rows, swizzled in 8-byte groups (the width of one
// uint2 read): a warp's 8 weight rows are 8 rows apart (512 B) and would all land on the same bank,
// so the group index is XORed with the row group; the activation tile's rows are 2 apart, so its key
// is the row.  Both make a wave's read 8 distinct 8-byte groups = no conflict.
#define GBK8 64
#define QNB  2                                  /* 32-k blocks per GBK8 step */

// mirrors QSeg / QGemmArgs / QMoeArgs in engine.rs
struct QSeg { uint w_lo, w_hi, row_bytes, wtype, nrows, k, tile_start, q_in, s_in, out_off, ldo, wsrc; };
struct QGemmArgs { uint nseg, t, pad[2]; QSeg seg[10]; };
struct QMoeArgs {
    uint w_lo, w_hi, expert_bytes, row_bytes, wtype, nrows, k, q_off, s_off,
         gather, perm_off, tiles_off, ntiles_off, out_off, ldo, situ, pad;
    float beta, lbeta; float pad2[2];
};

struct QStage {
    signed char sa[GBM * GBK8];                 /* int8 weights, 64 rows x 64 k */
    signed char sb[GBN * GBK8];                 /* int8 activations, 32 tokens x 64 k */
    float sad[GBM * QNB];                       /* weight block scales */
    float sxd[GBN * QNB];                       /* activation block scales */
    float sc[GBN * GBM];                        /* tile of the MoE GEMM (gate/up pairing) */
};

__device__ __forceinline__ uint qwoff(uint row, uint k) {
    return row * GBK8 + ((((k >> 3) ^ ((row >> 3) & 7)) & 7) << 3) + (k & 7);
}
__device__ __forceinline__ uint qxoff(uint row, uint k) {
    return row * GBK8 + ((((k >> 3) ^ (row & 7)) & 7) << 3) + (k & 7);
}

// one 32-value block of a quantized row -> 32 int8 values (scale factored out) and its scale.
// The scale of IQ4_XS is d * (ls - 32), exactly as deq16_iq4xs computes it.
__device__ __forceinline__ float dq8_block(const uchar * row, uint wtype, uint k0, signed char * o) {
    if (wtype == 20) {                                        // IQ4_NL: 18 B / 32 values
        const uchar * b = row + (k0 / 32) * 18;
        const uchar * qs = b + 2;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            uint u; __builtin_memcpy(&u, qs + 4 * i, 4);
            int lo = iq4_lut16((int)(u & 0x0F0F0F0Fu));
            int hi = iq4_lut16((int)((u >> 4) & 0x0F0F0F0Fu));
            __builtin_memcpy(o + 4 * i, &lo, 4);
            __builtin_memcpy(o + 16 + 4 * i, &hi, 4);
        }
        return (float) *(const h16 *) b;
    }
    if (wtype == 23) {                                        // IQ4_XS: 136 B / 256, 8 x 32
        const uchar * b = row + (k0 / 256) * 136;
        const uint ib = (k0 % 256) / 32;
        const uint sl = (uint) b[4 + (ib >> 1)];
        const uint sh = *(const ushort *) (b + 2);
        const int ls = (int) (((sl >> (4 * (ib & 1))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4));
        const uchar * qs = b + 8 + 16 * ib;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            uint u; __builtin_memcpy(&u, qs + 4 * i, 4);
            int lo = iq4_lut16((int)(u & 0x0F0F0F0Fu));
            int hi = iq4_lut16((int)((u >> 4) & 0x0F0F0F0Fu));
            __builtin_memcpy(o + 4 * i, &lo, 4);
            __builtin_memcpy(o + 16 + 4 * i, &hi, 4);
        }
        return (float) *(const h16 *) b * (float) (ls - 32);
    }
    if (wtype == 8) {                                         // Q8_0: 34 B / 32 values
        const uchar * b = row + (k0 / 32) * 34;
        __builtin_memcpy(o, b + 2, 32);
        return (float) *(const h16 *) b;
    }
    for (int i = 0; i < 32; i++) o[i] = 0;                    // unsupported type: caller falls back
    return 0.0f;
}

// Register-direct variant of dq8_block: decodes one 32-value block straight into two int4 registers
// (o0 = values 0..15, o1 = values 16..31) with zero stack arrays and guaranteed SCR=0.
__device__ __forceinline__ float dq8_block_i4(const uchar * row, uint wtype, uint k0, int4 & o0, int4 & o1) {
    if (wtype == 20) {
        const uchar * b = row + (k0 / 32) * 18;
        const uchar * qs = b + 2;
        uint u0, u1, u2, u3;
        __builtin_memcpy(&u0, qs +  0, 4); __builtin_memcpy(&u1, qs +  4, 4);
        __builtin_memcpy(&u2, qs +  8, 4); __builtin_memcpy(&u3, qs + 12, 4);
        o0 = make_int4(iq4_lut16((int)(u0 & 0x0F0F0F0Fu)), iq4_lut16((int)(u1 & 0x0F0F0F0Fu)),
                       iq4_lut16((int)(u2 & 0x0F0F0F0Fu)), iq4_lut16((int)(u3 & 0x0F0F0F0Fu)));
        o1 = make_int4(iq4_lut16((int)((u0 >> 4) & 0x0F0F0F0Fu)), iq4_lut16((int)((u1 >> 4) & 0x0F0F0F0Fu)),
                       iq4_lut16((int)((u2 >> 4) & 0x0F0F0F0Fu)), iq4_lut16((int)((u3 >> 4) & 0x0F0F0F0Fu)));
        return (float) *(const h16 *) b;
    }
    if (wtype == 23) {
        const uchar * b = row + (k0 / 256) * 136;
        const uint ib = (k0 % 256) / 32;
        const uint sl = (uint) b[4 + (ib >> 1)];
        const uint sh = *(const ushort *) (b + 2);
        const int ls = (int) (((sl >> (4 * (ib & 1))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4));
        const uchar * qs = b + 8 + 16 * ib;
        uint u0, u1, u2, u3;
        __builtin_memcpy(&u0, qs +  0, 4); __builtin_memcpy(&u1, qs +  4, 4);
        __builtin_memcpy(&u2, qs +  8, 4); __builtin_memcpy(&u3, qs + 12, 4);
        o0 = make_int4(iq4_lut16((int)(u0 & 0x0F0F0F0Fu)), iq4_lut16((int)(u1 & 0x0F0F0F0Fu)),
                       iq4_lut16((int)(u2 & 0x0F0F0F0Fu)), iq4_lut16((int)(u3 & 0x0F0F0F0Fu)));
        o1 = make_int4(iq4_lut16((int)((u0 >> 4) & 0x0F0F0F0Fu)), iq4_lut16((int)((u1 >> 4) & 0x0F0F0F0Fu)),
                       iq4_lut16((int)((u2 >> 4) & 0x0F0F0F0Fu)), iq4_lut16((int)((u3 >> 4) & 0x0F0F0F0Fu)));
        return (float) *(const h16 *) b * (float) (ls - 32);
    }
    if (wtype == 8) {
        const uchar * b = row + (k0 / 32) * 34;
        __builtin_memcpy(&o0, b +  2, 16);
        __builtin_memcpy(&o1, b + 18, 16);
        return (float) *(const h16 *) b;
    }
    o0 = make_int4(0, 0, 0, 0);
    o1 = make_int4(0, 0, 0, 0);
    return 0.0f;
}

__device__ __forceinline__ bool q8_type(uint wtype) { return wtype == 20 || wtype == 23 || wtype == 8; }

// stage 32 int8 weights (one 32-value block) of `row` at column k0, and its scale
__device__ __forceinline__ void stage_w8(QStage & S, uint row, uint h, const uchar * wrow, uint wtype, uint k0, bool valid) {
    signed char tmp[32];
    const float d = dq8_block(wrow, wtype, k0, tmp);
    S.sad[row * QNB + h] = valid ? d : 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; g++) {
        uint2 v;
        if (valid) { v.x = *(const uint *) (tmp + 8 * g); v.y = *(const uint *) (tmp + 8 * g + 4); }
        else { v.x = 0; v.y = 0; }
        __builtin_memcpy(S.sa + qwoff(row, k0 + 8 * g), &v, 8);
    }
}

// stage 16 int8 activations of one token row at column k0
__device__ __forceinline__ void stage_x8(QStage & S, uint t, const signed char * qrow, uint k0) {
    uint2 v;
    __builtin_memcpy(&v, qrow + k0, 8);
    __builtin_memcpy(S.sb + qxoff(t, k0), &v, 8);
    __builtin_memcpy(&v, qrow + k0 + 8, 8);
    __builtin_memcpy(S.sb + qxoff(t, k0 + 8), &v, 8);
}

// 16 scalar fp32 accumulators per thread; the int32 sum of each 32-k block is scaled and added once
__device__ __forceinline__ void gemm_accum_q(const QStage & S, uint tid, uint live, float qacc[2][8]) {
    const uint rg = tid % 8, tg = tid / 8;
    const uint r0 = rg * 8, t0 = tg * 2;
    if (t0 >= live) return;
    const bool two = t0 + 1 < live;
    #pragma unroll
    for (uint h = 0; h < QNB; h++) {
        int ia0[8], ia1[8];
        #pragma unroll
        for (int r = 0; r < 8; r++) { ia0[r] = 0; ia1[r] = 0; }
        #pragma unroll
        for (uint k4 = 0; k4 < 8; k4++) {
            const uint kk = h * 32 + k4 * 4;
            int x0 = 0, x1 = 0;
            __builtin_memcpy(&x0, S.sb + qxoff(t0, kk), 4);
            if (two) __builtin_memcpy(&x1, S.sb + qxoff(t0 + 1, kk), 4);
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                int w;
                __builtin_memcpy(&w, S.sa + qwoff(r0 + r, kk), 4);
                ia0[r] = __builtin_amdgcn_sdot4(w, x0, ia0[r], false);
                if (two) ia1[r] = __builtin_amdgcn_sdot4(w, x1, ia1[r], false);
            }
        }
        const float xd0 = S.sxd[t0 * QNB + h];
        const float xd1 = two ? S.sxd[(t0 + 1) * QNB + h] : 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            const float wd = S.sad[(r0 + r) * QNB + h];
            qacc[0][r] += (float) ia0[r] * wd * xd0;
            if (two) qacc[1][r] += (float) ia1[r] * wd * xd1;
        }
    }
}

// ------------------------------------------------------------------------------------ k_gemm_q
// Same ABI as k_gemm (0 = weights, 2 = activation arena, 5 = args) plus 3 = int8 activation slab,
// 4 = its per-32-block scales.  q_in/s_in in a QSeg are byte/float offsets into those two.
extern "C" __global__ void k_gemm_q(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const uchar * W = (const uchar *) __b0;
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    const signed char * Q = (const signed char *) __b3;
    const float * QS = (const float *) __b4;
    const QGemmArgs & args = *(const QGemmArgs *) __b5;
    __shared__ QStage S;

    uint si = 0;
    while (si + 1 < args.nseg && blockIdx.x >= args.seg[si + 1].tile_start) si++;
    const QSeg & G = args.seg[si];
    const uint tid = threadIdx.x;
    const uint r0 = (blockIdx.x - G.tile_start) * GBM, t0 = blockIdx.y * GBN;
    const uint T = args.t, K = G.k;
    const uchar * wb = (G.wsrc ? PB : W) + (ulong(G.w_hi) << 32 | G.w_lo);
    const signed char * qb = Q + G.q_in;
    const float * sb = QS + G.s_in;
    const uint nb = K / 32;
    float qacc[2][8];
    for (int t = 0; t < 2; t++) for (int r = 0; r < 8; r++) qacc[t][r] = 0.0f;

    for (uint k0 = 0; k0 < K; k0 += GBK8) {
        const uint wr = tid / 2, wh = tid % 2;
        const bool wvalid = (r0 + wr) < G.nrows;
        const uchar * wrow = wb + (ulong) (wvalid ? r0 + wr : G.nrows - 1) * G.row_bytes;
        stage_w8(S, wr, wh, wrow, G.wtype, k0 + 32 * wh, wvalid);
        const uint xt = tid / 4, xk = (tid % 4) * 16;
        if (t0 + xt < T) stage_x8(S, xt, qb + (ulong) (t0 + xt) * K, k0 + xk);
        else for (int g = 0; g < 16; g++) S.sb[qxoff(xt, k0 + xk + g)] = 0;
        if (tid < GBN * QNB) {
            const uint t = tid / QNB, h = tid % QNB;
            S.sxd[tid] = (t0 + t < T) ? sb[(ulong) (t0 + t) * nb + k0 / 32 + h] : 0.0f;
        }
        __syncthreads();
        gemm_accum_q(S, tid, T - t0 < GBN ? T - t0 : GBN, qacc);
        __syncthreads();
    }
    const uint rg = tid % 8, tg = tid / 8;
    for (int t = 0; t < 2; t++) {
        for (int r = 0; r < 8; r++) {
            const uint tok = t0 + tg * 2 + t, row = r0 + rg * 8 + r;
            if (tok < T && row < G.nrows) A[G.out_off + (ulong) tok * G.ldo + row] = qacc[t][r];
        }
    }
}

// -------------------------------------------------------------------------------- k_moe_gemm_q
extern "C" __global__ void k_moe_gemm_q(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const uchar * W = (const uchar *) __b0;
    float * A = (float *) __b2;
    const signed char * Q = (const signed char *) __b3;
    const float * QS = (const float *) __b4;
    const QMoeArgs & a = *(const QMoeArgs *) __b5;
    __shared__ QStage S;

    const uint ntiles = as_type<uint>(A[a.ntiles_off]);
    if (blockIdx.y >= ntiles) return;
    const uint * tl = (const uint *) (A + a.tiles_off) + blockIdx.y * 4;
    const uint e = tl[0], as0 = tl[1], cnt = tl[2];
    const uint * perm = (const uint *) (A + a.perm_off);
    const uint tid = threadIdx.x;
    const uint i0 = blockIdx.x;
    const uchar * ebase = (const uchar *) (ulong(a.w_hi) << 32 | a.w_lo) + (ulong) e * a.expert_bytes;
    const uint wr = tid / 2;
    const uint row = a.situ ? (wr < 32 ? i0 * 32 + wr : FF + i0 * 32 + (wr - 32)) : i0 * GBM + wr;
    const uint nb = a.k / 32;

    float qacc[2][8];
    for (int t = 0; t < 2; t++) for (int r = 0; r < 8; r++) qacc[t][r] = 0.0f;

    for (uint k0 = 0; k0 < a.k; k0 += GBK8) {
        stage_w8(S, wr, tid % 2, ebase + (ulong) row * a.row_bytes, a.wtype, k0 + 32 * (tid % 2), true);
        const uint xt = tid / 4, xk = (tid % 4) * 16;
        if (xt < cnt) {
            const uint arow = as0 + xt;
            const uint xsrc = a.gather ? perm[arow] : arow;
            stage_x8(S, xt, Q + a.q_off + (ulong) xsrc * a.k, k0 + xk);
        } else for (int g = 0; g < 16; g++) S.sb[qxoff(xt, k0 + xk + g)] = 0;
        if (tid < GBN * QNB) {
            const uint t = tid / QNB, h = tid % QNB;
            uint src = 0xFFFFFFFFu;
            if (t < cnt) src = a.gather ? perm[as0 + t] : as0 + t;
            S.sxd[tid] = (src != 0xFFFFFFFFu) ? QS[a.s_off + (ulong) src * nb + k0 / 32 + h] : 0.0f;
        }
        __syncthreads();
        gemm_accum_q(S, tid, cnt, qacc);
        __syncthreads();
    }

    const uint rg = tid % 8, tg = tid / 8;
    if (a.situ) {
        float * sc = S.sc;
        for (int t = 0; t < 2; t++) {
            const uint asg = tg * 2 + t;
            if (asg >= GBN) continue;
            for (int r = 0; r < 8; r++) sc[asg * GBM + rg * 8 + r] = qacc[t][r];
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
                if (asg < cnt) A[a.out_off + (ulong) (as0 + asg) * a.ldo + col] = qacc[t][r];
            }
        }
    }
}

// ------------------------------------------------------------------------------------ k_quant8
// f32 rows of the arena -> int8 rows + one fp32 scale per 32 values, the same q8_1-style
// quantisation hip_dec.hip uses for its int8 dots (d = max|x| / 127, round to nearest).  One thread
// per 32-value block, flat-indexed over (row, block) so every thread of every block works, and the
// block is read as eight 16-byte vectors: a wave then covers 4 KiB of a row in one sweep.
struct QuantArgs { uint src_off, src_stride, rows, k, dst_off, dst_stride, s_off, s_stride; };

extern "C" __global__ void k_quant8(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const float * A = (const float *) __b2;
    signed char * Q = (signed char *) __b3;
    float * QS = (float *) __b4;
    const QuantArgs & a = *(const QuantArgs *) __b5;
    const uint nb = a.k / 32;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.rows * nb) return;
    const uint r = i / nb, b = i % nb;
    const float4 * x4 = (const float4 *) (A + a.src_off + (ulong) r * a.src_stride + b * 32);
    float4 v[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) v[j] = x4[j];
    float mx = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; j++)
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[j].x), fabsf(v[j].y)), fmaxf(fabsf(v[j].z), fabsf(v[j].w))));
    const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
    QS[a.s_off + (ulong) r * a.s_stride + b] = mx > 0.0f ? mx / 127.0f : 0.0f;
    signed char * q = Q + a.dst_off + (ulong) r * a.dst_stride + b * 32;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        const float f[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
        #pragma unroll
        for (int c = 0; c < 4; c++) q[4 * j + c] = (signed char) min(max(__float2int_rn(f[c] * inv), -127), 127);
    }
}

// ================================================================================================
// k_gemm_qx -- the dense (segment-list) GEMM as int8 x int8, scheduled the way hip/prefillbench
// measured the best int8 shape: a lane owns QX_NP = 4 output rows x QX_MP = 8 token columns (32 int32
// accumulators, the whole K reduction in-lane), a block is 4 waves = 64 rows x 64 columns, and the K
// loop runs a QX_KC = 128-value tile per barrier. Weights and the quantised activations sit in LDS as
// 16-byte units ([kstep][row] / [kstep][column]), so one ds_read_b128 per operand per 16-k step covers
// 16 MACs per sdot4 (V_DOT4_I32_I8). The int32 sum of each 32-value block is scaled into the fp32
// accumulator once, exactly like the expert consumers.
//
// The activations arrive pre-quantised (k_quant8, one pass per distinct GEMM input rather than per
// block): a dense block covers 64 token columns, so re-quantising in-staging would read 4x the bytes
// and 18x the same values.
//
// vs k_gemm_p (fp16 fdot2, 128 rows x 32 columns): half the instructions per MAC and half the token
// columns per weight fetch, measured on this model's dense segments below.
#define QX_NP   4
#define QX_MP   8
#define QX_ROWS 64
#define QX_COLS 64
#define QX_KC   128
#define QX_KS   (QX_KC / 16)                       /* 16-k steps per staged tile */
#define QX_QB   (QX_KC / 32)                       /* 32-value blocks (one scale each) */
#define QX_TH   128

struct QxSeg { uint w_lo, w_hi, row_bytes, wtype, nrows, k, tile_start, out_off, ldo, wsrc, q_off, s_off; };
struct QxArgs { uint nseg, t, q_off, s_off; QxSeg seg[10]; };

struct QxStage {
    int4  w[QX_KS * QX_ROWS];
    int4  a[QX_KS * QX_COLS];
    float wd[QX_QB * QX_ROWS];
    float xd[QX_QB * QX_COLS];
};

// QX_KC values of every block row as int8, one scale per 32-value block
__device__ __forceinline__ void qx_stage_w(QxStage & S, uint tid, const uchar * wb, uint row0, uint nrows,
                                           uint row_bytes, uint wtype, uint k0, uint K) {
    for (int t = tid; t < QX_ROWS * QX_QB; t += QX_TH) {
        const uint R = (uint) t / QX_QB, b = (uint) t % QX_QB;
        const uint r = row0 + R, k = k0 + 32 * b;
        const bool ok = r < nrows && k + 32 <= K;
        signed char q[32];
        S.wd[b * QX_ROWS + R] = ok ? dq8_block(wb + (ulong) (ok ? r : nrows - 1) * row_bytes, wtype, k, q) : 0.0f;
        if (!ok) for (int i = 0; i < 32; i++) q[i] = 0;
        *(int4 *) &S.w[(2 * b + 0) * QX_ROWS + R] = *(const int4 *) q;
        *(int4 *) &S.w[(2 * b + 1) * QX_ROWS + R] = *(const int4 *) (q + 16);
    }
}

// QX_KC values of every token column: a plain 16-byte copy out of the quantised slab
__device__ __forceinline__ void qx_stage_x(QxStage & S, uint tid, const signed char * q, const float * qs,
                                           uint K, uint k0, uint T, uint tok0) {
    const int4 zero = make_int4(0, 0, 0, 0);
    for (int t = tid; t < QX_KS * QX_COLS; t += QX_TH) {
        const uint ks = (uint) t / QX_COLS, C = (uint) t % QX_COLS;
        const uint tok = tok0 + C, k = k0 + 16 * ks;
        if (tok < T && k + 16 <= K) *(int4 *) &S.a[ks * QX_COLS + C] = *(const int4 *) (q + (ulong) tok * K + k);
        else *(int4 *) &S.a[ks * QX_COLS + C] = zero;
    }
    for (int t = tid; t < QX_QB * QX_COLS; t += QX_TH) {
        const uint b = (uint) t / QX_COLS, C = (uint) t % QX_COLS, tok = tok0 + C;
        S.xd[b * QX_COLS + C] = tok < T ? qs[(ulong) tok * (K / 32) + k0 / 32 + b] : 0.0f;
    }
}

// Live-column specialized sdot4 inner loop for k_gemm_qx (bit-exact with full QX_MP=8).
template <int NCOL>
__device__ __forceinline__ void qx_tile_live(const QxStage & S, uint rloc, uint mloc, float acc[QX_NP][QX_MP]) {
    const int4 * wp = S.w + rloc;
    const int4 * ap = S.a + mloc;
    #pragma unroll 1
    for (int b = 0; b < QX_QB; b++) {
        int s2[QX_NP][NCOL];
        #pragma unroll
        for (int i = 0; i < QX_NP; i++) for (int j = 0; j < NCOL; j++) s2[i][j] = 0;
        #pragma unroll 1
        for (int st = 0; st < 2; st++) {
            const uint ks = 2 * b + st;
            int4 av[NCOL];
            #pragma unroll
            for (int j = 0; j < NCOL; j++) av[j] = ap[ks * QX_COLS + 8 * j];
            #pragma unroll
            for (int i = 0; i < QX_NP; i++) {
                const int4 wv = wp[ks * QX_ROWS + 4 * i];
                #pragma unroll
                for (int j = 0; j < NCOL; j++)
                    s2[i][j] = __builtin_amdgcn_sdot4(wv.x, av[j].x,
                               __builtin_amdgcn_sdot4(wv.y, av[j].y,
                               __builtin_amdgcn_sdot4(wv.z, av[j].z,
                               __builtin_amdgcn_sdot4(wv.w, av[j].w, s2[i][j], false), false), false), false);
            }
        }
        #pragma unroll
        for (int i = 0; i < QX_NP; i++) {
            const float wd = S.wd[b * QX_ROWS + rloc + 4 * i];
            #pragma unroll
            for (int j = 0; j < NCOL; j++) acc[i][j] += (float) s2[i][j] * wd * S.xd[b * QX_COLS + mloc + 8 * j];
        }
    }
}

extern "C" __global__ void __launch_bounds__(QX_TH, 2) k_gemm_qx(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const uchar * __restrict__ W = (const uchar *) __b0;
    const uchar * __restrict__ PB = (const uchar *) __b1;
    float * __restrict__ A = (float *) __b2;
    const signed char * __restrict__ Q = (const signed char *) __b3;
    const float * __restrict__ QS = (const float *) __b4;
    const QxArgs & args = *(const QxArgs * __restrict__) __b5;
    __shared__ QxStage S;

    uint si = 0;
    while (si + 1 < args.nseg && blockIdx.x >= args.seg[si + 1].tile_start) si++;
    const QxSeg G = args.seg[si];
    const uint tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const uint nq = lane % 4, mq = lane / 4;
    const uint rloc = wave * 16 + nq, mloc = mq;       /* row = row0 + rloc + 4i, column = mloc + 8j */
    const uint row0 = (blockIdx.x - G.tile_start) * QX_ROWS, tok0 = blockIdx.y * QX_COLS;
    const uint T = args.t, K = G.k;
    const uint live = (T > tok0) ? min((uint) QX_COLS, T - tok0) : 0u;
    const uint ng = (live + 7u) >> 3;
    const uchar * wb = (G.wsrc ? PB : W) + (ulong(G.w_hi) << 32 | G.w_lo);
    const signed char * qb = Q + args.q_off + G.q_off;
    const float * sb = QS + args.s_off + G.s_off;

    float acc[QX_NP][QX_MP];
    #pragma unroll
    for (int i = 0; i < QX_NP; i++) for (int j = 0; j < QX_MP; j++) acc[i][j] = 0.0f;

    for (uint k0 = 0; k0 < K; k0 += QX_KC) {
        qx_stage_w(S, tid, wb, row0, G.nrows, G.row_bytes, G.wtype, k0, K);
        qx_stage_x(S, tid, qb, sb, K, k0, T, tok0);
        __syncthreads();
        if (mloc < live) {
            if (ng >= 7u) qx_tile_live<8>(S, rloc, mloc, acc);
            else if (ng == 6u) qx_tile_live<6>(S, rloc, mloc, acc);
            else if (ng == 5u) qx_tile_live<5>(S, rloc, mloc, acc);
            else if (ng == 4u) qx_tile_live<4>(S, rloc, mloc, acc);
            else if (ng == 3u) qx_tile_live<3>(S, rloc, mloc, acc);
            else if (ng == 2u) qx_tile_live<2>(S, rloc, mloc, acc);
            else qx_tile_live<1>(S, rloc, mloc, acc);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < QX_NP; i++) {
        const uint row = row0 + rloc + 4 * i;
        if (row >= G.nrows) continue;
        #pragma unroll
        for (int j = 0; j < QX_MP; j++) {
            const uint tok = tok0 + mloc + 8 * j;
            if (tok < T) A[G.out_off + (ulong) tok * G.ldo + row] = acc[i][j];
        }
    }
}

// Small-tile 32 rows x 32 cols int8 dense GEMM (bit-exact with k_gemm_qx): 128 threads = 4 waves,
// 9.2 KiB LDS, ~56 VGPRs, 0 spills, live-column NCOL=1..4. Fills all 60 CUs on narrower matrices
// like `wo` (2304 rows = 72 x 2 = 144 blocks at T=64 vs 36 x 1 = 36 blocks in k_gemm_qx).
struct Qx32Stage {
    int4  w[8 * 32];
    int4  a[8 * 32];
    float wd[4 * 32];
    float xd[4 * 32];
};

template <int NCOL>
__device__ __forceinline__ void qx32_tile_live(const Qx32Stage & S, uint rloc, uint mloc, float acc[2][4]) {
    const int4 * wp = S.w + rloc;
    const int4 * ap = S.a + mloc;
    #pragma unroll 1
    for (int b = 0; b < 4; b++) {
        int s2[2][NCOL];
        #pragma unroll
        for (int i = 0; i < 2; i++) for (int j = 0; j < NCOL; j++) s2[i][j] = 0;
        #pragma unroll
        for (int st = 0; st < 2; st++) {
            const uint ks = 2 * b + st;
            int4 av[NCOL];
            #pragma unroll
            for (int j = 0; j < NCOL; j++) av[j] = ap[ks * 32 + 8 * j];
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                const int4 wv = wp[ks * 32 + 4 * i];
                #pragma unroll
                for (int j = 0; j < NCOL; j++)
                    s2[i][j] = __builtin_amdgcn_sdot4(wv.x, av[j].x,
                               __builtin_amdgcn_sdot4(wv.y, av[j].y,
                               __builtin_amdgcn_sdot4(wv.z, av[j].z,
                               __builtin_amdgcn_sdot4(wv.w, av[j].w, s2[i][j], false), false), false), false);
            }
        }
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            const float wd = S.wd[b * 32 + rloc + 4 * i];
            #pragma unroll
            for (int j = 0; j < NCOL; j++) acc[i][j] += (float) s2[i][j] * wd * S.xd[b * 32 + mloc + 8 * j];
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 2) k_gemm_qx32(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const uchar * __restrict__ W = (const uchar *) __b0;
    const uchar * __restrict__ PB = (const uchar *) __b1;
    float * __restrict__ A = (float *) __b2;
    const signed char * __restrict__ Q = (const signed char *) __b3;
    const float * __restrict__ QS = (const float *) __b4;
    const QxArgs & args = *(const QxArgs * __restrict__) __b5;
    __shared__ Qx32Stage S;

    uint si = 0;
    while (si + 1 < args.nseg && blockIdx.x >= args.seg[si + 1].tile_start) si++;
    const QxSeg G = args.seg[si];
    const uint tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const uint nq = lane & 3u, mq = lane >> 2;
    const uint rloc = wave * 8u + nq, mloc = mq;
    const uint row0 = (blockIdx.x - G.tile_start) * 32u, tok0 = blockIdx.y * 32u;
    const uint T = args.t, K = G.k;
    const uint live = (T > tok0) ? min(32u, T - tok0) : 0u;
    const uint ng = (live + 7u) >> 3;
    const uchar * wb = (G.wsrc ? PB : W) + (ulong(G.w_hi) << 32 | G.w_lo);
    const signed char * qb = Q + args.q_off + G.q_off;
    const float * sb = QS + args.s_off + G.s_off;
    const int4 zero = make_int4(0, 0, 0, 0);

    float acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++) for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;

    const uint Rw = tid >> 2, bw = tid & 3u;
    const uint r_w = row0 + Rw;

    for (uint k0 = 0; k0 < K; k0 += 128u) {
        {
            const uint k = k0 + 32u * bw;
            const bool ok = r_w < G.nrows && k + 32u <= K;
            int4 w0 = zero, w1 = zero;
            S.wd[bw * 32u + Rw] = ok ? dq8_block_i4(wb + (ulong) r_w * G.row_bytes, G.wtype, k, w0, w1) : 0.0f;
            S.w[(2u * bw + 0u) * 32u + Rw] = w0;
            S.w[(2u * bw + 1u) * 32u + Rw] = w1;
        }
        #pragma unroll
        for (uint step = 0; step < 2; step++) {
            const uint t = tid + step * 128u;
            const uint ks = t >> 5, C = t & 31u;
            const uint tok = tok0 + C, k = k0 + 16u * ks;
            if (tok < T && k + 16u <= K) S.a[ks * 32u + C] = *(const int4 *) (qb + (ulong) tok * K + k);
            else S.a[ks * 32u + C] = make_int4(0, 0, 0, 0);
        }
        {
            const uint b = tid >> 5, C = tid & 31u, tok = tok0 + C;
            S.xd[b * 32u + C] = (tok < T && k0 + 32u * b < K) ? sb[(ulong) tok * (K >> 5) + (k0 >> 5) + b] : 0.0f;
        }
        __syncthreads();
        if (mloc < live) {
            if (ng >= 4u) qx32_tile_live<4>(S, rloc, mloc, acc);
            else if (ng == 3u) qx32_tile_live<3>(S, rloc, mloc, acc);
            else if (ng == 2u) qx32_tile_live<2>(S, rloc, mloc, acc);
            else qx32_tile_live<1>(S, rloc, mloc, acc);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        const uint row = row0 + rloc + 4u * i;
        if (row >= G.nrows) continue;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint tok = tok0 + mloc + 8u * j;
            if (tok < T) A[G.out_off + (ulong) tok * G.ldo + row] = acc[i][j];
        }
    }
}

// Bit-exact small-M FP16 GEMM (0.00e+00 vs k_gemm_p): sequential in-lane fdot2, 0 spills,
// 3-6 KiB LDS, ~38-41 VGPRs. Eliminates CU starvation on router (128x2304) and ctrl_down (64x4608)
// in Session::prefill and pure packed prefill where strict bit-exactness with k_gemm_p is required.
template <int RBLK, int NP>
struct PfSmStage {
    int4 w[8 * RBLK];
    int4 a[8 * 16];
};

template <int RBLK, int NP, int TH>
__device__ __forceinline__ void k_gemm_p_sm_impl(void * __b0, void * __b1, void * __b2, void * __b3, void * __b5) {
    const uchar * __restrict__ W = (const uchar *) __b0;
    const uchar * __restrict__ PB = (const uchar *) __b1;
    float * __restrict__ A = (float *) __b2;
    const GemmArgs & args = *(const GemmArgs * __restrict__) __b5;
    __shared__ PfSmStage<RBLK, NP> S;

    uint si = 0;
    while (si + 1 < args.nseg && blockIdx.x >= args.seg[si + 1].tile_start) si++;
    const GSeg G = args.seg[si];
    const uint tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    const uint nq = lane & 3u, mq = lane >> 2;
    const uint nloc0 = wave * (4u * NP) + nq, mloc0 = mq;
    const uint row0 = (blockIdx.x - G.tile_start) * (uint) RBLK, tok0 = blockIdx.y * 16u;
    const uint T = args.T, K = G.K;
    const uchar * wb = (G.wsrc ? PB : W) + (ulong(G.w_hi) << 32 | G.w_lo);
    const uint Kx = G.in2 ? (K >> 1) : K;
    const float * xin = A + G.in_off, * xin2 = G.in2 ? A + G.in2 : nullptr;
    const h16 * XH = args.pad0 ? (const h16 *) __b3 + (args.pad0 - 1) : nullptr;
    const uint live = (T > tok0) ? min(16u, T - tok0) : 0u;
    const int4 zero = make_int4(0, 0, 0, 0);

    float acc[NP][2];
    #pragma unroll
    for (int i = 0; i < NP; i++) { acc[i][0] = 0.0f; acc[i][1] = 0.0f; }

    #pragma unroll 1
    for (uint k0 = 0; k0 < K; k0 += 64u) {
        for (int t = tid; t < RBLK * 4; t += TH) {
            const uint R = (uint) t >> 2, kk = ((uint) t & 3u) * 16u;
            const uint r = row0 + R, ks = kk >> 3;
            if (r < G.nrows && k0 + kk + 16u <= K) {
                const int4 * wp = (const int4 *) (wb + (ulong) r * G.row_bytes + (k0 + kk) * 2u);
                S.w[(ks + 0u) * RBLK + R] = wp[0];
                S.w[(ks + 1u) * RBLK + R] = wp[1];
            } else {
                S.w[(ks + 0u) * RBLK + R] = zero;
                S.w[(ks + 1u) * RBLK + R] = zero;
            }
        }
        for (int t = tid; t < 16 * 4; t += TH) {
            const uint col = (uint) t >> 2, kk = ((uint) t & 3u) * 16u, ks = kk >> 3;
            if (col < live) {
                if (XH) {
                    const int4 * xp = (const int4 *) (XH + (ulong) (tok0 + col) * K + k0 + kk);
                    S.a[(ks + 0u) * 16u + col] = xp[0];
                    S.a[(ks + 1u) * 16u + col] = xp[1];
                } else {
                    const bool second = xin2 && k0 >= Kx;
                    const float * base = second ? xin2 : xin;
                    const uint koff = second ? k0 - Kx : k0;
                    if (koff + kk + 16u <= Kx) {
                        const float4 * r4 = (const float4 *) (base + (ulong) (tok0 + col) * Kx + koff + kk);
                        const float4 v0 = r4[0], v1 = r4[1], v2 = r4[2], v3 = r4[3];
                        const v2h h0 = mk_v2h(mk_v2f(v0.x, v0.y)), h1 = mk_v2h(mk_v2f(v0.z, v0.w));
                        const v2h h2 = mk_v2h(mk_v2f(v1.x, v1.y)), h3 = mk_v2h(mk_v2f(v1.z, v1.w));
                        const v2h h4 = mk_v2h(mk_v2f(v2.x, v2.y)), h5 = mk_v2h(mk_v2f(v2.z, v2.w));
                        const v2h h6 = mk_v2h(mk_v2f(v3.x, v3.y)), h7 = mk_v2h(mk_v2f(v3.z, v3.w));
                        S.a[(ks + 0u) * 16u + col] = make_int4(as_type<int>(h0), as_type<int>(h1), as_type<int>(h2), as_type<int>(h3));
                        S.a[(ks + 1u) * 16u + col] = make_int4(as_type<int>(h4), as_type<int>(h5), as_type<int>(h6), as_type<int>(h7));
                    } else {
                        S.a[(ks + 0u) * 16u + col] = zero;
                        S.a[(ks + 1u) * 16u + col] = zero;
                    }
                }
            } else {
                S.a[(ks + 0u) * 16u + col] = zero;
                S.a[(ks + 1u) * 16u + col] = zero;
            }
        }
        __syncthreads();
        if (mloc0 < live) {
            const bool two = (mloc0 + 8u) < live;
            #pragma unroll 1
            for (int ks = 0; ks < 8; ks++) {
                const int4 a0 = S.a[ks * 16u + mloc0];
                const int4 a1 = two ? S.a[ks * 16u + mloc0 + 8u] : make_int4(0, 0, 0, 0);
                #pragma unroll
                for (int i = 0; i < NP; i++) {
                    const int4 wv = S.w[ks * RBLK + nloc0 + 4u * i];
                    acc[i][0] = fdot2(*(const v2h *)&wv.x, *(const v2h *)&a0.x, acc[i][0]);
                    acc[i][0] = fdot2(*(const v2h *)&wv.y, *(const v2h *)&a0.y, acc[i][0]);
                    acc[i][0] = fdot2(*(const v2h *)&wv.z, *(const v2h *)&a0.z, acc[i][0]);
                    acc[i][0] = fdot2(*(const v2h *)&wv.w, *(const v2h *)&a0.w, acc[i][0]);
                    if (two) {
                        acc[i][1] = fdot2(*(const v2h *)&wv.x, *(const v2h *)&a1.x, acc[i][1]);
                        acc[i][1] = fdot2(*(const v2h *)&wv.y, *(const v2h *)&a1.y, acc[i][1]);
                        acc[i][1] = fdot2(*(const v2h *)&wv.z, *(const v2h *)&a1.z, acc[i][1]);
                        acc[i][1] = fdot2(*(const v2h *)&wv.w, *(const v2h *)&a1.w, acc[i][1]);
                    }
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < NP; i++) {
        const uint r = row0 + nloc0 + 4u * i;
        if (r >= G.nrows) continue;
        if (tok0 + mloc0 < T) A[G.out_off + (ulong) (tok0 + mloc0) * G.ldo + r] = acc[i][0];
        if (tok0 + mloc0 + 8u < T) A[G.out_off + (ulong) (tok0 + mloc0 + 8u) * G.ldo + r] = acc[i][1];
    }
}

extern "C" __global__ void __launch_bounds__(64) k_gemm_p_sm8(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    k_gemm_p_sm_impl<8, 1, 64>(__b0, __b1, __b2, __b3, __b5);
}

extern "C" __global__ void __launch_bounds__(128) k_gemm_p_sm32(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    k_gemm_p_sm_impl<32, 2, 128>(__b0, __b1, __b2, __b3, __b5);
}

// ================================================================================================
// int8 (MMQ) consumer for the expert gate+up GEMM: same 128 rows x 32 token columns as k_moe_gemm_p, but
// the staged tile is int8 on both sides and the inner loop is sdot4 (4 MAC per instruction against
// fdot2's 2). Weights go through the codebook expansion deq16 already has (dq8_block) with one scale per
// 32-value block; the activations are quantised q8_1-style *inside the tile staging*, one pass per
// dispatch folded into the GEMM -- never a separate slab over the intermediate, which is what made the
// first int8 port lose. The int32 block sum is folded into the fp32 accumulator once per 32 values.
//
// LDS is 19 KB against the fp16 stage's 28 KB (128x64 int8 + 128x64 int8 + scales + the SiTU tile).
#define PKC8  64                                  /* K values staged per tile (two blocks of 32) */
#define PBLK  (PKC8 / 32)
#define PNP2  (PNP / 2)          /* gate/up pairs per lane: the block pairs the two halves */

struct PfStage8 {
    int w[PBLK * 8 * PNROW];                      /* [blk][dword][row] */
    int a[PBLK * 8 * PNCOL];                      /* [blk][dword][column] */
    float wd[PBLK * PNROW];                       /* per-32-block weight scales */
    float xd[PBLK * PNCOL];                       /* per-32-block activation scales */
    float sc[64 * PNCOL];                         /* gate half of the SiTU tile */
};

__device__ __forceinline__ int sdot4i(int a, int b, int c) { return __builtin_amdgcn_sdot4(a, b, c, false); }

// PKC8 values of every block row as int8 + one scale per 32-value block
template <class St>
__device__ __forceinline__ void pstage_w8(St & S, uint tid, const uchar * wb, uint row0, uint nrows,
                                          uint row_bytes, uint wtype, uint split, uint gap, uint k0, uint K) {
    for (int t = tid; t < PNROW * PBLK; t += PT) {
        const uint R = (uint) t / PBLK, blk = (uint) t % PBLK;
        const uint r = prow(R, row0, split, gap);
        const uint k = k0 + blk * 32;
        const bool ok = r < nrows && k + 32 <= K;
        const uchar * wrow = wb + (ulong) (ok ? r : nrows - 1) * row_bytes;
        signed char q[32];
        S.wd[blk * PNROW + R] = ok ? dq8_block(wrow, wtype, k, q) : 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; d++) {
            int v = 0;
            if (ok) __builtin_memcpy(&v, q + 4 * d, 4);
            S.w[(blk * 8 + d) * PNROW + R] = v;
        }
    }
}

// PKC8 values of every token column as int8, quantised here: one thread owns a contiguous 32-float block
// (one 128-byte line), so the amax is local and the read is one line per thread
template <class St>
__device__ __forceinline__ void pstage_x8(St & S, uint tid, const float * base, uint stride, uint koff,
                                          uint kx, uint live, const uint * perm, uint as0) {
    for (int t = tid; t < PNCOL * PBLK; t += PT) {
        const uint col = (uint) t / PBLK, blk = (uint) t % PBLK;
        const uint kk = blk * 32;
        signed char q[32];
        if (col < live && koff + kk + 32 <= kx) {
            const uint src = perm ? perm[as0 + col] : as0 + col;
            const float * row = base + (ulong) src * stride + koff + kk;
            float mx = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; i++) mx = fmaxf(mx, fabsf(row[i]));
            const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
            S.xd[blk * PNCOL + col] = mx > 0.0f ? mx / 127.0f : 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; i++) q[i] = (signed char) min(max(__float2int_rn(row[i] * inv), -127), 127);
        } else {
            S.xd[blk * PNCOL + col] = 0.0f;
            for (int i = 0; i < 32; i++) q[i] = 0;
        }
        #pragma unroll
        for (int d = 0; d < 8; d++) {
            int v;
            __builtin_memcpy(&v, q + 4 * d, 4);
            S.a[(blk * 8 + d) * PNCOL + col] = v;
        }
    }
}

// the sdot4 loop: 8 rows x 4 columns per lane, int32 per 32-value block folded once into fp32
__device__ __forceinline__ void pqmm_tile(PfStage8 & S, uint nloc0, uint mloc0, float acc[PNP][4]) {
    #pragma unroll
    for (int blk = 0; blk < PBLK; blk++) {
        int is[PNP][4];
        #pragma unroll
        for (int i = 0; i < PNP; i++) for (int j = 0; j < 4; j++) is[i][j] = 0;
        #pragma unroll
        for (int d = 0; d < 8; d++) {
            int av[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) av[j] = S.a[(blk * 8 + d) * PNCOL + mloc0 + PMQ * j];
            #pragma unroll
            for (int i = 0; i < PNP; i++) {
                const int wv = S.w[(blk * 8 + d) * PNROW + nloc0 + PNQ * i];
                #pragma unroll
                for (int j = 0; j < 4; j++) is[i][j] = sdot4i(wv, av[j], is[i][j]);
            }
        }
        #pragma unroll
        for (int i = 0; i < PNP; i++) {
            const float wd = S.wd[blk * PNROW + nloc0 + PNQ * i];
            #pragma unroll
            for (int j = 0; j < 4; j++) acc[i][j] += (float) is[i][j] * wd * S.xd[blk * PNCOL + mloc0 + PMQ * j];
        }
    }
}

__device__ __forceinline__ int dq_pack4_i8(float4 v, float inv) {
    const uchar c0 = (uchar)(signed char) min(max(__float2int_rn(v.x * inv), -127), 127);
    const uchar c1 = (uchar)(signed char) min(max(__float2int_rn(v.y * inv), -127), 127);
    const uchar c2 = (uchar)(signed char) min(max(__float2int_rn(v.z * inv), -127), 127);
    const uchar c3 = (uchar)(signed char) min(max(__float2int_rn(v.w * inv), -127), 127);
    return (int)((uint)c0 | ((uint)c1 << 8) | ((uint)c2 << 16) | ((uint)c3 << 24));
}

// the gate+up stage without the SiTU scratch tile: int2 LDS layout (ds_read_b64 / ds_write_b64,
// halving LDS traffic vs scalar int while staying <=122 VGPRs for full 8-wave/SIMD occupancy)
// with optional pre-quantized Q/QS input (a.pad != 0).
struct PfStage9 {
    int2 w[PBLK * 4 * PNROW];                     /* [blk*4 + st][row], 8 int8 each */
    int2 a[PBLK * 4 * PNCOL];                     /* [blk*4 + st][column], 8 int8 each */
    float wd[PBLK * PNROW];                       /* per-32-block weight scales */
    float xd[PBLK * PNCOL];                       /* per-32-block activation scales */
};

template <uint TH, class St>
__device__ __forceinline__ void pstage_w2(St & S, uint tid, const uchar * wb, uint row0, uint nrows,
                                          uint row_bytes, uint wtype, uint split, uint gap, uint k0, uint K) {
    const int2 zero = make_int2(0, 0);
    for (int t = tid; t < PNROW * PBLK; t += TH) {
        const uint R = (uint) t / PBLK, blk = (uint) t % PBLK;
        const uint r = prow(R, row0, split, gap);
        const uint k = k0 + blk * 32;
        const bool ok = r < nrows && k + 32 <= K;
        if (ok) {
            const uchar * wrow = wb + (ulong) r * row_bytes;
            __attribute__((aligned(16))) signed char q[32];
            S.wd[blk * PNROW + R] = dq8_block(wrow, wtype, k, q);
            #pragma unroll
            for (int st = 0; st < 4; st++)
                S.w[(blk * 4 + st) * PNROW + R] = *(const int2 *) (q + 8 * st);
        } else {
            S.wd[blk * PNROW + R] = 0.0f;
            #pragma unroll
            for (int st = 0; st < 4; st++)
                S.w[(blk * 4 + st) * PNROW + R] = zero;
        }
    }
}

// Fast int2 staging from pre-quantized (Q, QS) slab (two 16-byte global loads -> four ds_write_b64)
template <uint NC, uint TH, class St>
__device__ __forceinline__ void pstage_xq2(St & S, uint tid, const signed char * Q, const float * QS,
                                           uint K, uint k0, uint live, const uint * perm, uint as0) {
    const int2 zero = make_int2(0, 0);
    const uint nb = K / 32;
    for (int t = tid; t < NC * PBLK; t += TH) {
        const uint col = (uint) t / PBLK, blk = (uint) t % PBLK;
        const uint k = k0 + blk * 32;
        if (col < live && k + 32 <= K) {
            const uint src = perm ? perm[as0 + col] : as0 + col;
            const int4 * qp = (const int4 *) (Q + (ulong) src * K + k);
            const int4 v0 = qp[0], v1 = qp[1];
            S.a[(blk * 4 + 0) * NC + col] = make_int2(v0.x, v0.y);
            S.a[(blk * 4 + 1) * NC + col] = make_int2(v0.z, v0.w);
            S.a[(blk * 4 + 2) * NC + col] = make_int2(v1.x, v1.y);
            S.a[(blk * 4 + 3) * NC + col] = make_int2(v1.z, v1.w);
            S.xd[blk * NC + col] = QS[(ulong) src * nb + k / 32];
        } else {
            S.xd[blk * NC + col] = 0.0f;
            #pragma unroll
            for (int st = 0; st < 4; st++) S.a[(blk * 4 + st) * NC + col] = zero;
        }
    }
}

// Fallback inline fp32 -> int8 staging (float4 loads + int2 LDS stores) when a.pad == 0
template <uint NC, uint TH, class St>
__device__ __forceinline__ void pstage_xf2(St & S, uint tid, const float * base, uint stride, uint koff,
                                           uint kx, uint live, const uint * perm, uint as0) {
    const int2 zero = make_int2(0, 0);
    for (int t = tid; t < NC * PBLK; t += TH) {
        const uint col = (uint) t / PBLK, blk = (uint) t % PBLK;
        const uint kk = blk * 32;
        if (col < live && koff + kk + 32 <= kx) {
            const uint src = perm ? perm[as0 + col] : as0 + col;
            const float4 * x4 = (const float4 *) (base + (ulong) src * stride + koff + kk);
            float4 v[8];
            float mx = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                v[i] = x4[i];
                mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
            }
            const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
            S.xd[blk * NC + col] = mx > 0.0f ? mx / 127.0f : 0.0f;
            #pragma unroll
            for (int st = 0; st < 4; st++)
                S.a[(blk * 4 + st) * NC + col] = make_int2(dq_pack4_i8(v[2 * st], inv), dq_pack4_i8(v[2 * st + 1], inv));
        } else {
            S.xd[blk * NC + col] = 0.0f;
            #pragma unroll
            for (int st = 0; st < 4; st++) S.a[(blk * 4 + st) * NC + col] = zero;
        }
    }
}

// Single-pass gate+up sdot4 loop using int2 LDS loads (ds_read_b64) with unroll(1) on blk/st
// to keep VGPRs <=122 (full 8-wave/SIMD occupancy on gfx1030).
template <int NCOL, uint NC, class St>
__device__ __forceinline__ void gu_tile(const St & S, uint nloc0, uint mloc0, uint half, float accg[PNP2][4], float accu[PNP2][4]) {
    #pragma unroll 1
    for (int blk = 0; blk < PBLK; blk++) {
        int ig[PNP2][NCOL], iu[PNP2][NCOL];
        #pragma unroll
        for (int i = 0; i < PNP2; i++) for (int j = 0; j < NCOL; j++) { ig[i][j] = 0; iu[i][j] = 0; }
        #pragma unroll 1
        for (int st = 0; st < 4; st++) {
            const uint ks = blk * 4 + st;
            int2 av[NCOL];
            #pragma unroll
            for (int j = 0; j < NCOL; j++) av[j] = S.a[ks * NC + mloc0 + PMQ * j];
            #pragma unroll
            for (int i = 0; i < PNP2; i++) {
                const int2 wg = S.w[ks * PNROW + nloc0 + PNQ * i];
                const int2 wu = S.w[ks * PNROW + half + nloc0 + PNQ * i];
                #pragma unroll
                for (int j = 0; j < NCOL; j++) {
                    ig[i][j] = sdot4i(wg.x, av[j].x, sdot4i(wg.y, av[j].y, ig[i][j]));
                    iu[i][j] = sdot4i(wu.x, av[j].x, sdot4i(wu.y, av[j].y, iu[i][j]));
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < PNP2; i++) {
            const float wdg = S.wd[blk * PNROW + nloc0 + PNQ * i];
            const float wdu = S.wd[blk * PNROW + half + nloc0 + PNQ * i];
            #pragma unroll
            for (int j = 0; j < NCOL; j++) {
                const float xd = S.xd[blk * NC + mloc0 + PMQ * j];
                accg[i][j] += (float) ig[i][j] * wdg * xd;
                accu[i][j] += (float) iu[i][j] * wdu * xd;
            }
        }
    }
}

// the lane's column groups that hold a live assignment, clamped to the four the tile has
__device__ __forceinline__ uint cgroups(uint live) { return live >= 4 * PMQ ? 4 : (live + PMQ - 1) / PMQ; }

// dispatch the tile on the live column count: the branch is uniform across the block
template <uint NC, class St>
__device__ __forceinline__ void gu_tile_live(const St & S, uint nloc0, uint mloc0, uint half, uint live,
                                             float accg[PNP2][4], float accu[PNP2][4]) {
    const uint g = cgroups(live);
    if (g >= 4) gu_tile<4, NC>(S, nloc0, mloc0, half, accg, accu);
    else if (g == 3) gu_tile<3, NC>(S, nloc0, mloc0, half, accg, accu);
    else if (g == 2) gu_tile<2, NC>(S, nloc0, mloc0, half, accg, accu);
    else gu_tile<1, NC>(S, nloc0, mloc0, half, accg, accu);
}

// Register-prefetched IQ4_XS 32-weight block fetch + expand (hides DRAM latency behind the dot loop,
// bit-exact vs dq8_block, 0 scratch spills).
struct Iq4xsBlk { int4 qs; uint sh; uint sl4; h16 d; };

__device__ __forceinline__ Iq4xsBlk pf_iq4xs_fetch(const uchar * wb, uint row, uint nrows, uint row_bytes, uint k, uint K) {
    Iq4xsBlk r;
    if (row < nrows && k + 32 <= K) {
        const uchar * b = wb + (ulong) row * row_bytes + (k / 256) * 136;
        r.qs = *(const int4 *) (b + 8 + 16 * ((k % 256) / 32));
        r.sh = (uint) *(const ushort *) (b + 2);
        r.sl4 = *(const uint *) (b + 4);
        r.d = *(const h16 *) b;
    } else {
        r.qs = make_int4(0, 0, 0, 0);
        r.sh = 0; r.sl4 = 0; r.d = (h16) 0;
    }
    return r;
}

__device__ __forceinline__ float pf_iq4xs_expand(const Iq4xsBlk & r, uint k, signed char * o) {
    const uint ib = (k % 256) / 32;
    const uint sl = ((r.sl4 >> (8 * (ib >> 1))) >> (4 * (ib & 1))) & 0xFu;
    const int ls = (int) (sl | (((r.sh >> (2 * ib)) & 3u) << 4));
    const int * qs = (const int *) &r.qs;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const uint u = (uint) qs[i];
        const int lo = iq4_lut16((int) (u & 0x0F0F0F0Fu));
        const int hi = iq4_lut16((int) ((u >> 4) & 0x0F0F0F0Fu));
        __builtin_memcpy(o + 4 * i, &lo, 4);
        __builtin_memcpy(o + 16 + 4 * i, &hi, 4);
    }
    return (float) r.d * (float) (ls - 32);
}

// ----------------------------------------------------------------------------- k_moe_gemm_q9 (gate+up)
extern "C" __global__ void __launch_bounds__(PT, 2) k_moe_gemm_q9(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    float * A = (float *) __b2;
    const signed char * Q = (const signed char *) __b3;
    const float * QS = (const float *) __b4;
    const MoeGemmArgs & a = *(const MoeGemmArgs *) __b5;
    __shared__ PfStage9 S;

    const uint ntiles = as_type<uint>(A[a.ntiles_off]);
    if (blockIdx.y >= ntiles) return;
    const uint * tl = (const uint *) (A + a.tiles_off) + blockIdx.y * 4;
    const uint e = tl[0], as0 = tl[1], cnt = tl[2];
    const uint * perm = a.gather ? (const uint *) (A + a.perm_off) : nullptr;
    const uint tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const uint nq = lane % PNQ, mq = lane / PNQ;
    const uint rloc = wave * (PNQ * PNP2) + nq;           // this lane's 4-pair index base, +PNQ*i
    const uint mloc0 = mq;
    const uint i0 = blockIdx.x;
    const uchar * ebase = (const uchar *) (ulong(a.w_hi) << 32 | a.w_lo) + (ulong) e * a.expert_bytes;
    const uint half = PNROW / 2;
    const uint row0 = a.situ ? i0 * half : i0 * PNROW;
    const uint split = a.situ ? half : PNROW, gap = a.situ ? FF - half : 0;
    const uint live = cnt < PNCOL ? cnt : PNCOL;

    float accg[PNP2][4], accu[PNP2][4];
    #pragma unroll
    for (int i = 0; i < PNP2; i++) for (int j = 0; j < 4; j++) { accg[i][j] = 0.0f; accu[i][j] = 0.0f; }

    if (a.wtype == 23) {
        const uint R0 = tid / PBLK, blk0 = tid % PBLK;
        const uint R1 = (tid + PT) / PBLK, blk1 = (tid + PT) % PBLK;
        const uint wrow0 = prow(R0, row0, split, gap);
        const uint wrow1 = prow(R1, row0, split, gap);
        Iq4xsBlk cur0 = pf_iq4xs_fetch(ebase, wrow0, a.nrows, a.row_bytes, 32 * blk0, a.K);
        Iq4xsBlk cur1 = pf_iq4xs_fetch(ebase, wrow1, a.nrows, a.row_bytes, 32 * blk1, a.K);
        for (uint k0 = 0; k0 < a.K; k0 += PKC8) {
            {
                __attribute__((aligned(16))) signed char q[32];
                S.wd[blk0 * PNROW + R0] = (wrow0 < a.nrows && k0 + 32 * blk0 + 32 <= a.K) ? pf_iq4xs_expand(cur0, k0 + 32 * blk0, q) : 0.0f;
                #pragma unroll
                for (int st = 0; st < 4; st++) S.w[(blk0 * 4 + st) * PNROW + R0] = (wrow0 < a.nrows && k0 + 32 * blk0 + 32 <= a.K) ? *(const int2 *) (q + 8 * st) : make_int2(0, 0);
            }
            {
                __attribute__((aligned(16))) signed char q[32];
                S.wd[blk1 * PNROW + R1] = (wrow1 < a.nrows && k0 + 32 * blk1 + 32 <= a.K) ? pf_iq4xs_expand(cur1, k0 + 32 * blk1, q) : 0.0f;
                #pragma unroll
                for (int st = 0; st < 4; st++) S.w[(blk1 * 4 + st) * PNROW + R1] = (wrow1 < a.nrows && k0 + 32 * blk1 + 32 <= a.K) ? *(const int2 *) (q + 8 * st) : make_int2(0, 0);
            }
            if (a.pad != 0) pstage_xq2<PNCOL, PT>(S, tid, Q, QS, a.K, k0, live, perm, as0);
            else pstage_xf2<PNCOL, PT>(S, tid, A + a.x_off, a.K, k0, a.K, live, perm, as0);
            const uint kn = k0 + PKC8;
            Iq4xsBlk nxt0 = pf_iq4xs_fetch(ebase, wrow0, a.nrows, a.row_bytes, kn + 32 * blk0, a.K);
            Iq4xsBlk nxt1 = pf_iq4xs_fetch(ebase, wrow1, a.nrows, a.row_bytes, kn + 32 * blk1, a.K);
            __syncthreads();
            if (mloc0 < live) gu_tile_live<PNCOL>(S, rloc, mloc0, half, live, accg, accu);
            __syncthreads();
            cur0 = nxt0; cur1 = nxt1;
        }
    } else {
        for (uint k0 = 0; k0 < a.K; k0 += PKC8) {
            pstage_w2<PT>(S, tid, ebase, row0, a.nrows, a.row_bytes, a.wtype, split, gap, k0, a.K);
            if (a.pad != 0) pstage_xq2<PNCOL, PT>(S, tid, Q, QS, a.K, k0, live, perm, as0);
            else pstage_xf2<PNCOL, PT>(S, tid, A + a.x_off, a.K, k0, a.K, live, perm, as0);
            __syncthreads();
            if (mloc0 < live) gu_tile_live<PNCOL>(S, rloc, mloc0, half, live, accg, accu);
            __syncthreads();
        }
    }

    // Compute SiTU in-place inside accg (avoiding a 16-VGPR `act[4][4]` array), then store.
    #pragma unroll
    for (int i = 0; i < PNP2; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (a.situ) {
                const float gt = accg[i][j], up = accu[i][j];
                accg[i][j] = a.beta * tanh(gt / a.beta) * sigm(gt) * (a.lbeta > 0 ? a.lbeta * tanh(up / a.lbeta) : up);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < PNP2; i++) {
        const uint R = rloc + PNQ * i;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint m = mloc0 + PMQ * j;
            if (m < cnt) A[a.out_off + (ulong) (as0 + m) * a.ldo + i0 * half + R] = accg[i][j];
        }
    }
}


// ----------------------------------------------------------------------------------- k_moe_gemm_q10
#define PC10   64                                  /* assignments per block (one 64-wide routing tile) */
#define PT10  256

struct PfStage10 {
    int2 w[PBLK * 4 * PNROW];                     /* [blk*4 + st][row], 8 int8 each */
    int2 a[PBLK * 4 * PC10];                      /* [blk*4 + st][column], 8 int8 each */
    float wd[PBLK * PNROW];
    float xd[PBLK * PC10];
};

extern "C" __global__ void __launch_bounds__(PT10, 2) k_moe_gemm_q10(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    float * A = (float *) __b2;
    const signed char * Q = (const signed char *) __b3;
    const float * QS = (const float *) __b4;
    const MoeGemmArgs & a = *(const MoeGemmArgs *) __b5;
    __shared__ PfStage10 S;

    const uint ntiles = as_type<uint>(A[a.ntiles_off]);
    if (blockIdx.y >= ntiles) return;
    const uint * tl = (const uint *) (A + a.tiles_off) + blockIdx.y * 4;
    const uint e = tl[0], as0 = tl[1], cnt = tl[2];
    const uint * perm = a.gather ? (const uint *) (A + a.perm_off) : nullptr;
    const uint tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const uint nq = lane % PNQ, mq = lane / PNQ;
    const uint rloc = (wave & 3) * (PNQ * PNP2) + nq;      // 16 pairs per wave, 4 waves per column half
    const uint mloc0 = (wave >> 2) * 32 + mq;              // 32 of the 64 columns
    const uint i0 = blockIdx.x;
    const uchar * ebase = (const uchar *) (ulong(a.w_hi) << 32 | a.w_lo) + (ulong) e * a.expert_bytes;
    const uint half = PNROW / 2;
    const uint row0 = a.situ ? i0 * half : i0 * PNROW;
    const uint split = a.situ ? half : PNROW, gap = a.situ ? FF - half : 0;
    const uint live = cnt < PC10 ? cnt : PC10;

    float accg[PNP2][4], accu[PNP2][4];
    #pragma unroll
    for (int i = 0; i < PNP2; i++) for (int j = 0; j < 4; j++) { accg[i][j] = 0.0f; accu[i][j] = 0.0f; }

    if (a.wtype == 23) {
        const uint R = tid / PBLK, blk = tid % PBLK;
        const uint wrow = prow(R, row0, split, gap);
        Iq4xsBlk cur = pf_iq4xs_fetch(ebase, wrow, a.nrows, a.row_bytes, 32 * blk, a.K);
        for (uint k0 = 0; k0 < a.K; k0 += PKC8) {
            {
                __attribute__((aligned(16))) signed char q[32];
                const bool ok = wrow < a.nrows && k0 + 32 * blk + 32 <= a.K;
                S.wd[blk * PNROW + R] = ok ? pf_iq4xs_expand(cur, k0 + 32 * blk, q) : 0.0f;
                #pragma unroll
                for (int st = 0; st < 4; st++) S.w[(blk * 4 + st) * PNROW + R] = ok ? *(const int2 *) (q + 8 * st) : make_int2(0, 0);
            }
            if (a.pad != 0) pstage_xq2<PC10, PT10>(S, tid, Q, QS, a.K, k0, live, perm, as0);
            else pstage_xf2<PC10, PT10>(S, tid, A + a.x_off, a.K, k0, a.K, live, perm, as0);
            Iq4xsBlk next = pf_iq4xs_fetch(ebase, wrow, a.nrows, a.row_bytes, k0 + PKC8 + 32 * blk, a.K);
            __syncthreads();
            if (mloc0 < live) {
                const uint h0 = (wave >> 2) * 32;
                const uint livh = live > h0 ? (live - h0 < 32 ? live - h0 : 32) : 0;
                gu_tile_live<PC10>(S, rloc, mloc0, half, livh, accg, accu);
            }
            __syncthreads();
            cur = next;
        }
    } else {
        for (uint k0 = 0; k0 < a.K; k0 += PKC8) {
            pstage_w2<PT10>(S, tid, ebase, row0, a.nrows, a.row_bytes, a.wtype, split, gap, k0, a.K);
            if (a.pad != 0) pstage_xq2<PC10, PT10>(S, tid, Q, QS, a.K, k0, live, perm, as0);
            else pstage_xf2<PC10, PT10>(S, tid, A + a.x_off, a.K, k0, a.K, live, perm, as0);
            __syncthreads();
            if (mloc0 < live) {
                const uint h0 = (wave >> 2) * 32;
                const uint livh = live > h0 ? (live - h0 < 32 ? live - h0 : 32) : 0;
                gu_tile_live<PC10>(S, rloc, mloc0, half, livh, accg, accu);
            }
            __syncthreads();
        }
    }

    // Compute SiTU in-place inside accg (avoiding a 16-VGPR `act[4][4]` array), then store.
    #pragma unroll
    for (int i = 0; i < PNP2; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (a.situ) {
                const float gt = accg[i][j], up = accu[i][j];
                accg[i][j] = a.beta * tanh(gt / a.beta) * sigm(gt) * (a.lbeta > 0 ? a.lbeta * tanh(up / a.lbeta) : up);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < PNP2; i++) {
        const uint R = rloc + PNQ * i;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint m = mloc0 + PMQ * j;
            if (m < cnt) A[a.out_off + (ulong) (as0 + m) * a.ldo + i0 * half + R] = accg[i][j];
        }
    }
}

// ----------------------------------------------------------------------------- k_moe_gemm_q8 (gate+up)
// Same ABI, tile list, grid and SiTU epilogue as k_moe_gemm_p; only the consumer and the tile depth differ.
extern "C" __global__ void __launch_bounds__(PT) k_moe_gemm_q8(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const uchar * W = (const uchar *) __b0;
    float * A = (float *) __b2;
    const MoeGemmArgs & a = *(const MoeGemmArgs *) __b5;
    __shared__ PfStage8 S;

    const uint ntiles = as_type<uint>(A[a.ntiles_off]);
    if (blockIdx.y >= ntiles) return;
    const uint * tl = (const uint *) (A + a.tiles_off) + blockIdx.y * 4;
    const uint e = tl[0], as0 = tl[1], cnt = tl[2];
    const uint * perm = a.gather ? (const uint *) (A + a.perm_off) : nullptr;
    const uint tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const uint nq = lane % PNQ, mq = lane / PNQ;
    const uint nloc0 = wave * (PNQ * PNP) + nq, mloc0 = mq;
    const uint i0 = blockIdx.x;
    const uchar * ebase = (const uchar *) (ulong(a.w_hi) << 32 | a.w_lo) + (ulong) e * a.expert_bytes;
    const uint half = PNROW / 2;
    const uint row0 = a.situ ? i0 * half : i0 * PNROW;
    const uint split = a.situ ? half : PNROW, gap = a.situ ? FF - half : 0;
    const uint live = cnt < PNCOL ? cnt : PNCOL;

    float acc[PNP][4];
    #pragma unroll
    for (int i = 0; i < PNP; i++) for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;

    for (uint k0 = 0; k0 < a.K; k0 += PKC8) {
        pstage_w8(S, tid, ebase, row0, a.nrows, a.row_bytes, a.wtype, split, gap, k0, a.K);
        pstage_x8(S, tid, A + a.x_off, a.K, k0, a.K, live, perm, as0);
        __syncthreads();
        if (mloc0 < live) pqmm_tile(S, nloc0, mloc0, acc);
        __syncthreads();
    }

    if (a.situ) {
        #pragma unroll
        for (int i = 0; i < PNP; i++) {
            const uint R = nloc0 + PNQ * i;
            if (R >= half) continue;
            #pragma unroll
            for (int j = 0; j < 4; j++) S.sc[R * PNCOL + mloc0 + PMQ * j] = acc[i][j];
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < PNP; i++) {
            const uint R = nloc0 + PNQ * i;
            if (R < half) continue;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const uint m = mloc0 + PMQ * j;
                if (m >= cnt) continue;
                const float gt = S.sc[(R - half) * PNCOL + m], up = acc[i][j];
                const float act = a.beta * tanh(gt / a.beta) * sigm(gt) * (a.lbeta > 0 ? a.lbeta * tanh(up / a.lbeta) : up);
                A[a.out_off + (ulong) (as0 + m) * a.ldo + i0 * half + (R - half)] = act;
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < PNP; i++) {
            const uint col = row0 + nloc0 + PNQ * i;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const uint m = mloc0 + PMQ * j;
                if (m < cnt) A[a.out_off + (ulong) (as0 + m) * a.ldo + col] = acc[i][j];
            }
        }
    }
}

// ------------------------------------------------------------------------------------ k_moe_down_q
// The expert down GEMM as int8 x int8 (sdot4), at k_moe_down_p's geometry: 256 output rows x 32
// assignments per block, 256 threads (8 waves), 64 K values (two 32-value blocks) per staged tile.
//
// down_p's fdot2 form runs at 6.2 TMAC/s at chunk 1024 while the int8 gate+up runs at 10.5: the down
// K (1152) is short, so per-block staging dominates, and fp16 doubles both the staged bytes (256 rows
// x 64 halves against int8's 128 B/row) and the instructions per MAC (2 against 4). The staging here is
// the int8 one the q8/q9/q10 consumers already use: the IQ4_NL codebook is expanded to int8 in LDS
// (dq8_block, one fp16 scale per 32 values) and the SiTU activations are quantised to int8 in the same
// pass over them (no staged fp16 slab, so the prefill no longer needs k_f32_to_f16 for the down input).
//
// Same block sums, the same k order and the same per-block fold as k_moe_gemm_q8 with situ = 0, so the
// results are bit-identical to it; the geometry is what changes.
#define DQROW 256
#define DQKC  64                                  /* K values per staged tile */
#define DQBLK (DQKC / 32)
#define DQPT  256
#define DQNP  8                                   /* output rows per lane */
#define DQNQ  4
#define DQMQ  8
#define DQNC  32                                  /* assignments per block */

struct DqStage {
    int2  w[DQBLK * 4 * DQROW];                   /* [kstep][row], 8 int8 each (ds_read_b64) */
    int2  a[DQBLK * 4 * DQNC];                    /* [kstep][column], 8 int8 each */
    float wd[DQBLK * DQROW];                      /* per-32-block weight scales */
    float xd[DQBLK * DQNC];                       /* per-32-block activation scales */
};

// DQKC values of every one of the block's DQROW rows as int8, staged as four int2 units per 32-value block
__device__ __forceinline__ void dqstage_w(DqStage & S, uint tid, const uchar * wb, uint row0, uint nrows,
                                          uint row_bytes, uint wtype, uint k0, uint K) {
    const int2 zero = make_int2(0, 0);
    for (int t = tid; t < DQROW * DQBLK; t += DQPT) {
        const uint R = (uint) t / DQBLK, blk = (uint) t % DQBLK;
        const uint r = row0 + R, k = k0 + blk * 32;
        const bool ok = r < nrows && k + 32 <= K;
        if (ok) {
            const uchar * wrow = wb + (ulong) r * row_bytes;
            __attribute__((aligned(16))) signed char q[32];
            S.wd[blk * DQROW + R] = dq8_block(wrow, wtype, k, q);
            #pragma unroll
            for (int st = 0; st < 4; st++)
                S.w[(blk * 4 + st) * DQROW + R] = *(const int2 *) (q + 8 * st);
        } else {
            S.wd[blk * DQROW + R] = 0.0f;
            #pragma unroll
            for (int st = 0; st < 4; st++)
                S.w[(blk * 4 + st) * DQROW + R] = zero;
        }
    }
}

// DQKC values of every live assignment column as int8, single-pass float4 loads + int2 LDS stores
__device__ __forceinline__ void dqstage_x(DqStage & S, uint tid, const float * base, uint stride, uint koff,
                                          uint live, const uint * perm, uint as0) {
    const int2 zero = make_int2(0, 0);
    for (int t = tid; t < DQNC * DQBLK; t += DQPT) {
        const uint col = (uint) t / DQBLK, blk = (uint) t % DQBLK;
        const uint kk = blk * 32;
        if (col < live) {
            const uint src = perm ? perm[as0 + col] : as0 + col;
            const float4 * x4 = (const float4 *) (base + (ulong) src * stride + koff + kk);
            float4 v[8];
            float mx = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                v[i] = x4[i];
                mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
            }
            const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
            S.xd[blk * DQNC + col] = mx > 0.0f ? mx / 127.0f : 0.0f;
            #pragma unroll
            for (int st = 0; st < 4; st++)
                S.a[(blk * 4 + st) * DQNC + col] = make_int2(dq_pack4_i8(v[2 * st], inv), dq_pack4_i8(v[2 * st + 1], inv));
        } else {
            S.xd[blk * DQNC + col] = 0.0f;
            #pragma unroll
            for (int st = 0; st < 4; st++)
                S.a[(blk * 4 + st) * DQNC + col] = zero;
        }
    }
}

// NCOL = the lane's live 8-column groups; int2 LDS loads (ds_read_b64), <=121 VGPRs
template <int NCOL>
__device__ __forceinline__ void dq_tile(const DqStage & S, uint nloc0, uint mloc0, float acc[DQNP][4]) {
    #pragma unroll 1
    for (int blk = 0; blk < DQBLK; blk++) {
        int is[DQNP][NCOL];
        #pragma unroll
        for (int i = 0; i < DQNP; i++) for (int j = 0; j < NCOL; j++) is[i][j] = 0;
        #pragma unroll 1
        for (int st = 0; st < 4; st++) {
            const uint ks = blk * 4 + st;
            int2 av[NCOL];
            #pragma unroll
            for (int j = 0; j < NCOL; j++) av[j] = S.a[ks * DQNC + mloc0 + DQMQ * j];
            #pragma unroll
            for (int i = 0; i < DQNP; i++) {
                const int2 wv = S.w[ks * DQROW + nloc0 + DQNQ * i];
                #pragma unroll
                for (int j = 0; j < NCOL; j++)
                    is[i][j] = sdot4i(wv.x, av[j].x, sdot4i(wv.y, av[j].y, is[i][j]));
            }
        }
        #pragma unroll
        for (int i = 0; i < DQNP; i++) {
            const float wd = S.wd[blk * DQROW + nloc0 + DQNQ * i];
            #pragma unroll
            for (int j = 0; j < NCOL; j++) acc[i][j] += (float) is[i][j] * wd * S.xd[blk * DQNC + mloc0 + DQMQ * j];
        }
    }
}

extern "C" __global__ void __launch_bounds__(DQPT, 2) k_moe_down_q(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    float * A = (float *)__b2;
    const signed char * Q = (const signed char *) __b3;
    const float * QS = (const float *) __b4;
    const MoeGemmArgs & a = *(const MoeGemmArgs *)__b5;
    __shared__ DqStage S;

    const uint ntiles = as_type<uint>(A[a.ntiles_off]);
    if (blockIdx.y >= ntiles) return;
    const uint * tl = (const uint *) (A + a.tiles_off) + blockIdx.y * 4;
    const uint e = tl[0], as0 = tl[1], cnt = tl[2];
    const uint * perm = a.gather ? (const uint *) (A + a.perm_off) : nullptr;
    const uint tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const uint nq = lane % DQNQ, mq = lane / DQNQ;
    const uint nloc0 = wave * (DQNQ * DQNP) + nq, mloc0 = mq;
    const uint row0 = blockIdx.x * DQROW;
    const uchar * ebase = (const uchar *) (ulong(a.w_hi) << 32 | a.w_lo) + (ulong) e * a.expert_bytes;
    const uint live = cnt < DQNC ? cnt : DQNC;

    float acc[DQNP][4];
    #pragma unroll
    for (int i = 0; i < DQNP; i++) for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;

    for (uint k0 = 0; k0 < a.K; k0 += DQKC) {
        dqstage_w(S, tid, ebase, row0, a.nrows, a.row_bytes, a.wtype, k0, a.K);
        if (a.pad != 0) pstage_xq2<DQNC, DQPT>(S, tid, Q, QS, a.K, k0, live, perm, as0);
        else dqstage_x(S, tid, A + a.x_off, a.K, k0, live, perm, as0);
        __syncthreads();
        if (mloc0 < live) {
            const uint g = cgroups(live);
            if (g >= 4) dq_tile<4>(S, nloc0, mloc0, acc);
            else if (g == 3) dq_tile<3>(S, nloc0, mloc0, acc);
            else if (g == 2) dq_tile<2>(S, nloc0, mloc0, acc);
            else dq_tile<1>(S, nloc0, mloc0, acc);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < DQNP; i++) {
        const uint col = row0 + nloc0 + DQNQ * i;
        if (col >= a.nrows) continue;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint m = mloc0 + DQMQ * j;
            if (m < cnt) A[a.out_off + (ulong) (as0 + m) * a.ldo + col] = acc[i][j];
        }
    }
}

// --------------------------------------------------------------------------------- k_moe_down_q10
// 64-assignment MoE down GEMM (128 output rows x 64 assignments, 256 threads = 8 waves, 13.5 KiB LDS
// sharing b.tiles_gu with k_moe_gemm_q10 when T >= 384). Single-pass int2 LDS loads (ds_read_b64).
template <int NCOL>
__device__ __forceinline__ void dq10_tile(const PfStage10 & S, uint nloc0, uint mloc0, float acc[DQNP][4]) {
    #pragma unroll 1
    for (int blk = 0; blk < PBLK; blk++) {
        int is[DQNP][NCOL];
        #pragma unroll
        for (int i = 0; i < DQNP; i++) for (int j = 0; j < NCOL; j++) is[i][j] = 0;
        #pragma unroll 1
        for (int st = 0; st < 4; st++) {
            const uint ks = blk * 4 + st;
            int2 av[NCOL];
            #pragma unroll
            for (int j = 0; j < NCOL; j++) av[j] = S.a[ks * PC10 + mloc0 + DQMQ * j];
            #pragma unroll
            for (int i = 0; i < DQNP; i++) {
                const int2 wv = S.w[ks * PNROW + nloc0 + DQNQ * i];
                #pragma unroll
                for (int j = 0; j < NCOL; j++)
                    is[i][j] = sdot4i(wv.x, av[j].x, sdot4i(wv.y, av[j].y, is[i][j]));
            }
        }
        #pragma unroll
        for (int i = 0; i < DQNP; i++) {
            const float wd = S.wd[blk * PNROW + nloc0 + DQNQ * i];
            #pragma unroll
            for (int j = 0; j < NCOL; j++) acc[i][j] += (float) is[i][j] * wd * S.xd[blk * PC10 + mloc0 + DQMQ * j];
        }
    }
}

extern "C" __global__ void __launch_bounds__(PT10, 2) k_moe_down_q10(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    float * A = (float *) __b2;
    const signed char * Q = (const signed char *) __b3;
    const float * QS = (const float *) __b4;
    const MoeGemmArgs & a = *(const MoeGemmArgs *) __b5;
    __shared__ PfStage10 S;

    const uint ntiles = as_type<uint>(A[a.ntiles_off]);
    if (blockIdx.y >= ntiles) return;
    const uint * tl = (const uint *) (A + a.tiles_off) + blockIdx.y * 4;
    const uint e = tl[0], as0 = tl[1], cnt = tl[2];
    const uint * perm = a.gather ? (const uint *) (A + a.perm_off) : nullptr;
    const uint tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const uint nq = lane % DQNQ, mq = lane / DQNQ;
    const uint nloc0 = (wave & 3) * (DQNQ * DQNP) + nq;    // 32 rows/wave x 4 waves = 128 rows per half
    const uint mloc0 = (wave >> 2) * 32 + mq;              // 32 of the 64 columns
    const uint row0 = blockIdx.x * PNROW;
    const uchar * ebase = (const uchar *) (ulong(a.w_hi) << 32 | a.w_lo) + (ulong) e * a.expert_bytes;
    const uint live = cnt < PC10 ? cnt : PC10;

    float acc[DQNP][4];
    #pragma unroll
    for (int i = 0; i < DQNP; i++) for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;

    for (uint k0 = 0; k0 < a.K; k0 += PKC8) {
        pstage_w2<PT10>(S, tid, ebase, row0, a.nrows, a.row_bytes, a.wtype, PNROW, 0, k0, a.K);
        if (a.pad != 0) pstage_xq2<PC10, PT10>(S, tid, Q, QS, a.K, k0, live, perm, as0);
        else pstage_xf2<PC10, PT10>(S, tid, A + a.x_off, a.K, k0, a.K, live, perm, as0);
        __syncthreads();
        if (mloc0 < live) {
            const uint h0 = (wave >> 2) * 32;
            const uint livh = live > h0 ? (live - h0 < 32 ? live - h0 : 32) : 0;
            const uint g = cgroups(livh);
            if (g >= 4) dq10_tile<4>(S, nloc0, mloc0, acc);
            else if (g == 3) dq10_tile<3>(S, nloc0, mloc0, acc);
            else if (g == 2) dq10_tile<2>(S, nloc0, mloc0, acc);
            else dq10_tile<1>(S, nloc0, mloc0, acc);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < DQNP; i++) {
        const uint col = row0 + nloc0 + DQNQ * i;
        if (col >= a.nrows) continue;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint m = mloc0 + DQMQ * j;
            if (m < cnt) A[a.out_off + (ulong) (as0 + m) * a.ldo + col] = acc[i][j];
        }
    }
}

// ================================================================================================
// Single-launch per-tile hybrid MoE kernels (k_moe_gu_hyb / k_moe_dn_hyb) for wide batched decode
// (B=16..64), short/medium prefill (T < GU_WIDE_MIN), and wide speculative verification.
//
// Each workgroup inspects its tile's live assignment count `cnt` (uniform across all threads):
//  - Cold tiles (cnt <= 4 for GU, cnt <= 6 for Down): zero-LDS, zero-barrier register-direct path
//    (8 lanes/row IQ4_XS for GU, 4 lanes/row NR=2 IQ4_NL for Down) with per-superblock/iter sequential
//    __shfl accumulation matching q9/down_q bit-for-bit (0.00e+00).
//  - Hot tiles (cnt = 5..32 for GU, 7..32 for Down): full LDS-tiled q9 / down_q path with 1x weight read.
// Cold and hot expert tiles execute concurrently across all 60 CUs in ONE launch with zero
// inter-pass barrier or multi-pass weight re-reads.
// ================================================================================================

extern "C" __global__ void __launch_bounds__(PT, 2) k_moe_gu_hyb(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    float * __restrict__ A = (float *) __b2;
    const signed char * __restrict__ Q = (const signed char *) __b3;
    const float * __restrict__ QS = (const float *) __b4;
    const MoeGemmArgs a = *(const MoeGemmArgs * __restrict__) __b5;
    __shared__ PfStage9 S;

    const uint ntiles = as_type<uint>(A[a.ntiles_off]);
    if (blockIdx.y >= ntiles) return;
    const uint * tl = (const uint *) (A + a.tiles_off) + blockIdx.y * 4;
    const uint e = tl[0], as0 = tl[1], cnt = tl[2];
    if (cnt == 0u) return;
    const uint * perm = a.gather ? (const uint *) (A + a.perm_off) : nullptr;
    const uint tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    const uint i0 = blockIdx.x;
    const uchar * ebase = (const uchar *) (ulong(a.w_hi) << 32 | a.w_lo) + (ulong) e * a.expert_bytes;
    const uint K = a.K, nb = K >> 5, row_bytes = a.row_bytes;
    const uint out_off = a.out_off, ldo = a.ldo, situ = a.situ;
    const float beta = a.beta, lbeta = a.lbeta;

    if (cnt <= 4u) {
        // Cold expert tile (1..4 assignments): 0 LDS ops, 0 barriers, 8 lanes/row (128B superblock fetch),
        // 4 passes x 4 pairs/wave = 16 pairs/wave = 64 gate+up pairs/WG matching grid=(FF/64, ntiles).
        // Per-superblock sequential lane accumulation via __shfl reproduces k_moe_gemm_q9's exact K order
        // (0.00e+00 bit-identical across cold & hot tiles -> exact permutation invariance at B>32!).
        const uint rg = lane >> 3, ib = lane & 7u, base_lane = rg << 3;
        const uint nsb = K >> 8;
        uint src[4];
        #pragma unroll
        for (int t = 0; t < 4; t++) src[t] = (t < (int) cnt) ? (perm ? perm[as0 + t] : as0 + t) : 0u;

        #pragma unroll 1
        for (uint rp = 0; rp < 4u; rp++) {
            const uint col = i0 * 64u + wave * 16u + rp * 4u + rg;
            const uchar * wg = ebase + (ulong) col * row_bytes;
            const uchar * wu = ebase + (ulong) (FF + col) * row_bytes;
            float accg[4] = {}, accu[4] = {};

            #pragma unroll 1
            for (uint sb = 0; sb < nsb; sb++) {
                const uint blk = (sb << 3) + ib;
                const uchar * bg = wg + sb * 136u, * bu = wu + sb * 136u;
                const uint2 hg = *(const uint2 *) bg, hu = *(const uint2 *) bu;
                const uint slg = (hg.y >> (8 * (ib >> 1))) & 0xFFu, slu = (hu.y >> (8 * (ib >> 1))) & 0xFFu;
                const int lsg = (int) (((slg >> (4 * (ib & 1))) & 0xFu) | (((hg.x >> (16 + 2 * ib)) & 3u) << 4));
                const int lsu = (int) (((slu >> (4 * (ib & 1))) & 0xFu) | (((hu.x >> (16 + 2 * ib)) & 3u) << 4));
                const float wdg = (float) as_type<h16>((ushort) (hg.x & 0xFFFFu)) * (float) (lsg - 32);
                const float wdu = (float) as_type<h16>((ushort) (hu.x & 0xFFFFu)) * (float) (lsu - 32);

                const int4 qg = *(const int4 *) (bg + 8 + 16 * ib);
                const int4 qu = *(const int4 *) (bu + 8 + 16 * ib);
                const uint * qgp = (const uint *) &qg, * qup = (const uint *) &qu;
                int wglo[4], wghi[4], wulo[4], wuhi[4];
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    wglo[i] = iq4_lut16((int) (qgp[i] & 0x0F0F0F0Fu));
                    wghi[i] = iq4_lut16((int) ((qgp[i] >> 4) & 0x0F0F0F0Fu));
                    wulo[i] = iq4_lut16((int) (qup[i] & 0x0F0F0F0Fu));
                    wuhi[i] = iq4_lut16((int) ((qup[i] >> 4) & 0x0F0F0F0Fu));
                }
                #pragma unroll
                for (int t = 0; t < 4; t++) {
                    if (t >= (int) cnt) break;
                    const int4 * xp = (const int4 *) (Q + (ulong) src[t] * K + (blk << 5));
                    const int4 x0 = xp[0], x1 = xp[1];
                    int ig = 0, iu = 0;
                    ig = sdot4i(wglo[0], x0.x, sdot4i(wglo[1], x0.y, sdot4i(wglo[2], x0.z, sdot4i(wglo[3], x0.w, ig))));
                    ig = sdot4i(wghi[0], x1.x, sdot4i(wghi[1], x1.y, sdot4i(wghi[2], x1.z, sdot4i(wghi[3], x1.w, ig))));
                    iu = sdot4i(wulo[0], x0.x, sdot4i(wulo[1], x0.y, sdot4i(wulo[2], x0.z, sdot4i(wulo[3], x0.w, iu))));
                    iu = sdot4i(wuhi[0], x1.x, sdot4i(wuhi[1], x1.y, sdot4i(wuhi[2], x1.z, sdot4i(wuhi[3], x1.w, iu))));
                    const float xd = QS[(ulong) src[t] * nb + blk];
                    const float mg = (float) ig * wdg;
                    const float mu = (float) iu * wdu;
                    #pragma unroll
                    for (int k = 0; k < 8; k++) {
                        const float xdk = __shfl(xd, base_lane + k);
                        accg[t] = __fmaf_rn(__shfl(mg, base_lane + k), xdk, accg[t]);
                        accu[t] = __fmaf_rn(__shfl(mu, base_lane + k), xdk, accu[t]);
                    }
                }
            }
            if (ib == 0) {
                #pragma unroll
                for (int t = 0; t < 4; t++) {
                    if (t >= (int) cnt) break;
                    const float gt = accg[t], up = accu[t];
                    const float act = situ
                        ? (beta * tanh(gt / beta) * sigm(gt) * (lbeta > 0 ? lbeta * tanh(up / lbeta) : up))
                        : gt;
                    A[out_off + (ulong) (as0 + t) * ldo + col] = act;
                }
            }
        }
        return;
    }

    // Hot expert tile (5..32 assignments): LDS-tiled q9 IQ4_XS pre-quantized path (1x weight read)
    const uint nq = lane % PNQ, mq = lane / PNQ;
    const uint rloc = wave * (PNQ * PNP2) + nq, mloc0 = mq;
    const uint half = PNROW / 2;
    const uint row0 = i0 * half, split = half, gap = FF - half;
    const uint live = cnt < PNCOL ? cnt : PNCOL;
    const uint nrows = a.nrows;

    float accg[PNP2][4], accu[PNP2][4];
    #pragma unroll
    for (int i = 0; i < PNP2; i++) for (int j = 0; j < 4; j++) { accg[i][j] = 0.0f; accu[i][j] = 0.0f; }

    const uint R0 = tid / PBLK, blk0 = tid % PBLK;
    const uint R1 = (tid + PT) / PBLK, blk1 = (tid + PT) % PBLK;
    const uint wrow0 = prow(R0, row0, split, gap);
    const uint wrow1 = prow(R1, row0, split, gap);
    Iq4xsBlk cur0 = pf_iq4xs_fetch(ebase, wrow0, nrows, row_bytes, 32 * blk0, K);
    Iq4xsBlk cur1 = pf_iq4xs_fetch(ebase, wrow1, nrows, row_bytes, 32 * blk1, K);

    for (uint k0 = 0; k0 < K; k0 += PKC8) {
        {
            __attribute__((aligned(16))) signed char q[32];
            const bool ok0 = wrow0 < nrows && k0 + 32 * blk0 + 32 <= K;
            S.wd[blk0 * PNROW + R0] = ok0 ? pf_iq4xs_expand(cur0, k0 + 32 * blk0, q) : 0.0f;
            #pragma unroll
            for (int st = 0; st < 4; st++) S.w[(blk0 * 4 + st) * PNROW + R0] = ok0 ? *(const int2 *) (q + 8 * st) : make_int2(0, 0);
        }
        {
            __attribute__((aligned(16))) signed char q[32];
            const bool ok1 = wrow1 < nrows && k0 + 32 * blk1 + 32 <= K;
            S.wd[blk1 * PNROW + R1] = ok1 ? pf_iq4xs_expand(cur1, k0 + 32 * blk1, q) : 0.0f;
            #pragma unroll
            for (int st = 0; st < 4; st++) S.w[(blk1 * 4 + st) * PNROW + R1] = ok1 ? *(const int2 *) (q + 8 * st) : make_int2(0, 0);
        }
        pstage_xq2<PNCOL, PT>(S, tid, Q, QS, K, k0, live, perm, as0);
        const uint kn = k0 + PKC8;
        Iq4xsBlk nxt0 = pf_iq4xs_fetch(ebase, wrow0, nrows, row_bytes, kn + 32 * blk0, K);
        Iq4xsBlk nxt1 = pf_iq4xs_fetch(ebase, wrow1, nrows, row_bytes, kn + 32 * blk1, K);
        __syncthreads();
        if (mloc0 < live) gu_tile_live<PNCOL>(S, rloc, mloc0, half, live, accg, accu);
        __syncthreads();
        cur0 = nxt0; cur1 = nxt1;
    }

    #pragma unroll
    for (int i = 0; i < PNP2; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (situ) {
                const float gt = accg[i][j], up = accu[i][j];
                accg[i][j] = beta * tanh(gt / beta) * sigm(gt) * (lbeta > 0 ? lbeta * tanh(up / lbeta) : up);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < PNP2; i++) {
        const uint R = rloc + PNQ * i;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint m = mloc0 + PMQ * j;
            if (m < cnt) A[out_off + (ulong) (as0 + m) * ldo + i0 * half + R] = accg[i][j];
        }
    }
}

extern "C" __global__ void __launch_bounds__(DQPT, 2) k_moe_dn_hyb(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    float * __restrict__ A = (float *) __b2;
    const signed char * __restrict__ Q = (const signed char *) __b3;
    const float * __restrict__ QS = (const float *) __b4;
    const MoeGemmArgs a = *(const MoeGemmArgs * __restrict__) __b5;
    __shared__ DqStage S;

    const uint ntiles = as_type<uint>(A[a.ntiles_off]);
    if (blockIdx.y >= ntiles) return;
    const uint * tl = (const uint *) (A + a.tiles_off) + blockIdx.y * 4;
    const uint e = tl[0], as0 = tl[1], cnt = tl[2];
    if (cnt == 0u) return;
    const uint * perm = a.gather ? (const uint *) (A + a.perm_off) : nullptr;
    const uint tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    const uint row0 = blockIdx.x * DQROW;
    const uchar * ebase = (const uchar *) (ulong(a.w_hi) << 32 | a.w_lo) + (ulong) e * a.expert_bytes;
    const uint K = a.K, nb = K >> 5, nrows = a.nrows, row_bytes = a.row_bytes;
    const uint out_off = a.out_off, ldo = a.ldo;

    if (cnt <= 6u) {
        // Cold expert tile (1..6 assignments): 0 LDS ops, 0 barriers, 4 lanes/row (9 exact iters over
        // K=1152), 8 waves x 2 passes x 8 groups x NR=2 = 256 rows/WG matching grid=(E/256, ntiles).
        // Per-iteration sequential 4-lane accumulation via __shfl reproduces k_moe_down_q's exact K order
        // (0.00e+00 bit-identical across cold & hot tiles -> exact permutation invariance at B>32!).
        const uint rg = lane >> 2, l4 = lane & 3u, base_lane = rg << 2;
        uint src[6];
        #pragma unroll
        for (int t = 0; t < 6; t++) src[t] = (t < (int) cnt) ? (perm ? perm[as0 + t] : as0 + t) : 0u;

        #pragma unroll 1
        for (uint rp = 0; rp < 2u; rp++) {
            const uint rbase = row0 + (wave * 16u + rp * 8u + rg) * 2u;
            if (rbase >= nrows) continue;
            float acc[2][6] = {};

            #pragma unroll 1
            for (uint b0 = 0; b0 < nb; b0 += 4u) {
                const uint blk = b0 + l4;
                int wlo[2][4], whi[2][4];
                float wd[2];
                #pragma unroll
                for (int r = 0; r < 2; r++) {
                    const uint rr = (rbase + r < nrows) ? (rbase + r) : (nrows - 1);
                    const uchar * bp = ebase + (ulong) rr * row_bytes + blk * 18u;
                    wd[r] = (rbase + r < nrows) ? (float) *(const h16 *) bp : 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        uint u; __builtin_memcpy(&u, bp + 2 + 4 * i, 4);
                        wlo[r][i] = iq4_lut16((int) (u & 0x0F0F0F0Fu));
                        whi[r][i] = iq4_lut16((int) ((u >> 4) & 0x0F0F0F0Fu));
                    }
                }
                #pragma unroll
                for (int t = 0; t < 6; t++) {
                    if (t >= (int) cnt) break;
                    const int4 * xp = (const int4 *) (Q + (ulong) src[t] * K + (blk << 5));
                    const int4 x0 = xp[0], x1 = xp[1];
                    const float xd = QS[(ulong) src[t] * nb + blk];
                    float m[2];
                    #pragma unroll
                    for (int r = 0; r < 2; r++) {
                        int is = 0;
                        is = sdot4i(wlo[r][0], x0.x, sdot4i(wlo[r][1], x0.y, sdot4i(wlo[r][2], x0.z, sdot4i(wlo[r][3], x0.w, is))));
                        is = sdot4i(whi[r][0], x1.x, sdot4i(whi[r][1], x1.y, sdot4i(whi[r][2], x1.z, sdot4i(whi[r][3], x1.w, is))));
                        m[r] = (float) is * wd[r];
                    }
                    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const float xdk = __shfl(xd, base_lane + k);
                        acc[0][t] = __fmaf_rn(__shfl(m[0], base_lane + k), xdk, acc[0][t]);
                        acc[1][t] = __fmaf_rn(__shfl(m[1], base_lane + k), xdk, acc[1][t]);
                    }
                }
            }
            if (l4 == 0) {
                #pragma unroll
                for (int r = 0; r < 2; r++) {
                    if (rbase + r >= nrows) continue;
                    #pragma unroll
                    for (int t = 0; t < 6; t++) {
                        if (t >= (int) cnt) break;
                        A[out_off + (ulong) (as0 + t) * ldo + rbase + r] = acc[r][t];
                    }
                }
            }
        }
        return;
    }

    // Hot expert tile (7..32 assignments): LDS-tiled down_q IQ4_NL pre-quantized path (1x weight read)
    const uint nq = lane % DQNQ, mq = lane / DQNQ;
    const uint nloc0 = wave * (DQNQ * DQNP) + nq, mloc0 = mq;
    const uint live = cnt < DQNC ? cnt : DQNC;

    float acc[DQNP][4];
    #pragma unroll
    for (int i = 0; i < DQNP; i++) for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;

    for (uint k0 = 0; k0 < K; k0 += DQKC) {
        dqstage_w(S, tid, ebase, row0, nrows, row_bytes, 20u, k0, K);
        pstage_xq2<DQNC, DQPT>(S, tid, Q, QS, K, k0, live, perm, as0);
        __syncthreads();
        if (mloc0 < live) {
            const uint g = cgroups(live);
            if (g >= 4) dq_tile<4>(S, nloc0, mloc0, acc);
            else if (g == 3) dq_tile<3>(S, nloc0, mloc0, acc);
            else if (g == 2) dq_tile<2>(S, nloc0, mloc0, acc);
            else dq_tile<1>(S, nloc0, mloc0, acc);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < DQNP; i++) {
        const uint col = row0 + nloc0 + DQNQ * i;
        if (col >= nrows) continue;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint m = mloc0 + DQMQ * j;
            if (m < cnt) A[out_off + (ulong) (as0 + m) * ldo + col] = acc[i][j];
        }
    }
}

// paged K/V foundation (docs/paged-kv.md): paged decode attention and dense->paged ingest.
// Hand-written like hip_attn.hip; included here so it sees the generated structs and helpers.
#include "hip_paged.hip"
