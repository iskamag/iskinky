// GENERATED snapshot: the mechanically translated Metal kernels that src/hip_dec.hip replaces.
// Taken verbatim from src/kernels.hip at commit 0568b36; symbols renamed *_base so the test can run
// both implementations on identical data. Include ../src/kernels.hip first (structs and helpers).
#pragma once

__device__ __forceinline__ void k_mv_base_impl(const uchar * W, const uchar * PB, float * A, float * CS, MvArgs & args, atomic_uint * CTR, uint tg, uint ntg, ushort sg, ushort lane) {
    __shared__ uint flag;
    uint si = 0;
    while (si + 1 < args.nseg && tg >= args.seg[si + 1].tg_start) si++;
     Seg & S = args.seg[si];
    const uint row0 = (tg - S.tg_start) * MV_ROWS + sg * MV_NR;
    if (row0 < S.nrows) {
    const ulong wbase = ulong(S.w_hi) << 32 | S.w_lo;
     const uchar * base = (S.wtype == 30) ? PB : W;
     const uchar * wp[MV_NR];
    for (int rr = 0; rr < MV_NR; rr++) wp[rr] = base + wbase + (ulong) min(row0 + rr, S.nrows - 1) * S.row_bytes;
    float sumf[MV_NR] = {0, 0};
     const float * x = A + S.in_off;
    if (S.wtype == 12) dot_q4k<MV_NR>(wp, S.K / 256, x, lane, sumf);
    else if (S.wtype == 14) dot_q6k<MV_NR>(wp, S.K / 256, x, lane, sumf);
    else dot_bf16<MV_NR>(wp, S.K, x, lane, sumf);
    if (S.epi == 2) {
        const float y0 = simd_sum(sumf[0]);
        const float y1 = simd_sum(sumf[1]);
        if (lane == 0) {
             h16 * oh = ( h16 *) (A + S.out_off);
            if (row0 + 1 < S.nrows) *( v2h *) (oh + row0) = mk_v2h(h16(y0), h16(y1));
            else oh[row0] = h16(y0);
        }
    } else {
        for (int rr = 0; rr < MV_NR; rr++) {
            const float y = simd_sum(sumf[rr]);
            if (lane == 0 && row0 + rr < S.nrows) mv_epilogue(S, row0 + rr, y, A, CS, PB);
        }
    }
    }
    if (args.post == 1 && last_tg(CTR + args.ctr, ntg, sg * 32 + lane, &flag) && sg == 0)
        topk_sg(A, PB, args.seg[0].out_off, args.bias_off, args.sel_off, args.wscale, lane);
}

extern "C" __global__ void k_mv_base(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7) {
    const uchar * W = (const uchar *)__b0;
    const uchar * PB = (const uchar *)__b1;
    float * A = (float *)__b2;
    float * CS = (float *)__b4;
    MvArgs & args = *(MvArgs *)__b5;
    atomic_uint * CTR = (atomic_uint *)__b7;
    uint tg = blockIdx.x;
    uint ntg = gridDim.x;
    ushort sg = ((ushort)(threadIdx.x >> 5));
    ushort lane = ((ushort)(threadIdx.x & 31));
    k_mv_base_impl(W, PB, A, CS, args, CTR, tg, ntg, sg, lane);
}

__device__ __forceinline__ void k_moe_gu_base_impl(const uchar * W, const uchar * PB, float * A, MoeArgs & a, v2u tgp, ushort sg, ushort lane) {
    const uint k = tgp.y;
    const int e = (int) A[a.sel_off + k];
    const uint i = tgp.x * GU_NSG + sg;
    const ulong base = (ulong(a.gu_hi) << 32 | a.gu_lo) + (ulong) e * a.gu_expert_bytes;
     const uchar * wp[2] = { (const uchar *)base + (ulong) i * a.gu_row_bytes, (const uchar *)base + (ulong) (FF + i) * a.gu_row_bytes };
    float sumf[2] = {0, 0};
    dot_q4k<2>(wp, E / 256, A + a.x_off, lane, sumf);
    const float gt = simd_sum(sumf[0]), up = simd_sum(sumf[1]);
    if (lane == 0) {
        const float act = a.beta * tanh(gt / a.beta) * sigm(gt) * (a.lbeta > 0 ? a.lbeta * tanh(up / a.lbeta) : up);
        A[a.act_off + k * FF + i] = act;
    }
}

extern "C" __global__ void k_moe_gu_base(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const uchar * W = (const uchar *)__b0;
    const uchar * PB = (const uchar *)__b1;
    float * A = (float *)__b2;
    MoeArgs & a = *(MoeArgs *)__b5;
    v2u tgp = mk_v2u(blockIdx.x, blockIdx.y);
    ushort sg = ((ushort)(threadIdx.x >> 5));
    ushort lane = ((ushort)(threadIdx.x & 31));
    k_moe_gu_base_impl(W, PB, A, a, tgp, sg, lane);
}

__device__ __forceinline__ void k_moe_down_base_impl(const uchar * W, const uchar * PB, float * A, float * CS, MoeArgs & a, uint tg, ushort sg, ushort lane) {
    const uint row0 = (tg * DN_NSG + sg) * DN_NR;
    const ulong base = ulong(a.dn_hi) << 32 | a.dn_lo;
    float acc[DN_NR] = {0, 0};
    for (int s = 0; s < 9; s++) {
        const int f = lane + 32 * s, k = f / 36, b = f % 36;
         const v4f * x4 = ( const v4f *) (A + a.act_off + k * FF + b * 32);
        v4f xv[8];
        for (int i = 0; i < 8; i++) xv[i] = x4[i];
        const int e = (int) A[a.sel_off + k];
        down_rows<DN_NR>((const uchar *)base + (ulong) e * a.dn_expert_bytes, row0, a.dn_row_bytes, a.dn_type, b, xv, A[a.sel_off + TOPK + k], acc);
    }
    for (int rr = 0; rr < DN_NR; rr++) {
        const float y = simd_sum(acc[rr]);
        if (lane == 0) {
            const uint row = row0 + rr;
             float * h = CS + a.cs_off + row * 3;
             const float * w = ( const float *) (PB + a.convw_off) + row * 4;
            const float h0 = h[0], h1 = h[1], h2 = h[2];
            const float conv = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * y;
            h[0] = h1; h[1] = h2; h[2] = y;
            A[a.out_off + row] = A[a.res_off + row] + (y + conv) * 0.4472135954999579f;
        }
    }
}

extern "C" __global__ void k_moe_down_base(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const uchar * W = (const uchar *)__b0;
    const uchar * PB = (const uchar *)__b1;
    float * A = (float *)__b2;
    float * CS = (float *)__b4;
    MoeArgs & a = *(MoeArgs *)__b5;
    uint tg = blockIdx.x;
    ushort sg = ((ushort)(threadIdx.x >> 5));
    ushort lane = ((ushort)(threadIdx.x & 31));
    k_moe_down_base_impl(W, PB, A, CS, a, tg, sg, lane);
}
