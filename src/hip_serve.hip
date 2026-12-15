// Multi-stream serving kernels (docs/multi-stream.md, Phase 3c):
//   1. Packed prefill (scalar HIP, AoS conv state, fp16 and -DKV8):
//        k_packed_kvprep_b, k_packed_postconv_b, k_packed_state_upd, k_attn_b_packed
//      Bit-exact against single-stream paged prefill (k_kvprep_paged_b, k_postconv_b,
//      k_state_upd, k_attn_b_paged).
//   2. Batched GPU argmax & top-k/top-p sampling:
//        k_argmax_b1, k_argmax_b2, k_topk_b, k_sample_topk_b
//      Eliminates full-logits D2H transfer during multi-stream decoding.
//
// Included at the end of src/hip_paged.hip (and registered in build.rs rerun-if-changed).
#ifndef HIP_SERVE_HIP
#define HIP_SERVE_HIP

// ------------------------------------------------------------------------------------------------
// 1. Packed multi-sequence prefill (AoS CS, paged KV)
//
// Packed metadata buffer `META` (uint32 array):
//   tok_seg[t]   at tok_seg_off   : segment index s in [0..n_segs) for packed token t in [0..T)
//   seg_seq[s]   at seg_seq_off   : stream slot index seq in [0..streams)
//   seg_t0[s]    at seg_t0_off    : first packed token index of segment s
//   seg_len[s]   at seg_len_off   : number of tokens in segment s
//   seg_p0[s]    at seg_p0_off    : logical start position in sequence seg_seq[s]
//   qtiles[tile] at qtiles_off    : 4 uints { seq, t0_in_batch, pfirst, nq } (1 <= nq <= AQT=8)

struct PackedKvPrepArgs {
    KvPrepArgs a;        // a.cs_off = slot * NCH * 3 (offset within one stream's AoS CS)
    uint n_pages, slot, pt_wrap, cs_stride;
    uint pt_base, pt_stride;
    uint tok_seg_off, seg_seq_off, seg_t0_off, seg_p0_off;
    uint pad0, pad1;
};

// INK_LOOP_KV `l02` packed prefill: the late reader's prep overwrites the owner's chunk rows, so
// save them before the pass and put them back after it. One entry per (slot, K or V); a token index t
// maps to (seq, pos) through the same META the packed prep reads. `dst[e]` is the byte offset of the
// first token's row; the row for (t, g) is `dst[e] + (t * NKV + g) * row_bytes`.
struct PackedKvBakArgs {
    uint dir, n_pages, pt_wrap, pt_base, pt_stride;
    uint tok_seg_off, seg_seq_off, seg_t0_off, seg_p0_off;
    uint n_entries, row_bytes;
    uint slot[24];
    uint dst[24];
};

extern "C" __global__ void k_loopkv_bak_packed(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
    void * __b5, void * __b6, void * __b7, void * __b8, void * __b9)
{
    kv_t * P = (kv_t *) __b3;
    const PackedKvBakArgs & a = *(const PackedKvBakArgs *) __b5;
    uchar * BAK = (uchar *) __b6;
    const uint * ptab = (const uint *) __b8;
    const uint * META = (const uint *) __b9;
    const uint t = blockIdx.x, g = blockIdx.y, e = blockIdx.z;
    if (e >= a.n_entries) return;
    const uint s = META[a.tok_seg_off + t];
    const uint seq = META[a.seg_seq_off + s];
    const uint pos = (META[a.seg_p0_off + s] & 0x7fffffffu) + (t - META[a.seg_t0_off + s]);
    const uint which = e & 1u, slot = a.slot[e];
    const uint * pt = ptab + a.pt_base + seq * a.pt_stride;
    const uint page = pos / KV_PAGE, off = pos % KV_PAGE;
    const uint pid = pt[pg_index(page, a.pt_wrap)];
    const ulong row = (((ulong) slot * a.n_pages + pid) * 2 * NKV + which * NKV + g) * (ulong) (KV_PAGE * HD) + (ulong) off * HD;
    uchar * p = (uchar *) (P + row);
    uchar * b = BAK + (ulong) a.dst[e] + (ulong) (t * NKV + g) * a.row_bytes;
    for (uint i = threadIdx.x; i < a.row_bytes; i += blockDim.x)
        if (a.dir) p[i] = b[i]; else b[i] = p[i];
}

struct PackedPostConvArgs {
    ConvBArgs a;         // a.cs_off = slot * NCH * 3 + branch_off
    uint cs_stride, tok_seg_off, seg_seq_off, seg_t0_off;
};

struct PackedStateArgs {
    StateArgs a;         // a.cs_off = slot * NCH * 3 + branch_off
    uint cs_stride, seg_seq_off, seg_t0_off, seg_len_off;
};

struct PackedBAttnArgs {
    AttnBArgs a;         // window, qp_off, rp_off, sink_off, gate_off, out_off, relbias_w, ghalf, kpos0
    uint n_pages, slot, pt_wrap, pad0;       // pad0: META offset of the per-tile SWA key floor (0: none)
    uint pt_base, pt_stride, qtiles_off, sel_off0;   // sel_off0: META offset of the per-tile page-set list offset (0: none)
    uint nkeys0, pad[3];                     // nkeys0: META offset of the per-tile page-set key count
    // fused per-row ProtoMem fold of a listed tile: `pf.seq_or_fold0` is `fold0`, the META offset of
    // the per-tile fold words (`AT_PF_NONE` = the tile folds nothing; 0 = off), `pf.list_stride == 0` disables
    ProtoFoldArgs pf;
};

// Resolve the fused per-row fold of packed tile `tile` of stream `seq` (`raw_sel` carries bit 31).
__device__ __forceinline__ const ProtoFold * at_packed_b_fold(
    const PackedBAttnArgs & pa, uint raw_sel, uint seq, uint tile, uint g, const uint * META, ProtoFold & pfd
) {
    if (pa.pf.seq_or_fold0 == 0u || (raw_sel & 0x80000000u) == 0u || pa.pf.list_stride == 0u) return nullptr;
    ProtoFoldSrc s = AT_PROTO_FOLD_SRC(pa);
    s.word = META[pa.pf.seq_or_fold0 + tile];
    const ulong head = ((ulong) seq * pa.pf.n_slots + pa.slot) * NKV + g;
    if (!at_proto_fold_init(s, head, pa.slot, g, (raw_sel & 0x7FFFFFFFu) / pa.pf.list_stride, pfd)) return nullptr;
    return &pfd;
}

// Packed K/V prep: k_kvprep_paged_b_impl with per-token sequence lookup from META (slot 9) and
// shared page-table buffer PT (slot 8). Bit-exact against k_kvprep_paged_b for both fp16 and -DKV8.
extern "C" __global__ void k_packed_kvprep_b(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
    void * __b5, void * __b6, void * __b7, void * __b8, void * __b9)
{
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    kv_t * KV = (kv_t *) __b3;
    float * CS = (float *) __b4;
    const PackedKvPrepArgs & pa = *(const PackedKvPrepArgs *) __b5;
    const KvPrepArgs & a = pa.a;
    const uint * ptab = (const uint *) __b8;
    const uint * META = (const uint *) __b9;

    __shared__ float red[4][8];
    const uint t = blockIdx.x, g = blockIdx.y;
    const ushort tid = (ushort) threadIdx.x;
    const ushort sg = (ushort) (threadIdx.x >> 5), lane = (ushort) (threadIdx.x & 31);
    // HIPCC/gfx1030 picks a schedule for this kernel that can store outside the KV pool.
    // Reading n_pages once more before the work keeps that schedule from being selected;
    // the branch is unreachable because a page pool never has this entry count.
    if (pa.n_pages == 0xdeadbeefu) { return; }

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
        const float s5 = simd_max(fabs(kv[0])), s6 = simd_max(fabs(kv[1]));
        if (lane == 0) { red[sg][0] = s0; red[sg][1] = s1; red[sg][2] = s2; red[sg][3] = s3; red[sg][4] = s4; red[sg][5] = s5; red[sg][6] = s6; }
    }
    threadgroup_barrier(0);
    float tot[5];
    for (int i = 0; i < 5; i++) tot[i] = red[0][i] + red[1][i] + red[2][i] + red[3][i];
    for (int h = 0; h < 3; h++) {
        const float f = clamp(QK_CLIP / (sqrt(tot[h]) + 1e-6f), 0.0f, 1.0f) * tau * 0.08838834764831845f;
        if (a.qhalf & 1) ((h16 *) (A + a.qp_off))[t * (NH * HD) + (g * 3 + h) * HD + tid] = h16(q[h] * f);
        else A[a.qp_off + t * (NH * HD) + (g * 3 + h) * HD + tid] = q[h] * f;
    }
    if (tid < 48) A[a.rp_off + t * (NH * NREL) + (g * 3 + tid / 16) * NREL + tid % 16] = r * clamp(REL_CLIP / (sqrt(rn) + 1e-6f), 0.0f, 1.0f) * tau;
    if (a.is_full && skip_full) return;
    const float kf = clamp(QK_CLIP / (sqrt(tot[3]) + 1e-6f), 0.0f, 1.0f), vf = rsqrt(tot[4] / HD + 1e-6f);
    const float k = kv[0] * kf, v = kv[1] * vf;
    const uint page = pos / KV_PAGE, off = pos % KV_PAGE;
    const uint pid = pt[pg_index(page, pa.pt_wrap)];
    const ulong base = (((ulong) pa.slot * pa.n_pages + pid) * 2 * NKV + g) * (ulong) (KV_PAGE * HD) + (ulong) off * HD;
#ifdef KV8
    const uint ck = kv_code(max(max(red[0][5], red[1][5]), max(red[2][5], red[3][5])) * kf);
    const uint cv = kv_code(max(max(red[0][6], red[1][6]), max(red[2][6], red[3][6])) * vf);
    KV[base + tid] = (kv_t) (int) kv_quant(k, kv_scale(ck), ck, tid);
    KV[base + NKV * (KV_PAGE * HD) + tid] = (kv_t) (int) kv_quant(v, kv_scale(cv), cv, tid);
#else
    KV[base + tid] = h16(k);
    KV[base + NKV * (KV_PAGE * HD) + tid] = h16(v);
#endif
}

// Packed post-conv (+ optional residual): k_postconv_b_impl with per-token sequence boundary and
// AoS conv state lookup from META (slot 8). Grid: (E/256, T, 1), block 256.
extern "C" __global__ void k_packed_postconv_b(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
    void * __b5, void * __b6, void * __b7, void * __b8)
{
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    float * CS = (float *) __b4;
    const PackedPostConvArgs & pa = *(const PackedPostConvArgs *) __b5;
    const ConvBArgs & a = pa.a;
    const uint * META = (const uint *) __b8;

    const uint t = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    const uint s = META[pa.tok_seg_off + t];
    const uint seq = META[pa.seg_seq_off + s];
    const uint st0 = META[pa.seg_t0_off + s];
    const int lt = (int) (t - st0);
    const float * h = CS + seq * pa.cs_stride + a.cs_off + c * 3;
    const float * w = (const float *) (PB + a.convw_off) + c * 4;
    float x[4];
    for (int j = 0; j < 4; j++) {
        const int ltt = lt - 3 + j;
        x[j] = ltt >= 0 ? A[a.y_off + (uint) ((int) t - 3 + j) * a.ldy + c] : h[3 + ltt];
    }
    const float o = (x[3] + w[0] * x[0] + w[1] * x[1] + w[2] * x[2] + w[3] * x[3]) * 0.4472135954999579f;
    A[a.out_off + t * E + c] = (a.has_res ? A[a.res_off + t * E + c] : 0.0f) + o;
}

// Packed conv-state update: k_state_upd_impl per segment in blockIdx.y, reading segment bounds
// from META (slot 8). Grid: (ceil(nch/256), n_segs, 1), block 256.
extern "C" __global__ void k_packed_state_upd(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
    void * __b5, void * __b6, void * __b7, void * __b8)
{
    float * A = (float *) __b2;
    float * CS = (float *) __b4;
    const PackedStateArgs & pa = *(const PackedStateArgs *) __b5;
    const StateArgs & a = pa.a;
    const uint * META = (const uint *) __b8;

    const uint c = blockIdx.x * 256 + threadIdx.x;
    if (c >= a.nch) return;
    const uint s = blockIdx.y;
    const uint seq = META[pa.seg_seq_off + s];
    const uint st0 = META[pa.seg_t0_off + s];
    const uint len = META[pa.seg_len_off + s];
    if (len == 0) return;
    float * h = CS + seq * pa.cs_stride + a.cs_off + c * 3;
    float v[3];
    for (int j = 0; j < 3; j++) {
        const int idx = (int) len + j;
        v[j] = idx >= 3 ? A[a.x_off + (st0 + (uint) (idx - 3)) * a.ldx + c] : h[idx];
    }
    h[0] = v[0]; h[1] = v[1]; h[2] = v[2];
}

// Packed prefill attention over paged K/V: one 8-token query tile per blockIdx.x (each tile belongs
// to a single sequence), the same tile as k_attn_b_paged, so bit-identical for fp16 and -DKV8. A tile
// whose stream has a listed page set (per-tile META: list offset into slot 7, key count) takes the
// LISTED instantiation. Grid: (n_qtiles, NKV, 1), block 128.
extern "C" __global__ void k_attn_b_packed(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
    void * __b5, void * __b6, void * __b7, void * __b8, void * __b9)
{
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    kv_t * KV = (kv_t *) __b3;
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
    const uint raw_sel = pa.sel_off0 ? META[pa.sel_off0 + blockIdx.x] : 0u;
    ProtoFold pfd;
    pb.pf = at_packed_b_fold(pa, raw_sel, seq, blockIdx.x, blockIdx.y, META, pfd);
    k_attn_b_tile_dispatch<AQT, 128, ROWS_PAGED>(PB, A, KV, pa.a, blockIdx.y, t0, nq, pfirst, (ushort) threadIdx.x, &pb, min_kpos);
}

// 16-query-token packed prefill attention (256 threads = 8 waves, halves K/V global loads & dequant; bit-identical!)
extern "C" __global__ void __launch_bounds__(256, 1) k_attn_b_packed16(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
    void * __b5, void * __b6, void * __b7, void * __b8, void * __b9)
{
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    kv_t * KV = (kv_t *) __b3;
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
    const uint raw_sel = pa.sel_off0 ? META[pa.sel_off0 + blockIdx.x] : 0u;
    ProtoFold pfd;
    pb.pf = at_packed_b_fold(pa, raw_sel, seq, blockIdx.x, blockIdx.y, META, pfd);
    k_attn_b_tile_dispatch<16, 256, ROWS_PAGED>(PB, A, KV, pa.a, blockIdx.y, t0, nq, pfirst, (ushort) threadIdx.x, &pb, min_kpos);
}

// ------------------------------------------------------------------------------------------------
// 2. Batched GPU argmax & exact top-k/top-p sampler
//
// Avoids pulling n_vocab fp32 logits per stream to the host. Writes selected token IDs directly
// into each stream's TOKS slot (`out_idx[b]`) and optionally into a compact trailing slice
// (`compact_off + b`) so the host reads all B emitted tokens in one B*4-byte transfer.

struct ArgmaxBatchArgs {
    uint logits_off, n, part_off, nparts;
    uint tstride, ntok, compact_off, pad;
    uint out_idx[64];
};

// Stage 1: grid (nparts, ntok, 1), block 1024 (32 waves). Exact same reduction & tie-break as k_argmax1.
extern "C" __global__ void k_argmax_b1(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5)
{
    float * A = (float *) __b2;
    const ArgmaxBatchArgs & a = *(const ArgmaxBatchArgs *) __b5;
    const uint p = blockIdx.x, b = blockIdx.y;
    const ushort tid = (ushort) threadIdx.x, sg = (ushort) (threadIdx.x >> 5), lane = (ushort) (threadIdx.x & 31);
    __shared__ float sv[32];
    __shared__ uint si[32];
    const float * lg = A + (ulong) b * a.tstride + a.logits_off;
    float best = -INFINITY;
    uint idx = 0x7fffffffu;
    for (uint i = p * 1024 + tid; i < a.n; i += a.nparts * 1024) {
        const float v = lg[i];
        if (v > best || (v == best && i < idx)) { best = v; idx = i; }
    }
    const float m = simd_max(best);
    const uint c = (uint) simd_min((int) (best == m ? idx : 0x7fffffffu));
    if (lane == 0) { sv[sg] = m; si[sg] = c; }
    threadgroup_barrier(0);
    if (sg == 0) {
        const float v = sv[lane];
        const uint ii = si[lane];
        const float m2 = simd_max(v);
        const uint c2 = (uint) simd_min((int) (v == m2 ? ii : 0x7fffffffu));
        if (lane == 0) {
            float * out = A + (ulong) b * a.tstride + a.part_off;
            out[2 * p] = m2;
            out[2 * p + 1] = as_type<float>(c2);
        }
    }
}

// Stage 2: grid (ntok, 1, 1), block 32. Reduces `nparts` partials and writes token ID to TOKS.
extern "C" __global__ void k_argmax_b2(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6)
{
    float * A = (float *) __b2;
    const ArgmaxBatchArgs & a = *(const ArgmaxBatchArgs *) __b5;
    int * toks = (int *) __b6;
    const uint b = blockIdx.x;
    const ushort lane = (ushort) (threadIdx.x & 31);
    const float * pt = A + (ulong) b * a.tstride + a.part_off;
    float best = -INFINITY;
    uint idx = 0x7fffffffu;
    for (uint i = lane; i < a.nparts; i += 32) {
        const float v = pt[2 * i];
        const uint ii = as_type<uint>(pt[2 * i + 1]);
        if (v > best || (v == best && ii < idx)) { best = v; idx = ii; }
    }
    const float m = simd_max(best);
    const uint c = (uint) simd_min((int) (best == m ? idx : 0x7fffffffu));
    if (lane == 0) {
        toks[a.out_idx[b]] = (int) c;
        if (a.compact_off != 0xFFFFFFFFu) toks[a.compact_off + b] = (int) c;
    }
}

// Order-preserving float -> uint32 key (NaN mapped to 0 so it sorts below -INFINITY).
__device__ __forceinline__ uint f32_to_ord(float x) {
    if (x != x) return 0u;
    const uint u = as_type<uint>(x);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

#define SAMPLE_MAX_K 128u

struct TopkLogitsBArgs {
    uint logits_off, n, topk_off, tstride;
    uint ntok, pad0, pad1, pad2;
    uint top_k[64];
};

// Exact top-K selection over n_vocab fp32 logits per stream using 4-pass radix histogram (exact
// 32-bit threshold) + 256-element bitonic sort in LDS. Grid: (ntok, 1, 1), block 256.
// Writes K values at `topk_off + 0..K` and K token IDs (bitcast u32) at `topk_off + 128..128+K`
// inside each stream's arena slice (`b * tstride`).
extern "C" __global__ void k_topk_logits_b(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5)
{
    float * A = (float *) __b2;
    const TopkLogitsBArgs & a = *(const TopkLogitsBArgs *) __b5;
    const uint b = blockIdx.x;
    const ushort tid = (ushort) threadIdx.x;
    const uint K = min(max(a.top_k[b], 1u), SAMPLE_MAX_K);
    const float * lg = A + (ulong) b * a.tstride + a.logits_off;

    __shared__ uint hist[256];
    __shared__ uint s_prefix, s_rem, ncand;
    __shared__ float cv[256];
    __shared__ uint ci[256];

    if (tid == 0) { s_prefix = 0u; s_rem = K; }
    threadgroup_barrier(0);

    // 4-pass radix selection finds the exact 32-bit ordinal of the K-th largest logit.
    for (int pass = 0; pass < 4; pass++) {
        const uint shift = (uint) (24 - pass * 8);
        const uint pref = s_prefix;
        hist[tid] = 0u;
        threadgroup_barrier(0);
        for (uint i = tid; i < a.n; i += 256) {
            const uint u = f32_to_ord(lg[i]);
            if (pass == 0 || (u >> (shift + 8u)) == pref) {
                atomicAdd(&hist[(u >> shift) & 255u], 1u);
            }
        }
        threadgroup_barrier(0);
        if (tid == 0) {
            uint acc = 0u, cb = 0u;
            for (int bi = 255; bi >= 0; bi--) {
                const uint c = hist[bi];
                if (acc + c >= s_rem) { cb = (uint) bi; break; }
                acc += c;
            }
            s_prefix = (pref << 8u) | cb;
            s_rem -= acc;
        }
        threadgroup_barrier(0);
    }

    const uint thresh32 = s_prefix;
    if (tid == 0) ncand = 0u;
    threadgroup_barrier(0);

    // Strictly greater than thresh32: mathematically guaranteed < K <= 128 elements.
    for (uint i = tid; i < a.n; i += 256) {
        const float v = lg[i];
        if (f32_to_ord(v) > thresh32) {
            const uint p = atomicAdd(&ncand, 1u);
            if (p < 256u) { cv[p] = v; ci[p] = i; }
        }
    }
    threadgroup_barrier(0);

    // Equal to thresh32: scan in ascending 256-token chunks so lowest token IDs are collected first
    // even if > 256 exact bit-equal ties exist.
    for (uint base = 0; base < a.n; base += 256) {
        if (ncand >= 256u) break;
        const uint i = base + tid;
        if (i < a.n) {
            const float v = lg[i];
            if (f32_to_ord(v) == thresh32) {
                const uint p = atomicAdd(&ncand, 1u);
                if (p < 256u) { cv[p] = v; ci[p] = i; }
            }
        }
        threadgroup_barrier(0);
    }

    const uint n = min(ncand, 256u);
    if (tid >= n) { cv[tid] = -INFINITY; ci[tid] = 0x7fffffffu; }
    threadgroup_barrier(0);

    // Bitonic sort descending by value, ascending by token ID on tie.
    for (uint k = 2; k <= 256; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            const uint ixj = tid ^ j;
            if (ixj > tid) {
                const bool asc = ((tid & k) == 0);
                const float va = cv[tid], vb = cv[ixj];
                const uint ia = ci[tid], ib = ci[ixj];
                const bool a_better = (va > vb) || (va == vb && ia < ib);
                if (asc ? !a_better : a_better) {
                    cv[tid] = vb; ci[tid] = ib;
                    cv[ixj] = va; ci[ixj] = ia;
                }
            }
            threadgroup_barrier(0);
        }
    }

    // pad0 != 0: compact packed rows `A + topk_off + b * (2 * SAMPLE_MAX_K)` for multi-chunk
    // wide speculative verify (160 rows -> 160 KiB instead of 160 MiB full-vocab logits!).
    float * tk = a.pad0
        ? (A + a.topk_off + (ulong) b * (2u * SAMPLE_MAX_K))
        : (A + (ulong) b * a.tstride + a.topk_off);
    if (tid < K) {
        tk[tid] = cv[tid];
        tk[SAMPLE_MAX_K + tid] = as_type<float>(ci[tid]);
    }
}

struct SampleStream {
    float temp, top_p;
    uint top_k, out_idx, rng_idx, pad;
};

struct SampleBatchArgs {
    uint topk_off, tstride, ntok, compact_off;
    float softcap;
    uint pad0, pad1, pad2;
    SampleStream s[32];
};

// Per-stream top-k/top-p sampling (or greedy when temp <= 0) matching src/sampler.rs SplitMix64.
// Slots: __b2 = A, __b5 = args, __b6 = TOKS, __b8 = RNG (ulong[]). Grid: (ntok, 1, 1), block 128.
extern "C" __global__ void k_sample_topk_b(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
    void * __b5, void * __b6, void * __b7, void * __b8)
{
    float * A = (float *) __b2;
    const SampleBatchArgs & a = *(const SampleBatchArgs *) __b5;
    int * toks = (int *) __b6;
    ulong * rng = (ulong *) __b8;
    const uint b = blockIdx.x;
    const ushort tid = (ushort) threadIdx.x;
    const SampleStream & st = a.s[b];
    const uint K = min(max(st.top_k, 1u), SAMPLE_MAX_K);
    // `st.pad > 0` remaps compacted lazy-CD stream `b` to original row `db = st.pad - 1` in `topk` & `compact_off`.
    const uint db = (st.pad != 0u) ? (st.pad - 1u) : b;
    const float * tk = A + (ulong) db * a.tstride + a.topk_off;
    // `a.pad0 & 1`: lazy LoopCD CB #1 — skip streams with `K_head > 1` (written at `tk[256]`) so RNG
    // is NOT advanced until CB #2 finishes Soft-APC contrast on those streams!
    if ((a.pad0 & 1u) != 0u && ((const uint *) tk)[256u] > 1u) return;

    __shared__ float p[SAMPLE_MAX_K];
    __shared__ uint id[SAMPLE_MAX_K];

    if (tid < K) {
        float x = tk[tid];
        if (st.temp > 0.0f) {
            if (a.softcap > 0.0f) x = a.softcap * tanhf(x / a.softcap);
            x /= st.temp;
        }
        p[tid] = x;
        id[tid] = as_type<uint>(tk[SAMPLE_MAX_K + tid]);
    }
    threadgroup_barrier(0);

    if (tid == 0) {
        uint pick = id[0];
        if (st.temp > 0.0f && K > 1u) {
            const float mx = p[0];
            float sum = 0.0f;
            for (uint i = 0; i < K; i++) {
                p[i] = expf(p[i] - mx);
                sum += p[i];
            }
            float cum = 0.0f, total = 0.0f;
            uint n = K;
            for (uint i = 0; i < K; i++) {
                const float v = p[i] / sum;
                p[i] = v;
                cum += v;
                total += v;
                if (cum >= st.top_p) { n = i + 1u; break; }
            }
            ulong s0 = rng[st.rng_idx] + 0x9E3779B97F4A7C15ull;
            rng[st.rng_idx] = s0;
            ulong z = s0;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            z ^= z >> 31;
            float r = float(z >> 40) / float(1u << 24) * total;
            pick = id[n - 1u];
            for (uint i = 0; i < n; i++) {
                r -= p[i];
                if (r <= 0.0f) { pick = id[i]; break; }
            }
        }
        toks[st.out_idx] = (int) pick;
        if (a.compact_off != 0xFFFFFFFFu) toks[a.compact_off + db] = (int) pick;
    }
}

// Multimodal vision embedding override: overwrites selected prefill rows in A[out_off + row * E]
// with raw projected vision embeddings (bypassing tok_embd + tok_norm, matching inkling2.cpp:284).
// Slots: __b2 = A, __b5 = EmbedOvrArgs, __b8 = src_embds (float[n_ovr * E]), __b9 = dst_rows (uint[n_ovr]).
// Grid: ((E + 255) / 256, n_ovr, 1), block: 256.
struct EmbedOvrArgs {
    uint out_off, n_ovr, dim, pad;
};

extern "C" __global__ void k_embed_override(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
    void * __b5, void * __b6, void * __b7, void * __b8, void * __b9)
{
    float * A = (float *) __b2;
    const EmbedOvrArgs & a = *(const EmbedOvrArgs *) __b5;
    const float * src = (const float *) __b8;
    const uint * rows = (const uint *) __b9;
    const uint idx = blockIdx.y;
    const uint c = blockIdx.x * 256u + threadIdx.x;
    if (idx >= a.n_ovr || c >= a.dim) return;
    const uint row = rows[idx];
    A[(ulong) a.out_off + (ulong) row * a.dim + c] = src[(ulong) idx * a.dim + c];
}

#endif
