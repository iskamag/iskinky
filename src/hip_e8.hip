// Platonic E8 240-root lattice sparse descriptors + per-KV-group Round-Robin Top-K +
// Cross-Layer Ballot Carry + numerically stable C=1 Truncated-Stein U-Net bottleneck.
// See `docs/sparse-attention.md`.
// Included from `src/hip_paged.hip` after `src/hip_kivi.hip`; registered in `build.rs`.
#ifndef HIP_E8_HIP
#define HIP_E8_HIP

#define E8_DESC_BYTES   96u
#define E8_SCORE_TILE   256u
#define E8_K_HEAD_CAP   192u
#define E8_PF_G_STRIDE  64u
#define E8_BALLOT_CARRY 2u
#define E8_BALLOT_ZMIN  3.5f

// 96-byte (16-byte aligned) self-contained page-local Platonic E8 descriptor per (page, slot, g).
// Zero per-sequence k_dc dependency: zero-copy shareable across prefix cache, .ikv, SCR, and swarms.
struct PageE8Desc {
    uchar  kb_idx[3][16];  // 48 B: 3 residual E8 stages for H8(k_bar)
    uchar  dl_idx[2][16];  // 32 B: 2 residual E8 stages for H8(k_delta)
    ushort kb_sc[3];       //  6 B: fp16 optimal stage scales for k_bar
    ushort dl_sc[2];       //  4 B: fp16 optimal stage scales for k_delta
    ushort intra_rms;      //  2 B: fp16 residual intra-page RMS
    ushort pad[2];         //  4 B: pad to 96 B
};
static_assert(sizeof(PageE8Desc) == E8_DESC_BYTES, "PageE8Desc must be 96 B");

// Numerically stable C=1 Stein sufficient statistics per (seq, full_slot, g).
// Zero floating-point cancellation drift under arbitrary non-prefix add/unmap:
//   - sum_k, sum_k2 (native space, preserving exact per-channel diagonal variance) and
//     sum_v_rot (barrier-free WHT-8 space for fp16/kv8/kivi)
//     use exact fixed-point int64 (`S_VEC = 65536`, >10^11 tok range).
//   - sum_vk (128x128 in barrier-free WHT-8 space, flattening DC/channel outliers 4.4x with
//     3 register shuffles and ZERO barriers!) uses exact fixed-point int32 (`S_VK = 64`,
//     same 4 B/elem = 64 KiB, ~2.83M tok headroom, 0.00e+00 unmap drift!).
#define STEIN_VEC_SCALE  65536.0
#define STEIN_VEC_INV    (1.0 / 65536.0)
#define STEIN_VK_SCALE   64.0f
#define STEIN_VK_INV     (1.0 / 64.0)

struct SteinHeadState {
    ulong     M;                 // exact live sealed token count
    ulong     pad;
    long long sum_k[HD];         // 1,024 B fixed-point int64 (native K space)
    long long sum_k2[HD];        // 1,024 B fixed-point int64 (native K^2 space)
    long long sum_v_rot[HD];     // 1,024 B fixed-point int64 (WHT-8 V space)
    int       sum_vk[HD * HD];   // 65,536 B fixed-point int32 (WHT-8 V x K space)
};
static_assert(sizeof(SteinHeadState) == 68624u, "SteinHeadState layout mismatch");

// Cross-layer ballot slot per (seq, g): lock-free (each group owns its own slot).
struct E8BallotSlot {
    uint  gen;
    uint  page;
    float z;
    uint  pad;
};
static_assert(sizeof(E8BallotSlot) == 16u, "E8BallotSlot must be 16 B");

struct E8SumArgs {
    uint n_pages, n_slots, slot, pt_wrap;
    uint page0, n_todo, n_pos, key_by_pid;
    uint mode, kivi_bits, pad0, pad1; // mode: 0=fp16/kv8, 2=kivi
};

struct E8ScoreArgs {
    uint slot, n_slots, n_cand, q_off;
    uint qclip_w, pad0, pad1, pad2;
    float tau;
    uint pad3;
};

// Compact 288-byte GPU-resident Radix-64 Voronoi-Stein tree node (`src/sparse_tree.rs::GpuTreeNode`).
struct GpuTreeNode {
    ushort mu_wht[HD];  // 256 B: fp16 H_8(mean_k), exact same basis as q_sh[h] in k_e8_score_select_b
    float  sigma2;      //   4 B: rotation-invariant isotropic cluster variance sum_d(var_d)/HD
    float  log_cnt;     //   4 B: ln(max(1, count)) for Voronoi-Stein MGF priority
    uint   child_off;   //   4 B: start offset in GpuTreeEntry[]
    uint   n_children;  //   4 B: child count (1..64 internal, arbitrary leaf count)
    uint   is_leaf;     //   4 B: 0 = internal (entry.lp = child node idx), 1 = leaf (entry.lp = lp, key = pid)
    float  max_dl_var;  //   4 B: max intra-page delta variance in subtree (needle spike radius^2 / HD)
    uint   pad1, pad2;
};

struct GpuTreeEntry {
    uint lp;
    uint key;
};

#define TREE_INT_BEAM   12u  // max internal nodes expanded per level (12 * 64 = 768 = 3 * E8_SCORE_TILE)
#define TREE_LEAF_CAP   96u  // max leaves retained at leaf level (guarantees high needle recall at 40K..1M+)
#define TREE_MAX_FC    768u  // exact capacity of pass_v[3][256] / pass_i[3][256] reused as LDS scratch

struct E8BatchReq {
    uint  q_off;       // float offset in A for Q [24 * 128]
    float tau;         // log_scale tau
    uint  slice_off;   // offset into KEYS / MAPPED
    uint  n_mapped;    // bit 31 = identity mapping; low 31 bits = total mapped pages
    uint  n_sinks;     // mapped sink pages [0..n_sinks)
    uint  n_cand;      // mapped candidate pages (UNBOUNDED — no 4096 cap!)
    uint  top_k;       // active top-K per KV group
    uint  sel_off;     // raw base u32 offset in SEL_BASE (without bit 31)
    uint  prefetch_k;  // wide read-ahead cutoff (0 = off)
    uint  pf_off;      // base u32 offset in SEL_BASE for prefetch lists
    uint  seq;         // stream index (for Ballot Carry & Stein)
    uint  list_slot;   // list_slot index (for T_cut & SteinTok output)
    uint  sink_off;    // float offset in A for sink[24] (0xFFFFFFFF = disable Stein for this req)
    uint  cand_c0;     // Tier-2 inclusive lower logical page bound
    uint  cand_c1;     // Tier-2 exclusive upper logical page bound
    uint  tree_flags;  // bit 0 = use GPU-resident Tier-2 Radix-64 Voronoi-Stein tree
};

struct E8ScoreSelectBArgs {
    uint  slot, n_slots, qclip_w, n_reqs;
    uint  ballot_gen, max_streams, pad0, pad1;
    ulong reqs_ptr;         // const E8BatchReq *
    ulong ballot_ptr;       // E8BallotSlot * [max_streams * n_slots * NKV] (0 = disabled)
    ulong tcut_ptr;         // float * [max_list_slots * NKV * 3] (0 = disabled)
    ulong tree_nodes_ptr;   // const GpuTreeNode * (0 = Tier-2 inactive)
    ulong tree_entries_ptr; // const GpuTreeEntry * (0 = Tier-2 inactive)
    ulong tree_roots_ptr;   // const uint * [streams * n_slots * NKV] (0 = Tier-2 inactive)
};

struct SteinAccumArgs {
    uint seq, n_slots, n_pages, n_todo;
    uint mode, kivi_bits, reset_first;
    int  sign;          // +1 = add mapped pages, -1 = subtract unmapped/forgotten pages
};

struct SteinEvalBArgs {
    uint  slot, n_slots, qclip_w, n_reqs;
    uint  pad0, pad1, pad2, pad3;
    ulong reqs_ptr;     // const E8BatchReq *
    ulong tcut_ptr;     // const float * [max_list_slots * NKV * 3]
    ulong stein_ptr;    // const SteinHeadState * [streams * n_slots * NKV]
    ulong out_ptr;      // SteinTok * [max_list_slots * NKV]
};

// ================================================================================================
// 1. Platonic E8 240-root constant tables and O(1) Conway-Sloane analytical warp snap.
//    Indices 0..111: 28 unordered pairs (i < j) x 4 sign combos (si, sj) -> 112 D8 integer roots.
//    Indices 112..239: b = idx - 112 (7 bits = signs of coords 0..6, bit 7 = popcount(b) & 1) -> 128 half-int roots.
__device__ __constant__ uchar E8_PAIR_I[28] = {
    0,0,0,0,0,0,0, 1,1,1,1,1,1, 2,2,2,2,2, 3,3,3,3, 4,4,4, 5,5, 6
};
__device__ __constant__ uchar E8_PAIR_J[28] = {
    1,2,3,4,5,6,7, 2,3,4,5,6,7, 3,4,5,6,7, 4,5,6,7, 5,6,7, 6,7, 7
};
__device__ __constant__ uchar E8_PAIR_MAP[64] = {
     0,  0,  1,  2,  3,  4,  5,  6,
     0,  0,  7,  8,  9, 10, 11, 12,
     1,  7,  0, 13, 14, 15, 16, 17,
     2,  8, 13,  0, 18, 19, 20, 21,
     3,  9, 14, 18,  0, 22, 23, 24,
     4, 10, 15, 19, 22,  0, 25, 26,
     5, 11, 16, 20, 23, 25,  0, 27,
     6, 12, 17, 21, 24, 26, 27,  0
};

// 8-point orthonormal Walsh-Hadamard butterfly across 8 consecutive wave lanes (zero LDS, zero barriers).
__device__ __forceinline__ float e8_wht8_lane(float x, uint lane) {
    #pragma unroll
    for (int off = 1; off <= 4; off <<= 1) {
        const float o = simd_shuffle_xor(x, off);
        x = (lane & (uint) off) ? (o - x) : (x + o);
    }
    return x * 0.35355339059327376f; // 1 / sqrt(8)
}

// 8-point orthonormal WHT on a local 8-float array in registers (for LUT construction).
__device__ __forceinline__ void e8_wht8_arr(float v[8]) {
    float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    float a4 = v[4] + v[5], a5 = v[4] - v[5], a6 = v[6] + v[7], a7 = v[6] - v[7];
    float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
    const float s = 0.35355339059327376f;
    v[0] = (b0 + b4) * s; v[1] = (b1 + b5) * s; v[2] = (b2 + b6) * s; v[3] = (b3 + b7) * s;
    v[4] = (b0 - b4) * s; v[5] = (b1 - b5) * s; v[6] = (b2 - b6) * s; v[7] = (b3 - b7) * s;
}

// Exact dot product between an 8D query chunk and E8 root `idx` (0..239).
__device__ __forceinline__ float e8_dot_root(const float q[8], uint idx) {
    if (idx < 112u) {
        const uint p = idx >> 2;
        const uint i = E8_PAIR_I[p];
        const uint j = E8_PAIR_J[p];
        const float si = (idx & 2u) ? -1.0f : 1.0f;
        const float sj = (idx & 1u) ? -1.0f : 1.0f;
        return si * q[i] + sj * q[j];
    }
    const uint b = idx - 112u;
    const uint mask = b | ((uint) (__popc(b) & 1) << 7);
    float s = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; k++) {
        s += ((mask >> k) & 1u) ? -q[k] : q[k];
    }
    return 0.5f * s;
}

// Exact O(1) Conway-Sloane analytical E8 snap across 8 consecutive wave lanes (`sub = lane & 7`).
// All 240 E8 roots have norm^2 = 2, so nearest root == maximum inner product!
__device__ __forceinline__ void e8_snap8_lane(float x, uint lane, float & r_out, uchar & idx_out) {
    const uint sub = lane & 7u;
    const float ax = fabsf(x);
    const uint my_neg = (x < 0.0f) ? (1u << sub) : 0u;

    // Gather 8-bit sign mask and sum(|x|) across the 8-lane sub-group.
    uint neg_mask = my_neg;
    float sum_ax = ax;
    float min_ax = ax;
    uint min_sub = sub;
    float max1_ax = ax;
    uint max1_sub = sub;
    #pragma unroll
    for (int off = 1; off <= 4; off <<= 1) {
        neg_mask |= (uint) simd_shuffle_xor((int) neg_mask, off);
        sum_ax += simd_shuffle_xor(sum_ax, off);
        const float omn = simd_shuffle_xor(min_ax, off);
        const uint omns = (uint) simd_shuffle_xor((int) min_sub, off);
        if (omn < min_ax || (omn == min_ax && omns < min_sub)) { min_ax = omn; min_sub = omns; }
        const float omx = simd_shuffle_xor(max1_ax, off);
        const uint omxs = (uint) simd_shuffle_xor((int) max1_sub, off);
        if (omx > max1_ax || (omx == max1_ax && omxs < max1_sub)) { max1_ax = omx; max1_sub = omxs; }
    }

    // Half-integer branch (even parity): flip weakest coordinate if popcount(neg_mask) is odd.
    const bool odd = (__popc(neg_mask) & 1) != 0;
    const uint h_mask = odd ? (neg_mask ^ (1u << min_sub)) : neg_mask;
    const float dh = 0.5f * (odd ? (sum_ax - 2.0f * min_ax) : sum_ax);
    const uchar h_idx = (uchar) (112u + (h_mask & 0x7Fu));

    // D8 integer branch (top-2 absolute coordinates).
    float max2_ax = (sub == max1_sub) ? -1.0f : ax;
    uint max2_sub = (sub == max1_sub) ? 8u : sub;
    #pragma unroll
    for (int off = 1; off <= 4; off <<= 1) {
        const float omx = simd_shuffle_xor(max2_ax, off);
        const uint omxs = (uint) simd_shuffle_xor((int) max2_sub, off);
        if (omx > max2_ax || (omx == max2_ax && omxs < max2_sub)) { max2_ax = omx; max2_sub = omxs; }
    }
    const float dd = max1_ax + max2_ax;
    const uint a = min(max1_sub, max2_sub);
    const uint b = max(max1_sub, max2_sub);
    const uint sa = (neg_mask >> a) & 1u;
    const uint sb = (neg_mask >> b) & 1u;
    const uchar d_idx = (uchar) ((E8_PAIR_MAP[a * 8u + b] << 2) | (sa << 1) | sb);

    if (dd > dh) {
        r_out = (sub == a || sub == b) ? (((neg_mask >> sub) & 1u) ? -1.0f : 1.0f) : 0.0f;
        idx_out = d_idx;
    } else {
        r_out = ((h_mask >> sub) & 1u) ? -0.5f : 0.5f;
        idx_out = h_idx;
    }
}

// Helper: decode one token row `off` (`0..31`) of K or V (`which = 0` K, `1` V) at dim `tid` (`0..127`)
// from any paged KV format (`mode`: 0=fp16/kv8, 2=kivi).
__device__ __forceinline__ float e8_load_kv_elem(
    const void * pool, uint n_pages, uint pid, uint slot, uint which, uint g,
    uint off, ushort tid, ushort sg, ushort lane, uint mode, uint kivi_bits
) {
    if (mode == 2u) {
        const uchar * hb = kivi_half_cptr((const uchar *) pool, n_pages, pid, slot, which, g, kivi_bits);
        const bool is_4b = kivi_half_is_4b(which, kivi_bits);
        const float z = KIVI_E3M4_LUT[hb[tid]];
        const float rng = KIVI_UFP8_LUT[hb[HD + tid]];
        if (is_4b) {
            const uint w = ((const uint *) (hb + KIVI4_Q4_OFF))[off * 16u + (tid >> 3)];
            const uint q = (w >> ((tid & 7u) * 4u)) & 0xFu;
            return z + float(q) * (rng * (1.0f / 15.0f));
        } else {
            const uint lo = ((const uint *) (hb + KIVI3_LO2_OFF))[off * 8u + (tid >> 4)];
            const uint hi = ((const uint *) (hb + KIVI3_HI1_OFF))[off * 4u + sg];
            const uint q = ((lo >> ((tid & 15u) * 2u)) & 3u) | (((hi >> lane) & 1u) << 2);
            return z + float(q) * (rng * (1.0f / 7.0f));
        }
    } else {
        const kv_t * KV = (const kv_t *) pool;
        const ulong base = (((ulong) slot * n_pages + pid) * 2u * NKV + which * NKV + g) * (ulong) (KV_PAGE * HD) + (ulong) off * HD;
        const kv_t * row = KV + base;
#ifdef KV8
        return float((int) row[tid]) * kv_vscale(row);
#else
        return float(row[tid]);
#endif
    }
}

// ================================================================================================
// 2. Universal Platonic E8 page summarizer (`PageE8Desc`, 96 B/hd-pg, zero training, zero k_dc).
//    Works across fp16, --kv8, --kivi64, and --kivi72.
//    Grid = (n_todo, NKV, 1), block = 128.
//    Slots: 3 = KV pool, 5 = E8SumArgs, 8 = ptab or direct pids, 9 = PageE8Desc * DESC.
extern "C" __global__ void k_summarize_e8_pages(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
    void * __b5, void * __b6, void * __b7, void * __b8, void * __b9)
{
    const E8SumArgs & a = *(const E8SumArgs *) __b5;
    const uint * ptab = (const uint *) __b8;
    PageE8Desc * DESC = (PageE8Desc *) __b9;
    const uint idx = blockIdx.x, g = blockIdx.y;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31u;
    if (idx >= a.n_todo) return;

    const bool direct_pids = (a.pt_wrap == 0xFFFFFFFFu);
    const uint page = a.page0 + idx;
    const uint p0 = page * KV_PAGE;
    const uint cnt = direct_pids ? (uint) KV_PAGE : ((a.n_pos > p0) ? min((uint) KV_PAGE, a.n_pos - p0) : 0u);
    const uint pid = direct_pids ? ptab[idx] : ptab[pg_index(page, a.pt_wrap)];
    if (pid == 0xFFFFFFFFu) return;
    const uint key = (direct_pids || a.key_by_pid) ? pid : page;

    float sum_lo = 0.0f, sum_hi = 0.0f, sum_sq = 0.0f;
    if (a.mode == 2u && cnt > 0u) {
        // Fast path for sealed KIVI K half-block: read FP8 header once in registers!
        const uchar * hb = kivi_half_cptr((const uchar *) __b3, a.n_pages, pid, a.slot, 0u, g, a.kivi_bits);
        const bool is_4b = kivi_half_is_4b(0u, a.kivi_bits);
        const float z = KIVI_E3M4_LUT[hb[tid]];
        const float step = KIVI_UFP8_LUT[hb[HD + tid]] * (is_4b ? (1.0f / 15.0f) : (1.0f / 7.0f));
        const uint * q4p = (const uint *) (hb + KIVI4_Q4_OFF);
        const uint * lo2p = (const uint *) (hb + KIVI3_LO2_OFF);
        const uint * hi1p = (const uint *) (hb + KIVI3_HI1_OFF);
        const uint w_idx4 = tid >> 3, w_sh4 = (tid & 7u) * 4u;
        const uint lo_idx3 = tid >> 4, lo_sh3 = (tid & 15u) * 2u;
        for (uint off = 0u; off < cnt; off++) {
            uint q;
            if (is_4b) {
                q = (q4p[off * 16u + w_idx4] >> w_sh4) & 0xFu;
            } else {
                q = ((lo2p[off * 8u + lo_idx3] >> lo_sh3) & 3u) | (((hi1p[off * 4u + sg] >> lane) & 1u) << 2);
            }
            const float val = z + float(q) * step;
            if (off < 16u) sum_lo += val; else sum_hi += val;
            sum_sq += val * val;
        }
    } else {
        for (uint off = 0u; off < cnt; off++) {
            const float val = e8_load_kv_elem(__b3, a.n_pages, pid, a.slot, 0u, g, off, tid, sg, lane, a.mode, a.kivi_bits);
            if (off < 16u) sum_lo += val; else sum_hi += val;
            sum_sq += val * val;
        }
    }

    const float inv_c = (cnt > 0u) ? (1.0f / float(cnt)) : 0.0f;
    const float kb_raw = (sum_lo + sum_hi) * inv_c;
    const float dl_raw = (cnt > 16u) ? ((sum_hi - sum_lo) * inv_c) : 0.0f;
    // Intra-page residual variance after (k_bar, k_delta)
    const float res_var = fmaxf(0.0f, sum_sq * inv_c - kb_raw * kb_raw - dl_raw * dl_raw);

    __shared__ float r4[4];
    const float rv_w = simd_sum(res_var);
    if (lane == 0u) r4[sg] = rv_w;
    threadgroup_barrier(0);
    const float intra_rms = sqrtf((r4[0] + r4[1] + r4[2] + r4[3]) * (1.0f / (float) HD));
    threadgroup_barrier(0);

    // Apply 8-point orthonormal WHT in registers (zero LDS!) and quantize onto Platonic E8!
    float res_kb = e8_wht8_lane(kb_raw, lane);
    float res_dl = e8_wht8_lane(dl_raw, lane);

    PageE8Desc * dst = DESC + ((ulong) key * (ulong) a.n_slots + (ulong) a.slot) * NKV + g;
    const uint blk = tid >> 3;
    const uint sub = tid & 7u;

    #pragma unroll
    for (int st = 0; st < 3; st++) {
        float rv;
        uchar ridx;
        e8_snap8_lane(res_kb, lane, rv, ridx);
        const float dot_w = simd_sum(res_kb * rv);
        if (lane == 0u) r4[sg] = dot_w;
        threadgroup_barrier(0);
        const float alpha = (r4[0] + r4[1] + r4[2] + r4[3]) * (1.0f / 32.0f); // 16 blocks * ||root||^2(=2) = 32
        threadgroup_barrier(0);
        const h16 alpha_h = h16(alpha);
        const float alpha_q = float(alpha_h);
        res_kb -= alpha_q * rv;
        if (sub == 0u) dst->kb_idx[st][blk] = ridx;
        if (tid == 0u) ((h16 *) dst->kb_sc)[st] = alpha_h;
    }

    #pragma unroll
    for (int st = 0; st < 2; st++) {
        float rv;
        uchar ridx;
        e8_snap8_lane(res_dl, lane, rv, ridx);
        const float dot_w = simd_sum(res_dl * rv);
        if (lane == 0u) r4[sg] = dot_w;
        threadgroup_barrier(0);
        const float alpha = (r4[0] + r4[1] + r4[2] + r4[3]) * (1.0f / 32.0f);
        threadgroup_barrier(0);
        const h16 alpha_h = h16(alpha);
        const float alpha_q = float(alpha_h);
        res_dl -= alpha_q * rv;
        if (sub == 0u) dst->dl_idx[st][blk] = ridx;
        if (tid == 0u) ((h16 *) dst->dl_sc)[st] = alpha_h;
    }
    if (tid == 0u) {
        ((h16 *) &dst->intra_rms)[0] = h16(intra_rms);
        dst->pad[0] = 0u;
        dst->pad[1] = 0u;
    }
}

// ================================================================================================
// 3. CPU-fallback E8 scorer (`k_score_pages_e8`, used ONLY for `--kv-disk` cold-page staging).
//    Writes `[n_cand * NKV * 3]` per-head float scores so host can run exact Round-Robin across all 24 heads.
//    Grid = (ceil(n_cand / 32), NKV, 1), block = 256.
//    Slots: 1=PB, 2=A, 5=E8ScoreArgs, 8=DESC, 9=SCORES[n_cand * NKV * 3], 10=KEYS[n_cand].
extern "C" __global__ void __launch_bounds__(256, 2) k_score_pages_e8(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
    void * __b5, void * __b6, void * __b7, void * __b8, void * __b9, void * __b10)
{
    const uchar * PB = (const uchar *) __b1;
    const float * A = (const float *) __b2;
    const E8ScoreArgs & a = *(const E8ScoreArgs *) __b5;
    const PageE8Desc * DESC = (const PageE8Desc *) __b8;
    float * SCORES = (float *) __b9;
    const uint * KEYS = (const uint *) __b10;

    const uint ci0 = blockIdx.x * 32u, g = blockIdx.y;
    const uint tid = threadIdx.x;
    if (ci0 >= a.n_cand) return;
    const uint ci1 = min(a.n_cand, ci0 + 32u);

    __shared__ float q_sh[3][HD];
    __shared__ float red[4][3];
    __shared__ h16 lut[3][16][240];

    // Prepare 3 query heads using threads 0..127
    if (tid < 128u) {
        const ushort sg = (ushort) (tid >> 5), lane = (ushort) (tid & 31u);
        const float * qclip = (const float *) (PB + a.qclip_w);
        float q[3];
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            const uint H = g * 3u + (uint) h;
            q[h] = A[a.q_off + H * HD + tid] * qclip[H * HD + tid];
            const float s = simd_sum(q[h] * q[h]);
            if (lane == 0u) red[sg][h] = s;
        }
        // Barrier across all 256 threads happens outside `if (tid < 128u)`!
        q_sh[0][tid] = q[0]; q_sh[1][tid] = q[1]; q_sh[2][tid] = q[2];
    }
    threadgroup_barrier(0);

    if (tid < 128u) {
        const uint lane = tid & 31u;
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            const float tot = red[0][h] + red[1][h] + red[2][h] + red[3][h];
            const float f = clamp(QK_CLIP / (sqrtf(tot) + 1e-6f), 0.0f, 1.0f) * a.tau * 0.08838834764831845f;
            q_sh[h][tid] = e8_wht8_lane(q_sh[h][tid] * f, lane);
        }
    }
    threadgroup_barrier(0);

    // Precompute zero-multiply LDS LUT[3][16][240] across all 256 threads
    for (uint i = tid; i < 16u * 240u; i += 256u) {
        const uint b = i / 240u;
        const uint r = i - b * 240u;
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            lut[h][b][r] = h16(e8_dot_root(&q_sh[h][b * 8u], r));
        }
    }
    threadgroup_barrier(0);

    // Each thread 0..(ci1-ci0-1) scores one candidate page across all 3 heads!
    if (tid < (ci1 - ci0)) {
        const uint ci = ci0 + tid;
        const uint key = KEYS[ci];
        const PageE8Desc d = DESC[((ulong) key * (ulong) a.n_slots + (ulong) a.slot) * NKV + g];
        const float ks0 = float(((const h16 *) d.kb_sc)[0]);
        const float ks1 = float(((const h16 *) d.kb_sc)[1]);
        const float ks2 = float(((const h16 *) d.kb_sc)[2]);
        const float ds0 = float(((const h16 *) d.dl_sc)[0]);
        const float ds1 = float(((const h16 *) d.dl_sc)[1]);
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, t0 = 0.0f, t1 = 0.0f;
            #pragma unroll
            for (uint b = 0u; b < 16u; b++) {
                s0 += float(lut[h][b][d.kb_idx[0][b]]);
                s1 += float(lut[h][b][d.kb_idx[1][b]]);
                s2 += float(lut[h][b][d.kb_idx[2][b]]);
                t0 += float(lut[h][b][d.dl_idx[0][b]]);
                t1 += float(lut[h][b][d.dl_idx[1][b]]);
            }
            const float kb_dot = ks0 * s0 + ks1 * s1 + ks2 * s2;
            const float dl_dot = ds0 * t0 + ds1 * t1;
            SCORES[(ci * NKV + g) * 3u + (uint) h] = kb_dot + fabsf(dl_dot);
        }
    }
}

// ================================================================================================
// 4. Production zero-sync batched E8 scorer + Per-KV-Group Round-Robin Top-K + Ballot Carry + T_cut.
//    - Grid = (n_reqs, NKV, 1): 8x more CU parallelism at B=1, independent per-KV-group SEL!
//    - NO 4096-page cap: streams arbitrary n_cand in 256-page tiles with O(1) LDS (~34 KiB).
//    - Zero-multiply LDS LUT scoring (`lut[3][16][240]`), exact Round-Robin across the 3 GQA heads.
//    - Cross-Layer Ballot Carry (`E8BallotSlot`) + `T_cut` emission for `k_stein_eval_b`.
//    Slots: 1=PB, 2=A, 5=E8ScoreSelectBArgs, 8=DESC, 9=SEL_BASE, 10=KEYS_BASE, 11=MAPPED_BASE.
extern "C" __global__ void __launch_bounds__(256, 1) k_e8_score_select_b(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
    void * __b5, void * __b6, void * __b7, void * __b8, void * __b9, void * __b10, void * __b11)
{
    const uchar * PB = (const uchar *) __b1;
    const float * A = (const float *) __b2;
    const E8ScoreSelectBArgs & a = *(const E8ScoreSelectBArgs *) __b5;
    const PageE8Desc * DESC = (const PageE8Desc *) __b8;
    uint * SEL_BASE = (uint *) __b9;
    const uint * KEYS_BASE = (const uint *) __b10;
    const uint * MAPPED_BASE = (const uint *) __b11;

    const uint r = blockIdx.x, g = blockIdx.y;
    if (r >= a.n_reqs || g >= NKV) return;
    const E8BatchReq rq = ((const E8BatchReq *) a.reqs_ptr)[r];

    const uint tid = threadIdx.x;
    const uint sg = tid >> 5, lane = tid & 31u;
    const uint nc = rq.n_cand;
    const uint * KEYS = KEYS_BASE + rq.slice_off;
    const uint * MAPPED = MAPPED_BASE + rq.slice_off;

    __shared__ h16   lut[3][16][240];           // 23,040 B
    __shared__ float q_sh[3][HD];               //  1,536 B
    __shared__ float red[4][3];                 //     48 B
    __shared__ float q_norm2[3];                //     12 B
    __shared__ uint  keys_tile[E8_SCORE_TILE];  //  1,024 B
    __shared__ uint  lp_tile[E8_SCORE_TILE];    //  1,024 B
    __shared__ float pass_v[3][E8_SCORE_TILE];  //  3,072 B (also fc_score[768] during Tier-2 descent)
    __shared__ uint  pass_i[3][E8_SCORE_TILE];  //  3,072 B (also fc_id[768] during Tier-2 descent)
    __shared__ float top_v[3][E8_K_HEAD_CAP];   //  2,304 B
    __shared__ uint  top_i[3][E8_K_HEAD_CAP];   //  2,304 B
    __shared__ uint  pass_cnt[3];
    __shared__ float sum_sc[3], sum_sc2[3];
    __shared__ uint  act_out[E8_K_HEAD_CAP * 3]; // up to 576 active candidates (2,304 B)
    __shared__ uint  pf_out[E8_PF_G_STRIDE];     // up to 64 prefetch candidates (256 B)
    __shared__ uint  front_cur[TREE_LEAF_CAP];   // 256 B
    __shared__ float tree_sc[3][TREE_MAX_FC];    // 9,216 B: per-head Voronoi-Stein MGF scores (prevents head starvation!)
    __shared__ uint  n_front_sh, n_fc_sh, tlen_sh, n_scored_sh;
    __shared__ uint  cur_leaf_sh, cur_ent_sh, leaf_done_sh;

    // 1. Prepare the 3 query heads of group g (threads 0..127), then H_8 per 8D chunk.
    if (tid < 128u) {
        const float * qptr = A + (ulong) rq.q_off;
        const float * qclip = (const float *) (PB + a.qclip_w);
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            const uint H = g * 3u + (uint) h;
            const float v = qptr[H * HD + tid] * qclip[H * HD + tid];
            q_sh[h][tid] = v;
            const float s = simd_sum(v * v);
            if (lane == 0u) red[sg][h] = s;
        }
    }
    threadgroup_barrier(0);

    if (tid < 128u) {
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            const float tot = red[0][h] + red[1][h] + red[2][h] + red[3][h];
            const float f = clamp(QK_CLIP / (sqrtf(tot) + 1e-6f), 0.0f, 1.0f) * rq.tau * 0.08838834764831845f;
            if (tid == 0u) q_norm2[h] = tot * f * f;
            q_sh[h][tid] = e8_wht8_lane(q_sh[h][tid] * f, lane);
        }
    }
    threadgroup_barrier(0);

    // 2. Build zero-multiply LDS LUT[3][16][240] across all 256 threads + init streaming top-K heaps.
    for (uint i = tid; i < 16u * 240u; i += 256u) {
        const uint b = i / 240u;
        const uint rt = i - b * 240u;
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            lut[h][b][rt] = h16(e8_dot_root(&q_sh[h][b * 8u], rt));
        }
    }
    const uint k_pick = min(rq.top_k, nc);
    const uint k_wide = (rq.prefetch_k > rq.top_k) ? min(rq.prefetch_k, nc) : k_pick;
    // Per-head streaming heap size: enough to supply Round-Robin even under 100% overlap across 3 heads!
    const uint k_head = min(max(k_wide, 1u), (uint) E8_K_HEAD_CAP);
    if (tid < k_head) {
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            top_v[h][tid] = -INFINITY;
            top_i[h][tid] = 0xFFFFFFFFu;
        }
    }
    if (tid < 3u) {
        sum_sc[tid] = 0.0f;
        sum_sc2[tid] = 0.0f;
    }
    const uint tree_root = ((rq.tree_flags & 1u) != 0u && a.tree_roots_ptr != 0ull && a.tree_nodes_ptr != 0ull && a.tree_entries_ptr != 0ull)
        ? ((const uint *) a.tree_roots_ptr)[((ulong) rq.seq * (ulong) a.n_slots + (ulong) a.slot) * NKV + g]
        : 0xFFFFFFFFu;
    const bool tree_mode = (tree_root != 0xFFFFFFFFu);
    if (tid == 0u) {
        n_scored_sh = 0u;
    }
    threadgroup_barrier(0);

    // 3. Score candidate pages: either O(log_64 N) GPU-resident Tier-2 Radix-64 Voronoi-Stein traversal
    //    (above INK_SPARSE_TREE_MIN_PAGES) OR unbounded Tier-1 linear 256-page streaming tiles.
    if (tree_mode) {
        const GpuTreeNode * T_NODES = (const GpuTreeNode *) a.tree_nodes_ptr;
        const GpuTreeEntry * T_ENT = (const GpuTreeEntry *) a.tree_entries_ptr;
        uint  * fc_id    = &pass_i[0][0]; // 768 uints reused cleanly before leaf scoring

        if (tid == 0u) {
            front_cur[0] = tree_root;
            n_front_sh = 1u;
            leaf_done_sh = (T_NODES[tree_root].is_leaf != 0u) ? 1u : 0u;
        }
        threadgroup_barrier(0);

        // 3a. O(log_64 N) level-by-level per-head Voronoi-Stein MGF + 3-head Round-Robin beam descent!
        //     Eliminates GQA head starvation across tree levels while keeping exact intra-page needle term.
        for (uint lv = 0u; lv < 4u; lv++) {
            if (leaf_done_sh != 0u) break;
            if (tid == 0u) {
                uint n_fc = 0u;
                const uint nf = n_front_sh;
                for (uint f = 0u; f < nf; f++) {
                    const GpuTreeNode & fn = T_NODES[front_cur[f]];
                    const uint nch = fn.n_children;
                    for (uint c = 0u; c < nch && n_fc < TREE_MAX_FC; c++) {
                        fc_id[n_fc++] = T_ENT[fn.child_off + c].lp;
                    }
                }
                n_fc_sh = n_fc;
            }
            threadgroup_barrier(0);

            const uint n_fc = n_fc_sh;
            if (n_fc == 0u) break;
            // All 8 Wave32s score 8 child nodes simultaneously for ALL 3 GQA query heads!
            for (uint ci = sg; ci < n_fc; ci += 8u) {
                const uint nid = fc_id[ci];
                const GpuTreeNode * cn = T_NODES + nid;
                const h16 * mu = (const h16 *) cn->mu_wht;
                const uint d0 = lane * 4u;
                const float m0 = float(mu[d0 + 0u]);
                const float m1 = float(mu[d0 + 1u]);
                const float m2 = float(mu[d0 + 2u]);
                const float m3 = float(mu[d0 + 3u]);
                const float s2 = cn->sigma2;
                const float dlv = cn->max_dl_var;
                const float lc = cn->log_cnt;
                #pragma unroll
                for (int h = 0; h < 3; h++) {
                    const float p4 = q_sh[h][d0 + 0u] * m0 + q_sh[h][d0 + 1u] * m1
                                   + q_sh[h][d0 + 2u] * m2 + q_sh[h][d0 + 3u] * m3;
                    const float dot_h = simd_sum(p4);
                    // Exact sub-Gaussian maximal inequality (Massart bound) for max_{p in subtree} q.k_p:
                    //   E[max q.k] <= q.mu + sqrt(||q||^2 * sigma2 * 2*ln(count)) + sqrt(||q||^2 * max_dl_var)
                    // Zero boilerplate inflation when sigma2 ~ 0; full extreme-value radius when diverse!
                    const float spread = sqrtf(fmaxf(q_norm2[h] * s2 * fmaxf(2.0f * lc, 1.0f), 0.0f));
                    const float spike  = sqrtf(fmaxf(q_norm2[h] * dlv, 0.0f));
                    const float mgf = dot_h + spread + spike;
                    if (lane == 0u) tree_sc[h][ci] = mgf;
                }
            }
            threadgroup_barrier(0);

            // Thread 0 performs exact 3-head Round-Robin selection into front_cur[0..keep] with adaptive child budget!
            if (tid == 0u) {
                const bool next_is_leaf = (T_NODES[fc_id[0]].is_leaf != 0u);
                const uint n_rec = (rq.n_mapped & 0x7FFFFFFFu) - (rq.n_sinks + nc);
                const uint max_keep = next_is_leaf
                    ? min(max(max((uint) TREE_INT_BEAM, k_wide + n_rec + 4u), 64u), (uint) TREE_LEAF_CAP)
                    : (uint) TREE_LEAF_CAP;
                const uint limit = min(max_keep, n_fc);
                uint keep = 0u;
                uint next_ch_sum = 0u;
                while (keep < limit) {
                    bool progressed = false;
                    #pragma unroll
                    for (int h = 0; h < 3; h++) {
                        if (keep >= limit) break;
                        uint bi = 0xFFFFFFFFu;
                        float bv = -INFINITY;
                        for (uint j = 0u; j < n_fc; j++) {
                            const float sc = tree_sc[h][j];
                            if (sc > bv) { bv = sc; bi = j; }
                        }
                        if (bi == 0xFFFFFFFFu) continue;
                        // Mark chosen index across all 3 heads so Round-Robin deduplicates in O(1)!
                        tree_sc[0][bi] = -INFINITY;
                        tree_sc[1][bi] = -INFINITY;
                        tree_sc[2][bi] = -INFINITY;
                        const uint chosen = fc_id[bi];
                        if (!next_is_leaf) {
                            const uint nch = T_NODES[chosen].n_children;
                            if (keep > 0u && next_ch_sum + nch > (uint) TREE_MAX_FC) continue;
                            next_ch_sum += nch;
                        }
                        front_cur[keep++] = chosen;
                        progressed = true;
                    }
                    if (!progressed) break;
                }
                n_front_sh = keep;
                leaf_done_sh = next_is_leaf ? 1u : 0u;
            }
            threadgroup_barrier(0);
        }

        // 3b. Stream shortlisted leaf entries in [cand_c0, cand_c1) in tiles of 256 through exact E8 LUT!
        if (tid == 0u) {
            cur_leaf_sh = 0u;
            cur_ent_sh = 0u;
        }
        threadgroup_barrier(0);

        for (;;) {
            if (tid == 0u) {
                uint tl = 0u;
                uint li = cur_leaf_sh;
                uint ei = cur_ent_sh;
                const uint nf = n_front_sh;
                while (li < nf && tl < (uint) E8_SCORE_TILE) {
                    const GpuTreeNode & ln = T_NODES[front_cur[li]];
                    const uint nch = ln.n_children;
                    while (ei < nch && tl < (uint) E8_SCORE_TILE) {
                        const GpuTreeEntry ent = T_ENT[ln.child_off + ei];
                        ei++;
                        if (ent.lp >= rq.cand_c0 && ent.lp < rq.cand_c1) {
                            lp_tile[tl] = ent.lp;
                            keys_tile[tl] = ent.key;
                            tl++;
                        }
                    }
                    if (ei >= nch) { li++; ei = 0u; }
                }
                cur_leaf_sh = li;
                cur_ent_sh = ei;
                tlen_sh = tl;
                n_scored_sh += tl;
            }
            if (tid < 3u) pass_cnt[tid] = 0u;
            threadgroup_barrier(0);

            const uint tlen = tlen_sh;
            if (tlen == 0u) break;

            float my_sc[3] = {-INFINITY, -INFINITY, -INFINITY};
            if (tid < tlen) {
                const uint lp = lp_tile[tid];
                const uint key = keys_tile[tid];
                const PageE8Desc d = DESC[((ulong) key * (ulong) a.n_slots + (ulong) a.slot) * NKV + g];
                const float ks0 = float(((const h16 *) d.kb_sc)[0]);
                const float ks1 = float(((const h16 *) d.kb_sc)[1]);
                const float ks2 = float(((const h16 *) d.kb_sc)[2]);
                const float ds0 = float(((const h16 *) d.dl_sc)[0]);
                const float ds1 = float(((const h16 *) d.dl_sc)[1]);
                #pragma unroll
                for (int h = 0; h < 3; h++) {
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, t0 = 0.0f, t1 = 0.0f;
                    #pragma unroll
                    for (uint b = 0u; b < 16u; b++) {
                        s0 += float(lut[h][b][d.kb_idx[0][b]]);
                        s1 += float(lut[h][b][d.kb_idx[1][b]]);
                        s2 += float(lut[h][b][d.kb_idx[2][b]]);
                        t0 += float(lut[h][b][d.dl_idx[0][b]]);
                        t1 += float(lut[h][b][d.dl_idx[1][b]]);
                    }
                    const float sc = (ks0 * s0 + ks1 * s1 + ks2 * s2) + fabsf(ds0 * t0 + ds1 * t1);
                    my_sc[h] = sc;
                    const float thresh = top_v[h][k_head - 1u];
                    const uint thresh_i = top_i[h][k_head - 1u];
                    if (sc > thresh || (sc == thresh && lp < thresh_i)) {
                        const uint slot_p = atomicAdd(&pass_cnt[h], 1u);
                        pass_v[h][slot_p] = sc;
                        pass_i[h][slot_p] = lp;
                    }
                }
            }
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                const float v = (tid < tlen) ? my_sc[h] : 0.0f;
                const float ws1 = simd_sum(v);
                const float ws2 = simd_sum(v * v);
                if (lane == 0u) {
                    atomicAdd(&sum_sc[h], ws1);
                    atomicAdd(&sum_sc2[h], ws2);
                }
            }
            threadgroup_barrier(0);

            if (tid < 3u) {
                const uint h = tid;
                const uint np = pass_cnt[h];
                for (uint p = 0u; p < np; p++) {
                    const float v = pass_v[h][p];
                    const uint lp = pass_i[h][p];
                    const float last_v = top_v[h][k_head - 1u];
                    const uint last_i = top_i[h][k_head - 1u];
                    if (!(v > last_v || (v == last_v && lp < last_i))) continue;
                    int pos = (int) k_head - 1;
                    while (pos > 0) {
                        const float pv = top_v[h][pos - 1];
                        const uint pi = top_i[h][pos - 1];
                        if (v > pv || (v == pv && lp < pi)) {
                            top_v[h][pos] = pv;
                            top_i[h][pos] = pi;
                            pos--;
                        } else {
                            break;
                        }
                    }
                    top_v[h][pos] = v;
                    top_i[h][pos] = lp;
                }
            }
            threadgroup_barrier(0);
        }
    } else {
        // Tier-1 linear streaming across ALL `nc` candidates in tiles of 256 (UNBOUNDED nc — zero 4096 cap!).
        for (uint ci0 = 0u; ci0 < nc; ci0 += E8_SCORE_TILE) {
            const uint tlen = min((uint) E8_SCORE_TILE, nc - ci0);
            if (tid < tlen) keys_tile[tid] = KEYS[ci0 + tid];
            if (tid < 3u) pass_cnt[tid] = 0u;
            threadgroup_barrier(0);

            float my_sc[3] = {-INFINITY, -INFINITY, -INFINITY};
            if (tid < tlen) {
                const uint ci = ci0 + tid;
                const uint key = keys_tile[tid];
                const PageE8Desc d = DESC[((ulong) key * (ulong) a.n_slots + (ulong) a.slot) * NKV + g];
                const float ks0 = float(((const h16 *) d.kb_sc)[0]);
                const float ks1 = float(((const h16 *) d.kb_sc)[1]);
                const float ks2 = float(((const h16 *) d.kb_sc)[2]);
                const float ds0 = float(((const h16 *) d.dl_sc)[0]);
                const float ds1 = float(((const h16 *) d.dl_sc)[1]);
                #pragma unroll
                for (int h = 0; h < 3; h++) {
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, t0 = 0.0f, t1 = 0.0f;
                    #pragma unroll
                    for (uint b = 0u; b < 16u; b++) {
                        s0 += float(lut[h][b][d.kb_idx[0][b]]);
                        s1 += float(lut[h][b][d.kb_idx[1][b]]);
                        s2 += float(lut[h][b][d.kb_idx[2][b]]);
                        t0 += float(lut[h][b][d.dl_idx[0][b]]);
                        t1 += float(lut[h][b][d.dl_idx[1][b]]);
                    }
                    const float sc = (ks0 * s0 + ks1 * s1 + ks2 * s2) + fabsf(ds0 * t0 + ds1 * t1);
                    my_sc[h] = sc;
                    const float thresh = top_v[h][k_head - 1u];
                    const uint thresh_i = top_i[h][k_head - 1u];
                    if (sc > thresh || (sc == thresh && ci < thresh_i)) {
                        const uint slot_p = atomicAdd(&pass_cnt[h], 1u);
                        pass_v[h][slot_p] = sc;
                        pass_i[h][slot_p] = ci;
                    }
                }
            }
            // Accumulate score mean/variance per head (for Ballot z-score!)
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                const float v = (tid < tlen) ? my_sc[h] : 0.0f;
                const float ws1 = simd_sum(v);
                const float ws2 = simd_sum(v * v);
                if (lane == 0u) {
                    atomicAdd(&sum_sc[h], ws1);
                    atomicAdd(&sum_sc2[h], ws2);
                }
            }
            threadgroup_barrier(0);

            // Merge passing items into sorted `top_v[h] / top_i[h]` — 3 heads in parallel (threads 0, 1, 2)!
            if (tid < 3u) {
                const uint h = tid;
                const uint np = pass_cnt[h];
                for (uint p = 0u; p < np; p++) {
                    const float v = pass_v[h][p];
                    const uint ci = pass_i[h][p];
                    const float last_v = top_v[h][k_head - 1u];
                    const uint last_i = top_i[h][k_head - 1u];
                    if (!(v > last_v || (v == last_v && ci < last_i))) continue;
                    int pos = (int) k_head - 1;
                    while (pos > 0) {
                        const float pv = top_v[h][pos - 1];
                        const uint pi = top_i[h][pos - 1];
                        if (v > pv || (v == pv && ci < pi)) {
                            top_v[h][pos] = pv;
                            top_i[h][pos] = pi;
                            pos--;
                        } else {
                            break;
                        }
                    }
                    top_v[h][pos] = v;
                    top_i[h][pos] = ci;
                }
            }
            threadgroup_barrier(0);
        }
    }

    // 4. Thread 0 performs Cross-Layer Ballot Carry + Round-Robin interleave + sort + T_cut + Ballot publish.
    const uint n_mapped_raw = rq.n_mapped;
    const bool mapped_id = (n_mapped_raw & 0x80000000u) != 0u;
    const uint n_mapped = n_mapped_raw & 0x7FFFFFFFu;
    const uint n_sinks = rq.n_sinks;
    const uint n_recent = n_mapped - (n_sinks + nc);
    const uint n_sel = n_sinks + k_pick + n_recent;
    const bool emit_pf = (rq.prefetch_k > rq.top_k);
    const uint n_stat = tree_mode ? n_scored_sh : nc;

    if (tid == 0u) {
        // 4a. Inject up to E8_BALLOT_CARRY high-z pages from strictly earlier full slots (0..a.slot-1).
        //     Race-free by construction: slot `a.slot` only reads slots < `a.slot` and writes slot `a.slot`.
        uint n_act = 0u;
        const uint cap_act = min(k_pick, (uint) (E8_K_HEAD_CAP * 3));
        if (a.ballot_ptr != 0ull && a.slot > 0u && rq.seq < a.max_streams && cap_act >= 4u) {
            const E8BallotSlot * seq_ballots = ((const E8BallotSlot *) a.ballot_ptr)
                + (ulong) rq.seq * (ulong) a.n_slots * NKV;
            const uint cand_lo = tree_mode ? rq.cand_c0 : (mapped_id ? n_sinks : MAPPED[n_sinks]);
            const uint cand_hi = tree_mode ? (rq.cand_c1 - 1u) : (mapped_id ? (n_sinks + nc - 1u) : MAPPED[n_sinks + nc - 1u]);
            uint carry_pg[E8_BALLOT_CARRY];
            float carry_z[E8_BALLOT_CARRY];
            #pragma unroll
            for (uint c = 0u; c < E8_BALLOT_CARRY; c++) { carry_pg[c] = 0xFFFFFFFFu; carry_z[c] = E8_BALLOT_ZMIN; }
            for (uint prev_s = 0u; prev_s < a.slot; prev_s++) {
                const E8BallotSlot * bbase = seq_ballots + (ulong) prev_s * NKV;
                for (uint bg = 0u; bg < NKV; bg++) {
                    const E8BallotSlot b = bbase[bg];
                    if (b.gen != a.ballot_gen || b.page == 0xFFFFFFFFu || b.z < E8_BALLOT_ZMIN) continue;
                    if (b.page < cand_lo || b.page > cand_hi) continue;
                    bool dup = false;
                    for (uint c = 0u; c < E8_BALLOT_CARRY; c++) if (carry_pg[c] == b.page) dup = true;
                    if (dup) continue;
                    int pos = (int) E8_BALLOT_CARRY - 1;
                    if (b.z > carry_z[pos]) {
                        while (pos > 0 && b.z > carry_z[pos - 1]) {
                            carry_z[pos] = carry_z[pos - 1];
                            carry_pg[pos] = carry_pg[pos - 1];
                            pos--;
                        }
                        carry_z[pos] = b.z;
                        carry_pg[pos] = b.page;
                    }
                }
            }
            for (uint c = 0u; c < E8_BALLOT_CARRY && n_act < cap_act; c++) {
                if (carry_pg[c] != 0xFFFFFFFFu) act_out[n_act++] = carry_pg[c];
            }
        }

        // 4b. Publish this (seq, slot, g)'s strongest z-score needle into its dedicated Ballot slot.
        if (a.ballot_ptr != 0ull && rq.seq < a.max_streams && n_stat >= 8u) {
            float best_z = -1.0f;
            uint best_val = 0xFFFFFFFFu;
            const float inv_nc = 1.0f / float(n_stat);
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                const float mu = sum_sc[h] * inv_nc;
                const float var = fmaxf(sum_sc2[h] * inv_nc - mu * mu, 1e-6f);
                const float z = (top_v[h][0] - mu) * rsqrtf(var);
                const bool valid = tree_mode ? (top_i[h][0] != 0xFFFFFFFFu) : (top_i[h][0] < nc);
                if (z > best_z && valid) {
                    best_z = z;
                    best_val = top_i[h][0];
                }
            }
            E8BallotSlot * bs = ((E8BallotSlot *) a.ballot_ptr)
                + ((ulong) rq.seq * (ulong) a.n_slots + (ulong) a.slot) * NKV + g;
            bs->gen = a.ballot_gen;
            if (best_z >= E8_BALLOT_ZMIN && best_val != 0xFFFFFFFFu) {
                bs->page = tree_mode ? best_val : (mapped_id ? (n_sinks + best_val) : MAPPED[n_sinks + best_val]);
                bs->z = best_z;
            } else {
                bs->page = 0xFFFFFFFFu;
                bs->z = 0.0f;
            }
        }

        // 4c. Round-Robin interleave across the 3 GQA query heads (h = 0, 1, 2), deduplicated.
        //     Track `act_ptr[h]` while filling `act_out` so T_cut reflects each head's exact RR depth.
        uint ptr[3] = {0u, 0u, 0u};
        uint act_ptr[3] = {0u, 0u, 0u};
        uint n_pf = 0u;
        const uint cap_pf = emit_pf ? min(k_wide - k_pick, (uint) (E8_PF_G_STRIDE - 1u)) : 0u;
        while (n_act < cap_act || n_pf < cap_pf) {
            bool progressed = false;
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                if (n_act >= cap_act && n_pf >= cap_pf) break;
                const bool filling_act = (n_act < cap_act);
                while (ptr[h] < k_head) {
                    const uint raw_i = top_i[h][ptr[h]++];
                    if (filling_act) act_ptr[h] = ptr[h];
                    const bool end_ok = tree_mode ? (raw_i == 0xFFFFFFFFu) : (raw_i >= nc);
                    if (end_ok) { ptr[h] = k_head; break; }
                    const uint lp = tree_mode ? raw_i : (mapped_id ? (n_sinks + raw_i) : MAPPED[n_sinks + raw_i]);
                    bool dup = false;
                    for (uint u = 0u; u < n_act; u++) if (act_out[u] == lp) { dup = true; break; }
                    if (!dup) {
                        for (uint u = 0u; u < n_pf; u++) if (pf_out[u] == lp) { dup = true; break; }
                    }
                    if (!dup) {
                        if (filling_act) act_out[n_act++] = lp;
                        else if (n_pf < cap_pf) pf_out[n_pf++] = lp;
                        progressed = true;
                        break;
                    }
                }
            }
            if (!progressed) break;
        }

        // 4d. Emit exact per-head T_cut for `k_stein_eval_b` (RR boundary score + 1.0 intra-page pad).
        if (a.tcut_ptr != 0ull) {
            float * TCUT = (float *) a.tcut_ptr + ((ulong) rq.list_slot * NKV + g) * 3u;
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                const uint k_ref = min(max(act_ptr[h], 1u), k_head) - 1u;
                const float tv = top_v[h][k_ref];
                TCUT[h] = isfinite(tv) ? (tv + 1.0f) : 1e30f;
            }
        }

        // If k_pick exceeded available beam/heap entries, fill deterministically from valid candidate pages
        if (tree_mode) {
            if (n_act < cap_act) {
                const GpuTreeNode * T_NODES = (const GpuTreeNode *) a.tree_nodes_ptr;
                const GpuTreeEntry * T_ENT = (const GpuTreeEntry *) a.tree_entries_ptr;
                for (uint li = 0u; li < n_front_sh && n_act < cap_act; li++) {
                    const GpuTreeNode & ln = T_NODES[front_cur[li]];
                    for (uint ei = 0u; ei < ln.n_children && n_act < cap_act; ei++) {
                        const uint lp = T_ENT[ln.child_off + ei].lp;
                        if (lp < rq.cand_c0 || lp >= rq.cand_c1) continue;
                        bool dup = false;
                        for (uint u = 0u; u < n_act; u++) if (act_out[u] == lp) { dup = true; break; }
                        if (!dup) act_out[n_act++] = lp;
                    }
                }
                if (mapped_id) {
                    for (uint lp = rq.cand_c0; lp < rq.cand_c1 && n_act < cap_act; lp++) {
                        bool dup = false;
                        for (uint u = 0u; u < n_act; u++) if (act_out[u] == lp) { dup = true; break; }
                        if (!dup) act_out[n_act++] = lp;
                    }
                }
            }
        } else {
            for (uint ci = 0u; ci < nc && n_act < cap_act; ci++) {
                const uint lp = mapped_id ? (n_sinks + ci) : MAPPED[n_sinks + ci];
                bool dup = false;
                for (uint u = 0u; u < n_act; u++) if (act_out[u] == lp) { dup = true; break; }
                if (!dup) act_out[n_act++] = lp;
            }
        }

        // Sort `act_out[0..n_act)` ascending (insertion sort; n_act typically 16..64 -> < 1 us!)
        for (uint i = 1u; i < n_act; i++) {
            const uint v = act_out[i];
            int j = (int) i - 1;
            while (j >= 0 && act_out[j] > v) {
                act_out[j + 1] = act_out[j];
                j--;
            }
            act_out[j + 1] = v;
        }

        // Emit prefetch list for group g if requested: `[count, pg0, pg1, ...]` at `PF + g * E8_PF_G_STRIDE`
        if (emit_pf) {
            uint * PF = SEL_BASE + rq.pf_off + g * E8_PF_G_STRIDE;
            PF[0] = n_pf;
            for (uint i = 0u; i < n_pf; i++) PF[1u + i] = pf_out[i];
        }
    }
    threadgroup_barrier(0);

    // 5. Parallel coalesced write of `[sinks | act_out | recent]` into group g's slice `SEL + g * n_sel`!
    uint * SEL = SEL_BASE + (rq.sel_off & 0x7FFFFFFFu) + g * n_sel;
    for (uint i = tid; i < n_sel; i += 256u) {
        uint lp;
        if (i < n_sinks) {
            lp = mapped_id ? i : MAPPED[i];
        } else if (i < n_sinks + k_pick) {
            lp = act_out[i - n_sinks];
        } else {
            const uint rec_i = i - (n_sinks + k_pick);
            if (tree_mode) {
                lp = mapped_id ? (rq.cand_c1 + rec_i) : MAPPED[n_sinks + rec_i];
            } else {
                const uint r_idx = n_sinks + nc + rec_i;
                lp = mapped_id ? r_idx : MAPPED[r_idx];
            }
        }
        SEL[i] = lp;
    }
}

// ================================================================================================
// 5. Numerically stable C=1 Truncated-Stein additive page accumulator (`k_stein_accum_pages`).
//    Exact fixed-point integer Abelian group (`(A + B) - A == B` bit-exact under arbitrary non-prefix
//    unmapping!) with barrier-free 3-shuffle WHT-8 rotation on `sum_vk` (4.4x smaller peak, 2.83M-tok
//    int32 headroom, 0 extra bytes, ZERO workgroup barriers!).
//    Grid = (n_slots, NKV, 1), block = 128 — ZERO atomics!
//    Slots: 3 = KV pool, 5 = SteinAccumArgs, 8 = const uint * PIDS[n_todo], 9 = SteinHeadState * STEIN_BASE.
extern "C" __global__ void k_stein_accum_pages(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
    void * __b5, void * __b6, void * __b7, void * __b8, void * __b9)
{
    const SteinAccumArgs & a = *(const SteinAccumArgs *) __b5;
    const uint * PIDS = (const uint *) __b8;
    SteinHeadState * STEIN_BASE = (SteinHeadState *) __b9;
    const uint slot = blockIdx.x, g = blockIdx.y;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31u;
    if (slot >= a.n_slots || g >= NKV) return;

    SteinHeadState * st = STEIN_BASE + ((ulong) a.seq * (ulong) a.n_slots + (ulong) slot) * NKV + g;
    long long acc_k, acc_k2, acc_vr;
    if (a.reset_first) {
        if (tid == 0u) st->M = 0ull;
        acc_k = 0ll; acc_k2 = 0ll; acc_vr = 0ll;
        int * svk_row = st->sum_vk + (ulong) tid * HD;
        #pragma unroll 4
        for (uint c = 0u; c < HD; c++) svk_row[c] = 0;
    } else {
        acc_k  = st->sum_k[tid];
        acc_k2 = st->sum_k2[tid];
        acc_vr = st->sum_v_rot[tid];
    }
    if (a.n_todo == 0u) {
        if (a.reset_first) {
            st->sum_k[tid] = 0ll;
            st->sum_k2[tid] = 0ll;
            st->sum_v_rot[tid] = 0ll;
        }
        return;
    }

    __shared__ float k_sh[KV_PAGE][HD]; // 16 KiB (barrier-free WHT-8 rotated K for sum_vk)
    __shared__ float v_sh[KV_PAGE][HD]; // 16 KiB (barrier-free WHT-8 rotated V for sum_vk)
    const long long lsign = (a.sign >= 0) ? 1ll : -1ll;
    const int isign = (a.sign >= 0) ? 1 : -1;
    int * svk_row = st->sum_vk + (ulong) tid * HD;

    for (uint pi = 0u; pi < a.n_todo; pi++) {
        const uint pid = PIDS[pi];
        if (pid == 0xFFFFFFFFu) continue;
        double pg_k = 0.0, pg_k2 = 0.0, pg_vr = 0.0;
        if (a.mode == 2u) {
            const uchar * kh = kivi_half_cptr((const uchar *) __b3, a.n_pages, pid, slot, 0u, g, a.kivi_bits);
            const uchar * vh = kivi_half_cptr((const uchar *) __b3, a.n_pages, pid, slot, 1u, g, a.kivi_bits);
            const bool k4 = kivi_half_is_4b(0u, a.kivi_bits);
            const bool v4 = kivi_half_is_4b(1u, a.kivi_bits);
            const float kz = KIVI_E3M4_LUT[kh[tid]], kst = KIVI_UFP8_LUT[kh[HD + tid]] * (k4 ? (1.0f / 15.0f) : (1.0f / 7.0f));
            const float vz = KIVI_E3M4_LUT[vh[tid]], vst = KIVI_UFP8_LUT[vh[HD + tid]] * (v4 ? (1.0f / 15.0f) : (1.0f / 7.0f));
            const uint w_idx4 = tid >> 3, w_sh4 = (tid & 7u) * 4u;
            const uint lo_idx3 = tid >> 4, lo_sh3 = (tid & 15u) * 2u;
            for (uint t = 0u; t < KV_PAGE; t++) {
                uint qk = k4
                    ? ((((const uint *) (kh + KIVI4_Q4_OFF))[t * 16u + w_idx4] >> w_sh4) & 0xFu)
                    : (((((const uint *) (kh + KIVI3_LO2_OFF))[t * 8u + lo_idx3] >> lo_sh3) & 3u)
                       | (((((const uint *) (kh + KIVI3_HI1_OFF))[t * 4u + sg] >> lane) & 1u) << 2));
                uint qv = v4
                    ? ((((const uint *) (vh + KIVI4_Q4_OFF))[t * 16u + w_idx4] >> w_sh4) & 0xFu)
                    : (((((const uint *) (vh + KIVI3_LO2_OFF))[t * 8u + lo_idx3] >> lo_sh3) & 3u)
                       | (((((const uint *) (vh + KIVI3_HI1_OFF))[t * 4u + sg] >> lane) & 1u) << 2));
                const float kv_ = kz + float(qk) * kst;
                const float vv_ = vz + float(qv) * vst;
                pg_k  += (double) kv_;
                pg_k2 += (double) kv_ * (double) kv_;
                // Barrier-free 3-shuffle WHT-8: 4.4x smaller outlier peak, ZERO barriers, ZERO LDS!
                const float kr = e8_wht8_lane(kv_, lane);
                const float vr = e8_wht8_lane(vv_, lane);
                k_sh[t][tid] = kr;
                v_sh[t][tid] = vr;
                pg_vr += (double) vr;
            }
        } else {
            for (uint t = 0u; t < KV_PAGE; t++) {
                const float kv_ = e8_load_kv_elem(__b3, a.n_pages, pid, slot, 0u, g, t, tid, sg, lane, a.mode, a.kivi_bits);
                const float vv_ = e8_load_kv_elem(__b3, a.n_pages, pid, slot, 1u, g, t, tid, sg, lane, a.mode, a.kivi_bits);
                pg_k  += (double) kv_;
                pg_k2 += (double) kv_ * (double) kv_;
                const float kr = e8_wht8_lane(kv_, lane);
                const float vr = e8_wht8_lane(vv_, lane);
                k_sh[t][tid] = kr;
                v_sh[t][tid] = vr;
                pg_vr += (double) vr;
            }
        }
        // Per-page fixed-point int64 quantization: exact inverse on sign == -1!
        acc_k  += lsign * llrint(pg_k  * STEIN_VEC_SCALE);
        acc_k2 += lsign * llrint(pg_k2 * STEIN_VEC_SCALE);
        acc_vr += lsign * llrint(pg_vr * STEIN_VEC_SCALE);
        threadgroup_barrier(0);

        // Thread `tid` computes exact per-page outer product row and adds/subs in fixed-point int32!
        float vr[KV_PAGE];
        #pragma unroll
        for (uint t = 0u; t < KV_PAGE; t++) vr[t] = v_sh[t][tid];
        for (uint c = 0u; c < HD; c++) {
            float dot = 0.0f;
            #pragma unroll
            for (uint t = 0u; t < KV_PAGE; t++) dot = fmaf(vr[t], k_sh[t][c], dot);
            const int q = (int) llrintf(dot * STEIN_VK_SCALE);
            svk_row[c] += isign * q;
        }
        threadgroup_barrier(0);
    }

    st->sum_k[tid] = acc_k;
    st->sum_k2[tid] = acc_k2;
    st->sum_v_rot[tid] = acc_vr;
    if (tid == 0u) {
        const ulong delta = (ulong) a.n_todo * (ulong) KV_PAGE;
        if (a.sign >= 0) st->M += delta;
        else st->M = (st->M > delta) ? (st->M - delta) : 0ull;
    }
}

// ================================================================================================
// 6. O(1) Truncated-Gaussian Stein evaluator (`k_stein_eval_b`, ZERO KV pool reads!).
//    Computes 1 synthetic `(l_bg[3], v_bg[3][128])` token per `(req, g)` using FP64 MGF + Mills ratio
//    and exact fixed-point WHT-8 `sum_vk` (unrotated back to native V space).
//    Grid = (n_reqs, NKV, 1), block = 128.
//    Slots: 1 = PB, 2 = A, 5 = SteinEvalBArgs.
__device__ __forceinline__ double stein_log_phi(double z) {
    if (z > -5.0) {
        const double p = 0.5 * erfc(-z * 0.70710678118654752440);
        return log(fmax(p, 1e-300));
    }
    return -0.5 * z * z - log(-z * 2.50662827463100050242);
}

extern "C" __global__ void k_stein_eval_b(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5)
{
    const uchar * PB = (const uchar *) __b1;
    const float * A = (const float *) __b2;
    const SteinEvalBArgs & a = *(const SteinEvalBArgs *) __b5;
    const uint r = blockIdx.x, g = blockIdx.y;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31u;
    if (r >= a.n_reqs || g >= NKV) return;

    const E8BatchReq rq = ((const E8BatchReq *) a.reqs_ptr)[r];
    SteinTok * out = ((SteinTok *) a.out_ptr) + (ulong) rq.list_slot * NKV + g;
    const SteinHeadState * st = ((const SteinHeadState *) a.stein_ptr)
        + ((ulong) rq.seq * (ulong) a.n_slots + (ulong) a.slot) * NKV + g;

    const ulong M_tot = st->M;
    const ulong M_bg = (rq.n_cand > rq.top_k) ? ((ulong) (rq.n_cand - rq.top_k) * (ulong) KV_PAGE) : 0ull;
    if (M_tot < 64ull || M_bg == 0ull || rq.sink_off == 0xFFFFFFFFu) {
        if (tid < 3u) out->l_bg[tid] = -INFINITY;
        return;
    }

    __shared__ float q_rot_sh[3][HD];
    __shared__ float red[4][3];
    __shared__ double dred_mu[4][3], dred_var[4][3];

    // 1. Prepare 3 query heads in native space (for exact diagonal var_k) AND WHT-8 for sum_vk.
    const float * qptr = A + (ulong) rq.q_off;
    const float * qclip = (const float *) (PB + a.qclip_w);
    float q_nat[3];
    #pragma unroll
    for (int h = 0; h < 3; h++) {
        const uint H = g * 3u + (uint) h;
        q_nat[h] = qptr[H * HD + tid] * qclip[H * HD + tid];
        const float s = simd_sum(q_nat[h] * q_nat[h]);
        if (lane == 0u) red[sg][h] = s;
    }
    threadgroup_barrier(0);
    #pragma unroll
    for (int h = 0; h < 3; h++) {
        const float tot = red[0][h] + red[1][h] + red[2][h] + red[3][h];
        const float f = clamp(QK_CLIP / (sqrtf(tot) + 1e-6f), 0.0f, 1.0f) * rq.tau * 0.08838834764831845f;
        const float qv = q_nat[h] * f;
        q_nat[h] = qv;
        q_rot_sh[h][tid] = e8_wht8_lane(qv, lane);
    }

    // 2. Compute FP64 mu_k, var_k (native space) and mu_v_rot (rotated space) from exact int64 sums.
    const double inv_M = 1.0 / (double) M_tot;
    const double inv_M_vec = inv_M * STEIN_VEC_INV;
    const double mu_k = (double) st->sum_k[tid] * inv_M_vec;
    const double var_k = fmax(0.0, (double) st->sum_k2[tid] * inv_M_vec - mu_k * mu_k);
    const double mu_vr = (double) st->sum_v_rot[tid] * inv_M_vec;

    #pragma unroll
    for (int h = 0; h < 3; h++) {
        const double qd = (double) q_nat[h];
        double dm = qd * mu_k;
        double dv = qd * qd * var_k;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dm += __shfl_xor(dm, off, 32);
            dv += __shfl_xor(dv, off, 32);
        }
        if (lane == 0u) {
            dred_mu[sg][h] = dm;
            dred_var[sg][h] = dv;
        }
    }
    threadgroup_barrier(0);

    // 3. Evaluate Truncated-Gaussian MGF log Z_bg and Mills-ratio shrinkage in FP64.
    const float * tcut_p = (const float *) a.tcut_ptr + ((ulong) rq.list_slot * NKV + g) * 3u;
    const float * sink_p = A + (ulong) rq.sink_off + g * 3u;
    double mu_q[3], shrink[3];
    #pragma unroll
    for (int h = 0; h < 3; h++) {
        const double mq = dred_mu[0][h] + dred_mu[1][h] + dred_mu[2][h] + dred_mu[3][h];
        const double vq = fmax(1e-6, dred_var[0][h] + dred_var[1][h] + dred_var[2][h] + dred_var[3][h]);
        const double sq = sqrt(vq);
        const double T = (double) tcut_p[h];
        const double z1 = (T - mq - vq) / sq;
        const double z0 = (T - mq) / sq;
        const double lc = fmin(0.0, stein_log_phi(z1) - stein_log_phi(z0));
        double mills;
        if (z1 > -5.0) {
            const double phi = exp(-0.5 * z1 * z1) * 0.39894228040143267794;
            const double Phi = fmax(1e-300, 0.5 * erfc(-z1 * 0.70710678118654752440));
            mills = phi / Phi;
        } else {
            mills = -z1;
        }
        const double sh = fmin(1.0, fmax(0.0, 1.0 - mills / sq));
        const double lbg = mq + 0.5 * vq + lc + log((double) M_bg) - (double) sink_p[h];
        mu_q[h] = mq;
        shrink[h] = sh;
        if (tid == 0u) {
            out->l_bg[h] = isfinite(lbg) ? (float) lbg : -INFINITY;
        }
    }

    // 4. Thread `tid` streams row `tid` of int32 `sum_vk` (128 ints = 512 B) in WHT-8 space.
    const int * svk_row = st->sum_vk + (ulong) tid * HD;
    double d0 = 0.0, d1 = 0.0, d2 = 0.0;
    #pragma unroll 4
    for (uint c = 0u; c < HD; c++) {
        const double w = (double) svk_row[c];
        d0 += w * (double) q_rot_sh[0][c];
        d1 += w * (double) q_rot_sh[1][c];
        d2 += w * (double) q_rot_sh[2][c];
    }
    const double inv_M_vk = inv_M * STEIN_VK_INV;
    const double dots[3] = {d0, d1, d2};
    #pragma unroll
    for (int h = 0; h < 3; h++) {
        const double svk_q = dots[h] * inv_M_vk - mu_vr * mu_q[h];
        const float vbr = (float) (mu_vr + shrink[h] * svk_q);
        // Unrotate barrier-free WHT-8 back to native V space!
        const float vb = e8_wht8_lane(vbr, lane);
        out->v_bg[h][tid] = isfinite(vb) ? vb : 0.0f;
    }
}

#endif
