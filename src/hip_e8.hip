// Platonic E8 240-root lattice sparse descriptors + per-KV-group Round-Robin Top-K +
// Cross-Layer Ballot Carry + Modular GPU `e-means` Parametric Memory (`ProtoMem`).
// See `docs/sparse-attention.md` and `src/proto_mem.rs`.
// Included from `src/hip_paged.hip` after `src/hip_kivi.hip`; registered in `build.rs`.
#ifndef HIP_E8_HIP
#define HIP_E8_HIP

#define E8_DESC_BYTES   96u
#define E8_SCORE_TILE   256u
#define E8_K_HEAD_CAP   192u
#define E8_PF_G_STRIDE  64u
#define E8_BALLOT_CARRY 2u
#define E8_BALLOT_ZMIN  3.5f

#define PROTO_K          64u
#define PROTO_K_SCALE   64.0
#define PROTO_K_INV     (1.0 / 64.0)
#define PROTO_V_SCALE   128.0
#define PROTO_V_INV     (1.0 / 128.0)
#define PROTO_K2_SCALE  16.0
#define PROTO_K2_INV    (1.0 / 16.0)
#define PROTO_MASS_CAP   1048576.0
#define PROTO_MGF_C      2.0

#define SUBQ_K           256u
#define SUBQ_MAX_PROBE_U 48u
#define SUBQ_SKEL_M      64u

// 96-byte (16-byte aligned) self-contained page-local Platonic E8 descriptor per (page, slot, g).
// Zero per-sequence k_dc dependency: zero-copy shareable across prefix cache, .ikv, SCR, and swarms.
struct PageE8Desc {
    uchar  kb_idx[3][16];  // 48 B: 3 residual E8 stages for H8(k_bar)
    uchar  dl_idx[2][16];  // 32 B: 2 residual E8 stages for H8(k_delta)
    ushort kb_sc[3];       //  6 B: fp16 optimal stage scales for k_bar
    ushort dl_sc[2];       //  4 B: fp16 optimal stage scales for k_delta
    uchar  dl_mlt[6];      //  6 B: 16 x 3-bit log2 block multipliers for dl stage 0
};
static_assert(sizeof(PageE8Desc) == E8_DESC_BYTES, "PageE8Desc must be 96 B");

// Exact fixed-point 32-bit Abelian `e-means` parametric memory per (seq, full_slot, g),
// held in pinned host RAM (zero VRAM) and normalized into VRAM `ProtoAtomFull` by `k_proto_atoms`.
// Zero floating-point cancellation drift under arbitrary non-prefix turn-boundary `forget()`,
// sized to the hard QK_CLIP (`||k||_2 <= 22.63`) and V RMSNorm (`||v||_2 <= 11.31`) ceilings.
struct ProtoHeadState {
    uint M_tot;                   //     4 B: exact live sealed token count
    uint pad[3];                  //    12 B: 16-byte align
    uint cnt[PROTO_K];            //   256 B: exact live token count per prototype
    int  sum_k[PROTO_K][HD];      // 32768 B: exact fixed-point int32 K sums (S_k = 64)
    uint sum_k2[PROTO_K][HD];     // 32768 B: exact fixed-point uint32 K^2 sums (S_k2 = 16)
    int  sum_v[PROTO_K][HD];      // 32768 B: exact fixed-point int32 V sums (S_v = 128)
};
static_assert(sizeof(ProtoHeadState) == 98576u, "ProtoHeadState layout mismatch");

// Portable 528-byte normalized FP16 parametric memory atom (`src/proto_mem.rs::ProtoAtom`).
struct ProtoAtom {
    h16    mu_k[HD];   // 256 B: normalized fp16 centroid key
    h16    mu_v[HD];   // 256 B: normalized fp16 centroid value
    double count;      //   8 B: exact token mass
    ulong  pad;        //   8 B: 16-byte align
};
static_assert(sizeof(ProtoAtom) == 528u, "ProtoAtom layout mismatch");

// Live per-stream evaluator atom: the normalized FP16 form of one `ProtoHeadState` cluster, plus the
// exact diagonal variance the Power-Law MGF needs. Lives in VRAM; atom 0's `m_tot` holds `M_tot`
// so neither `at_proto_fold` nor `k_proto_eval_b` touches host-RAM `ProtoHeadState`.
struct ProtoAtomFull {
    h16    mu_k[HD];    // 256 B
    h16    mu_v[HD];    // 256 B
    h16    var_k[HD];   // 256 B: exact diagonal variance, fp16
    double count;       //   8 B: exact token mass
    ulong  m_tot;       //   8 B: head `M_tot` on atom 0 (16-byte align)
};
static_assert(sizeof(ProtoAtomFull) == 784u, "ProtoAtomFull layout mismatch");
// The fused per-row fold in src/hip_attn.hip (compiled first) addresses these records by byte offset.
static_assert(sizeof(ProtoAtom) == AT_PF_MOD_STRIDE && offsetof(ProtoAtom, mu_v) == AT_PF_MU_V_OFF
               && offsetof(ProtoAtom, count) == AT_PF_CNT_OFF_MOD,
               "ProtoAtom layout vs AT_PF_MOD_STRIDE / AT_PF_MU_V_OFF / AT_PF_CNT_OFF_MOD");
static_assert(sizeof(ProtoAtomFull) == AT_PF_FULL_STRIDE && offsetof(ProtoAtomFull, mu_v) == AT_PF_MU_V_OFF
               && offsetof(ProtoAtomFull, var_k) == AT_PF_VAR_K_OFF && offsetof(ProtoAtomFull, count) == AT_PF_CNT_OFF_FULL
               && offsetof(ProtoAtomFull, m_tot) == AT_PF_MTOT_OFF,
               "ProtoAtomFull layout vs AT_PF_FULL_STRIDE / AT_PF_MU_V_OFF / AT_PF_VAR_K_OFF / AT_PF_CNT_OFF_FULL / AT_PF_MTOT_OFF");
static_assert(PROTO_K == AT_PROTO_K && (double) PROTO_MASS_CAP == (double) AT_PROTO_MASS_CAP,
              "proto constants vs src/hip_attn.hip");

// `k_proto_atoms`: normalize one stream's i64 `ProtoHeadState` into `ProtoAtomFull`.
struct ProtoAtomArgs {
    uint seq, n_slots, pad0, pad1;
    ulong state_ptr, out_ptr;
};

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

struct E8BatchReq {
    uint  q_off;        // float offset in A for Q [24 * 128]
    float tau;          // log_scale tau
    uint  slice_off;    // offset into KEYS / MAPPED
    uint  n_mapped;     // bit 31 = identity mapping; low 31 bits = total mapped pages
    uint  n_sinks;      // mapped sink pages [0..n_sinks)
    uint  n_cand;       // mapped candidate pages (UNBOUNDED — no 4096 cap!)
    uint  top_k;        // active top-K per KV group (0 allowed for k=0 pure parametric mode!)
    uint  sel_off;      // raw base u32 offset in SEL_BASE (without bit 31)
    uint  prefetch_k;   // wide read-ahead cutoff (0 = off)
    uint  pf_off;       // base u32 offset in SEL_BASE for prefetch lists
    uint  seq;          // stream index (for Ballot Carry & ProtoMem)
    uint  list_slot;    // list_slot index (for T_cut & SteinTok output)
    uint  sink_off;     // float offset in A for sink[24] (0xFFFFFFFF = disable ProtoMem for this req)
    uint  cand_c0;      // reserved / candidate range lo
    uint  cand_c1;      // reserved / candidate range hi
    uint  proto_flags;  // bit 1 = pure k=0 parametric mode (ignore T_cut clamp, use full M_tot)
};

// Per-stream GPU-resident 2-Hop Gaussian Splat index descriptor (`SubQ2`).
struct SubQStreamDesc {
    ulong mu_var_ptr;   // h16 [n_slots][NKV][2][SUBQ_K][HD] (per head: mu_k[256][128], var_k[256][128])
    ulong off_ptr;      // uint [n_slots][NKV][SUBQ_K + 1] CSR offsets
    ulong post_ptr;     // uint [n_slots][NKV][post_stride] CSR candidate indices `ci`
    ulong skel_ptr;     // uint [n_slots][NKV][skel_m] large-deviation page ids (0xFFFFFFFF padded)
    uint  idx_nc;       // indexed candidate prefix count (`0` = flat fallback for this stream)
    uint  post_stride;  // u32 stride per `(slot, g)` in `post_ptr`
    uint  skel_m;       // skeleton capacity per `(slot, g)`
    uint  skel_n;       // valid skeleton entries at build time (`<= skel_m`)
};
static_assert(sizeof(SubQStreamDesc) == 48u, "SubQStreamDesc must be 48 B");

struct SubQBuildArgs {
    uint  n_slots, nc, post_stride, pad0;
    ulong keys_ptr;     // const uint * KEYS[nc]
    ulong desc_ptr;     // const PageE8Desc * DESC
    ulong cb_ptr;       // h16 * [n_slots][NKV][SUBQ_K + 1][HD] (scratch: C[0..255] + mu_g[256])
    ulong assign_ptr;   // ushort * [n_slots][NKV][2 * nc] (scratch half-page bucket IDs)
    ulong mu_var_ptr;   // h16 * [n_slots][NKV][2][SUBQ_K][HD] (also fp32 sum scratch during fit!)
    ulong off_ptr;      // uint * [n_slots][NKV][SUBQ_K + 1]
    ulong post_ptr;     // uint * [n_slots][NKV][post_stride]
    ulong norm_ptr;     // float * [n_slots][NKV][norm_stride] scratch (aliases assign_ptr after Pass C)
    ulong skel_ptr;     // uint * [n_slots][NKV][skel_m] large-deviation page ids
    uint  norm_stride;  // float stride per `(slot, g)` in `norm_ptr` (= nc)
    uint  skel_m;       // top-M page ids to keep per `(slot, g)`
};

struct E8ScoreSelectBArgs {
    uint  slot, n_slots, qclip_w, n_reqs;
    uint  ballot_gen, ballot_slots, subq_probe, pad1;   // ballot seat key bound = total list slots
    ulong reqs_ptr;     // const E8BatchReq *
    ulong ballot_ptr;   // E8BallotSlot * [ballot_slots * n_slots * NKV] (0 = disabled)
    ulong tcut_ptr;     // float * [max_list_slots * NKV * 3] (0 = disabled)
    ulong subq_ptr;     // const SubQStreamDesc * [n_reqs] (0 = flat scan)
};

struct ProtoFitArgs {
    uint n_slots, n_pages, n_todo, mode;
    uint kivi_bits, pad0, pad1, pad2;
};

struct ProtoAccumArgs {
    uint seq, n_slots, n_pages, n_todo;
    uint mode, kivi_bits, reset_first;
    int  sign;          // +1 = add mapped pages, -1 = exact fixed-point integer cancel
};

struct ProtoEvalBArgs {
    uint  slot, n_slots, qclip_w, n_reqs;
    uint  mod_n_atoms, pad1, pad2;
    float mgf_c;        // Power-Law Log-Damped MGF damping `c` (`0.0` = 0th-order Point-Mean)
    ulong reqs_ptr;     // const E8BatchReq *
    ulong tcut_ptr;     // const float * [max_list_slots * NKV * 3] (0 = no T_cut clamp)
    ulong proto_ptr;    // const ProtoHeadState * [streams * n_slots * NKV] (0 = modules only)
    ulong atom_ptr;     // const ProtoAtomFull * [streams * n_slots * NKV * PROTO_K] (0 = read i64 state)
    ulong mod_ptr;      // const ProtoAtom * [n_slots * NKV * mod_n_atoms] (0 = no mounted module)
    ulong out_ptr;      // SteinTok * [max_list_slots * NKV]
};

// ================================================================================================
// 1. Platonic E8 240-root constant tables and O(1) Conway-Sloane analytical warp snap.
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
__device__ __forceinline__ void e8_snap8_lane(float x, uint lane, float & r_out, uchar & idx_out) {
    const uint sub = lane & 7u;
    const float ax = fabsf(x);
    const uint my_neg = (x < 0.0f) ? (1u << sub) : 0u;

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

    const bool odd = (__popc(neg_mask) & 1) != 0;
    const uint h_mask = odd ? (neg_mask ^ (1u << min_sub)) : neg_mask;
    const float dh = 0.5f * (odd ? (sum_ax - 2.0f * min_ax) : sum_ax);
    const uchar h_idx = (uchar) (112u + (h_mask & 0x7Fu));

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

// Block multiplier code `0..7` -> exact power of two `2^(code-3)` in `[1/8, 16]`.
__device__ __forceinline__ float e8_mlt(uint code) { return (float) (1u << code) * 0.125f; }

// Element `sub` (`0..7`) of E8 root `idx` (`0..239`).
__device__ __forceinline__ float e8_root_elem(uint idx, uint sub) {
    if (idx < 112u) {
        const uint p = idx >> 2;
        if (sub == (uint) E8_PAIR_I[p]) return (idx & 2u) ? -1.0f : 1.0f;
        if (sub == (uint) E8_PAIR_J[p]) return (idx & 1u) ? -1.0f : 1.0f;
        return 0.0f;
    }
    const uint b = idx - 112u;
    const uint mask = b | ((uint) (__popc(b) & 1) << 7);
    return ((mask >> sub) & 1u) ? -0.5f : 0.5f;
}

// Decode native-space `(k_lo, k_hi)` at dim `d` (`0..127`) directly from a 96-byte `PageE8Desc`
// (zero KV pool reads; exact involution `H_8^2 = I`).
__device__ __forceinline__ void e8_decode_half_lane(
    const PageE8Desc & desc, uint d, uint lane, float & k_lo, float & k_hi
) {
    const uint blk = d >> 3, sub = d & 7u;
    const float kb_w =
        float(*(const h16 *) &desc.kb_sc[0]) * e8_root_elem(desc.kb_idx[0][blk], sub)
      + float(*(const h16 *) &desc.kb_sc[1]) * e8_root_elem(desc.kb_idx[1][blk], sub)
      + float(*(const h16 *) &desc.kb_sc[2]) * e8_root_elem(desc.kb_idx[2][blk], sub);
    ulong pk = 0u;
    #pragma unroll
    for (uint j = 0u; j < 6u; j++) pk |= (ulong) desc.dl_mlt[j] << (8u * j);
    const float dm = e8_mlt((uint) ((pk >> (3u * blk)) & 7u));
    const float dl_w =
        float(*(const h16 *) &desc.dl_sc[0]) * dm * e8_root_elem(desc.dl_idx[0][blk], sub)
      + float(*(const h16 *) &desc.dl_sc[1]) * e8_root_elem(desc.dl_idx[1][blk], sub);
    const float kb = e8_wht8_lane(kb_w, lane);
    const float dl = e8_wht8_lane(dl_w, lane);
    k_lo = kb - dl;
    k_hi = kb + dl;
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

    float sum_lo = 0.0f, sum_hi = 0.0f;
    if (a.mode == 2u && cnt > 0u) {
        const uchar * hb = kivi_half_cptr((const uchar *) __b3, a.n_pages, pid, a.slot, 0u, g, a.kivi_bits);
        const bool is_4b = kivi_half_is_4b(0u, a.kivi_bits);
        const float z = KIVI_E3M4_LUT[hb[tid]];
        const float step = KIVI_UFP8_LUT[hb[HD + tid]] * (is_4b ? (1.0f / 15.0f) : (1.0f / 7.0f));
        const uint w_idx4 = tid >> 3, w_sh4 = (tid & 7u) * 4u;
        const uint lo_idx3 = tid >> 4, lo_sh3 = (tid & 15u) * 2u;
        for (uint t = 0u; t < cnt; t++) {
            uint q;
            if (is_4b) {
                q = (((const uint *) (hb + KIVI4_Q4_OFF))[t * 16u + w_idx4] >> w_sh4) & 0xFu;
            } else {
                const uint lo = (((const uint *) (hb + KIVI3_LO2_OFF))[t * 8u + lo_idx3] >> lo_sh3) & 3u;
                const uint hi = (((const uint *) (hb + KIVI3_HI1_OFF))[t * 4u + sg] >> lane) & 1u;
                q = lo | (hi << 2);
            }
            const float kv = z + float(q) * step;
            if (t < 16u) sum_lo += kv; else sum_hi += kv;
        }
    } else {
        for (uint t = 0u; t < cnt; t++) {
            const float kv = e8_load_kv_elem(__b3, a.n_pages, pid, a.slot, 0u, g, t, tid, sg, lane, a.mode, a.kivi_bits);
            if (t < 16u) sum_lo += kv; else sum_hi += kv;
        }
    }

    const float inv_c = (cnt > 0u) ? (1.0f / float(cnt)) : 0.0f;
    const float k_bar = (sum_lo + sum_hi) * inv_c;
    const float k_del = (cnt > 16u) ? ((sum_hi - sum_lo) * inv_c) : 0.0f;

    float res_kb = e8_wht8_lane(k_bar, lane);
    float res_dl = e8_wht8_lane(k_del, lane);

    __shared__ float red[4];
    __shared__ uchar idx_kb[3][16], idx_dl[2][16];
    __shared__ h16   sc_kb[3], sc_dl[2];
    __shared__ uchar mlt_sh[16];

    #pragma unroll
    for (uint s = 0u; s < 3u; s++) {
        float r; uchar ridx;
        e8_snap8_lane(res_kb, lane, r, ridx);
        const float d = simd_sum(res_kb * r);
        if (lane == 0u) red[sg] = d;
        if ((tid & 7u) == 0u) idx_kb[s][tid >> 3] = ridx;
        threadgroup_barrier(0);
        const float alpha = (red[0] + red[1] + red[2] + red[3]) * (1.0f / 32.0f);
        if (tid == 0u) sc_kb[s] = h16(alpha);
        res_kb -= float(h16(alpha)) * r;
        threadgroup_barrier(0);
    }

    #pragma unroll
    for (uint s = 0u; s < 2u; s++) {
        float r; uchar ridx;
        e8_snap8_lane(res_dl, lane, r, ridx);
        // Per-block least-squares scale `(x_b.r_b)/2` (same value on the 8 lanes of a block).
        float bd = res_dl * r;
        #pragma unroll
        for (int off = 1; off <= 4; off <<= 1) bd += simd_shuffle_xor(bd, off);
        const float d = simd_sum(res_dl * r);
        if (lane == 0u) red[sg] = d;
        if ((tid & 7u) == 0u) idx_dl[s][tid >> 3] = ridx;
        threadgroup_barrier(0);
        const float alpha = float(h16((red[0] + red[1] + red[2] + red[3]) * (1.0f / 32.0f)));
        uint code = 3u;
        if (s == 0u) {
            const float ratio = fmaxf((bd * 0.5f) / fmaxf(fabsf(alpha), 1e-20f), 1e-20f);
            code = (uint) min(max((int) rintf(log2f(ratio)) + 3, 0), 7);
            if ((tid & 7u) == 0u) mlt_sh[tid >> 3] = (uchar) code;
        }
        if (tid == 0u) sc_dl[s] = h16(alpha);
        const float a_b = (s == 0u) ? alpha * e8_mlt(code) : alpha;
        res_dl -= a_b * r;
        threadgroup_barrier(0);
    }

    if (tid < 96u) {
        PageE8Desc * dst = DESC + ((ulong) key * (ulong) a.n_slots + (ulong) a.slot) * NKV + g;
        if (tid < 48u)      dst->kb_idx[tid >> 4][tid & 15u] = idx_kb[tid >> 4][tid & 15u];
        else if (tid < 80u) { const uint u = tid - 48u; dst->dl_idx[u >> 4][u & 15u] = idx_dl[u >> 4][u & 15u]; }
        else if (tid == 80u) {
            dst->kb_sc[0] = *(const ushort *) &sc_kb[0];
            dst->kb_sc[1] = *(const ushort *) &sc_kb[1];
            dst->kb_sc[2] = *(const ushort *) &sc_kb[2];
            dst->dl_sc[0] = *(const ushort *) &sc_dl[0];
            dst->dl_sc[1] = *(const ushort *) &sc_dl[1];
        } else if (tid == 81u) {
            ulong pk = 0u;
            #pragma unroll
            for (uint b = 0u; b < 16u; b++) pk |= (ulong) mlt_sh[b] << (3u * b);
            #pragma unroll
            for (uint j = 0u; j < 6u; j++) dst->dl_mlt[j] = (uchar) (pk >> (8u * j));
        }
    }
}

// ================================================================================================
// 3. Per-head Platonic E8 scorer for `--kv-disk` CPU-staging path (`k_score_pages_e8`).
//    Grid = (ceil(n_cand / 32), NKV, 1), block = 256.
//    Slots: 1 = PB, 2 = A, 5 = E8ScoreArgs, 8 = DESC, 9 = SCORES[n_cand * NKV * 3], 10 = KEYS[n_cand].
extern "C" __global__ void k_score_pages_e8(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
    void * __b5, void * __b6, void * __b7, void * __b8, void * __b9, void * __b10)
{
    const uchar * PB = (const uchar *) __b1;
    const float * A = (const float *) __b2;
    const E8ScoreArgs & a = *(const E8ScoreArgs *) __b5;
    const PageE8Desc * DESC = (const PageE8Desc *) __b8;
    float * SCORES = (float *) __b9;
    const uint * KEYS = (const uint *) __b10;

    const uint g = blockIdx.y;
    const uint tid = threadIdx.x;
    const uint sg = tid >> 5, lane = tid & 31u;
    const uint base = blockIdx.x * 32u;
    if (base >= a.n_cand || g >= NKV) return;

    __shared__ h16   lut[3][16][240];
    __shared__ float q_sh[3][HD];
    __shared__ float red[4][3];

    if (tid < 128u) {
        const float * qptr = A + (ulong) a.q_off;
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
            const float f = clamp(QK_CLIP / (sqrtf(tot) + 1e-6f), 0.0f, 1.0f) * a.tau * 0.08838834764831845f;
            q_sh[h][tid] = e8_wht8_lane(q_sh[h][tid] * f, lane);
        }
    }
    threadgroup_barrier(0);

    for (uint i = tid; i < 16u * 240u; i += 256u) {
        const uint b = i / 240u;
        const uint r = i - b * 240u;
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            lut[h][b][r] = h16(e8_dot_root(&q_sh[h][b * 8u], r));
        }
    }
    threadgroup_barrier(0);

    if (tid < 32u && base + tid < a.n_cand) {
        const uint ci = base + tid;
        const uint key = KEYS[ci];
        const PageE8Desc d = DESC[((ulong) key * (ulong) a.n_slots + (ulong) a.slot) * NKV + g];
        const float ks0 = float(*(const h16 *) &d.kb_sc[0]);
        const float ks1 = float(*(const h16 *) &d.kb_sc[1]);
        const float ks2 = float(*(const h16 *) &d.kb_sc[2]);
        const float ds0 = float(*(const h16 *) &d.dl_sc[0]);
        const float ds1 = float(*(const h16 *) &d.dl_sc[1]);
        ulong dpk = 0u;
        #pragma unroll
        for (uint j = 0u; j < 6u; j++) dpk |= (ulong) d.dl_mlt[j] << (8u * j);
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, t0 = 0.0f, t1 = 0.0f;
            #pragma unroll
            for (uint b = 0u; b < 16u; b++) {
                s0 += float(lut[h][b][d.kb_idx[0][b]]);
                s1 += float(lut[h][b][d.kb_idx[1][b]]);
                s2 += float(lut[h][b][d.kb_idx[2][b]]);
                t0 += e8_mlt((uint) ((dpk >> (3u * b)) & 7u)) * float(lut[h][b][d.dl_idx[0][b]]);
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
//    - Grid = (n_reqs, NKV, 1): 8x CU parallelism at B=1, independent per-KV-group SEL!
//    - Unbounded context (256-page streaming tiles, zero 4096-page cap, compact LDS ~37 KiB).
//    - Cleanly handles `top_k == 0` / `nc == 0` (for pure k=0 parametric mode or mounted .ipm modules).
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
    const uint k_pick = min(rq.top_k, nc);
    const uint k_wide = (rq.prefetch_k > rq.top_k) ? min(rq.prefetch_k, nc) : k_pick;
    const uint * KEYS = KEYS_BASE + rq.slice_off;
    const uint * MAPPED = MAPPED_BASE + rq.slice_off;
    const uint n_mapped_raw = rq.n_mapped;
    const bool mapped_id = (n_mapped_raw & 0x80000000u) != 0u;
    const uint n_mapped = n_mapped_raw & 0x7FFFFFFFu;
    const uint n_sinks = rq.n_sinks;
    const uint n_recent = n_mapped - (n_sinks + nc);
    const uint n_sel = n_sinks + k_pick + n_recent;
    const bool emit_pf = (rq.prefetch_k > rq.top_k) && (k_pick > 0u);

    // Fast bypass when k_pick == 0 (pure k=0 parametric mode or short prompt with mounted .ipm module!):
    if (k_pick == 0u) {
        if (tid < 3u && a.tcut_ptr != 0ull) {
            ((float *) a.tcut_ptr)[((ulong) rq.list_slot * NKV + g) * 3u + tid] = 1e30f;
        }
        uint * SEL = SEL_BASE + (rq.sel_off & 0x7FFFFFFFu) + g * n_sel;
        for (uint i = tid; i < n_sel; i += 256u) {
            const uint r_idx = (i < n_sinks) ? i : (n_sinks + nc + (i - n_sinks));
            SEL[i] = mapped_id ? r_idx : MAPPED[r_idx];
        }
        return;
    }

    __shared__ h16   lut[3][16][240];            // 23,040 B
    __shared__ float q_sh[3][HD];                //  1,536 B
    __shared__ float red[4][3];                  //     48 B
    __shared__ uint  keys_tile[E8_SCORE_TILE];   //  1,024 B
    __shared__ uint  ci_tile[E8_SCORE_TILE];     //  1,024 B
    __shared__ float pass_v[3][E8_SCORE_TILE];   //  3,072 B (also Hop-1 splat_sc[3][256])
    __shared__ uint  pass_i[3][E8_SCORE_TILE];   //  3,072 B
    __shared__ float top_v[3][E8_K_HEAD_CAP];    //  2,304 B
    __shared__ uint  top_i[3][E8_K_HEAD_CAP];    //  2,304 B
    __shared__ float sum_sc[3], sum_sc2[3];
    __shared__ float sc_part[8][3], sc2_part[8][3];   // per-warp partials (8 warps), combined in a fixed order
    __shared__ uint  act_out[E8_K_HEAD_CAP * 3]; //  2,304 B
    __shared__ uint  pf_out[E8_PF_G_STRIDE];     //    256 B
    __shared__ uint  probe_b[SUBQ_MAX_PROBE_U];  //    192 B
    __shared__ uint  n_probe_u;
    __shared__ float glob_tot_cnt;

    // 1. Prepare 3 query heads of group g (threads 0..127), then H_8 per 8D chunk.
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
            q_sh[h][tid] = e8_wht8_lane(q_sh[h][tid] * f, lane);
        }
    }
    threadgroup_barrier(0);

    // 2. Build zero-multiply LDS LUT[3][16][240] + init streaming top-K heaps.
    for (uint i = tid; i < 16u * 240u; i += 256u) {
        const uint b = i / 240u;
        const uint rt = i - b * 240u;
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            lut[h][b][rt] = h16(e8_dot_root(&q_sh[h][b * 8u], rt));
        }
    }
    const uint k_head = min(max(k_wide, 1u), (uint) E8_K_HEAD_CAP);
    if (tid < k_head) {
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            top_v[h][tid] = -INFINITY;
            top_i[h][tid] = 0xFFFFFFFFu;
        }
    }
    if (tid < 8u) {
        #pragma unroll
        for (int h = 0; h < 3; h++) { sc_part[tid][h] = 0.0f; sc2_part[tid][h] = 0.0f; }
    }
    threadgroup_barrier(0);

    // 3. Score candidate pages (2-Hop GPU SubQ2 Gaussian Splats when active, else flat 256-page tiles).
    SubQStreamDesc sd = {0ull, 0ull, 0ull, 0ull, 0u, 0u, 0u, 0u};
    if (a.subq_ptr != 0ull) {
        sd = ((const SubQStreamDesc *) a.subq_ptr)[r];
    }
    const bool use_subq = (sd.idx_nc > 0u) && (sd.idx_nc <= nc) && (sd.mu_var_ptr != 0ull)
        && (sd.off_ptr != 0ull) && (sd.post_ptr != 0ull) && (a.subq_probe > 0u);

    auto score_tile = [&](uint tlen, bool accum_ballot, bool dedup_heap) {
        float my_sc[3] = {-INFINITY, -INFINITY, -INFINITY};
        if (tid < tlen) {
            const uint key = keys_tile[tid];
            const uint ci = ci_tile[tid];
            const PageE8Desc d = DESC[((ulong) key * (ulong) a.n_slots + (ulong) a.slot) * NKV + g];
            const float ks0 = float(*(const h16 *) &d.kb_sc[0]);
            const float ks1 = float(*(const h16 *) &d.kb_sc[1]);
            const float ks2 = float(*(const h16 *) &d.kb_sc[2]);
            const float ds0 = float(*(const h16 *) &d.dl_sc[0]);
            const float ds1 = float(*(const h16 *) &d.dl_sc[1]);
            ulong dpk = 0u;
            #pragma unroll
            for (uint j = 0u; j < 6u; j++) dpk |= (ulong) d.dl_mlt[j] << (8u * j);
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, t0 = 0.0f, t1 = 0.0f;
                #pragma unroll
                for (uint b = 0u; b < 16u; b++) {
                    s0 += float(lut[h][b][d.kb_idx[0][b]]);
                    s1 += float(lut[h][b][d.kb_idx[1][b]]);
                    s2 += float(lut[h][b][d.kb_idx[2][b]]);
                    t0 += e8_mlt((uint) ((dpk >> (3u * b)) & 7u)) * float(lut[h][b][d.dl_idx[0][b]]);
                    t1 += float(lut[h][b][d.dl_idx[1][b]]);
                }
                const float sc = ks0 * s0 + ks1 * s1 + ks2 * s2 + fabsf(ds0 * t0 + ds1 * t1);
                my_sc[h] = sc;
                const float thresh = top_v[h][k_head - 1u];
                // Fixed per-thread slot (no atomic compaction): the merge order must not depend on
                // lane scheduling, or two identical prefills can select different page sets.
                const bool pass = (sc > thresh) || (sc == thresh && ci < top_i[h][k_head - 1u]);
                pass_v[h][tid] = sc;
                pass_i[h][tid] = pass ? ci : 0xFFFFFFFFu;
            }
        }
        if (accum_ballot) {
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                const float x = (tid < tlen) ? my_sc[h] : 0.0f;
                const float ws = simd_sum(x);
                const float ws2 = simd_sum(x * x);
                if (lane == 0u) {
                    sc_part[sg][h] += ws;
                    sc2_part[sg][h] += ws2;
                }
            }
        }
        threadgroup_barrier(0);

        if (tid < 3u) {
            const int h = (int) tid;
            const uint pc = tlen;
            for (uint j = 0u; j < pc; j++) {
                const float v = pass_v[h][j];
                const uint ci = pass_i[h][j];
                if (ci == 0xFFFFFFFFu) continue;
                const float last_v = top_v[h][k_head - 1u];
                const uint last_i = top_i[h][k_head - 1u];
                if (!(v > last_v || (v == last_v && ci < last_i))) continue;
                if (dedup_heap) {
                    bool dup = false;
                    for (uint u = 0u; u < k_head; u++) {
                        if (top_i[h][u] == ci) { dup = true; break; }
                    }
                    if (dup) continue;
                }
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
    };

    if (!use_subq) {
        for (uint base = 0u; base < nc; base += E8_SCORE_TILE) {
            const uint tlen = min((uint) E8_SCORE_TILE, nc - base);
            if (tid < tlen) {
                ci_tile[tid] = base + tid;
                keys_tile[tid] = KEYS[base + tid];
            }
            score_tile(tlen, true, false);
        }
    } else {
        // Recover scaled native `q_nat` from `q_sh` via involution `H_8^2 = I` (zero extra LDS!).
        if (tid < 128u) {
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                q_sh[h][tid] = e8_wht8_lane(q_sh[h][tid], lane);
            }
        }
        threadgroup_barrier(0);

        const ulong head_id = (ulong) a.slot * NKV + g;
        const h16 * MU_K = ((const h16 *) sd.mu_var_ptr) + head_id * (2u * SUBQ_K * HD);
        const h16 * VAR_K = MU_K + SUBQ_K * HD;
        const uint * OFF = ((const uint *) sd.off_ptr) + head_id * (SUBQ_K + 1u);
        const uint * POST = ((const uint *) sd.post_ptr) + head_id * (ulong) sd.post_stride;

        // Hop 1: 8 waves evaluate all 256 anisotropic Gaussian Splats `q.mu + 2*sqrt(q^2.var)` in parallel,
        // while accumulating exact global Ballot mean/variance via law of total variance!
        const uint b_per_sg = SUBQ_K >> 3; // 32 buckets per wave
        for (uint j = 0u; j < b_per_sg; j++) {
            const uint b = sg * b_per_sg + j;
            const uint bcnt = OFF[b + 1u] - OFF[b];
            if (bcnt == 0u) {
                if (lane == 0u) {
                    pass_v[0][b] = -INFINITY;
                    pass_v[1][b] = -INFINITY;
                    pass_v[2][b] = -INFINITY;
                }
                continue;
            }
            float dot_h[3] = {0.0f, 0.0f, 0.0f};
            float var_h[3] = {0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint k = 0u; k < 4u; k++) {
                const uint d = lane + k * 32u;
                const float mk = float(MU_K[b * HD + d]);
                const float vk = float(VAR_K[b * HD + d]);
                #pragma unroll
                for (int h = 0; h < 3; h++) {
                    const float qv = q_sh[h][d];
                    dot_h[h] += qv * mk;
                    var_h[h] += (qv * qv) * vk;
                }
            }
            const float cnt_f = float(bcnt);
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                const float dh = simd_sum(dot_h[h]);
                const float vh = fmaxf(0.0f, simd_sum(var_h[h]));
                const float sd_h = sqrtf(vh);
                // Calibrate Ballot moments for half-page max `kb + |dl|` without over-inflating
                // cluster-level mean/variance (keeps tight k=16 Z-scores aligned with flat scan).
                const float dh_cal = dh + 0.25f * sd_h;
                if (lane == 0u) {
                    pass_v[h][b] = dh + 2.0f * sd_h;
                    sc_part[sg][h] += dh_cal * cnt_f;
                    sc2_part[sg][h] += (dh_cal * dh_cal + vh) * cnt_f;
                }
            }
        }
        threadgroup_barrier(0);

        // Thread 0 selects deduplicated Round-Robin union of top-`subq_probe` splats across the 3 GQA heads.
        if (tid == 0u) {
            glob_tot_cnt = float(OFF[SUBQ_K]);
            uint picked_mask[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            uint np_u = 0u;
            const uint per_h = min(a.subq_probe, 16u);
            for (uint r_i = 0u; r_i < per_h && np_u < SUBQ_MAX_PROBE_U; r_i++) {
                #pragma unroll
                for (int h = 0; h < 3; h++) {
                    if (np_u >= SUBQ_MAX_PROBE_U) break;
                    float best_v = -INFINITY;
                    uint best_b = 0xFFFFFFFFu;
                    for (uint b = 0u; b < SUBQ_K; b++) {
                        if ((picked_mask[b >> 5] >> (b & 31u)) & 1u) continue;
                        const float v = pass_v[h][b];
                        if (v > best_v) { best_v = v; best_b = b; }
                    }
                    if (best_b != 0xFFFFFFFFu) {
                        picked_mask[best_b >> 5] |= (1u << (best_b & 31u));
                        probe_b[np_u++] = best_b;
                    }
                }
            }
            n_probe_u = np_u;
        }
        threadgroup_barrier(0);

        // Hop 2a: Stream ONLY the winning splats' CSR posting lists through the exact Plato's Key LDS LUT scorer.
        const uint np_u = n_probe_u;
        for (uint bi = 0u; bi < np_u; bi++) {
            const uint b = probe_b[bi];
            const uint p0 = OFF[b];
            const uint p1 = OFF[b + 1u];
            for (uint pos = p0; pos < p1; pos += E8_SCORE_TILE) {
                const uint tlen = min((uint) E8_SCORE_TILE, p1 - pos);
                if (tid < tlen) {
                    const uint ci = POST[pos + tid];
                    ci_tile[tid] = ci;
                    keys_tile[tid] = KEYS[ci];
                }
                score_tile(tlen, false, true);
            }
        }
        // Hop 2a2: exact-score the per-stream outlier skeleton (pages the bucket means dilute).
        if (sd.skel_ptr != 0ull && sd.skel_m > 0u) {
            const uint * SKEL = (const uint *) sd.skel_ptr + head_id * (ulong) sd.skel_m;
            const uint m = min(sd.skel_n, nc);
            for (uint pos = 0u; pos < m; pos += E8_SCORE_TILE) {
                const uint tlen = min((uint) E8_SCORE_TILE, m - pos);
                if (tid < tlen) {
                    const uint ci = SKEL[pos + tid];
                    const uint safe = (ci < nc) ? ci : 0u;
                    ci_tile[tid] = safe;
                    keys_tile[tid] = KEYS[safe];
                }
                score_tile(tlen, false, true);
            }
        }
        // Hop 2b: Score any fresh unindexed decode tail `[sd.idx_nc .. nc)` flat (zero rebuild during decode!).
        for (uint base = sd.idx_nc; base < nc; base += E8_SCORE_TILE) {
            const uint tlen = min((uint) E8_SCORE_TILE, nc - base);
            if (tid < tlen) {
                ci_tile[tid] = base + tid;
                keys_tile[tid] = KEYS[base + tid];
            }
            score_tile(tlen, false, true);
        }
    }

    // 3b. Deterministic moments: per-warp partials reduced in a fixed (butterfly) order. Float
    // `atomicAdd` here would make the Ballot z-scores (and with them page selection) differ run to
    // run; during prefill that bakes different K/V into the pages.
    threadgroup_barrier(0);
    if (tid < 3u) {
        sum_sc[tid] = ((sc_part[0][tid] + sc_part[1][tid]) + (sc_part[2][tid] + sc_part[3][tid]))
                    + ((sc_part[4][tid] + sc_part[5][tid]) + (sc_part[6][tid] + sc_part[7][tid]));
        sum_sc2[tid] = ((sc2_part[0][tid] + sc2_part[1][tid]) + (sc2_part[2][tid] + sc2_part[3][tid]))
                     + ((sc2_part[4][tid] + sc2_part[5][tid]) + (sc2_part[6][tid] + sc2_part[7][tid]));
    }
    threadgroup_barrier(0);

    // 4. Thread 0 performs Cross-Layer Ballot Carry + Page-Boundary Continuation Carry (p+1)
    //    + Round-Robin interleave + sort + T_cut + Ballot publish.
    if (tid == 0u) {
        uint n_act = 0u;
        const uint cap_act = min(k_pick, (uint) (E8_K_HEAD_CAP * 3));
        const uint cand_lo = mapped_id ? n_sinks : MAPPED[n_sinks];
        const uint cand_hi = mapped_id ? (n_sinks + nc - 1u) : MAPPED[n_sinks + nc - 1u];

        auto push_act_unique = [&](uint lp) {
            if (n_act >= cap_act) return;
            for (uint u = 0u; u < n_act; u++) if (act_out[u] == lp) return;
            act_out[n_act++] = lp;
        };
        auto is_mapped_cand = [&](uint lp) -> bool {
            if (lp < cand_lo || lp > cand_hi) return false;
            if (mapped_id) return true;
            uint lo = 0u, hi = nc;
            while (lo < hi) {
                const uint mid = (lo + hi) >> 1;
                const uint v = MAPPED[n_sinks + mid];
                if (v == lp) return true;
                if (v < lp) lo = mid + 1u;
                else hi = mid;
            }
            return false;
        };

        const float z_min = (nc >= 8u)
            ? fmaxf(E8_BALLOT_ZMIN, sqrtf(2.0f * logf(float(nc))) + 0.75f)
            : E8_BALLOT_ZMIN;

        // Seats are keyed by `(list_slot, slot, g)`: one request/sub-block owns its own seat set, so
        // blocks of the same launch never overwrite each other (prefill's `n_reqs` sub-blocks share
        // `seq` and `slot`, not `list_slot`). Slots that have not executed this generation hold an
        // older `gen` and are ignored, so the read order is a defined cross-layer order.
        if (a.ballot_ptr != 0ull && a.slot > 0u && rq.list_slot < a.ballot_slots && cap_act >= 4u) {
            const E8BallotSlot * seq_ballots = ((const E8BallotSlot *) a.ballot_ptr)
                + (ulong) rq.list_slot * (ulong) a.n_slots * NKV;
            uint carry_pg[E8_BALLOT_CARRY];
            float carry_z[E8_BALLOT_CARRY];
            #pragma unroll
            for (uint c = 0u; c < E8_BALLOT_CARRY; c++) { carry_pg[c] = 0xFFFFFFFFu; carry_z[c] = z_min; }
            // Scan all other slots (execution order != slot index: L23/P0 is slot 3 but executes after slots 4..7;
            // `b.gen == a.ballot_gen` strictly gates to slots already executed on this step).
            for (uint prev_s = 0u; prev_s < a.n_slots; prev_s++) {
                if (prev_s == a.slot) continue;
                const E8BallotSlot * bbase = seq_ballots + (ulong) prev_s * NKV;
                for (uint bg = 0u; bg < NKV; bg++) {
                    const E8BallotSlot b = bbase[bg];
                    if (b.gen != a.ballot_gen || b.page == 0xFFFFFFFFu || b.z < z_min) continue;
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
                if (carry_pg[c] != 0xFFFFFFFFu) {
                    push_act_unique(carry_pg[c]);
                    // Induction-head page-boundary continuation: when a needle prefix lands near the end
                    // of top page `p`, its continuation token(s) spill into `p + 1` and get diluted in
                    // `p + 1`'s 32-token summary. Carry `p + 1` for the #1 high-Z ballot winner.
                    if (c == 0u && cap_act >= 8u && is_mapped_cand(carry_pg[c] + 1u)) {
                        push_act_unique(carry_pg[c] + 1u);
                    }
                }
            }
        }

        if (nc >= 8u && ((a.ballot_ptr != 0ull && rq.list_slot < a.ballot_slots) || cap_act >= 8u)) {
            float best_z = -1.0f;
            uint best_ci = 0xFFFFFFFFu;
            const float inv_nc = 1.0f / (use_subq ? fmaxf(glob_tot_cnt, 1.0f) : float(nc));
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                const float mu = sum_sc[h] * inv_nc;
                const float var = fmaxf(sum_sc2[h] * inv_nc - mu * mu, 1e-6f);
                const float z = (top_v[h][0] - mu) * rsqrtf(var);
                if (z > best_z && top_i[h][0] < nc) {
                    best_z = z;
                    best_ci = top_i[h][0];
                }
            }
            const bool hi_z = (best_z >= z_min && best_ci < nc);
            const bool cont_z = (best_z >= (z_min - 0.5f) && best_ci < nc);
            const uint best_lp = cont_z ? (mapped_id ? (n_sinks + best_ci) : MAPPED[n_sinks + best_ci]) : 0xFFFFFFFFu;
            if (a.ballot_ptr != 0ull && rq.list_slot < a.ballot_slots) {
                E8BallotSlot * bs = ((E8BallotSlot *) a.ballot_ptr)
                    + ((ulong) rq.list_slot * (ulong) a.n_slots + (ulong) a.slot) * NKV + g;
                bs->gen = a.ballot_gen;
                bs->page = hi_z ? best_lp : 0xFFFFFFFFu;
                bs->z = hi_z ? best_z : 0.0f;
            }
            // Same-layer high-Z continuation carry (also covers slot 0 / ballot-disabled runs).
            if (cont_z && cap_act >= 8u && best_ci + 1u < nc) {
                const uint next_lp = mapped_id ? (n_sinks + best_ci + 1u) : MAPPED[n_sinks + best_ci + 1u];
                if (next_lp == best_lp + 1u) {
                    push_act_unique(next_lp);
                }
            }
        }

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
                    const uint ci = top_i[h][ptr[h]++];
                    if (filling_act) act_ptr[h] = ptr[h];
                    if (ci >= nc) { ptr[h] = k_head; break; }
                    const uint lp = mapped_id ? (n_sinks + ci) : MAPPED[n_sinks + ci];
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

        if (a.tcut_ptr != 0ull) {
            float * TCUT = (float *) a.tcut_ptr + ((ulong) rq.list_slot * NKV + g) * 3u;
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                const uint k_ref = min(max(act_ptr[h], 1u), k_head) - 1u;
                const float tv = top_v[h][k_ref];
                TCUT[h] = isfinite(tv) ? (tv + 1.0f) : 1e30f;
            }
        }

        for (uint ci = 0u; ci < nc && n_act < cap_act; ci++) {
            const uint lp = mapped_id ? (n_sinks + ci) : MAPPED[n_sinks + ci];
            bool dup = false;
            for (uint u = 0u; u < n_act; u++) if (act_out[u] == lp) { dup = true; break; }
            if (!dup) act_out[n_act++] = lp;
        }

        for (uint i = 1u; i < n_act; i++) {
            const uint v = act_out[i];
            int j = (int) i - 1;
            while (j >= 0 && act_out[j] > v) {
                act_out[j + 1] = act_out[j];
                j--;
            }
            act_out[j + 1] = v;
        }

        if (emit_pf) {
            uint * PF = SEL_BASE + rq.pf_off + g * E8_PF_G_STRIDE;
            PF[0] = n_pf;
            for (uint i = 0u; i < n_pf; i++) PF[1u + i] = pf_out[i];
        }
    }
    threadgroup_barrier(0);

    // 5. Parallel coalesced write of `[sinks | act_out | recent]` into group g's slice `SEL + g * n_sel`.
    uint * SEL = SEL_BASE + (rq.sel_off & 0x7FFFFFFFu) + g * n_sel;
    for (uint i = tid; i < n_sel; i += 256u) {
        uint lp;
        if (i < n_sinks) {
            lp = mapped_id ? i : MAPPED[i];
        } else if (i < n_sinks + k_pick) {
            lp = act_out[i - n_sinks];
        } else {
            const uint r_idx = n_sinks + nc + (i - (n_sinks + k_pick));
            lp = mapped_id ? r_idx : MAPPED[r_idx];
        }
        SEL[i] = lp;
    }
}

// ================================================================================================
// 5. GPU-native 1-pass `e-means` shared codebook initializer (`k_proto_fit_codebook`).
//    Runs ONCE per engine (<1 ms) across all 64 (full_slot, kv_group) heads in parallel; then
//    freezes `CB` so every add and turn-boundary `forget()` is 100% deterministic & bit-exact!
//    Grid = (n_slots, NKV, 1), block = 128 (~50 KiB LDS).
//    Slots: 3 = KV pool, 5 = ProtoFitArgs, 8 = const uint * PIDS[n_todo], 9 = h16 * CB.
extern "C" __global__ void __launch_bounds__(128, 1) k_proto_fit_codebook(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
    void * __b5, void * __b6, void * __b7, void * __b8, void * __b9)
{
    const ProtoFitArgs & a = *(const ProtoFitArgs *) __b5;
    const uint * PIDS = (const uint *) __b8;
    h16 * CB = (h16 *) __b9;
    const uint slot = blockIdx.x, g = blockIdx.y;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31u;
    if (slot >= a.n_slots || g >= NKV || a.n_todo == 0u) return;

    __shared__ h16   C_sh[PROTO_K][HD];     // 16,384 B
    __shared__ float sum_sh[PROTO_K][HD];   // 32,768 B
    __shared__ uint  cnt_sh[PROTO_K];       //    256 B
    __shared__ float usage_sh[PROTO_K];     //    256 B
    __shared__ float far_cos[PROTO_K];      //    256 B
    __shared__ uint  far_tok[PROTO_K];      //    256 B
    __shared__ float red4[2][4][4];         //    128 B
    __shared__ uint  rev_dst[4], rev_tok[4], rev_n;

    const uint n_tok = a.n_todo * KV_PAGE;
    const uint s_max = min(n_tok, 4096u);

    auto norm_vec = [&](float v) -> float {
        const float s = simd_sum(v * v);
        if (lane == 0u) red4[0][sg][0] = s;
        threadgroup_barrier(0);
        const float tot = red4[0][0][0] + red4[0][1][0] + red4[0][2][0] + red4[0][3][0];
        threadgroup_barrier(0);
        return v * rsqrtf(fmaxf(tot, 1e-12f));
    };

    // 0. Compute cone mean `mu_val` over all sampled tokens (removes global key anisotropy).
    float mu_acc = 0.0f;
    uint mu_n = 0u;
    for (uint si = 0u; si < s_max; si++) {
        const uint t_abs = (uint) (((ulong) si * (ulong) n_tok) / (ulong) s_max);
        const uint pid = PIDS[t_abs >> 5];
        if (pid == 0xFFFFFFFFu) continue;
        mu_acc += e8_load_kv_elem(__b3, a.n_pages, pid, slot, 0u, g, t_abs & 31u, tid, sg, lane, a.mode, a.kivi_bits);
        mu_n++;
    }
    const float mu_val = (mu_n > 0u) ? (mu_acc / float(mu_n)) : 0.0f;

    // 1. Deterministic evenly-spaced unit cone-centered initialization.
    for (uint c = 0u; c < PROTO_K; c++) {
        const uint t_abs = (c * n_tok) / PROTO_K;
        const uint pid = PIDS[t_abs >> 5];
        const float kv = (pid != 0xFFFFFFFFu)
            ? (e8_load_kv_elem(__b3, a.n_pages, pid, slot, 0u, g, t_abs & 31u, tid, sg, lane, a.mode, a.kivi_bits) - mu_val)
            : 0.0f;
        C_sh[c][tid] = h16(norm_vec(kv));
    }
    if (tid < PROTO_K) usage_sh[tid] = 1e-4f;
    threadgroup_barrier(0);

    // 2. 3 authentic streaming cone-centered cosine `e-means` passes (microbatch 256, dead-centroid revival).
    const uint n_passes = 3u;
    const uint mb_size = 256u;
    const uint n_mb_per_pass = (s_max + mb_size - 1u) / mb_size;
    const uint total_steps = max(1u, n_passes * n_mb_per_pass);

    uint step = 0u;
    for (uint pass = 0u; pass < n_passes; pass++) {
        if (tid < PROTO_K) { far_cos[tid] = 2.0f; far_tok[tid] = 0xFFFFFFFFu; }
        threadgroup_barrier(0);

        for (uint mb0 = 0u; mb0 < s_max; mb0 += mb_size) {
            const uint mb1 = min(s_max, mb0 + mb_size);
            for (uint c = 0u; c < PROTO_K; c++) sum_sh[c][tid] = 0.0f;
            if (tid < PROTO_K) cnt_sh[tid] = 0u;
            threadgroup_barrier(0);

            for (uint si = mb0; si < mb1; si++) {
                const uint t_abs = (uint) (((ulong) si * (ulong) n_tok) / (ulong) s_max);
                const uint pid = PIDS[t_abs >> 5];
                if (pid == 0xFFFFFFFFu) continue;
                const float kv = e8_load_kv_elem(__b3, a.n_pages, pid, slot, 0u, g, t_abs & 31u, tid, sg, lane, a.mode, a.kivi_bits) - mu_val;
                const float kn = norm_vec(kv);

                uint best_c = 0u;
                float best_cos = -2.0f;
                for (uint cb = 0u; cb < PROTO_K; cb += 4u) {
                    const uint bslot = (cb >> 2) & 1u;
                    const float s0 = simd_sum(kn * float(C_sh[cb + 0u][tid]));
                    const float s1 = simd_sum(kn * float(C_sh[cb + 1u][tid]));
                    const float s2 = simd_sum(kn * float(C_sh[cb + 2u][tid]));
                    const float s3 = simd_sum(kn * float(C_sh[cb + 3u][tid]));
                    if (lane == 0u) {
                        red4[bslot][sg][0] = s0; red4[bslot][sg][1] = s1;
                        red4[bslot][sg][2] = s2; red4[bslot][sg][3] = s3;
                    }
                    threadgroup_barrier(0);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; j++) {
                        const float tot = red4[bslot][0][j] + red4[bslot][1][j] + red4[bslot][2][j] + red4[bslot][3][j];
                        if (tot > best_cos) { best_cos = tot; best_c = cb + j; }
                    }
                }
                sum_sh[best_c][tid] += kn;
                if (tid == 0u) {
                    cnt_sh[best_c] += 1u;
                    if (best_cos < far_cos[best_c]) {
                        far_cos[best_c] = best_cos;
                        far_tok[best_c] = t_abs;
                    }
                }
            }
            threadgroup_barrier(0);

            // Mass-weighted cosine `e-means` EMA update (Algorithm 1, unit-sphere re-normalized).
            const float alpha = 0.04f + 0.16f * 0.5f * (1.0f + cosf(3.14159265f * float(step) / float(total_steps)));
            for (uint c = 0u; c < PROTO_K; c++) {
                const float cnt_f = float(cnt_sh[c]);
                if (cnt_sh[c] > 0u) {
                    const float u_new = (1.0f - alpha) * usage_sh[c] + alpha * cnt_f;
                    const float w = (alpha * cnt_f) / fmaxf(u_new, 1e-6f);
                    const float old_c = float(C_sh[c][tid]);
                    const float mean_b = sum_sh[c][tid] / cnt_f;
                    const float upd = old_c + w * (mean_b - old_c);
                    C_sh[c][tid] = h16(norm_vec(upd));
                }
            }
            threadgroup_barrier(0);
            if (tid < PROTO_K) {
                usage_sh[tid] = (1.0f - alpha) * usage_sh[tid] + alpha * float(cnt_sh[tid]);
            }
            threadgroup_barrier(0);
            step++;
        }

        // End-of-pass dead-centroid revival: split up to 4 highest-usage donors at their furthest angular outlier.
        if (pass + 1u < n_passes) {
            if (tid == 0u) {
                float u_sum = 0.0f;
                for (uint c = 0u; c < PROTO_K; c++) u_sum += usage_sh[c];
                const float u_thr = 0.05f * (u_sum / float(PROTO_K));
                uint rn = 0u;
                for (uint c = 0u; c < PROTO_K && rn < 4u; c++) {
                    if (usage_sh[c] >= u_thr) continue;
                    uint best_don = 0xFFFFFFFFu;
                    float best_u = u_thr * 4.0f;
                    for (uint d = 0u; d < PROTO_K; d++) {
                        if (d == c || far_tok[d] == 0xFFFFFFFFu) continue;
                        if (usage_sh[d] > best_u) { best_u = usage_sh[d]; best_don = d; }
                    }
                    if (best_don == 0xFFFFFFFFu) break;
                    rev_dst[rn] = c;
                    rev_tok[rn] = far_tok[best_don];
                    far_tok[best_don] = 0xFFFFFFFFu;
                    usage_sh[best_don] *= 0.5f;
                    usage_sh[c] = usage_sh[best_don];
                    rn++;
                }
                rev_n = rn;
            }
            threadgroup_barrier(0);
            const uint rn = rev_n;
            for (uint r = 0u; r < rn; r++) {
                const uint t_abs = rev_tok[r];
                const uint pid = PIDS[t_abs >> 5];
                const float kv = (pid != 0xFFFFFFFFu)
                    ? (e8_load_kv_elem(__b3, a.n_pages, pid, slot, 0u, g, t_abs & 31u, tid, sg, lane, a.mode, a.kivi_bits) - mu_val)
                    : 0.0f;
                C_sh[rev_dst[r]][tid] = h16(norm_vec(kv));
            }
            threadgroup_barrier(0);
        }
    }

    // 3. Store converged FP16 codebook + cone mean to global `CB[slot][g][0..PROTO_K+1][tid]`.
    h16 * dst = CB + (((ulong) slot * NKV + g) * (PROTO_K + 1u)) * HD;
    for (uint c = 0u; c < PROTO_K; c++) {
        dst[c * HD + tid] = C_sh[c][tid];
    }
    dst[PROTO_K * HD + tid] = h16(mu_val);
}

// ================================================================================================
// 6. Exact fixed-point int64 Abelian `e-means` accumulator (`k_proto_accum_pages`).
//    Deterministic assignment against frozen shared `CB` -> `(A + B) - B == A` bit-exact (`0.00` drift!)
//    under arbitrary non-prefix turn-boundary `forget()`. ZERO atomics, 100% coalesced!
//    Grid = (n_slots, NKV, 1), block = 128 (~16.5 KiB LDS).
//    Slots: 3 = KV pool, 5 = ProtoAccumArgs, 6 = const h16 * CB, 8 = const uint * PIDS, 9 = ProtoHeadState *.
extern "C" __global__ void __launch_bounds__(128, 2) k_proto_accum_pages(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
    void * __b5, void * __b6, void * __b7, void * __b8, void * __b9)
{
    const ProtoAccumArgs & a = *(const ProtoAccumArgs *) __b5;
    const h16 * CB = (const h16 *) __b6;
    const uint * PIDS = (const uint *) __b8;
    ProtoHeadState * STATES = (ProtoHeadState *) __b9;
    const uint slot = blockIdx.x, g = blockIdx.y;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31u;
    if (slot >= a.n_slots || g >= NKV) return;

    ProtoHeadState * st = STATES + ((ulong) a.seq * (ulong) a.n_slots + (ulong) slot) * NKV + g;
    if (a.reset_first) {
        if (tid == 0u) st->M_tot = 0u;
        if (tid < PROTO_K) st->cnt[tid] = 0u;
        for (uint c = 0u; c < PROTO_K; c++) {
            st->sum_k[c][tid] = 0;
            st->sum_k2[c][tid] = 0u;
            st->sum_v[c][tid] = 0;
        }
    }
    if (a.n_todo == 0u) return;

    __shared__ h16   C_sh[PROTO_K][HD];  // 16,384 B
    __shared__ float red4[2][4][4];      //    128 B

    const h16 * cb_src = CB + (((ulong) slot * NKV + g) * (PROTO_K + 1u)) * HD;
    for (uint c = 0u; c < PROTO_K; c++) {
        C_sh[c][tid] = cb_src[c * HD + tid];
    }
    const float mu_val = float(cb_src[PROTO_K * HD + tid]);
    threadgroup_barrier(0);

    uint n_valid_pages = 0u;

    for (uint pi = 0u; pi < a.n_todo; pi++) {
        const uint pid = PIDS[pi];
        if (pid == 0xFFFFFFFFu) continue;
        n_valid_pages++;

        const uchar * kh = nullptr;
        const uchar * vh = nullptr;
        bool k4 = true, v4 = true;
        float kz = 0.0f, kst = 0.0f, vz = 0.0f, vst = 0.0f;
        const uint w_idx4 = tid >> 3, w_sh4 = (tid & 7u) * 4u;
        const uint lo_idx3 = tid >> 4, lo_sh3 = (tid & 15u) * 2u;
        if (a.mode == 2u) {
            kh = kivi_half_cptr((const uchar *) __b3, a.n_pages, pid, slot, 0u, g, a.kivi_bits);
            vh = kivi_half_cptr((const uchar *) __b3, a.n_pages, pid, slot, 1u, g, a.kivi_bits);
            k4 = kivi_half_is_4b(0u, a.kivi_bits);
            v4 = kivi_half_is_4b(1u, a.kivi_bits);
            kz = KIVI_E3M4_LUT[kh[tid]]; kst = KIVI_UFP8_LUT[kh[HD + tid]] * (k4 ? (1.0f / 15.0f) : (1.0f / 7.0f));
            vz = KIVI_E3M4_LUT[vh[tid]]; vst = KIVI_UFP8_LUT[vh[HD + tid]] * (v4 ? (1.0f / 15.0f) : (1.0f / 7.0f));
        }

        for (uint t = 0u; t < KV_PAGE; t++) {
            float kv_, vv_;
            if (a.mode == 2u) {
                const uint qk = k4
                    ? ((((const uint *) (kh + KIVI4_Q4_OFF))[t * 16u + w_idx4] >> w_sh4) & 0xFu)
                    : (((((const uint *) (kh + KIVI3_LO2_OFF))[t * 8u + lo_idx3] >> lo_sh3) & 3u)
                       | (((((const uint *) (kh + KIVI3_HI1_OFF))[t * 4u + sg] >> lane) & 1u) << 2));
                const uint qv = v4
                    ? ((((const uint *) (vh + KIVI4_Q4_OFF))[t * 16u + w_idx4] >> w_sh4) & 0xFu)
                    : (((((const uint *) (vh + KIVI3_LO2_OFF))[t * 8u + lo_idx3] >> lo_sh3) & 3u)
                       | (((((const uint *) (vh + KIVI3_HI1_OFF))[t * 4u + sg] >> lane) & 1u) << 2));
                kv_ = kz + float(qk) * kst;
                vv_ = vz + float(qv) * vst;
            } else {
                kv_ = e8_load_kv_elem(__b3, a.n_pages, pid, slot, 0u, g, t, tid, sg, lane, a.mode, a.kivi_bits);
                vv_ = e8_load_kv_elem(__b3, a.n_pages, pid, slot, 1u, g, t, tid, sg, lane, a.mode, a.kivi_bits);
            }

            // Cone-centered cosine assignment against unit `C_sh` (norm of `kc` cancels out of argmax!).
            const float kc = kv_ - mu_val;
            uint best_c = 0u;
            float best_dot = -1e30f;
            for (uint cb = 0u; cb < PROTO_K; cb += 4u) {
                const uint bslot = (cb >> 2) & 1u;
                const float s0 = simd_sum(kc * float(C_sh[cb + 0u][tid]));
                const float s1 = simd_sum(kc * float(C_sh[cb + 1u][tid]));
                const float s2 = simd_sum(kc * float(C_sh[cb + 2u][tid]));
                const float s3 = simd_sum(kc * float(C_sh[cb + 3u][tid]));
                if (lane == 0u) {
                    red4[bslot][sg][0] = s0; red4[bslot][sg][1] = s1;
                    red4[bslot][sg][2] = s2; red4[bslot][sg][3] = s3;
                }
                threadgroup_barrier(0);
                #pragma unroll
                for (uint j = 0u; j < 4u; j++) {
                    const float tot = red4[bslot][0][j] + red4[bslot][1][j] + red4[bslot][2][j] + red4[bslot][3][j];
                    if (tot > best_dot) { best_dot = tot; best_c = cb + j; }
                }
            }

            // 100% coalesced exact 32-bit Abelian update across all 128 dims (`sum_k`, `sum_k2`, `sum_v`)!
            const double kvd = (double) kv_;
            const uint dk  = (uint) (int) llrint(kvd * PROTO_K_SCALE);
            const uint dk2 = (uint) llrint(kvd * kvd * PROTO_K2_SCALE);
            const uint dv  = (uint) (int) llrint((double) vv_ * PROTO_V_SCALE);
            if (a.sign >= 0) {
                st->sum_k[best_c][tid]  = (int) ((uint) st->sum_k[best_c][tid] + dk);
                st->sum_k2[best_c][tid] += dk2;
                st->sum_v[best_c][tid]  = (int) ((uint) st->sum_v[best_c][tid] + dv);
            } else {
                st->sum_k[best_c][tid]  = (int) ((uint) st->sum_k[best_c][tid] - dk);
                st->sum_k2[best_c][tid] -= dk2;
                st->sum_v[best_c][tid]  = (int) ((uint) st->sum_v[best_c][tid] - dv);
            }
            if (tid == 0u) {
                if (a.sign >= 0) st->cnt[best_c] += 1u;
                else if (st->cnt[best_c] > 0u) st->cnt[best_c] -= 1u;
            }
        }
    }

    if (tid == 0u) {
        const uint delta = n_valid_pages * (uint) KV_PAGE;
        if (a.sign >= 0) st->M_tot += delta;
        else st->M_tot = (st->M_tot > delta) ? (st->M_tot - delta) : 0u;
    }
}

// Normalize `ProtoHeadState[seq][slot][g]` (32-bit, exact, host RAM) into `PROTO_K` evaluator atoms (fp16, VRAM).
// Atom 0's `m_tot` caches `M_tot` in VRAM so neither `at_proto_fold` nor `k_proto_eval_b` touches host RAM.
// Grid = (n_slots, NKV, 1), block = 128. Slots: 5 = ProtoAtomArgs, 9 = state, 10 = atoms.
extern "C" __global__ void __launch_bounds__(128, 2) k_proto_atoms(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
    void * __b6, void * __b7, void * __b8, void * __b9, void * __b10)
{
    const ProtoAtomArgs & a = *(const ProtoAtomArgs *) __b5;
    const ProtoHeadState * ST = (const ProtoHeadState *) __b9;
    ProtoAtomFull * OUT = (ProtoAtomFull *) __b10;
    const uint slot = blockIdx.x, g = blockIdx.y, tid = threadIdx.x;
    if (slot >= a.n_slots || g >= NKV) return;
    const ulong head_id = ((ulong) a.seq * (ulong) a.n_slots + (ulong) slot) * NKV + g;
    const ProtoHeadState * st = ST + head_id;
    ProtoAtomFull * out = OUT + head_id * PROTO_K;
    const ulong m_tot = (ulong) st->M_tot;
    for (uint c = 0u; c < PROTO_K; c++) {
        const uint cnt = st->cnt[c];
        if (cnt == 0u) {
            out[c].mu_k[tid] = h16(0.0f);
            out[c].var_k[tid] = h16(0.0f);
            out[c].mu_v[tid] = h16(0.0f);
            if (tid == 0u) {
                out[c].count = 0.0;
                out[c].m_tot = (c == 0u) ? m_tot : 0ull;
            }
            continue;
        }
        const double inv_cnt = 1.0 / (double) cnt;
        const double mk = (double) st->sum_k[c][tid] * (PROTO_K_INV * inv_cnt);
        const double mk2 = (double) st->sum_k2[c][tid] * (PROTO_K2_INV * inv_cnt);
        out[c].mu_k[tid] = h16((float) mk);
        out[c].var_k[tid] = h16((float) fmax(0.0, mk2 - mk * mk));
        out[c].mu_v[tid] = h16((float) ((double) st->sum_v[c][tid] * (PROTO_V_INV * inv_cnt)));
        if (tid == 0u) {
            out[c].count = (double) cnt;
            out[c].m_tot = (c == 0u) ? m_tot : 0ull;
        }
    }
}

// ================================================================================================
// 7. O(1) Modular `e-means` Parametric Memory evaluator (`k_proto_eval_b`, ZERO KV pool reads!).
//    Evaluates stream `seq`'s live K=64 exact Abelian prototypes PLUS any mounted external `.ipm`
//    `ProtoAtom` modules in IEEE-754 FP64 max-shifted online softmax, collapsing all of them into
//    ONE exact `SteinTok (l_bg, v_bg)` guaranteed to lie inside the convex hull of real V vectors!
//    Grid = (n_reqs, NKV, 1), block = 128 (~256 B LDS).
//    Slots: 1 = PB, 2 = A, 5 = ProtoEvalBArgs.
extern "C" __global__ void k_proto_eval_b(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5)
{
    const uchar * PB = (const uchar *) __b1;
    const float * A = (const float *) __b2;
    const ProtoEvalBArgs & a = *(const ProtoEvalBArgs *) __b5;
    const uint r = blockIdx.x, g = blockIdx.y;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31u;
    if (r >= a.n_reqs || g >= NKV) return;

    const E8BatchReq rq = ((const E8BatchReq *) a.reqs_ptr)[r];
    SteinTok * out = ((SteinTok *) a.out_ptr) + (ulong) rq.list_slot * NKV + g;

    if (rq.sink_off == 0xFFFFFFFFu) {
        if (tid < 3u) out->l_bg[tid] = -INFINITY;
        return;
    }

    const ulong head_id = ((ulong) rq.seq * (ulong) a.n_slots + (ulong) a.slot) * NKV + g;
    const ProtoAtomFull * AT = (a.atom_ptr != 0ull)
        ? (((const ProtoAtomFull *) a.atom_ptr) + head_id * (ulong) PROTO_K)
        : nullptr;
    const ProtoHeadState * st = (a.proto_ptr != 0ull)
        ? (((const ProtoHeadState *) a.proto_ptr) + head_id)
        : nullptr;
    const bool proto_only = (rq.proto_flags & 2u) != 0u;
    // Prefer VRAM `AT[0].m_tot` so decode never touches host-RAM `ProtoHeadState` unless `INK_PROTO_ATOMS=0`.
    const ulong M_tot = (AT != nullptr) ? AT[0].m_tot : ((st != nullptr) ? (ulong) st->M_tot : 0ull);
    const ulong M_bg = proto_only
        ? M_tot
        : ((rq.n_cand > rq.top_k) ? ((ulong) (rq.n_cand - rq.top_k) * (ulong) KV_PAGE) : 0ull);
    // The fold's mass is the unselected candidate mass, but the prototype state only covers pages
    // that `summarize_full_pages`/`sync_stein_stream` have accumulated so far. During prefill that
    // state lags the chunk (it is extended per chunk), so never extrapolate beyond the mass it
    // actually represents: `M_bg > M_tot` would inflate old context to cover the chunk's own pages.
    const double eff_ratio = (M_tot > 0ull && M_bg > 0ull)
        ? (fmin(fmin((double) M_bg, (double) M_tot), (double) PROTO_MASS_CAP) / (double) M_tot)
        : 0.0;
    const bool has_mod = (a.mod_ptr != 0ull) && (a.mod_n_atoms > 0u);

    if (eff_ratio <= 0.0 && !has_mod) {
        if (tid < 3u) out->l_bg[tid] = -INFINITY;
        return;
    }

    __shared__ float  red[4][3];
    __shared__ double dred[2][4][6];

    // 1. Prepare 3 query heads in native space (exact qclip + QK_CLIP + tau / sqrt(128)).
    const float * qptr = A + (ulong) rq.q_off;
    const float * qclip = (const float *) (PB + a.qclip_w);
    double q_nat[3];
    #pragma unroll
    for (int h = 0; h < 3; h++) {
        const uint H = g * 3u + (uint) h;
        const float qv = qptr[H * HD + tid] * qclip[H * HD + tid];
        q_nat[h] = (double) qv;
        const float s = simd_sum(qv * qv);
        if (lane == 0u) red[sg][h] = s;
    }
    threadgroup_barrier(0);
    #pragma unroll
    for (int h = 0; h < 3; h++) {
        const float tot = red[0][h] + red[1][h] + red[2][h] + red[3][h];
        const float f = clamp(QK_CLIP / (sqrtf(tot) + 1e-6f), 0.0f, 1.0f) * rq.tau * 0.08838834764831845f;
        q_nat[h] *= (double) f;
    }

    const float * sink_p = A + (ulong) rq.sink_off + g * 3u;
    const bool use_tcut = (a.tcut_ptr != 0ull) && !proto_only && (rq.top_k > 0u) && (rq.n_cand > rq.top_k);
    const float * tcut_p = use_tcut ? ((const float *) a.tcut_ptr + ((ulong) rq.list_slot * NKV + g) * 3u) : nullptr;
    double sink_d[3], tcut_d[3];
    #pragma unroll
    for (int h = 0; h < 3; h++) {
        sink_d[h] = (double) sink_p[h];
        tcut_d[h] = (tcut_p != nullptr && isfinite(tcut_p[h])) ? (double) tcut_p[h] : 1e30;
    }

    double m_max[3] = {-1e300, -1e300, -1e300};
    double l_sum[3] = {0.0, 0.0, 0.0};
    double o_acc[3] = {0.0, 0.0, 0.0};
    uint dbuf = 0u;

    // 2. Evaluate stream's live K=64 exact Abelian prototypes with Power-Law Log-Damped MGF.
    //    `atom_ptr` selects the normalized fp16 atoms (`k_proto_atoms`) over the i64 accumulator:
    //    same formula, 4x less state traffic. `0` keeps the exact-state path for A/B.
    auto eval_cluster = [&](double cnt_d, double mk, double var_d, double mv) {
        {
            const uint bslot = dbuf & 1u;
            dbuf++;
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                double d = q_nat[h] * mk;
                double v = q_nat[h] * q_nat[h] * var_d;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    d += __shfl_xor(d, off, 32);
                    v += __shfl_xor(v, off, 32);
                }
                if (lane == 0u) {
                    dred[bslot][sg][h] = d;
                    dred[bslot][sg][3 + h] = v;
                }
            }
            threadgroup_barrier(0);
            const double log_w = log(cnt_d * eff_ratio);
            const double mgf_c = (double) a.mgf_c;
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                const double dot_h = dred[bslot][0][h] + dred[bslot][1][h] + dred[bslot][2][h] + dred[bslot][3][h];
                const double qvk_h = fmax(0.0, dred[bslot][0][3 + h] + dred[bslot][1][3 + h] + dred[bslot][2][3 + h] + dred[bslot][3][3 + h]);
                const double mgf = (mgf_c > 0.0) ? (mgf_c * log1p(0.5 * qvk_h / mgf_c)) : 0.0;
                const double sc = fmin(dot_h + mgf, tcut_d[h]);
                const double logit = sc + log_w - sink_d[h];
                if (logit > m_max[h]) {
                    const double decay = (m_max[h] > -1e200) ? exp(m_max[h] - logit) : 0.0;
                    l_sum[h] = l_sum[h] * decay + 1.0;
                    o_acc[h] = o_acc[h] * decay + mv;
                    m_max[h] = logit;
                } else {
                    const double w = exp(logit - m_max[h]);
                    l_sum[h] += w;
                    o_acc[h] += w * mv;
                }
            }
        }
    };
    if (eff_ratio > 0.0) {
        if (AT != nullptr) {
            for (uint c = 0u; c < PROTO_K; c++) {
                const double cnt_d = AT[c].count;
                if (cnt_d <= 0.0) continue;
                eval_cluster(cnt_d, (double) float(AT[c].mu_k[tid]), (double) float(AT[c].var_k[tid]),
                             (double) float(AT[c].mu_v[tid]));
            }
        } else {
            for (uint c = 0u; c < PROTO_K; c++) {
                const uint cnt = st->cnt[c];
                if (cnt == 0u) continue;
                const double inv_cnt = 1.0 / (double) cnt;
                const double mk = (double) st->sum_k[c][tid] * (PROTO_K_INV * inv_cnt);
                const double mk2 = (double) st->sum_k2[c][tid] * (PROTO_K2_INV * inv_cnt);
                eval_cluster((double) cnt, mk, fmax(0.0, mk2 - mk * mk),
                             (double) st->sum_v[c][tid] * (PROTO_V_INV * inv_cnt));
            }
        }
    }

    // 3. Evaluate any mounted modular `.ipm` cartridges (`ProtoAtom`) in the EXACT same online softmax!
    if (has_mod) {
        const ProtoAtom * MOD = ((const ProtoAtom *) a.mod_ptr) + ((ulong) a.slot * NKV + g) * (ulong) a.mod_n_atoms;
        double mod_tot = 0.0;
        for (uint m = 0u; m < a.mod_n_atoms; m++) {
            const double mc = MOD[m].count;
            if (mc > 0.0 && isfinite(mc)) mod_tot += mc;
        }
        const double mod_scale = (mod_tot > PROTO_MASS_CAP) ? (PROTO_MASS_CAP / mod_tot) : 1.0;
        for (uint m = 0u; m < a.mod_n_atoms; m++) {
            const double cnt = MOD[m].count;
            if (!(cnt > 0.0) || !isfinite(cnt)) continue;
            const double mk = (double) float(MOD[m].mu_k[tid]);
            const double mv = (double) float(MOD[m].mu_v[tid]);
            const uint bslot = dbuf & 1u;
            dbuf++;
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                double d = q_nat[h] * mk;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) d += __shfl_xor(d, off, 32);
                if (lane == 0u) dred[bslot][sg][h] = d;
            }
            threadgroup_barrier(0);
            const double log_w = log(cnt * mod_scale);
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                const double dot_h = dred[bslot][0][h] + dred[bslot][1][h] + dred[bslot][2][h] + dred[bslot][3][h];
                const double logit = dot_h + log_w - sink_d[h];
                if (logit > m_max[h]) {
                    const double decay = (m_max[h] > -1e200) ? exp(m_max[h] - logit) : 0.0;
                    l_sum[h] = l_sum[h] * decay + 1.0;
                    o_acc[h] = o_acc[h] * decay + mv;
                    m_max[h] = logit;
                } else {
                    const double w = exp(logit - m_max[h]);
                    l_sum[h] += w;
                    o_acc[h] += w * mv;
                }
            }
        }
    }

    // 4. Emit ONE exact SteinTok (l_bg = log Z_param, v_bg = O_param / Z_param in convex hull of V!).
    #pragma unroll
    for (int h = 0; h < 3; h++) {
        if (l_sum[h] > 0.0 && m_max[h] > -1e200) {
            const double lbg = m_max[h] + log(l_sum[h]);
            const double vbg = o_acc[h] / l_sum[h];
            if (tid == 0u) out->l_bg[h] = isfinite(lbg) ? (float) lbg : -INFINITY;
            out->v_bg[h][tid] = isfinite(vbg) ? (float) vbg : 0.0f;
        } else {
            if (tid == 0u) out->l_bg[h] = -INFINITY;
            out->v_bg[h][tid] = 0.0f;
        }
    }
}

// ================================================================================================
// 8. Per-stream GPU 2-Hop Subquadratic Splat Index (`SubQ2`, ZERO shared frozen codebook, ZERO CPU sync).
//    Operates purely on `PageE8Desc` (works identically across fp16, kv8, kivi64, kivi72, --kv-host, --kv-disk).
//
//    8a. `k_subq_fit_stream`: fits `SUBQ_K = 256` cone-centered cosine `e-means` centroids directly on
//        this stream's own half-pages (2 microbatch passes + dead-centroid revival). Uses `mu_var_ptr`
//        (`8 MiB`) temporarily as FP32 `sum[256][128]` scratch before `k_subq_build_csr` writes final FP16 splats.
//        Grid = (n_slots, NKV, 1), block = 128 (~4.5 KiB LDS).
extern "C" __global__ void __launch_bounds__(128, 2) k_subq_fit_stream(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5)
{
    const SubQBuildArgs & a = *(const SubQBuildArgs *) __b5;
    const uint slot = blockIdx.x, g = blockIdx.y;
    const uint tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u;
    if (slot >= a.n_slots || g >= NKV || a.nc == 0u) return;

    const uint * KEYS = (const uint *) a.keys_ptr;
    const PageE8Desc * DESC = (const PageE8Desc *) a.desc_ptr;
    const ulong head_id = (ulong) slot * NKV + g;
    h16 * CB = ((h16 *) a.cb_ptr) + head_id * ((SUBQ_K + 1u) * HD);
    float * SUM_G = ((float *) a.mu_var_ptr) + head_id * (SUBQ_K * HD);

    __shared__ uint  cnt_sh[SUBQ_K];      // 1,024 B
    __shared__ float usage_sh[SUBQ_K];    // 1,024 B
    __shared__ float far_cos[SUBQ_K];     // 1,024 B
    __shared__ uint  far_hidx[SUBQ_K];    // 1,024 B
    __shared__ float red4[2][4][4];       //   128 B
    __shared__ uint  rev_dst[16], rev_hidx[16], rev_n;

    const uint n_half = a.nc * 2u;
    const uint s_max = min(n_half, 1024u);

    auto load_half = [&](uint hidx) -> float {
        const uint ci = hidx >> 1;
        const uint key = KEYS[ci];
        const PageE8Desc d = DESC[((ulong) key * (ulong) a.n_slots + (ulong) slot) * NKV + g];
        float klo, khi;
        e8_decode_half_lane(d, tid, lane, klo, khi);
        return (hidx & 1u) ? khi : klo;
    };
    auto norm_vec = [&](float v) -> float {
        const float s = simd_sum(v * v);
        if (lane == 0u) red4[0][sg][0] = s;
        threadgroup_barrier(0);
        const float tot = red4[0][0][0] + red4[0][1][0] + red4[0][2][0] + red4[0][3][0];
        threadgroup_barrier(0);
        return v * rsqrtf(fmaxf(tot, 1e-12f));
    };

    // 1. Exact stream cone mean `mu_val`.
    float mu_acc = 0.0f;
    for (uint si = 0u; si < s_max; si++) {
        const uint hidx = (uint) (((ulong) si * (ulong) n_half) / (ulong) s_max);
        mu_acc += load_half(hidx);
    }
    const float mu_val = mu_acc / float(s_max);
    CB[SUBQ_K * HD + tid] = h16(mu_val);

    // 2. Deterministic evenly-spaced unit cone-centered initialization of all 256 centroids.
    for (uint c = 0u; c < SUBQ_K; c++) {
        const uint hidx = (uint) (((ulong) c * (ulong) n_half) / (ulong) SUBQ_K);
        const float x = load_half(hidx) - mu_val;
        CB[c * HD + tid] = h16(norm_vec(x));
    }
    usage_sh[tid] = 1e-4f;
    usage_sh[tid + 128u] = 1e-4f;
    threadgroup_barrier(0);

    // 3. 2 streaming cosine `e-means` passes (microbatch 256, cosine alpha schedule, dead-centroid revival).
    const uint n_passes = 2u;
    const uint mb_size = 256u;
    const uint n_mb = (s_max + mb_size - 1u) / mb_size;
    const uint total_steps = max(1u, n_passes * n_mb);
    uint step = 0u;

    for (uint pass = 0u; pass < n_passes; pass++) {
        far_cos[tid] = 2.0f; far_cos[tid + 128u] = 2.0f;
        far_hidx[tid] = 0xFFFFFFFFu; far_hidx[tid + 128u] = 0xFFFFFFFFu;
        threadgroup_barrier(0);

        for (uint mb0 = 0u; mb0 < s_max; mb0 += mb_size) {
            const uint mb1 = min(s_max, mb0 + mb_size);
            for (uint c = 0u; c < SUBQ_K; c++) SUM_G[c * HD + tid] = 0.0f;
            cnt_sh[tid] = 0u; cnt_sh[tid + 128u] = 0u;
            threadgroup_barrier(0);

            for (uint si = mb0; si < mb1; si++) {
                const uint hidx = (uint) (((ulong) si * (ulong) n_half) / (ulong) s_max);
                const float xn = norm_vec(load_half(hidx) - mu_val);

                uint best_c = 0u;
                float best_cos = -2.0f;
                for (uint cb = 0u; cb < SUBQ_K; cb += 4u) {
                    const uint bslot = (cb >> 2) & 1u;
                    const float s0 = simd_sum(xn * float(CB[(cb + 0u) * HD + tid]));
                    const float s1 = simd_sum(xn * float(CB[(cb + 1u) * HD + tid]));
                    const float s2 = simd_sum(xn * float(CB[(cb + 2u) * HD + tid]));
                    const float s3 = simd_sum(xn * float(CB[(cb + 3u) * HD + tid]));
                    if (lane == 0u) {
                        red4[bslot][sg][0] = s0; red4[bslot][sg][1] = s1;
                        red4[bslot][sg][2] = s2; red4[bslot][sg][3] = s3;
                    }
                    threadgroup_barrier(0);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; j++) {
                        const float tot = red4[bslot][0][j] + red4[bslot][1][j] + red4[bslot][2][j] + red4[bslot][3][j];
                        if (tot > best_cos) { best_cos = tot; best_c = cb + j; }
                    }
                }
                SUM_G[best_c * HD + tid] += xn;
                if (tid == 0u) {
                    cnt_sh[best_c] += 1u;
                    if (best_cos < far_cos[best_c]) {
                        far_cos[best_c] = best_cos;
                        far_hidx[best_c] = hidx;
                    }
                }
            }
            threadgroup_barrier(0);

            const float alpha = 0.05f + 0.25f * 0.5f * (1.0f + cosf(3.14159265f * float(step) / float(total_steps)));
            for (uint c = 0u; c < SUBQ_K; c++) {
                const uint cnt = cnt_sh[c];
                if (cnt > 0u) {
                    const float cf = float(cnt);
                    const float u_new = (1.0f - alpha) * usage_sh[c] + alpha * cf;
                    const float w = (alpha * cf) / fmaxf(u_new, 1e-6f);
                    const float old_c = float(CB[c * HD + tid]);
                    const float mean_b = SUM_G[c * HD + tid] / cf;
                    CB[c * HD + tid] = h16(norm_vec(old_c + w * (mean_b - old_c)));
                }
            }
            threadgroup_barrier(0);
            usage_sh[tid] = (1.0f - alpha) * usage_sh[tid] + alpha * float(cnt_sh[tid]);
            usage_sh[tid + 128u] = (1.0f - alpha) * usage_sh[tid + 128u] + alpha * float(cnt_sh[tid + 128u]);
            threadgroup_barrier(0);
            step++;
        }

        if (pass + 1u < n_passes) {
            if (tid == 0u) {
                float u_sum = 0.0f;
                for (uint c = 0u; c < SUBQ_K; c++) u_sum += usage_sh[c];
                const float u_thr = 0.05f * (u_sum / float(SUBQ_K));
                uint rn = 0u;
                for (uint c = 0u; c < SUBQ_K && rn < 16u; c++) {
                    if (usage_sh[c] >= u_thr) continue;
                    uint best_don = 0xFFFFFFFFu;
                    float best_u = u_thr * 3.0f;
                    for (uint d = 0u; d < SUBQ_K; d++) {
                        if (d == c || far_hidx[d] == 0xFFFFFFFFu) continue;
                        if (usage_sh[d] > best_u) { best_u = usage_sh[d]; best_don = d; }
                    }
                    if (best_don == 0xFFFFFFFFu) break;
                    rev_dst[rn] = c;
                    rev_hidx[rn] = far_hidx[best_don];
                    far_hidx[best_don] = 0xFFFFFFFFu;
                    usage_sh[best_don] *= 0.5f;
                    usage_sh[c] = usage_sh[best_don];
                    rn++;
                }
                rev_n = rn;
            }
            threadgroup_barrier(0);
            const uint rn = rev_n;
            for (uint r = 0u; r < rn; r++) {
                const float x = load_half(rev_hidx[r]) - mu_val;
                CB[rev_dst[r] * HD + tid] = h16(norm_vec(x));
            }
            threadgroup_barrier(0);
        }
    }
}

// 8b. `k_subq_assign_stream`: massively parallel half-page bucket assignment against per-stream `CB`.
//     Grid = (ceil(nc / 8), NKV, n_slots), block = 128 (~256 B LDS).
extern "C" __global__ void __launch_bounds__(128, 4) k_subq_assign_stream(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5)
{
    const SubQBuildArgs & a = *(const SubQBuildArgs *) __b5;
    const uint ci0 = blockIdx.x * 8u;
    const uint g = blockIdx.y;
    const uint slot = blockIdx.z;
    const uint tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u;
    if (slot >= a.n_slots || g >= NKV || ci0 >= a.nc) return;

    const uint * KEYS = (const uint *) a.keys_ptr;
    const PageE8Desc * DESC = (const PageE8Desc *) a.desc_ptr;
    const ulong head_id = (ulong) slot * NKV + g;
    const h16 * CB = ((const h16 *) a.cb_ptr) + head_id * ((SUBQ_K + 1u) * HD);
    ushort * ASSIGN = ((ushort *) a.assign_ptr) + head_id * ((ulong) a.nc * 2u);

    __shared__ float red4[2][4][8]; // 256 B: 4 centroids x (lo, hi)

    const float mu_val = float(CB[SUBQ_K * HD + tid]);
    const uint ci1 = min(a.nc, ci0 + 8u);

    for (uint ci = ci0; ci < ci1; ci++) {
        const uint key = KEYS[ci];
        const PageE8Desc d = DESC[((ulong) key * (ulong) a.n_slots + (ulong) slot) * NKV + g];
        float klo, khi;
        e8_decode_half_lane(d, tid, lane, klo, khi);
        // Unit-centroid cosine argmax does not require dividing `kc` by `||kc||`!
        const float xl = klo - mu_val;
        const float xh = khi - mu_val;

        uint best_lo = 0u, best_hi = 0u;
        float dot_lo = -1e30f, dot_hi = -1e30f;
        for (uint cb = 0u; cb < SUBQ_K; cb += 4u) {
            const uint bslot = (cb >> 2) & 1u;
            const float c0 = float(CB[(cb + 0u) * HD + tid]);
            const float c1 = float(CB[(cb + 1u) * HD + tid]);
            const float c2 = float(CB[(cb + 2u) * HD + tid]);
            const float c3 = float(CB[(cb + 3u) * HD + tid]);
            const float l0 = simd_sum(xl * c0), l1 = simd_sum(xl * c1), l2 = simd_sum(xl * c2), l3 = simd_sum(xl * c3);
            const float h0 = simd_sum(xh * c0), h1 = simd_sum(xh * c1), h2 = simd_sum(xh * c2), h3 = simd_sum(xh * c3);
            if (lane == 0u) {
                red4[bslot][sg][0] = l0; red4[bslot][sg][1] = l1; red4[bslot][sg][2] = l2; red4[bslot][sg][3] = l3;
                red4[bslot][sg][4] = h0; red4[bslot][sg][5] = h1; red4[bslot][sg][6] = h2; red4[bslot][sg][7] = h3;
            }
            threadgroup_barrier(0);
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                const float tl = red4[bslot][0][j] + red4[bslot][1][j] + red4[bslot][2][j] + red4[bslot][3][j];
                const float th = red4[bslot][0][4u + j] + red4[bslot][1][4u + j] + red4[bslot][2][4u + j] + red4[bslot][3][4u + j];
                if (tl > dot_lo) { dot_lo = tl; best_lo = cb + j; }
                if (th > dot_hi) { dot_hi = th; best_hi = cb + j; }
            }
        }
        if (tid == 0u) {
            ASSIGN[ci * 2u + 0u] = (ushort) best_lo;
            ASSIGN[ci * 2u + 1u] = (ushort) best_hi;
        }
    }
}

// 8c. `k_subq_build_csr`: zero-global-atomic CSR builder + exact native-space Gaussian Splat `(mu_k, var_k)`.
//     Grid = (n_slots, NKV, 1), block = 256 (~3 KiB LDS).
extern "C" __global__ void __launch_bounds__(256, 2) k_subq_build_csr(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5)
{
    const SubQBuildArgs & a = *(const SubQBuildArgs *) __b5;
    const uint slot = blockIdx.x, g = blockIdx.y;
    const uint tid = threadIdx.x;
    if (slot >= a.n_slots || g >= NKV || a.nc == 0u) return;

    const uint * KEYS = (const uint *) a.keys_ptr;
    const PageE8Desc * DESC = (const PageE8Desc *) a.desc_ptr;
    const ulong head_id = (ulong) slot * NKV + g;
    const ushort * ASSIGN = ((const ushort *) a.assign_ptr) + head_id * ((ulong) a.nc * 2u);
    h16 * MU_K = ((h16 *) a.mu_var_ptr) + head_id * (2u * SUBQ_K * HD);
    h16 * VAR_K = MU_K + SUBQ_K * HD;
    uint * OFF = ((uint *) a.off_ptr) + head_id * (SUBQ_K + 1u);
    uint * POST = ((uint *) a.post_ptr) + head_id * (ulong) a.post_stride;

    __shared__ uint cnt_sh[SUBQ_K];        // 1,024 B
    __shared__ uint off_sh[SUBQ_K + 1u];   // 1,028 B
    __shared__ uint cur_sh[SUBQ_K];        // 1,024 B
    __shared__ uint  sk_ci[SUBQ_SKEL_M];   //   256 B
    __shared__ float sk_v[SUBQ_SKEL_M];    //   256 B

    cnt_sh[tid] = 0u;
    threadgroup_barrier(0);

    // Pass A: Count unique page postings per splat bucket (dedup if `b_lo == b_hi`).
    for (uint ci = tid; ci < a.nc; ci += 256u) {
        const uint blo = min((uint) ASSIGN[ci * 2u + 0u], SUBQ_K - 1u);
        const uint bhi = min((uint) ASSIGN[ci * 2u + 1u], SUBQ_K - 1u);
        atomicAdd(&cnt_sh[blo], 1u);
        if (bhi != blo) atomicAdd(&cnt_sh[bhi], 1u);
    }
    threadgroup_barrier(0);

    if (tid == 0u) {
        uint acc = 0u;
        for (uint b = 0u; b < SUBQ_K; b++) {
            off_sh[b] = acc;
            cur_sh[b] = acc;
            acc += cnt_sh[b];
        }
        off_sh[SUBQ_K] = acc;
    }
    threadgroup_barrier(0);

    OFF[tid] = off_sh[tid];
    if (tid == 0u) OFF[SUBQ_K] = off_sh[SUBQ_K];

    // Pass B: Scatter `ci` into CSR `POST`.
    for (uint ci = tid; ci < a.nc; ci += 256u) {
        const uint blo = min((uint) ASSIGN[ci * 2u + 0u], SUBQ_K - 1u);
        const uint bhi = min((uint) ASSIGN[ci * 2u + 1u], SUBQ_K - 1u);
        const uint p0 = atomicAdd(&cur_sh[blo], 1u);
        if (p0 < a.post_stride) POST[p0] = ci;
        if (bhi != blo) {
            const uint p1 = atomicAdd(&cur_sh[bhi], 1u);
            if (p1 < a.post_stride) POST[p1] = ci;
        }
    }
    threadgroup_barrier(0);

    // Pass C: Compute exact native-space Gaussian Splat `(mu_k, var_k)` for all 256 buckets (2 buckets in parallel!).
    const uint half = tid >> 7;        // 0 or 1
    const uint d = tid & 127u;         // dim 0..127
    const uint lane = d & 31u;
    for (uint b = half; b < SUBQ_K; b += 2u) {
        const uint p0 = off_sh[b];
        const uint p1 = min(off_sh[b + 1u], a.post_stride);
        if (p0 >= p1) {
            MU_K[b * HD + d] = h16(0.0f);
            VAR_K[b * HD + d] = h16(0.0f);
            continue;
        }
        // Fixed-point moments: `POST` is built by an atomic scatter, so its order is not stable
        // across launches. A float sum here would make the splats (and the page selection that reads
        // them) differ run to run. `i64` addition is associative, so the bucket is a pure function of
        // its posting set. Scale 2^12 leaves |q| <= 2^19 and q^2 * nc <= 2^50 for a 4K-page list.
        long long isx = 0, isx2 = 0;
        uint nv = 0u;
        for (uint p = p0; p < p1; p++) {
            const uint ci = POST[p];
            const uint blo = min((uint) ASSIGN[ci * 2u + 0u], SUBQ_K - 1u);
            const uint bhi = min((uint) ASSIGN[ci * 2u + 1u], SUBQ_K - 1u);
            const uint key = KEYS[ci];
            const PageE8Desc desc = DESC[((ulong) key * (ulong) a.n_slots + (ulong) slot) * NKV + g];
            float klo, khi;
            e8_decode_half_lane(desc, d, lane, klo, khi);
            if (blo == b) { const long long q = (long long) llroundf(klo * 4096.0f); isx += q; isx2 += q * q; nv++; }
            if (bhi == b) { const long long q = (long long) llroundf(khi * 4096.0f); isx += q; isx2 += q * q; nv++; }
        }
        const double inv = (nv > 0u) ? (1.0 / (double) nv) : 0.0;
        const double mk = (double) isx * inv / 4096.0;
        const double vk = fmax(0.0, (double) isx2 * inv / (4096.0 * 4096.0) - mk * mk);
        MU_K[b * HD + d] = h16((float) mk);
        VAR_K[b * HD + d] = h16((float) vk);
    }

    // Pass D: page-level outlier skeleton. The bucket mean dilutes a coherent needle by the
    // bucket population; keep the top-M pages by centered half-norm and exact-score them in Hop-2.
    // `norm_ptr` aliases `assign_ptr` (same byte size) after Pass C has finished reading ASSIGN.
    threadgroup_barrier(0);
    h16 * CB = ((h16 *) a.cb_ptr) + head_id * ((SUBQ_K + 1u) * HD);
    float * NORM = (float *) a.norm_ptr + head_id * (ulong) a.norm_stride;
    const uint warp = tid >> 5u;
    const uint wlane = tid & 31u;
    for (uint ci = warp; ci < a.nc; ci += 8u) {
        const uint key = KEYS[ci];
        const PageE8Desc desc = DESC[((ulong) key * (ulong) a.n_slots + (ulong) slot) * NKV + g];
        float sl = 0.0f, sh = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 4u; k++) {
            const uint dd = wlane + k * 32u;
            float klo, khi;
            e8_decode_half_lane(desc, dd, wlane, klo, khi);
            const float mu = float(CB[SUBQ_K * HD + dd]);
            const float cl = klo - mu, ch = khi - mu;
            sl += cl * cl;
            sh += ch * ch;
        }
        sl = simd_sum(sl);
        sh = simd_sum(sh);
        if (wlane == 0u) NORM[ci] = fmaxf(sl, sh);
    }
    threadgroup_barrier(0);
    if (tid == 0u) {
        const uint M = min(a.skel_m, a.nc);
        uint n = 0u;
        for (uint ci = 0u; ci < a.nc; ci++) {
            const float v = NORM[ci];
            if (n < M || v > sk_v[n - 1u] || (v == sk_v[n - 1u] && ci < sk_ci[n - 1u])) {
                uint pos = (n < M) ? n : (M - 1u);
                while (pos > 0u && (v > sk_v[pos - 1u] || (v == sk_v[pos - 1u] && ci < sk_ci[pos - 1u]))) {
                    sk_v[pos] = sk_v[pos - 1u];
                    sk_ci[pos] = sk_ci[pos - 1u];
                    pos--;
                }
                sk_v[pos] = v;
                sk_ci[pos] = ci;
                if (n < M) n++;
            }
        }
        uint * SKEL = (uint *) a.skel_ptr + head_id * (ulong) a.skel_m;
        for (uint i = 0u; i < a.skel_m; i++) SKEL[i] = (i < n) ? sk_ci[i] : 0u;
    }
}

#endif
