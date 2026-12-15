// Platonic E8 240-root lattice sparse descriptors + per-KV-group Round-Robin Top-K +
// Cross-Layer Ballot Carry + Modular GPU `e-means` Parametric Memory (`ProtoMem`).
// See `docs/sparse-attention.md` and `src/proto_mem.rs`.
// Included from `src/hip_paged.hip` after `src/hip_kivi.hip`; registered in `build.rs`.
#ifndef HIP_E8_HIP
#define HIP_E8_HIP

#define E8_DESC_BYTES   96u
#define E8_HAAR_GAMMA   0.85f
#define E8_SPREAD_BETA  0.20f
#define E8_SPREAD_STEP  0.05f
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

#define SUBQ_K_MAX       1024u
#define SUBQ_MAX_PROBE_U 96u
#define SUBQ_SKEL_M      64u

// 96-byte (16-byte aligned) 4 x sub-8 Platonic E8 + Haar descriptor per (page, slot, g).
// Zero per-sequence k_dc dependency: uses only the frozen model-universal ProtoMem codebook
// (or degrades cleanly to page-local Haar 2+3 when cb_ptr == 0); zero-copy shareable across
// prefix cache, .ikv, SCR, and swarms.
struct PageE8Desc {
    uchar  kb_idx[2][16];  // 32 B: 2 residual E8 stages for H8(k_bar - mu_K - cb_sc * CB[cb_idx])
    uchar  dh_idx[16];     // 16 B: 1 E8 stage for H8(d_half) = H8(((s2+s3) - (s0+s1)) / 4)
    uchar  dl_idx[16];     // 16 B: 1 E8 stage for H8(d_lo)   = H8((s1 - s0) / 2)
    uchar  dr_idx[16];     // 16 B: 1 E8 stage for H8(d_hi)   = H8((s3 - s2) / 2)
    ushort kb_sc[2];       //  4 B: fp16 stage scales for k_bar residual
    ushort dh_sc;          //  2 B: fp16 stage scale for d_half
    ushort dl_sc;          //  2 B: fp16 stage scale for d_lo
    ushort dr_sc;          //  2 B: fp16 stage scale for d_hi
    ushort cb_sc;          //  2 B: fp16 projection scale along CB[cb_idx] (0 if no CB)
    uchar  cb_idx;         //  1 B: nearest ProtoMem centroid (0..63)
    uchar  spr[3];         //  3 B: 4 x 6-bit intra-sub-8 RMS spread r_s (step 0.05, [0, 3.15])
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
    uint  n_pages, n_slots, slot, pt_wrap;
    uint  page0, n_todo, n_pos, key_by_pid;
    uint  mode, kivi_bits, desc_pages, pad1; // mode: 0=fp16/kv8, 2=kivi; desc_pages = DESC page stride
    ulong cb_ptr;                            // const h16 * frozen ProtoMem CB [n_slots][NKV][PROTO_K+1][HD] (0 = page-local)
};

struct E8ScoreArgs {
    uint  slot, n_slots, n_cand, q_off;
    uint  qclip_w, desc_pages, pad1, pad2;
    float tau;
    uint  pad3;
    ulong cb_ptr;                      // const h16 * frozen ProtoMem CB (0 = page-local)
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
    uint  proto_flags;  // bit 1 = pure k=0 parametric mode; bit 2 = SteinTok out_slot in cand_c0; bit 3 = key ballots by rq.seq; bits 16..31 = q_len (0/1 = single Q, >1 = mean of q_len contiguous Qs)
};

// Shared / per-stream GPU-resident 2-Hop Gaussian Splat index descriptor (`SubQ2` v2).
struct SubQStreamDesc {
    ulong mu_var_ptr;   // h16 [n_slots][NKV][2][subq_k][HD] (per head: mu_k[K][128], var_k[K][128])
    ulong off_ptr;      // uint [n_slots][NKV][subq_k + 1] CSR offsets
    ulong post_ptr;     // uint [n_slots][NKV][post_stride] CSR candidate indices `orig_ci`
    ulong skel_ptr;     // uint [n_slots][NKV][skel_m] large-deviation page ids (0xFFFFFFFF padded)
    ulong remap_ptr;    // const uint * [idx_nc] (0 = identity; 0xFFFFFFFF = forgotten tombstone)
    uint  idx_nc;       // indexed prefix count (length of remap table when remap_ptr != 0)
    uint  tail_start;   // first unindexed tail ci in KEYS (`idx_nc` when identity; `live` when remapped)
    uint  post_stride;  // u32 stride per `(slot, g)` in `post_ptr`
    uint  skel_m;       // skeleton capacity per `(slot, g)`
    uint  skel_n;       // valid skeleton entries at build time (`<= skel_m`)
    uint  subq_k;       // runtime power-of-2 bucket count (128, 256, 512, 1024)
};
static_assert(sizeof(SubQStreamDesc) == 64u, "SubQStreamDesc must be 64 B");

struct SubQBuildArgs {
    uint  n_slots, nc, post_stride, subq_k;
    ulong keys_ptr;     // const uint * KEYS[nc]
    ulong desc_ptr;     // const PageE8Desc * DESC
    ulong cb_ptr;       // h16 * [n_slots][NKV][subq_k + 1][HD] (scratch: C[0..K-1] + mu_g[K])
    ulong assign_ptr;   // ushort * [n_slots][NKV][2 * nc] (scratch half-page bucket IDs)
    ulong mu_var_ptr;   // h16 * [n_slots][NKV][2][subq_k][HD] (also fp32 EMA sum scratch during fit!)
    ulong off_ptr;      // uint * [n_slots][NKV][subq_k + 1]
    ulong post_ptr;     // uint * [n_slots][NKV][post_stride]
    ulong norm_ptr;     // float * [n_slots][NKV][norm_stride] IVF quantization residual written by k_subq_assign_stream
    ulong skel_ptr;     // uint * [n_slots][NKV][skel_m] large-deviation page ids
    uint  norm_stride;  // float stride per `(slot, g)` in `norm_ptr` (= nc)
    uint  skel_m;       // top-M page ids to keep per `(slot, g)`
    ulong e8_cb_ptr;    // const h16 * frozen ProtoMem CB for `e8_decode_half_lane` (0 = page-local)
    uint  desc_pages;   // page stride of `DESC[n_slots][NKV][desc_pages]`
    uint  pad_s;
};

struct E8ScoreSelectBArgs {
    uint  slot, n_slots, qclip_w, n_reqs;
    uint  ballot_gen, ballot_slots, subq_probe, desc_pages; // ballot seat key bound = total list slots; desc_pages = DESC page stride
    ulong reqs_ptr;     // const E8BatchReq *
    ulong ballot_ptr;   // E8BallotSlot * [ballot_slots * n_slots * NKV] (0 = disabled)
    ulong tcut_ptr;     // float * [max_list_slots * NKV * 3] (0 = disabled)
    ulong subq_ptr;     // const SubQStreamDesc * [n_reqs] (0 = flat scan)
    ulong cb_ptr;       // const h16 * frozen ProtoMem CB [n_slots][NKV][PROTO_K+1][HD] (0 = page-local)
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
// (zero KV pool reads; exact involution `H_8^2 = I`). `cb_head` points to `CB[slot][g][0][0]`
// (`[PROTO_K + 1][HD]` fp16, or `nullptr` for page-local fallback).
__device__ __forceinline__ void e8_decode_half_lane(
    const PageE8Desc & desc, const h16 * cb_head, uint d, uint lane, float & k_lo, float & k_hi
) {
    const uint blk = d >> 3, sub = d & 7u;
    const float kb_w =
        float(*(const h16 *) &desc.kb_sc[0]) * e8_root_elem(desc.kb_idx[0][blk], sub)
      + float(*(const h16 *) &desc.kb_sc[1]) * e8_root_elem(desc.kb_idx[1][blk], sub);
    const float dh_w =
        float(*(const h16 *) &desc.dh_sc) * e8_root_elem(desc.dh_idx[blk], sub);
    float kb = e8_wht8_lane(kb_w, lane);
    if (cb_head != nullptr) {
        const float mu = float(cb_head[(ulong) PROTO_K * HD + d]);
        const float cs = float(*(const h16 *) &desc.cb_sc);
        const uint  ci = min((uint) desc.cb_idx, PROTO_K - 1u);
        kb += mu + cs * float(cb_head[(ulong) ci * HD + d]);
    }
    const float dh = e8_wht8_lane(dh_w, lane);
    k_lo = kb - dh;
    k_hi = kb + dh;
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

    float sum_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sq_s[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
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
            const uint s = t >> 3;
            sum_s[s] += kv;
            sq_s[s]  += kv * kv;
        }
    } else {
        for (uint t = 0u; t < cnt; t++) {
            const float kv = e8_load_kv_elem(__b3, a.n_pages, pid, a.slot, 0u, g, t, tid, sg, lane, a.mode, a.kivi_bits);
            const uint s = t >> 3;
            sum_s[s] += kv;
            sq_s[s]  += kv * kv;
        }
    }

    uint c_s[4];
    float sub[4];
    float last_sub = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 4u; s++) {
        const uint t0 = s * 8u;
        c_s[s] = (cnt > t0) ? min(8u, cnt - t0) : 0u;
        if (c_s[s] > 0u) {
            sub[s] = sum_s[s] / float(c_s[s]);
            last_sub = sub[s];
        } else {
            sub[s] = last_sub;
        }
    }

    __shared__ float red[4];
    __shared__ uint  red_i[4];
    __shared__ float kb_sh[HD];
    __shared__ uchar idx_sh[5][16]; // 0,1 = kb_idx[0..1], 2 = dh_idx, 3 = dl_idx, 4 = dr_idx
    __shared__ h16   sc_sh[6];      // 0,1 = kb_sc[0..1], 2 = dh_sc, 3 = dl_sc, 4 = dr_sc, 5 = cb_sc
    __shared__ uchar cb_idx_sh;
    __shared__ uint  spr_pk_sh;

    // 4 x 6-bit intra-sub-8 RMS spread r_s = sqrt(mean_{t in s} ||k_t - sub[s]||^2 / 128).
    uint spr_pk = 0u;
    #pragma unroll
    for (uint s = 0u; s < 4u; s++) {
        const float vd = (c_s[s] > 1u) ? fmaxf(0.0f, sq_s[s] / float(c_s[s]) - sub[s] * sub[s]) : 0.0f;
        const float ws = simd_sum(vd);
        if (lane == 0u) red[sg] = ws;
        threadgroup_barrier(0);
        if (tid == 0u) {
            const float tot_v = red[0] + red[1] + red[2] + red[3];
            const float rms = sqrtf(fmaxf(0.0f, tot_v) * (1.0f / 128.0f));
            const uint qs = (uint) min(max((int) rintf(rms * (1.0f / E8_SPREAD_STEP)), 0), 63);
            spr_pk |= qs << (6u * s);
        }
        threadgroup_barrier(0);
    }
    if (tid == 0u) spr_pk_sh = spr_pk;

    // Orthogonal 4-point Haar transform of the 4 sub-8 means:
    //   s0 = kb - dh - dl,  s1 = kb - dh + dl,  s2 = kb + dh - dr,  s3 = kb + dh + dr.
    const float kb = 0.25f * (sub[0] + sub[1] + sub[2] + sub[3]);
    const float dh = 0.25f * ((sub[2] + sub[3]) - (sub[0] + sub[1]));
    const float dl = 0.50f * (sub[1] - sub[0]);
    const float dr = 0.50f * (sub[3] - sub[2]);

    // Subtract frozen ProtoMem cone mean `mu_K` + nearest unit centroid `cb_sc * CB[cb_idx]` from `kb` ONLY
    // (preserving 100% of 4-tap k_conv temporal smoothness in dh, dl, dr).
    float kb_r = kb;
    if (a.cb_ptr != 0ull) {
        const h16 * cb_head = ((const h16 *) a.cb_ptr) + ((ulong) a.slot * NKV + g) * ((ulong) (PROTO_K + 1u) * HD);
        const float kb_c = kb - float(cb_head[(ulong) PROTO_K * HD + tid]);
        kb_sh[tid] = kb_c;
        threadgroup_barrier(0);
        const uint d0 = lane * 4u;
        const v4f x4 = *(const v4f *) &kb_sh[d0];
        float best_d = -1e30f;
        uint  best_c = 0u;
        for (uint c = sg; c < PROTO_K; c += 4u) {
            const v4f c4 = mk_v4f(*(const v4h *) &cb_head[(ulong) c * HD + d0]);
            const float dd = simd_sum(dot(x4, c4));
            if (dd > best_d) { best_d = dd; best_c = c; }
        }
        if (lane == 0u) { red[sg] = best_d; red_i[sg] = best_c; }
        threadgroup_barrier(0);
        float gd = red[0];
        uint  gc = red_i[0];
        #pragma unroll
        for (uint w = 1u; w < 4u; w++) {
            if (red[w] > gd || (red[w] == gd && red_i[w] < gc)) { gd = red[w]; gc = red_i[w]; }
        }
        const h16 csc = h16(fmaxf(gd, 0.0f));
        if (tid == 0u) { cb_idx_sh = (uchar) gc; sc_sh[5] = csc; }
        kb_r = kb_c - float(csc) * float(cb_head[(ulong) gc * HD + tid]);
    } else {
        if (tid == 0u) { cb_idx_sh = 0u; sc_sh[5] = h16(0.0f); }
    }
    threadgroup_barrier(0);

    auto enc_stage = [&](float & res, uint st_i, bool sub_res) {
        float r; uchar ridx;
        e8_snap8_lane(res, lane, r, ridx);
        const float d = simd_sum(res * r);
        if (lane == 0u) red[sg] = d;
        if ((tid & 7u) == 0u) idx_sh[st_i][tid >> 3] = ridx;
        threadgroup_barrier(0);
        const h16 alpha = h16((red[0] + red[1] + red[2] + red[3]) * (1.0f / 32.0f));
        if (tid == 0u) sc_sh[st_i] = alpha;
        if (sub_res) res -= float(alpha) * r;
        threadgroup_barrier(0);
    };

    float res_kb = e8_wht8_lane(kb_r, lane);
    enc_stage(res_kb, 0u, true);
    enc_stage(res_kb, 1u, false);
    float res_dh = e8_wht8_lane(dh, lane);
    enc_stage(res_dh, 2u, false);
    float res_dl = e8_wht8_lane(dl, lane);
    enc_stage(res_dl, 3u, false);
    float res_dr = e8_wht8_lane(dr, lane);
    enc_stage(res_dr, 4u, false);

    if (tid < 82u) {
        PageE8Desc * dst = DESC + (((ulong) a.slot * NKV + g) * (ulong) a.desc_pages) + (ulong) key;
        if (tid < 32u)      dst->kb_idx[tid >> 4][tid & 15u] = idx_sh[tid >> 4][tid & 15u];
        else if (tid < 48u) dst->dh_idx[tid - 32u] = idx_sh[2][tid - 32u];
        else if (tid < 64u) dst->dl_idx[tid - 48u] = idx_sh[3][tid - 48u];
        else if (tid < 80u) dst->dr_idx[tid - 64u] = idx_sh[4][tid - 64u];
        else if (tid == 80u) {
            dst->kb_sc[0] = *(const ushort *) &sc_sh[0];
            dst->kb_sc[1] = *(const ushort *) &sc_sh[1];
            dst->dh_sc    = *(const ushort *) &sc_sh[2];
            dst->dl_sc    = *(const ushort *) &sc_sh[3];
            dst->dr_sc    = *(const ushort *) &sc_sh[4];
            dst->cb_sc    = *(const ushort *) &sc_sh[5];
        } else if (tid == 81u) {
            dst->cb_idx = cb_idx_sh;
            const uint sp = spr_pk_sh;
            dst->spr[0] = (uchar) (sp & 0xFFu);
            dst->spr[1] = (uchar) ((sp >> 8) & 0xFFu);
            dst->spr[2] = (uchar) ((sp >> 16) & 0xFFu);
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
    __shared__ float cb_dot[3][PROTO_K];
    __shared__ float mu_dot[3];
    __shared__ float q_norm[3];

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
            const float sn = sqrtf(tot);
            const float f = clamp(QK_CLIP / (sn + 1e-6f), 0.0f, 1.0f) * a.tau * 0.08838834764831845f;
            q_sh[h][tid] *= f;
            if (tid == 0u) q_norm[h] = sn * f;
        }
    }
    threadgroup_barrier(0);

    // Precompute `mu_dot[3]` and `cb_dot[3][64]` on native `q_sh` BEFORE WHT-8.
    if (a.cb_ptr != 0ull) {
        const h16 * cb_head = ((const h16 *) a.cb_ptr) + ((ulong) a.slot * NKV + g) * ((ulong) (PROTO_K + 1u) * HD);
        const uint d0 = lane * 4u;
        const v4f q0 = *(const v4f *) &q_sh[0][d0];
        const v4f q1 = *(const v4f *) &q_sh[1][d0];
        const v4f q2 = *(const v4f *) &q_sh[2][d0];
        for (uint c = sg; c < PROTO_K; c += 8u) {
            const v4f c4 = mk_v4f(*(const v4h *) &cb_head[(ulong) c * HD + d0]);
            const float d0_ = simd_sum(dot(q0, c4));
            const float d1_ = simd_sum(dot(q1, c4));
            const float d2_ = simd_sum(dot(q2, c4));
            if (lane == 0u) { cb_dot[0][c] = d0_; cb_dot[1][c] = d1_; cb_dot[2][c] = d2_; }
        }
        if (sg == 0u) {
            const v4f m4 = mk_v4f(*(const v4h *) &cb_head[(ulong) PROTO_K * HD + d0]);
            const float m0 = simd_sum(dot(q0, m4));
            const float m1 = simd_sum(dot(q1, m4));
            const float m2 = simd_sum(dot(q2, m4));
            if (lane == 0u) { mu_dot[0] = m0; mu_dot[1] = m1; mu_dot[2] = m2; }
        }
    } else {
        if (tid < PROTO_K) { cb_dot[0][tid] = 0.0f; cb_dot[1][tid] = 0.0f; cb_dot[2][tid] = 0.0f; }
        if (tid < 3u) mu_dot[tid] = 0.0f;
    }
    threadgroup_barrier(0);

    if (tid < 128u) {
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            q_sh[h][tid] = e8_wht8_lane(q_sh[h][tid], lane);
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
        const PageE8Desc d = DESC[(((ulong) a.slot * NKV + g) * (ulong) a.desc_pages) + (ulong) key];
        const float ks0 = float(*(const h16 *) &d.kb_sc[0]);
        const float ks1 = float(*(const h16 *) &d.kb_sc[1]);
        const float dhs = float(*(const h16 *) &d.dh_sc) * E8_HAAR_GAMMA;
        const float dls = float(*(const h16 *) &d.dl_sc) * E8_HAAR_GAMMA;
        const float drs = float(*(const h16 *) &d.dr_sc) * E8_HAAR_GAMMA;
        const float cbs = float(*(const h16 *) &d.cb_sc);
        const uint  cbi = min((uint) d.cb_idx, PROTO_K - 1u);
        const uint  sp  = (uint) d.spr[0] | ((uint) d.spr[1] << 8) | ((uint) d.spr[2] << 16);
        const float sp0 = float(sp & 63u);
        const float sp1 = float((sp >> 6) & 63u);
        const float sp2 = float((sp >> 12) & 63u);
        const float sp3 = float((sp >> 18) & 63u);
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            float s0 = 0.0f, s1 = 0.0f, th = 0.0f, tl = 0.0f, tr = 0.0f;
            #pragma unroll
            for (uint b = 0u; b < 16u; b++) {
                s0 += float(lut[h][b][d.kb_idx[0][b]]);
                s1 += float(lut[h][b][d.kb_idx[1][b]]);
                th += float(lut[h][b][d.dh_idx[b]]);
                tl += float(lut[h][b][d.dl_idx[b]]);
                tr += float(lut[h][b][d.dr_idx[b]]);
            }
            const float kb_dot = mu_dot[h] + cbs * cb_dot[h][cbi] + ks0 * s0 + ks1 * s1;
            const float dh_dot = dhs * th;
            const float dl_dot = dls * tl;
            const float dr_dot = drs * tr;
            const float bq = q_norm[h] * (E8_SPREAD_BETA * E8_SPREAD_STEP);
            const float q0 = -dh_dot - dl_dot + bq * sp0;
            const float q1 = -dh_dot + dl_dot + bq * sp1;
            const float q2 =  dh_dot - dr_dot + bq * sp2;
            const float q3 =  dh_dot + dr_dot + bq * sp3;
            SCORES[(ci * NKV + g) * 3u + (uint) h] = kb_dot + fmaxf(fmaxf(q0, q1), fmaxf(q2, q3));
        }
    }
}

// Helper: descending key comparison `(a_v > b_v) || (a_v == b_v && a_i < b_i)`.
__device__ __forceinline__ bool e8_better(float av, uint ai, float bv, uint bi) {
    return (av > bv) || (av == bv && ai < bi);
}

// Warp-local 32-element bitonic sort (descending by `(v, -i)`), zero barriers.
__device__ __forceinline__ void e8_warp_bitonic_sort32(float & v, uint & idx, uint lane) {
    #pragma unroll
    for (uint size = 2u; size <= 32u; size <<= 1) {
        const bool dir = (lane & size) != 0u; // false = descending, true = ascending
        #pragma unroll
        for (uint stride = size >> 1; stride > 0u; stride >>= 1) {
            const float ov = __shfl_xor(v, (int) stride, 32);
            const uint  oi = __shfl_xor(idx, (int) stride, 32);
            const bool hi = (lane & stride) != 0u;
            const bool swap = (hi ^ dir) ? e8_better(ov, oi, v, idx) : e8_better(v, idx, ov, oi);
            if (!swap) { v = ov; idx = oi; }
        }
    }
}

// Warp-local 32-element bitonic merge of a descending bitonic sequence (zero barriers).
__device__ __forceinline__ void e8_warp_bitonic_merge32(float & v, uint & idx, uint lane) {
    #pragma unroll
    for (uint stride = 16u; stride > 0u; stride >>= 1) {
        const float ov = __shfl_xor(v, (int) stride, 32);
        const uint  oi = __shfl_xor(idx, (int) stride, 32);
        const bool hi = (lane & stride) != 0u;
        const bool want_other = hi ? e8_better(v, idx, ov, oi) : e8_better(ov, oi, v, idx);
        if (want_other) { v = ov; idx = oi; }
    }
}

// Merge two descending sorted 32-element arrays `(va, ia)` and `(vb, ib)` into the exact top-32
// descending array in `(va, ia)`. Uses the bitonic top-32 property: `max(a[i], b[31-i])` is bitonic!
__device__ __forceinline__ void e8_warp_top32_merge(
    float & va, uint & ia, float vb, uint ib, uint lane, bool dedup
) {
    if (dedup) {
        // Drop any element of `b` whose `ib` already appears in `a` (parallel 32-lane broadcast).
        bool dup = false;
        #pragma unroll
        for (int s = 0; s < 32; s++) {
            const uint ai = __shfl(ia, s, 32);
            if (ai != 0xFFFFFFFFu && ai == ib) dup = true;
        }
        if (dup) { vb = -INFINITY; ib = 0xFFFFFFFFu; }
        e8_warp_bitonic_sort32(vb, ib, lane);
    }
    const float vb_rev = __shfl(vb, 31 - (int) lane, 32);
    const uint  ib_rev = __shfl(ib, 31 - (int) lane, 32);
    if (e8_better(vb_rev, ib_rev, va, ia)) { va = vb_rev; ia = ib_rev; }
    e8_warp_bitonic_merge32(va, ia, lane);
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

    // Alias Hop-1 `splat_v[3][1024]` (12 KB) with Hop-2 `lut[3][16][240]` (23 KB) -> 0 extra LDS!
    __shared__ union {
        h16   lut[3][16][240];                   // 23,040 B
        float splat_v[3][SUBQ_K_MAX];            // 12,288 B
    } lsu;
    __shared__ float q_sh[3][HD];                //  1,536 B
    __shared__ float red[4][3];                  //     48 B
    __shared__ uint  keys_tile[E8_SCORE_TILE];   //  1,024 B
    __shared__ uint  ci_tile[E8_SCORE_TILE];     //  1,024 B
    __shared__ float pass_v[3][E8_SCORE_TILE];   //  3,072 B
    __shared__ uint  pass_i[3][E8_SCORE_TILE];   //  3,072 B
    __shared__ uint  pass_n[3];                  //     12 B: compacted count of passing items per head
    __shared__ float top_v[3][E8_K_HEAD_CAP];    //  2,304 B
    __shared__ uint  top_i[3][E8_K_HEAD_CAP];    //  2,304 B
    __shared__ float sum_sc[3], sum_sc2[3];
    __shared__ float sc_part[8][3], sc2_part[8][3];   // per-warp partials (8 warps), combined in a fixed order
    __shared__ uint  act_out[E8_K_HEAD_CAP * 3]; //  2,304 B
    __shared__ uint  pf_out[E8_PF_G_STRIDE];     //    256 B
    __shared__ uint  probe_b[SUBQ_MAX_PROBE_U];  //    256 B
    __shared__ uint  n_probe_u;
    __shared__ float glob_tot_cnt;
    __shared__ float cb_dot[3][PROTO_K];         //    768 B
    __shared__ float mu_dot[3];
    __shared__ float q_norm[3];

    SubQStreamDesc sd = {0ull, 0ull, 0ull, 0ull, 0ull, 0u, 0u, 0u, 0u, 0u, 0u};
    if (a.subq_ptr != 0ull) {
        sd = ((const SubQStreamDesc *) a.subq_ptr)[r];
    }
    const uint sd_k = sd.subq_k & 0xFFFFu;
    const uint sd_probe = sd.subq_k >> 16;
    const bool use_subq = (sd.idx_nc > 0u) && (sd.tail_start <= nc) && (sd_k >= 32u) && (sd_k <= SUBQ_K_MAX)
        && (sd.mu_var_ptr != 0ull) && (sd.off_ptr != 0ull) && (sd.post_ptr != 0ull) && ((sd_probe > 0u ? sd_probe : a.subq_probe) > 0u);

    // 1. Prepare 3 scaled native query heads of group g (threads 0..127).
    //    When `q_len > 1` (sparse prefill sub-block mean-Q), average `q_len` contiguous query
    //    vectors starting at `rq.q_off` in registers before `qclip` + `QK_CLIP` + `tau` scaling.
    if (tid < 128u) {
        const float * qptr = A + (ulong) rq.q_off;
        const float * qclip = (const float *) (PB + a.qclip_w);
        const uint q_len = max(rq.proto_flags >> 16, 1u);
        const float inv_ql = 1.0f / float(q_len);
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            const uint H = g * 3u + (uint) h;
            float qsum = 0.0f;
            for (uint qi = 0u; qi < q_len; qi++) {
                qsum += qptr[((ulong) qi * NH + H) * HD + tid];
            }
            const float v = (qsum * inv_ql) * qclip[H * HD + tid];
            q_sh[h][tid] = v;
            const float s = simd_sum(v * v);
            if (lane == 0u) red[sg][h] = s;
        }
    }
    if (tid < 8u) {
        #pragma unroll
        for (int h = 0; h < 3; h++) { sc_part[tid][h] = 0.0f; sc2_part[tid][h] = 0.0f; }
    }
    threadgroup_barrier(0);

    if (tid < 128u) {
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            const float tot = red[0][h] + red[1][h] + red[2][h] + red[3][h];
            const float sn = sqrtf(tot);
            const float f = clamp(QK_CLIP / (sn + 1e-6f), 0.0f, 1.0f) * rq.tau * 0.08838834764831845f;
            q_sh[h][tid] *= f;
            if (tid == 0u) q_norm[h] = sn * f;
        }
    }
    threadgroup_barrier(0);

    // 1a. Precompute `mu_dot[3]` and `cb_dot[3][64]` on native `q_sh` BEFORE WHT-8.
    if (a.cb_ptr != 0ull) {
        const h16 * cb_head = ((const h16 *) a.cb_ptr) + ((ulong) a.slot * NKV + g) * ((ulong) (PROTO_K + 1u) * HD);
        const uint d0 = lane * 4u;
        const v4f q0 = *(const v4f *) &q_sh[0][d0];
        const v4f q1 = *(const v4f *) &q_sh[1][d0];
        const v4f q2 = *(const v4f *) &q_sh[2][d0];
        for (uint c = sg; c < PROTO_K; c += 8u) {
            const v4f c4 = mk_v4f(*(const v4h *) &cb_head[(ulong) c * HD + d0]);
            const float d0_ = simd_sum(dot(q0, c4));
            const float d1_ = simd_sum(dot(q1, c4));
            const float d2_ = simd_sum(dot(q2, c4));
            if (lane == 0u) { cb_dot[0][c] = d0_; cb_dot[1][c] = d1_; cb_dot[2][c] = d2_; }
        }
        if (sg == 0u) {
            const v4f m4 = mk_v4f(*(const v4h *) &cb_head[(ulong) PROTO_K * HD + d0]);
            const float m0 = simd_sum(dot(q0, m4));
            const float m1 = simd_sum(dot(q1, m4));
            const float m2 = simd_sum(dot(q2, m4));
            if (lane == 0u) { mu_dot[0] = m0; mu_dot[1] = m1; mu_dot[2] = m2; }
        }
    } else {
        if (tid < PROTO_K) { cb_dot[0][tid] = 0.0f; cb_dot[1][tid] = 0.0f; cb_dot[2][tid] = 0.0f; }
        if (tid < 3u) mu_dot[tid] = 0.0f;
    }
    threadgroup_barrier(0);

    // 1b. If SubQ2 is active, run Hop 1 directly on native `q_sh` BEFORE WHT8 (zero extra LDS,
    //     zero inverse WHT8!), writing splat scores into `lsu.splat_v` and selecting `probe_b`.
    if (use_subq) {
        const uint K = sd_k;
        const ulong head_id = (ulong) a.slot * NKV + g;
        const h16 * MU_K = ((const h16 *) sd.mu_var_ptr) + head_id * (2u * (ulong) K * HD);
        const h16 * VAR_K = MU_K + (ulong) K * HD;
        const uint * OFF = ((const uint *) sd.off_ptr) + head_id * (ulong) (K + 1u);

        const uint d0 = lane * 4u;
        const v4f q0_4 = *(const v4f *) &q_sh[0][d0];
        const v4f q1_4 = *(const v4f *) &q_sh[1][d0];
        const v4f q2_4 = *(const v4f *) &q_sh[2][d0];
        const v4f q0_sq = q0_4 * q0_4;
        const v4f q1_sq = q1_4 * q1_4;
        const v4f q2_sq = q2_4 * q2_4;

        const uint b_per_sg = K >> 3;
        for (uint j = 0u; j < b_per_sg; j++) {
            const uint b = sg * b_per_sg + j;
            const uint bcnt = OFF[b + 1u] - OFF[b];
            if (bcnt == 0u) {
                if (lane == 0u) {
                    lsu.splat_v[0][b] = -INFINITY;
                    lsu.splat_v[1][b] = -INFINITY;
                    lsu.splat_v[2][b] = -INFINITY;
                }
                continue;
            }
            const v4f mk4 = mk_v4f(*(const v4h *) &MU_K[(ulong) b * HD + d0]);
            const v4f vk4 = mk_v4f(*(const v4h *) &VAR_K[(ulong) b * HD + d0]);
            const float dot_h[3] = { dot(q0_4, mk4), dot(q1_4, mk4), dot(q2_4, mk4) };
            const float var_h[3] = { dot(q0_sq, vk4), dot(q1_sq, vk4), dot(q2_sq, vk4) };
            const float cnt_f = float(bcnt);
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                const float dh = simd_sum(dot_h[h]);
                const float vh = fmaxf(0.0f, simd_sum(var_h[h]));
                const float sd_h = sqrtf(vh);
                const float dh_cal = dh + 0.25f * sd_h;
                if (lane == 0u) {
                    lsu.splat_v[h][b] = dh + 2.0f * sd_h;
                    sc_part[sg][h] += dh_cal * cnt_f;
                    sc2_part[sg][h] += (dh_cal * dh_cal + vh) * cnt_f;
                }
            }
        }
        threadgroup_barrier(0);

        // Parallel Wave32 bitonic top-32 per head + zero-barrier Round-Robin interleave
        // (replaces 3*per_h sequential barrier rounds!).
        __shared__ uint picked_mask[SUBQ_K_MAX / 32u];
        const uint nw = K >> 5;
        if (tid < nw) picked_mask[tid] = 0u;
        if (tid == 0u) { glob_tot_cnt = float(OFF[K]); n_probe_u = 0u; }

        #pragma unroll
        for (int h = 0; h < 3; h++) {
            float va = -INFINITY;
            uint  ia = 0xFFFFFFFFu;
            const uint b0 = sg * b_per_sg;
            if (lane < b_per_sg) {
                const uint b = b0 + lane;
                va = lsu.splat_v[h][b];
                ia = (va > -1e29f) ? b : 0xFFFFFFFFu;
            }
            e8_warp_bitonic_sort32(va, ia, lane);
            for (uint off = 32u; off < b_per_sg; off += 32u) {
                const uint b = b0 + off + lane;
                float vb = lsu.splat_v[h][b];
                uint  ib = (vb > -1e29f) ? b : 0xFFFFFFFFu;
                e8_warp_bitonic_sort32(vb, ib, lane);
                e8_warp_top32_merge(va, ia, vb, ib, lane, false);
            }
            pass_v[h][tid] = va;
            pass_i[h][tid] = ia;
        }
        threadgroup_barrier(0);
        if (sg < 4u) {
            const uint dst0 = (sg * 2u) * 32u + lane;
            const uint src1 = (sg * 2u + 1u) * 32u + lane;
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                float va = pass_v[h][dst0];
                uint  ia = pass_i[h][dst0];
                float vb = pass_v[h][src1];
                uint  ib = pass_i[h][src1];
                e8_warp_top32_merge(va, ia, vb, ib, lane, false);
                pass_v[h][dst0] = va;
                pass_i[h][dst0] = ia;
            }
        }
        threadgroup_barrier(0);
        if (sg < 2u) {
            const uint dst0 = (sg * 4u) * 32u + lane;
            const uint src1 = (sg * 4u + 2u) * 32u + lane;
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                float va = pass_v[h][dst0];
                uint  ia = pass_i[h][dst0];
                float vb = pass_v[h][src1];
                uint  ib = pass_i[h][src1];
                e8_warp_top32_merge(va, ia, vb, ib, lane, false);
                pass_v[h][dst0] = va;
                pass_i[h][dst0] = ia;
            }
        }
        threadgroup_barrier(0);
        if (sg < 3u) {
            const int h = (int) sg;
            float va = pass_v[h][lane];
            uint  ia = pass_i[h][lane];
            float vb = pass_v[h][4u * 32u + lane];
            uint  ib = pass_i[h][4u * 32u + lane];
            e8_warp_top32_merge(va, ia, vb, ib, lane, false);
            top_v[h][lane] = va;
            top_i[h][lane] = ia;
        }
        threadgroup_barrier(0);

        if (tid == 0u) {
            const uint per_h = min((sd_probe > 0u) ? sd_probe : a.subq_probe, 32u);
            uint ptr[3] = {0u, 0u, 0u};
            uint np = 0u;
            for (uint r_i = 0u; r_i < per_h && np < SUBQ_MAX_PROBE_U; r_i++) {
                #pragma unroll
                for (int h = 0; h < 3; h++) {
                    if (np >= SUBQ_MAX_PROBE_U) break;
                    while (ptr[h] < 32u) {
                        const uint gb = top_i[h][ptr[h]++];
                        if (gb == 0xFFFFFFFFu) { ptr[h] = 32u; break; }
                        if (!((picked_mask[gb >> 5] >> (gb & 31u)) & 1u)) {
                            picked_mask[gb >> 5] |= (1u << (gb & 31u));
                            probe_b[np++] = gb;
                            break;
                        }
                    }
                }
            }
            n_probe_u = np;
        }
        threadgroup_barrier(0);
    }

    // 2. Apply H_8 per 8D chunk, then build zero-multiply LDS LUT[3][16][240] + init streaming top-K heaps.
    if (tid < 128u) {
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            q_sh[h][tid] = e8_wht8_lane(q_sh[h][tid], lane);
        }
    }
    threadgroup_barrier(0);
    for (uint i = tid; i < 16u * 240u; i += 256u) {
        const uint b = i / 240u;
        const uint rt = i - b * 240u;
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            lsu.lut[h][b][rt] = h16(e8_dot_root(&q_sh[h][b * 8u], rt));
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
    threadgroup_barrier(0);

    // 3. Score candidate pages (2-Hop GPU SubQ2 Gaussian Splats when active, else flat 256-page tiles).
    // `DESC_HEAD` is contiguous across pages (`[n_slots][NKV][desc_pages]`): 64x less cache-line traffic!
    const PageE8Desc * DESC_HEAD = DESC + (((ulong) a.slot * NKV + g) * (ulong) a.desc_pages);
    auto lut_stage_u4 = [&](uint4 u, int h) -> float {
        float acc = 0.0f;
        const uint w0 = u.x, w1 = u.y, w2 = u.z, w3 = u.w;
        acc += float(lsu.lut[h][ 0][w0 & 0xFFu]) + float(lsu.lut[h][ 1][(w0 >> 8) & 0xFFu])
             + float(lsu.lut[h][ 2][(w0 >> 16) & 0xFFu]) + float(lsu.lut[h][ 3][w0 >> 24]);
        acc += float(lsu.lut[h][ 4][w1 & 0xFFu]) + float(lsu.lut[h][ 5][(w1 >> 8) & 0xFFu])
             + float(lsu.lut[h][ 6][(w1 >> 16) & 0xFFu]) + float(lsu.lut[h][ 7][w1 >> 24]);
        acc += float(lsu.lut[h][ 8][w2 & 0xFFu]) + float(lsu.lut[h][ 9][(w2 >> 8) & 0xFFu])
             + float(lsu.lut[h][10][(w2 >> 16) & 0xFFu]) + float(lsu.lut[h][11][w2 >> 24]);
        acc += float(lsu.lut[h][12][w3 & 0xFFu]) + float(lsu.lut[h][13][(w3 >> 8) & 0xFFu])
             + float(lsu.lut[h][14][(w3 >> 16) & 0xFFu]) + float(lsu.lut[h][15][w3 >> 24]);
        return acc;
    };

    auto score_tile = [&](uint tlen, bool accum_ballot, bool dedup_heap) {
        if (tid < 3u) pass_n[tid] = 0u;
        threadgroup_barrier(0);
        float my_sc[3] = {-INFINITY, -INFINITY, -INFINITY};
        float my_dir[3] = {0.0f, 0.0f, 0.0f};
        if (tid < tlen) {
            const uint ci = ci_tile[tid];
            if (ci != 0xFFFFFFFFu) {
                const uint key = keys_tile[tid];
                const uint4 * dp = (const uint4 *) (DESC_HEAD + (ulong) key);
                const uint4 u0 = dp[0], u1 = dp[1], u2 = dp[2], u3 = dp[3], u4 = dp[4], meta = dp[5];
                const float ks0 = float(*(const h16 *) &meta.x);
                const float ks1 = float(*((const h16 *) &meta.x + 1));
                const float dhs = float(*(const h16 *) &meta.y) * E8_HAAR_GAMMA;
                const float dls = float(*((const h16 *) &meta.y + 1)) * E8_HAAR_GAMMA;
                const float drs = float(*(const h16 *) &meta.z) * E8_HAAR_GAMMA;
                const float cbs = float(*((const h16 *) &meta.z + 1));
                const uint  cbi = min(meta.w & 0xFFu, PROTO_K - 1u);
                const uint  sp  = meta.w >> 8;
                const float sp0 = float(sp & 63u);
                const float sp1 = float((sp >> 6) & 63u);
                const float sp2 = float((sp >> 12) & 63u);
                const float sp3 = float((sp >> 18) & 63u);

                #pragma unroll
                for (int h = 0; h < 3; h++) {
                    const float kb_dot = mu_dot[h] + cbs * cb_dot[h][cbi]
                        + ks0 * lut_stage_u4(u0, h) + ks1 * lut_stage_u4(u1, h);
                    const float dh_dot = dhs * lut_stage_u4(u2, h);
                    const float dl_dot = dls * lut_stage_u4(u3, h);
                    const float dr_dot = drs * lut_stage_u4(u4, h);
                    const float d0 = -dh_dot - dl_dot;
                    const float d1 = -dh_dot + dl_dot;
                    const float d2 =  dh_dot - dr_dot;
                    const float d3 =  dh_dot + dr_dot;
                    const float bq = q_norm[h] * (E8_SPREAD_BETA * E8_SPREAD_STEP);
                    const float sc = kb_dot + fmaxf(fmaxf(d0 + bq * sp0, d1 + bq * sp1),
                                                    fmaxf(d2 + bq * sp2, d3 + bq * sp3));
                    my_sc[h] = sc;
                    if (accum_ballot) {
                        my_dir[h] = kb_dot + fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
                    }
                    if (k_head > 32u) {
                        const float thresh = top_v[h][k_head - 1u];
                        if ((sc > thresh) || (sc == thresh && ci < top_i[h][k_head - 1u])) {
                            const uint dst_p = atomicAdd(&pass_n[h], 1u);
                            pass_v[h][dst_p] = sc;
                            pass_i[h][dst_p] = ci;
                        }
                    }
                }
            }
        }
        if (accum_ballot) {
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                const float x = (tid < tlen) ? my_dir[h] : 0.0f;
                const float ws = simd_sum(x);
                const float ws2 = simd_sum(x * x);
                if (lane == 0u) {
                    sc_part[sg][h] += ws;
                    sc2_part[sg][h] += ws2;
                }
            }
        }

        if (k_head <= 32u) {
            // Fast path: 100% parallel Wave32 bitonic tree-merge of the 256-element tile into top-32
            // (eliminates the serial tid<3 insertion-sort bottleneck!).
            const uint my_ci = (tid < tlen) ? ci_tile[tid] : 0xFFFFFFFFu;
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                float v = (my_ci != 0xFFFFFFFFu) ? my_sc[h] : -INFINITY;
                uint  c = my_ci;
                e8_warp_bitonic_sort32(v, c, lane);
                if (dedup_heap) {
                    const uint prev_c = __shfl_up(c, 1, 32);
                    if (lane > 0u && c != 0xFFFFFFFFu && c == prev_c) { v = -INFINITY; c = 0xFFFFFFFFu; }
                    e8_warp_bitonic_sort32(v, c, lane);
                }
                pass_v[h][tid] = v;
                pass_i[h][tid] = c;
            }
            threadgroup_barrier(0);
            // Level 1: 4 warps merge 8 -> 4 sorted 32-element runs into disjoint even slots {0, 2, 4, 6}.
            if (sg < 4u) {
                const uint dst0 = (sg * 2u) * 32u + lane;
                const uint src1 = (sg * 2u + 1u) * 32u + lane;
                #pragma unroll
                for (int h = 0; h < 3; h++) {
                    float va = pass_v[h][dst0];
                    uint  ia = pass_i[h][dst0];
                    float vb = pass_v[h][src1];
                    uint  ib = pass_i[h][src1];
                    e8_warp_top32_merge(va, ia, vb, ib, lane, dedup_heap);
                    pass_v[h][dst0] = va;
                    pass_i[h][dst0] = ia;
                }
            }
            threadgroup_barrier(0);
            // Level 2: 2 warps merge 4 -> 2 sorted 32-element runs into disjoint slots {0, 4}.
            if (sg < 2u) {
                const uint dst0 = (sg * 4u) * 32u + lane;
                const uint src1 = (sg * 4u + 2u) * 32u + lane;
                #pragma unroll
                for (int h = 0; h < 3; h++) {
                    float va = pass_v[h][dst0];
                    uint  ia = pass_i[h][dst0];
                    float vb = pass_v[h][src1];
                    uint  ib = pass_i[h][src1];
                    e8_warp_top32_merge(va, ia, vb, ib, lane, dedup_heap);
                    pass_v[h][dst0] = va;
                    pass_i[h][dst0] = ia;
                }
            }
            threadgroup_barrier(0);
            // Level 3 + running-top merge: 3 warps (sg = 0, 1, 2) process all 3 heads in parallel!
            if (sg < 3u) {
                const int h = (int) sg;
                float va = pass_v[h][lane];
                uint  ia = pass_i[h][lane];
                float vb = pass_v[h][4u * 32u + lane];
                uint  ib = pass_i[h][4u * 32u + lane];
                e8_warp_top32_merge(va, ia, vb, ib, lane, dedup_heap);
                float ta = (lane < k_head) ? top_v[h][lane] : -INFINITY;
                uint  ti = (lane < k_head) ? top_i[h][lane] : 0xFFFFFFFFu;
                e8_warp_top32_merge(ta, ti, va, ia, lane, dedup_heap);
                if (lane < k_head) {
                    top_v[h][lane] = ta;
                    top_i[h][lane] = ti;
                }
            }
            threadgroup_barrier(0);
            return;
        }
        threadgroup_barrier(0);

        if (tid < 3u) {
            const int h = (int) tid;
            const uint pc = pass_n[h];
            for (uint j = 0u; j < pc; j++) {
                const float v = pass_v[h][j];
                const uint ci = pass_i[h][j];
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
        const uint K = sd_k;
        const ulong head_id = (ulong) a.slot * NKV + g;
        const uint * OFF = ((const uint *) sd.off_ptr) + head_id * (ulong) (K + 1u);
        const uint * POST = ((const uint *) sd.post_ptr) + head_id * (ulong) sd.post_stride;
        const uint * REMAP = (const uint *) sd.remap_ptr;

        // Hop 2: Pack probed CSR postings + outlier skeleton + unindexed tail into full 256-page
        // tiles before calling `score_tile` (eliminates ~36 underfilled per-bucket tile flushes!).
        uint fill = 0u;
        auto push_span = [&](const uint * src, uint count, bool is_remap_idx, uint base_ci, bool is_skel) {
            uint off = 0u;
            while (off < count) {
                const uint take = min((uint) E8_SCORE_TILE - fill, count - off);
                if (tid < take) {
                    uint ci;
                    if (src != nullptr) {
                        ci = src[off + tid];
                        if (is_remap_idx) {
                            if (REMAP != nullptr) ci = (ci < sd.idx_nc) ? REMAP[ci] : 0xFFFFFFFFu;
                            else if (is_skel && ci >= nc) ci = 0xFFFFFFFFu;
                        } else if (ci >= nc) {
                            ci = 0xFFFFFFFFu;
                        }
                    } else {
                        ci = base_ci + off + tid;
                    }
                    ci_tile[fill + tid] = ci;
                    keys_tile[fill + tid] = (ci != 0xFFFFFFFFu) ? KEYS[ci] : 0u;
                }
                fill += take;
                off += take;
                if (fill == E8_SCORE_TILE) {
                    threadgroup_barrier(0);
                    score_tile(E8_SCORE_TILE, false, true);
                    fill = 0u;
                }
            }
        };

        // Hop 2a: Winning splats' CSR posting lists (tombstone-aware).
        const uint np_u = n_probe_u;
        for (uint bi = 0u; bi < np_u; bi++) {
            const uint b = probe_b[bi];
            const uint p0 = OFF[b];
            const uint p1 = OFF[b + 1u];
            if (p1 > p0) push_span(POST + p0, p1 - p0, true, 0u, false);
        }
        // Hop 2a2: Outlier skeleton (tombstone-aware).
        if (sd.skel_ptr != 0ull && sd.skel_m > 0u) {
            const uint * SKEL = (const uint *) sd.skel_ptr + head_id * (ulong) sd.skel_m;
            const uint m = min(sd.skel_n, sd.idx_nc);
            if (m > 0u) push_span(SKEL, m, true, 0u, true);
        }
        // Hop 2b: Unindexed tail pages (contiguous `[tail_start .. nc)` or remapped list).
        if (REMAP == nullptr) {
            if (nc > sd.tail_start) push_span(nullptr, nc - sd.tail_start, false, sd.tail_start, false);
        } else {
            if (sd.tail_start > 0u) push_span(REMAP + sd.idx_nc, sd.tail_start, false, 0u, false);
        }
        if (fill > 0u) {
            threadgroup_barrier(0);
            score_tile(fill, false, true);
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

        // Decode/verify batches with unique streams set bit 3 (`proto_flags & 8u`) to key ballots by
        // `rq.seq` so `dual_tail` Coda L23 (`span_set_slot`) reads the same seats as L05..L17
        // (`page_set_slot`). Prefill sub-blocks share `seq` and stay keyed by `rq.list_slot`.
        const uint bseat = (rq.proto_flags & 8u) ? rq.seq : rq.list_slot;
        if (a.ballot_ptr != 0ull && a.slot > 0u && bseat < a.ballot_slots && cap_act >= 4u) {
            const E8BallotSlot * seq_ballots = ((const E8BallotSlot *) a.ballot_ptr)
                + (ulong) bseat * (ulong) a.n_slots * NKV;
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

        if (nc >= 8u && ((a.ballot_ptr != 0ull && bseat < a.ballot_slots) || cap_act >= 8u)) {
            // Compute Ballot Z-scores on the pure directional score (excluding query-independent
            // `bq * sp` spread) so high-spread distractors cannot hijack cross-layer ballot carry.
            float best_z = -1.0f;
            uint best_ci = 0xFFFFFFFFu;
            const float inv_nc = 1.0f / (use_subq ? fmaxf(glob_tot_cnt, 1.0f) : float(nc));
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                const uint ci0 = top_i[h][0];
                if (ci0 >= nc) continue;
                const uint4 * dp = (const uint4 *) (DESC_HEAD + (ulong) KEYS[ci0]);
                const uint4 u0 = dp[0], u1 = dp[1], u2 = dp[2], u3 = dp[3], u4 = dp[4], meta = dp[5];
                const float ks0 = float(*(const h16 *) &meta.x);
                const float ks1 = float(*((const h16 *) &meta.x + 1));
                const float dhs = float(*(const h16 *) &meta.y) * E8_HAAR_GAMMA;
                const float dls = float(*((const h16 *) &meta.y + 1)) * E8_HAAR_GAMMA;
                const float drs = float(*(const h16 *) &meta.z) * E8_HAAR_GAMMA;
                const float cbs = float(*((const h16 *) &meta.z + 1));
                const uint  cbi = min(meta.w & 0xFFu, PROTO_K - 1u);
                const float kb_dot = mu_dot[h] + cbs * cb_dot[h][cbi]
                    + ks0 * lut_stage_u4(u0, h) + ks1 * lut_stage_u4(u1, h);
                const float dh_dot = dhs * lut_stage_u4(u2, h);
                const float dl_dot = dls * lut_stage_u4(u3, h);
                const float dr_dot = drs * lut_stage_u4(u4, h);
                const float v_dir = kb_dot + fmaxf(fmaxf(-dh_dot - dl_dot, -dh_dot + dl_dot),
                                                   fmaxf( dh_dot - dr_dot,  dh_dot + dr_dot));
                const float mu = sum_sc[h] * inv_nc;
                const float var = fmaxf(sum_sc2[h] * inv_nc - mu * mu, 1e-6f);
                const float z = (v_dir - mu) * rsqrtf(var);
                if (z > best_z) {
                    best_z = z;
                    best_ci = ci0;
                }
            }
            const bool hi_z = (best_z >= z_min && best_ci < nc);
            const bool cont_z = (best_z >= (z_min - 0.5f) && best_ci < nc);
            const uint best_lp = cont_z ? (mapped_id ? (n_sinks + best_ci) : MAPPED[n_sinks + best_ci]) : 0xFFFFFFFFu;
            if (a.ballot_ptr != 0ull && bseat < a.ballot_slots) {
                E8BallotSlot * bs = ((E8BallotSlot *) a.ballot_ptr)
                    + ((ulong) bseat * (ulong) a.n_slots + (ulong) a.slot) * NKV + g;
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
            const uint dk  = (uint) (int) lrintf(kv_ * (float) PROTO_K_SCALE);
            const uint dk2 = (uint) lrintf(kv_ * kv_ * (float) PROTO_K2_SCALE);
            const uint dv  = (uint) (int) lrintf(vv_ * (float) PROTO_V_SCALE);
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
//    4-wave parallel FP32 max-shifted online softmax (each 32-lane wave owns 4 dims/lane = 128D
//    so every dot/var reduces inside 1 wave with ZERO barriers in the 64-cluster + `.ipm` loops;
//    1 final barrier merges the 4 waves' partials into `SteinTok (l_bg, v_bg)`).
//    Grid = (n_reqs, NKV, 1), block = 128 (~6.2 KiB LDS).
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
    const uint out_slot = (rq.proto_flags & 4u) ? rq.cand_c0 : rq.list_slot;
    SteinTok * out = ((SteinTok *) a.out_ptr) + (ulong) out_slot * NKV + g;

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
    const float eff_ratio = (M_tot > 0ull && M_bg > 0ull)
        ? (fminf(fminf((float) M_bg, (float) M_tot), (float) PROTO_MASS_CAP) / (float) M_tot)
        : 0.0f;
    const bool has_mod = (a.mod_ptr != 0ull) && (a.mod_n_atoms > 0u);

    if (eff_ratio <= 0.0f && !has_mod) {
        if (tid < 3u) out->l_bg[tid] = -INFINITY;
        return;
    }

    // 1. Prepare 3 query heads in native space (4 dims/lane -> wave-local simd_sum, 0 barriers).
    const uint d0 = lane * 4u;
    const float * qptr = A + (ulong) rq.q_off;
    const float * qclip = (const float *) (PB + a.qclip_w);
    v4f q_nat[3], q_nat2[3];
    #pragma unroll
    for (int h = 0; h < 3; h++) {
        const uint H = g * 3u + (uint) h;
        const v4f qv = *(const v4f *) (qptr + H * HD + d0) * *(const v4f *) (qclip + H * HD + d0);
        const float tot = simd_sum(dot(qv, qv));
        const float f = clamp(QK_CLIP / (sqrtf(tot) + 1e-6f), 0.0f, 1.0f) * rq.tau * 0.08838834764831845f;
        q_nat[h] = qv * f;
        q_nat2[h] = q_nat[h] * q_nat[h];
    }

    const float * sink_p = A + (ulong) rq.sink_off + g * 3u;
    const bool use_tcut = (a.tcut_ptr != 0ull) && !proto_only && (rq.top_k > 0u) && (rq.n_cand > rq.top_k);
    const float * tcut_p = use_tcut ? ((const float *) a.tcut_ptr + ((ulong) rq.list_slot * NKV + g) * 3u) : nullptr;
    float sink_f[3], tcut_f[3];
    #pragma unroll
    for (int h = 0; h < 3; h++) {
        sink_f[h] = sink_p[h];
        tcut_f[h] = (tcut_p != nullptr && isfinite(tcut_p[h])) ? tcut_p[h] : 1e30f;
    }

    float m_max[3] = {-INFINITY, -INFINITY, -INFINITY};
    float l_sum[3] = {0.0f, 0.0f, 0.0f};
    v4f o_acc[3] = {mk_v4f(0.0f), mk_v4f(0.0f), mk_v4f(0.0f)};
    const float mgf_c = a.mgf_c;
    const float inv_c2 = (mgf_c > 0.0f) ? (0.5f / mgf_c) : 0.0f;

    // 2. Evaluate stream's live K=64 prototypes across 4 waves in parallel (16 iters/wave, 0 barriers!).
    auto eval_cluster = [&](float cnt_f, v4f mk, v4f vk, v4f mv) {
        const float log_w = logf(cnt_f * eff_ratio);
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            const float dot_h = simd_sum(dot(q_nat[h], mk));
            const float qvk_h = fmaxf(0.0f, simd_sum(dot(q_nat2[h], vk)));
            const float mgf = (mgf_c > 0.0f) ? (mgf_c * log1pf(qvk_h * inv_c2)) : 0.0f;
            const float sc = fminf(dot_h + mgf, tcut_f[h]);
            const float logit = sc + log_w - sink_f[h];
            if (logit > m_max[h]) {
                const float decay = (m_max[h] > -1e30f) ? expf(m_max[h] - logit) : 0.0f;
                l_sum[h] = l_sum[h] * decay + 1.0f;
                o_acc[h] = o_acc[h] * decay + mv;
                m_max[h] = logit;
            } else {
                const float w = expf(logit - m_max[h]);
                l_sum[h] += w;
                o_acc[h] += w * mv;
            }
        }
    };
    if (eff_ratio > 0.0f) {
        if (AT != nullptr) {
            for (uint c = sg; c < PROTO_K; c += 4u) {
                const float cnt_f = (float) AT[c].count;
                if (cnt_f <= 0.0f) continue;
                const v4f mk = mk_v4f(*(const v4h *) &AT[c].mu_k[d0]);
                const v4f vk = mk_v4f(*(const v4h *) &AT[c].var_k[d0]);
                const v4f mv = mk_v4f(*(const v4h *) &AT[c].mu_v[d0]);
                eval_cluster(cnt_f, mk, vk, mv);
            }
        } else {
            for (uint c = sg; c < PROTO_K; c += 4u) {
                const uint cnt = st->cnt[c];
                if (cnt == 0u) continue;
                const float ik = (float) PROTO_K_INV / (float) cnt;
                const float ik2 = (float) PROTO_K2_INV / (float) cnt;
                const float iv = (float) PROTO_V_INV / (float) cnt;
                const int4 sk = *(const int4 *) &st->sum_k[c][d0];
                const uint4 sk2 = *(const uint4 *) &st->sum_k2[c][d0];
                const int4 sv = *(const int4 *) &st->sum_v[c][d0];
                const v4f mk = v4f{(float) sk.x * ik, (float) sk.y * ik, (float) sk.z * ik, (float) sk.w * ik};
                const v4f mk2 = v4f{(float) sk2.x * ik2, (float) sk2.y * ik2, (float) sk2.z * ik2, (float) sk2.w * ik2};
                const v4f vk = v4f{fmaxf(0.0f, mk2.x - mk.x * mk.x), fmaxf(0.0f, mk2.y - mk.y * mk.y),
                                   fmaxf(0.0f, mk2.z - mk.z * mk.z), fmaxf(0.0f, mk2.w - mk.w * mk.w)};
                const v4f mv = v4f{(float) sv.x * iv, (float) sv.y * iv, (float) sv.z * iv, (float) sv.w * iv};
                eval_cluster((float) cnt, mk, vk, mv);
            }
        }
    }

    // 3. Evaluate mounted modular `.ipm` cartridges (`ProtoAtom`) across 4 waves in parallel (0 barriers!).
    if (has_mod) {
        const ProtoAtom * MOD = ((const ProtoAtom *) a.mod_ptr) + ((ulong) a.slot * NKV + g) * (ulong) a.mod_n_atoms;
        float mod_tot = 0.0f;
        for (uint m = lane; m < a.mod_n_atoms; m += 32u) {
            const float mc = (float) MOD[m].count;
            if (mc > 0.0f && isfinite(mc)) mod_tot += mc;
        }
        mod_tot = simd_sum(mod_tot);
        const float mod_scale = (mod_tot > (float) PROTO_MASS_CAP) ? ((float) PROTO_MASS_CAP / mod_tot) : 1.0f;
        for (uint m = sg; m < a.mod_n_atoms; m += 4u) {
            const float cnt = (float) MOD[m].count;
            if (!(cnt > 0.0f) || !isfinite(cnt)) continue;
            const v4f mk = mk_v4f(*(const v4h *) &MOD[m].mu_k[d0]);
            const v4f mv = mk_v4f(*(const v4h *) &MOD[m].mu_v[d0]);
            const float log_w = logf(cnt * mod_scale);
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                const float dot_h = simd_sum(dot(q_nat[h], mk));
                const float logit = dot_h + log_w - sink_f[h];
                if (logit > m_max[h]) {
                    const float decay = (m_max[h] > -1e30f) ? expf(m_max[h] - logit) : 0.0f;
                    l_sum[h] = l_sum[h] * decay + 1.0f;
                    o_acc[h] = o_acc[h] * decay + mv;
                    m_max[h] = logit;
                } else {
                    const float w = expf(logit - m_max[h]);
                    l_sum[h] += w;
                    o_acc[h] += w * mv;
                }
            }
        }
    }

    // 4. Single barrier: merge the 4 waves' partials and emit `SteinTok (l_bg, v_bg)`.
    __shared__ float wm[4][3];
    __shared__ float wl[4][3];
    __shared__ float wo[4][3][HD];
    #pragma unroll
    for (int h = 0; h < 3; h++) {
        if (lane == 0u) {
            wm[sg][h] = m_max[h];
            wl[sg][h] = l_sum[h];
        }
        *(v4f *) &wo[sg][h][d0] = o_acc[h];
    }
    threadgroup_barrier(0);

    #pragma unroll
    for (int h = 0; h < 3; h++) {
        const float gm = fmaxf(fmaxf(wm[0][h], wm[1][h]), fmaxf(wm[2][h], wm[3][h]));
        if (gm > -1e30f) {
            float gl = 0.0f, go = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                if (wl[w][h] > 0.0f && wm[w][h] > -1e30f) {
                    const float s = expf(wm[w][h] - gm);
                    gl += wl[w][h] * s;
                    go += wo[w][h][tid] * s;
                }
            }
            if (gl > 0.0f) {
                const float lbg = gm + logf(gl);
                const float vbg = go / gl;
                if (tid == 0u) out->l_bg[h] = isfinite(lbg) ? lbg : -INFINITY;
                out->v_bg[h][tid] = isfinite(vbg) ? vbg : 0.0f;
            } else {
                if (tid == 0u) out->l_bg[h] = -INFINITY;
                out->v_bg[h][tid] = 0.0f;
            }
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
//    8a. `k_subq_fit_stream`: real `e-means v2` + `e-means-balanced` (Bessa et al., Meta FAIR 2026)
//        over uncentered 128D Euclidean half-pages with runtime `K <= 1024`:
//        - bijective shuffled mini-batches (coprime modular permutation per epoch)
//        - scaling-law batch size `B` and cosine-annealed EMA step `alpha` on `(S_j, N_j)`
//        - `e-means-balanced` Lagrange bias `b_j` during training (discarded at IVF assign time!)
//        - v2 cost-based revival (`k = 2` 2nd-nearest centroid removal cost `R_j`) protecting needles
//        - 4-wave parallel centroid distance scan (`v4f`/`v4h`, 1 barrier/vector instead of `K/4`)
//        Grid = (n_slots, NKV, 1), block = 128 (~37.5 KiB LDS).
extern "C" __global__ void __launch_bounds__(128, 1) k_subq_fit_stream(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5)
{
    const SubQBuildArgs & a = *(const SubQBuildArgs *) __b5;
    const uint slot = blockIdx.x, g = blockIdx.y;
    const uint tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u;
    const uint K = min(max(a.subq_k, 32u), SUBQ_K_MAX);
    if (slot >= a.n_slots || g >= NKV || a.nc == 0u) return;

    const uint * KEYS = (const uint *) a.keys_ptr;
    const PageE8Desc * DESC = (const PageE8Desc *) a.desc_ptr;
    const ulong head_id = (ulong) slot * NKV + g;
    h16 * CB = ((h16 *) a.cb_ptr) + head_id * ((ulong) (K + 1u) * HD);
    float * SUM_G = ((float *) a.mu_var_ptr) + head_id * ((ulong) K * HD);

    __shared__ float n_ema[SUBQ_K_MAX];      // 4,096 B
    __shared__ float bias[SUBQ_K_MAX];       // 4,096 B (`e-means-balanced` Lagrange multipliers)
    __shared__ float c_norm2[SUBQ_K_MAX];    // 4,096 B (`||c_j||^2`)
    __shared__ float rem_cost[SUBQ_K_MAX];   // 4,096 B (v2 removal cost `sum(d2 - d1)`)
    __shared__ float dist_sum[SUBQ_K_MAX];   // 4,096 B (donor distortion `sum(d1)`)
    __shared__ uint  cnt_sh[SUBQ_K_MAX];     // 4,096 B (mini-batch counts)
    __shared__ uint  ep_cnt[SUBQ_K_MAX];     // 4,096 B (epoch counts)
    __shared__ float far_d2[SUBQ_K_MAX];     // 4,096 B (farthest assigned point per donor)
    __shared__ uint  far_hidx[SUBQ_K_MAX];   // 4,096 B
    __shared__ float x_sh[HD];               //   512 B (current 128D half-page)
    __shared__ float w_eff1[4], w_raw1[4], w_raw2[4];
    __shared__ uint  w_c1[4];
    __shared__ float mb_d1_sum;
    __shared__ uint  rev_dst[64], rev_don[64], rev_hidx[64], rev_n;
    __shared__ uint  shuf_stride;

    const uint n_half = a.nc * 2u;
    // Sample enough half-pages per cluster (>= 8*K, capped at 4096) so e-means-balanced + v2 revival
    // have real statistics across long 256k–1M contexts (avoids missing rare needle files!).
    const uint s_max = min(n_half, max(2048u, K * 8u));
    const uint d0 = lane * 4u;
    const h16 * e8_cb_head = (a.e8_cb_ptr != 0ull)
        ? (((const h16 *) a.e8_cb_ptr) + head_id * ((ulong) (PROTO_K + 1u) * HD))
        : nullptr;

    const PageE8Desc * DESC_HEAD = DESC + head_id * (ulong) a.desc_pages;
    auto load_half = [&](uint hidx) -> float {
        const uint ci = hidx >> 1;
        const uint key = KEYS[ci];
        const PageE8Desc d = DESC_HEAD[key];
        float klo, khi;
        e8_decode_half_lane(d, e8_cb_head, tid, lane, klo, khi);
        return (hidx & 1u) ? khi : klo;
    };

    // 1. Stream mean `mu_val` (stored at `CB[K]` for Pass D outlier skeleton).
    float mu_acc = 0.0f;
    const uint mu_n = min(n_half, 1024u);
    for (uint si = 0u; si < mu_n; si++) {
        const uint hidx = (uint) (((ulong) si * (ulong) n_half) / (ulong) mu_n);
        mu_acc += load_half(hidx);
    }
    CB[(ulong) K * HD + tid] = h16(mu_acc / float(mu_n));

    // 2. Deterministic strided initialization in uncentered 128D Euclidean space + EMA state `(S, N)`.
    for (uint c = 0u; c < K; c++) {
        const uint hidx = (uint) (((ulong) c * (ulong) n_half) / (ulong) K);
        const float xv = load_half(hidx);
        CB[(ulong) c * HD + tid] = h16(xv);
        SUM_G[(ulong) c * HD + tid] = xv;
    }
    for (uint c = tid; c < K; c += 128u) {
        n_ema[c] = 1.0f;
        bias[c] = 0.0f;
    }
    threadgroup_barrier(0);
    // 4-wave parallel `||c_j||^2` (0 barriers inside the loop!).
    for (uint c = sg; c < K; c += 4u) {
        const v4f v4 = mk_v4f(*(const v4h *) &CB[(ulong) c * HD + d0]);
        const float n2 = simd_sum(dot(v4, v4));
        if (lane == 0u) c_norm2[c] = n2;
    }
    threadgroup_barrier(0);

    // 3. `e-means v2` + `e-means-balanced` scaling laws (`T = 4` epochs on `s_max` shuffled vectors).
    const uint n_epochs = 4u;
    const float fk = float(K), fn = float(s_max), ft = float(n_epochs);
    const uint b_law = (uint) lrintf(0.035f * powf(fk, 0.13f) * powf(fn, 0.88f) * powf(ft, 0.81f));
    const uint mb_size = min(s_max, max(max(K, 128u), b_law));
    const float alpha0 = fminf(0.824f * powf(fk, -0.46f) * powf(float(mb_size), 0.90f) * powf(fn, -0.45f) * powf(ft, -0.11f), 1.0f);
    const uint n_mb = (s_max + mb_size - 1u) / mb_size;
    const uint total_steps = max(1u, n_epochs * n_mb);
    uint step = 0u;

    for (uint ep = 0u; ep < n_epochs; ep++) {
        // Bijective coprime modular stride for epoch `ep` over `0..s_max-1` (0 memory, deterministic).
        if (tid == 0u) {
            uint st = ((2654435761u ^ (ep * 0x9E3779B9u + 17u)) % max(s_max, 2u)) | 1u;
            if (s_max > 1u) {
                while (true) {
                    uint u = st, v = s_max;
                    while (v != 0u) { uint t = u % v; u = v; v = t; }
                    if (u == 1u) break;
                    st = (st + 2u) % s_max;
                    if (st == 0u) st = 1u;
                }
            } else { st = 1u; }
            shuf_stride = st;
        }
        for (uint c = tid; c < K; c += 128u) {
            rem_cost[c] = 0.0f;
            dist_sum[c] = 0.0f;
            ep_cnt[c] = 0u;
            far_d2[c] = -1.0f;
            far_hidx[c] = 0xFFFFFFFFu;
        }
        threadgroup_barrier(0);
        const uint ep_st = shuf_stride;
        const uint ep_off = (ep * 1315423911u) % max(s_max, 1u);

        for (uint mb0 = 0u; mb0 < s_max; mb0 += mb_size) {
            const uint mb1 = min(s_max, mb0 + mb_size);
            const uint blen = mb1 - mb0;
            const float alpha = 0.1f * alpha0 + 0.9f * alpha0 * 0.5f * (1.0f + cosf(3.14159265f * float(step) / float(total_steps)));
            const float decay = 1.0f - alpha;
            for (uint c = 0u; c < K; c++) SUM_G[(ulong) c * HD + tid] *= decay;
            for (uint c = tid; c < K; c += 128u) cnt_sh[c] = 0u;
            if (tid == 0u) mb_d1_sum = 0.0f;
            threadgroup_barrier(0);

            for (uint si = mb0; si < mb1; si++) {
                const uint perm_i = (uint) (((ulong) si * (ulong) ep_st + (ulong) ep_off) % (ulong) s_max);
                const uint hidx = (uint) (((ulong) perm_i * (ulong) n_half) / (ulong) s_max);
                const float xv = load_half(hidx);
                x_sh[tid] = xv;
                threadgroup_barrier(0);

                // 4 waves scan `c = sg, sg+4, ...` in parallel (0 barriers inside the loop!).
                const v4f x4 = *(const v4f *) &x_sh[d0];
                const float x2 = simd_sum(dot(x4, x4));
                float b_eff1 = 1e30f, b_raw1 = 1e30f, b_raw2 = 1e30f;
                uint  b_c1 = 0u;
                for (uint c = sg; c < K; c += 4u) {
                    const v4f c4 = mk_v4f(*(const v4h *) &CB[(ulong) c * HD + d0]);
                    const float xd = simd_sum(dot(x4, c4));
                    const float d2_raw = fmaxf(0.0f, x2 + c_norm2[c] - 2.0f * xd);
                    const float d2_eff = d2_raw - bias[c];
                    if (d2_eff < b_eff1) {
                        if (b_raw1 < b_raw2) b_raw2 = b_raw1;
                        b_eff1 = d2_eff;
                        b_raw1 = d2_raw;
                        b_c1 = c;
                    } else if (d2_raw < b_raw2) {
                        b_raw2 = d2_raw;
                    }
                }
                if (lane == 0u) {
                    w_eff1[sg] = b_eff1;
                    w_raw1[sg] = b_raw1;
                    w_raw2[sg] = b_raw2;
                    w_c1[sg] = b_c1;
                }
                threadgroup_barrier(0);

                uint best_c = w_c1[0];
                float best_eff = w_eff1[0], best_raw1 = w_raw1[0];
                #pragma unroll
                for (uint w = 1u; w < 4u; w++) {
                    if (w_eff1[w] < best_eff || (w_eff1[w] == best_eff && w_c1[w] < best_c)) {
                        best_eff = w_eff1[w];
                        best_raw1 = w_raw1[w];
                        best_c = w_c1[w];
                    }
                }
                SUM_G[(ulong) best_c * HD + tid] += alpha * xv;
                if (tid == 0u) {
                    float best_raw2 = 1e30f;
                    #pragma unroll
                    for (uint w = 0u; w < 4u; w++) {
                        if (w_c1[w] != best_c && w_raw1[w] < best_raw2) best_raw2 = w_raw1[w];
                        if (w_raw2[w] < best_raw2) best_raw2 = w_raw2[w];
                    }
                    cnt_sh[best_c] += 1u;
                    ep_cnt[best_c] += 1u;
                    dist_sum[best_c] += best_raw1;
                    rem_cost[best_c] += fmaxf(0.0f, best_raw2 - best_raw1);
                    mb_d1_sum += best_raw1;
                    if (best_raw1 > far_d2[best_c]) {
                        far_d2[best_c] = best_raw1;
                        far_hidx[best_c] = hidx;
                    }
                }
            }
            threadgroup_barrier(0);

            // Update EMA counts, centroids `c_j = S_j / N_j`, norms `||c_j||^2` (4-wave parallel, 1 barrier!), and biases.
            for (uint c = tid; c < K; c += 128u) {
                n_ema[c] = decay * n_ema[c] + alpha * float(cnt_sh[c]);
            }
            threadgroup_barrier(0);
            for (uint c = 0u; c < K; c++) {
                const float nc_f = n_ema[c];
                if (nc_f > 1e-6f) {
                    CB[(ulong) c * HD + tid] = h16(SUM_G[(ulong) c * HD + tid] / nc_f);
                }
            }
            threadgroup_barrier(0);
            for (uint c = sg; c < K; c += 4u) {
                const v4f v4 = mk_v4f(*(const v4h *) &CB[(ulong) c * HD + d0]);
                const float n2 = simd_sum(dot(v4, v4));
                if (lane == 0u) c_norm2[c] = n2;
            }
            const float cbar = fmaxf(float(blen) / fk, 1e-6f);
            const float u_eff = 0.04f * fmaxf(mb_d1_sum / float(max(blen, 1u)), 1e-6f);
            for (uint c = tid; c < K; c += 128u) {
                bias[c] += u_eff * ((cbar - float(cnt_sh[c])) / cbar);
            }
            threadgroup_barrier(0);
            if (tid == 0u) {
                float bsum = 0.0f;
                for (uint c = 0u; c < K; c++) bsum += bias[c];
                const float bmean = bsum / fk;
                for (uint c = 0u; c < K; c++) bias[c] -= bmean;
            }
            threadgroup_barrier(0);
            step++;
        }

        // v2 Cost-based revival (except on final epoch): protect high-removal-cost needles!
        if (ep + 1u < n_epochs) {
            if (tid == 0u) {
                float r_sum = 0.0f;
                uint r_pos = 0u;
                for (uint c = 0u; c < K; c++) {
                    if (rem_cost[c] > 0.0f) { r_sum += rem_cost[c]; r_pos++; }
                }
                const float r_thr = (r_pos > 0u) ? (0.20f * (r_sum / float(r_pos))) : 0.0f;
                const uint max_rev = min(64u, max(1u, K >> 4));
                uint rn = 0u;
                for (uint c = 0u; c < K && rn < max_rev; c++) {
                    const bool is_empty = (ep_cnt[c] == 0u);
                    if (!is_empty && rem_cost[c] >= r_thr) continue;
                    uint best_don = 0xFFFFFFFFu;
                    float best_e = is_empty ? 0.0f : (4.0f * rem_cost[c]);
                    for (uint d = 0u; d < K; d++) {
                        if (d == c || ep_cnt[d] < 4u || far_hidx[d] == 0xFFFFFFFFu) continue;
                        if (dist_sum[d] > best_e) { best_e = dist_sum[d]; best_don = d; }
                    }
                    if (best_don == 0xFFFFFFFFu) break;
                    rev_dst[rn] = c;
                    rev_don[rn] = best_don;
                    rev_hidx[rn] = far_hidx[best_don];
                    far_hidx[best_don] = 0xFFFFFFFFu;
                    dist_sum[best_don] *= 0.5f;
                    const float hn = fmaxf(n_ema[best_don] * 0.5f, 1.0f);
                    n_ema[best_don] = hn;
                    n_ema[c] = hn;
                    bias[c] = bias[best_don];
                    rn++;
                }
                rev_n = rn;
            }
            threadgroup_barrier(0);
            const uint rn = rev_n;
            for (uint r = 0u; r < rn; r++) {
                const uint dst = rev_dst[r];
                const uint don = rev_don[r];
                const float xf = load_half(rev_hidx[r]);
                const float cd = float(CB[(ulong) don * HD + tid]);
                const float step_v = 0.25f * (xf - cd);
                const float c_new_dst = cd + step_v;
                const float c_new_don = cd - step_v;
                CB[(ulong) dst * HD + tid] = h16(c_new_dst);
                CB[(ulong) don * HD + tid] = h16(c_new_don);
                SUM_G[(ulong) dst * HD + tid] = c_new_dst * n_ema[dst];
                SUM_G[(ulong) don * HD + tid] = c_new_don * n_ema[don];
                x_sh[tid] = c_new_dst;
                threadgroup_barrier(0);
                if (sg == 0u) {
                    const v4f v4 = *(const v4f *) &x_sh[d0];
                    const float n2 = simd_sum(dot(v4, v4));
                    if (lane == 0u) c_norm2[dst] = n2;
                }
                threadgroup_barrier(0);
                x_sh[tid] = c_new_don;
                threadgroup_barrier(0);
                if (sg == 0u) {
                    const v4f v4 = *(const v4f *) &x_sh[d0];
                    const float n2 = simd_sum(dot(v4, v4));
                    if (lane == 0u) c_norm2[don] = n2;
                }
                threadgroup_barrier(0);
            }
        }
    }
}

// 8b. `k_subq_assign_stream`: 4-wave parallel unbiased 128D Euclidean assignment (IVF trick: biases
//     from `e-means-balanced` are discarded here!). 1 barrier/page instead of `K/4`.
//     Grid = (ceil(nc / 8), NKV, n_slots), block = 128 (~5.1 KiB LDS).
extern "C" __global__ void __launch_bounds__(128, 4) k_subq_assign_stream(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5)
{
    const SubQBuildArgs & a = *(const SubQBuildArgs *) __b5;
    const uint ci0 = blockIdx.x * 8u;
    const uint g = blockIdx.y;
    const uint slot = blockIdx.z;
    const uint tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u;
    const uint K = min(max(a.subq_k, 32u), SUBQ_K_MAX);
    if (slot >= a.n_slots || g >= NKV || ci0 >= a.nc) return;

    const uint * KEYS = (const uint *) a.keys_ptr;
    const PageE8Desc * DESC = (const PageE8Desc *) a.desc_ptr;
    const ulong head_id = (ulong) slot * NKV + g;
    const h16 * CB = ((const h16 *) a.cb_ptr) + head_id * ((ulong) (K + 1u) * HD);
    ushort * ASSIGN = ((ushort *) a.assign_ptr) + head_id * ((ulong) a.nc * 2u);
    float * NORM = (a.norm_ptr != 0ull) ? ((float *) a.norm_ptr + head_id * (ulong) a.norm_stride) : nullptr;

    __shared__ float c_norm2[SUBQ_K_MAX]; // 4,096 B
    __shared__ float xlo_sh[HD];          //   512 B
    __shared__ float xhi_sh[HD];          //   512 B
    __shared__ float w_lo[4], w_hi[4];
    __shared__ uint  w_blo[4], w_bhi[4];

    const uint d0 = lane * 4u;
    for (uint c = sg; c < K; c += 4u) {
        const v4f c4 = mk_v4f(*(const v4h *) &CB[(ulong) c * HD + d0]);
        const float n2 = 0.5f * simd_sum(dot(c4, c4));
        if (lane == 0u) c_norm2[c] = n2;
    }
    threadgroup_barrier(0);

    const h16 * e8_cb_head = (a.e8_cb_ptr != 0ull)
        ? (((const h16 *) a.e8_cb_ptr) + head_id * ((ulong) (PROTO_K + 1u) * HD))
        : nullptr;
    const PageE8Desc * DESC_HEAD = DESC + head_id * (ulong) a.desc_pages;
    const uint ci1 = min(a.nc, ci0 + 8u);
    for (uint ci = ci0; ci < ci1; ci++) {
        const uint key = KEYS[ci];
        const PageE8Desc d = DESC_HEAD[key];
        float klo, khi;
        e8_decode_half_lane(d, e8_cb_head, tid, lane, klo, khi);
        xlo_sh[tid] = klo;
        xhi_sh[tid] = khi;
        threadgroup_barrier(0);

        const v4f xl4 = *(const v4f *) &xlo_sh[d0];
        const v4f xh4 = *(const v4f *) &xhi_sh[d0];
        const float x2_l = 0.5f * simd_sum(dot(xl4, xl4));
        const float x2_h = 0.5f * simd_sum(dot(xh4, xh4));
        float best_l = 1e30f, best_h = 1e30f;
        uint bl = 0u, bh = 0u;
        for (uint c = sg; c < K; c += 4u) {
            const v4f c4 = mk_v4f(*(const v4h *) &CB[(ulong) c * HD + d0]);
            const float half_n2 = c_norm2[c];
            const float dl = half_n2 - simd_sum(dot(xl4, c4));
            const float dh = half_n2 - simd_sum(dot(xh4, c4));
            if (dl < best_l) { best_l = dl; bl = c; }
            if (dh < best_h) { best_h = dh; bh = c; }
        }
        if (lane == 0u) {
            w_lo[sg] = best_l; w_blo[sg] = bl;
            w_hi[sg] = best_h; w_bhi[sg] = bh;
        }
        threadgroup_barrier(0);
        if (tid == 0u) {
            uint alo = w_blo[0], ahi = w_bhi[0];
            float vlo = w_lo[0], vhi = w_hi[0];
            #pragma unroll
            for (uint w = 1u; w < 4u; w++) {
                if (w_lo[w] < vlo || (w_lo[w] == vlo && w_blo[w] < alo)) { vlo = w_lo[w]; alo = w_blo[w]; }
                if (w_hi[w] < vhi || (w_hi[w] == vhi && w_bhi[w] < ahi)) { vhi = w_hi[w]; ahi = w_bhi[w]; }
            }
            ASSIGN[ci * 2u + 0u] = (ushort) alo;
            ASSIGN[ci * 2u + 1u] = (ushort) ahi;
            if (NORM != nullptr) {
                // Exact squared IVF quantization residual: min_c ||x - c||^2 = 2 * (0.5*||x||^2 + min_c(0.5*||c||^2 - x.c))
                const float d2_l = fmaxf(0.0f, 2.0f * (x2_l + vlo));
                const float d2_h = fmaxf(0.0f, 2.0f * (x2_h + vhi));
                NORM[ci] = fmaxf(d2_l, d2_h);
            }
        }
        threadgroup_barrier(0);
    }
}

// 8c. `k_subq_build_csr`: zero-global-atomic CSR builder + exact native-space Gaussian Splat `(mu_k, var_k)`.
//     Supports runtime `K <= 1024`. Grid = (n_slots, NKV, 1), block = 256 (~12.8 KiB LDS).
extern "C" __global__ void __launch_bounds__(256, 2) k_subq_build_csr(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5)
{
    const SubQBuildArgs & a = *(const SubQBuildArgs *) __b5;
    const uint slot = blockIdx.x, g = blockIdx.y;
    const uint tid = threadIdx.x;
    const uint K = min(max(a.subq_k, 32u), SUBQ_K_MAX);
    if (slot >= a.n_slots || g >= NKV || a.nc == 0u) return;

    const uint * KEYS = (const uint *) a.keys_ptr;
    const PageE8Desc * DESC = (const PageE8Desc *) a.desc_ptr;
    const ulong head_id = (ulong) slot * NKV + g;
    const ushort * ASSIGN = ((const ushort *) a.assign_ptr) + head_id * ((ulong) a.nc * 2u);
    h16 * MU_K = ((h16 *) a.mu_var_ptr) + head_id * (2u * (ulong) K * HD);
    h16 * VAR_K = MU_K + (ulong) K * HD;
    uint * OFF = ((uint *) a.off_ptr) + head_id * (ulong) (K + 1u);
    uint * POST = ((uint *) a.post_ptr) + head_id * (ulong) a.post_stride;

    __shared__ uint cnt_sh[SUBQ_K_MAX];        // 4,096 B
    __shared__ uint off_sh[SUBQ_K_MAX + 1u];   // 4,100 B
    __shared__ uint cur_sh[SUBQ_K_MAX];        // 4,096 B
    __shared__ uint  sk_ci[SUBQ_SKEL_M];       //   256 B
    __shared__ float sk_v[SUBQ_SKEL_M];        //   256 B

    for (uint b = tid; b < K; b += 256u) cnt_sh[b] = 0u;
    threadgroup_barrier(0);

    // Pass A: Count unique page postings per splat bucket (dedup if `b_lo == b_hi`).
    for (uint ci = tid; ci < a.nc; ci += 256u) {
        const uint blo = min((uint) ASSIGN[ci * 2u + 0u], K - 1u);
        const uint bhi = min((uint) ASSIGN[ci * 2u + 1u], K - 1u);
        atomicAdd(&cnt_sh[blo], 1u);
        if (bhi != blo) atomicAdd(&cnt_sh[bhi], 1u);
    }
    threadgroup_barrier(0);

    if (tid == 0u) {
        uint acc = 0u;
        for (uint b = 0u; b < K; b++) {
            off_sh[b] = acc;
            cur_sh[b] = acc;
            acc += cnt_sh[b];
        }
        off_sh[K] = acc;
    }
    threadgroup_barrier(0);

    for (uint b = tid; b <= K; b += 256u) OFF[b] = off_sh[b];

    // Pass B: Scatter `ci` into CSR `POST`.
    for (uint ci = tid; ci < a.nc; ci += 256u) {
        const uint blo = min((uint) ASSIGN[ci * 2u + 0u], K - 1u);
        const uint bhi = min((uint) ASSIGN[ci * 2u + 1u], K - 1u);
        const uint p0 = atomicAdd(&cur_sh[blo], 1u);
        if (p0 < a.post_stride) POST[p0] = ci;
        if (bhi != blo) {
            const uint p1 = atomicAdd(&cur_sh[bhi], 1u);
            if (p1 < a.post_stride) POST[p1] = ci;
        }
    }
    threadgroup_barrier(0);

    // Pass C: Compute exact native-space Gaussian Splat `(mu_k, var_k)` for all K buckets (2 buckets in parallel!).
    const PageE8Desc * DESC_HEAD = DESC + head_id * (ulong) a.desc_pages;
    const h16 * e8_cb_head = (a.e8_cb_ptr != 0ull)
        ? (((const h16 *) a.e8_cb_ptr) + head_id * ((ulong) (PROTO_K + 1u) * HD))
        : nullptr;
    const uint half = tid >> 7;        // 0 or 1
    const uint d = tid & 127u;         // dim 0..127
    const uint lane = d & 31u;
    for (uint b = half; b < K; b += 2u) {
        const uint p0 = off_sh[b];
        const uint p1 = min(off_sh[b + 1u], a.post_stride);
        if (p0 >= p1) {
            MU_K[(ulong) b * HD + d] = h16(0.0f);
            VAR_K[(ulong) b * HD + d] = h16(0.0f);
            continue;
        }
        long long isx = 0, isx2 = 0;
        uint nv = 0u;
        for (uint p = p0; p < p1; p++) {
            const uint ci = POST[p];
            const uint blo = min((uint) ASSIGN[ci * 2u + 0u], K - 1u);
            const uint bhi = min((uint) ASSIGN[ci * 2u + 1u], K - 1u);
            const uint key = KEYS[ci];
            const PageE8Desc desc = DESC_HEAD[key];
            float klo, khi;
            e8_decode_half_lane(desc, e8_cb_head, d, lane, klo, khi);
            if (blo == b) { const long long q = (long long) llroundf(klo * 4096.0f); isx += q; isx2 += q * q; nv++; }
            if (bhi == b) { const long long q = (long long) llroundf(khi * 4096.0f); isx += q; isx2 += q * q; nv++; }
        }
        const double inv = (nv > 0u) ? (1.0 / (double) nv) : 0.0;
        const double mk = (double) isx * inv / 4096.0;
        const double vk = fmax(0.0, (double) isx2 * inv / (4096.0 * 4096.0) - mk * mk);
        MU_K[(ulong) b * HD + d] = h16((float) mk);
        VAR_K[(ulong) b * HD + d] = h16((float) vk);
    }

    // Pass D: page-level outlier skeleton ranked by exact IVF quantization residual
    // (`min_c ||k_half - CB[c]||^2`, written across 100% of pages by `k_subq_assign_stream`).
    threadgroup_barrier(0);
    if (tid == 0u && a.skel_ptr != 0ull && a.skel_m > 0u) {
        const float * NORM = (const float *) a.norm_ptr + head_id * (ulong) a.norm_stride;
        const uint M = min(min(a.skel_m, (uint) SUBQ_SKEL_M), a.nc);
        uint n = 0u;
        if (M > 0u && a.norm_ptr != 0ull) {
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
        }
        uint * SKEL = (uint *) a.skel_ptr + head_id * (ulong) a.skel_m;
        for (uint i = 0u; i < a.skel_m; i++) SKEL[i] = (i < n) ? sk_ci[i] : 0xFFFFFFFFu;
    }
}

#endif
