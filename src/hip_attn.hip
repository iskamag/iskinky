// Prefill attention (k_attn_b) on gfx1030: hand-written replacement for the mechanical translation of
// prefill.metal's k_attn_b. hip/gen.py's hook_attn() turns the generated k_attn_b_impl into a forwarder
// to k_attn_b_h below and includes this file at the end of the generated module, so the exported kernel
// name, the buffer-slot ABI and the launch geometry (grid (ceil(T/8), NKV), 128 threads) are unchanged.
//
// Same arithmetic as the Metal kernel: one block per (8- or 16-token query tile, kv group g) -> 24 or
// 48 query rows (the positions x the 3 heads that share this group's keys), K/V staged in LDS as fp16,
// fp32 online softmax over the running max with the zero-logit sink (m = 0, l = 1), relative-position
// bias clipped at dist < EXT, sliding window through a.window, causal bound through kstart, epilogue
// o/l * sigmoid(gate). Only the order of the fp32 sums moved (fp16 pairs in the dot, a shuffle tree
// for the row max/sum).
//
// One implementation, k_attn_b_tile_t<QT, TH, RS, LISTED> (docs/shared-kv.md §4.1):
//
//  * RS is the row source: the dense position rings (k_attn_b, k_attn_b_16), the fp16 / KV8 page pool
//    (k_attn_b_paged*, k_attn_b_packed*) or the LS-KIVI page pool (k_attn_b_kivi*; defined in
//    src/hip_kivi.hip). The arithmetic is the same for all three, so any two of them are bit-identical
//    on the same rows.
//  * LISTED reads a page set: key index i is position sel[i >> 5] * 32 + (i & 31), an ascending list of
//    mapped pages (a stream with an unmapped range, or a sparse selection). The list never holds an
//    unmapped page, so the kernel has no INVALID test; the causal mask, the window and the relative
//    bias are computed from the positions. Contiguous is the identity list, the <false> instantiation.
//  * A listed sparse tile folds the ProtoMem background (docs/sparse-attention.md §5.1) into its
//    softmax: evaluated in the tile once per query row from the fp16 atoms (`pb->pf`).
//
// What changed is the schedule:
//
//  * lane = (query row group rg = tid >> 4, key pair kp = tid & 15). The lane owns rows 3rg+{0,1,2}
//    (one query position, its 3 heads), keys {kp, kp+16} and output dims [8kp, 8kp+8): 6 score
//    registers and 24 value accumulators, all in registers. The 16 lanes of a row group hold that
//    row's 32 keys, so the row max and the row sum are 4-step shuffles inside the group and the
//    online rescale of the accumulators never touches LDS or a barrier.
//  * the score dot runs on the fp16 q/k that are already in LDS, through fdot2 (v_dot2_f32_f16:
//    2 MAC per instruction, fp32 accumulate): per 8 dims 5 ds_read_b128 and 24 fdot2 for 48 MAC =
//    1.66 MAC/instr, against ~0.27 for the fp32 `dot(v4f, v4f)` form (8 converts per 4 MAC).
//  * the value pass is 3 rows x 8 dims per lane: per key one ds_read_b128 for v, one for the four
//    probabilities, and 24 fp32 FMA, instead of one output dim per thread re-reading LDS for every MAC.
//  * K is staged transposed, [dim unit][key ^ (unit & 7)], so the staging writes and the score reads
//    are bank-conflict free; V stays [key][dim unit], which is what the value pass wants.
//  * the next block's K/V units are fetched into registers while the current block's arithmetic
//    runs: the page-table -> row chain (two dependent memory latencies) overlaps the block's work
//    instead of idling the block between barriers (one block per CU at QT=16). The units are
//    dequantised (KV8, KIVI) and written to LDS at the top of the next iteration.
//  * the relative bias runs only for the blocks within EXT of the tile's first query (a uniform
//    decision per block), and the row-group reductions are plain wave shuffles.
//  * two barriers per staged key block: one after the stage, one after the probabilities are
//    written. The softmax and the rescale need none (they are in registers and in-wave shuffles).
#ifndef AT_NK
#define AT_NK   32          // keys staged per block iteration
#endif
#define AT_NU   16          // 16-byte units per key row (HD = 128 halves)
#define AT_NG   16          // lanes per row group = key pairs per staged block
#define AT_NPT  (AT_NK * AT_NU / 256)   // K/V units per lane at TH=256
#ifndef KV_PAGE
#define KV_PAGE 32          // tokens per page (src/paged.rs KV_BLK)
#endif
#define AT_PROTO_K 64u      // prototypes per (full slot, kv group) the fused fold evaluates

template <int QT>
struct AttnStageT {
    h16   qs[QT * 3][HD];         // query rows, fp16, already scaled+clipped by k_kvprep_b
    int4  ks[AT_NU * AT_NK];      //  8.0 KiB: [dim unit][key ^ (unit & 7)]
    int4  vs[AT_NK * AT_NU];      //  8.0 KiB: [key][dim unit]
    float ss[QT * 3][AT_NK];      // exp(s - m) of this key block, the value pass's p
    float rs[QT * 3][NREL];       // relative-position weights of the 3*QT rows
    float sk[QT * 3];             // per-head sink the scores are offset by
    h16   pw[QT * 3][AT_PROTO_K]; // fused per-row ProtoMem fold: exp(logit - M) of every prototype
};
using AttnStage = AttnStageT<AQT>;

__device__ __forceinline__ float at_fdot2(v2h a, v2h b, float c) { return __builtin_amdgcn_fdot2(a, b, c, false); }

// the i-th fp16 pair of a 16-byte LDS unit
__device__ __forceinline__ v2h at_pair(const int4 u, int i) { return *(const v2h *) (((const uint *) &u) + i); }

// one step of a row-group reduction. The tile runs a full wave (no lane returns early), so this is
// the bare ds_bpermute; the _sync form adds an exec-mask test and a slow path per shuffle.
__device__ __forceinline__ float at_shfl_xor(float v, int lane_mask) { return __shfl_xor(v, lane_mask, 32); }

// Synthetic Truncated-Stein U-Net bottleneck token per (list_slot, g): 1,552 B (16-byte aligned).
// Used by the decode / verify kernels (defined here before src/hip_paged.hip and src/hip_spec.hip).
struct SteinTok {
    float l_bg[3];      // log Z_bg - sink[h] (-INFINITY when disabled / M_bg == 0)
    float pad;
    float v_bg[3][HD];  // mu_v + shrink[h] * (Sigma_vk @ q_h)
};
static_assert(sizeof(SteinTok) == 1552u, "SteinTok must be 1552 B");

// ---- fused per-row ProtoMem fold -----------------------------------------------------------------------
// `k_proto_eval_b`'s formula in fp32, evaluated inside the listed tile once per query row from the
// normalized fp16 atoms: no `SteinTok` is written or read, and every row uses its own query, tau
// and sink.

#define AT_PROTO_MASS_CAP   1048576.0f
#define AT_PF_FULL_STRIDE   784u       // ProtoAtomFull: mu_k | mu_v | var_k | count | m_tot
#define AT_PF_MOD_STRIDE    528u       // ProtoAtom:     mu_k | mu_v | count | pad
#define AT_PF_MU_V_OFF      256u       // both records: mu_k is 128 fp16 (256 B) at offset 0
#define AT_PF_VAR_K_OFF     512u       // ProtoAtomFull only
#define AT_PF_CNT_OFF_FULL  768u
#define AT_PF_MTOT_OFF      776u       // ProtoAtomFull::m_tot (ulong, written on atom 0 by k_proto_atoms)
#define AT_PF_CNT_OFF_MOD   512u
#define AT_PF_NONE          0xFFFFFFFFu   // a tile's fold word: this tile folds nothing

// Per-tile inputs. `atoms` is one head's `[PROTO_K]` `ProtoAtomFull` in VRAM (0 = no live
// prototypes; atom 0 carries `m_tot` at `AT_PF_MTOT_OFF`), `mod` its `[mod_n]` mounted
// `ProtoAtom` (0 = none), and `tcut` the selector's `[3]` cutoffs of the tile's list slot.
struct ProtoFold {
    const uchar * atoms;
    const uchar * mod;
    const float * tcut;
    float mgf_c;
    uint  mod_n;        // mounted module atoms per (slot, g)
    uint  pages;        // unselected candidate pages the fold claims (M_bg / KV_PAGE)
    uint  proto_only;   // k=0 mode: the fold carries the whole M_tot and takes no T_cut clamp
};

// Fused-fold fields of a listed attention dispatch (`ProtoFoldArgs` in src/engine/mod.rs): raw
// pointers as `lo, hi` pairs (all 0 = none), the mounted-atom count, the head geometry, the
// dispatch's per-tile locator (`seq` for the single-stream prefill, the META offset of the per-tile
// fold words for the packed one; `word` is the single-stream's fold word), and `list_stride`
// (0 disables the fold).
struct ProtoFoldArgs {
    uint  atom_lo, atom_hi, mod_lo, mod_hi, tcut_lo, tcut_hi;
    uint  mod_n, n_slots, seq_or_fold0, word;
    float mgf_c;
    uint  list_stride;
};

// Raw per-dispatch inputs (`lo, hi` pairs, all 0 = none) and the per-tile fold word
// (`pages | proto_only << 31`, `AT_PF_NONE` = none).
struct ProtoFoldSrc {
    ulong atoms, mod, tcut;
    float mgf_c;
    uint  mod_n, n_slots;
    uint  word;
};

// Resolve the fold of one listed tile from `ProtoFoldSrc`. `head` is `(seq * n_slots + slot) * NKV + g`;
// a source that is absent stays null (a mounted module can be folded with no live prototypes).
__device__ __forceinline__ bool at_proto_fold_init(const ProtoFoldSrc & s, ulong head, uint slot, uint g, uint lslot, ProtoFold & pf) {
    if (s.word == AT_PF_NONE) return false;
    pf.atoms = s.atoms ? (const uchar *) (s.atoms + head * (AT_PROTO_K * AT_PF_FULL_STRIDE)) : nullptr;
    pf.mod = s.mod ? (const uchar *) (s.mod + ((ulong) slot * NKV + g) * (ulong) s.mod_n * AT_PF_MOD_STRIDE) : nullptr;
    pf.tcut = s.tcut ? (const float *) (s.tcut + ((ulong) lslot * NKV + g) * 3u * 4u) : nullptr;
    pf.mgf_c = s.mgf_c;
    pf.mod_n = s.mod_n;
    pf.pages = s.word & 0x7FFFFFFFu;
    pf.proto_only = s.word >> 31;
    return true;
}

// `ProtoFoldSrc` of a kernel argument block's `pf` member.
#define AT_PROTO_FOLD_SRC(pa) \
    ProtoFoldSrc { ((ulong) (pa).pf.atom_hi << 32) | (ulong) (pa).pf.atom_lo, \
                   ((ulong) (pa).pf.mod_hi << 32) | (ulong) (pa).pf.mod_lo, \
                   ((ulong) (pa).pf.tcut_hi << 32) | (ulong) (pa).pf.tcut_lo, \
                   (pa).pf.mgf_c, (pa).pf.mod_n, (pa).pf.n_slots, 0u }

// Paged row lookup, defined in src/hip_paged.hip (included after this file). `wrap` is 0 for a
// full-attention table. A listed read adds the page set: `sel[sel_off ..]` is an ascending list of
// mapped logical pages and `nkeys` its key count (a multiple of KV_PAGE); `sel == nullptr` means the
// contiguous range.
struct PagedBRow { const uint * pt; const uint * sel; uint n_pages, slot, wrap, sel_off, nkeys; uint n_slots, seq, tail_pos0, kivi_bits; const void * hot_desc = nullptr; const ProtoFold * pf = nullptr; };
__device__ __forceinline__ const kv_t * at_page_row(kv_t * KV, const PagedBRow & pb, uint g, uint page, uint off, uint which);

// ---- row sources ------------------------------------------------------------------------------------------

enum RowSrc { ROWS_DENSE = 0, ROWS_PAGED = 1, ROWS_KIVI = 2 };

// One 16-byte unit (8 dims) of K and V of one key, in registers between fetch and store: fp16 rows
// as int4; KV8 rows as the raw 8 code bytes (k.x, k.y) with the row's two scale words (k.z, k.w).
struct KvUnit { int4 k, v; float a, b; };

// KV8 row scale from the two scale words of the row's first eight bytes (kernels.hip `kv_vscale`,
// repeated here because a fetched unit carries the words, not the pointer)
#ifdef KV8
__device__ __forceinline__ float at_kv8_scale(uint w0, uint w1) {
    const uint hi = ((w0 & 0x01010101u) * 0x08040201u) >> 24, lo = ((w1 & 0x01010101u) * 0x08040201u) >> 24;
    return kv_scale(((hi & 15u) << 4) | (lo & 15u));
}
#endif

// fp16 / KV8 units (dense rings and page pool): staged into LDS as fp16 pairs
template <int QT>
__device__ __forceinline__ void at_store_unit(AttnStageT<QT> & S, const KvUnit & u, uint j, uint du) {
#ifdef KV8
    const float kf = at_kv8_scale(u.k.z, u.k.w), vf = at_kv8_scale(u.v.z, u.v.w);
    int4 k, v;
    ((v4h *) &k)[0] = mk_v4h(mk_v4f(mk_v4c(*(const p_c4 *) &u.k.x)) * kf);
    ((v4h *) &k)[1] = mk_v4h(mk_v4f(mk_v4c(*(const p_c4 *) &u.k.y)) * kf);
    ((v4h *) &v)[0] = mk_v4h(mk_v4f(mk_v4c(*(const p_c4 *) &u.v.x)) * vf);
    ((v4h *) &v)[1] = mk_v4h(mk_v4f(mk_v4c(*(const p_c4 *) &u.v.y)) * vf);
    S.ks[du * AT_NK + (j ^ (du & 7))] = k;
    S.vs[j * AT_NU + du] = v;
#else
    S.ks[du * AT_NK + (j ^ (du & 7))] = u.k;
    S.vs[j * AT_NU + du] = u.v;
#endif
}

// the epilogue of the dense and paged sources: o/l * sigmoid(gate)
template <int QT, int TH>
__device__ __forceinline__ void at_finish_gated(AttnStageT<QT> & S, float * A, const AttnBArgs & a, uint g, uint t0, uint nq,
                                                const PagedBRow *, ushort tid, const float (&o)[3][8], const float * m, const float * l) {
    const uint rg = tid >> 4, kp = tid & (AT_NG - 1);
    #pragma unroll
    for (int h = 0; h < 3; h++) {
        if (rg < nq) {
            const uint i0 = (t0 + rg) * (NH * HD) + (g * 3 + h) * HD + kp * 8;
            #pragma unroll
            for (int d = 0; d < 8; d++) {
                const uint i = i0 + d;
                A[a.out_off + i] = o[h][d] / l[h] * sigm(A[a.gate_off + i]);
            }
        }
    }
}

// fetch 8 code bytes (KV8) or 16 bytes (fp16) of one row unit; `row` is the key's row start
template <bool KV8P>
__device__ __forceinline__ int4 at_fetch_row_unit(const kv_t * row, uint du) {
    int4 r;
    if constexpr (KV8P) {
        r.x = *(const uint *) (row + du * 8); r.y = *(const uint *) (row + du * 8 + 4);
    } else {
        // two v4h (8 B) reads rather than one 16 B read: the engine only guarantees 8-byte alignment
        // of a K/V row (the kernel this replaces loaded v4h as well)
        ((v4h *) &r)[0] = *(const v4h *) (row + du * 8);
        ((v4h *) &r)[1] = *(const v4h *) (row + du * 8 + 4);
    }
    return r;
}

// A row source: fetches one unit into registers (no LDS) and finishes the output rows.
template <RowSrc RS> struct Rows;

// the dense position rings (k_attn_b, k_attn_b_16): `key` is a position
template <> struct Rows<ROWS_DENSE> {
    template <int QT, int TH, bool LISTED>
    static __device__ __forceinline__ void fetch(KvUnit & u, kv_t * KV, const AttnBArgs & a, const float * A, const PagedBRow *, uint g, uint key, uint du) {
        static_assert(!LISTED, "the dense rings have no page set");
        const uint idx = (uint) ((int) key - a.kpos0);
        // INK_LOOP_KV reader pass: this chunk's own rows live in the activation arena, older rows in
        // the ring. cap2 == 0 disables the reader (docs/loop-kv.md).
        const bool loc = a.cap2 != 0u && key >= a.p0_2;
        const uint lp = loc ? key - a.p0_2 : 0u;
        const kv_t * kr = loc ? ((const kv_t *) A) + a.k2 + (g * a.cap2 + lp) * HD : KV + a.k_base + (g * a.cap + idx) * HD;
        const kv_t * vr = loc ? ((const kv_t *) A) + a.v2 + (g * a.cap2 + lp) * HD : KV + a.v_base + (g * a.cap + idx) * HD;
#ifdef KV8
        u.k = at_fetch_row_unit<true>(kr, du); u.v = at_fetch_row_unit<true>(vr, du);
        u.k.z = *(const uint *) kr; u.k.w = *(const uint *) (kr + 4);
        u.v.z = *(const uint *) vr; u.v.w = *(const uint *) (vr + 4);
#else
        u.k = at_fetch_row_unit<false>(kr, du); u.v = at_fetch_row_unit<false>(vr, du);
#endif
    }
    template <int QT> static __device__ __forceinline__ void store(AttnStageT<QT> & S, const KvUnit & u, uint j, uint du) {
        at_store_unit<QT>(S, u, j, du);
    }
    template <int QT, int TH> static __device__ __forceinline__ void finish(AttnStageT<QT> & S, float * A, const AttnBArgs & a, uint g, uint t0, uint nq,
                                                                           const PagedBRow * pb, ushort tid, const float (&o)[3][8], const float * m, const float * l) {
        at_finish_gated<QT, TH>(S, A, a, g, t0, nq, pb, tid, o, m, l);
    }
};

// the fp16 / KV8 page pool (k_attn_b_paged*, k_attn_b_packed*): `key` is a key index, a position for
// the contiguous range and sel[i >> 5] * 32 + (i & 31) for a list
template <> struct Rows<ROWS_PAGED> {
    template <int QT, int TH, bool LISTED>
    static __device__ __forceinline__ void fetch(KvUnit & u, kv_t * KV, const AttnBArgs & a, const float * A, const PagedBRow * pb, uint g, uint key, uint du) {
        const uint page = LISTED ? pb->sel[pb->sel_off + (key >> 5)] : (key >> 5), off = key & 31u;
        const uint pos = (page << 5) | off;
        // INK_LOOP_KV reader pass: chunk's own rows live in the activation arena scratch; older
        // rows come from the owner's pages (works identically for contiguous and listed page sets).
        const bool loc = a.cap2 != 0u && pos >= a.p0_2;
        const uint lp = loc ? pos - a.p0_2 : 0u;
        const kv_t * lk = loc ? ((const kv_t *) A) + a.k2 + (g * a.cap2 + lp) * HD : nullptr;
        const kv_t * lv = loc ? ((const kv_t *) A) + a.v2 + (g * a.cap2 + lp) * HD : nullptr;
        const kv_t * kr = loc ? lk : at_page_row(KV, *pb, g, page, off, 0);
        const kv_t * vr = loc ? lv : kr + NKV * (KV_PAGE * HD);   // at_page_row's `which` = 1
#ifdef KV8
        u.k = at_fetch_row_unit<true>(kr, du); u.v = at_fetch_row_unit<true>(vr, du);
        u.k.z = *(const uint *) kr; u.k.w = *(const uint *) (kr + 4);
        u.v.z = *(const uint *) vr; u.v.w = *(const uint *) (vr + 4);
#else
        u.k = at_fetch_row_unit<false>(kr, du); u.v = at_fetch_row_unit<false>(vr, du);
#endif
    }
    template <int QT> static __device__ __forceinline__ void store(AttnStageT<QT> & S, const KvUnit & u, uint j, uint du) {
        at_store_unit<QT>(S, u, j, du);
    }
    template <int QT, int TH> static __device__ __forceinline__ void finish(AttnStageT<QT> & S, float * A, const AttnBArgs & a, uint g, uint t0, uint nq,
                                                                           const PagedBRow * pb, ushort tid, const float (&o)[3][8], const float * m, const float * l) {
        at_finish_gated<QT, TH>(S, A, a, g, t0, nq, pb, tid, o, m, l);
    }
};

// query rows, relative-position weights and sinks of the block: identical to the Metal kernel's prologue.
// The query rows are staged in LDS although every lane of a row group reads the same 16 bytes: three
// fp16 rows are 192 VGPRs per lane, more than the tile has to spare (a register copy spills).
template <int QT, int TH>
__device__ __forceinline__ void at_load_t(AttnStageT<QT> & S, const float * A, const AttnBArgs & a, uint g, uint t0, uint nq, uint tid) {
    #pragma unroll
    for (uint q = 0; q < QT * 3 * AT_NU / TH; q++) {
        const uint i = tid + q * TH, row = i >> 4, du = i & 15, tt = row / 3, h = row % 3;
        const ulong base = (ulong) a.qp_off + (ulong) (t0 + tt) * (NH * HD) + (ulong) (g * 3 + h) * HD + du * 8;
        v4h lo = mk_v4h(0.0f), hi = mk_v4h(0.0f);
        if (tt < nq) { lo = mk_v4h(*(const v4f *) (A + base)); hi = mk_v4h(*(const v4f *) (A + base + 4)); }
        ((v4h *) &S.qs[row][du * 8])[0] = lo;
        ((v4h *) &S.qs[row][du * 8])[1] = hi;
    }
    for (uint i = tid; i < QT * 3 * NREL; i += TH) {
        const uint row = i / NREL, r = i % NREL, tt = row / 3, h = row % 3;
        S.rs[row][r] = tt < nq ? A[a.rp_off + (t0 + tt) * (NH * NREL) + (g * 3 + h) * NREL + r] : 0.0f;
    }
    if (tid < QT * 3) { const uint tt = tid / 3, h = tid % 3; S.sk[tid] = tt < nq ? A[a.sink_off + (t0 + tt) * NH + g * 3 + h] : 0.0f; }
}

// ---- the page set of a listed read ------------------------------------------------------------------------

// first key index at or after position `pos` (an ascending list of pages)
__device__ __forceinline__ uint at_list_lower(const PagedBRow & pb, uint pos) {
    if (pos == 0) return 0;
    const uint n = pb.nkeys >> 5, pg = (pos - 1) >> 5;
    uint lo = 0, hi = n;
    while (lo < hi) { const uint mid = (lo + hi) >> 1; if (pb.sel[pb.sel_off + mid] < pg) lo = mid + 1; else hi = mid; }
    return (lo << 5) + ((lo < n && pb.sel[pb.sel_off + lo] == pg) ? (pos - (pg << 5)) : 0u);
}
// one past the last key index at or before position `pos`
__device__ __forceinline__ uint at_list_upper(const PagedBRow & pb, uint pos) {
    const uint n = pb.nkeys >> 5, pg = pos >> 5;
    uint lo = 0, hi = n;
    while (lo < hi) { const uint mid = (lo + hi) >> 1; if (pb.sel[pb.sel_off + mid] <= pg) lo = mid + 1; else hi = mid; }
    return (lo > 0 && pb.sel[pb.sel_off + lo - 1] == pg) ? ((lo - 1) << 5) + (pos & 31u) + 1u : (lo << 5);
}

// `mu_v` of the fold's current cluster tile, staged `[cluster][dim unit]` in the key/value stage,
// which the key loop is done with: clusters 0..31 in `vs`, 32..63 in `ks`.
template <int QT>
__device__ __forceinline__ int4 & at_pf_mu_v(AttnStageT<QT> & S, uint c, uint du) {
    return c < 32u ? S.vs[c * AT_NU + du] : S.ks[(c - 32u) * AT_NU + du];
}

// Fold the per-row ProtoMem background into the lane's row (`o, m, l`: its 3 heads and 8 output
// dims). Lane = (row group rg, key pair kp) as in the key loop: the 16 lanes of a row group split
// the 64 prototypes four each (c = 4 * kp + j), reduce the log-sum-exp with the row group's xor
// shuffles, publish the normalized weights through `S.pw`, and every lane then sums all 64 `mu_v`
// over its 8 output dims. fp32 throughout; the reduction order is fixed and nothing is atomic, so
// the result is a pure function of the inputs (a sparse prefill bakes it into its K/V pages).
template <int QT, int TH>
__device__ __forceinline__ void at_proto_fold(AttnStageT<QT> & S, const ProtoFold & pf, uint nq, ushort tid,
                                              float (&o)[3][8], float (&m)[3], float (&l)[3])
{
    const uint rg = tid >> 4, kp = tid & (AT_NG - 1u), r0 = rg * 3u;
    const bool row = rg < nq;
    // The fold claims `pages` unselected candidate pages, but never more mass than the state holds.
    // `m_tot` lives in VRAM on atom 0 (`AT_PF_MTOT_OFF`), so the tile never touches host-RAM state.
    float eff = 0.0f;
    if (pf.atoms != nullptr) {
        const float m_tot = (float) *(const ulong *) (pf.atoms + AT_PF_MTOT_OFF);
        if (m_tot > 0.0f) {
            const float m_bg = (pf.proto_only != 0u) ? m_tot : (float) pf.pages * (float) KV_PAGE;
            eff = fminf(fminf(m_bg, m_tot), AT_PROTO_MASS_CAP) / m_tot;
        }
    }
    const bool live_tile = eff > 0.0f;
    const bool has_mod = (pf.mod != nullptr) && (pf.mod_n > 0u);
    // cluster tiles: the live prototypes, then the mounted module atoms 64 at a time
    const uint n_ct = (live_tile ? 1u : 0u) + (has_mod ? (pf.mod_n + AT_PROTO_K - 1u) / AT_PROTO_K : 0u);
    if (n_ct == 0u) return;
    float tc[3];
    #pragma unroll
    for (int h = 0; h < 3; h++) {
        float t = (live_tile && pf.proto_only == 0u && pf.pages > 0u && pf.tcut != nullptr && isfinite(pf.tcut[h]))
            ? pf.tcut[h] : 1e30f;
        // Clamp sub-block `T_cut` by each row's own exact attended max raw logit so a row whose
        // query peaks lower than the sub-block mean-Q never lets background prototypes out-vote it.
        if (row && live_tile && pf.proto_only == 0u && pf.pages > 0u && isfinite(m[h])) {
            t = fminf(t, m[h] + S.sk[r0 + h]);
        }
        tc[h] = t;
    }

    __shared__ float mod_tot_sh;
    if (has_mod && tid < 32u) {
        float s = 0.0f;
        for (uint i = tid; i < pf.mod_n; i += 32u) {
            const float c = (float) *(const double *) (pf.mod + (ulong) i * AT_PF_MOD_STRIDE + AT_PF_CNT_OFF_MOD);
            if (c > 0.0f && isfinite(c)) s += c;
        }
        s = simd_sum(s);
        if (tid == 0u) mod_tot_sh = s;
    }
    threadgroup_barrier(0);
    const float mod_scale = (has_mod && mod_tot_sh > AT_PROTO_MASS_CAP) ? (AT_PROTO_MASS_CAP / mod_tot_sh) : 1.0f;

    float fm[3] = {-INFINITY, -INFINITY, -INFINITY};   // the prototypes' running (max, sum, value)
    float fl[3] = {0.0f, 0.0f, 0.0f};
    float fo[3][8];
    #pragma unroll
    for (int h = 0; h < 3; h++) {
        #pragma unroll
        for (int d = 0; d < 8; d++) fo[h][d] = 0.0f;
    }
    const float inv_c2 = (pf.mgf_c > 0.0f) ? (0.5f / pf.mgf_c) : 0.0f;

    for (uint ct = 0u; ct < n_ct; ct++) {
        const bool is_live = live_tile && ct == 0u;
        const uint mi = ct - (live_tile ? 1u : 0u);
        const uint n = is_live ? AT_PROTO_K : min(AT_PROTO_K, pf.mod_n - mi * AT_PROTO_K);
        const uint stride = is_live ? AT_PF_FULL_STRIDE : AT_PF_MOD_STRIDE;
        const uint cnt_off = is_live ? AT_PF_CNT_OFF_FULL : AT_PF_CNT_OFF_MOD;
        const uchar * base = is_live ? pf.atoms : pf.mod + (ulong) mi * AT_PROTO_K * AT_PF_MOD_STRIDE;
        const float scale = is_live ? eff : mod_scale;
        if (ct > 0u) threadgroup_barrier(0);       // the previous tile's value pass reads the stage
        // stage mu_v; past `n` it stays zero (those weights are zero too)
        for (uint i = tid; i < AT_PROTO_K * AT_NU; i += TH) {
            const uint c = i >> 4, du = i & 15u;
            int4 x = {0, 0, 0, 0};
            if (c < n) x = *(const int4 *) (base + (ulong) c * stride + AT_PF_MU_V_OFF + du * 16u);
            at_pf_mu_v<QT>(S, c, du) = x;
        }
        // log mass of this lane's four prototypes
        const uint c0 = kp * 4u;
        float lw[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; j++) {
            const float cnt = (c0 + j < n) ? (float) *(const double *) (base + (ulong) (c0 + j) * stride + cnt_off) : 0.0f;
            lw[j] = (cnt > 0.0f && isfinite(cnt)) ? logf(cnt * scale) : -INFINITY;
        }
        threadgroup_barrier(0);                     // mu_v staged
        float lg[3][4];
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            #pragma unroll
            for (int j = 0; j < 4; j++) lg[h][j] = -INFINITY;
        }
        if (row) {
            #pragma unroll 4
            for (uint j = 0u; j < 4u; j++) {
                if (lw[j] == -INFINITY) continue;
                const uchar * cp = base + (ulong) (c0 + j) * stride;
                float dq[3] = {0.0f, 0.0f, 0.0f};     // q . mu_k, the logit before the MGF and T_cut
                #pragma unroll 4
                for (uint du = 0u; du < AT_NU; du++) {
                    const int4 mk = *(const int4 *) (cp + du * 16u);                            // mu_k
                    #pragma unroll
                    for (int h = 0; h < 3; h++) {
                        const int4 q = *(const int4 *) &S.qs[r0 + h][du * 8];
                        #pragma unroll
                        for (int b = 0; b < 4; b++) dq[h] = at_fdot2(at_pair(q, b), at_pair(mk, b), dq[h]);
                    }
                }
                float qvk[3] = {0.0f, 0.0f, 0.0f};
                if (is_live) {
                    #pragma unroll 4
                    for (uint du = 0u; du < AT_NU; du++) {
                        const int4 vk = *(const int4 *) (cp + AT_PF_VAR_K_OFF + du * 16u);           // var_k
                        #pragma unroll
                        for (int h = 0; h < 3; h++) {
                            const int4 q = *(const int4 *) &S.qs[r0 + h][du * 8];
                            const v4f q0 = mk_v4f(*(const v4h *) &q.x), q1 = mk_v4f(*(const v4h *) &q.z);
                            const v4f v0 = mk_v4f(*(const v4h *) &vk.x), v1 = mk_v4f(*(const v4h *) &vk.z);
                            qvk[h] += dot(q0 * q0, v0) + dot(q1 * q1, v1);
                        }
                    }
                }
                #pragma unroll
                for (int h = 0; h < 3; h++) {
                    const float corr = (is_live && pf.mgf_c > 0.0f) ? pf.mgf_c * log1pf(fmaxf(qvk[h], 0.0f) * inv_c2) : 0.0f;
                    // Only clamp live stream prototypes against T_cut (the weakest selected live page);
                    // mounted .ipm cartridges have no verbatim pages in the live top-K set (matches k_proto_eval_b).
                    const float sc = is_live ? fminf(dq[h] + corr, tc[h]) : dq[h];
                    lg[h][j] = sc + lw[j] - S.sk[r0 + h];
                }
            }
        }
        // log-sum-exp over the prototypes: 4 in the lane, then the row group's 16 lanes
        float mloc[3], lloc[3];
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            const float mx = fmaxf(fmaxf(lg[h][0], lg[h][1]), fmaxf(lg[h][2], lg[h][3]));
            float s = 0.0f;
            if (mx > -INFINITY) {
                #pragma unroll
                for (int j = 0; j < 4; j++) s += expf(lg[h][j] - mx);
            }
            float mg = mx;
            mg = fmaxf(mg, at_shfl_xor(mg, 1));
            mg = fmaxf(mg, at_shfl_xor(mg, 2));
            mg = fmaxf(mg, at_shfl_xor(mg, 4));
            mg = fmaxf(mg, at_shfl_xor(mg, 8));
            float t = (mx == -INFINITY) ? 0.0f : s * expf(mx - mg);
            t += at_shfl_xor(t, 1);
            t += at_shfl_xor(t, 2);
            t += at_shfl_xor(t, 4);
            t += at_shfl_xor(t, 8);
            mloc[h] = mg;
            lloc[h] = t;
        }
        if (row) {
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                const float mn = fmaxf(fm[h], mloc[h]);
                const float ro = (fm[h] == -INFINITY) ? 0.0f : expf(fm[h] - mn);
                const float rc = (mloc[h] == -INFINITY) ? 0.0f : expf(mloc[h] - mn);
                fl[h] = fl[h] * ro + lloc[h] * rc;
                fm[h] = mn;
                #pragma unroll
                for (int d = 0; d < 8; d++) fo[h][d] *= ro;
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float x = lg[h][j];
                    S.pw[r0 + h][c0 + j] = h16((x == -INFINITY) ? 0.0f : expf(x - mn));
                }
            }
        }
        threadgroup_barrier(0);                     // weights published
        if (row) {
            for (uint c = 0u; c < AT_PROTO_K; c++) {
                const int4 v = at_pf_mu_v<QT>(S, c, kp);
                const v4f v0 = mk_v4f(*(const v4h *) &v.x), v1 = mk_v4f(*(const v4h *) &v.z);
                #pragma unroll
                for (int h = 0; h < 3; h++) {
                    const float w = (float) S.pw[r0 + h][c];
                    fo[h][0] += w * v0.x; fo[h][1] += w * v0.y; fo[h][2] += w * v0.z; fo[h][3] += w * v0.w;
                    fo[h][4] += w * v1.x; fo[h][5] += w * v1.y; fo[h][6] += w * v1.z; fo[h][7] += w * v1.w;
                }
            }
        }
    }
    // One synthetic token (l_bg = log Z, v_bg = O / Z) joins the row's softmax.
    if (row) {
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            if (fl[h] > 0.0f && fm[h] > -INFINITY) {
                const float lbg = fm[h] + logf(fl[h]);
                const float m2 = fmaxf(m[h], lbg);
                const float w_old = (m[h] == -INFINITY) ? 0.0f : expf(m[h] - m2);
                const float k = expf(lbg - m2) / fl[h];
                l[h] = l[h] * w_old + k * fl[h];
                #pragma unroll
                for (int d = 0; d < 8; d++) o[h][d] = o[h][d] * w_old + k * fo[h][d];
                m[h] = m2;
            }
        }
    }
}

// ---- the tile ---------------------------------------------------------------------------------------------

// the `nk` keys of block `kc` (index space; lanes past nk-1 repeat the last key, which the mask drops)
template <int QT, int TH, RowSrc RS, bool LISTED>
__device__ __forceinline__ void at_fetch(KvUnit (&u)[AT_NK * AT_NU / TH], kv_t * KV, const AttnBArgs & a, const float * A, const PagedBRow * pb, uint g, uint kc, uint nk, uint tid) {
    #pragma unroll
    for (uint q = 0; q < AT_NK * AT_NU / TH; q++) {
        const uint i = tid + q * TH, j = i >> 4, du = i & 15;
        Rows<RS>::template fetch<QT, TH, LISTED>(u[q], KV, a, A, pb, g, kc + min(j, nk - 1), du);
    }
}

template <int QT, int TH, RowSrc RS>
__device__ __forceinline__ void at_store(AttnStageT<QT> & S, const KvUnit (&u)[AT_NK * AT_NU / TH], uint tid) {
    #pragma unroll
    for (uint q = 0; q < AT_NK * AT_NU / TH; q++) {
        const uint i = tid + q * TH, j = i >> 4, du = i & 15;
        Rows<RS>::template store<QT>(S, u[q], j, du);
    }
}

// `S` is the block's stage, declared by the dispatcher so that both page-set kinds share it (a
// __shared__ object inside a LISTED-instantiated tile would be allocated once per instantiation).
template <int QT, int TH, RowSrc RS, bool LISTED>
__device__ __forceinline__ void k_attn_b_tile_t(const uchar * PB, float * A, kv_t * KV, const AttnBArgs & a, uint g, uint t0, uint nq, uint pfirst, ushort tid, const PagedBRow * pb, uint min_kpos, AttnStageT<QT> & S) {
    static_assert(RS != ROWS_DENSE || !LISTED, "the dense rings have no page set");
    constexpr uint NU = AT_NK * AT_NU / TH;
    const uint rg = tid >> 4, kp = tid & (AT_NG - 1), r0 = rg * 3;
    at_load_t<QT, TH>(S, A, a, g, t0, nq, tid);
    const uint plast = pfirst + nq - 1, qp = pfirst + rg;
    const uint kstart_w = (a.window > 0 && pfirst + 1 > a.window) ? pfirst + 1 - a.window : 0;
    const uint kstart = kstart_w > min_kpos ? kstart_w : min_kpos;
    // the block's key range [kc0, kc_end): positions for the contiguous range, list indices for a set.
    // Page-aligning `kstart` for paged/KIVI aligns every 32-key block to a single page and keeps
    // QT=16 bit-identical to QT=8 past the SWA window (same 32-key block boundaries).
    const uint kstart_pg = (RS != ROWS_DENSE) ? (kstart & ~31u) : kstart;
    uint kc0 = kstart_pg, kc_end = plast + 1;
    if constexpr (LISTED) {
        kc0 = at_list_lower(*pb, kstart_pg);
        kc_end = min(at_list_upper(*pb, plast), pb->nkeys);
    }
    const float * relb = (const float *) (PB + a.relbias_w);
    float o[3][8], m[3], l[3];
    #pragma unroll
    for (int h = 0; h < 3; h++) { m[h] = 0.0f; l[h] = 1.0f; for (int d = 0; d < 8; d++) o[h][d] = 0.0f; }
    KvUnit u[NU];
    #pragma unroll
    for (uint q = 0; q < NU; q++) u[q] = KvUnit{{0, 0, 0, 0}, {0, 0, 0, 0}, 0.f, 0.f};
    if (kc0 < kc_end) at_fetch<QT, TH, RS, LISTED>(u, KV, a, A, pb, g, kc0, min((uint) AT_NK, kc_end - kc0), tid);
    threadgroup_barrier(0);
    for (uint kc = kc0; kc < kc_end; kc += AT_NK) {
        const uint nk = min((uint) AT_NK, kc_end - kc);
        at_store<QT, TH, RS>(S, u, tid);
        threadgroup_barrier(0);
        // the next block's loads are in flight during this block's arithmetic
        if (kc + AT_NK < kc_end) at_fetch<QT, TH, RS, LISTED>(u, KV, a, A, pb, g, kc + AT_NK, min((uint) AT_NK, kc_end - kc - AT_NK), tid);
        // ---- 6 scores: 3 rows (one query position, 3 heads) x 2 keys
        float s[3][2];
        #pragma unroll
        for (int h = 0; h < 3; h++) { s[h][0] = 0.0f; s[h][1] = 0.0f; }
        #pragma unroll 4   // 16 unrolled copies spilled the accumulators to scratch (1176 B/lane)
        for (uint du = 0; du < AT_NU; du++) {
            const uint sw = du & 7;
            const int4 k0 = S.ks[du * AT_NK + (kp ^ sw)];
            const int4 k1 = S.ks[du * AT_NK + ((kp + AT_NG) ^ sw)];
            const int4 q0 = *(const int4 *) &S.qs[r0 + 0][du * 8];
            const int4 q1 = *(const int4 *) &S.qs[r0 + 1][du * 8];
            const int4 q2 = *(const int4 *) &S.qs[r0 + 2][du * 8];
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                const v2h ka = at_pair(k0, b), kb = at_pair(k1, b);
                s[0][0] = at_fdot2(at_pair(q0, b), ka, s[0][0]);
                s[0][1] = at_fdot2(at_pair(q0, b), kb, s[0][1]);
                s[1][0] = at_fdot2(at_pair(q1, b), ka, s[1][0]);
                s[1][1] = at_fdot2(at_pair(q1, b), kb, s[1][1]);
                s[2][0] = at_fdot2(at_pair(q2, b), ka, s[2][0]);
                s[2][1] = at_fdot2(at_pair(q2, b), kb, s[2][1]);
            }
        }
        // ---- the positions of this lane's two keys, and of the block's last key
        uint kpos[2], kmax;
        if constexpr (LISTED) {
            // the block's key indices span at most two list pages
            const uint b = kc >> 5, r = kc & 31u, nl = pb->nkeys >> 5;
            const uint pa = pb->sel[pb->sel_off + b], pb2 = pb->sel[pb->sel_off + min(b + 1, nl - 1)];
            #pragma unroll
            for (int c = 0; c < 2; c++) { const uint jj = r + kp + 16 * c; kpos[c] = (jj < 32 ? pa : pb2) * 32 + (jj & 31u); }
            const uint jl = r + nk - 1;
            kmax = (jl < 32 ? pa : pb2) * 32 + (jl & 31u);
        } else {
            kpos[0] = kc + kp; kpos[1] = kc + kp + 16;
            kmax = kc + nk - 1;
        }
        // ---- relative-position bias (clipped at dist < EXT), causal + window mask, sink. The bias is
        // needed only while the block is within EXT of the tile's first query: one decision per block.
        const bool near = (int) kmax > (int) pfirst - (int) EXT;
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            #pragma unroll
            for (int c = 0; c < 2; c++) {
                const bool ok = (kp + 16 * c < nk) && (rg < nq) && (kpos[c] <= qp) && (kpos[c] >= min_kpos) && (a.window == 0 || qp - kpos[c] < a.window);
                float acc = s[h][c];
                const uint dist = qp - kpos[c];
                if (near && ok && dist < EXT) {
                    const float * rp = relb + dist * NREL, * rs = S.rs[r0 + h];
                    #pragma unroll
                    for (int u_ = 0; u_ < 4; u_++) {
                        const v4f rv = *(const v4f *) (rs + 4 * u_), bv = *(const v4f *) (rp + 4 * u_);
                        acc += rv.x * bv.x; acc += rv.y * bv.y; acc += rv.z * bv.z; acc += rv.w * bv.w;
                    }
                }
                s[h][c] = ok ? acc - S.sk[r0 + h] : -INFINITY;
            }
        }
        // ---- online softmax: row max over the group, rescale of this lane's accumulators
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            float mx = fmaxf(s[h][0], s[h][1]);
            mx = fmaxf(mx, at_shfl_xor(mx, 1));
            mx = fmaxf(mx, at_shfl_xor(mx, 2));
            mx = fmaxf(mx, at_shfl_xor(mx, 4));
            mx = fmaxf(mx, at_shfl_xor(mx, 8));
            mx = fmaxf(m[h], mx);
            const float f = exp(m[h] - mx);
            l[h] *= f; m[h] = mx;
            #pragma unroll
            for (int d = 0; d < 8; d++) o[h][d] *= f;
        }
        // ---- probabilities of this lane's keys -> LDS for the value pass, row sums through the group
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            const float pa = exp(s[h][0] - m[h]), pb = exp(s[h][1] - m[h]);
            S.ss[r0 + h][kp] = pa;
            S.ss[r0 + h][kp + AT_NG] = pb;
            float t = pa + pb;
            t += at_shfl_xor(t, 1);
            t += at_shfl_xor(t, 2);
            t += at_shfl_xor(t, 4);
            t += at_shfl_xor(t, 8);
            l[h] += t;
        }
        threadgroup_barrier(0);
        // ---- value pass: 3 rows x 8 dims per lane, one ds_read_b128 and 24 FMA per key
        #pragma unroll 4
        for (int j = 0; j < AT_NK; j++) {
            const int4 vv = S.vs[j * AT_NU + kp];
            const v4f va = mk_v4f(*(const v4h *) &vv.x), vb = mk_v4f(*(const v4h *) &vv.z);
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                const float p = S.ss[r0 + h][j];
                o[h][0] += p * va.x; o[h][1] += p * va.y; o[h][2] += p * va.z; o[h][3] += p * va.w;
                o[h][4] += p * vb.x; o[h][5] += p * vb.y; o[h][6] += p * vb.z; o[h][7] += p * vb.w;
            }
        }
        threadgroup_barrier(0);
    }
    // Fold the ProtoMem background (unselected far mass): exact online-softmax identity, the same
    // as `stein_fold_token` on the decode paths; without it a sparse prefill stores KV with the
    // denominator missing the far bulk. `T_cut` from the selector bounds the prototypes below the
    // weakest selected page. The fused per-row fold evaluates them in the tile from each row's own
    // query, tau and sink.
    if constexpr (LISTED) {
        if (pb->pf != nullptr) {
            const ProtoFold pfv = *pb->pf;   // a register copy: the descriptor is not read through memory again
            at_proto_fold<QT, TH>(S, pfv, nq, tid, o, m, l);
        }
    }
    Rows<RS>::template finish<QT, TH>(S, A, a, g, t0, nq, pb, tid, o, m, l);
}

// one query tile with the stage the two page-set kinds share (a __shared__ object inside a
// LISTED-instantiated tile would be allocated once per instantiation). The page-set kind is the
// host's choice (a non-zero key count on the row descriptor), not a kernel test.
template <int QT, int TH, RowSrc RS>
__device__ __forceinline__ void k_attn_b_tile_dispatch(const uchar * PB, float * A, kv_t * KV, const AttnBArgs & a, uint g, uint t0, uint nq, uint pfirst, ushort tid, const PagedBRow * pb, uint min_kpos) {
    __shared__ AttnStageT<QT> S;
    if constexpr (RS != ROWS_DENSE) {
        if (pb && pb->nkeys) k_attn_b_tile_t<QT, TH, RS, true>(PB, A, KV, a, g, t0, nq, pfirst, tid, pb, min_kpos, S);
        else k_attn_b_tile_t<QT, TH, RS, false>(PB, A, KV, a, g, t0, nq, pfirst, tid, pb, min_kpos, S);
    } else {
        k_attn_b_tile_t<QT, TH, RS, false>(PB, A, KV, a, g, t0, nq, pfirst, tid, pb, min_kpos, S);
    }
}

// one block per (QT-token query tile, kv group): the launch geometry of the single-stream k_attn_b* kernels
template <int QT, int TH, RowSrc RS>
__device__ __forceinline__ void k_attn_b_tile_body(const uchar * PB, float * A, kv_t * KV, const AttnBArgs & a, v2u tgp, ushort tid, const PagedBRow * pb, uint min_kpos) {
    const uint g = tgp.y, t0 = tgp.x * QT;
    const uint nq = min((uint) QT, a.T - t0);
    k_attn_b_tile_dispatch<QT, TH, RS>(PB, A, KV, a, g, t0, nq, a.p0 + t0, tid, pb, min_kpos);
}

// 16-query-token dense prefill attention (256 threads = 8 waves, bit-identical to k_attn_b_paged16!)
extern "C" __global__ void __launch_bounds__(256, 1) k_attn_b_16(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    kv_t * KV = (kv_t *) __b3;
    const AttnBArgs & a = *(const AttnBArgs *) __b5;
    k_attn_b_tile_body<16, 256, ROWS_DENSE>(PB, A, KV, a, mk_v2u(blockIdx.x, blockIdx.y), (ushort) threadIdx.x, nullptr, 0);
}

__device__ __forceinline__ void k_attn_b_h(const uchar * PB, float * A, kv_t * KV, AttnBArgs & a, v2u tgp, ushort tid) {
    k_attn_b_tile_body<AQT, 128, ROWS_DENSE>(PB, A, KV, a, tgp, tid, nullptr, 0);
}

// ------------------------------------------------------------------------------------------------
// Decode attention: the same kernel as the generated k_attn (split-K per kv group, online softmax with
// the four-wave cross-wave reduction, the split combine + output gate fused into the last split), with
// all eight of the value pass's per-key loads in flight instead of the four `#pragma unroll 4` allows.
// Each iteration of the key loop is two dependent rounds of eight 16-byte DRAM reads, so the loop is
// latency-bound, not bandwidth-bound (10.2 MB per call at 2.5k context in 56 us = 180 GB/s with the
// card's 30 CUs holding 8.5 waves); the values loaded, the FMA order and the shuffle tree are
// unchanged, so the result is bit-identical.  The default (non-tier, non-prune) decode path dispatches
// this name; the tier and prune paths keep the generated k_attn.
__device__ __forceinline__ void k_attn_d_impl(const uchar * PB, float * A, kv_t * KV, float * CS, AttnArgs & a, atomic_uint * CTR, v2u tgp, ushort tid, ushort sg, ushort lane) {
    
    __shared__ v4f qs4[3][HD / 4];
    __shared__ float rs[3][NREL];
    __shared__ float kc[HD], vc[HD];
    __shared__ float red[4][8];
    const uint sp = tgp.x, g = tgp.y;
    const uint j0 = sp * a.kps, j1 = min(a.nkeys, j0 + a.kps);
    const bool owns = (j1 == a.nkeys) && a.noown == 0;
     const float * qclip = ( const float *) (PB + a.qclip_w);
    
    float q[3];
    for (int h = 0; h < 3; h++) { const uint H = g * 3 + h; q[h] = A[a.q_off + H * HD + tid] * qclip[H * HD + tid]; }
    float kx = 0, vx = 0;
    if (owns) {
        const uint c = g * HD + tid;
        const float scl = a.kdyn_off >= 0 ? (1.0f / 3.0f) : 0.4472135954999579f;
        for (int which = 0; which < 2; which++) {
            const uint ch = which * (NKV * HD) + c;
             const float * w = ( const float *) (PB + (which == 0 ? a.kconv_w : a.vconv_w)) + c * 4;
             float * hh = CS + a.cs_off + ch * 3;
            const float x = A[(which == 0 ? a.k_off : a.v_off) + c], h0 = hh[0], h1 = hh[1], h2 = hh[2];
            float acc = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x;
            const int dyn = which == 0 ? a.kdyn_off : a.vdyn_off;
            if (dyn >= 0) {  const float * t = A + dyn + g * 4; acc += t[0] * x + t[1] * h2 + t[2] * h1 + t[3] * h0; }
            hh[0] = h1; hh[1] = h2; hh[2] = x;
            if (which == 0) kx = (x + acc) * scl; else vx = (x + acc) * scl;
        }
    }
    float r = 0;
    if (tid < 48) {
        const uint h = tid / 16, i = tid % 16, H = g * 3 + h;
        r = A[a.r_off + H * NREL + i] * (( const float *) (PB + a.relclip_w))[H * NREL + i];
    }
    float rn = r * r;
    rn += simd_shuffle_xor(rn, 1); rn += simd_shuffle_xor(rn, 2); rn += simd_shuffle_xor(rn, 4); rn += simd_shuffle_xor(rn, 8);
    {
        const float s0 = simd_sum(q[0] * q[0]), s1 = simd_sum(q[1] * q[1]), s2 = simd_sum(q[2] * q[2]);
        const float s3 = simd_sum(kx * kx), s4 = simd_sum(vx * vx);
        const float s5 = simd_max(fabs(kx)), s6 = simd_max(fabs(vx));
        if (lane == 0) { red[sg][0] = s0; red[sg][1] = s1; red[sg][2] = s2; red[sg][3] = s3; red[sg][4] = s4; red[sg][5] = s5; red[sg][6] = s6; }
    }
    threadgroup_barrier(0);
    float tot[5];
    for (int i = 0; i < 5; i++) tot[i] = red[0][i] + red[1][i] + red[2][i] + red[3][i];
    
    for (int h = 0; h < 3; h++) {
        const float f = clamp(QK_CLIP / (sqrt(tot[h]) + 1e-6f), 0.0f, 1.0f) * a.tau * 0.08838834764831845f;
        (( float *) qs4[h])[tid] = q[h] * f;
    }
    if (tid < 48) rs[tid / 16][tid % 16] = r * clamp(REL_CLIP / (sqrt(rn) + 1e-6f), 0.0f, 1.0f) * a.tau;
    if (owns) {
        const float kf = clamp(QK_CLIP / (sqrt(tot[3]) + 1e-6f), 0.0f, 1.0f), vf = rsqrt(tot[4] / HD + 1e-6f);
        const float k = kx * kf, v = vx * vf;
        const uint idx = KVIDX(a.pos);
#ifdef KV8
        const uint ck = kv_code(max(max(red[0][5], red[1][5]), max(red[2][5], red[3][5])) * kf);
        const uint cv = kv_code(max(max(red[0][6], red[1][6]), max(red[2][6], red[3][6])) * vf);
        const float sk = kv_scale(ck), sv = kv_scale(cv);
        const float qk = kv_quant(k, sk, ck, tid), qv = kv_quant(v, sv, cv, tid);
        kc[tid] = qk * sk; vc[tid] = qv * sv;
        KV[a.k_base + KVROW(g, idx) + tid] = (kv_t) (int) qk;
        KV[a.v_base + KVROW(g, idx) + tid] = (kv_t) (int) qv;
#else
        kc[tid] = k; vc[tid] = v;
        KV[a.k_base + KVROW(g, idx) + tid] = h16(k);
        KV[a.v_base + KVROW(g, idx) + tid] = h16(v);
#endif
    }
    float sink[3];
    for (int h = 0; h < 3; h++) sink[h] = A[a.sink_off + g * 3 + h];
    threadgroup_barrier(0);
     const float * relb = ( const float *) (PB + a.relbias_w);
    
    const ushort kk = lane / 4, pp = lane % 4;
    float m[3] = {-INFINITY, -INFINITY, -INFINITY}, l[3] = {0, 0, 0};
    v4f o[3] = {0, 0, 0};
    v4f rl[3];
    for (int h = 0; h < 3; h++) rl[h] = *( const v4f *) (&rs[h][pp * 4]);
    for (uint jb = j0 + sg * 8; jb < j1; jb += 32) {
        const uint j = jb + kk;
        const bool valid = j < j1;
        const uint p = a.first_pos + min(j, j1 - 1);
        const uint idx = KVIDX(p);
        float acc[3] = {0, 0, 0};
        if (p == a.pos) {
            for (int c = 0; c < 8; c++) {
                const v4f kf = *( const v4f *) (&kc[pp * 32 + c * 4]);
                for (int h = 0; h < 3; h++) acc[h] += dot(qs4[h][pp * 8 + c], kf);
            }
        } else {
#ifdef KV8
             const kv_t * krow = KV + a.k_base + KVROW(g, idx);
             const p_c4 * kr = ( const p_c4 *) (krow + pp * 32);
            for (int c = 0; c < 8; c++) {
                const v4f kf = mk_v4f(mk_v4c(kr[c]));
                for (int h = 0; h < 3; h++) acc[h] += dot(qs4[h][pp * 8 + c], kf);
            }
            const float ks = kv_vscale(krow);
            for (int h = 0; h < 3; h++) acc[h] *= ks;
#else
             const v4h * kr = ( const v4h *) (KV + a.k_base + KVROW(g, idx) + pp * 32);
            for (int c = 0; c < 8; c++) {
                const v4f kf = mk_v4f(kr[c]);
                for (int h = 0; h < 3; h++) acc[h] += dot(qs4[h][pp * 8 + c], kf);
            }
#endif
        }
        const uint d = a.pos - p;
        if (d < EXT) {
            const v4f bb = *( const v4f *) (relb + d * NREL + pp * 4);
            for (int h = 0; h < 3; h++) acc[h] += dot(rl[h], bb);
        }
        if (a.lastbias != 0.0f && j == a.nkeys - 1) for (int h = 0; h < 3; h++) acc[h] += a.lastbias * 0.25f;
        float pr[3], sc_[3];
        for (int h = 0; h < 3; h++) {
            float t = acc[h];
            t += simd_shuffle_xor(t, 1); t += simd_shuffle_xor(t, 2);
            t = valid ? t - sink[h] : -INFINITY;
            const float mx = max(m[h], simd_max(t));
            sc_[h] = exp(m[h] - mx);
            pr[h] = exp(t - mx);
            l[h] = l[h] * sc_[h] + simd_sum(pr[h]) * 0.25f;
            m[h] = mx;
            o[h] *= sc_[h];
        }
#ifdef KV8
        
        { const float vsc = (p == a.pos) ? 1.0f : kv_vscale(KV + a.v_base + KVROW(g, idx)); for (int h = 0; h < 3; h++) pr[h] *= vsc; }
#endif
        
        // the eight value rows are loaded before the loop uses any of them: the loop carries a break
        // (a partial last key block), which stops the compiler from batching the eight 16-byte reads,
        // and that leaves the key loop two dependent DRAM rounds per iteration. Values and FMA order
        // are unchanged; the current token's row still comes from vc exactly as before.
        v4f vv[8];
        #pragma unroll
        for (int q = 0; q < 8; q++) {
            const uint jq = min(jb + (uint) q, j1 - 1);
            const uint iq = KVIDX(a.first_pos + jq);
#ifdef KV8
            vv[q] = mk_v4f(mk_v4c(*( const p_c4 *) (KV + a.v_base + KVROW(g, iq) + lane * 4)));
#else
            vv[q] = mk_v4f(*( const v4h *) (KV + a.v_base + KVROW(g, iq) + lane * 4));
#endif
        }
        for (ushort q = 0; q < 8; q++) {
            const uint jq = jb + q;
            if (jq >= j1) break;
            const uint pq = a.first_pos + jq;
            const v4f v = (pq == a.pos) ? *( const v4f *) (&vc[lane * 4]) : vv[q];
            for (int h = 0; h < 3; h++) o[h] += simd_shuffle(pr[h], q * 4) * v;
        }
    }
    
    __shared__ float ms_[4][3], ls_[4][3];
    __shared__ v4f os_[4][3][32];
    if (lane == 0) for (int h = 0; h < 3; h++) { ms_[sg][h] = m[h]; ls_[sg][h] = l[h]; }
    for (int h = 0; h < 3; h++) os_[sg][h][lane] = o[h];
    threadgroup_barrier(0);
    for (int h = 0; h < 3; h++) {
        float M = -INFINITY;
        for (int s2 = 0; s2 < 4; s2++) M = max(M, ms_[s2][h]);
        float L = 0, O = 0;
        for (int s2 = 0; s2 < 4; s2++) {
            const float w = ms_[s2][h] == -INFINITY ? 0.0f : exp(ms_[s2][h] - M);
            L += w * ls_[s2][h];
            O += w * (( const float *) os_[s2][h])[tid];
        }
         float * P = A + a.part_off + ((g * 3 + h) * a.nsplit + a.sp0 + sp) * (HD + 2);
        if (tid == 0) { P[0] = M; P[1] = L; }
        P[2 + tid] = O;
    }
    
    __shared__ uint flag;
    if (a.pad == 0 && last_tg(CTR + a.ctr + g, a.nsplit, tid, &flag)) {
        for (int h = 0; h < 3; h++) {
            const uint H = g * 3 + h;
             const float * P = A + a.part_off + H * a.nsplit * (HD + 2);
            float M = 0.0f;
            for (uint s2 = 0; s2 < a.nsplit; s2++) M = max(M, P[s2 * (HD + 2)]);
            float L = exp(-M), O = 0;
            for (uint s2 = 0; s2 < a.nsplit; s2++) {
                const float w = exp(P[s2 * (HD + 2)] - M);
                L += w * P[s2 * (HD + 2) + 1];
                O += w * P[s2 * (HD + 2) + 2 + tid];
            }
            const uint i = H * HD + tid;
            A[a.out_off + i] = O / L * sigm(A[a.gate_off + i]);
        }
    }
}

extern "C" __global__ void k_attn_d(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7) {
    const uchar * PB = (const uchar *)__b1;
    float * A = (float *)__b2;
    kv_t * KV = (kv_t *)__b3;
    float * CS = (float *)__b4;
    AttnArgs & a = *(AttnArgs *)__b5;
    atomic_uint * CTR = (atomic_uint *)__b7;
    k_attn_d_impl(PB, A, KV, CS, a, CTR, mk_v2u(blockIdx.x, blockIdx.y), (ushort)threadIdx.x, (ushort)(threadIdx.x >> 5), (ushort)(threadIdx.x & 31));
}
