//! Inkling 2 Mini decode engine: weight binding, GPU memory layout and the per-token dispatch schedule.

use crate::gguf::*;
use crate::metal::*;

use std::cell::{Cell, RefCell};
use std::os::unix::fs::FileExt;

pub const E: usize = 2304;
pub const NH: usize = 24;
pub const NKV: usize = 8;
pub const HD: usize = 128;
pub const NREL: usize = 16;
pub const EXT: usize = 1024;
pub const NEXP: usize = 128;
pub const TOPK: usize = 8;
pub const FF: usize = 1152;
pub const NCH: usize = 2 * NKV * HD + 2 * E; // conv-state channels per slot
pub const N_PHYS: usize = 24;
pub const LOOP_START: usize = 6;
pub const LOOP_END: usize = 18;
pub const N_PASS: usize = 3;
pub const N_SLOT: usize = N_PHYS + (N_PASS - 1) * (LOOP_END - LOOP_START);
pub const BLOCK: usize = 6;
pub const KPS_CHUNK: usize = 32;
/// default `--loop-cd` contrast weight (useful range 0.25-0.5, see docs/loop-cd.md; 0.0 disables it)
pub const DEFAULT_LOOP_CD: f32 = 0.35;

/// Tile list a gate+up consumer reads: k_moe_gemm_q10 takes 64 assignments of one expert per tile, the
/// 32-wide consumers take the routing's own tiles. Upper bound over `t * TOPK` assignments, split over NEXP
/// experts (every expert may contribute a partial tile).
pub fn gu_tiles(name: &str, t: usize) -> usize {
    let tile = if name == "k_moe_gemm_q10" { 64 } else { 32 };
    (t * TOPK).div_ceil(tile) + NEXP
}

/// Batch size at which the 64-assignment consumer starts winning: below it most experts still fit one
/// 32-assignment tile, and q9's smaller block wins; above it q10 stages each expert's 128 weight rows once
/// for two tiles' worth of assignments. Measured on the IQ4_XS file: q9 wins at 256, q10 at 384 and up.
pub const GU_WIDE_MIN: usize = 384;
pub fn gu_kernel(t: usize) -> &'static str {
    if t >= GU_WIDE_MIN { "k_moe_gemm_q10" } else { "k_moe_gemm_q9" }
}

/// Grid, tile-list bound and block size of the gate+up expert consumer `name` over `t` tokens.
pub fn gu_geom(name: &str, t: usize) -> (usize, usize, usize) {
    (FF / 64, gu_tiles(name, t), if name == "k_moe_gemm_q10" { 256 } else { 128 })
}

/// Decode-kernel geometry switch. The hand-written decode kernels (`src/hip_dec.hip`) come in two
/// configurations that differ only in how rows are distributed over lanes:
///
///   default      k_mv 2 rows/wave for the short per-layer segments (8 for lm_head), k_moe_down 4
///                rows/wave -- the fastest shape, ~10% more decode throughput;
///   INK_STRICT_PARITY=1  k_mv 8 rows/wave everywhere, k_moe_down 8 rows/wave -- reproduces the
///                committed geometry bit for bit, so the 24-token greedy gate keeps its teeth.
///
/// Both compute the same sums; only the fp32 reassociation differs (~1e-7 on a logit), which is
/// enough to move a greedy token after ~15 steps. Standard sampling is unaffected in kind.
///
static STRICT_PARITY: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

pub fn strict_parity() -> bool {
    match STRICT_PARITY.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let v = std::env::var("INK_STRICT_PARITY").is_ok();
            STRICT_PARITY.store(if v { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
            v
        }
    }
}

/// Runtime toggle for `strict_parity()` (used by 1-load `inkling gate` to check both default and strict
/// modes without loading the 14 GiB checkpoint twice).
pub fn set_strict_parity(v: bool) {
    STRICT_PARITY.store(if v { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}
/// `INK_FUSE_MIX=1`: run the layer's FFN mix on block 0 of the matvec that consumes it instead of a `k_mix`
/// dispatch of its own (hip_dec.hip's `k_mv_mix`). One launch fewer per layer execution, but the mix and the
/// matvec stay serialised, so it measures neutral; opt-in because the spin can wedge a card on a bug.
pub fn fuse_mix() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("INK_FUSE_MIX").is_ok())
}
/// keys in front of the prefill K/V scratch that the 64-key attention chunks may read (always masked)
const KGUARD: usize = 64;
/// process-wide default for `Engine::load`: keep only part of the K/V cache in memory while generating and
/// stream the older part from a temporary file on every token (`--kv-disk`; fp16, --kv8 or --kv4 records)
pub static KV_DISK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// hybrid WHT-KV4 (8 full-attention slots) + KV8 (40 SWA slots), implies paged mode (`--kv4` / `INK_KV4_FULL=1`)
pub static KV4: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// paged sparse full-attention top-K candidate pages (`--sparse-topk K` / `INK_SPARSE_TOPK=K`, 0 = off)
pub static SPARSE_TOPK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// always-kept trailing recent full-attention pages for sparse decode (`--sparse-recent R` / `INK_SPARSE_RECENT=R`)
pub static SPARSE_RECENT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(crate::sparse::DEFAULT_RECENT_PAGES);
/// one position of one slot in the K/V file is K then V, 8 groups of HD values; its bytes are
/// `REC_ELEMS * kvb` (2 per value in fp16, 1 with --kv8)
const REC_ELEMS: usize = 2 * NKV * HD;
/// disk-tier (`--kv-disk`) tuning: the smallest context that gets tiered, bytes per file read, reads in flight
const TIER_MIN: usize = 512;
const TIER_PIECE: usize = 4 << 20;
const TIER_THREADS: usize = 4;
/// slack added on a K/V cache growth: `need + need/HEADROOM_DIV` positions
const HEADROOM_DIV: usize = 16;
/// keys per decode-attention split, as a multiple of KPS_CHUNK
const SPLITS: usize = 8;

/// The disk tier of the K/V cache (`--kv-disk`). While generating, the two cache buffers are rings holding only the newest
/// positions ("hot"); every older position a layer still attends to is in `file` and is read into `stg` for each token.
struct Tier {
    file: std::fs::File,
    on: Cell<bool>,
    /// per kind [sliding-window, full]: oldest position the hot ring holds / positions below this are in the file
    lo: [Cell<usize>; 2], cold: [Cell<usize>; 2],
    /// positions below this were written to the file earlier in this session (cached K/V never change, so a later tiering
    /// after a prefill only writes what is new)
    filed: [Cell<usize>; 2],
    /// position at which the sizes are reviewed again (needs an idle GPU)
    next: Cell<usize>,
    /// smallest context that is tiered
    min_n: usize,
    /// staging for the file reads, in two halves: the GPU works on one while the next reads land in the other
    stg: RefCell<Buf>, half: Cell<usize>, pending: RefCell<[Option<CmdBuf>; 2]>,
    /// this step's file reads in execution order, and the round (staging half fill) that is loaded
    plan: RefCell<Vec<Chunk>>, execs: RefCell<Vec<ExecPlan>>, loaded: Cell<usize>,
    pub read_bytes: Cell<u64>, pub read_time: Cell<std::time::Duration>, unaligned: Cell<bool>,
}
#[derive(Clone, Copy)]
struct Chunk { exec: usize, kind: usize, i: usize, c0: usize, c1: usize, round: usize, off: usize, sp0: usize, ns: usize, kps: usize }
/// how one layer execution's keys are divided: file chunks cover the splits before `b`, the hot ring the `ns` splits from `sp0`
#[derive(Clone, Copy)]
struct ExecPlan { b: usize, kps: usize, nsplit: usize, sp0: usize, ns: usize }

/// The disk tier of the *paged* cache (`--kv-disk` with `INK_PAGED_KV=1`, docs/paged-kv.md). The whole
/// evictable set is the full-attention pages: the resident pool keeps the newest `hold` of them, the
/// rest are page blocks in `file`. A step reads its cold keys through `stg`, a two-half staging pool of
/// one slot's page blocks that `tabs[parity]` maps the cold logical pages into; `k_attn_paged_d` runs
/// over it unchanged, so the arithmetic of a step is the resident one (`src/pgdisk.rs` has the policy).
struct PgDiskState {
    file: std::fs::File,
    /// full-attention pages of the configured context: the file's page stride
    n_pages_max: usize,
    /// resident pages the pool keeps (the rest of the context is in the file)
    hold: usize,
    /// bytes of one page of one slot (128 KiB fp16, 64 KiB with --kv8)
    page_bytes: usize,
    /// full-attention slots (a page covers every one of them)
    n_slots: usize,
    /// pages one staging half holds
    per_half: usize,
    /// oldest resident page: everything below it is in the file
    res_page: Cell<usize>,
    on: Cell<bool>,
    /// staging pool: two halves of `per_half` pages of a single slot, host-pinned so the file reads
    /// land in it and the GPU reads it over PCIe
    stg: RefCell<Buf>,
    /// staging page tables, one per step parity: a cold logical page's entry is the staging pid
    tabs: [Buf; 2],
    /// the staging half the current command buffer has staged
    cur: Cell<Option<usize>>,
    /// the command buffer that last read each staging half; it must finish before the half is refilled
    pending: RefCell<[Option<CmdBuf>; 2]>,
    /// this step's cold rounds and (cold boundary, keys per split); the same for every full slot
    rounds: RefCell<Vec<crate::pgdisk::Round>>,
    boundary: Cell<(usize, usize)>,
    read_bytes: Cell<u64>,
    read_time: Cell<std::time::Duration>,
}

/// the encoder a decode step is being written to; with the disk tier a step spans several command buffers
pub struct Cx { e: Enc, cb: Option<CmdBuf> }

/// Phase 3b batched decode arena: `ntok` slices of the single-token decode arena (identical internal
/// layout, so `Arena::vec`/`ar.*` offsets are reused as they are), then the step's routing tile list.
struct BatchDec {
    buf: Buf,
    /// floats per stream slice
    stride: usize,
    ntok: usize,
    /// sorted (token, slot) assignments of this step, the expert tile list and its length
    as_off: u32, tiles_off: u32, ntiles_off: u32,
    /// pre-quantized Q8_0 activation scratch (float offsets inside `buf`): 3 slots × MVB_MAX_NT × XQ_MAX bytes
    xq_off: u32, xd_off: u32,
    /// expert-grouped verify down-projection partials `[MVB_MAX_NT][TOPK][E]` floats (summed in `k_verify_postconv`)
    dn_part_off: u32,
}

/// process-wide default for `Engine::load`: the opt-in 8-bit K/V cache (`--kv8`)
pub static KV8: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// initial capacity (positions) of the K/V buffers; they grow with the context
const KV_CAP0: usize = 64;
/// MoE tile classes of the fp16 prefill path: (kernel, max tokens per tile, threads per threadgroup)
pub const NTC: usize = 2;
const MOE_CLS: [(&str, usize, usize); NTC] = [("k_moe_sg8", 128, 256), ("k_moe_sg4", 64, 128)];
pub const MAX_SPLIT: usize = 256;

/// kernel classes, for skip-mask profiling
pub const CLS_NAMES: &[&str] = &["embed", "mix_attn", "qkv", "attn", "combine", "wo", "mix_ffn", "router", "moe_gu", "moe_down",
                                 "ctrl_down", "ctrl_apply", "out_mix", "lm_head", "argmax",
                                 "kvprep", "wo_post", "gather", "moe_comb", "ffn_post", "ctrl_norm", "topk_route",
                                 "loop_cd"];
pub(crate) const C_KVPREP: u32 = 15; pub(crate) const C_WOPOST: u32 = 16; pub(crate) const C_GATHER: u32 = 17; pub(crate) const C_COMB2: u32 = 18; pub(crate) const C_FFNPOST: u32 = 19;
pub(crate) const C_CTRLN: u32 = 20; pub(crate) const C_TOPK: u32 = 21; pub(crate) const C_LOOPCD: u32 = 22;
pub(crate) const C_EMBED: u32 = 0; pub(crate) const C_MIXA: u32 = 1; pub(crate) const C_QKV: u32 = 2; pub(crate) const C_ATTN: u32 = 3; pub(crate) const C_COMB: u32 = 4; pub(crate) const C_WO: u32 = 5;
pub(crate) const C_MIXF: u32 = 6; pub(crate) const C_ROUTER: u32 = 7; pub(crate) const C_GU: u32 = 8; pub(crate) const C_DOWN: u32 = 9; pub(crate) const C_CTRLD: u32 = 10; pub(crate) const C_CTRLA: u32 = 11;
pub(crate) const C_OMIX: u32 = 12; pub(crate) const C_LMHEAD: u32 = 13; pub(crate) const C_ARGMAX: u32 = 14;

pub const KERNELS: &[&str] = &[
    "k_embed", "k_mix", "k_mv", "k_ctrl_down", "k_ctrl_apply", "k_ctrl_apply_f16", "k_attn", "k_attn_combine",
    "k_moe_gu", "k_moe_down", "k_argmax1", "k_argmax2",
    "k_topk", "k_norm",
    "k_gemm", "k_moe_gemm", "k_gemm_p", "k_moe_gemm_p", "k_moe_gemm_q8", "k_gemm_t", "k_moe_gemm_t", "k_topk_b", "k_moe_route", "k_moe_comb_b", "k_postconv_b", "k_state_upd", "k_kvprep_b", "k_attn_b", "k_attn_bt", "k_ctrl_apply_b", "k_tohalf", "k_gemm_sg8", "k_gemm_sg4", "k_moe_sg8", "k_moe_sg4", "k_ctrl_gf", "k_ctrl_gf4", "k_moe_route3", "k_moe_comb_h", "k_attn_h", "k_kvcopy", "k_mix_b_1_1", "k_mix_b_2_1", "k_mix_b_3_1", "k_mix_b_4_1", "k_mix_b_5_1", "k_mix_b_6_1", "k_mix_b_1_3", "k_mix_b_2_3", "k_mix_b_3_3", "k_mix_b_4_3", "k_mix_b_5_3", "k_mix_b_6_3", "k_mix_b_1_4", "k_mix_b_2_4", "k_mix_b_3_4", "k_mix_b_4_4", "k_mix_b_5_4", "k_mix_b_6_4", "k_mix_b_id",
    "k_touch", "k_moe_gemm_q9", "k_moe_gemm_q10", "k_moe_down_q10",
    "k_moe_route4", "k_moe_dir_gu1", "k_moe_dir_gu2", "k_moe_dir_dn1", "k_moe_dir_dn2",
    "k_wo_post_sg8", "k_wo_post_sg4", "k_moe_comb_post_b",
    "k_attn_paged_b", "k_attn_combine_b", "k_kvprep_dec_b", "k_attn_prefix_h", "k_attn_suffix_paged_b",
    "k_lmhead_argmax_sg8", "k_lmhead_argmax_sg4", "k_argmax_batch",
    "k_lmhead_slice_sg8", "k_lmhead_slice_sg4", "k_topk_merge", "k_sample_topk",
    "k_copy_prefix_kv", "k_copy_kv_to_paged", "k_broadcast_cs", "k_zero_cs_slots",
    "k_packed_postconv_b", "k_packed_state_upd", "k_packed_kvprep_b", "k_packed_attn_h", "k_out_mix_gather",
    "k_plora_merge_pb", "k_plora_lin_a", "k_plora_lin_b", "k_postconv_dec",
    "k_plora_moe_a_dec", "k_moe_gu_lora", "k_moe_down_lora", "k_loopcd", "k_loopcd_cs", "k_loopcd_row", "k_loopcd_kv", "k_mv_loopcd", "k_mv_loopcd_b",
    "k_plora_moe_a13_pf", "k_moe_sg8_lora", "k_moe_sg4_lora", "k_plora_moe_a2_pf", "k_plora_moe_b2_pf",
    "k_moe_route6", "k_moe_dir_gu_dyn4", "k_moe_dir_gu_dyn8", "k_moe_dir_dn_dyn4", "k_moe_dir_dn_dyn8",
    "k_moe_sg2", "k_moe_sg1",
    "k_wo_post_sg8_hcs", "k_wo_post_sg4_hcs", "k_moe_comb_post_hcs", "k_zero_cs_hcs", "k_broadcast_cs_hcs",
    "k_wo_mv_hcs", "k_moe_down_hcs",
    "k_attn_paged_b_hcs", "k_postconv_hcs_chunk", "k_state_upd_hcs",
    "k_kvprep_wht_write", "k_fp16_to_wht_compress", "k_page_summarize_kv",
    "k_score_pages_quest", "k_attn_sparse_wht_b", "k_attn_wht_chunk",
    "k_compute_k_dc_mean", "k_page_summarize_wht2", "k_score_pages_wht2", "k_score_chunk_pages_wht2",
    "k_swa_compress_outer", "k_swa_load_from_engine", "k_attn_swa_tiered_b",
    "k_swa_prep_chunk", "k_attn_swa_tiered_chunk", "k_swa_commit_chunk",
    "k_attn_master_diff_b", "k_kv_diff_extract", "k_kvcomm_apply_offset",
    "k_attn_paged_d", "k_kvprep_paged_b", "k_attn_b_paged", "k_attn_b_paged16", "k_page_ingest", "k_kvcopy_paged", "k_page_copy", "k_pt_set", "k_page_reloc_rows",
    "k_mv_b", "k_mv_quant_b", "k_mv_q8_b", "k_mv_q8_b8", "k_mv_f16_b", "k_mv_f16_b8",
    "k_mv_loopcd_q8_b", "k_mv_loopcd_q8_b8", "k_ctrl_apply_f16_b",
    "k_moe_gu_b", "k_moe_gu_b8", "k_moe_gu_verify_b", "k_moe_gu_verify_b8",
    "k_moe_quant_act_b", "k_moe_down_b", "k_moe_down_verify_b", "k_moe_down_verify_b8",
    "k_moe_tiles_dec_b", "k_attn_paged_b",
    "k_kvprep_kv4_b", "k_attn_b_kv4", "k_attn_b_kv4_16", "k_attn_paged_kv4_d", "k_attn_paged_kv4_sparse_d", "k_attn_combine_kv4",
    "k_packed_kvprep_kv4_b", "k_attn_b_kv4_packed", "k_attn_b_packed16", "k_attn_b_kv4_packed16",
    "k_attn_paged_sparse_d", "k_summarize_full_pages", "k_kv4_page_copy", "k_kv4_reloc_rows", "k_loopcd_kv4_paged",
    "k_verify_kvprep", "k_verify_postconv", "k_spec_cs_restore", "k_copy_f32", "k_add_bias_f32", "k_attn_paged_kv4_b",
    "k_dspark_copy_taps", "k_dspark_ctx_mix", "k_dspark_build_inp", "k_dspark_rmsnorm",
    "k_dspark_quant_i8", "k_dspark_mm", "k_dspark_qk_rope_kv", "k_dspark_attn",
    "k_dspark_swiglu", "k_dspark_joint_rnn", "k_dspark_markov_logits",
    "k_dspark_argmax1", "k_dspark_argmax2",
    "k_embed_override",
];

// ----------------------------------------------------------------------------- kernel arg structs (mirror kernels.metal)
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct EmbedArgs { pub emb_lo: u32, pub emb_hi: u32, pub row_bytes: u32, pub norm_off: u32, pub out0: u32, pub out1: u32, pub tok_index: u32, pub ty: u32, pub eps: f32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct MixJob { pub n_s: u32, pub n_q: u32, pub s_off: [u32; 6], pub q_off: i32, pub out_off: [u32; 4], pub norm_off: [i32; 4], pub eps: f32, pub tstride: u32, pub ncopy: [[i32; 3]; 4], pub ntok: u32,
                 pub hcopy: [[i32; 3]; 4], pub hout: [i32; 4], pub hstride: u32, pub nof32: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct Seg {
    pub w_lo: u32, pub w_hi: u32, pub row_bytes: u32, pub wtype: u32,
    pub nrows: u32, pub k: u32, pub tg_start: u32, pub in_off: u32,
    pub in2_off: i32, pub norm_off: i32, pub ss_off: i32, pub ss_n: i32,
    pub out_off: u32, pub epi: u32, pub res_off: i32, pub cs_off: u32,
    pub convw_off: u32, pub pad: [u32; 3],
}
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct MvArgs { pub nseg: u32, pub eps: f32, pub post: u32, pub ctr: u32, pub bias_off: u32, pub sel_off: u32, pub wscale: f32, pub pad: u32, pub seg: [Seg; 12] }

#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct CtrlJob { pub u_off: u32, pub m_off: u32, pub d_off: u32, pub out_off: u32, pub gain_off: u32, pub forget_off: u32, pub res_out: u32, pub ss_off: u32, pub norm_w: i32, pub ctr: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct CtrlArgs { pub n_c: u32, pub tstride: u32, pub pad: [u32; 2], pub job: [CtrlJob; 4] }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct AttnArgs {
    pos: u32, nkeys: u32, first_pos: u32, ring: u32, cap: u32, k_base: u32, v_base: u32, cs_off: u32,
    q_off: u32, k_off: u32, v_off: u32, r_off: u32, sink_off: u32, kdyn_off: i32, vdyn_off: i32, part_off: u32,
    kconv_w: u32, vconv_w: u32, qclip_w: u32, relclip_w: u32, relbias_w: u32, tau: f32, kps: u32, nsplit: u32,
    ctr: u32, gate_off: u32, out_off: u32, pad: u32,
    sp0: u32, noown: u32, gstr: u32, istr: u32, idx0: u32, lastbias: f32,
}

/// paged decode attention (`k_attn_paged_d`): the dense argument block plus the pool geometry. The
/// page table itself is a bound buffer (slot 8), not an inline pointer.
#[repr(C)] #[derive(Clone, Copy, Default)]
struct PagedAttnArgs { a: AttnArgs, n_pages: u32, slot: u32, pt_wrap: u32, pad: u32 }
/// paged prefill K/V prep (`k_kvprep_paged_b`): KvPrepArgs + pool geometry (slot 8 = page table; flags bit 0 = skip_kv_write)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct PagedPrepArgs { a: KvPrepArgs, n_pages: u32, slot: u32, pt_wrap: u32, flags: u32 }
/// paged prefill attention (`k_attn_b_paged`): AttnBArgs + pool geometry (slot 8 = page table; min_kpos = key floor)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct PagedBAttnArgs { a: AttnBArgs, n_pages: u32, slot: u32, pt_wrap: u32, min_kpos: u32 }
/// dense <-> paged row copy (`k_page_ingest`; `dir` 0 dense->paged, 1 paged->dense) over slots
/// `slot0 .. slot0 + n_slots` of the kind
#[repr(C)] #[derive(Clone, Copy, Default)]
struct PageIoArgs { n: u32, pos0: u32, cap: u32, ring: u32, n_pages: u32, pt_wrap: u32, dir: u32, slot0: u32, n_slots: u32 }
/// one position, one slot, both K and V (`k_kvcopy_paged`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct PagedRowArgs { pos: u32, cap: u32, ring: u32, n_pages: u32, pt_wrap: u32, slot: u32, dir: u32, pad: u32 }
/// page -> page across every slot of the kind (`k_page_copy`: COW / prefix pinning)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct PageCopyArgs { n_pages: u32, src: u32, dst: u32, pad: u32 }
/// one page-table entry (`k_pt_set`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct PtSetArgs { idx: u32, pid: u32, pad: [u32; 2] }
/// raw K/V row relocation across pages (`k_page_reloc_rows`: SCR / NoPE unaligned spans)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct PageRelocArgs { n: u32, src_pos0: u32, dst_pos0: u32, n_pages: u32, src_wrap: u32, dst_wrap: u32, n_slots: u32, pad: u32 }
/// deferred split-K combine for WHT-KV4 (`k_attn_combine_kv4`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct CombineKv4Args { c: CombineArgs, slot: u32, pad0: u32, pad1: u32, pad2: u32 }
/// sparse paged decode attention over a sorted list of logical pages (`k_attn_paged[_kv4]_sparse_d`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct SparseAttnArgs { pa: PagedAttnArgs, n_sel: u32, pps: u32, sel_off: u32, pad0: u32 }
/// Quest per-page summary builder (`k_summarize_full_pages`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct QuestSumArgs { n_pages: u32, max_pages: u32, slot: u32, pt_wrap: u32, page0: u32, n_todo: u32, n_pos: u32, is_kv4: u32 }
/// Quest candidate page scorer (`k_score_pages_quest`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct QuestScoreArgs { slot: u32, max_pages: u32, cand_start: u32, n_cand: u32, q_off: u32, qclip_w: u32, is_kv4: u32, pad: u32, tau: f32, pad1: [u32; 3] }
/// Speculative verify sequential K/V prep (`k_verify_kvprep`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct VerifyKvPrepArgs {
    ntok: u32, tstride: u32, pos0: u32, n_pages: u32, slot: u32, pt_wrap: u32,
    k_off: u32, v_off: u32, kconv_w: u32, vconv_w: u32, cs_off: u32,
    kdyn_off: i32, vdyn_off: i32,
    is_kv4: u32, save_hist: u32, hist_slot: u32, pad: u32,
}
/// Speculative verify sequential post-conv (`k_verify_postconv`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct VerifyPostConvArgs {
    ntok: u32, tstride: u32, in_off: u32, out_off: u32, convw_off: u32, cs_off: u32,
    res_off: i32,
    save_hist: u32, hist_slot: u32, hist_ch_off: u32, pad0: u32, pad1: u32,
}
/// Speculative 48-slot conv-state rollback (`k_spec_cs_restore`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct SpecCsRestoreArgs { cs_base: u32, acc: u32, n_total: u32, pad: u32 }
/// Generic D2D float slice copy (`k_copy_f32`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct CopyF32Args { src_off: u32, dst_off: u32, n: u32, pad: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct ThinkUpdArgs { ntok: u32, tok_open: u32, n_close: u32, pad: u32, tok_idx: [u32; 16], seq_id: [u32; 16], close_toks: [u32; 12] }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct AddBiasArgs { out_off: u32, bias_off: u32, tstride: u32, ntok: u32, dim: u32, mask_lo: u32, mask_hi: u32, mode_off: u32 }

/// Lazy GPU scratch buffers for lossless speculative verification & rollback (`Engine::verify_batch_on`).
struct SpecScratch {
    /// Pre-verify snapshot of all 48 slots' 3-tap conv state (`N_SLOT * NCH * 3` floats = 3.66 MiB)
    cs_pre: Buf,
    /// Per-slot raw pre-conv inputs `(k, v, wo, moe)` for up to 8 verify tokens (`48 * 8 * NCH` floats = 10.2 MiB)
    hist: Buf,
    /// Lazy Prelude+Loop-0 CS snapshots (`[8][18 * NCH * 3]` floats = 11.0 MiB) for `--spec-loop` rollback
    cs_l0: Option<Buf>,
}

/// Always-resident Quest page summaries & selection scratch for paged sparse full-attention.
struct SparseState {
    cfg: crate::sparse::SparseCfg,
    max_pages: usize,
    n_slots: usize,
    /// `[n_slots][max_pages][NKV]` of `PageQuestSum` (264 B each), always resident in VRAM
    sum_buf: Buf,
    /// host-pinned `[max_pages * NKV]` f32 scores written by `k_score_pages_quest`
    scores_buf: Buf,
    /// host-pinned `[max_pages]` u32 selected logical page indices read by `k_attn_paged*_sparse_d`
    sel_buf: Buf,
    /// complete logical pages `[0 .. summarized_to)` whose summaries are already built
    summarized_to: Cell<usize>,
    /// telemetry for paged disk-tier (`--kv-disk`) interaction: cold pages read vs skipped
    disk_pages_read: Cell<u64>,
    disk_pages_skipped: Cell<u64>,
}

/// Options for `Engine::encode_prefill_ex` (SWA bounded replay & SCR repair).
/// The default (`skip_full_kv_write = false, swa_min_kpos = 0`) is bit-identical to normal prefill.
#[derive(Clone, Copy, Default, Debug)]
pub struct PrefillOpts {
    /// Do not overwrite full-attention K/V rows (preserves exact pasted/relocated full-slot pages).
    pub skip_full_kv_write: bool,
    /// Do not overwrite sliding-window K/V rows (preserves intact SWA tail pages during seam passes).
    pub skip_swa_kv_write: bool,
    /// Clamp SWA prefill attention keys to `>= swa_min_kpos` (prevents reading unpopulated pages before `r0`).
    pub swa_min_kpos: usize,
}

// ---- batched decode arg structs (docs/multi-stream.md phase 3b; src/hip_dec.hip, src/hip_paged.hip)
/// sequences per batched dispatch: `MVB_NT` in src/hip_dec.hip
pub const MVB_NT: usize = 4;
/// max tokens per verify dispatch: `MVB_MAX_NT` in src/hip_dec.hip
pub const MVB_MAX_NT: usize = 8;
/// conv-state floats per stream: `cs_off(seq, 0)` of stream `seq + 1` minus stream `seq`
pub const CS_SEQ: usize = N_SLOT * NCH * 3;
/// segmented matvec over every stream (`k_mv_b`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct MvBArgs { a: MvArgs, ntok: u32, tstride: u32, cs_stride: u32, pad: u32 }
/// pre-quantize unique Q8_0 input slices for `k_mv_q8_b` / `k_mv_loopcd_q8_b`
#[repr(C)] #[derive(Clone, Copy, Default)]
struct MvQuantBArgs {
    nslot: u32, ntok: u32, tstride: u32, xq_off: u32,
    xd_off: u32, pad0: u32, pad1: u32, pad2: u32,
    in_off: [u32; 4],
    k: [u32; 4],
}
/// zero-LDS batched Q8_0 segmented matvec (`k_mv_q8_b`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct MvQ8BArgs { b: MvBArgs, xq_off: u32, xd_off: u32, pad0: u32, pad1: u32 }
/// expert gate+up / down over every stream (`k_moe_gu_b`, `k_moe_down_b`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct MoeBArgs { a: MoeArgs, ntok: u32, tstride: u32, cs_stride: u32, as_off: u32, tiles_off: u32, ntiles_off: u32, pad: u32 }
/// routing tile list of one batched step (`k_moe_tiles_dec_b`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct TileArgs { ntok: u32, tstride: u32, sel_off: u32, as_off: u32, tiles_off: u32, ntiles_off: u32, pad: [u32; 2] }
/// pre-quantize MoE SiTU activations once per verify layer (`k_moe_quant_act_b`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct MoeQuantActArgs { ntok: u32, tstride: u32, act_off: u32, xq_off: u32, xd_off: u32, pad: [u32; 3] }
/// one stream of a batched decode attention dispatch (`k_attn_paged_b`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct AttnTok { pos: u32, nkeys: u32, first_pos: u32, kps: u32, nsplit: u32, sp0: u32, tau: f32, par: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct PagedAttnBArgs { pa: PagedAttnArgs, ntok: u32, tstride: u32, cs_stride: u32, pt_base: u32, pt_stride: u32, tok: [AttnTok; 8] }

/// multimodal vision embedding override (`k_embed_override` in `src/hip_serve.hip`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct EmbedOvrArgs { out_off: u32, n_ovr: u32, dim: u32, pad: u32 }

/// Phase 3c serving arg structs (src/hip_serve.hip)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct PackedKvPrepArgs {
    a: KvPrepArgs,
    n_pages: u32, slot: u32, pt_wrap: u32, cs_stride: u32,
    pt_base: u32, pt_stride: u32,
    tok_seg_off: u32, seg_seq_off: u32, seg_t0_off: u32, seg_p0_off: u32,
    pad0: u32, pad1: u32,
}
#[repr(C)] #[derive(Clone, Copy, Default)]
struct PackedPostConvArgs {
    a: ConvBArgs,
    cs_stride: u32, tok_seg_off: u32, seg_seq_off: u32, seg_t0_off: u32,
}
#[repr(C)] #[derive(Clone, Copy, Default)]
struct PackedStateArgs {
    a: StateArgs,
    cs_stride: u32, seg_seq_off: u32, seg_t0_off: u32, seg_len_off: u32,
}
#[repr(C)] #[derive(Clone, Copy, Default)]
struct PackedBAttnArgs {
    a: AttnBArgs,
    n_pages: u32, slot: u32, pt_wrap: u32, pad0: u32,
    pt_base: u32, pt_stride: u32, qtiles_off: u32, pad1: u32,
}
#[repr(C)] #[derive(Clone, Copy, Default)]
struct ArgmaxBatchArgs {
    logits_off: u32, n: u32, part_off: u32, nparts: u32,
    tstride: u32, ntok: u32, compact_off: u32, pad: u32,
    out_idx: [u32; 8],
}
#[repr(C)] #[derive(Clone, Copy, Default)]
struct TopkLogitsBArgs {
    logits_off: u32, n: u32, topk_off: u32, tstride: u32,
    ntok: u32, pad0: u32, pad1: u32, pad2: u32,
    top_k: [u32; 8],
}
#[repr(C)] #[derive(Clone, Copy, Default)]
struct SampleStream {
    temp: f32, top_p: f32,
    top_k: u32, out_idx: u32, rng_idx: u32, pad: u32,
}
#[repr(C)] #[derive(Clone, Copy, Default)]
struct SampleBatchArgs {
    topk_off: u32, tstride: u32, ntok: u32, compact_off: u32,
    softcap: f32,
    pad0: u32, pad1: u32, pad2: u32,
    s: [SampleStream; 8],
}

/// Per-stream GPU sampling parameters for batched decode & packed prefill (Phase 3c).
/// `temp <= 0.0` runs exact greedy argmax without advancing the stream's RNG state.
#[derive(Clone, Copy, Debug)]
pub struct BatchSample {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
}
impl BatchSample {
    pub fn greedy() -> BatchSample { BatchSample { temp: 0.0, top_k: 1, top_p: 1.0 } }
    pub fn is_greedy(&self) -> bool { self.temp <= 0.0 || self.top_k <= 1 }
}
impl Default for BatchSample {
    fn default() -> Self { Self::greedy() }
}

/// One sequence segment in a packed multi-sequence prefill batch (`Engine::encode_prefill_packed`).
#[derive(Clone, Copy, Debug, Default)]
pub struct PackedSeg {
    pub seq: usize,
    pub p0: usize,
    pub len: usize,
    /// Compute final-token logits and write next token to `TOKS[tok_base(seq) + p0 + len]`.
    pub want_logits: bool,
    pub sample: BatchSample,
    /// Optional lower key-position clamp for SWA attention during bounded SWA replay (0 = disabled).
    pub swa_min_kpos: usize,
}

#[repr(C)] #[derive(Clone, Copy, Default)]
struct DevCopyArgs { src: u32, dst: u32, n: u32, pad: u32 }
/// --loop-cd: z = (1 + a) * z_last - a * z_early, in place on the final logits vector
#[allow(dead_code)]
#[repr(C)] #[derive(Clone, Copy, Default)]
struct LoopCdArgs { dst: u32, early: u32, n: u32, a: f32, pad: [u32; 3] }
/// --loop-cd fused lm_head (`k_mv_loopcd` / `k_mv_loopcd_b`): reads output.weight once for both vectors
#[repr(C)] #[derive(Clone, Copy, Default)]
struct LoopCdMvArgs { seg: Seg, early_off: u32, n_vocab: u32, ntok: u32, tstride: u32, alpha: f32, pad: [u32; 3] }
/// --loop-cd: the conv state of the tail slots, saved before the contrast tail and restored after it
#[repr(C)] #[derive(Clone, Copy, Default)]
struct CsBakArgs { off: u32, n: u32, dir: u32, pad: u32 }
/// --loop-cd (prefill): one float row gathered out of a per-token vector into a decode vector
#[repr(C)] #[derive(Clone, Copy, Default)]
struct RowCopyArgs { dst: u32, src: u32, n: u32, pad: u32 }
/// --loop-cd (prefill): the tail slots' K/V row at the prefill's last position, saved and restored
#[repr(C)] #[derive(Clone, Copy, Default)]
struct KvBakArgs { n: u32, dir: u32, stride: u32, nu: u32, src: [u32; 12], dst: [u32; 12] }
/// the same row through a page table (`k_loopcd_kv_paged`): pool at 3, backup at 8, table at 9
#[repr(C)] #[derive(Clone, Copy, Default)]
struct KvBakPagedArgs { n: u32, dir: u32, n_pages: u32, pt_wrap: u32, pos: u32, pad: [u32; 3], slot: [u32; 12], dst: [u32; 12] }
/// dev (key eviction experiments): the far keys of the full-attention slots replaced by a selection (`rows` per group,
/// the last one a summary of the evicted keys with score bias `lastbias`); keys from position `r0` on are untouched
pub struct Prune { pub(crate) bag: Buf, pub(crate) rows: usize, pub(crate) r0: usize, pub(crate) lastbias: f32, pub(crate) use_sum: bool }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct CombineArgs { part_off: u32, nsplit: u32, gate_off: u32, out_off: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct MoeArgs {
    pub logits_off: u32, pub bias_off: u32, pub sel_off: u32, pub x_off: u32,
    pub norm_off: i32, pub ss_off: i32, pub ss_n: i32, pub eps: f32,
    pub gu_lo: u32, pub gu_hi: u32, pub gu_expert_bytes: u32, pub gu_row_bytes: u32, pub gu_type: u32,
    pub act_off: u32, pub wscale: f32, pub beta: f32, pub lbeta: f32,
    pub dn_lo: u32, pub dn_hi: u32, pub dn_expert_bytes: u32, pub dn_row_bytes: u32,
    pub dn_type: u32, pub out_off: u32, pub res_off: i32, pub cs_off: u32,
    pub convw_off: u32, pub pad: [u32; 3],
}

// ---- prefill arg structs (mirror prefill.metal)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct GSeg { w_lo: u32, w_hi: u32, row_bytes: u32, wtype: u32, nrows: u32, k: u32, tile_start: u32, in_off: u32, out_off: u32, ldo: u32, wsrc: u32, in2: u32 }
/// int8 dense prefill GEMM (k_gemm_qx, hip_gemm.hip): a segment list whose activations come from the
/// quantised slab bound to slots 3/4 instead of per-segment arena offsets
#[repr(C)] #[derive(Clone, Copy, Default)]
struct QxSeg { w_lo: u32, w_hi: u32, row_bytes: u32, wtype: u32, nrows: u32, k: u32, tile_start: u32, out_off: u32, ldo: u32, wsrc: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct QxArgs { nseg: u32, t: u32, q_off: u32, s_off: u32, seg: [QxSeg; 10] }
/// f32 arena rows -> int8 rows + one fp32 scale per 32 values (k_quant8)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct QuantArgs { src_off: u32, src_stride: u32, rows: u32, k: u32, dst_off: u32, dst_stride: u32, s_off: u32, s_stride: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct ToHalfArgs { pub src_off: u32, pub dst_off: u32, pub k: u32, pub rows: u32, pub perm_off: u32, pub gather: u32, pub src_stride: u32, pub dst_stride: u32 }
/// f32 rows of the arena -> fp16 rows of a separate buffer (k_f32_to_f16: the destination is its own buffer slot)
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct F2HArgs { pub src_off: u32, pub dst_off: u32, pub k: u32, pub rows: u32, pub src_stride: u32, pub dst_stride: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct HSeg { pub w_lo: u32, pub w_hi: u32, pub row_bytes: u32, pub wtype: u32, pub nrows: u32, pub k: u32, pub tile_start: u32, pub xh_off: u32, pub out_off: u32, pub ldo: u32, pub wsrc: u32, pub hout: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct GemmHArgs { pub nseg: u32, pub t: u32, pub pad: [u32; 2], pub seg: [HSeg; 10] }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct MoeGemmHArgs {
    pub w_lo: u32, pub w_hi: u32, pub expert_bytes: u32, pub row_bytes: u32, pub wtype: u32, pub nrows: u32, pub k: u32, pub xh_off: u32,
    pub tiles_off: u32, pub ntiles_off: u32, pub out_off: u32, pub ldo: u32, pub situ: u32, pub aw_off: u32, pub beta: f32, pub lbeta: f32,
}
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct CtrlBJob { pub u_off: u32, pub m_off: u32, pub g_off: u32, pub f_off: u32, pub out_off: u32, pub norm_w: u32, pub h_off: i32, pub nof32: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct CtrlGfJob { pub gain_w: u32, pub forget_w: u32, pub gh_off: u32, pub u_off: u32, pub m_off: u32, pub raw_off: u32, pub pad: [u32; 2] }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct CtrlGfArgs { pub t: u32, pub njobs: u32, pub pad: [u32; 2], pub job: [CtrlGfJob; 4] }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct CtrlBArgs { pub n: u32, pub pad: [u32; 3], pub job: [CtrlBJob; 4] }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct GemmArgs { nseg: u32, t: u32, pad: [u32; 2], seg: [GSeg; 10] }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct QMoeArgs {
    w_lo: u32, w_hi: u32, expert_bytes: u32, row_bytes: u32, wtype: u32, nrows: u32, k: u32, q_off: u32, s_off: u32,
    gather: u32, perm_off: u32, tiles_off: u32, ntiles_off: u32, out_off: u32, ldo: u32, situ: u32, pad: u32,
    beta: f32, lbeta: f32, pad2: [f32; 2],
}
#[repr(C)] #[derive(Clone, Copy, Default)]
struct MoeGemmArgs {
    w_lo: u32, w_hi: u32, expert_bytes: u32, row_bytes: u32, wtype: u32, nrows: u32, k: u32, x_off: u32,
    gather: u32, perm_off: u32, tiles_off: u32, ntiles_off: u32, out_off: u32, ldo: u32, situ: u32, pad: u32,
    beta: f32, lbeta: f32, pad2: [f32; 2],
}
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct TopkBArgs { pub logits_off: u32, pub bias_off: u32, pub sel_off: u32, pub t: u32, pub wscale: f32, pub pad: [u32; 3] }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct RouteArgs { sel_off: u32, t: u32, perm_off: u32, inv_off: u32, tiles_off: u32, ntiles_off: u32, tile: u32, pad: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct Route3Args { sel_off: u32, t: u32, perm_off: u32, inv_off: u32, aw_off: u32, ind_off: u32, gu_y: u32, dn_y: u32, tiles_off: [u32; NTC], pad: [u32; 2] }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct MoeCombArgs { yd_off: u32, inv_off: u32, sel_off: u32, out_off: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct ConvBArgs { y_off: u32, ldy: u32, res_off: u32, out_off: u32, cs_off: u32, convw_off: u32, has_res: u32, pad: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct StateArgs { x_off: u32, ldx: u32, cs_off: u32, nch: u32, t: u32, pad: [u32; 3] }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct KvPrepArgs {
    t: u32, p0: u32, ring: u32, cap: u32, k_base: u32, v_base: u32, cs_off: u32, q_off: u32,
    k_off: u32, v_off: u32, r_off: u32, kdyn_off: i32, vdyn_off: i32, qp_off: u32, rp_off: u32, qhalf: u32,
    kconv_w: u32, vconv_w: u32, qclip_w: u32, relclip_w: u32, log_alpha: f32, log_floor: f32, is_full: u32, kpos0: i32,
}
#[repr(C)] #[derive(Clone, Copy, Default)]
struct AttnBArgs { t: u32, p0: u32, ring: u32, cap: u32, k_base: u32, v_base: u32, window: u32, qp_off: u32,
                   rp_off: u32, sink_off: u32, gate_off: u32, out_off: u32, relbias_w: u32, ghalf: u32, kpos0: i32, pad: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct KvCopyArgs { n: u32, pos0: u32, ring_k: u32, ring_v: u32, cap: u32, sk_off: u32, sv_off: u32, scap: u32, kpos0: i32, to_ring: u32, pad: [u32; 2] }

/// batch (prefill) arena: per-token activation arrays [T][dim], f32 offsets into the same arena buffer
#[derive(Clone, Copy, Default)]
pub struct BArena {
    vec0: u32, q: u32, gate: u32, k: u32, v: u32, rel: u32, sink: u32, kdyn: u32, vdyn: u32, qp: u32, rp: u32, attn_g: u32,
    inp: [u32; 3], msg: [u32; 4], cin: [u32; 3], fin: u32, finc: u32, ctrlg: [u32; 4],
    cat_u: [u32; 4], cat_m: [u32; 4], gain_o: [u32; 4], forget_o: [u32; 4],
    xh: [u32; 3], agh: u32, xgh: u32, acth: u32, cath: [u32; 4], gh: [u32; 4],
    tl: [u32; NTC], ind: u32, aw: u32, fh: u32, sk: u32, sv: u32,
    wo_y: u32, ffn_y: u32, rlog: u32, sel: u32, perm: u32, inv: u32, tiles: u32, ntiles: u32,
    tiles_gu: u32, ntiles_gu: u32, act: u32, yd: u32, plora_tmp: u32, end: u32,
    /// tokens this layout was sized for (0: no batch arena allocated)
    cap: usize,
}
impl BArena {
    /// offsets for a batch of up to `t` tokens. `lean`: the fp16 path, which never touches the f32 intermediates of the
    /// fallback kernels and keeps q / gate / the per-assignment outputs as half.
    fn new(start: u32, t: usize, lean: bool, kvb: usize) -> BArena {
        let mut o = start;
        let align = |n: usize| ((n + 63) / 64 * 64) as u32;
        let fb = |n: usize| if lean { 0 } else { n };      // only the non-hgemm (ROCm) paths use it
        let hg = |n: usize| if lean { n } else { 0 };      // only the Metal hgemm paths use it
        let hf = |n: usize| if lean { n / 2 } else { n };  // half in the fp16 path
        let mut b = BArena { cap: t, ..Default::default() };

        // Persistent across Phase 1 (Attention) and Phase 2 (FFN/MoE) within a layer:
        let take_p = |o: &mut u32, n: usize| { let r = *o; *o += align(n); r };
        b.vec0 = take_p(&mut o, B_NVEC * t * E);
        for i in 0..4 { b.msg[i] = take_p(&mut o, t * E); }
        // `cat_m[3]` (and `cath[3]` in hgemm) is written alongside `msg[0..4]` before Phase 1 and read in Phase 2.
        b.cat_m[3] = take_p(&mut o, fb(t * E));
        b.cath[3] = take_p(&mut o, hg(t * 2 * E / 2));
        // sliding-window K/V scratch of the batch (also reused by packed --loop-cd snapshot)
        b.sk = take_p(&mut o, NKV * (EXT + t + 2 * KGUARD) * HD * kvb / 4);
        b.sv = take_p(&mut o, NKV * (EXT + t + 2 * KGUARD) * HD * kvb / 4);
        b.plora_tmp = take_p(&mut o, t * 256);

        let phase_base = o;

        // Phase 1 (Attention): dead as soon as `k_postconv_b` writes `mid` into `b.vec0`.
        let mut o1 = phase_base;
        b.q = take_p(&mut o1, hf(t * NH * HD));
        b.gate = take_p(&mut o1, hf(t * NH * HD));
        b.k = take_p(&mut o1, t * NKV * HD);
        b.v = take_p(&mut o1, t * NKV * HD);
        b.rel = take_p(&mut o1, t * NH * NREL);
        b.sink = take_p(&mut o1, t * NH);
        b.kdyn = take_p(&mut o1, t * 32);
        b.vdyn = take_p(&mut o1, t * 32);
        b.qp = take_p(&mut o1, hf(t * NH * HD));
        b.rp = take_p(&mut o1, t * NH * NREL);
        b.attn_g = take_p(&mut o1, fb(t * NH * HD));
        for i in 0..3 { b.inp[i] = take_p(&mut o1, t * E); }
        for i in 0..3 { b.cin[i] = take_p(&mut o1, fb(t * E)); }
        for i in 0..3 {
            b.cat_u[i] = take_p(&mut o1, fb(t * E));
            b.cat_m[i] = take_p(&mut o1, fb(t * E));
            b.gain_o[i] = take_p(&mut o1, t * E);
            b.forget_o[i] = take_p(&mut o1, fb(t * E));
            b.ctrlg[i] = take_p(&mut o1, t * 64);
        }
        b.wo_y = take_p(&mut o1, t * E);
        for i in 0..3 { b.xh[i] = if lean { take_p(&mut o1, t * E / 2) } else { b.q }; }
        b.agh = take_p(&mut o1, hg(t * NH * HD / 2));
        for i in 0..3 {
            b.cath[i] = take_p(&mut o1, hg(t * 2 * E / 2));
            b.gh[i] = take_p(&mut o1, hg(t * 64 / 2));
        }

        // Phase 2 (FFN / MoE): aliased cleanly over Phase 1 scratch (`mid` lives in `b.vec0`, `msg[3]` & `cat_m[3]` in persistent).
        let mut o2 = phase_base;
        b.fin = take_p(&mut o2, t * E);
        b.finc = take_p(&mut o2, fb(t * E));
        b.cat_u[3] = take_p(&mut o2, fb(t * E));
        b.gain_o[3] = take_p(&mut o2, t * E);
        b.forget_o[3] = take_p(&mut o2, fb(t * E));
        b.ctrlg[3] = take_p(&mut o2, t * 64);
        b.ffn_y = take_p(&mut o2, t * E);
        b.rlog = take_p(&mut o2, t * NEXP);
        b.sel = take_p(&mut o2, t * 16);
        b.tl = [take_p(&mut o2, (t * TOPK / 128 + NEXP + 1) * 4), take_p(&mut o2, (NEXP + 1) * 4)];
        b.ind = take_p(&mut o2, 64);
        b.aw = take_p(&mut o2, t * TOPK);
        b.perm = take_p(&mut o2, t * TOPK);
        b.inv = take_p(&mut o2, t * TOPK);
        b.tiles = take_p(&mut o2, fb((t * TOPK / 32 + NEXP + 1) * 4));
        b.ntiles = take_p(&mut o2, 64);
        // the gate+up consumer reads 64-assignment tiles when it runs k_moe_gemm_q10; down keeps the 32-wide list
        b.tiles_gu = take_p(&mut o2, fb((t * TOPK / 64 + NEXP + 1) * 4));
        b.ntiles_gu = take_p(&mut o2, 64);
        b.act = take_p(&mut o2, fb(t * TOPK * FF));
        b.yd = take_p(&mut o2, hf(t * TOPK * E));
        b.fh = take_p(&mut o2, hg(t * E / 2));
        b.xgh = take_p(&mut o2, hg(t * TOPK * E / 2));
        b.acth = take_p(&mut o2, hg(t * TOPK * FF / 2));
        b.gh[3] = take_p(&mut o2, hg(t * 64 / 2));

        b.end = o1.max(o2);
        b
    }
    fn vec(&self, i: usize) -> u32 { self.vec0 + (i * self.cap * E) as u32 }
}
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct ArgmaxArgs { pub logits_off: u32, pub n: u32, pub part_off: u32, pub nparts: u32, pub out_index: u32, pub pad: [u32; 3] }

// ----------------------------------------------------------------------------- weights
#[derive(Clone, Copy, Default, Debug)]
pub struct QW { pub off: u64, pub row_bytes: u32, pub ty: u32, pub rows: u32, pub k: u32, pub expert_bytes: u64 }

fn qw(g: &Gguf, name: &str) -> QW {
    let t = g.tensor(name);
    let rb = t.row_bytes();
    // ROCm: the port places weights itself (VRAM + pinned-host overflow), so offsets/addresses come
    // from the tier plan; without a plan (Metal) the tensor's offset in the mapped file is used.
    let off = crate::tier::offset_of(name).unwrap_or(t.file_off);
    QW { off, row_bytes: rb as u32, ty: t.ty, rows: t.ne[1] as u32, k: t.ne[0] as u32, expert_bytes: rb * t.ne[1] }
}

pub struct Layer {
    pub swa: bool,
    pub wq: QW, pub wgate: QW, pub wk: QW, pub wv: QW, pub wo: QW, pub wrel: QW, pub wsink: QW,
    pub kconvp: Option<QW>, pub vconvp: Option<QW>,
    pub attn_norm: i32, pub q_inp_norm: i32, pub k_inp_norm: i32, pub v_inp_norm: i32,
    pub attn_res_query: i32, pub n_attn_q: u32,
    pub ffn_res_query: u32, pub ffn_norm: u32,
    pub q_clip: u32, pub rel_clip: u32, pub rel_bias: u32, pub k_conv: u32, pub v_conv: u32,
    pub attn_post_conv: u32, pub ffn_post_conv: u32,
    /// transposed SoA conv weights [4][dim] in PB for coalesced float4 batched decode
    pub k_conv_t: u32, pub v_conv_t: u32, pub attn_post_conv_t: u32, pub ffn_post_conv_t: u32,
    pub router: u32, pub exp_bias: u32,
    pub gu: QW, pub dn: QW,
}

#[derive(Clone, Copy)]
pub struct LoopW { pub msg_query: u32, pub down: [u32; 4], pub gain: [u32; 4], pub forget: [u32; 4] }

/// f32 bits -> IEEE fp16 bits, round to nearest even, subnormals preserved. The router/controller
/// matrices are bf16-origin F32, so this is exact except where |w| < 2^-17: 0.33% of this file's 35.5M
/// such values lose their last mantissa bits there (fp16 subnormals have fewer effective bits). Max |w|
/// is 12.7, well inside fp16's range.
fn f32_to_f16(u: u32) -> u16 { crate::kvrec::f32_to_f16_bits(f32::from_bits(u)) }

struct Pb { data: Vec<u8> }
impl Pb {
    fn align(&mut self) { while self.data.len() % 256 != 0 { self.data.push(0); } }
    fn f32(&mut self, g: &Gguf, name: &str) -> u32 {
        self.align();
        let off = self.data.len() as u32;
        let t = g.tensor(name);
        assert_eq!(t.ty, T_F32, "{name}");
        self.data.extend_from_slice(g.bytes(t));
        off
    }
    /// Transpose [dim][4] f32 conv weights into [4][dim] SoA for coalesced float4 loads.
    fn f32_conv_t(&mut self, g: &Gguf, name: &str) -> u32 {
        self.align();
        let off = self.data.len() as u32;
        let t = g.tensor(name);
        assert_eq!(t.ty, T_F32, "{name}");
        let raw = g.bytes(t);
        let n_f32 = raw.len() / 4;
        assert!(n_f32 % 4 == 0);
        let dim = n_f32 / 4;
        let mut out = vec![0u8; raw.len()];
        for c in 0..dim {
            for k in 0..4 {
                let s = (c * 4 + k) * 4;
                let d = (k * dim + c) * 4;
                out[d..d + 4].copy_from_slice(&raw[s..s + 4]);
            }
        }
        self.data.extend_from_slice(&out);
        off
    }
    /// F32 / F16 / BF16 / Q8_0 -> FP16 for the router and loop-controller matrices. Halves the
    /// parameter buffer's weight bytes; the decode dot can then use v_dot2c_f32_f16 (gfx1030 has
    /// no bf16 dot), and prefill's deq16_any becomes a copy. Supporting Q8_0/F16/BF16 lets clean
    /// Atomic Dynamic GGUFs (e.g. Inkling-2-Mini-AD-IQ4_XS.gguf where loop_*_ctrl_* are Q8_0)
    /// load natively without re-quantizing.
    fn f16(&mut self, g: &Gguf, name: &str) -> u32 {
        self.align();
        let off = self.data.len() as u32;
        let t = g.tensor(name);
        let raw = g.bytes(t);
        match t.ty {
            T_F32 => {
                assert_eq!(raw.len() % 4, 0, "{name}");
                for c in raw.chunks_exact(4) {
                    let u = u32::from_le_bytes(c.try_into().unwrap());
                    self.data.extend_from_slice(&f32_to_f16(u).to_le_bytes());
                }
            }
            T_F16 => {
                assert_eq!(raw.len() % 2, 0, "{name}");
                self.data.extend_from_slice(raw);
            }
            T_BF16 => {
                assert_eq!(raw.len() % 2, 0, "{name}");
                for c in raw.chunks_exact(2) {
                    let b = u16::from_le_bytes([c[0], c[1]]);
                    let u = (b as u32) << 16;
                    self.data.extend_from_slice(&f32_to_f16(u).to_le_bytes());
                }
            }
            T_Q8_0 => {
                // Q8_0 block: 2-byte fp16 scale d + 32 signed i8 quants (34 bytes per 32 weights)
                assert_eq!(raw.len() % 34, 0, "{name}");
                for blk in raw.chunks_exact(34) {
                    let d = crate::kvrec::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    for &q in &blk[2..] {
                        let v = d * (q as i8 as f32);
                        self.data.extend_from_slice(&f32_to_f16(v.to_bits()).to_le_bytes());
                    }
                }
            }
            other => panic!("{name}: unsupported param tensor type {other} ({})", type_name(other)),
        }
        off
    }
}

// ----------------------------------------------------------------------------- activation arena (f32 offsets)
#[derive(Clone, Copy)]
pub struct Arena {
    pub q: u32, pub gate: u32, pub k: u32, pub v: u32, pub rel: u32, pub sink: u32, pub kdyn: u32, pub vdyn: u32,
    pub attn_g: u32, pub inp: [u32; 3], pub msg: [u32; 4], pub cin: [u32; 3], pub ctrlg: [u32; 4], pub ssp: [u32; 4],
    pub cat: [u32; 4], pub fin: u32, pub finc: u32, pub fout: u32, pub fout2: u32, pub rlog: u32, pub sel: u32, pub sel_log: u32, pub act: u32, pub part: u32, pub logits: u32, pub logits2: u32, pub amax: u32, pub plora_tmp: u32, pub plora_wo: u32, pub total: u32,
}
const N_VEC: usize = 16;
/// hidden-state vectors of the batch arena: at most 4 block states + the current one + 3 pinned + the one being written
pub(crate) const B_NVEC: usize = 10;

impl Arena {
    fn new(max_split: usize, vocab_pad: usize) -> Arena {
        let mut o = (N_VEC * E) as u32;
        let mut take = |n: usize| { let r = o; o += ((n + 63) / 64 * 64) as u32; r };
        let q = take(NH * HD); let gate = take(NH * HD); let k = take(NKV * HD); let v = take(NKV * HD);
        let rel = take(NH * NREL); let sink = take(NH); let kdyn = take(32); let vdyn = take(32);
        let attn_g = take(NH * HD);
        let inp = [take(E), take(E), take(E)];
        let msg = [take(E), take(E), take(E), take(E)];
        let cin = [take(E), take(E), take(E)];
        let ctrlg = [take(64), take(64), take(64), take(64)];
        let ssp = [take(128), take(128), take(128), take(128)];
        let cat = [take(2 * E), take(2 * E), take(2 * E), take(2 * E)];
        let fin = take(E); let finc = take(E); let fout = take(E); let fout2 = take(E);
        let rlog = take(NEXP); let sel = take(2 * TOPK); let sel_log = take(64 * 16); let act = take(TOPK * FF);
        let part = take(NH * max_split * (HD + 2));
        let logits = take(vocab_pad);
        let logits2 = take(vocab_pad);      // --loop-cd: the contrast pass's logits
        let amax = take(2 * 256);
        let plora_tmp = take(512);
        let plora_wo = take(E);
        Arena { q, gate, k, v, rel, sink, kdyn, vdyn, attn_g, inp, msg, cin, ctrlg, ssp, cat, fin, finc, fout, fout2, rlog, sel, sel_log, act, part, logits, logits2, amax, plora_tmp, plora_wo, total: o }
    }
    pub fn vec(i: usize) -> u32 { (i * E) as u32 }
}

// round-robin vector allocator that never hands out a live vector
pub(crate) struct VecAlloc { pub next: usize, pub n: usize }
impl VecAlloc {
    pub(crate) fn alloc(&mut self, live: &[usize]) -> usize {
        for _ in 0..self.n {
            let c = self.next;
            self.next = (self.next + 1) % self.n;
            if c != 0 && !live.contains(&c) { return c; }
        }
        panic!("vector pool exhausted");
    }
}

/// `Engine::snapshot`: the conv state plus the part of the K/V cache a rerun of the decode steps
/// needs (the sliding-window part). `kv` is raw records, so fp16 and kv8 share the format; on the
/// paged path `meta` is the page-table/allocator blob `crate::kvsnap` defines, and on the dense rings
/// it is empty.
pub struct KvSnapshot { cs: Vec<u8>, kv: Vec<u8>, meta: Vec<u8> }
impl KvSnapshot {
    /// the paged page-table blob; empty for a dense snapshot
    pub fn paged_meta(&self) -> &[u8] { &self.meta }
    /// bytes of raw K/V records the snapshot holds (the sliding-window part)
    pub fn payload_len(&self) -> usize { self.kv.len() }
}

pub struct Engine {
    pub g: Gguf,
    pub gpu: Gpu,
    pub(crate) w: Buf, pub pb: Buf, pub cs: Buf, pub toks: Buf, pub(crate) ctr: Buf,
    /// expert weights that did not fit in VRAM (pinned host memory, read over PCIe by the MoE kernels)
    pub whost: Buf,
    /// CPU expert FFN for the host-tiered experts (`None` when INK_CPU_MOE=0 or the CPU lacks AVX2)
    pub cpu_moe: std::cell::RefCell<Option<crate::cpu_moe::CpuMoe>>,
    /// fp16 activation staging for the prefill GEMMs' fdot2 consumers (k_gemm_p / k_moe_gemm_p):
    /// one slab per dispatch, written by k_f32_to_f16 into buffer slot 3
    xg: std::cell::RefCell<Option<Buf>>,
    /// int8 activation staging for the dense prefill GEMM (k_gemm_qx): one slab of token rows plus its
    /// per-32 scales, written by k_quant8 into buffer slots 3/4
    xq: std::cell::RefCell<Option<Buf>>,
    /// activations: the small decode arena, followed by the batch (prefill) arena while a prefill needs one
    act: std::cell::RefCell<Buf>,
    /// K/V cache (fp16, dense mode only). Sliding-window layers keep exactly their window (a ring of EXT keys per slot), full-attention
    /// layers every key. Both buffers are sized to the context and grow with it.
    pub kv_swa: std::cell::RefCell<Buf>, pub kv_full: std::cell::RefCell<Buf>, pub swa_cap: std::cell::Cell<usize>, pub full_cap: std::cell::Cell<usize>,
    /// per slot: (is sliding-window, index among the slots of its kind)
    pub slot_kind: Vec<(bool, usize)>,
    tier: Option<Tier>,
    /// `--kv-disk` with `INK_PAGED_KV=1`: the full-attention pages that are not resident, and the staging
    /// pool a step streams them into
    pgd: RefCell<Option<PgDiskState>>,
    /// paged sparse full-attention (`--sparse-topk K`): always-resident Quest summaries + selection scratch
    sparse: RefCell<Option<SparseState>>,
    /// lossless speculative verification & 48-slot CS rollback scratch (allocated lazily on first verify)
    spec: RefCell<Option<SpecScratch>>,
    /// optional native GPU DSpark block-8 drafter (`--dspark <gguf>`)
    pub dspark: RefCell<Option<crate::dspark::DsparkEngine>>,
    /// device scratch `[4, cap, E]` f32 for capturing DSpark target visits `[5, 23, 41, 48]`
    dspark_taps: RefCell<Option<crate::dspark::DsparkTapBuf>>,
    /// dev: capture of the full-attention layers' prepared queries and sinks during a prefill (per slot: n x 24 x 128 fp16, n x 24 f32)
    pub(crate) qcap: RefCell<Option<(Buf, usize)>>,
    pub prune: RefCell<Option<Prune>>,
    pub persona: RefCell<Option<crate::persona::PersonaHook>>,
    /// optional `.qualia` static per-layer residual biases (`--qualia <path>`)
    qualia_biases: RefCell<Option<crate::qualia::QualiaBiases>>,
    /// special token IDs for `<|content_thinking|>` gating of `BIAS_FLAG_THINK_ONLY` biases
    tok_think_open: Option<u32>,
    tok_think_close: Vec<u32>,
    /// per-stream `(next_pos_to_scan, in_think)` cursor over `self.toks`
    stream_think: RefCell<Vec<(usize, bool)>>,
    /// active thinking-gate mode for current dispatch: 0=none, 1=all, 2=inline64, 3=buf9
    qualia_think_mode: std::cell::Cell<u32>,
    qualia_think_mask: std::cell::Cell<u64>,
    /// per-stream GPU-visible thinking state (`[streams] u32`) updated in-stream by `k_think_upd`
    qualia_think_state: Buf,
    qualia_think_bits: RefCell<Buf>,
    pub layers: Vec<Layer>,
    pub(crate) loops: Vec<LoopW>,
    pub(crate) tok_embd: QW, pub(crate) tok_norm: u32, pub(crate) output: QW, pub(crate) output_norm: u32, pub(crate) output_res_query: u32,
    pub ar: Arena,
    pub kv8: bool, pub kv4: bool, pub(crate) kvb: usize, ba: std::cell::Cell<BArena>, pub chunk: usize, pub tensor: bool, pub hgemm: bool, pf_legacy: bool, pf_f16: bool,
    /// last-layer tail mode of the prefill (dev tools switch it off to profile full layers)
    pub tail: std::cell::Cell<bool>,
    pub skip: std::cell::Cell<u32>,
    pub stop: std::cell::Cell<usize>, done: std::cell::Cell<usize>, pub last_out: std::cell::Cell<usize>, pub last_mid: std::cell::Cell<usize>,
    /// `--loop-cd <alpha>`: loop-wise contrastive decoding on prefill's last token and decode steps
    /// (default `DEFAULT_LOOP_CD`, 0 = off), and which loop pass the contrast snapshot is taken at.
    /// Shaping (`softcap`) stays where it was: it is monotone, so capping the contrasted logits is the
    /// same as capping both sides.
    pub loop_cd: std::cell::Cell<f32>, pub loop_cd_pass: std::cell::Cell<usize>,
    /// --loop-cd: the contrast tail's own copy of the tail slots' conv state (see `contrast_logits`)
    cs_bak: Buf,
    /// --loop-cd (prefill): the same for the tail slots' K/V row at the prefill's last position
    kv_bak: Buf,
    /// `INK_PAGED_KV=1`: paged prefill and decode (docs/paged-kv.md). Set at load; `paged` is the pool,
    /// allocated at load and filled by the prefill. Off is the default (dense) path.
    pub paged_mode: bool,
    pub paged: std::cell::RefCell<Option<crate::paged::PagedKv>>,
    /// phase 3b: the batched decode arena. One single-token `Arena` slice per stream (so every arena
    /// offset is shared with the single-token path) plus the step's routing tile list, which the
    /// streams share. Allocated on the first `step_batch`.
    batched: std::cell::RefCell<Option<BatchDec>>,
    /// phase 3c: per-stream SplitMix64 RNG states on the GPU (`u64[streams]`) for GPU top-k/top-p sampling
    rng: Buf,
    /// phase 3c: reusable metadata buffer (`u32[]`) for packed multi-sequence prefill dispatches
    packed_meta: std::cell::RefCell<Option<Buf>>,
    /// multimodal vision embedding overrides per stream (`pos -> [f32; E]`), bypassing `tok_embd` + `tok_norm`
    embd_overrides: RefCell<Vec<std::collections::HashMap<usize, Vec<f32>>>>,
    /// lazy GPU staging buffers `(embds_f32, rows_u32)` for `k_embed_override` (0 VRAM when unused)
    embd_ovr_buf: RefCell<Option<(Buf, Buf)>>,
    pub max_ctx: usize,
    /// independent sequences this engine is sized for; `run`/`bench` always use stream 0
    pub streams: usize,
    pub n_vocab: usize,
    /// GGUF `rope.dimension_count`: must be 0 (NoPE) for page sharing / relocation
    pub rope_dim: u64,
    pub(crate) eps: f32, pub(crate) log_alpha: f32, pub(crate) log_floor: f32, pub situ_beta: f32, pub situ_lbeta: f32, pub(crate) wscale: f32, pub softcap: f32,
}

/// `#define XQ_MAX 4096` in `src/hip_dec.hip`. `k_mv` stages a Q8_0 segment's activation vector as int8
/// in one `__shared__ signed char xq[XQ_MAX]` per workgroup (`quant_x_i8`), so a Q8_0 segment longer than
/// this writes past that array -- and nothing in the kernel checks. `xq_max_matches_the_kernel` keeps the
/// two numbers together.
pub(crate) const XQ_MAX: usize = 4096;
/// `#define LM_XQ_MAX 3072` in `src/hip_dec.hip` (batched fused --loop-cd lm_head activation staging)
pub(crate) const LM_XQ_MAX: usize = 3072;

/// one `k_mv` segment has to fit the int8 activation staging buffer (see `XQ_MAX`)
fn check_mv_segment(role: &str, ty: u32, k: usize) {
    assert!(ty != T_Q8_0 || k <= XQ_MAX,
        "{role}: a Q8_0 k_mv segment of K = {k} exceeds XQ_MAX = {XQ_MAX}, the int8 activation staging \
         buffer in src/hip_dec.hip (quant_x_i8), and k_mv would write past it. Split the segment, or raise \
         XQ_MAX in both files.");
}

pub(crate) fn slot_of(pass: usize, ip: usize) -> usize {
    if pass == 0 || !(LOOP_START..LOOP_END).contains(&ip) { ip } else { N_PHYS + (pass - 1) * (LOOP_END - LOOP_START) + (ip - LOOP_START) }
}

/// Slot execution order of a decode step, matching `encode_step_cx`. With `--loop-cd`, the contrast
/// tail (`LOOP_END..N_PHYS`) runs immediately after `cd_pass` finishes and before the real tail, so the
/// dense disk tier plans cold reads for all 54 executions in the exact order `layer()` runs them.
pub(crate) fn tier_exec_order(cd: bool, cd_pass: usize) -> Vec<usize> {
    let cd_pass = cd_pass.min(N_PASS - 1);
    let mut order: Vec<usize> = (0..LOOP_START).collect();
    for pass in 0..N_PASS {
        for ip in LOOP_START..LOOP_END { order.push(slot_of(pass, ip)); }
        if cd && pass == cd_pass { order.extend(LOOP_END..N_PHYS); }
    }
    order.extend(LOOP_END..N_PHYS);
    order
}

/// `Engine::load_with_opts`: the context, the cache width, and how many independent sequences the
/// engine is sized for. `Engine::load`/`load_with` are the single-stream presets.
/// When `page_budget` is `Some`, paged KV is enabled automatically and the page pools are sized
/// from the budget (`INK_PAGE_MIB`, `INK_PAGE_SPLIT`, respecting `INK_VRAM_RESERVE`) instead of
/// `streams * max_ctx`.
#[derive(Clone, Copy, Debug)]
pub struct LoadOpts {
    pub max_ctx: usize,
    /// keep the K/V cache as 8-bit integers with a per-vector scale (half the memory, not exact)
    pub kv8: bool,
    /// hybrid WHT-KV4 for the 8 full-attention slots while 40 SWA slots stay 8-bit (`--kv4`; implies paged + kv8)
    pub kv4: bool,
    /// paged sparse full-attention configuration (`top_k > 0` enables Quest page selection + disk-tier skipping)
    pub sparse: crate::sparse::SparseCfg,
    /// independent sequences: per-sequence page tables, conv state and token rows
    pub streams: usize,
    /// optional Phase 3c page budget for multi-stream serving (`None` = fixed `streams * max_ctx`)
    pub page_budget: Option<crate::paged::PageBudget>,
    /// extra VRAM bytes withheld from `page_budget` (e.g. for `--dspark` weights + draft KV)
    pub extra_reserve_bytes: usize,
}

impl Default for LoadOpts {
    fn default() -> Self {
        LoadOpts {
            max_ctx: 4096,
            kv8: false,
            kv4: false,
            sparse: crate::sparse::SparseCfg::default(),
            streams: 1,
            page_budget: None,
            extra_reserve_bytes: 0,
        }
    }
}

fn env_sparse_cfg() -> crate::sparse::SparseCfg {
    let top_k = SPARSE_TOPK.load(std::sync::atomic::Ordering::Relaxed)
        .max(std::env::var("INK_SPARSE_TOPK").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    let recent_pages = std::env::var("INK_SPARSE_RECENT").ok().and_then(|v| v.parse().ok())
        .unwrap_or_else(|| SPARSE_RECENT.load(std::sync::atomic::Ordering::Relaxed));
    crate::sparse::SparseCfg { top_k, sink_pages: crate::sparse::DEFAULT_SINK_PAGES, recent_pages }
}

impl Engine {
    pub fn load(path: &str, max_ctx: usize) -> Engine {
        let kv4 = KV4.load(std::sync::atomic::Ordering::Relaxed) || std::env::var("INK_KV4_FULL").is_ok();
        let kv8 = kv4 || KV8.load(std::sync::atomic::Ordering::Relaxed);
        Engine::load_with_opts(path, LoadOpts { max_ctx, kv8, kv4, sparse: env_sparse_cfg(), streams: 1, page_budget: None, extra_reserve_bytes: 0 })
    }
    /// `kv8`: keep the K/V cache as 8-bit integers with a per-vector scale (half the memory, not exact) instead of fp16
    pub fn load_with(path: &str, max_ctx: usize, kv8: bool) -> Engine {
        let kv4 = KV4.load(std::sync::atomic::Ordering::Relaxed) || std::env::var("INK_KV4_FULL").is_ok();
        Engine::load_with_opts(path, LoadOpts { max_ctx, kv8: kv8 || kv4, kv4, sparse: env_sparse_cfg(), streams: 1, page_budget: None, extra_reserve_bytes: 0 })
    }
    pub fn load_with_opts(path: &str, o: LoadOpts) -> Engine {
        let LoadOpts { max_ctx, kv8: kv8_in, kv4: kv4_in, sparse, streams, page_budget, extra_reserve_bytes } = o;
        let kv4 = kv4_in || KV4.load(std::sync::atomic::Ordering::Relaxed) || std::env::var("INK_KV4_FULL").is_ok();
        // Hybrid KV4: 8 full-attention slots use WHT-KV4 while 40 SWA slots stay 8-bit (`--kv8`).
        let kv8 = kv8_in || kv4;
        let sparse = if sparse.enabled() { sparse } else { env_sparse_cfg() };
        assert!(streams >= 1, "an engine serves at least one stream");
        let t0 = std::time::Instant::now();
        let g = Gguf::open(path).expect("open gguf");
        let arch = match &g.kv["general.architecture"] { Value::S(s) => s.clone(), _ => String::new() };
        assert_eq!(arch, "inkling2_loop", "unsupported architecture {arch}");
        let a = |k: &str| format!("inkling2_loop.{k}");
        assert_eq!(g.u(&a("embedding_length")) as usize, E);
        assert_eq!(g.u(&a("block_count")) as usize, N_PHYS);
        assert_eq!(g.u(&a("expert_count")) as usize, NEXP);
        assert_eq!(g.u(&a("expert_used_count")) as usize, TOPK);
        assert_eq!(g.u(&a("loop.start")) as usize, LOOP_START);
        assert_eq!(g.u(&a("loop.end")) as usize, LOOP_END);
        assert_eq!(g.u(&a("loop.count")) as usize, N_PASS);
        assert_eq!(g.u(&a("attn_res.block_size")) as usize, BLOCK);
        assert_eq!(g.u(&a("attention.sliding_window")) as usize, EXT);
        assert_eq!(g.u(&a("attention.relative_extent")) as usize, EXT);
        let rope_dim = g.u(&a("rope.dimension_count"));
        // Paged KV (INK_PAGED_KV=1 or LoadOpts.page_budget.is_some()): pages carry no position, so
        // sharing/relocation is a raw copy only if the model has no RoPE. The sliding-window pool
        // must hold the window plus one unaligned slack page for decode, and a prefill chunk's own
        // pages beside it (paged::swa_pages). Both kinds write and read pages directly; there is no
        // dense ring in paged mode.
        let paged_mode = page_budget.is_some() || kv4 || sparse.enabled() || std::env::var("INK_PAGED_KV").is_ok();
        if paged_mode {
            assert_eq!(rope_dim, 0,
                "INK_PAGED_KV needs a NoPE model: page rows are relocatable only if K/V carry no position");
            assert_eq!(EXT % crate::paged::KV_BLK, 0, "the sliding window must be a whole number of pages");
            assert_eq!(crate::paged::SWA_PAGES * crate::paged::KV_BLK, EXT + crate::paged::KV_BLK,
                "33 pages = 32 visible + one slack page");
            let kv_tag = if kv4 { " (hybrid kv4-full + kv8-swa)" } else if kv8 { " (kv8 pages)" } else { "" };
            let sp_tag = if sparse.enabled() { format!(" (sparse topk={} recent={})", sparse.top_k, sparse.recent_pages) } else { String::new() };
            eprintln!("[inkling] paged KV: {}, paged prefill and decode, {} sequence(s){kv_tag}{sp_tag}",
                if page_budget.is_some() { "page-budgeted" } else if kv4 { "--kv4" } else if sparse.enabled() { "--sparse-topk" } else { "INK_PAGED_KV=1" },
                streams);
        }
        assert!(paged_mode || streams == 1,
            "the dense K/V rings are one sequence's; {streams} streams need INK_PAGED_KV=1");
        let swa_pat = match &g.kv[&a("attention.sliding_window_pattern")] { Value::AB(v) => v.clone(), _ => panic!("swa pattern") };

        // ---- ROCm weight placement. The GGUF is 16.2 GiB and the card has 16 GiB: whatever does not
        // fit goes to pinned host memory (the MoE experts, read over PCIe only for the 8 routed
        // experts per token). Must happen before any `qw()` reads an offset.
        let kvb0 = if kv8 { 1 } else { 2 };
        let chunk: usize = std::env::var("INK_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(512).min(max_ctx);
        assert!(chunk % 32 == 0 && chunk <= 4096);
        let gpu = Gpu::new_kv8("", crate::hip::kernels_manifest(), kv8);
        let budget = crate::hip::weight_budget_with(max_ctx, chunk, kvb0, paged_mode, streams, page_budget, extra_reserve_bytes);
        let mut pl = crate::tier::plan(&g, budget);
        let (w, whost) = gpu.load_weights(&g, &mut pl);
        crate::tier::set_plan(pl);

        let mut pb = Pb { data: Vec::new() };
        let mut layers = Vec::new();
        for i in 0..N_PHYS {
            let n = |s: &str| format!("blk.{i}.{s}");
            let swa = swa_pat[i];
            let opt_f32 = |pb: &mut Pb, s: &str| -> i32 { if g.opt(&n(s)).is_some() { pb.f32(&g, &n(s)) as i32 } else { -1 } };
            let attn_norm = opt_f32(&mut pb, "attn_norm.weight");
            let q_inp_norm = opt_f32(&mut pb, "attn_q_inp_norm.weight");
            let k_inp_norm = opt_f32(&mut pb, "attn_k_inp_norm.weight");
            let v_inp_norm = opt_f32(&mut pb, "attn_v_inp_norm.weight");
            let attn_res_query = opt_f32(&mut pb, "attn_res_query.weight");
            let n_attn_q = g.opt(&n("attn_res_query.weight")).map(|t| if t.ne.len() > 1 { t.ne[1] as u32 } else { 1 }).unwrap_or(0);
            let layer = Layer {
                swa,
                wq: qw(&g, &n("attn_q.weight")), wgate: qw(&g, &n("attn_gate.weight")), wk: qw(&g, &n("attn_k.weight")),
                wv: qw(&g, &n("attn_v.weight")), wo: qw(&g, &n("attn_output.weight")), wrel: qw(&g, &n("attn_rel.weight")),
                wsink: qw(&g, &n("attn_sink_proj.weight")),
                kconvp: g.opt(&n("attn_k_conv_proj.weight")).map(|_| qw(&g, &n("attn_k_conv_proj.weight"))),
                vconvp: g.opt(&n("attn_v_conv_proj.weight")).map(|_| qw(&g, &n("attn_v_conv_proj.weight"))),
                attn_norm, q_inp_norm, k_inp_norm, v_inp_norm, attn_res_query, n_attn_q,
                ffn_res_query: pb.f32(&g, &n("ffn_res_query.weight")),
                ffn_norm: pb.f32(&g, &n("ffn_norm.weight")),
                q_clip: pb.f32(&g, &n("attn_q_clip.weight")),
                rel_clip: pb.f32(&g, &n("attn_rel_clip.weight")),
                rel_bias: pb.f32(&g, &n("attn_rel_bias.weight")),
                k_conv: pb.f32(&g, &n("attn_k_conv.weight")),
                v_conv: pb.f32(&g, &n("attn_v_conv.weight")),
                attn_post_conv: pb.f32(&g, &n("attn_post_conv.weight")),
                ffn_post_conv: pb.f32(&g, &n("ffn_post_conv.weight")),
                k_conv_t: pb.f32_conv_t(&g, &n("attn_k_conv.weight")),
                v_conv_t: pb.f32_conv_t(&g, &n("attn_v_conv.weight")),
                attn_post_conv_t: pb.f32_conv_t(&g, &n("attn_post_conv.weight")),
                ffn_post_conv_t: pb.f32_conv_t(&g, &n("ffn_post_conv.weight")),
                router: pb.f16(&g, &n("ffn_gate_inp.weight")),
                exp_bias: pb.f32(&g, &n("exp_probs_b.bias")),
                gu: qw(&g, &n("ffn_gate_up_exps.weight")),
                dn: qw(&g, &n("ffn_down_exps.weight")),
            };
            assert!(layer.swa == (layer.attn_norm >= 0));
            // Per-role weight types. The kernels dispatch on `ty` (hip_dec.hip: dot_q4k_w / dot_q6k_w /
            // dot_q8_0_w / dot_iq4xs_w / dot_iq4nl_w / dot_f16_w, prefill deq16_any), so this is the list
            // of types the build actually implements -- not just the ones the Q4_K_M file happens to use.
            //   Q4_K_M file: gu Q4_K, dn Q8_0/Q5_0, dense Q4_K, output Q6_K
            //   IQ4_XS file: gu IQ4_XS, dn IQ4_NL, dense Q8_0,  output Q8_0
            assert!(matches!(layer.gu.ty, T_Q4_K | T_IQ4_XS), "gu type {} (k_moe_gu has Q4_K and IQ4_XS dots)", type_name(layer.gu.ty));
            assert!(matches!(layer.dn.ty, T_Q8_0 | T_Q5_0 | T_IQ4_NL), "dn type {} (k_moe_down has Q8_0, Q5_0 and IQ4_NL dots)", type_name(layer.dn.ty));
            for (w, role) in [(&layer.wq, "attn_q"), (&layer.wgate, "attn_gate"), (&layer.wk, "attn_k"),
                              (&layer.wo, "attn_output"), (&layer.wrel, "attn_rel"), (&layer.wsink, "attn_sink_proj")] {
                assert!(matches!(w.ty, T_Q4_K | T_Q8_0), "{role} type {} (k_mv has Q4_K and Q8_0 dots)", type_name(w.ty));
                check_mv_segment(role, w.ty, w.k as usize);
            }
            assert!(matches!(layer.wv.ty, T_Q4_K | T_Q6_K | T_Q8_0), "attn_v type {}", type_name(layer.wv.ty));
            check_mv_segment("attn_v", layer.wv.ty, layer.wv.k as usize);
            for (w, role) in [(layer.kconvp.as_ref(), "attn_k_conv_proj"), (layer.vconvp.as_ref(), "attn_v_conv_proj")] {
                if let Some(w) = w {
                    assert!(matches!(w.ty, T_Q4_K | T_Q8_0), "{role} type {}", type_name(w.ty));
                    check_mv_segment(role, w.ty, w.k as usize);
                }
            }
            layers.push(layer);
        }
        let mut loops = Vec::new();
        for i in LOOP_START..LOOP_END {
            let n = |s: &str| format!("blk.{i}.{s}");
            let names = ["q", "k", "v", "ffn"];
            let mut lw = LoopW { msg_query: pb.f32(&g, &n("loop_msg_query.weight")), down: [0; 4], gain: [0; 4], forget: [0; 4] };
            for c in 0..4 {
                lw.down[c] = pb.f16(&g, &n(&format!("loop_{}_ctrl_down.weight", names[c])));
                lw.gain[c] = pb.f16(&g, &n(&format!("loop_{}_ctrl_gain.weight", names[c])));
                lw.forget[c] = pb.f16(&g, &n(&format!("loop_{}_ctrl_forget.weight", names[c])));
            }
            loops.push(lw);
        }
        let tok_norm = pb.f32(&g, "token_embd_norm.weight");
        let output_norm = pb.f32(&g, "output_norm.weight");
        let output_res_query = pb.f32(&g, "output_res_query.weight");
        let tok_embd = qw(&g, "token_embd.weight");
        let output = qw(&g, "output.weight");
        assert!(matches!(tok_embd.ty, T_Q4_K | T_Q8_0), "token_embd type {} (k_embed has Q4_K and Q8_0 rows)", type_name(tok_embd.ty));
        assert!(matches!(output.ty, T_Q6_K | T_Q8_0), "output type {} (k_mv has Q6_K and Q8_0 dots)", type_name(output.ty));
        check_mv_segment("output", output.ty, output.k as usize);      // lm_head is a k_mv segment too
        let n_vocab = g.u(&a("vocab_size_unpadded")) as usize;
        let n_vocab_pad = output.rows as usize;

        let kvb = kvb0;
        pb.data.extend(std::iter::repeat(0u8).take(128 * NREL * 4));   // k_attn_h reads up to 95 rows past a relative-bias table
        let pbuf = gpu.buffer_with(&pb.data);

        let max_split = MAX_SPLIT;
        let ar = Arena::new(max_split, n_vocab_pad);
        assert!(max_ctx % 64 == 0, "context size must be a multiple of 64");
        // the batch arena is allocated when a prefill needs it and released when generation starts
        let act = gpu.buffer(ar.total as usize * 4);
        // K/V cache layout: per slot [K: NKV x cap x HD][V: NKV x cap x HD] halfs, sliding-window and full slots in separate
        // buffers that both grow with the context (Metal commits a buffer when it is created, so capacity is real memory)
        let mut slot_kind = Vec::new();
        let (mut n_swa, mut n_full) = (0usize, 0usize);
        for s in 0..N_SLOT {
            let phys = if s < N_PHYS { s } else { LOOP_START + (s - N_PHYS) % (LOOP_END - LOOP_START) };
            if layers[phys].swa { slot_kind.push((true, n_swa)); n_swa += 1; } else { slot_kind.push((false, n_full)); n_full += 1; }
        }
        // Legacy single-stream dense KV uses 32-bit offsets (enforced in reserve()); 64-bit Kv256kPool supports 256K-1M+!
        // paged mode has no dense rings: the page pool is the K/V cache and these are placeholders
        // for buffer slot 3, which paged kernels rebind
        let cap0 = if paged_mode { 0 } else { KV_CAP0.min(max_ctx) };
        let (kv_swa, kv_full) = if paged_mode {
            (gpu.buffer(16), gpu.buffer(16))
        } else {
            (gpu.buffer(n_swa * 2 * NKV * cap0 * HD * kvb), gpu.buffer(n_full * 2 * NKV * cap0 * HD * kvb))
        };
        let cs = gpu.buffer(streams * N_SLOT * NCH * 3 * 4);
        // one tail set per stream: the batched contrast saves and restores every stream's conv state
        let cs_bak = gpu.buffer(streams * (N_PHYS - LOOP_END) * NCH * 3 * 4);
        // two halves (sliding-window slots and full-attention slots live in different K/V buffers), 12
        // (slot, K/V) entries each: 12 * NKV rows of HD kv_t elements
        let kv_bak = gpu.buffer(2 * 12 * NKV * HD * kvb);
        let toks = gpu.buffer_host((streams * (max_ctx + 8) + 16) * 4);
        let rng = gpu.buffer_host(streams.max(1) * 8);
        let ctr = gpu.buffer(4096 * 4);
        eprintln!("[inkling] loaded {} ({:.1} GiB mapped, {:.1} MiB params) in {:.2?}",
            path.rsplit('/').next().unwrap_or(path), g.file_len as f64 / (1u64 << 30) as f64, pb.data.len() as f64 / (1 << 20) as f64, t0.elapsed());
        // ---- CPU expert path: the host-tiered experts' weights are in pinned host memory, so the FFN
        // for those layers can be computed where the bytes already are (see src/cpu_moe.rs) instead of
        // being pulled over PCIe by k_moe_gu/k_moe_down.
        let mut cpu_moe = crate::cpu_moe::CpuMoe::new(&gpu, whost.dev_ptr() as u64, whost.length());
        if let Some(cm) = cpu_moe.as_mut() {
            if matches!(cm.mode(), crate::cpu_moe::Mode::All | crate::cpu_moe::Mode::FirstN(_)) {
                let ts: Vec<(u64, u64, usize, usize, usize)> = layers
                    .iter()
                    .enumerate()
                    .map(|(i, l)| {
                        let gb = g.bytes(g.tensor(&format!("blk.{i}.ffn_gate_up_exps.weight")));
                        let db = g.bytes(g.tensor(&format!("blk.{i}.ffn_down_exps.weight")));
                        (l.gu.off, l.dn.off, gb.as_ptr() as usize, db.as_ptr() as usize, gb.len() + db.len())
                    })
                    .collect();
                cm.adopt_mmap_experts(&ts);
            }
            let n_both = layers.iter().filter(|l| cm.sides(l.gu.off, l.dn.off) == crate::cpu_moe::MoeSide::Both).count();
            eprintln!(
                "[inkling] CPU MoE: {} of {} layers with their expert FFN on the CPU ({} threads, mode {:?})",
                n_both, N_PHYS, cm.nthreads(), cm.mode()
            );
        }
        let kv_file = || {
            let path = std::env::temp_dir().join(format!("inkling-kv-{}.bin", std::process::id()));
            // uncached I/O: F_NOCACHE on macOS, posix_fadvise(DONTNEED) on Linux (avoids F_NOCACHE==0==F_DUPFD)
            crate::pgdisk::open_temp_uncached(&path).expect("create the K/V file")
        };
        let disk = KV_DISK.load(std::sync::atomic::Ordering::Relaxed);
        let tier = if disk && !paged_mode {
            let file = kv_file();
            Some(Tier { file, on: Cell::new(false), lo: Default::default(), cold: Default::default(), filed: Default::default(), next: Cell::new(0),
                        min_n: TIER_MIN,
                        stg: RefCell::new(gpu.buffer(16384)), half: Cell::new(0), pending: RefCell::new([None, None]),
                        plan: RefCell::new(Vec::new()), execs: RefCell::new(Vec::new()), loaded: Cell::new(usize::MAX),
                        read_bytes: Cell::new(0), read_time: Cell::new(Default::default()), unaligned: Cell::new(false) })
        } else { None };
        // the paged cache's evictable set is the full-attention pages (a bounded window can rebuild the
        // sliding-window pages, nothing can rebuild a full-attention page)
        let pgd = if disk && paged_mode {
            assert_eq!(streams, 1, "--kv-disk is a single-stream K/V cache");
            let pages = max_ctx.div_ceil(crate::paged::KV_BLK);
            let page_bytes = if kv4 { crate::kv4::KV4_PAGE_BYTES } else { crate::paged::page_bytes(kvb) };
            let per_half = crate::pgdisk::per_half(Engine::split_kps(max_ctx));
            Some(PgDiskState {
                file: kv_file(), n_pages_max: pages, hold: crate::pgdisk::hold_pages(pages), page_bytes, n_slots: n_full,
                per_half, res_page: Cell::new(0), on: Cell::new(false),
                stg: RefCell::new(gpu.buffer_host(2 * per_half * page_bytes)),
                tabs: [gpu.buffer_host(pages * 4), gpu.buffer_host(pages * 4)],
                cur: Cell::new(None), pending: RefCell::new([None, None]), rounds: RefCell::new(Vec::new()),
                boundary: Cell::new((0, 0)), read_bytes: Cell::new(0), read_time: Cell::new(Default::default()),
            })
        } else { None };
        let sparse_state = if sparse.enabled() {
            let max_pages = max_ctx.div_ceil(crate::paged::KV_BLK);
            Some(SparseState {
                cfg: sparse,
                max_pages,
                n_slots: n_full,
                sum_buf: gpu.buffer(crate::sparse::summary_table_bytes(n_full, max_pages)),
                scores_buf: gpu.buffer_host(max_pages * NKV * 4),
                sel_buf: gpu.buffer_host(max_pages * 4),
                summarized_to: Cell::new(0),
                disk_pages_read: Cell::new(0),
                disk_pages_skipped: Cell::new(0),
            })
        } else { None };
        let mut tok_think_open = None;
        let mut tok_think_close = Vec::new();
        if let Some(crate::gguf::Value::AS(vocab)) = g.kv.get("tokenizer.ggml.tokens") {
            for (i, s) in vocab.iter().enumerate() {
                match s.as_str() {
                    "<|content_thinking|>" => tok_think_open = Some(i as u32),
                    "<|end_message|>"
                    | "<|content_text|>"
                    | "<|content_model_end_sampling|>"
                    | "<|content_tool_call|>"
                    | "<|content_tool_error|>"
                    | "<|content_xml|>"
                    | "<|content_invoke_tool_json|>"
                    | "<|content_invoke_tool_text|>"
                    | "<|message_user|>"
                    | "<|message_system|>"
                    | "<|message_model|>"
                    | "<|message_tool|>" => tok_think_close.push(i as u32),
                    _ => {}
                }
            }
        }
        let qualia_think_state = gpu.buffer_host((streams * 4).max(64));
        unsafe { std::ptr::write_bytes(qualia_think_state.contents().as_ptr() as *mut u8, 0, qualia_think_state.length()); }
        let qualia_think_bits = gpu.buffer_host(1024);
        let eng = Engine {
            eps: g.f(&a("attention.layer_norm_rms_epsilon")) as f32,
            log_alpha: g.f(&a("attention.log_scale_alpha")) as f32,
            log_floor: g.f(&a("attention.log_scale_floor")) as f32,
            situ_beta: g.f(&a("activation.situ_beta")) as f32,
            situ_lbeta: g.f(&a("activation.situ_linear_beta")) as f32,
            wscale: g.f(&a("expert_weights_scale")) as f32,
            softcap: g.f(&a("final_logit_softcapping")) as f32,
            g, gpu, w, whost, cpu_moe: std::cell::RefCell::new(cpu_moe), xg: Default::default(), xq: Default::default(), pb: pbuf, act: std::cell::RefCell::new(act), kv_swa: std::cell::RefCell::new(kv_swa), kv_full: std::cell::RefCell::new(kv_full),
            swa_cap: std::cell::Cell::new(cap0), full_cap: std::cell::Cell::new(cap0), slot_kind, tier, qcap: RefCell::new(None), prune: RefCell::new(None), persona: RefCell::new(None), qualia_biases: RefCell::new(None), tok_think_open, tok_think_close, stream_think: RefCell::new(vec![(0, false); streams]), qualia_think_mode: std::cell::Cell::new(0), qualia_think_mask: std::cell::Cell::new(0), qualia_think_state, qualia_think_bits: RefCell::new(qualia_think_bits), cs, toks, ctr, layers, loops, tok_embd, tok_norm, output, output_norm, output_res_query,
            ar, kv8, kv4, kvb, ba: Default::default(), chunk,
            paged_mode, paged: Default::default(), pgd: RefCell::new(pgd), sparse: RefCell::new(sparse_state), spec: RefCell::new(None), dspark: RefCell::new(None), dspark_taps: RefCell::new(None), batched: Default::default(),
            rng, packed_meta: Default::default(),
            embd_overrides: RefCell::new((0..streams).map(|_| std::collections::HashMap::new()).collect()),
            embd_ovr_buf: RefCell::new(None),
            // ROCm: the Metal-4 tensor-unit GEMMs (k_gemm_t / k_gemm_sg / k_moe_sg, MPP + simdgroup_matrix)
            // are not part of the port; the plain fp32 paths (k_gemm / k_moe_gemm / k_attn_b) are.
            tensor: false, hgemm: false,
            // prefill GEMM levels: INK_PF_LEGACY=1 selects the original 64x32 FMA consumer (k_gemm /
            // k_moe_gemm), INK_PF_F16=1 the fp16 fdot2 MoE consumer (k_moe_gemm_p). The default is
            // k_gemm_p for the dense segments and the int8 gate+up consumer (k_moe_gemm_q8) for the experts.
            pf_f16: std::env::var("INK_PF_F16").is_ok(),
            pf_legacy: std::env::var("INK_PF_LEGACY").is_ok(),
            // the prefill's last layer computes only its tail rows (dev probes clear this)
            tail: std::cell::Cell::new(true),
            skip: Default::default(), stop: std::cell::Cell::new(usize::MAX), done: std::cell::Cell::new(0),
            loop_cd: std::cell::Cell::new(DEFAULT_LOOP_CD), loop_cd_pass: std::cell::Cell::new(0), cs_bak, kv_bak,
            last_out: Default::default(), last_mid: Default::default(),
            max_ctx, streams, n_vocab, rope_dim,
        };
        let mut eng = eng;
        if paged_mode {
            let (n_swa, n_full) = eng.paged_slots();
            let swa_pb = crate::paged::page_bytes(kvb0);
            let full_pb = if kv4 { crate::kv4::KV4_PAGE_BYTES } else { swa_pb };
            // A prefill keeps its chunk's own pages live beside the window, so each sequence's
            // sliding-window table length is `swa_pages(chunk)`.
            let swa_tbl = crate::paged::swa_pages(chunk);
            let (free, _) = crate::hip::mem_info();
            let reserve: usize = std::env::var("INK_VRAM_RESERVE").ok().and_then(|v| v.parse().ok()).unwrap_or(1 << 30);
            if let Some(pb) = page_budget {
                // Phase 3c page-budgeted pool sizing: subtract prefill arena + batched decode arena
                // + page tables + reserve from `free` after weights are resident.
                let full_tbl = max_ctx.div_ceil(crate::paged::KV_BLK);
                let tbl_bytes = crate::paged::table_bytes(swa_tbl * streams, full_tbl * streams);
                let ba_bytes = BArena::new(eng.ar.total, chunk.div_ceil(64) * 64, false, kvb0).end as usize * 4;
                let bdec_slots = streams.max(crate::specdec::SPEC_MAX_VERIFY);
                let bdec_stride = (eng.ar.total as usize).div_ceil(64) * 64;
                let bdec_bytes = (bdec_stride * bdec_slots + bdec_slots * TOPK * 4 + 4) * 4;
                // Reserve lazy SpecScratch headroom (cs_pre + hist + cs_l0) so first --spec-loop /
                // Block-8 verify round never OOMs an auto-sized page pool.
                let spec_scratch_bytes = (N_SLOT * NCH * 3
                    + N_SLOT * NCH * crate::specdec::SPEC_MAX_VERIFY
                    + LOOP_END * NCH * 3 * crate::specdec::SPEC_MAX_VERIFY) * 4;
                let xq_moe = (chunk * TOPK * FF).div_ceil(64) * 64 + chunk * TOPK * (FF / 32) * 4;
                let xq_dense = (chunk * NH * HD).div_ceil(64) * 64 + chunk * (NH * HD / 32) * 4;
                let xq_bytes = xq_moe.max(xq_dense).max(1 << 20);
                let act_headroom = ba_bytes.saturating_sub(eng.ar.total as usize * 4) + bdec_bytes + spec_scratch_bytes + xq_bytes + tbl_bytes;
                let avail = free.saturating_sub(act_headroom + reserve + extra_reserve_bytes);
                let budget_bytes = match pb.total_mib {
                    Some(mib) => {
                        let want = mib << 20;
                        assert!(want <= avail,
                            "INK_PAGE_MIB={mib} ({mib} MiB) exceeds available VRAM after weights/activations/reserve ({:.0} MiB free, {:.0} MiB act, {:.0} MiB reserve)",
                            free as f64 / 1048576.0, act_headroom as f64 / 1048576.0, reserve as f64 / 1048576.0);
                        want
                    }
                    None => avail,
                };
                let swa_min = swa_tbl;
                let full_min = chunk.div_ceil(crate::paged::KV_BLK).max(1);
                // Allow extra capacity beyond `streams * max_ctx` for prefix cache when VRAM permits.
                let swa_max = (swa_tbl * streams).max(swa_min) * 2;
                let full_max = (full_tbl * streams).max(full_min) * 2;
                let (n_swa_pages, n_full_pages) = crate::paged::budget_pages_hybrid(
                    budget_bytes, n_swa, n_full, swa_min, full_min, swa_max, full_max, swa_pb, full_pb, pb.swa_split,
                ).unwrap_or_else(|e| panic!("page-budgeted pool init failed: {e}"));
                let swa_mib = (n_swa * n_swa_pages * swa_pb) as f64 / 1048576.0;
                let full_mib = (n_full * n_full_pages * full_pb) as f64 / 1048576.0;
                eprintln!(
                    "[inkling] paged KV budget: {:.0} MiB avail -> {} SWA pages ({:.0} MiB) + {} full pages ({:.0} MiB), {} streams{}",
                    budget_bytes as f64 / 1048576.0, n_swa_pages, swa_mib, n_full_pages, full_mib, streams,
                    if kv4 { " (hybrid kv4-full + kv8-swa)" } else if kv8 { " (kv8)" } else { "" },
                );
                *eng.paged.borrow_mut() = Some(crate::paged::PagedKv::new_budgeted_hybrid(
                    &eng.gpu, max_ctx, n_swa, n_full, streams, swa_tbl, n_swa_pages, n_full_pages, kvb0, kv4,
                ));
            } else {
                let pool = crate::paged::pool_bytes_hybrid(max_ctx, n_swa, n_full, streams, swa_tbl, swa_pb, full_pb);
                assert!(pool + reserve <= free,
                    "INK_PAGED_KV: {streams} x {max_ctx} tokens need {:.0} MiB of page pool + {:.0} MiB reserve; {:.0} MiB is free",
                    pool as f64 / 1048576.0, reserve as f64 / 1048576.0, free as f64 / 1048576.0);
                *eng.paged.borrow_mut() = Some(crate::paged::PagedKv::new_hybrid(&eng.gpu, max_ctx, n_swa, n_full, streams, swa_tbl, kvb0, kv4));
            }
        }
        eng.ensure_batch(64);
        let ok = !eng.hgemm || eng.layout_ok();
        eng.release_batch();
        if !ok {
            eprintln!("[inkling] unexpected tensor accumulator layout on this GPU/OS: using the slower prefill path");
            eng.hgemm = false;
        }
        eng.warm();
        eng
    }

    /// (k_base, v_base, cap) of a slot's K/V inside its buffer (offsets in cache elements: fp16, or bytes with --kv8)
    pub fn kv_slot(&self, slot: usize) -> (u32, u32, u32) {
        let (swa, i) = self.slot_kind[slot];
        let cap = if swa { self.swa_cap.get() } else { self.full_cap.get() };
        ((i * 2 * NKV * cap * HD) as u32, ((i * 2 + 1) * NKV * cap * HD) as u32, cap as u32)
    }
    /// bind the K/V buffer a layer's kernels address through buffer 3
    fn bind_kv(&self, e: &Enc, swa: bool) { if swa { e.buf(&self.kv_swa.borrow(), 0, 3); } else { e.buf(&self.kv_full.borrow(), 0, 3); } }
    /// positions the K/V cache can hold right now (paged: the page pool is sized for the whole context)
    pub fn kv_capacity(&self) -> usize {
        if self.paged_decode() { self.max_ctx } else if self.swa_cap.get() >= EXT { self.full_cap.get() } else { self.swa_cap.get().min(self.full_cap.get()) }
    }
    /// first position a generation loop must call `gen_reserve` for (with an idle GPU) before it may run that step
    pub fn gen_capacity(&self) -> usize {
        if self.paged_decode() {
            let d = self.pgd();
            return match d.as_ref() {
                // the pool has to be swapped (--kv-disk) before the first step past `TIER_MIN`
                Some(d) if !d.on.get() => TIER_MIN.min(self.max_ctx),
                _ => self.max_ctx,
            };
        }
        match &self.tier { Some(t) if t.on.get() => t.next.get(), Some(t) => self.kv_capacity().min(t.min_n), None => self.kv_capacity() }
    }
    /// bytes of K/V cache held in memory (with the disk tier: the hot rings and the read staging)
    pub fn kv_bytes(&self) -> usize {
        let pgd = self.pgd();
        self.kv_swa.borrow().length() + self.kv_full.borrow().length()
            + self.tier.as_ref().map_or(0, |t| if t.on.get() { t.stg.borrow().length() } else { 0 })
            + self.paged.borrow().as_ref().map_or(0, |p| p.bytes())
            // the paged disk tier's staging pool and cold page tables are K/V memory too
            + pgd.as_ref().map_or(0, |d| if d.on.get() { d.stg.borrow().length() + d.tabs[0].length() + d.tabs[1].length() } else { 0 })
            // paged sparse Quest summary table (always resident even when cold pages spill to disk)
            + self.sparse.borrow().as_ref().map_or(0, |s| s.sum_buf.length())
    }
    /// Make room for `n` positions in the K/V cache (no-op if they fit). Nothing may be in flight on the GPU.
    /// Sliding-window layers keep one window (their ring is linear until the context reaches it, so it can grow like the
    /// full-attention rows); `headroom` adds slack for the tokens about to be generated so growth stays rare.
    pub fn reserve(&self, n: usize, headroom: bool) {
        assert!(n <= self.max_ctx, "context full ({} tokens)", self.max_ctx);
        let grow = |buf: &std::cell::RefCell<Buf>, capc: &std::cell::Cell<usize>, need: usize, limit: usize, nslots: usize| {
            let old = capc.get();
            if need <= old { return; }
            // slack for the tokens about to be generated
            let want = if headroom { need + need / HEADROOM_DIV } else { need };
            let cap = (want.div_ceil(64) * 64).min(limit);
            let eb = self.kvb;
            let nb = self.gpu.buffer(nslots * 2 * NKV * cap * HD * eb);
            // every (slot, K|V, group) row block moves to its place in the larger layout
            unsafe {
                let (src, dst) = (buf.borrow().contents().as_ptr() as *const u8, nb.contents().as_ptr() as *mut u8);
                for blk in 0..nslots * 2 * NKV { std::ptr::copy_nonoverlapping(src.add(blk * old * HD * eb), dst.add(blk * cap * HD * eb), old * HD * eb); }
            }
            *buf.borrow_mut() = nb;
            capc.set(cap);
        };
        // paged: the pages live in the pool allocated at load, and there is no dense ring to grow
        if self.paged_mode { return; }
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        let n_full = N_SLOT - n_swa;
        grow(&self.kv_swa, &self.swa_cap, n.min(EXT), EXT, n_swa);
        assert!(n_full * 2 * NKV * n * HD < u32::MAX as usize, "single-stream dense KV cache ({n} tok) exceeds 32-bit offsets; use 64-bit Kv256kPool for 256K+");
        grow(&self.kv_full, &self.full_cap, n, self.max_ctx, n_full);
    }
    /// Allocate (or enlarge) the batch arena for a prefill of `t` tokens. Nothing may be in flight on the GPU.
    pub fn ensure_batch(&self, t: usize) {
        let t = t.div_ceil(64) * 64;
        if t <= self.ba.get().cap { return; }
        let nb = BArena::new(self.ar.total, t, self.hgemm, self.kvb);
        self.realloc_act(nb.end as usize * 4);
        self.ba.set(nb);
    }
    /// Allocate everything a prefill of `t` tokens ending at context length `n` needs and let the GPU map it now.
    /// The first use of a new buffer costs ~20 ms per GiB; a caller that knows its prompt before it starts the clock
    /// (one-shot runs: while the model loads) pays that here instead of inside the prefill.
    pub fn prepare(&self, n: usize, t: usize) {
        self.reserve(n + 1, true);
        self.ensure_batch(t.min(self.chunk));
        // paged: the pool is written and wired by the prefill; there is no dense ring to warm
        if self.paged_mode { return; }
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        // one trivial dispatch per buffer (a window-history copy of key 0 into the scratch guard area) makes the driver wire them
        let b = self.ba.get();
        let a = KvCopyArgs { n: 1, pos0: 0, ring_k: 0, ring_v: 0, cap: 64, sk_off: b.sk, sv_off: b.sv, scap: (EXT + b.cap + 2 * KGUARD) as u32,
                             kpos0: 0, to_ring: 0, pad: [0; 2] };
        e.pso(&self.gpu.pso("k_kvcopy")); e.bytes(&a, 5);
        self.bind_kv(&e, true); e.dispatch((1, 1, 1), 32);
        e.barrier();
        self.bind_kv(&e, false); e.dispatch((1, 1, 1), 32);
        e.end(); cb.commit(); cb.waitUntilCompleted();
    }
    /// Release the engine's own K/V buffers back to minimum size (e.g. after copying prefix KV into BatchEngine). GPU idle.
    pub fn shrink_kv(&self) {
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        let cap0 = KV_CAP0.min(self.max_ctx);
        *self.kv_swa.borrow_mut() = self.gpu.buffer(n_swa * 2 * NKV * cap0 * HD * self.kvb);
        *self.kv_full.borrow_mut() = self.gpu.buffer((N_SLOT - n_swa) * 2 * NKV * cap0 * HD * self.kvb);
        self.swa_cap.set(cap0);
        self.full_cap.set(cap0);
    }
    // ==================================================================== paged KV (INK_PAGED_KV)
    /// slots of each kind: sliding-window and full-attention
    pub(crate) fn paged_slots(&self) -> (usize, usize) {
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        (n_swa, N_SLOT - n_swa)
    }
    /// Copy `self.pb` (norms, conv weights, fp16 router/controllers, rel_bias) to host for `CpuModel`.
    pub(crate) fn pb_bytes(&self) -> Vec<u8> {
        self.pb.read_range::<u8>(0, self.pb.length())
    }

    /// Demote a live GPU paged sequence `seq` to host RAM (`CpuStreamState`) and release all of its
    /// GPU KV pages immediately so VRAM and the GPU stream slot become free for prefill or other streams.
    pub fn demote_stream_to_cpu(&self, seq: usize, next_tok: u32) -> crate::cpu_decode::CpuStreamState {
        assert!(self.paged_decode(), "demote_stream_to_cpu requires paged KV");
        assert!(seq < self.streams, "stream {seq} of {}", self.streams);
        assert!(!self.tier_on(), "demote_stream_to_cpu does not support active --kv-disk tier");
        self.gpu.sync();

        let (n_swa, n_full) = self.paged_slots();
        let swa_pb = crate::paged::page_bytes(self.kvb);
        let full_pb = if self.kv4 { crate::kv4::KV4_PAGE_BYTES } else { swa_pb };
        let cs_off = self.cs_off(seq, 0) as usize;
        let cs = self.cs.read_range::<f32>(cs_off * 4, N_SLOT * NCH * 3);

        let (n_pos, swa_min_kpos, swa_pages, full_pages) = {
            let pg = self.paged.borrow();
            let p = pg.as_ref().unwrap();
            let ss = &p.seqs[seq];
            let mut swa_map = std::collections::HashMap::new();
            let swa_stride = p.swa.n_pages;
            for idx in 0..ss.swa.entries.len() {
                let page = ss.swa.page_of[idx];
                let pid = ss.swa.entries[idx];
                if page >= 0 && pid != crate::paged::INVALID {
                    let mut buf = vec![0u8; n_swa * swa_pb];
                    for s in 0..n_swa {
                        let chunk = p.swa.buf.read_range::<u8>((s * swa_stride + pid as usize) * swa_pb, swa_pb);
                        buf[s * swa_pb..(s + 1) * swa_pb].copy_from_slice(&chunk);
                    }
                    swa_map.insert(page as usize, buf);
                }
            }
            let mut full_map = std::collections::HashMap::new();
            let full_stride = p.full.n_pages;
            for idx in 0..ss.full.entries.len() {
                let page = ss.full.page_of[idx];
                let pid = ss.full.entries[idx];
                if page >= 0 && pid != crate::paged::INVALID {
                    let mut buf = vec![0u8; n_full * full_pb];
                    for s in 0..n_full {
                        let chunk = p.full.buf.read_range::<u8>((s * full_stride + pid as usize) * full_pb, full_pb);
                        buf[s * full_pb..(s + 1) * full_pb].copy_from_slice(&chunk);
                    }
                    full_map.insert(page as usize, buf);
                }
            }
            (ss.n_pos, ss.swa_min_kpos, swa_map, full_map)
        };

        // Release GPU pages & zero stream slot CS so VRAM and stream slot are immediately reusable.
        self.reset_stream(seq);

        crate::cpu_decode::CpuStreamState {
            n_pos,
            swa_min_kpos,
            next_tok,
            kv8: self.kv8,
            kv4: self.kv4,
            n_swa,
            n_full,
            swa_page_bytes: swa_pb,
            full_page_bytes: full_pb,
            cs,
            swa_pages,
            full_pages,
        }
    }

    /// Promote a host-side `CpuStreamState` back onto GPU paged stream `seq`: allocates fresh GPU
    /// pages, uploads raw page bytes and 48-slot CS, and syncs both decode parity page tables so
    /// the stream can immediately resume GPU decode at full speed!
    pub fn promote_stream_to_gpu(&self, seq: usize, state: &crate::cpu_decode::CpuStreamState) {
        assert!(self.paged_decode(), "promote_stream_to_gpu requires paged KV");
        assert!(seq < self.streams, "stream {seq} of {}", self.streams);
        assert_eq!(state.kv8, self.kv8, "kv8 mode mismatch on CPU->GPU promotion");
        assert_eq!(state.kv4, self.kv4, "kv4 mode mismatch on CPU->GPU promotion");
        self.reset_stream(seq);

        let (n_swa, n_full) = self.paged_slots();
        let swa_pb = crate::paged::page_bytes(self.kvb);
        let full_pb = if self.kv4 { crate::kv4::KV4_PAGE_BYTES } else { swa_pb };
        assert_eq!(state.swa_page_bytes, swa_pb);
        assert_eq!(state.full_page_bytes, full_pb);

        // Upload 48-slot CS
        let cs_off = self.cs_off(seq, 0) as usize;
        self.cs.write_range(cs_off * 4, &state.cs);

        // Allocate GPU pages and upload raw page bytes for every live SWA & full page
        {
            let mut pg = self.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            let swa_stride = p.swa.n_pages;
            let full_stride = p.full.n_pages;

            let mut swa_keys: Vec<usize> = state.swa_pages.keys().copied().collect();
            swa_keys.sort_unstable();
            let mut last_swa = -1i64;
            for page in swa_keys {
                let buf = &state.swa_pages[&page];
                let pid = p.swa.alloc();
                for s in 0..n_swa {
                    p.swa.buf.write_range((s * swa_stride + pid as usize) * swa_pb, &buf[s * swa_pb..(s + 1) * swa_pb]);
                }
                p.seqs[seq].swa.set(page, pid);
                last_swa = last_swa.max(page as i64);
            }

            let mut full_keys: Vec<usize> = state.full_pages.keys().copied().collect();
            full_keys.sort_unstable();
            let mut last_full = -1i64;
            for page in full_keys {
                let buf = &state.full_pages[&page];
                let pid = p.full.alloc();
                for s in 0..n_full {
                    p.full.buf.write_range((s * full_stride + pid as usize) * full_pb, &buf[s * full_pb..(s + 1) * full_pb]);
                }
                p.seqs[seq].full.set(page, pid);
                last_full = last_full.max(page as i64);
            }

            p.seqs[seq].n_pos = state.n_pos;
            p.seqs[seq].swa_min_kpos = state.swa_min_kpos;
            p.seqs[seq].last_page = [last_swa, last_full];
            p.seqs[seq].swa.mark_all();
            p.seqs[seq].full.mark_all();
        }

        // Sync both decode parity page tables on GPU
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        self.paged_write_dirty(&e, seq, 0);
        self.paged_write_dirty(&e, seq, 1);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();

        if self.sparse_on() && seq == 0 {
            let done_pages = state.n_pos / crate::paged::KV_BLK;
            self.summarize_full_pages(0, done_pages, state.n_pos);
        }
    }
    /// the paged pool exists and decode must go through `k_attn_paged_d`
    pub fn paged_decode(&self) -> bool { self.paged.borrow().is_some() }
    /// bytes of paged K/V held in memory (pools + the two page tables of each kind)
    pub fn paged_bytes(&self) -> usize { self.paged.borrow().as_ref().map_or(0, |p| p.bytes()) }

    /// write the page-table entries one parity has not seen yet (a device write per entry, slot 3)
    fn paged_write_dirty(&self, e: &Enc, seq: usize, parity: usize) {
        let mut pg = self.paged.borrow_mut();
        let Some(p) = pg.as_mut() else { return };
        for kind in 0..2 {
            let t = if kind == 0 { &mut p.seqs[seq].swa } else { &mut p.seqs[seq].full };
            let items = t.take_dirty(parity);
            if items.is_empty() { continue; }
            e.buf(&p.tables[parity], t.off * 4, 3);
            for (idx, pid) in items {
                let a = PtSetArgs { idx, pid, pad: [0; 2] };
                e.pso(&self.gpu.pso("k_pt_set")); e.bytes(&a, 5); e.dispatch((1, 1, 1), 32);
            }
        }
        // slot 3 was `bind`'s sliding-window ring; leave it as `bind` did
        e.buf(&self.kv_swa.borrow(), 0, 3);
    }

    /// After the last prefill chunk: both parity tables must hold every prefill mapping, because the
    /// first decode step reads either one. GPU idle. Cheap: one write per live entry.
    pub fn paged_finish_prefill(&self) { self.paged_finish_prefill_on(0) }
    pub fn paged_finish_prefill_on(&self, seq: usize) {
        if !self.paged_mode { return; }
        self.gpu.sync();                                  // every prefill chunk is done before pages retire
        {
            let mut pg = self.paged.borrow_mut();
            let Some(p) = pg.as_mut() else { return };
            // the decode window keeps SWA_PAGES pages; the chunk's own pages go back to the pool
            let keep = (p.seqs[seq].n_pos + 1).saturating_sub(EXT).max(p.seqs[seq].swa_min_kpos) / crate::paged::KV_BLK;
            p.retire_before(seq, 0, keep);
            p.seqs[seq].swa.mark_all();
            p.seqs[seq].full.mark_all();
        }
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        self.paged_write_dirty(&e, seq, 0);
        self.paged_write_dirty(&e, seq, 1);
        e.unbind(3);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        if seq == 0 && self.sparse_on() {
            let n_pos = self.paged.borrow().as_ref().map_or(0, |p| p.seqs[0].n_pos);
            let done_pages = n_pos / crate::paged::KV_BLK;
            self.summarize_full_pages(0, done_pages, n_pos);
        }
    }

    // ---- SCR & persistent on-disk KV helpers (src/kvcache_disk.rs, src/scr.rs)

    /// RoPE dimension count from GGUF metadata (0 = NoPE; required for page relocation & disk paste).
    pub fn rope_dim(&self) -> u32 { self.g.u("inkling2_loop.rope.dimension_count") as u32 }
    /// Oldest logical position whose SWA K/V row is populated for `seq` (0 on normal runs).
    pub fn swa_min_kpos(&self, seq: usize) -> usize {
        self.paged.borrow().as_ref().map_or(0, |p| p.seqs[seq].swa_min_kpos)
    }
    /// Set the SWA key-position floor for `seq` (bounded SWA replay / SCR).
    pub fn set_swa_min_kpos(&self, seq: usize, min_kpos: usize) {
        if let Some(p) = self.paged.borrow_mut().as_mut() {
            p.seqs[seq].swa_min_kpos = min_kpos;
        }
    }
    /// Restore raw f32 logits (`n_vocab * 4` bytes) into the decode arena (used by exact-paste disk restore).
    pub fn set_logits_bytes(&self, bytes: &[u8]) {
        assert_eq!(bytes.len(), self.n_vocab * 4, "logits byte width");
        let off = self.ar.logits as usize * 4;
        let a = self.act.borrow();
        a.write_range(off, bytes);
        a.mark_dirty_down();
    }
    /// `(n_swa_slots, n_full_slots)` for the paged pools.
    pub fn paged_slot_counts(&self) -> (usize, usize) { self.paged_slots() }
    /// Geometry fingerprint used to reject disk KV caches created by a different model.
    pub fn model_fingerprint(&self) -> u64 {
        let (n_swa, n_full) = self.paged_slots();
        crate::kvcache_disk::model_fingerprint(
            self.n_vocab, n_full, n_swa, self.rope_dim(),
            self.log_alpha, self.log_floor, self.tok_embd.rows, self.tok_embd.k,
        )
    }
    /// Copy stream `seq`'s 3-tap conv state (`N_SLOT * NCH * 3 * 4` bytes = 3.66 MiB) to host.
    pub fn cs_stream_bytes(&self, seq: usize) -> Vec<u8> {
        assert!(seq < self.streams, "stream {seq} of {}", self.streams);
        self.gpu.sync();
        let off = self.cs_off(seq, 0) as usize * 4;
        let len = CS_SEQ * 4;
        unsafe { std::slice::from_raw_parts((self.cs.contents().as_ptr() as *const u8).add(off), len).to_vec() }
    }
    /// Restore stream `seq`'s 3-tap conv state from raw host bytes (`CS_SEQ * 4`).
    pub fn set_cs_stream_bytes(&self, seq: usize, bytes: &[u8]) {
        assert!(seq < self.streams, "stream {seq} of {}", self.streams);
        assert_eq!(bytes.len(), CS_SEQ * 4, "conv-state stream width");
        self.gpu.sync();
        let off = self.cs_off(seq, 0) as usize * 4;
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (self.cs.contents().as_ptr() as *mut u8).add(off), bytes.len()); }
    }
    /// Zero stream `seq`'s 3-tap conv state.
    pub fn zero_cs_stream(&self, seq: usize) {
        assert!(seq < self.streams, "stream {seq} of {}", self.streams);
        self.gpu.sync();
        let off = self.cs_off(seq, 0) as usize * 4;
        unsafe { std::ptr::write_bytes((self.cs.contents().as_ptr() as *mut u8).add(off), 0, CS_SEQ * 4); }
    }
    /// Read one raw full-attention page (`kind_page_bytes(1)`) of `(seq, slot_i, logical_page)` from
    /// either the paged disk tier file (if spilled) or the resident GPU page pool.
    pub fn read_full_page_raw(&self, seq: usize, slot_i: usize, page: usize, out: &mut [u8]) {
        let pb = self.kind_page_bytes(1);
        assert_eq!(out.len(), pb);
        let dref = self.pgd();
        let spilled = seq == 0 && dref.as_ref().is_some_and(|d| d.on.get() && page < d.res_page.get());
        if spilled {
            let d = dref.as_ref().unwrap();
            let off = crate::pgdisk::file_off(d.n_pages_max, d.page_bytes, slot_i, page);
            d.file.read_exact_at(out, off).expect("read spilled full-attention page");
            return;
        }
        drop(dref);
        let pg = self.paged.borrow();
        let p = pg.as_ref().expect("paged pool");
        let idx = p.seqs[seq].full.index_of(page);
        assert_eq!(p.seqs[seq].full.page_of[idx], page as i64, "full-attention page {page} is not mapped");
        let pid = p.seqs[seq].full.entries[idx];
        let raw = p.full.buf.read_range::<u8>((slot_i * p.full.n_pages + pid as usize) * pb, pb);
        out.copy_from_slice(&raw);
    }
    /// Per-slot byte size of one page of `kind` (`0` = SWA, `1` = full; accounts for `--kv4` on full).
    pub fn kind_page_bytes(&self, kind: usize) -> usize {
        if kind == 1 && self.kv4 {
            crate::kv4::KV4_PAGE_BYTES
        } else {
            crate::paged::page_bytes(self.kvb)
        }
    }
    /// Read all slots' raw bytes (`n_slots_of_kind * kind_page_bytes(kind)`) for physical page `pid`.
    pub fn read_page_all_slots_raw(&self, kind: usize, pid: u32) -> Vec<u8> {
        let (n_swa, n_full) = self.paged_slots();
        let n_slots = if kind == 0 { n_swa } else { n_full };
        let pb = self.kind_page_bytes(kind);
        let pg = self.paged.borrow();
        let p = pg.as_ref().expect("paged pool");
        let class = if kind == 0 { &p.swa } else { &p.full };
        let stride = class.n_pages;
        let mut out = vec![0u8; n_slots * pb];
        for s in 0..n_slots {
            let chunk = class.buf.read_range::<u8>((s * stride + pid as usize) * pb, pb);
            out[s * pb..(s + 1) * pb].copy_from_slice(&chunk);
        }
        out
    }
    /// Write all slots' raw bytes (`n_slots_of_kind * kind_page_bytes(kind)`) into physical page `pid`.
    pub fn write_page_all_slots_raw(&self, kind: usize, pid: u32, data: &[u8]) {
        let (n_swa, n_full) = self.paged_slots();
        let n_slots = if kind == 0 { n_swa } else { n_full };
        let pb = self.kind_page_bytes(kind);
        assert_eq!(data.len(), n_slots * pb, "write_page_all_slots_raw size mismatch");
        let pg = self.paged.borrow();
        let p = pg.as_ref().expect("paged pool");
        let class = if kind == 0 { &p.swa } else { &p.full };
        let stride = class.n_pages;
        for s in 0..n_slots {
            class.buf.write_range((s * stride + pid as usize) * pb, &data[s * pb..(s + 1) * pb]);
        }
    }
    /// Mark all live entries of stream `seq` dirty and publish them to both device step-parity tables.
    pub fn sync_paged_tables(&self, seq: usize) {
        if !self.paged_mode { return; }
        self.gpu.sync();
        {
            let mut pg = self.paged.borrow_mut();
            let Some(p) = pg.as_mut() else { return };
            p.seqs[seq].swa.dirty[0].clear();
            p.seqs[seq].swa.dirty[1].clear();
            p.seqs[seq].full.dirty[0].clear();
            p.seqs[seq].full.dirty[1].clear();
            p.seqs[seq].swa.mark_all();
            p.seqs[seq].full.mark_all();
        }
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        self.paged_write_dirty(&e, seq, 0);
        self.paged_write_dirty(&e, seq, 1);
        e.unbind(3);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        if seq == 0 && self.sparse_on() {
            let n_pos = self.paged.borrow().as_ref().map_or(0, |p| p.seqs[0].n_pos);
            let done_pages = n_pos / crate::paged::KV_BLK;
            self.summarize_full_pages(0, done_pages, n_pos);
        }
    }
    /// Copy one physical page (`src_pid -> dst_pid`) across all slots of `kind` (0=swa, 1=full) on GPU.
    pub fn gpu_page_copy(&self, kind: usize, src_pid: u32, dst_pid: u32) {
        let (n_slots, n_pages) = {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("paged pool");
            let c = if kind == 0 { &p.swa } else { &p.full };
            (c.n_slots, c.n_pages)
        };
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        {
            let pg = self.paged.borrow();
            let p = pg.as_ref().unwrap();
            let c = if kind == 0 { &p.swa } else { &p.full };
            e.buf(&c.buf, 0, 3);
        }
        let a = PageCopyArgs { n_pages: n_pages as u32, src: src_pid, dst: dst_pid, pad: 0 };
        let kname = if kind == 1 && self.kv4 { "k_kv4_page_copy" } else { "k_page_copy" };
        e.pso(&self.gpu.pso(kname));
        e.bytes(&a, 5);
        e.dispatch((n_slots, 2 * NKV, 1), 128);
        e.unbind(3);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
    }
    /// Relocate raw K/V rows on GPU via `k_page_reloc_rows` (fp16 or kv8, never re-quantised).
    pub fn gpu_reloc_paged_rows(
        &self,
        kind: usize,
        src_pt: &[u32],
        dst_pt: &[u32],
        src_wrap: u32,
        dst_wrap: u32,
        copies: &[crate::scr::RowReloc],
    ) {
        if copies.is_empty() { return; }
        let mut sb = Vec::with_capacity(src_pt.len() * 4);
        for &x in src_pt { sb.extend_from_slice(&x.to_le_bytes()); }
        let mut db = Vec::with_capacity(dst_pt.len() * 4);
        for &x in dst_pt { db.extend_from_slice(&x.to_le_bytes()); }
        let sbuf = self.gpu.buffer_with(&sb);
        let dbuf = self.gpu.buffer_with(&db);
        let (n_slots, n_pages) = {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("paged pool");
            let c = if kind == 0 { &p.swa } else { &p.full };
            (c.n_slots, c.n_pages)
        };
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        {
            let pg = self.paged.borrow();
            let p = pg.as_ref().unwrap();
            let c = if kind == 0 { &p.swa } else { &p.full };
            e.buf(&c.buf, 0, 3);
        }
        e.buf(&sbuf, 0, 8);
        e.buf(&dbuf, 0, 9);
        let kv4_reloc = kind == 1 && self.kv4;
        e.pso(&self.gpu.pso(if kv4_reloc { "k_kv4_reloc_rows" } else { "k_page_reloc_rows" }));
        for r in copies {
            if r.len == 0 { continue; }
            let a = PageRelocArgs {
                n: r.len as u32,
                src_pos0: r.old_pos as u32,
                dst_pos0: r.new_pos as u32,
                n_pages: n_pages as u32,
                src_wrap,
                dst_wrap,
                n_slots: n_slots as u32,
                pad: 0,
            };
            e.bytes(&a, 5);
            e.dispatch((r.len, NKV, n_slots), if kv4_reloc { 32 } else { HD });
        }
        e.unbind(8);
        e.unbind(9);
        e.unbind(3);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
    }
    /// Persist stream `seq`'s paged KV cache to `path` (see `crate::kvcache_disk::save_stream`).
    pub fn save_disk_cache(
        &self,
        seq: usize,
        path: &std::path::Path,
        toks: &[u32],
        opts: crate::kvcache_disk::SaveOpts,
    ) -> std::io::Result<crate::kvcache_disk::SaveStats> {
        crate::kvcache_disk::save_stream(self, seq, path, toks, opts)
    }
    /// Load a persisted paged KV cache into stream `seq` with exact full-slot paste + SWA bounded replay.
    pub fn load_disk_cache(
        &self,
        seq: usize,
        path: &std::path::Path,
        opts: crate::kvcache_disk::LoadCacheOpts,
    ) -> std::io::Result<(Vec<u32>, crate::kvcache_disk::LoadStats)> {
        crate::kvcache_disk::load_stream(self, seq, path, opts)
    }
    /// Apply SCR (Suffix Cache Reuse) & arbitrary NoPE chunk relocation on stream `seq`.
    pub fn scr_apply(
        &self,
        seq: usize,
        old_toks: &[u32],
        new_toks: &[u32],
        cfg: crate::scr::ScrConfig,
    ) -> crate::scr::ScrStats {
        crate::scr::apply_scr(self, seq, old_toks, new_toks, cfg)
    }

    /// Raw page-to-page byte copy across every slot of `kind` (`k_page_copy`, works identically for
    /// fp16 and `--kv8` without re-quantizing). Used by COW before writing into a shared page.
    fn paged_page_copy(&self, e: &Enc, kind: usize, src: u32, dst: u32) {
        let (n_pages, n_slots) = {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("paged page copy without a pool");
            let class = if kind == 0 { &p.swa } else { &p.full };
            e.buf(&class.buf, 0, 3);
            (class.n_pages as u32, class.n_slots)
        };
        let a = PageCopyArgs { n_pages, src, dst, pad: 0 };
        let kname = if kind == 1 && self.kv4 { "k_kv4_page_copy" } else { "k_page_copy" };
        self.go(e, C_KVPREP, kname, &a, (n_slots, 2 * NKV, 1), 128);
        e.buf(&self.kv_swa.borrow(), 0, 3);
    }

    /// Assert the loaded model has no RoPE (`rope.dimension_count == 0`) before any page sharing or
    /// NoPE full-slot relocation/assembly.
    pub fn assert_nope(&self, what: &str) {
        assert_eq!(self.rope_dim, 0,
            "{what} requires a NoPE model (rope.dimension_count == 0), got {}", self.rope_dim);
    }

    /// Snapshot one stream's 48-slot conv seam (`N_SLOT * NCH * 3 * 4` = 3.66 MiB). GPU idle.
    pub fn snapshot_stream_cs(&self, seq: usize) -> Vec<u8> {
        assert!(seq < self.streams, "stream {seq} of {}", self.streams);
        let bytes = CS_SEQ * 4;
        self.cs.read_range::<u8>(seq * bytes, bytes)
    }

    /// Restore one stream's 48-slot conv seam from a snapshot. GPU idle.
    pub fn restore_stream_cs(&self, seq: usize, data: &[u8]) {
        assert!(seq < self.streams, "stream {seq} of {}", self.streams);
        let bytes = CS_SEQ * 4;
        assert_eq!(data.len(), bytes, "conv-state snapshot width mismatch");
        self.cs.write_range::<u8>(seq * bytes, data);
    }

    /// Flush all live page-table mappings of `seq` to both device step-parity tables. GPU idle.
    pub fn sync_stream_tables(&self, seq: usize) {
        if !self.paged_mode { return; }
        {
            let mut pg = self.paged.borrow_mut();
            let Some(p) = pg.as_mut() else { return };
            p.seqs[seq].swa.mark_all();
            p.seqs[seq].full.mark_all();
        }
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        self.paged_write_dirty(&e, seq, 0);
        self.paged_write_dirty(&e, seq, 1);
        e.unbind(3);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        if seq == 0 && self.sparse_on() {
            let n_pos = self.paged.borrow().as_ref().map_or(0, |p| p.seqs[0].n_pos);
            let done_pages = n_pos / crate::paged::KV_BLK;
            self.summarize_full_pages(0, done_pages, n_pos);
        }
    }

    /// Phase 3d: share `n_tokens` of prefix state (full-attention pages, live SWA window pages, and
    /// 48-slot conv seam) from `src_seq` into `dst_seq` via refcounted page sharing (zero KV page
    /// copies). If `n_tokens % 32 != 0`, subsequent writes into the shared tail page trigger COW
    /// (`k_page_copy`) automatically. GPU idle.
    pub fn share_prefix_from_stream(&self, src_seq: usize, dst_seq: usize, n_tokens: usize) {
        self.assert_nope("prefix sharing");
        assert!(self.paged_mode, "prefix sharing requires paged KV");
        assert!(src_seq < self.streams && dst_seq < self.streams && src_seq != dst_seq);
        assert!(n_tokens > 0 && n_tokens <= self.max_ctx);
        self.gpu.sync();
        self.reset_stream(dst_seq);
        {
            let mut pg = self.paged.borrow_mut();
            let p = pg.as_mut().expect("paged pool");
            assert!(p.seqs[src_seq].n_pos >= n_tokens,
                "src stream {src_seq} only has {} tokens, cannot share {n_tokens}", p.seqs[src_seq].n_pos);
            let n_full = n_tokens.div_ceil(crate::paged::KV_BLK);
            p.share_range(src_seq, dst_seq, 1, 0, 0, n_full);
            let swa_lo = n_tokens.saturating_sub(EXT) / crate::paged::KV_BLK;
            let swa_hi = (n_tokens - 1) / crate::paged::KV_BLK;
            p.share_range(src_seq, dst_seq, 0, swa_lo, swa_lo, swa_hi + 1 - swa_lo);
            p.seqs[dst_seq].n_pos = n_tokens;
        }
        let cs = self.snapshot_stream_cs(src_seq);
        self.restore_stream_cs(dst_seq, &cs);
        self.sync_stream_tables(dst_seq);
    }

    /// Phase 3d NoPE full-slot assembly: map an arbitrary ordered slice of live full-attention
    /// physical page IDs into `dst_seq`'s full-attention table (`0..full_pids.len()`), incrementing
    /// refcounts with zero page copies. Valid because global attention is NoPE (`rope_dim == 0`).
    pub fn assemble_full_pages(&self, dst_seq: usize, full_pids: &[u32]) {
        self.assert_nope("NoPE full-slot page assembly");
        assert!(self.paged_mode, "NoPE full-slot assembly requires paged KV");
        assert!(dst_seq < self.streams);
        self.gpu.sync();
        {
            let mut pg = self.paged.borrow_mut();
            let p = pg.as_mut().expect("paged pool");
            for (logical_page, &pid) in full_pids.iter().enumerate() {
                p.share_page(dst_seq, 1, logical_page, pid);
            }
        }
        self.sync_stream_tables(dst_seq);
    }

    /// Initialize one stream's SplitMix64 RNG state on the GPU (matches `Sampler::new`).
    pub fn set_stream_rng(&self, seq: usize, seed: u64) {
        assert!(seq < self.streams, "stream {seq} of {}", self.streams);
        let st = seed ^ 0x9E37_79B9_7F4A_7C15;
        self.rng.write_range::<u64>(seq * 8, &[st]);
    }

    /// Trailing compact output slot offset in `toks` (`B` emitted tokens written together per batch step).
    pub(crate) fn compact_tok_off(&self) -> usize { self.streams * (self.max_ctx + 8) }

    /// Read `n` emitted tokens from the compact trailing slice of `toks` in one small D2H transfer.
    pub fn read_compact_tokens(&self, n: usize) -> Vec<u32> {
        assert!(n <= 16);
        let off = self.compact_tok_off();
        let raw = self.toks.read_range::<i32>(off * 4, n);
        raw.into_iter().map(|v| v as u32).collect()
    }

    /// allocate the page this step starts (if any), COW any shared page about to be written, retire
    /// the page that fell out of the ring, and write the entries the step's parity table has not
    /// seen yet. Called once per decode step, before any layer runs.
    fn paged_step_prepare(&self, e: &Enc, seq: usize, pos: usize) {
        let copies = {
            let mut pg = self.paged.borrow_mut();
            match pg.as_mut() { Some(p) => p.prepare_cow(seq, pos), None => return }
        };
        for kind in 0..2 {
            if let Some((src, dst)) = copies[kind] {
                self.paged_page_copy(e, kind, src, dst);
            }
        }
        self.paged_write_dirty(e, seq, pos & 1);
    }

    /// (pages per slot, slot index among its kind) of a paged layer
    fn paged_geometry(&self, swa: bool, slot: usize) -> (u32, u32) {
        let pg = self.paged.borrow();
        let p = pg.as_ref().expect("paged kernel without a page pool");
        let n = if swa { p.swa.n_pages } else { p.full.n_pages };
        (n as u32, self.slot_kind[slot].1 as u32)
    }

    /// conv-state offset of (stream, slot) in floats: the pool is `[stream][slot][NCH][3]`
    pub fn cs_off(&self, seq: usize, slot: usize) -> u32 {
        assert!(seq < self.streams, "stream {seq} of {}", self.streams);
        let cs = self.paged.borrow().as_ref().map_or(seq, |p| p.seqs[seq].cs);
        ((cs * N_SLOT + slot) * NCH * 3) as u32
    }

    /// bind a paged layer's pool (slot 3) and the page table of this step's parity (slot 8)
    fn bind_paged(&self, e: &Enc, seq: usize, swa: bool, parity: usize) {
        let pg = self.paged.borrow();
        let p = pg.as_ref().expect("paged decode without a pool");
        let (class, table) = if swa { (&p.swa, &p.seqs[seq].swa) } else { (&p.full, &p.seqs[seq].full) };
        e.buf(&class.buf, 0, 3);
        e.buf(&p.tables[parity], table.off * 4, 8);
    }

    /// dev paths that assume the dense position rings must fail closed instead of corrupting a page pool
    pub(crate) fn assert_dense_kv(&self, what: &str) {
        assert!(!self.paged_mode, "{what} assumes the dense K/V rings and cannot run with INK_PAGED_KV");
    }

    /// Give the batch arena back (the decode arena and the last logits stay). Nothing may be in flight on the GPU.
    pub fn release_batch(&self) {
        if self.ba.get().cap == 0 { return; }
        self.realloc_act(self.ar.total as usize * 4);
        self.ba.set(BArena::default());
    }
    fn realloc_act(&self, bytes: usize) {
        // Save the small (~4 MiB) decode prefix to host RAM and free the old arena BEFORE
        // allocating the new one so growing BArena never transiently double-allocates VRAM.
        let keep = self.ar.total as usize * 4;
        let mut saved = vec![0u8; keep];
        unsafe {
            std::ptr::copy_nonoverlapping(self.act.borrow().contents().as_ptr() as *const u8, saved.as_mut_ptr(), keep);
        }
        *self.act.borrow_mut() = self.gpu.buffer(64);
        let nb = self.gpu.buffer(bytes);
        unsafe {
            std::ptr::copy_nonoverlapping(saved.as_ptr(), nb.contents().as_ptr() as *mut u8, keep);
        }
        *self.act.borrow_mut() = nb;
    }
    /// bytes of GPU working memory besides the weights: (K/V cache, activations incl. the prefill and
    /// batched decode arenas if allocated)
    pub fn mem(&self) -> (usize, usize) { (self.kv_bytes(), self.act.borrow().length() + self.batch_bytes()) }

    // ======================================================================== disk tier of the K/V cache (--kv-disk)
    /// a disk tier is active: the dense rings' streaming half, or the paged cache's spilled pages
    pub fn tier_on(&self) -> bool { self.dense_tier_on() || self.pg_tier_on() }
    /// the dense `--kv-disk` tier (position rings streaming from a file)
    pub fn dense_tier_on(&self) -> bool { self.tier.as_ref().is_some_and(|t| t.on.get()) }
    fn kind_bufs(&self, kind: usize) -> (&RefCell<Buf>, &Cell<usize>, usize) {
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        if kind == 0 { (&self.kv_swa, &self.swa_cap, n_swa) } else { (&self.kv_full, &self.full_cap, N_SLOT - n_swa) }
    }
    /// what the cache would hold in memory for `n` positions without the tier, bytes
    /// bytes of one K/V record (one position of one slot, K then V)
    fn rec(&self) -> usize { REC_ELEMS * self.kvb }
    pub fn kv_exact_bytes(&self, n: usize) -> usize {
        if self.paged_decode() { return self.pg_exact_bytes(); }
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        (n_swa * n.min(EXT) + (N_SLOT - n_swa) * n) * self.rec()
    }
    /// bytes of the cache that are on disk only (read back for every token)
    pub fn kv_disk_bytes(&self, n: usize) -> usize {
        if let Some(l) = self.pg_disk_layout() {
            let n_full = N_SLOT - self.slot_kind.iter().filter(|k| k.0).count();
            return l.disk_bytes(n_full);
        }
        let Some(t) = &self.tier else { return 0 };
        if !t.on.get() { return 0; }
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        let cold = |kind: usize, w0: usize| t.lo[kind].get().saturating_sub(w0);
        (n_swa * cold(0, n.saturating_sub(EXT)) + (N_SLOT - n_swa) * cold(1, 0)) * self.rec()
    }
    /// (bytes read from the K/V file, time spent reading) since the engine was loaded
    pub fn tier_io(&self) -> (u64, std::time::Duration) {
        if let Some(d) = self.pgd().as_ref() { return (d.read_bytes.get(), d.read_time.get()); }
        self.tier.as_ref().map_or((0, Default::default()), |t| (t.read_bytes.get(), t.read_time.get()))
    }
    /// hot ring sizes (positions) and staging bytes for a context of `n` positions: together at most half of what the
    /// cache would take in memory
    fn tier_targets(&self, n: usize) -> (usize, usize, usize) {
        let c = self.kv_exact_bytes(n);
        // staging: two halves, each at least one split of the longest attention (see `step`)
        let rec = self.rec();
        let s = (((c / 16) >> 20).clamp(2, 32) << 20).max(2 * Self::split_kps(n) * rec);
        let hot = (c / 2).saturating_sub(s);
        ((n.min(EXT) * hot / c / 64 * 64).max(64), (n * hot / c / 64 * 64).max(64), s)
    }
    fn tier_foff(&self, kind: usize, i: usize, p: usize) -> u64 {
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        ((if kind == 0 { i * EXT + p % EXT } else { n_swa * EXT + i * self.max_ctx + p }) * self.rec()) as u64
    }
    /// keys per split of a decode attention over `nk` keys (the same division with and without the disk tier, so both sum
    /// the same keys in the same order)
    fn split_kps(nk: usize) -> usize { KPS_CHUNK * nk.div_ceil(KPS_CHUNK * SPLITS).max(nk.div_ceil(KPS_CHUNK * MAX_SPLIT)) }
    /// file pieces (offset, positions) that hold positions [a, b) of a slot, in position order (a sliding-window slot's
    /// file is a ring of one window)
    fn tier_pieces(&self, kind: usize, i: usize, a: usize, b: usize) -> Vec<(u64, usize)> {
        let mut v = Vec::new();
        let mut p = a;
        while p < b { let e = if kind == 0 { b.min((p / EXT + 1) * EXT) } else { b }; v.push((self.tier_foff(kind, i, p), e - p)); p = e; }
        v
    }
    /// copy one position (16 rows of HD values, `kvb` bytes each) between two cache buffers / between a cache buffer and a file record
    unsafe fn rows_copy(w: usize, src: *const u8, i: usize, cap_s: usize, idx_s: usize, dst: *mut u8, cap_d: usize, idx_d: usize) {
        for r in 0..2 * NKV { std::ptr::copy_nonoverlapping(src.add(((i * 2 * NKV + r) * cap_s + idx_s) * w), dst.add(((i * 2 * NKV + r) * cap_d + idx_d) * w), w); }
    }
    unsafe fn rows_to_rec(w: usize, src: *const u8, i: usize, cap: usize, idx: usize, rec: *mut u8) {
        for r in 0..2 * NKV { std::ptr::copy_nonoverlapping(src.add(((i * 2 * NKV + r) * cap + idx) * w), rec.add(r * w), w); }
    }
    unsafe fn rec_to_rows(w: usize, rec: *const u8, dst: *mut u8, i: usize, cap: usize, idx: usize) {
        for r in 0..2 * NKV { std::ptr::copy_nonoverlapping(rec.add(r * w), dst.add(((i * 2 * NKV + r) * cap + idx) * w), w); }
    }
    /// write positions [a, b) of every slot of a kind to the file; `idx(p)` is where position p sits in the kind's buffer now
    fn tier_write(&self, kind: usize, a: usize, b: usize, idx: impl Fn(usize) -> usize) {
        if a >= b { return; }
        let t = self.tier.as_ref().unwrap();
        let (buf, capc, nsl) = self.kind_bufs(kind);
        let (src, cap) = (buf.borrow().contents().as_ptr() as *const u8, capc.get());
        let rec = self.rec();
        let mut recs = vec![0u8; (b - a).min(2048) * rec];
        for i in 0..nsl {
            let mut p = a;
            while p < b {
                let e = b.min(p + 2048);
                for q in p..e { unsafe { Self::rows_to_rec(HD * self.kvb, src, i, cap, idx(q), recs.as_mut_ptr().add((q - p) * rec)); } }
                let mut o = 0;
                for (off, n) in self.tier_pieces(kind, i, p, e) { t.file.write_all_at(&recs[o..o + n * rec], off).expect("write the K/V file"); o += n * rec; }
                p = e;
            }
        }
    }
    /// read file pieces (offset, bytes, destination) into memory, several at a time (uncached reads; large pieces are split)
    fn tier_read(&self, jobs: &[(u64, usize, *mut u8)]) {
        let t = self.tier.as_ref().unwrap();
        let t0 = std::time::Instant::now();
        let piece = TIER_PIECE;
        let nthreads = TIER_THREADS;
        let mut parts: Vec<(u64, usize, usize)> = Vec::new();        // (file offset, bytes, destination address)
        for &(off, bytes, dst) in jobs {
            let mut o = 0;
            while o < bytes { let n = (bytes - o).min(piece); parts.push((off + o as u64, n, dst as usize + o)); o += n; }
        }
        let total: usize = parts.iter().map(|p| p.1).sum();
        let file = &t.file;
        let read = |&(off, n, dst): &(u64, usize, usize)| {
            let sl = unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, n) };
            file.read_exact_at(sl, off).expect("read the K/V file");
        };
        if parts.len() <= 1 { parts.iter().for_each(read); }
        else {
            let next = std::sync::atomic::AtomicUsize::new(0);
            let (parts, next, read) = (&parts, &next, &read);
            std::thread::scope(|sc| {
                for _ in 0..parts.len().min(nthreads) {
                    sc.spawn(move || loop {
                        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if k >= parts.len() { break; }
                        read(&parts[k]);
                    });
                }
            });
        }
        t.read_bytes.set(t.read_bytes.get() + total as u64);
        t.read_time.set(t.read_time.get() + t0.elapsed());
    }
    fn tier_wait(&self) {
        let t = self.tier.as_ref().unwrap();
        for p in t.pending.borrow_mut().iter_mut() { if let Some(cb) = p.take() { cb.waitUntilCompleted(); } }
    }
    /// Start keeping only the newest positions in memory: `n` positions are cached, in the normal layout. GPU idle.
    fn tier_enter(&self, n: usize) {
        if self.paged_mode { return self.pg_enter(n); }
        let t = self.tier.as_ref().unwrap();
        if t.on.get() || n < t.min_n { return; }
        let (hs, hf, s) = self.tier_targets(n);
        for (kind, h) in [(0usize, hs), (1usize, hf)] {
            let (buf, capc, nsl) = self.kind_bufs(kind);
            let old_cap = capc.get();
            let h = h.min(n);
            let (first, lo) = (if kind == 0 { n.saturating_sub(EXT) } else { 0 }, n - h.min(n));
            let idx_old = |p: usize| if kind == 0 { p % old_cap } else { p };
            // the file runs one split ahead of the hot ring's start, so a split boundary always lies where both have the keys
            let cold = (lo + Self::split_kps(n + 1 - first) + 64).min(n);
            self.tier_write(kind, first.max(t.filed[kind].get()), cold, idx_old);
            t.filed[kind].set(cold.max(t.filed[kind].get()));
            let nb = self.gpu.buffer(nsl * 2 * NKV * h * HD * self.kvb);
            unsafe {
                let (src, dst) = (buf.borrow().contents().as_ptr() as *const u8, nb.contents().as_ptr() as *mut u8);
                for i in 0..nsl { for p in lo.max(first)..n { Self::rows_copy(HD * self.kvb, src, i, old_cap, idx_old(p), dst, h, p % h); } }
            }
            *buf.borrow_mut() = nb;
            capc.set(h);
            t.lo[kind].set(lo); t.cold[kind].set(cold);
        }
        *t.stg.borrow_mut() = self.gpu.buffer(s);
        t.half.set(0); t.loaded.set(usize::MAX);
        t.on.set(true);
        t.next.set(n + 64);
    }
    /// Bring the whole cache back into memory in the normal layout (a prefill attends through it directly). GPU idle.
    pub fn tier_leave(&self, n: usize) {
        if self.paged_mode { return self.pg_merge(); }
        let Some(t) = &self.tier else { return };
        if !t.on.get() { return; }
        self.tier_wait();
        for kind in 0..2 {
            let (buf, capc, nsl) = self.kind_bufs(kind);
            let (h, lo) = (capc.get(), t.lo[kind].get());
            let first = if kind == 0 { n.saturating_sub(EXT) } else { 0 };
            let cap = if kind == 0 { (n.min(EXT).div_ceil(64) * 64).clamp(KV_CAP0, EXT) } else { (n.div_ceil(64) * 64).clamp(KV_CAP0, self.max_ctx) };
            let idx_new = |p: usize| if kind == 0 { p % cap } else { p };
            let nb = self.gpu.buffer(nsl * 2 * NKV * cap * HD * self.kvb);
            let (src, dst) = (buf.borrow().contents().as_ptr() as *const u8, nb.contents().as_ptr() as *mut u8);
            let rec = self.rec();
            let mut recs = vec![0u8; 2048 * rec];
            let rp = recs.as_mut_ptr();
            let cold_end = lo.max(first).min(n);
            for i in 0..nsl {
                let mut p = first;
                while p < cold_end {
                    let e = cold_end.min(p + 2048);
                    let mut o = 0;
                    let mut jobs: Vec<(u64, usize, *mut u8)> = Vec::new();
                    for (off, k) in self.tier_pieces(kind, i, p, e) { jobs.push((off, k * rec, unsafe { rp.add(o) })); o += k * rec; }
                    self.tier_read(&jobs);
                    for q in p..e { unsafe { Self::rec_to_rows(HD * self.kvb, rp.add((q - p) * rec), dst, i, cap, idx_new(q)); } }
                    p = e;
                }
                for q in cold_end..n { unsafe { Self::rows_copy(HD * self.kvb, src, i, h, q % h, dst, cap, idx_new(q)); } }
            }
            drop(recs);
            *buf.borrow_mut() = nb;
            capc.set(cap);
        }
        *t.stg.borrow_mut() = self.gpu.buffer(16384);
        t.on.set(false);
    }
    /// forget the cache (a new session)
    fn tier_reset(&self) {
        if self.paged_mode { return self.pg_merge(); }
        let Some(t) = &self.tier else { return };
        t.filed[0].set(0); t.filed[1].set(0);
        if !t.on.get() { return; }
        self.tier_wait();
        for kind in 0..2 {
            let (buf, capc, nsl) = self.kind_bufs(kind);
            *buf.borrow_mut() = self.gpu.buffer(nsl * 2 * NKV * KV_CAP0 * HD * self.kvb);
            capc.set(KV_CAP0);
        }
        *t.stg.borrow_mut() = self.gpu.buffer(16384);
        t.on.set(false);
    }
    /// Make room for the step at `pos` (positions 0..pos are cached). Nothing may be in flight on the GPU.
    pub fn gen_reserve(&self, pos: usize) {
        // paged: every page the context can reach was allocated at load, so growth is a capacity check -
        // except that --kv-disk swaps the pool for one that only holds the pages that stay resident
        if self.paged_decode() {
            assert!(pos < self.max_ctx, "context full ({} tokens)", self.max_ctx);
            if !self.pg_tier_on() { self.pg_enter(pos); }
            return;
        }
        let Some(t) = &self.tier else { self.reserve(pos + 1, true); return };
        if !t.on.get() { self.tier_enter(pos); }
        if !t.on.get() { self.reserve(pos + 1, true); return; }
        // the hot rings follow the context so memory stays at half of the cache
        self.tier_wait();
        let (hs, hf, s) = self.tier_targets(pos + 1);
        for (kind, h) in [(0usize, hs), (1usize, hf)] {
            let (buf, capc, nsl) = self.kind_bufs(kind);
            let cap = capc.get();
            if h < cap + 64 { continue; }
            let nb = self.gpu.buffer(nsl * 2 * NKV * h * HD * self.kvb);
            unsafe {
                let (src, dst) = (buf.borrow().contents().as_ptr() as *const u8, nb.contents().as_ptr() as *mut u8);
                for i in 0..nsl { for p in t.lo[kind].get()..pos { Self::rows_copy(HD * self.kvb, src, i, cap, p % cap, dst, h, p % h); } }
            }
            *buf.borrow_mut() = nb;
            capc.set(h);
        }
        if s > t.stg.borrow().length() { *t.stg.borrow_mut() = self.gpu.buffer(s); t.half.set(0); }
        t.next.set(pos + 64);
    }
    /// One decode step, committed: returns the command buffer whose completion means the step is done.
    pub fn step(&self, pos: usize, logits: bool, argmax: bool) -> CmdBuf { self.step_on(0, pos, logits, argmax) }
    pub fn step_on(&self, seq: usize, pos: usize, logits: bool, argmax: bool) -> CmdBuf {
        assert!(!self.tier_on() || seq == 0, "--kv-disk is a single-stream K/V cache");
        if self.pg_tier_on() { return self.pg_step_on(seq, pos, logits, argmax); }
        if self.sparse_on() && seq == 0 { return self.sparse_step_on(seq, pos, logits, argmax); }
        let cb = self.gpu.cmd();
        if !self.tier_on() { self.encode_step_on(seq, &cb, pos, logits, argmax); cb.commit(); return cb; }
        let t = self.tier.as_ref().unwrap();
        // Rows this step overwrites go to the file first - in fact one split earlier than that (and in batches of 16), so the
        // keys around the hot ring's start are in both places. Rows older than 32 steps are final (2 steps are in flight).
        for kind in 0..2 {
            let (_, capc, _) = self.kind_bufs(kind);
            let cap = capc.get();
            let need = (pos + 1).saturating_sub(cap);
            let lo = t.lo[kind].get().max(need);
            let done = pos.saturating_sub(32);
            let want = (lo + Self::split_kps(if kind == 0 { (pos + 1).min(EXT) } else { pos + 1 })).min(done).max(need);
            if t.cold[kind].get() < want {
                let upto = (want + 15).min(done).max(want);
                self.tier_write(kind, t.cold[kind].get().max(t.filed[kind].get()), upto, |p| p % cap);
                t.cold[kind].set(upto);
                t.filed[kind].set(upto.max(t.filed[kind].get()));
            }
            t.lo[kind].set(lo);
        }
        // Plan this step's file reads: per layer execution the splits older than its hot ring, packed into staging halves.
        // The layer's keys are divided into splits exactly as without the tier (same kps from the window start); the file
        // supplies whole splits up to a boundary b that the hot ring also reaches, so every split sums the same keys in the
        // same order as the in-memory path and the results are bit-identical.
        let rec = self.rec();
        let half_recs = t.stg.borrow().length() / 2 / rec;
        let (mut plan, mut execs) = (Vec::new(), Vec::new());
        let (mut round, mut room) = (0usize, half_recs);
        let order = tier_exec_order(logits && self.loop_cd.get() != 0.0, self.loop_cd_pass.get());
        for (exec, &slot) in order.iter().enumerate() {
            let (swa, i) = self.slot_kind[slot];
            let kind = if swa { 0 } else { 1 };
            let w0 = if swa { (pos + 1).saturating_sub(EXT) } else { 0 };
            let lo = t.lo[kind].get().max(w0);
            let nk = pos + 1 - w0;
            let kps = Self::split_kps(nk);
            let b = w0 + (lo - w0).div_ceil(kps) * kps;
            if b <= pos && b <= t.cold[kind].get().max(w0) && kps <= half_recs {
                let (mut c, mut sp) = (w0, 0usize);
                while c < b {
                    if room < kps { round += 1; room = half_recs; }
                    let ns = (room / kps).min((b - c) / kps);
                    plan.push(Chunk { exec, kind, i, c0: c, c1: c + ns * kps, round, off: (half_recs - room) * rec, sp0: sp, ns, kps });
                    c += ns * kps; sp += ns; room -= ns * kps;
                }
                let nsplit = nk.div_ceil(kps);
                execs.push(ExecPlan { b, kps, nsplit, sp0: sp, ns: nsplit - sp });
            } else {
                // (tiny hot rings in tests) no common boundary: divide the file part and the hot part separately - the same
                // keys, summed in a different grouping
                if lo > w0 && !t.unaligned.replace(true) { eprintln!("[inkling] --kv-disk: hot ring shorter than a split, sums are grouped differently from the in-memory path"); }
                let spl = |nk: usize| { let kps = KPS_CHUNK * nk.div_ceil(KPS_CHUNK * SPLITS); (kps, nk.div_ceil(kps)) };
                let (mut c, mut sp) = (w0, 0usize);
                while c < lo {
                    if room < (lo - c).min(64) { round += 1; room = half_recs; }
                    let n = room.min(lo - c);
                    let (kps, ns) = spl(n);
                    plan.push(Chunk { exec, kind, i, c0: c, c1: c + n, round, off: (half_recs - room) * rec, sp0: sp, ns, kps });
                    c += n; sp += ns; room -= n;
                }
                let (kps, ns) = spl(pos + 1 - lo);
                assert!(sp + ns <= MAX_SPLIT, "too many K/V file chunks for one layer");
                execs.push(ExecPlan { b: lo, kps, nsplit: sp + ns, sp0: sp, ns });
            }
        }
        *t.execs.borrow_mut() = execs;
        *t.plan.borrow_mut() = plan;
        t.loaded.set(usize::MAX);
        let mut cx = Cx { e: Enc::new(&cb), cb: Some(cb) };
        self.encode_step_cx(&mut cx, seq, pos, logits, argmax);
        let Cx { e, cb } = cx;
        e.end();
        let cb = cb.unwrap();
        cb.commit();
        // the next step starts in the other staging half
        let h = t.half.get();
        t.pending.borrow_mut()[h] = Some(cb.clone());
        t.half.set(h ^ 1);
        cb
    }
    /// make the staging round of chunk `k` of the plan available: switch halves if it is a new one and read it from the file
    fn tier_load(&self, cx: &mut Cx, k: usize) {
        let t = self.tier.as_ref().unwrap();
        let plan = t.plan.borrow();
        let round = plan[k].round;
        if t.loaded.get() == round { return; }
        if round > 0 {
            // hand the commands written so far to the GPU; they keep reading the half we are leaving
            let ncb = self.gpu.cmd();
            let oe = std::mem::replace(&mut cx.e, Enc::new(&ncb));
            oe.end();
            let ocb = cx.cb.replace(ncb).unwrap();
            ocb.commit();
            let h = t.half.get();
            t.pending.borrow_mut()[h] = Some(ocb);
            t.half.set(h ^ 1);
            self.bind(&cx.e);
        }
        // whatever last used this half must be finished before it is overwritten
        let h = t.half.get();
        let prev = t.pending.borrow_mut()[h].take();
        if let Some(cb) = prev { cb.waitUntilCompleted(); }
        let stg = t.stg.borrow();
        let base = unsafe { (stg.contents().as_ptr() as *mut u8).add(h * (stg.length() / 2)) };
        let mut jobs = Vec::new();
        for c in plan.iter().filter(|c| c.round == round) {
            let mut o = c.off;
            let rec = self.rec();
            for (off, n) in self.tier_pieces(c.kind, c.i, c.c0, c.c1) { jobs.push((off, n * rec, unsafe { base.add(o) })); o += n * rec; }
        }
        self.tier_read(&jobs);
        t.loaded.set(round);
    }

    // ======================================================================== disk tier of the paged cache (--kv-disk with INK_PAGED_KV)
    fn pgd(&self) -> std::cell::Ref<'_, Option<PgDiskState>> { self.pgd.borrow() }
    /// the paged disk tier is active: full-attention pages are partly in the file
    pub fn pg_tier_on(&self) -> bool { self.pgd().as_ref().is_some_and(|d| d.on.get()) }
    /// the paged disk tier's layout: pages spilled to the file, pages the pool holds, pages of the
    /// context, one page's bytes per slot and the staging shape
    pub fn pg_disk_layout(&self) -> Option<crate::pgdisk::PgLayout> {
        let d = self.pgd();
        d.as_ref().map(|d| crate::pgdisk::PgLayout {
            spilled_pages: if d.on.get() { d.res_page.get() } else { 0 },
            pool_pages: if d.on.get() { d.hold + 2 } else { d.n_pages_max },
            ctx_pages: d.n_pages_max, page_bytes: d.page_bytes, per_half: d.per_half,
        })
    }
    /// dev/test: raw bytes of one (slot, K|V, group) over the logical positions [p0, p1), in position
    /// order. Reads through whichever layout holds the cache: the dense rings, the dense disk tier's
    /// file, the page pool or the paged disk tier's file. A sliding-window slot holds one window.
    pub fn kv_rows_bytes(&self, slot: usize, which: usize, g: usize, p0: usize, p1: usize) -> Vec<u8> {
        assert!(slot < N_SLOT && which < 2 && g < NKV && p0 <= p1, "K/V row range");
        let w = HD * self.kvb;
        let (swa, i) = self.slot_kind[slot];
        let mut out = Vec::with_capacity((p1 - p0) * w);
        if self.paged_decode() {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("paged cache without a pool");
            let (class, table) = if swa { (&p.swa, &p.seqs[0].swa) } else { (&p.full, &p.seqs[0].full) };
            let dref = self.pgd();
            let spilled = !swa && dref.as_ref().is_some_and(|d| d.on.get());
            let res = dref.as_ref().map_or(0, |d| d.res_page.get());
            let mut pos = p0;
            while pos < p1 {
                let page = pos / crate::paged::KV_BLK;
                let off = pos % crate::paged::KV_BLK;
                let end = (pos - off + crate::paged::KV_BLK).min(p1);
                let n = end - pos;
                if spilled && page < res {
                    // spilled: the file holds the page block the pool had
                    let d = dref.as_ref().unwrap();
                    let at = crate::pgdisk::file_off(d.n_pages_max, d.page_bytes, i, page)
                        + ((which * NKV + g) * crate::paged::KV_BLK + off) as u64 * w as u64;
                    let mut v = vec![0u8; n * w];
                    d.file.read_exact_at(&mut v, at).expect("read the K/V file");
                    out.extend_from_slice(&v);
                } else {
                    let idx = table.index_of(page);
                    assert_eq!(table.page_of[idx], page as i64, "logical page {page} of slot {slot} is not mapped");
                    let pid = table.entries[idx];
                    out.extend_from_slice(&class.buf.read_range::<u8>(class.row(pid, i, which, g, off) * self.kvb, n * w));
                }
                pos = end;
            }
            return out;
        }
        let (kb, vb, cap) = self.kv_slot(slot);
        let buf = if swa { self.kv_swa.borrow() } else { self.kv_full.borrow() };
        // with the dense tier, positions below the hot ring's start are in the file only
        let kind = if swa { 0 } else { 1 };
        let tiered = self.tier.as_ref().is_some_and(|t| t.on.get());
        let lo = if tiered { self.tier.as_ref().unwrap().lo[kind].get().max(p0) } else { p0 };
        let cold_end = lo.min(p1);
        if cold_end > p0 {
            let t = self.tier.as_ref().unwrap();
            let at = (which * NKV + g) * w;
            for (off, n) in self.tier_pieces(kind, i, p0, cold_end) {
                let mut v = vec![0u8; n * self.rec()];
                t.file.read_exact_at(&mut v, off).unwrap_or_else(|e| panic!("read the K/V file at {off} for kind {kind} slot {i} positions {p0}..{cold_end}: {e}"));
                for r in 0..n { out.extend_from_slice(&v[r * self.rec() + at..r * self.rec() + at + w]); }
            }
        }
        let base = (if which == 0 { kb } else { vb }) as usize + g * cap as usize * HD;
        let mut pos = p0.max(lo);
        assert!(pos >= p1 || p1 - pos <= cap as usize, "K/V row range wider than the hot ring ({cap} positions)");
        while pos < p1 {
            let idx = pos % cap as usize;
            let run = (cap as usize - idx).min(p1 - pos);
            out.extend_from_slice(&buf.read_range::<u8>((base + idx * HD) * self.kvb, run * w));
            pos += run;
        }
        out
    }
    /// dev/test: the K and V bytes of one KV group's `HD` row of (slot, position). Raw record bytes
    /// (fp16: HD halves; kv8: HD bytes with the scale in the first eight), so a difference is a real one.
    pub fn kv_row_bytes(&self, slot: usize, pos: usize, g: usize) -> (Vec<u8>, Vec<u8>) {
        (self.kv_rows_bytes(slot, 0, g, pos, pos + 1), self.kv_rows_bytes(slot, 1, g, pos, pos + 1))
    }
    /// `--kv-disk`'s answer for the paged cache: the pool a resident run would hold
    fn pg_exact_bytes(&self) -> usize {
        let (n_swa, n_full) = self.paged_slots();
        let swa_pb = crate::paged::page_bytes(self.kvb);
        let full_pb = if self.kv4 { crate::kv4::KV4_PAGE_BYTES } else { swa_pb };
        crate::paged::pool_bytes_hybrid(self.max_ctx, n_swa, n_full, self.streams, crate::paged::swa_pages(self.chunk), swa_pb, full_pb)
    }
    /// write pages [from, to) of the full-attention kind to the file and release them. Their rows are
    /// final: the caller only spills pages below `pgdisk::done_page`. GPU may still be reading them (a
    /// concurrent read is fine); the pids go to the back of the free list, so a step in flight cannot
    /// have its page overwritten.
    fn pg_spill(&self, from: usize, to: usize) {
        if from >= to { return; }
        let dref = self.pgd();
        let d = dref.as_ref().expect("spill without a disk tier");
        let (pb, np, nsl) = (d.page_bytes, d.n_pages_max, d.n_slots);
        for page in from..to {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("spill without a page pool");
            let (stride, pid) = (p.full.n_pages, p.seqs[0].full.entry(page));
            assert!(p.full.pages.refs(pid) > 0, "spill of an unmapped page {page}");
            for s in 0..nsl {
                let blk = p.full.buf.read_range::<u8>((s * stride + pid as usize) * pb, pb);
                let off = crate::pgdisk::file_off(np, pb, s, page);
                d.file.write_all_at(&blk, off).expect("write the K/V file");
                crate::pgdisk::advise_dontneed(&d.file, off, pb as u64);
            }
            drop(pg);
            let mut pg = self.paged.borrow_mut();
            let p = pg.as_mut().expect("spill without a page pool");
            let pid = p.seqs[0].full.unset(page).expect("spill of a page the table does not map");
            p.full.release(pid);
        }
    }
    /// bring every full-attention page back into memory: a prefill attends through the whole history, and
    /// a fresh session starts from a full pool again. GPU idle.
    fn pg_merge(&self) {
        if !self.pg_tier_on() { return; }
        self.gpu.sync();
        let dref = self.pgd();
        let d = dref.as_ref().unwrap();
        let (pb, np, nsl, pages, res) = (d.page_bytes, d.n_pages_max, d.n_slots, d.n_pages_max, d.res_page.get());
        let (n_used, old_pages) = {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("--kv-disk without a page pool");
            (p.seqs[0].n_pos, p.full.n_pages)
        };
        let used = if n_used == 0 { 0 } else { (n_used - 1) / crate::paged::KV_BLK + 1 };
        // the resident run's layout: page p at pid p, everything above the newest page free
        let mut free = crate::paged::PageFreelist::new(pages);
        let nb = self.gpu.buffer(nsl * pages * pb);
        for page in 0..used {
            let pid = free.alloc();
            assert_eq!(pid as usize, page);
            if page >= res {
                let src = self.paged.borrow();
                let p = src.as_ref().unwrap();
                let old = p.seqs[0].full.entry(page);
                for s in 0..nsl {
                    let v = p.full.buf.read_range::<u8>((s * old_pages + old as usize) * pb, pb);
                    nb.write_range((s * pages + pid as usize) * pb, &v);
                }
            } else {
                for s in 0..nsl {
                    let mut v = vec![0u8; pb];
                    d.file.read_exact_at(&mut v, crate::pgdisk::file_off(np, pb, s, page)).expect("read the K/V file");
                    nb.write_range((s * pages + pid as usize) * pb, &v);
                }
            }
        }
        let mut pg = self.paged.borrow_mut();
        let p = pg.as_mut().unwrap();
        p.full.set_pool(nb, pages, free);
        for page in 0..used { p.seqs[0].full.set(page, page as u32); }
        p.seqs[0].full.mark_all();
        drop(pg);
        d.res_page.set(0);
        d.on.set(false);
        d.cur.set(None);
    }
    /// Start keeping only the newest pages of the full-attention kind in memory (`n` positions are cached
    /// in the normal layout). GPU idle.
    fn pg_enter(&self, n: usize) {
        {
            let dref = self.pgd();
            let Some(d) = dref.as_ref() else { return };
            if d.on.get() || n < TIER_MIN || !self.paged_decode() { return; }
            if d.hold < Self::split_kps(self.max_ctx) / crate::paged::KV_BLK + 1 {
                // rounding the resident floor up to a split would want a page whose rows are not final
                eprintln!("[inkling] --kv-disk: a {}-token context leaves too few pages to tier the paged cache", self.max_ctx);
                return;
            }
        }
        let (res, last) = {
            let dref = self.pgd();
            let d = dref.as_ref().unwrap();
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("--kv-disk without a page pool");
            (crate::pgdisk::resident_floor(n, d.hold, 0, Self::split_kps(n)),
             p.seqs[0].n_pos.saturating_sub(1) / crate::paged::KV_BLK)
        };
        {
            let dref = self.pgd();
            assert!(last + 1 - res <= dref.as_ref().unwrap().hold + 2, "the compact pool cannot hold the resident pages");
        }
        if self.sparse_on() {
            self.summarize_full_pages(0, res.max(n / crate::paged::KV_BLK), n);
        }
        self.pg_spill(0, res);
        // the pool keeps the pages [res, last] at fresh pids in order; a page that stays resident is a
        // raw byte copy per slot, a page below `res` is already in the file
        let dref = self.pgd();
        let d = dref.as_ref().unwrap();
        let (pb, nsl, pool) = (d.page_bytes, d.n_slots, d.hold + 2);
        let mut free = crate::paged::PageFreelist::new(pool);
        let nb = self.gpu.buffer(nsl * pool * pb);
        let old_pages = { self.paged.borrow().as_ref().unwrap().full.n_pages };
        for page in res..=last {
            let pid = free.alloc();
            let src = self.paged.borrow();
            let p = src.as_ref().unwrap();
            let old = p.seqs[0].full.entry(page);
            for s in 0..nsl {
                let v = p.full.buf.read_range::<u8>((s * old_pages + old as usize) * pb, pb);
                nb.write_range((s * pool + pid as usize) * pb, &v);
            }
        }
        {
            let mut pg = self.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            p.full.set_pool(nb, pool, free);
            for page in res..=last { p.seqs[0].full.set(page, (page - res) as u32); }
            p.seqs[0].full.mark_all();
        }
        d.res_page.set(res);
        d.on.set(true);
        d.cur.set(None);
        eprintln!("[inkling] --kv-disk (paged): {} of {} full-attention pages resident, {} in the K/V file ({:.0} MiB of page pool{}, staging {:.0} MiB)",
                  last + 1 - res, d.n_pages_max, res, (nsl * pool * pb) as f64 / 1048576.0,
                  if self.kv4 { " (kv4)" } else if self.kv8 { " (kv8)" } else { "" },
                  (2 * d.per_half * pb) as f64 / 1048576.0);
    }
    /// A paged decode step with the disk tier: spill what fell out of the resident window, plan the cold
    /// rounds, encode, and hand back the final command buffer. The step spans several command buffers
    /// because the staging halves are refilled from the file between the dispatches that read them.
    fn pg_step_on(&self, seq: usize, pos: usize, logits: bool, argmax: bool) -> CmdBuf {
        assert_eq!(seq, 0, "--kv-disk is a single-stream K/V cache");
        {
            let dref = self.pgd();
            let d = dref.as_ref().expect("paged disk step without a tier");
            let kps = Self::split_kps(pos + 1);            // full-attention slots: every key up to `pos`
            let floor = crate::pgdisk::resident_floor(pos, d.hold, d.res_page.get(), kps);
            assert!(floor >= d.res_page.get(), "the resident floor went back at {pos}");
            assert!(floor * crate::paged::KV_BLK <= pos, "the cold boundary is past the newest key at {pos}");
            if floor > d.res_page.get() {
                drop(dref);
                if self.sparse_on() {
                    self.summarize_full_pages(0, floor.max(pos / crate::paged::KV_BLK), pos);
                }
                self.pg_spill(self.pgd().as_ref().unwrap().res_page.get(), floor);
                let dref = self.pgd();
                dref.as_ref().unwrap().res_page.set(floor);
            } else if self.sparse_on() && pos > 0 && pos % crate::paged::KV_BLK == 0 {
                drop(dref);
                self.summarize_full_pages(0, pos / crate::paged::KV_BLK, pos);
            }
            let dref = self.pgd();
            let d = dref.as_ref().unwrap();
            let b = crate::pgdisk::cold_boundary(floor, kps);
            *d.rounds.borrow_mut() = crate::pgdisk::rounds(b / kps, kps, d.per_half);
            d.boundary.set((b, kps));
            d.cur.set(None);
        }
        let cb = self.gpu.cmd();
        let mut cx = Cx { e: Enc::new(&cb), cb: Some(cb) };
        self.encode_step_cx(&mut cx, seq, pos, logits, argmax);
        let Cx { e, cb } = cx;
        e.end();
        let cb = cb.unwrap();
        cb.commit();
        let dref = self.pgd();
        if let Some(h) = dref.as_ref().unwrap().cur.take() {
            dref.as_ref().unwrap().pending.borrow_mut()[h] = Some(cb.clone());
        }
        cb
    }
    /// Make one cold round's staging half available: hand the queued commands to the GPU, refill the half
    /// from the file with this slot's page blocks and point the cold page table at it.
    fn pg_round(&self, cx: &mut Cx, r: crate::pgdisk::Round, slot_i: usize, parity: usize) {
        let dref = self.pgd();
        let d = dref.as_ref().expect("staging without a disk tier");
        let ncb = self.gpu.cmd();
        let oe = std::mem::replace(&mut cx.e, Enc::new(&ncb));
        oe.end();
        let ocb = cx.cb.replace(ncb).unwrap();
        ocb.commit();
        if let Some(h) = d.cur.replace(Some(r.half)) { d.pending.borrow_mut()[h] = Some(ocb); }
        if let Some(cb) = d.pending.borrow_mut()[r.half].take() { cb.waitUntilCompleted(); }
        self.bind(&cx.e);
        let (pb, np, ph) = (d.page_bytes, d.n_pages_max, d.per_half);
        // a slot's consecutive pages are adjacent in the file, so one read fills the half
        let stg = d.stg.borrow();
        let base = unsafe { (stg.dev_ptr() as *mut u8).add(r.half * ph * pb) };
        let bytes = (r.page1 - r.page0) * pb;
        let dst = unsafe { std::slice::from_raw_parts_mut(base, bytes) };
        let t0 = std::time::Instant::now();
        d.file.read_exact_at(dst, crate::pgdisk::file_off(np, pb, slot_i, r.page0)).expect("read the K/V file");
        d.read_bytes.set(d.read_bytes.get() + bytes as u64);
        d.read_time.set(d.read_time.get() + t0.elapsed());
        let pt = d.tabs[parity].dev_ptr() as *mut u32;
        for page in r.page0..r.page1 {
            unsafe { *pt.add(page) = (r.half * ph + page - r.page0) as u32 };
        }
    }

    // ======================================================================== paged sparse full-attention (Quest summaries + disk-tier skipping)
    /// Whether paged sparse full-attention (`--sparse-topk K`) is enabled.
    pub fn sparse_on(&self) -> bool { self.sparse.borrow().is_some() }

    /// Telemetry for paged sparse + `--kv-disk` (`ikv`) interaction: `(cold_pages_read, cold_pages_skipped)`.
    pub fn sparse_disk_stats(&self) -> (u64, u64) {
        self.sparse.borrow().as_ref().map_or((0, 0), |s| (s.disk_pages_read.get(), s.disk_pages_skipped.get()))
    }

    /// Build always-resident Quest min/max summaries for complete full-attention pages `[summarized_to .. upto_pages)`.
    /// Called after prefill, at decode page boundaries, and before `pg_spill` moves cold pages to disk.
    fn summarize_full_pages(&self, seq: usize, upto_pages: usize, n_pos: usize) {
        let (page0, n_todo, max_pages, n_slots) = {
            let sref = self.sparse.borrow();
            let Some(st) = sref.as_ref() else { return };
            let prev = st.summarized_to.get();
            let end = upto_pages.min(st.max_pages);
            if end <= prev { return; }
            (prev, end - prev, st.max_pages, st.n_slots)
        };
        self.gpu.sync();
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("sparse summary without paged pool");
            let sref = self.sparse.borrow();
            let st = sref.as_ref().unwrap();
            e.buf(&p.full.buf, 0, 3);
            e.buf(&p.tables[0], p.seqs[seq].full.off * 4, 8);
            e.buf(&st.sum_buf, 0, 9);
            e.pso(&self.gpu.pso("k_summarize_full_pages"));
            for slot_i in 0..n_slots {
                let a = QuestSumArgs {
                    n_pages: p.full.n_pages as u32,
                    max_pages: max_pages as u32,
                    slot: slot_i as u32,
                    pt_wrap: p.seqs[seq].full.wrap,
                    page0: page0 as u32,
                    n_todo: n_todo as u32,
                    n_pos: n_pos as u32,
                    is_kv4: self.kv4 as u32,
                };
                e.bytes(&a, 5);
                e.dispatch((n_todo, NKV, 1), 128);
            }
        }
        e.unbind(3);
        e.unbind(8);
        e.unbind(9);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        if let Some(st) = self.sparse.borrow().as_ref() {
            st.summarized_to.set(page0 + n_todo);
        }
    }

    /// Resident paged decode step with sparse Quest page selection (owns `Cx.cb` so `layer()` can flush & read scores).
    fn sparse_step_on(&self, seq: usize, pos: usize, logits: bool, argmax: bool) -> CmdBuf {
        if pos > 0 && pos % crate::paged::KV_BLK == 0 {
            self.summarize_full_pages(seq, pos / crate::paged::KV_BLK, pos);
        }
        let cb = self.gpu.cmd();
        let mut cx = Cx { e: Enc::new(&cb), cb: Some(cb) };
        self.encode_step_cx(&mut cx, seq, pos, logits, argmax);
        let Cx { e, cb } = cx;
        e.end();
        let cb = cb.unwrap();
        cb.commit();
        cb
    }

    /// Score candidate full-attention pages `[c0..c1)` on GPU with Quest bounds, sync, select top-K,
    /// and write the sorted selected logical pages into `sparse.sel_buf`.
    fn sparse_score_and_select(&self, cx: &mut Cx, slot_i: usize, total_pages: usize, q_off: u32, qclip_w: u32, tau: f32) -> Vec<u32> {
        let (cfg, max_pages, c0, c1) = {
            let sref = self.sparse.borrow();
            let st = sref.as_ref().expect("sparse_score_and_select without SparseState");
            let (c0, c1) = st.cfg.candidate_range(total_pages).expect("candidate_range");
            (st.cfg, st.max_pages, c0, c1)
        };
        let n_cand = c1 - c0;
        {
            let e = &cx.e;
            let sref = self.sparse.borrow();
            let st = sref.as_ref().unwrap();
            let qa = QuestScoreArgs {
                slot: slot_i as u32,
                max_pages: max_pages as u32,
                cand_start: c0 as u32,
                n_cand: n_cand as u32,
                q_off,
                qclip_w,
                is_kv4: self.kv4 as u32,
                pad: 0,
                tau,
                pad1: [0; 3],
            };
            e.buf(&st.sum_buf, 0, 8);
            e.buf(&st.scores_buf, 0, 9);
            self.go(e, C_ATTN, "k_score_pages_quest", &qa, (n_cand, NKV, 1), 128);
            e.unbind(8);
            e.unbind(9);
        }
        // Flush current command buffer to read back the tiny (n_cand * NKV * 4 B) score array from pinned RAM.
        let ncb = self.gpu.cmd();
        let oe = std::mem::replace(&mut cx.e, Enc::new(&ncb));
        oe.end();
        let ocb = cx.cb.replace(ncb).unwrap();
        ocb.commit();
        ocb.waitUntilCompleted();
        self.bind(&cx.e);

        let sel = {
            let sref = self.sparse.borrow();
            let st = sref.as_ref().unwrap();
            let raw = unsafe { std::slice::from_raw_parts(st.scores_buf.dev_ptr() as *const f32, n_cand * NKV) };
            let mut cand_scores = Vec::with_capacity(n_cand);
            for ci in 0..n_cand {
                let mut mx = f32::NEG_INFINITY;
                for g in 0..NKV { mx = mx.max(raw[ci * NKV + g]); }
                cand_scores.push(mx);
            }
            let sel = crate::sparse::select_pages(total_pages, cfg, &cand_scores);
            let dst = unsafe { std::slice::from_raw_parts_mut(st.sel_buf.dev_ptr() as *mut u32, sel.len()) };
            dst.copy_from_slice(&sel);
            sel
        };
        sel
    }

    /// Stage ONLY the selected cold pages `cold_sel[r.sel0..r.sel1]` from `--kv-disk` into staging half `r.half`,
    /// skipping all unselected cold pages on disk.
    fn pg_sparse_round(&self, cx: &mut Cx, r: crate::sparse::SparseDiskRound, cold_sel: &[u32], slot_i: usize, parity: usize) {
        let dref = self.pgd();
        let d = dref.as_ref().expect("sparse staging without a disk tier");
        let ncb = self.gpu.cmd();
        let oe = std::mem::replace(&mut cx.e, Enc::new(&ncb));
        oe.end();
        let ocb = cx.cb.replace(ncb).unwrap();
        ocb.commit();
        if let Some(h) = d.cur.replace(Some(r.half)) { d.pending.borrow_mut()[h] = Some(ocb); }
        if let Some(cb) = d.pending.borrow_mut()[r.half].take() { cb.waitUntilCompleted(); }
        self.bind(&cx.e);
        let (pb, np, ph) = (d.page_bytes, d.n_pages_max, d.per_half);
        let stg = d.stg.borrow();
        let pt = d.tabs[parity].dev_ptr() as *mut u32;
        let t0 = std::time::Instant::now();
        let mut total_bytes = 0usize;
        for (local_i, &logical_page) in cold_sel[r.sel0..r.sel1].iter().enumerate() {
            let spid = r.half * ph + local_i;
            let dst = unsafe { std::slice::from_raw_parts_mut((stg.dev_ptr() as *mut u8).add(spid * pb), pb) };
            d.file.read_exact_at(dst, crate::pgdisk::file_off(np, pb, slot_i, logical_page as usize)).expect("read sparse K/V page");
            unsafe { *pt.add(logical_page as usize) = spid as u32; }
            total_bytes += pb;
        }
        d.read_bytes.set(d.read_bytes.get() + total_bytes as u64);
        d.read_time.set(d.read_time.get() + t0.elapsed());
    }

    // ======================================================================== dev: key eviction experiments
    pub fn qcap_alloc(&self, n: usize) {
        assert!(self.hgemm, "query capture (qcap) needs the fp16 attention path (hatt); this build runs the fp32 path");
        self.assert_dense_kv("query capture (qcap)");
        let nf = self.slot_kind.iter().filter(|k| !k.0).count();
        *self.qcap.borrow_mut() = Some((self.gpu.buffer(nf * n * (NH * HD / 2 + NH) * 4), n));
    }
    /// conv state and sliding-window K/V, to rerun the same decode steps; every layout (dense or
    /// paged, fp16 or kv8). A paged snapshot also carries its page-table meta blob (see `KvSnapshot`).
    pub fn snapshot(&self) -> KvSnapshot {
        assert!(!self.tier_on(), "the K/V snapshot needs the whole cache in memory (--kv-disk keeps part of it in a file)");
        let cs = unsafe { std::slice::from_raw_parts(self.cs.contents().as_ptr() as *const u8, self.cs.length()).to_vec() };
        let (kv, meta) = if self.paged_decode() {
            self.paged_snapshot()
        } else {
            (self.kv_swa.borrow().read_range::<u8>(0, self.kv_swa.borrow().length()), Vec::new())
        };
        KvSnapshot { cs, kv, meta }
    }
    /// put a snapshot back. Like the dense snapshot, the full-attention rows below the snapshot's
    /// position are not part of it: they must still be in the pool (nothing cleared it in between).
    pub fn restore(&self, s: &KvSnapshot) {
        assert!(!self.tier_on(), "the K/V snapshot needs the whole cache in memory (--kv-disk keeps part of it in a file)");
        unsafe { std::ptr::copy_nonoverlapping(s.cs.as_ptr(), self.cs.contents().as_ptr() as *mut u8, s.cs.len()); }
        if !self.paged_decode() {
            assert!(s.meta.is_empty(), "a paged snapshot cannot be restored into the dense rings");
            let kv = self.kv_swa.borrow();
            assert_eq!(s.kv.len(), kv.length(), "dense K/V snapshot width");
            unsafe { std::ptr::copy_nonoverlapping(s.kv.as_ptr(), kv.contents().as_ptr() as *mut u8, s.kv.len()); }
            return;
        }
        assert!(!s.meta.is_empty(), "a paged K/V snapshot carries the page-table meta blob");
        let meta = crate::kvsnap::Meta::decode(&s.meta);
        let pb = crate::paged::page_bytes(self.kvb);
        let pids = {
            let mut pg = self.paged.borrow_mut();
            let p = pg.as_mut().expect("paged restore without a page pool");
            let pids = meta.apply(p);
            assert_eq!(pids.len() * p.swa.n_slots * pb, s.kv.len(), "paged K/V snapshot payload width");
            pids
        };
        {
            let pg = self.paged.borrow();
            let p = pg.as_ref().unwrap();
            let mut at = 0;
            for pid in pids {
                for slot in 0..p.swa.n_slots {
                    p.swa.buf.write_range((slot * p.swa.n_pages + pid as usize) * pb, &s.kv[at..at + pb]);
                    at += pb;
                }
            }
        }
        // every restored entry, both step parities
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        for seq in 0..self.streams { self.paged_write_dirty(&e, seq, 0); self.paged_write_dirty(&e, seq, 1); }
        e.unbind(3);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
    }
    /// the sliding-window pages of every stream as raw blocks, plus the page-table meta blob
    fn paged_snapshot(&self) -> (Vec<u8>, Vec<u8>) {
        let pg = self.paged.borrow();
        let p = pg.as_ref().expect("paged snapshot without a page pool");
        let meta = crate::kvsnap::capture(p);
        let pb = crate::paged::page_bytes(self.kvb);
        let mut kv = Vec::with_capacity(meta.page_count() * p.swa.n_slots * pb);
        for s in &p.seqs {
            for &pid in s.swa.entries.iter().filter(|&&pid| pid != crate::paged::INVALID) {
                for slot in 0..p.swa.n_slots {
                    kv.extend_from_slice(&p.swa.buf.read_range::<u8>((slot * p.swa.n_pages + pid as usize) * pb, pb));
                }
            }
        }
        (kv, meta.encode())
    }
    /// Score every far key (older than one window at context `n`) of the full-attention slots by the attention it received
    /// from a sample of the prompt's own queries, keep the best `keep` share per (slot, group) and optionally one summary
    /// key (mean of the evicted keys and values, score bias ln(count)). Returns (far keys, kept per group).
    pub fn prune_build(&self, n: usize, keep: f64, use_sum: bool, nq: usize, mode: &str) -> (usize, usize) {
        assert!(self.hgemm, "key pruning needs the fp16 attention path and its query capture (hatt); this build runs the fp32 path");
        self.assert_dense_kv("key pruning");
        assert!(!self.kv8 && !self.tier_on() && n > EXT);
        let qc = self.qcap.borrow();
        let (qbuf, ncap) = qc.as_ref().expect("qcap_alloc + prefill first");
        let r0 = n - EXT;
        let f = ((r0 as f64 * keep).round() as usize).min(r0);
        let rows = f + 1;
        let nf = self.slot_kind.iter().filter(|k| !k.0).count();
        let bag = self.gpu.buffer(nf * 2 * NKV * rows * HD * 2);
        let lut: Vec<f32> = (0..65536u32).map(|h| { let sg = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 }; let e = ((h >> 10) & 31) as i32; let m = (h & 1023) as f32;
            if e == 0 { sg * m * 2f32.powi(-24) } else if e == 31 { 0.0 } else { sg * (1.0 + m / 1024.0) * 2f32.powi(e - 15) } }).collect();
        let f2h = |v: f32| -> u16 { let bits = v.to_bits(); let sign = ((bits >> 16) & 0x8000) as u16; let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            if v == 0.0 || exp <= 0 { sign } else { let mant = (bits >> 13) & 0x3ff; let rem = bits & 0x1fff;
                let mut h = ((exp as u32) << 10 | mant) + if rem > 0x1000 || (rem == 0x1000 && mant & 1 == 1) { 1 } else { 0 }; if h >= 0x7c00 { h = 0x7bff; } sign | h as u16 } };
        let cap = self.full_cap.get();
        let (kvp, qp, bp) = (self.kv_full.borrow().contents().as_ptr() as usize, qbuf.contents().as_ptr() as usize, bag.contents().as_ptr() as usize);
        let per = ncap * (NH * HD / 2 + NH) * 4;
        // sampled query positions: spread over the context, denser at the end
        let mut qpos: Vec<usize> = (0..nq).map(|i| (n - 1) - i * (n - 1) / nq.max(1)).collect();
        qpos.dedup();
        let tasks: Vec<(usize, usize)> = (0..nf).flat_map(|fi| (0..NKV).map(move |g| (fi, g))).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let (lut, qpos, tasks, f2h) = (&lut, &qpos, &tasks, &f2h);
        std::thread::scope(|sc| {
            for _ in 0..8 { sc.spawn(|| loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if k >= tasks.len() { break; }
                let (fi, g) = tasks[k];
                let row = |kv: usize, j: usize| unsafe { std::slice::from_raw_parts((kvp as *const u16).add(((fi * 2 + kv) * NKV + g) * cap * HD + j * HD), HD) };
                let keys: Vec<f32> = (0..n).flat_map(|j| row(0, j).iter().map(|&h| lut[h as usize])).collect();
                let mut imp = vec![0f32; n];
                let mut sc_ = vec![0f32; n];
                for &t in qpos.iter() { for hh in 0..3 {
                    let h = g * 3 + hh;
                    let q: Vec<f32> = unsafe { std::slice::from_raw_parts((qp + fi * per) as *const u16, ncap * NH * HD) }[(t * NH + h) * HD..(t * NH + h + 1) * HD].iter().map(|&x| lut[x as usize]).collect();
                    let sink = unsafe { *((qp + fi * per + ncap * NH * HD * 2) as *const f32).add(t * NH + h) };
                    let mut m = sink;
                    for j in 0..=t {
                        let kr = &keys[j * HD..(j + 1) * HD];
                        let mut a = [0f32; 8];
                        for c in (0..HD).step_by(8) { for u in 0..8 { a[u] += q[c + u] * kr[c + u]; } }
                        let s = a.iter().sum::<f32>();
                        sc_[j] = s; if s > m { m = s; }
                    }
                    let mut z = (sink - m).exp();
                    for j in 0..=t { sc_[j] = (sc_[j] - m).exp(); z += sc_[j]; }
                    match mode {
                        "max" => for j in 0..=t { let p = sc_[j] / z; if p > imp[j] { imp[j] = p; } },
                        // only what a key received while it was inside one window of the query / only from further away
                        "near" => for j in t.saturating_sub(EXT - 1)..=t { imp[j] += sc_[j] / z; },
                        "far" => for j in 0..=t.saturating_sub(EXT) { imp[j] += sc_[j] / z; },
                        _ => for j in 0..=t { imp[j] += sc_[j] / z; },
                    }
                } }
                if mode == "rand" { for (j, x) in imp.iter_mut().enumerate() { *x = ((j as u64 * 0x9E3779B97F4A7C15 + (k as u64) * 0xD1B54A32D192ED03) >> 40) as f32; } }
                let mut order: Vec<usize> = (0..r0).collect();
                order.sort_by(|&a, &b| imp[b].partial_cmp(&imp[a]).unwrap());
                let mut kept: Vec<usize> = order[..f].to_vec();
                kept.sort();
                let out = |kv: usize, r: usize| unsafe { std::slice::from_raw_parts_mut((bp as *mut u16).add(((fi * 2 + kv) * NKV + g) * rows * HD + r * HD), HD) };
                for kv in 0..2 {
                    for (r, &j) in kept.iter().enumerate() { out(kv, r).copy_from_slice(row(kv, j)); }
                    let mut mean = vec![0f64; HD];
                    for &j in &order[f..] { for (mm, &h) in mean.iter_mut().zip(row(kv, j)) { *mm += lut[h as usize] as f64; } }
                    let cnt = (r0 - f).max(1) as f64;
                    for (o, mm) in out(kv, f).iter_mut().zip(&mean) { *o = f2h((*mm / cnt) as f32); }
                }
            }); }
        });
        drop(qc);
        *self.prune.borrow_mut() = Some(Prune { bag, rows, r0, lastbias: ((r0 - f).max(1) as f32).ln(), use_sum: use_sum && r0 > f });
        (r0, f)
    }
    /// dev: how peaked is full attention? After a prefill of `n` tokens in one chunk (tail mode off) the arena still
    /// holds the last layer's prepared queries. For the last `nq` query tokens and every head: how many of its keys
    /// score within `margin` logits of the best one (keys further down contribute less than e^-margin of it).
    /// Relative bias is ignored (it only exists within 1024 tokens). Returns per margin the mean fraction of keys
    /// that are within it, and the worst head's fraction. Reads the cache through `kv_rows_bytes`, so it covers
    /// fp16 and kv8 records, the dense rings and the page pool alike.
    pub fn kv_screen(&self, n: usize, nq: usize, margins: &[f32]) -> Vec<(f32, f64, f64)> {
        assert!(nq > 0 && nq <= n && n <= self.chunk, "kvscreen reads the prepared queries of one prefill chunk");
        let b = self.ba.get();
        assert!(n <= b.cap, "kvscreen: the batch arena does not hold {n} token rows");
        let slot = N_PHYS - 1;
        assert!(!self.slot_kind[slot].0, "last layer is expected to be a full-attention layer");
        let mut within = vec![(0.0f64, 0.0f64); margins.len()];
        let mut cnt = 0usize;
        for g in 0..NKV {
            let keys = crate::kvrec::rows_to_f32_vec(&self.kv_rows_bytes(slot, 0, g, 0, n), self.kvb, HD);
            for t in n - nq..n { for hh in 0..3 {
                let h = g * 3 + hh;
                let (q, sink) = self.prepared_q(t, h);
                let sc: Vec<f32> = (0..=t).map(|j| {
                    let k = &keys[j * HD..(j + 1) * HD];
                    let mut a = [0f32; 8];
                    for c in (0..HD).step_by(8) { for u in 0..8 { a[u] += q[c + u] * k[c + u]; } }
                    a.iter().sum::<f32>()
                }).collect();
                let m = sc.iter().cloned().fold(sink, f32::max);
                for (i, &mg) in margins.iter().enumerate() {
                    let f = sc.iter().filter(|&&x| x > m - mg).count() as f64 / sc.len() as f64;
                    within[i].0 += f; within[i].1 = within[i].1.max(f);
                }
                cnt += 1;
            } }
        }
        margins.iter().zip(within).map(|(&m, (s, w))| (m, s / cnt as f64, w)).collect()
    }
    /// dev: the prepared query vector of head `head` (0..NH) at arena row `t` of the last prefill chunk,
    /// and that head's logit sink. Half rows on the fp16 attention path, f32 on the fallback.
    pub fn prepared_q(&self, t: usize, head: usize) -> (Vec<f32>, f32) {
        let b = self.ba.get();
        assert!(t < b.cap && head < NH, "prepared query {t}/{head} outside the batch arena");
        let act = self.act.borrow();
        let base = act.contents().as_ptr();
        let elem = (t * NH + head) * HD;
        let q = if self.hgemm {
            let p = unsafe { (base as *const u16).add(b.qp as usize * 2 + elem) };
            (0..HD).map(|d| crate::kvrec::f16_to_f32(unsafe { *p.add(d) })).collect()
        } else {
            unsafe { std::slice::from_raw_parts((base as *const f32).add(b.qp as usize + elem), HD) }.to_vec()
        };
        let sink = unsafe { *((base as *const f32).add(b.sink as usize + t * NH + head)) };
        (q, sink)
    }
    /// dev: raw bytes of the K/V cache holding real keys after `n` positions: (sliding-window, full-attention),
    /// per slot, K then V, group by group, in position order. Every record width and layout.
    pub fn kv_dump(&self, n: usize) -> (Vec<u8>, Vec<u8>) {
        assert!(n <= self.kv_capacity(), "kvdump: {n} positions are not cached");
        let (mut swa, mut full) = (Vec::new(), Vec::new());
        for slot in 0..N_SLOT {
            let (is_swa, _) = self.slot_kind[slot];
            let p0 = if is_swa { n.saturating_sub(EXT) } else { 0 };
            for which in 0..2 { for g in 0..NKV {
                let rows = self.kv_rows_bytes(slot, which, g, p0, n);
                if is_swa { swa.extend_from_slice(&rows); } else { full.extend_from_slice(&rows); }
            } }
        }
        (swa, full)
    }

    pub fn reset(&self) {
        // the disk tier first: a spill has to go back to a full pool before the pool forgets its tables
        self.tier_reset();
        // paged: the next prefill maps every page it reads, so the pool only has to forget its tables
        if let Some(p) = self.paged.borrow_mut().as_mut() {
            self.gpu.sync();
            p.clear();
        }
        if let Some(st) = self.sparse.borrow().as_ref() {
            st.summarized_to.set(0);
            st.disk_pages_read.set(0);
            st.disk_pages_skipped.set(0);
        }
        unsafe { std::ptr::write_bytes(self.cs.contents().as_ptr() as *mut u8, 0, self.cs.length()); }
        for m in self.embd_overrides.borrow_mut().iter_mut() { m.clear(); }
        for st in self.stream_think.borrow_mut().iter_mut() { *st = (0, false); }
        unsafe { std::ptr::write_bytes(self.qualia_think_state.contents().as_ptr() as *mut u8, 0, self.qualia_think_state.length()); }
        self.dspark_reset(None);
    }

    /// Register per-position raw vision embeddings for stream `seq` (injected without `tok_norm` during prefill).
    pub fn set_embd_overrides(&self, seq: usize, overrides: &[(usize, Vec<f32>)]) {
        assert!(seq < self.streams, "stream {seq} of {}", self.streams);
        let mut maps = self.embd_overrides.borrow_mut();
        let m = &mut maps[seq];
        for (pos, v) in overrides {
            assert_eq!(v.len(), E, "vision embedding dim {} != model E={E}", v.len());
            m.insert(*pos, v.clone());
        }
    }

    /// Register a contiguous block of vision embeddings starting at `pos0` for stream `seq`.
    pub fn set_embd_override_block(&self, seq: usize, pos0: usize, flat_embds: &[f32], n_tokens: usize) {
        assert!(seq < self.streams, "stream {seq} of {}", self.streams);
        assert_eq!(flat_embds.len(), n_tokens * E, "vision embedding block size mismatch");
        let mut maps = self.embd_overrides.borrow_mut();
        let m = &mut maps[seq];
        for i in 0..n_tokens {
            m.insert(pos0 + i, flat_embds[i * E..(i + 1) * E].to_vec());
        }
    }

    /// Clear all registered vision embedding overrides for stream `seq`.
    pub fn clear_embd_overrides(&self, seq: usize) {
        if seq < self.streams {
            self.embd_overrides.borrow_mut()[seq].clear();
        }
    }

    /// True if stream `seq` has any registered vision embedding overrides.
    pub fn has_embd_overrides(&self, seq: usize) -> bool {
        seq < self.streams && !self.embd_overrides.borrow()[seq].is_empty()
    }

    /// Apply any registered vision embedding overrides for `(seq, p0, len, local_t0)` into `A[out_off]`.
    fn apply_embd_overrides(&self, e: &Enc, out_off: u32, spans: &[(usize, usize, usize, usize)]) {
        let mut rows: Vec<u32> = Vec::new();
        let mut flat: Vec<f32> = Vec::new();
        {
            let maps = self.embd_overrides.borrow();
            for &(seq, p0, len, local_t0) in spans {
                let m = &maps[seq];
                if m.is_empty() { continue; }
                for dt in 0..len {
                    if let Some(v) = m.get(&(p0 + dt)) {
                        rows.push((local_t0 + dt) as u32);
                        flat.extend_from_slice(v);
                    }
                }
            }
        }
        if rows.is_empty() { return; }
        let n_ovr = rows.len();
        let embd_bytes = flat.len() * 4;
        let row_bytes = rows.len() * 4;
        // Ensure prior GPU work finished before reusing the shared staging buffers.
        self.gpu.sync();
        let mut slot = self.embd_ovr_buf.borrow_mut();
        let need_alloc = match slot.as_ref() {
            Some((eb, rb)) => eb.length() < embd_bytes || rb.length() < row_bytes,
            None => true,
        };
        if need_alloc {
            let eb = self.gpu.buffer(embd_bytes.max(64 * E * 4));
            let rb = self.gpu.buffer(row_bytes.max(64 * 4));
            *slot = Some((eb, rb));
        }
        let (eb, rb) = slot.as_ref().unwrap();
        eb.write_range(0, &flat);
        rb.write_range(0, &rows);
        let a = EmbedOvrArgs { out_off, n_ovr: n_ovr as u32, dim: E as u32, pad: 0 };
        e.buf(eb, 0, 8);
        e.buf(rb, 0, 9);
        self.go(e, C_EMBED, "k_embed_override", &a, (E.div_ceil(256), n_ovr, 1), 256);
        e.unbind(8);
        e.unbind(9);
    }

    /// Clear one stream: its pages, page tables and conv state; the other streams are untouched.
    /// Nothing may be in flight on the GPU.
    pub fn reset_stream(&self, seq: usize) {
        assert!(seq < self.streams, "stream {seq} of {}", self.streams);
        self.clear_embd_overrides(seq);
        self.stream_think.borrow_mut()[seq] = (0, false);
        unsafe { *(self.qualia_think_state.contents().as_ptr() as *mut u32).add(seq) = 0; }
        self.dspark_reset(Some(seq));
        if seq == 0 {
            self.tier_reset();
            if let Some(st) = self.sparse.borrow().as_ref() {
                st.summarized_to.set(0);
                st.disk_pages_read.set(0);
                st.disk_pages_skipped.set(0);
            }
        }
        if self.paged_decode() {
            self.gpu.sync();
            let mut pg = self.paged.borrow_mut();
            pg.as_mut().expect("paged pool").clear_seq(seq);
        }
        let (lo, n) = ((seq * N_SLOT * NCH * 3) as usize, N_SLOT * NCH * 3);
        unsafe {
            let p = (self.cs.contents().as_ptr() as *mut u8).add(lo * 4);
            std::ptr::write_bytes(p, 0, n * 4);
        }
    }

    fn tok_base(&self, seq: usize) -> usize {
        assert!(seq < self.streams, "stream {seq} of {}", self.streams);
        seq * (self.max_ctx + 8)
    }
    pub fn set_tokens(&self, start: usize, toks: &[u32]) { self.set_tokens_on(0, start, toks) }
    pub fn set_tokens_on(&self, seq: usize, start: usize, toks: &[u32]) {
        {
            let mut st = self.stream_think.borrow_mut();
            if start < st[seq].0 {
                st[seq] = (0, false);
            }
        }
        let start = self.tok_base(seq) + start;
        let p = self.toks.contents().as_ptr() as *mut i32;
        for (i, &t) in toks.iter().enumerate() { unsafe { *p.add(start + i) = t as i32; } }
    }
    pub fn arena(&self, off: u32, n: usize) -> Vec<f32> {
        unsafe { std::slice::from_raw_parts((self.act.borrow().contents().as_ptr() as *const f32).add(off as usize), n).to_vec() }
    }
    /// expert ids chosen by each of the 48 layer executions of the last decode step
    pub fn routes(&self) -> Vec<[u8; TOPK]> {
        let v = self.arena(self.ar.sel_log, 48 * 16);
        (0..48).map(|l| { let mut r = [0u8; TOPK]; for k in 0..TOPK { r[k] = v[l * 16 + k] as u8; } r }).collect()
    }
    /// dev: MoE tiles of the last prefilled layer: per width class (128, 64, 32) the per-tile token counts
    pub fn moe_tiles(&self) -> [Vec<u32>; NTC] {
        let a = self.act.borrow().contents().as_ptr() as *const u32;
        let cls = |c: usize| unsafe {
            let n = *a.add(self.ba.get().ind as usize + c * 4) as usize;
            (0..n).map(|i| *a.add(self.ba.get().tl[c] as usize + i * 4 + 2)).collect::<Vec<u32>>()
        };
        [cls(0), cls(1)]
    }
    /// The register epilogues of the fp16 kernels assume how the tensor ops spread their accumulators over threads
    /// (see the comment above k_gemm_sg in prefill.metal).
    fn layout_ok(&self) -> bool {
        {
            let out_off = self.ba.get().yd;
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind(&e);
            e.pso(&self.gpu.pso("k_layout_sg")); e.bytes(&out_off, 5);
            e.dispatch((1, 1, 1), 32);
            e.end(); cb.commit(); cb.waitUntilCompleted();
            let o = unsafe { std::slice::from_raw_parts((self.act.borrow().contents().as_ptr() as *const i32).add(out_off as usize), 32 * 64) };
            for t in 0..32 {
                if o[t * 64 + 63] != 32 { return false; }
                let rt = |i: usize| (o[t * 64 + i] >> 16, o[t * 64 + i] & 0xffff);
                for q in 0..8 {
                    let (r0, t0) = rt(4 * q);
                    if o[t * 64 + 4 * q] < 0 || r0 % 4 != 0 || t0 >= 16 { return false; }
                    for e in 1..4 { if rt(4 * q + e) != (r0 + e as i32, t0) { return false; } }
                    if q < 4 && (r0 >= 32 || rt(4 * q + 16) != (r0 + 32, t0)) { return false; }
                }
            }
        }
        // attention P.V accumulators: 16 per thread, quads of 4 consecutive dims of one query row
        {
            let out_off = self.ba.get().yd;
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind(&e);
            e.pso(&self.gpu.pso("k_layout_att")); e.bytes(&out_off, 5);
            e.dispatch((1, 1, 1), 256);
            e.end(); cb.commit(); cb.waitUntilCompleted();
            let o = unsafe { std::slice::from_raw_parts((self.act.borrow().contents().as_ptr() as *const i32).add(out_off as usize), 256 * 64) };
            for t in 0..256 {
                if o[t * 64 + 63] != 16 { return false; }
                for q in 0..4 {
                    let (d0, r0) = (o[t * 64 + 4 * q] >> 16, o[t * 64 + 4 * q] & 0xffff);
                    if o[t * 64 + 4 * q] < 0 || d0 % 4 != 0 { return false; }
                    for e in 1..4 { if o[t * 64 + 4 * q + e] != ((d0 + e as i32) << 16 | r0) { return false; } }
                }
            }
        }
        true
    }
    pub fn token_at(&self, i: usize) -> u32 { self.token_at_on(0, i) }
    pub fn token_at_on(&self, seq: usize, i: usize) -> u32 {
        let i = self.tok_base(seq) + i;
        // `contents_ro_range` returns the base of the host shadow; the value lives at index i
        let t = &self.toks;
        let p = t.contents_ro_range(i * 4, 4);
        unsafe { *((p.as_ptr() as *const u8).add(i * 4) as *const i32) as u32 }
    }
    /// Direct 4-byte device read of one emitted token (safe across back-to-back pipelined steps
    /// without clearing `dirty_down` on unread adjacent token slots).
    pub fn read_token_dev_on(&self, seq: usize, i: usize) -> u32 {
        let idx = self.tok_base(seq) + i;
        self.toks.read_range::<i32>(idx * 4, 1)[0] as u32
    }
    pub fn logits(&self) -> &[f32] {
        // ROCm: pull only the logits range out of the arena (a whole-buffer sync would copy 4.5 MiB
        // and re-upload it on the next launch, and the sampler reads this every token)
        let a = self.act.borrow();
        let off = self.ar.logits as usize * 4;
        let p = a.contents_ro_range(off, self.n_vocab * 4);
        unsafe { std::slice::from_raw_parts((p.as_ptr() as *const f32).add(self.ar.logits as usize), self.n_vocab) }
    }


    /// micro-benchmark a MoE-down variant over all layers' down experts (random-ish expert picks)
    pub fn kbench_down(&self, name: &str, rows_per_tg: usize, tg_threads: usize, only_type: u32) -> f64 {
        let ar = self.ar;
        // synthetic act + selection
        let a = self.act.borrow().contents().as_ptr() as *mut f32;
        unsafe {
            for i in 0..TOPK * FF { *a.add(ar.act as usize + i) = ((i * 7919) % 1000) as f32 / 1000.0 - 0.5; }
            for k in 0..TOPK { *a.add(ar.sel as usize + TOPK + k) = 0.125; }
        }
        let mut best = f64::MAX;
        for rep in 0..4 {
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind(&e);
            let mut bytes = 0usize;
            let mut sels = Vec::new();
            for l in 0..N_PHYS {
                if only_type != 0 && self.layers[l].dn.ty != only_type { continue; }
                for it in 0..4 {
                    let dn = &self.layers[l].dn;
                    let ma = MoeArgs { sel_off: ar.logits + 100000 + ((l * 4 + it) as u32 % 32) * 16, act_off: ar.act, out_off: Arena::vec(2), res_off: Arena::vec(3) as i32,
                                       dn_lo: dn.off as u32, dn_hi: (dn.off >> 32) as u32, dn_expert_bytes: dn.expert_bytes as u32,
                                       dn_row_bytes: dn.row_bytes, dn_type: dn.ty, ..Default::default() };
                    sels.push(ma.sel_off);
                    e.pso(&self.gpu.pso(name));
                    e.bytes(&ma, 5);
                    e.dispatch((E / rows_per_tg, 1, 1), tg_threads);
                    e.barrier();
                    bytes += TOPK * E * dn.row_bytes as usize;
                }
            }
            unsafe {
                for (j, &so) in sels.iter().enumerate() {
                    for k in 0..TOPK { *a.add(so as usize + k) = (((j * 37 + k * 13 + rep * 5) % 128) as f32).max(0.0); *a.add(so as usize + TOPK + k) = 0.125; }
                }
            }
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            let t = cb.GPUEndTime() - cb.GPUStartTime();
            if rep > 0 { best = best.min(bytes as f64 / t / 1e9); }
        }
        best
    }

    /// touch every page of the mapped model from the GPU once (wires the GPU page mappings: avoids first-use
    /// page-fault stalls when a rarely used expert is hit for the first time mid-generation)
    pub fn warm(&self) {
        // ROCm: the weights were copied to device/pinned host memory at load time, so there is no
        // demand paging to pre-fault. Reading the device buffers once through the stream is enough to
        // settle the driver (and to make the first step's timing honest).
        let t0 = std::time::Instant::now();
        self.gpu.sync();
        eprintln!("[inkling] ROCm weights resident ({:.1} GiB device, {:.1} GiB host) in {:.2?}",
                  self.w.length() as f64 / (1u64 << 30) as f64, self.whost.length() as f64 / (1u64 << 30) as f64, t0.elapsed());
    }

    /// loader-only report: the weight type census and the placement plan, no step is run.
    pub fn info(&self) {
        use crate::gguf::type_name;
        let mut census: std::collections::BTreeMap<&'static str, (usize, u64)> = Default::default();
        for t in self.g.tensors.values() {
            let e = census.entry(type_name(t.ty)).or_default();
            e.0 += 1; e.1 += t.nbytes;
        }
        println!("model {:.2} GiB, {} tensors", self.g.file_len as f64 / (1u64 << 30) as f64, self.g.tensors.len());
        for (name, (n, bytes)) in &census {
            println!("  {name:8} {n:4} tensors {:8.3} GiB", *bytes as f64 / (1u64 << 30) as f64);
        }
        if let Some((dev, host, nhost, nten)) = crate::tier::stats() {
            println!("tier: {:.3} GiB device, {:.3} GiB pinned host, {nhost} of {nten} tensors over PCIe",
                     dev as f64 / (1u64 << 30) as f64, host as f64 / (1u64 << 30) as f64);
        }
        let n = |w: &QW| type_name(w.ty);
        println!("token_embd {} ({}x{}, row {} B), output {} ({}x{})",
                 n(&self.tok_embd), self.tok_embd.rows, self.tok_embd.k, self.tok_embd.row_bytes,
                 n(&self.output), self.output.rows, self.output.k);
        for (i, l) in self.layers.iter().enumerate() {
            println!("  blk.{i:02}: q {} gate {} k {} v {} o {} rel {} sink {} kcp {} vcp {} gu {} dn {}",
                     n(&l.wq), n(&l.wgate), n(&l.wk), n(&l.wv), n(&l.wo), n(&l.wrel), n(&l.wsink),
                     l.kconvp.as_ref().map(|w| type_name(w.ty)).unwrap_or("-"),
                     l.vconvp.as_ref().map(|w| type_name(w.ty)).unwrap_or("-"), n(&l.gu), n(&l.dn));
        }
    }

    /// raw GPU read bandwidth over the mapped weights
    pub fn bw_weights(&self) {
        #[repr(C)] #[derive(Clone, Copy)]
        struct TouchArgs { lo: u32, hi: u32, n16: u32, pad: u32 }
        for (gb, tgs) in [(1usize, 1024usize), (2, 2048), (4, 4096), (8, 8192)] {
            let mut best = 0.0f64;
            for rep in 0..3 {
                let off = (1u64 << 30) + rep as u64 * (1u64 << 28);
                let cb = self.gpu.cmd();
                let e = Enc::new(&cb); self.bind(&e);
                let ta = TouchArgs { lo: off as u32, hi: (off >> 32) as u32, n16: ((gb << 30) / 16) as u32, pad: 0 };
                e.pso(&self.gpu.pso("k_touch")); e.bytes(&ta, 5); e.dispatch((tgs, 1, 1), 256);
                e.end(); cb.commit(); cb.waitUntilCompleted();
                best = best.max((gb << 30) as f64 / (cb.GPUEndTime() - cb.GPUStartTime()) / 1e9);
            }
            println!("weights read {gb} GB: {best:.1} GB/s");
        }
    }

    /// benchmark the production MoE kernels over every layer with random expert picks (GB/s of expert weights)
    pub fn kbench_moe(&self, which: &str, grid: (usize, usize), tgs: usize) -> f64 {
        let ar = self.ar;
        let a = self.act.borrow().contents().as_ptr() as *mut f32;
        let mut best = 0.0f64;
        for rep in 0..5 {
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind(&e);
            let mut bytes = 0usize;
            for l in 0..N_PHYS {
                for it in 0..2 {
                    let sel = ar.logits + 100000 + ((l * 2 + it) as u32) * 16;
                    unsafe { for k in 0..TOPK {
                        *a.add(sel as usize + k) = (((l * 2 + it) * 53 + k * 17 + rep * 29) % 128) as f32;
                        *a.add(sel as usize + TOPK + k) = 0.125; } }
                    let ld = &self.layers[l];
                    let ma = MoeArgs { sel_off: sel, x_off: Arena::vec(1), act_off: ar.act, out_off: Arena::vec(2), res_off: Arena::vec(3) as i32,
                        gu_lo: ld.gu.off as u32, gu_hi: (ld.gu.off >> 32) as u32, gu_expert_bytes: ld.gu.expert_bytes as u32, gu_row_bytes: ld.gu.row_bytes, gu_type: ld.gu.ty,
                        dn_lo: ld.dn.off as u32, dn_hi: (ld.dn.off >> 32) as u32, dn_expert_bytes: ld.dn.expert_bytes as u32, dn_row_bytes: ld.dn.row_bytes,
                        dn_type: ld.dn.ty, beta: 4.0, lbeta: 25.0, cs_off: 0, convw_off: ld.ffn_post_conv, ..Default::default() };
                    e.pso(&self.gpu.pso(which));
                    e.bytes(&ma, 5);
                    e.dispatch((grid.0, grid.1, 1), tgs);
                    e.barrier();
                    bytes += TOPK * if which.contains("gu") { ld.gu.expert_bytes as usize } else { ld.dn.expert_bytes as usize };
                }
            }
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            if rep > 0 { best = best.max(bytes as f64 / (cb.GPUEndTime() - cb.GPUStartTime()) / 1e9); }
        }
        best
    }

    /// dense GEMM tiling benchmark: QKV-sized Q4_K matrices of all layers, T tokens of random activations
    pub fn kbench_gemm(&self, name: &str, bm: usize, bn: usize, t: usize) -> f64 {
        self.ensure_batch(self.chunk);
        let b = self.ba.get();
        let a = self.act.borrow().contents().as_ptr() as *mut f32;
        let half_x = name.ends_with("_3") || name.starts_with("kgb") || name.starts_with("kgs");
        let nsg: usize = if name.starts_with("kgb") || name.starts_with("kgs") { name.rsplit('_').next().unwrap().parse().unwrap() } else { 4 };
        let swap = name.starts_with("kgs");
        unsafe {
            for i in 0..t * E {
                let v = ((i * 7919) % 1000) as f32 / 500.0 - 1.0;
                if half_x {
                    // f32 -> f16 bits (simple round-to-nearest for normal range)
                    let bits = v.to_bits(); let sign = (bits >> 16) & 0x8000; let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
                    let h: u16 = if v == 0.0 || exp <= 0 { sign as u16 } else { (sign | ((exp as u32) << 10) | ((bits >> 13) & 0x3ff)) as u16 };
                    *(a.add(b.inp[0] as usize) as *mut u16).add(i) = h;
                } else { *a.add(b.inp[0] as usize + i) = v; }
            }
        }
        let mut best = 0.0f64;
        for _ in 0..3 {
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind(&e);
            let tt = t as u32;
            let mut flops = 0.0;
            for l in &self.layers {
                let w = &l.wq;
                let sg = GSeg { w_lo: w.off as u32, w_hi: (w.off >> 32) as u32, row_bytes: w.row_bytes, wtype: w.ty, nrows: w.rows, k: w.k,
                                in_off: b.inp[0], out_off: b.gain_o[0], ldo: w.rows, ..Default::default() };
                e.pso(&self.gpu.pso(name)); e.bytes(&sg, 5); e.bytes(&tt, 9);
                {
                if swap { e.dispatch((t.div_ceil(bn), (w.rows as usize).div_ceil(bm), 1), 32 * nsg); }
                else { e.dispatch(((w.rows as usize).div_ceil(bm), t.div_ceil(bn), 1), 32 * nsg); }
                e.barrier();
                flops += 2.0 * t as f64 * w.rows as f64 * w.k as f64;
                }
            }
            e.end(); cb.commit(); cb.waitUntilCompleted();
            best = best.max(flops / (cb.GPUEndTime() - cb.GPUStartTime()) / 1e12);
        }
        best
    }

    /// dev: after a prefill of `t` tokens, re-run only the MoE GEMM kernels of every layer on the buffers of the last layer
    /// (real routing, gathered inputs already in place): (gate/up TFLOPs, down TFLOPs)
    pub fn kbench_moe_pf(&self, t: usize) -> (f64, f64) {
        let b = self.ba.get();
        let mut res = [0.0f64; 2];
        for which in 0..2 {
            for _ in 0..3 {
                let cb = self.gpu.cmd();
                let e = Enc::new(&cb);
                self.bind(&e);
                for l in &self.layers {
                    for (c, (name, _, tg)) in MOE_CLS.iter().enumerate() {
                        let g = if which == 0 { MoeGemmHArgs {
                            w_lo: l.gu.off as u32, w_hi: (l.gu.off >> 32) as u32, expert_bytes: l.gu.expert_bytes as u32, row_bytes: l.gu.row_bytes,
                            wtype: l.gu.ty, nrows: (2 * FF) as u32, k: E as u32, xh_off: b.xgh, tiles_off: b.tl[c], ntiles_off: b.ind + (c * 4) as u32,
                            out_off: b.acth, ldo: FF as u32, situ: 1, aw_off: b.aw, beta: self.situ_beta, lbeta: self.situ_lbeta,
                        } } else { MoeGemmHArgs {
                            w_lo: l.dn.off as u32, w_hi: (l.dn.off >> 32) as u32, expert_bytes: l.dn.expert_bytes as u32, row_bytes: l.dn.row_bytes,
                            wtype: l.dn.ty, nrows: E as u32, k: FF as u32, xh_off: b.acth, tiles_off: b.tl[c], ntiles_off: b.ind + (c * 4) as u32,
                            out_off: b.yd, ldo: E as u32, situ: 0, aw_off: 0, beta: 0.0, lbeta: 0.0,
                        } };
                        e.pso(&self.gpu.pso(name)); e.bytes(&g, 5);
                        e.dispatch_indirect(&self.act.borrow(), (b.ind as usize + which * 4 * NTC + c * 4) * 4, *tg);
                    }
                    e.barrier();
                }
                e.end(); cb.commit(); cb.waitUntilCompleted();
                let flops = self.layers.len() as f64 * (t * TOPK) as f64 * 2.0 * (E * FF) as f64 * if which == 0 { 2.0 } else { 1.0 };
                res[which] = res[which].max(flops / (cb.GPUEndTime() - cb.GPUStartTime()) / 1e12);
            }
        }
        (res[0], res[1])
    }


    /// dev: re-run only the expert GEMMs of every layer on the buffers of the last prefill, through the
    /// kernels the current flags dispatch (`kmoepf` covers the fp16 hgemm path, this the quantized one).
    /// Times the arithmetic alone, with the routing the prefill left in place and no class isolation.
    /// Returns (gate/up ms per 24 layers, down ms per 24 layers).
    pub fn kbench_moe_pf_q(&self, t: usize, gu_kernel: &str, dn_kernel: &str) -> (f64, f64) {
        let b = self.ba.get();
        let es = E as u32;
        let max_tiles = (t * TOPK).div_ceil(32) + NEXP;
        let mg = if self.tensor { "k_moe_gemm_t" } else if self.pf_legacy { "k_moe_gemm" } else { gu_kernel };
        let mg_dn = if self.tensor { "k_moe_gemm_t" } else if self.pf_legacy { "k_moe_gemm" } else { dn_kernel };
        let (gtiles, gntiles) = if mg == "k_moe_gemm_q10" { (b.tiles_gu, b.ntiles_gu) } else { (b.tiles, b.ntiles) };
        let mut res = [0.0f64; 2];
        for which in 0..2 {
            let mut best = f64::INFINITY;
            for _ in 0..3 {
                let cb = self.gpu.cmd();
                let e = Enc::new(&cb);
                self.bind(&e);
                for l in &self.layers {
                    if which == 0 {
                        let gu = MoeGemmArgs {
                            w_lo: l.gu.off as u32, w_hi: (l.gu.off >> 32) as u32, expert_bytes: l.gu.expert_bytes as u32,
                            row_bytes: l.gu.row_bytes, wtype: l.gu.ty, nrows: (2 * FF) as u32, k: es, x_off: b.fin,
                            gather: 1, perm_off: b.perm, tiles_off: gtiles, ntiles_off: gntiles, out_off: b.act,
                            ldo: FF as u32, situ: 1, pad: 0, beta: self.situ_beta, lbeta: self.situ_lbeta, pad2: [0.0; 2],
                        };
                        let (gx, gy, tg) = gu_geom(mg, t);
                        self.go(&e, C_GU, mg, &gu, (gx, gy, 1), tg);
                    } else {
                        let dn = MoeGemmArgs {
                            w_lo: l.dn.off as u32, w_hi: (l.dn.off >> 32) as u32, expert_bytes: l.dn.expert_bytes as u32,
                            row_bytes: l.dn.row_bytes, wtype: l.dn.ty, nrows: es, k: FF as u32, x_off: b.act, gather: 0,
                            perm_off: b.perm, tiles_off: b.tiles, ntiles_off: b.ntiles, out_off: b.yd, ldo: es,
                            situ: 0, pad: self.xh_dn_off() + 1, beta: 0.0, lbeta: 0.0, pad2: [0.0; 2],
                        };
                        // rows per block and threads per block of the kernel under test
                        let (dnx, dtg) = if mg_dn == "k_moe_gemm" || mg_dn == "k_moe_gemm_q" { (E / 64, 128) }
                                         else if mg_dn == "k_moe_down_p" || mg_dn == "k_moe_down_q" { (E / 256, 256) } else { (E / 128, 128) };
                        self.go(&e, C_DOWN, mg_dn, &dn, (dnx, max_tiles, 1), dtg);
                    }
                }
                e.end();
                cb.commit();
                cb.waitUntilCompleted();
                best = best.min((cb.GPUEndTime() - cb.GPUStartTime()) * 1e3);
            }
            res[which] = best;
        }
        (res[0], res[1])
    }

    /// per-simdgroup tile benchmark: `nact` of `nsg` simdgroups per tile do the matmul. Returns TFLOPs over the ACTIVE tokens.
    /// tensor-unit ceiling probe (fp16 x fp16 from device memory, no weight staging): TFLOPs
    pub fn kbench_peak(&self, name: &str, nsg: usize, t: usize) -> f64 {
        self.ensure_batch(self.chunk);
        let b = self.ba.get();
        let h = self.act.borrow().contents().as_ptr() as *mut u16;
        unsafe { for i in 0..t * E { *h.add(b.inp[0] as usize * 2 + i) = 0x3800 + ((i * 7919) % 512) as u16; } }
        let rows = 3072usize;
        let mut best = 0.0f64;
        for _ in 0..3 {
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind(&e);
            let tt = t as u32;
            for _ in 0..8 {
                let sg = GSeg { k: E as u32, in_off: b.inp[0], out_off: b.gain_o[0], ldo: rows as u32, nrows: rows as u32, ..Default::default() };
                e.pso(&self.gpu.pso(name)); e.bytes(&sg, 5); e.bytes(&tt, 9);
                e.dispatch((t / (16 * nsg), rows / 64, 1), 32 * nsg);
                e.barrier();
            }
            e.end(); cb.commit(); cb.waitUntilCompleted();
            best = best.max(8.0 * 2.0 * (t * rows * E) as f64 / (cb.GPUEndTime() - cb.GPUStartTime()) / 1e12);
        }
        best
    }
    /// precision-mode probe: TFLOPs of a tile-op variant and its error against the exact-accumulation variant (layer 0 wq, realistic x)
    pub fn kbench_mode(&self, name: &str, t: usize) -> (f64, f64, f64) {
        self.ensure_batch(self.chunk);
        let b = self.ba.get();
        let a = self.act.borrow().contents().as_ptr() as *mut f32;
        let h = self.act.borrow().contents().as_ptr() as *mut u16;
        // x ~ unit-variance pseudo-normal values, as fp16
        let f16 = |v: f32| -> u16 { let bits = v.to_bits(); let sign = (bits >> 16) & 0x8000; let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            if v == 0.0 || exp <= 0 { sign as u16 } else { (sign | ((exp as u32) << 10) | ((bits >> 13) & 0x3ff)) as u16 } };
        let mut st = 0x9E3779B97F4A7C15u64;
        let mut rnd = || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; (st >> 40) as f32 / (1u64 << 24) as f32 };
        unsafe { for i in 0..t * E { let v = rnd() + rnd() + rnd() + rnd() - 2.0; *h.add(b.inp[0] as usize * 2 + i) = f16(v * 1.7); } }
        let w = &self.layers[0].wq;
        let run = |nm: &str, out: u32| -> f64 {
            let mut best = 0.0f64;
            for _ in 0..3 {
                let cb = self.gpu.cmd();
                let e = Enc::new(&cb);
                self.bind(&e);
                let tt = t as u32;
                for _ in 0..8 {
                    let sg = GSeg { w_lo: w.off as u32, w_hi: (w.off >> 32) as u32, row_bytes: w.row_bytes, wtype: w.ty, nrows: w.rows, k: w.k,
                                    in_off: b.inp[0], out_off: out, ldo: w.rows, ..Default::default() };
                    e.pso(&self.gpu.pso(nm)); e.bytes(&sg, 5); e.bytes(&tt, 9);
                    e.dispatch((t / 128, w.rows as usize / 64, 1), 256);
                    e.barrier();
                }
                e.end(); cb.commit(); cb.waitUntilCompleted();
                best = best.max(8.0 * 2.0 * t as f64 * w.rows as f64 * w.k as f64 / (cb.GPUEndTime() - cb.GPUStartTime()) / 1e12);
            }
            best
        };
        run("kgmode_0_0", b.q);
        let tf = run(name, b.gate);
        let n = t * w.rows as usize;
        let (mut se, mut sr, mut mx) = (0.0f64, 0.0f64, 0.0f64);
        unsafe { for i in 0..n { let (x, y) = (*a.add(b.gate as usize + i) as f64, *a.add(b.q as usize + i) as f64); se += (x - y) * (x - y); sr += y * y; mx = mx.max((x - y).abs()); } }
        (tf, (se / sr).sqrt(), mx / (sr / n as f64).sqrt())
    }
    pub fn kbench_sgn(&self, name: &str, nsg: usize, nact: usize, t: usize) -> f64 {
        self.ensure_batch(self.chunk);
        let b = self.ba.get();
        let a = self.act.borrow().contents().as_ptr() as *mut u16;
        unsafe { for i in 0..t * E { *a.add(b.inp[0] as usize * 2 + i) = 0x3800 + ((i * 7919) % 512) as u16; } }
        let mut best = 0.0f64;
        for _ in 0..3 {
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind(&e);
            let tt = (t | nact << 16) as u32;
            let mut flops = 0.0;
            for l in &self.layers {
                let w = &l.wq;
                let sg = GSeg { w_lo: w.off as u32, w_hi: (w.off >> 32) as u32, row_bytes: w.row_bytes, wtype: w.ty, nrows: w.rows, k: w.k,
                                in_off: b.inp[0], out_off: b.gain_o[0], ldo: w.rows, ..Default::default() };
                e.pso(&self.gpu.pso(name)); e.bytes(&sg, 5); e.bytes(&tt, 9);
                e.dispatch((t / (16 * nsg), w.rows as usize / 64, 1), 32 * nsg);
                e.barrier();
                flops += 2.0 * (t * nact / nsg) as f64 * w.rows as f64 * w.k as f64;
            }
            e.end(); cb.commit(); cb.waitUntilCompleted();
            best = best.max(flops / (cb.GPUEndTime() - cb.GPUStartTime()) / 1e12);
        }
        best
    }

    /// dev: probe GPU memory limits and small/medium-batch MoE kernel efficiency (GB/s & TFLOPs)
    pub fn kbench_batch_probe(&self) {

        println!("GPU: {} | maxWorkingSet: {:.2} GiB | maxBufferLength: {:.2} GiB",
                 self.gpu.dev.name(),
                 self.gpu.dev.recommendedMaxWorkingSetSize() as f64 / (1u64 << 30) as f64,
                 self.gpu.dev.maxBufferLength() as f64 / (1u64 << 30) as f64);
        self.ensure_batch(512);
        let b = self.ba.get();
        let h = self.act.borrow().contents().as_ptr() as *mut u16;
        unsafe { for i in 0..512 * E { *h.add(b.xh[0] as usize * 2 + i) = 0x3800 + ((i * 7919) % 512) as u16; } }
        #[repr(C)] #[derive(Clone, Copy)]
        struct BatchProbeArgs { w_lo: u32, w_hi: u32, expert_bytes: u32, row_bytes: u32, wtype: u32, nrows: u32, k: u32, xh_off: u32, out_off: u32, cnt: u32, nexp: u32, pad: u32 }
        let run_gu = |name: &str, cnt: usize, bm: usize, tg: usize| -> (f64, f64) {
            let mut best = f64::MAX;
            let nexp = 64usize;
            for rep in 0..3 {
                let cb = self.gpu.cmd(); let e = Enc::new(&cb); self.bind(&e);
                e.pso(&self.gpu.pso(name));
                for l in 0..6 {
                    let w = &self.layers[l].gu;
                    let a = BatchProbeArgs { w_lo: w.off as u32, w_hi: (w.off >> 32) as u32, expert_bytes: w.expert_bytes as u32, row_bytes: w.row_bytes,
                                             wtype: w.ty, nrows: w.rows, k: w.k, xh_off: b.xh[0], out_off: b.vec(0), cnt: cnt as u32, nexp: nexp as u32, pad: 0 };
                    e.bytes(&a, 5);
                    e.dispatch((nexp, w.rows as usize / bm, 1), tg);
                    e.barrier();
                }
                e.end(); cb.commit(); cb.waitUntilCompleted();
                if rep > 0 { best = best.min(cb.GPUEndTime() - cb.GPUStartTime()); }
            }
            let bytes = 6.0 * nexp as f64 * self.layers[0].gu.expert_bytes as f64;
            let flops = 6.0 * nexp as f64 * cnt as f64 * 2.0 * (2 * FF) as f64 * E as f64;
            (bytes / best / 1e9, flops / best / 1e12)
        };
        println!("\n--- MoE gate_up (Q4_K, K=2304, N=2304) ---");
        for (name, cnt, bm, tg) in [
            ("kb_dir_q4k_1", 1, 8, 128), ("kb_tc_1_32_8", 1, 32, 32), ("kb_tc_1_32_16", 1, 32, 32), ("kb_tc_4_64_16", 1, 64, 128),
            ("kb_dir_q4k_2", 2, 8, 128), ("kb_tc_1_32_8", 2, 32, 32), ("kb_tc_4_64_16", 2, 64, 128),
            ("kb_dir_q4k_4", 4, 8, 128), ("kb_tc_1_32_8", 4, 32, 32), ("kb_tc_1_32_16", 4, 32, 32), ("kb_tc_4_64_8", 4, 64, 128), ("kb_tc_4_64_16", 4, 64, 128),
            ("kb_dir_q4k_8", 8, 8, 128), ("kb_tc_1_32_8", 8, 32, 32), ("kb_tc_1_32_16", 8, 32, 32), ("kb_tc_1_64_16", 8, 64, 32), ("kb_tc_4_64_8", 8, 64, 128), ("kb_tc_4_64_16", 8, 64, 128),
            ("kb_tc_1_32_16", 16, 32, 32), ("kb_tc_1_64_16", 16, 64, 32), ("kb_tc_2_32_8", 16, 32, 64), ("kb_tc_2_64_16", 16, 64, 64), ("kb_tc_4_64_16", 16, 64, 128),
            ("kb_tc_2_64_16", 32, 64, 64), ("kb_tc_4_64_16", 32, 64, 128),
            ("kb_tc_4_64_16", 64, 64, 128), ("kb_tc_8_64_16", 128, 64, 256),
        ] {
            let (gb, tf) = run_gu(name, cnt, bm, tg);
            println!("  cnt={cnt:3} {name:>14}: {:6.1} GB/s  {:5.2} TFLOPs", gb, tf);
        }
        let run_dn = |name: &str, cnt: usize, bm: usize, tg: usize| -> (f64, f64) {
            let mut best = f64::MAX;
            let nexp = 64usize;
            for rep in 0..3 {
                let cb = self.gpu.cmd(); let e = Enc::new(&cb); self.bind(&e);
                e.pso(&self.gpu.pso(name));
                for l in 0..6 {
                    let w = &self.layers[l].dn;
                    let a = BatchProbeArgs { w_lo: w.off as u32, w_hi: (w.off >> 32) as u32, expert_bytes: w.expert_bytes as u32, row_bytes: w.row_bytes,
                                             wtype: w.ty, nrows: w.rows, k: w.k, xh_off: b.xh[0], out_off: b.vec(0), cnt: cnt as u32, nexp: nexp as u32, pad: 0 };
                    e.bytes(&a, 5);
                    e.dispatch((nexp, w.rows as usize / bm, 1), tg);
                    e.barrier();
                }
                e.end(); cb.commit(); cb.waitUntilCompleted();
                if rep > 0 { best = best.min(cb.GPUEndTime() - cb.GPUStartTime()); }
            }
            let bytes: f64 = (0..6).map(|l| nexp as f64 * self.layers[l].dn.expert_bytes as f64).sum();
            let flops = 6.0 * nexp as f64 * cnt as f64 * 2.0 * E as f64 * FF as f64;
            (bytes / best / 1e9, flops / best / 1e12)
        };
        println!("\n--- MoE down (Q8_0/Q5_0, K=1152, N=2304) ---");
        for (name, cnt, bm, tg) in [
            ("kb_dir_dn_1", 1, 8, 128), ("kb_tc_1_32_8", 1, 32, 32), ("kb_tc_4_64_16", 1, 64, 128),
            ("kb_dir_dn_2", 2, 8, 128), ("kb_tc_1_32_8", 2, 32, 32), ("kb_tc_4_64_16", 2, 64, 128),
            ("kb_dir_dn_4", 4, 8, 128), ("kb_tc_1_32_8", 4, 32, 32), ("kb_tc_4_64_16", 4, 64, 128),
            ("kb_dir_dn_8", 8, 8, 128), ("kb_tc_1_32_8", 8, 32, 32), ("kb_tc_1_32_16", 8, 32, 32), ("kb_tc_4_64_8", 8, 64, 128), ("kb_tc_4_64_16", 8, 64, 128),
            ("kb_tc_1_32_16", 16, 32, 32), ("kb_tc_1_64_16", 16, 64, 32), ("kb_tc_2_64_16", 16, 64, 64), ("kb_tc_4_64_16", 16, 64, 128),
            ("kb_tc_2_64_16", 32, 64, 64), ("kb_tc_4_64_16", 32, 64, 128),
            ("kb_tc_4_64_16", 64, 64, 128), ("kb_tc_8_64_16", 128, 64, 256),
        ] {
            let (gb, tf) = run_dn(name, cnt, bm, tg);
            println!("  cnt={cnt:3} {name:>14}: {:6.1} GB/s  {:5.2} TFLOPs", gb, tf);
        }
        println!("\n--- MoE gate_up zero-spill direct (Q4_K) vs TC ---");
        for &cnt in &[1usize, 2, 4, 6, 8, 12, 16] {
            let (g4, t4) = run_gu("kb_dir2_q4k_4", cnt, 4, 128);
            let (g8, t8) = run_gu("kb_dir2_q4k_8", cnt, 8, 256);
            let (gt, tt) = run_gu("kb_tc_4_64_16", cnt, 64, 128);
            println!("  cnt={cnt:2}  dir4: {g4:5.1} GB/s ({t4:4.2} TF) | dir8: {g8:5.1} GB/s ({t8:4.2} TF) | tc4_64_16: {gt:5.1} GB/s ({tt:4.2} TF)");
        }
        println!("\n--- MoE down zero-spill direct (Q8_0/Q5_0) vs TC ---");
        for &cnt in &[1usize, 2, 4, 6, 8, 12, 16] {
            let (g4, t4) = run_dn("kb_dir2_dn_4", cnt, 4, 128);
            let (g8, t8) = run_dn("kb_dir2_dn_8", cnt, 8, 256);
            let (gt, tt) = run_dn("kb_tc_4_64_16", cnt, 64, 128);
            println!("  cnt={cnt:2}  dir4: {g4:5.1} GB/s ({t4:4.2} TF) | dir8: {g8:5.1} GB/s ({t8:4.2} TF) | tc4_64_16: {gt:5.1} GB/s ({tt:4.2} TF)");
        }
        println!("\n--- lm_head (Q6_K, 201024 x 2304, vectorized deq16) ---");
        let w = &self.output;
        let logits_buf = self.gpu.buffer(512 * w.rows as usize * 2 + 512 * E * 2 + 4096);
        for &bt in &[16usize, 64, 128, 256, 512] {
            let mut best = f64::MAX;
            for rep in 0..4 {
                let cb = self.gpu.cmd(); let e = Enc::new(&cb); self.bind(&e);
                e.buf(&logits_buf, 0, 2);
                let xbytes = (bt * E * 2).div_ceil(256) * 256;
                let mut sg = Self::hseg(w, 0, (xbytes / 4) as u32);
                sg.hout = 1;
                let mut ga = GemmHArgs { nseg: 1, t: bt as u32, ..Default::default() };
                ga.seg[0] = sg;
                let tiles = w.rows.div_ceil(64) as usize;
                if bt > 64 { e.pso(&self.gpu.pso("k_gemm_sg8")); e.bytes(&ga, 5); e.dispatch((bt.div_ceil(128), tiles, 1), 256); }
                else { e.pso(&self.gpu.pso("k_gemm_sg4")); e.bytes(&ga, 5); e.dispatch((1, tiles, 1), 128); }
                e.end(); cb.commit(); cb.waitUntilCompleted();
                if rep > 0 { best = best.min(cb.GPUEndTime() - cb.GPUStartTime()); }
            }
            let gb = (w.rows as f64 * w.row_bytes as f64) / best / 1e9;
            let tf = (2.0 * bt as f64 * w.rows as f64 * w.k as f64) / best / 1e12;
            println!("  B={bt:3}: {:6.2} ms  {:6.1} GB/s  {:5.2} TFLOPs", best * 1e3, gb, tf);
        }
    }

    pub fn attach_persona(&self, hook: crate::persona::PersonaHook) {
        *self.persona.borrow_mut() = Some(hook);
    }
    pub fn set_persona_blend(&self, mix: f32, strength: f32, parts: crate::persona::PersonaParts) {
        if let Some(p) = self.persona.borrow_mut().as_mut() {
            p.set_blend(self, mix, strength, parts);
        }
    }
    pub fn persona_blend_key(&self) -> (u32, u32, u8) {
        self.persona.borrow().as_ref().map_or((0, 0, 0), |p| p.blend_key())
    }
    pub(crate) fn act_buf(&self) -> std::cell::Ref<'_, Buf> {
        self.act.borrow()
    }

    fn bind(&self, e: &Enc) {
        e.buf(&self.w, 0, 0);
        if let Some(p) = self.persona.borrow().as_ref() {
            e.buf(&p.pb_live, 0, 1);
            e.buf(&p.ad0.ad_buf, 0, 10);
            e.buf(&p.ad1.ad_buf, 0, 11);
        } else {
            e.buf(&self.pb, 0, 1);
        }
        e.buf(&self.act.borrow(), 0, 2); e.buf(&self.kv_swa.borrow(), 0, 3); e.buf(&self.cs, 0, 4); e.buf(&self.toks, 0, 6);
        e.buf(&self.ctr, 0, 7);
    }

    pub(crate) fn seg(w: &QW, in_off: u32, out_off: u32) -> Seg {
        debug_assert!(matches!(w.ty, T_Q4_K | T_Q6_K | T_Q8_0));
        debug_assert!(w.ty != T_Q8_0 || w.k as usize <= XQ_MAX, "Q8_0 segment K={} over XQ_MAX", w.k);
        Seg { w_lo: w.off as u32, w_hi: (w.off >> 32) as u32, row_bytes: w.row_bytes, wtype: w.ty, nrows: w.rows, k: w.k,
              in_off, in2_off: -1, norm_off: -1, ss_off: -1, ss_n: 0, out_off, ..Default::default() }
    }
    pub(crate) fn seg_pb(off: u32, rows: u32, k: u32, in_off: u32, out_off: u32) -> Seg {
        Seg { w_lo: off, w_hi: 0, row_bytes: k * 2, wtype: T_F16, nrows: rows, k, in_off, in2_off: -1, norm_off: -1, ss_off: -1, ss_n: 0, out_off, ..Default::default() }
    }
    #[inline]
    fn go<T>(&self, e: &Enc, cls: u32, pso: &str, args: &T, grid: (usize, usize, usize), tg: usize) {
        if self.skip.get() & (1 << cls) != 0 { return; }
        e.pso(&self.gpu.pso(pso));
        e.bytes(args, 5);
        e.dispatch(grid, tg);
        e.barrier();
    }
    fn mv(&self, e: &Enc, cls: u32, segs: &[Seg]) { self.mv_post(e, cls, segs, MvArgs::default()); }
    fn mv_post(&self, e: &Enc, cls: u32, segs: &[Seg], post: MvArgs) { self.mv_post_mix(e, cls, segs, post, None); }
    /// `mix`: run the layer's FFN mix on block 0 of this launch (`k_mv_mix`, 768 threads) instead of a `k_mix`
    /// dispatch of its own; the mix job sits in `__b3` (`MvArgs.pad != 0`). Same numerics, one launch fewer.
    /// Opt-in (`INK_FUSE_MIX`): the two dispatches are already serialised, so this only saves the launch gap.
    fn mv_post_mix(&self, e: &Enc, cls: u32, segs: &[Seg], post: MvArgs, mix: Option<&MixJob>) {
        let mut a = MvArgs { nseg: segs.len() as u32, eps: self.eps, ..post };
        let mut tg = 0u32;
        let strict = strict_parity();
        // k_mix_impl needs 24 waves, so a fused launch is 768 threads throughout; hip_dec.hip maps the matvec
        // with 4 waves per workgroup (the rest idle), keeping block 0's post-mix share at 1/grid
        if mix.is_some() { a.pad = 1; }
        for (i, s) in segs.iter().enumerate() {
            a.seg[i] = *s;
            a.seg[i].tg_start = tg;
            // rows per wave (hip_dec.hip): a Q8_0 segment stages its activation vector as int8 once per
            // workgroup, so it wants more rows per wave than the Q4_K segments; a short segment wants enough
            // workgroups to fill the card. All measured on the IQ4_XS file (4 wins over 2 and 8).
            let nr: u32 = if strict { 8 }
                else if s.wtype == T_Q8_0 || s.wtype == T_F16 { 4 }
                else if s.nrows >= 16384 { 8 }
                else { 2 };
            a.seg[i].pad[0] = if strict { 0 } else { nr };      // 0 = the kernel's default (8)
            tg += s.nrows.div_ceil(4 * nr);
        }
        if let Some(j) = mix { e.bytes_slice(std::slice::from_ref(j), 3); }
        self.go(e, cls, if mix.is_some() { "k_mv_mix" } else { "k_mv" }, &a, (tg as usize, 1, 1), if mix.is_some() { 768 } else { 128 });
    }
    fn mix(&self, e: &Enc, cls: u32, jobs: &[MixJob]) { self.mix_t(e, cls, jobs, 1); }
    fn mix_t(&self, e: &Enc, cls: u32, jobs: &[MixJob], t: usize) {
        if self.skip.get() & (1 << cls) != 0 { return; }
        // `k_mix` (decode) only writes fp32 outputs; fp16 prefill jobs (`hout` / `hcopy` / `nof32`)
        // must always run through `k_mix_b_*`, even for single-token chunks (`t == 1`).
        let need_fp16 = jobs.iter().any(|j| {
            j.nof32 != 0
                || j.hout.iter().any(|&h| h >= 0)
                || j.hcopy.iter().flatten().any(|&h| h >= 0)
        });
        if t > 1 || need_fp16 {
            // independent jobs run concurrently (no barrier between them)
            for j in jobs {
                let j = MixJob { ntok: t as u32, ..*j };
                let name = if j.q_off < 0 { "k_mix_b_id".to_string() } else { format!("k_mix_b_{}_{}", j.n_s, j.n_q) };
                e.pso(&self.gpu.pso(&name));
                e.bytes(&j, 5);
                if t <= 64 { e.dispatch((t, 1, 1), 32); } else { e.dispatch((t.div_ceil(4), 1, 1), 128); }
            }
            e.barrier();
            return;
        }
        e.pso(&self.gpu.pso("k_mix"));
        e.bytes_slice(jobs, 5);
        e.dispatch((jobs.len(), t, 1), 768);
        e.barrier();
    }
    fn mix_job(&self, states: &[usize], q_off: i32, n_q: u32, outs: &[u32], norms: &[i32]) -> MixJob {
        let offs: Vec<u32> = states.iter().map(|&s| Arena::vec(s)).collect();
        self.mix_job_off(&offs, q_off, n_q, outs, norms, 0)
    }
    pub(crate) fn mix_job_off(&self, states: &[u32], q_off: i32, n_q: u32, outs: &[u32], norms: &[i32], tstride: u32) -> MixJob {
        let mut j = MixJob { n_s: states.len() as u32, n_q, q_off, eps: self.eps, tstride, ..Default::default() };
        assert!(states.len() <= 6);
        for (i, &s) in states.iter().enumerate() { j.s_off[i] = s; }
        for i in 0..4 { j.norm_off[i] = -1; j.ncopy[i] = [-1; 3]; j.hcopy[i] = [-1; 3]; j.hout[i] = -1; }
        j.hstride = (2 * E) as u32;
        for (i, &o) in outs.iter().enumerate() { j.out_off[i] = o; }
        for (i, &n) in norms.iter().enumerate() { j.norm_off[i] = n; }
        j
    }
    /// loop controllers, then RMSNorm of each controlled vector (norm weight w, written to out)
    /// decode loop controllers: g = D.cat[j] (fp16 matvec on the mix kernel's normalized copies), then gain/forget apply
    /// with the RMSNorm fused into the last threadgroup of each controller
    /// `mix`: fuse this layer's FFN mix into the controller matvec (see `mv_post_mix`)
    fn ctrl_dec(&self, e: &Enc, jobs: &[CtrlJob], mix: Option<&MixJob>) {
        let ar = self.ar;
        let segs: Vec<Seg> = jobs.iter().map(|j| {
            let c = ar.ctrlg.iter().position(|&o| o == j.out_off).unwrap();
            Self::seg_pb(j.d_off, 64, (2 * E) as u32, ar.cat[c], j.out_off)
        }).collect();
        self.mv_post_mix(e, C_CTRLD, &segs, MvArgs::default(), mix);
        let mut a = CtrlArgs { n_c: jobs.len() as u32, ..Default::default() };
        for (i, j) in jobs.iter().enumerate() { a.job[i] = *j; }
        self.go(e, C_CTRLA, "k_ctrl_apply_f16", &a, (E / 32, jobs.len(), 1), 256);
    }

    /// Encode one full decode step for token at `pos` (input token read from toks[pos]).
    /// If `logits` is set, also computes lm_head and writes argmax to toks[pos+1].
    pub fn encode_step(&self, cb: &CmdBuf, pos: usize, logits: bool, argmax: bool) { self.encode_step_on(0, cb, pos, logits, argmax) }
    pub fn encode_step_on(&self, seq: usize, cb: &CmdBuf, pos: usize, logits: bool, argmax: bool) {
        assert!(!self.tier_on(), "with the disk tier a step spans several command buffers: use step()");
        assert!(pos < self.kv_capacity(), "K/V capacity: call reserve() first");
        let mut cx = Cx { e: Enc::new(cb), cb: None };
        self.encode_step_cx(&mut cx, seq, pos, logits, argmax);
        cx.e.end();
    }

    /// Single-token draft step skipping Loop 1 (`Prelude -> Loop 0 -> Loop 2 -> Tail`, no loopcd).
    /// Feeds Loop 0's `bank0` directly into Pass 2's KV/CS slots (`slot_of(2, ip)`).
    pub fn step_loop0_to_loop2_on(&self, seq: usize, pos: usize) -> u32 {
        assert!(self.paged_decode(), "step_loop0_to_loop2_on requires paged KV");
        let cb = self.gpu.cmd();
        let mut cx = Cx { e: Enc::new(&cb), cb: None };
        let e = &cx.e;
        self.bind(e);
        self.encode_qualia_think_gpu(e, &[(seq, pos)]);
        self.paged_step_prepare(e, seq, pos);
        let ar = self.ar;
        let ea = EmbedArgs { emb_lo: self.tok_embd.off as u32, emb_hi: (self.tok_embd.off >> 32) as u32, row_bytes: self.tok_embd.row_bytes,
                             norm_off: self.tok_norm, out0: Arena::vec(0), out1: Arena::vec(0),
                             tok_index: (self.tok_base(seq) + pos) as u32, ty: self.tok_embd.ty, eps: self.eps };
        self.go(e, C_EMBED, "k_embed", &ea, (1, 1, 1), 256);

        self.done.set(0);
        let mut va = VecAlloc { next: 1, n: N_VEC };
        let mut blocks: Vec<usize> = Vec::new();
        let mut cur = 0usize;
        for ip in 0..LOOP_START { cur = self.layer(&mut cx, seq, pos, ip, ip, cur, &mut blocks, None, &mut va, &[]); }
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        // Loop 0 (slots 6..18)
        let pinned0 = [prelude];
        for ip in LOOP_START..LOOP_END {
            cur = self.layer(&mut cx, seq, pos, slot_of(0, ip), ip, cur, &mut blocks, None, &mut va, &pinned0);
        }
        let bank0 = (*blocks.get(prelude_blocks.len() + 1).unwrap_or(&0), cur);
        // Loop 2 directly (skip Loop 1; reuse Pass 2's real KV history in slots 30..42)
        cur = prelude;
        blocks = prelude_blocks;
        let pinned2 = [prelude, bank0.0, bank0.1];
        for ip in LOOP_START..LOOP_END {
            cur = self.layer(&mut cx, seq, pos, slot_of(2, ip), ip, cur, &mut blocks, Some(bank0), &mut va, &pinned2);
        }
        for ip in LOOP_END..N_PHYS { cur = self.layer(&mut cx, seq, pos, ip, ip, cur, &mut blocks, None, &mut va, &[]); }
        let e = &cx.e;
        self.output_logits(e, cur, &blocks, ar.logits);
        let nparts = 128u32;
        let am = ArgmaxArgs { logits_off: ar.logits, n: self.n_vocab as u32, part_off: ar.amax, nparts,
                              out_index: (self.tok_base(seq) + pos + 1) as u32, pad: [0; 3] };
        self.go(e, C_ARGMAX, "k_argmax1", &am, (nparts as usize, 1, 1), 1024);
        self.go(e, C_ARGMAX, "k_argmax2", &am, (1, 1, 1), 32);
        cx.e.end();
        cb.commit();
        cb.waitUntilCompleted();
        self.token_at_on(seq, pos + 1)
    }

    /// Single-pass `l2t` probe (`Prelude -> 1 loop pass using Pass 2's KV slots 30..42 -> Tail`, 24L total).
    /// When `self_msg` is true, passes `Some((prelude_blocks[0], prelude))` through the loop controllers;
    /// when false, runs with `msg = None` directly into Pass 2's KV/CS slots.
    pub fn step_l2t_on(&self, seq: usize, pos: usize, self_msg: bool) -> u32 {
        assert!(self.paged_decode(), "step_l2t_on requires paged KV");
        let cb = self.gpu.cmd();
        let mut cx = Cx { e: Enc::new(&cb), cb: None };
        let e = &cx.e;
        self.bind(e);
        self.encode_qualia_think_gpu(e, &[(seq, pos)]);
        self.paged_step_prepare(e, seq, pos);
        let ar = self.ar;
        let ea = EmbedArgs { emb_lo: self.tok_embd.off as u32, emb_hi: (self.tok_embd.off >> 32) as u32, row_bytes: self.tok_embd.row_bytes,
                             norm_off: self.tok_norm, out0: Arena::vec(0), out1: Arena::vec(0),
                             tok_index: (self.tok_base(seq) + pos) as u32, ty: self.tok_embd.ty, eps: self.eps };
        self.go(e, C_EMBED, "k_embed", &ea, (1, 1, 1), 256);

        self.done.set(0);
        let mut va = VecAlloc { next: 1, n: N_VEC };
        let mut blocks: Vec<usize> = Vec::new();
        let mut cur = 0usize;
        for ip in 0..LOOP_START { cur = self.layer(&mut cx, seq, pos, ip, ip, cur, &mut blocks, None, &mut va, &[]); }
        let prelude = cur;
        let b0 = *blocks.first().unwrap_or(&0);
        let msg = if self_msg { Some((b0, prelude)) } else { None };
        let pinned: Vec<usize> = if self_msg { vec![prelude, b0] } else { vec![prelude] };
        for ip in LOOP_START..LOOP_END {
            cur = self.layer(&mut cx, seq, pos, slot_of(2, ip), ip, cur, &mut blocks, msg, &mut va, &pinned);
        }
        for ip in LOOP_END..N_PHYS { cur = self.layer(&mut cx, seq, pos, ip, ip, cur, &mut blocks, None, &mut va, &[]); }
        let e = &cx.e;
        self.output_logits(e, cur, &blocks, ar.logits);
        let nparts = 128u32;
        let am = ArgmaxArgs { logits_off: ar.logits, n: self.n_vocab as u32, part_off: ar.amax, nparts,
                              out_index: (self.tok_base(seq) + pos + 1) as u32, pad: [0; 3] };
        self.go(e, C_ARGMAX, "k_argmax1", &am, (nparts as usize, 1, 1), 1024);
        self.go(e, C_ARGMAX, "k_argmax2", &am, (1, 1, 1), 32);
        cx.e.end();
        cb.commit();
        cb.waitUntilCompleted();
        self.token_at_on(seq, pos + 1)
    }
    fn encode_step_cx(&self, cx: &mut Cx, seq: usize, pos: usize, logits: bool, argmax: bool) {
        assert!(!self.paged_mode || self.paged_decode(),
            "INK_PAGED_KV decodes from the page pool: run the prompt through Session::prefill first");
        let e = &cx.e;
        self.bind(e);
        self.encode_qualia_think_gpu(e, &[(seq, pos)]);
        // paged: allocate this step's page and refresh its page tables before any layer reads them
        if self.paged_decode() { self.paged_step_prepare(e, seq, pos); }
        let ar = self.ar;
        // embedding -> vec 0 (x0)
        let ea = EmbedArgs { emb_lo: self.tok_embd.off as u32, emb_hi: (self.tok_embd.off >> 32) as u32, row_bytes: self.tok_embd.row_bytes,
                             norm_off: self.tok_norm, out0: Arena::vec(0), out1: Arena::vec(0),
                             tok_index: (self.tok_base(seq) + pos) as u32, ty: self.tok_embd.ty, eps: self.eps };
        self.go(e, C_EMBED, "k_embed", &ea, (1, 1, 1), 256);

        self.done.set(0);
        let mut va = VecAlloc { next: 1, n: N_VEC };
        let mut blocks: Vec<usize> = Vec::new();
        let mut cur = 0usize;
        // --loop-cd: contrast the logits of pass `cd_pass` against the final pass's (0 = off)
        let alpha = self.loop_cd.get();
        let cd_pass = self.loop_cd_pass.get().min(N_PASS - 1);
        let cd = logits && alpha != 0.0;
        for ip in 0..LOOP_START { cur = self.layer(cx, seq, pos, ip, ip, cur, &mut blocks, None, &mut va, &[]); }
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        let mut bank = (0usize, 0usize);
        for pass in 0..N_PASS {
            if pass > 0 { cur = prelude; blocks = prelude_blocks.clone(); }
            let msg = if pass > 0 { Some(bank) } else { None };
            let pinned: Vec<usize> = { let mut p = vec![prelude]; if pass > 0 { p.push(bank.0); p.push(bank.1); } p };
            for ip in LOOP_START..LOOP_END {
                cur = self.layer(cx, seq, pos, slot_of(pass, ip), ip, cur, &mut blocks, msg, &mut va, &pinned);
            }
            bank = (*blocks.get(prelude_blocks.len() + 1).unwrap_or(&0), cur);
            // the contrast snapshot (the pass's hidden state and block list) has to be consumed here: the
            // next pass resets `blocks` and hands these arena vectors to the allocator again
            if cd && pass == cd_pass { self.contrast_logits(cx, seq, pos, cur, &blocks, prelude); }
        }
        for ip in LOOP_END..N_PHYS { cur = self.layer(cx, seq, pos, ip, ip, cur, &mut blocks, None, &mut va, &[]); }

        let e = &cx.e;
        if logits {
            if cd {
                // Fused --loop-cd lm_head: output_mix into ar.fout, then read output.weight ONCE for
                // both ar.fout (final) and ar.fout2 (deferred early contrast), folding in registers.
                self.output_mix(e, cur, &blocks, ar.fout);
                self.mv_loopcd(e, ar.fout, ar.fout2, ar.logits, alpha);
            } else {
                self.output_logits(e, cur, &blocks, ar.logits);
            }
        }
        if logits && argmax {
            let nparts = 128u32;
            let am = ArgmaxArgs { logits_off: ar.logits, n: self.n_vocab as u32, part_off: ar.amax, nparts,
                                  out_index: (self.tok_base(seq) + pos + 1) as u32, pad: [0; 3] };
            self.go(e, C_ARGMAX, "k_argmax1", &am, (nparts as usize, 1, 1), 1024);
            self.go(e, C_ARGMAX, "k_argmax2", &am, (1, 1, 1), 32);
        }
    }

    /// Final output mix + RMSNorm on a hidden state, into `dst` (2304 floats).
    fn output_mix(&self, e: &Enc, cur: usize, blocks: &[usize], dst: u32) {
        let mut st = blocks.to_vec();
        st.push(cur);
        let j = self.mix_job(&st, self.output_res_query as i32, 1, &[dst], &[self.output_norm as i32]);
        self.mix(e, C_OMIX, &[j]);
    }

    /// Fused --loop-cd lm_head: one pass over output.weight for `(in_last, in_early)` -> `dst`.
    fn mv_loopcd(&self, e: &Enc, in_last: u32, in_early: u32, dst: u32, alpha: f32) {
        let mut seg = Self::seg(&self.output, in_last, dst);
        let strict = strict_parity();
        let blend_q8 = !strict && seg.wtype == T_Q8_0 && (seg.k as usize) <= 4096 && seg.k % 32 == 0;
        if blend_q8 {
            seg.nrows = self.n_vocab as u32;
        }
        let nr: u32 = if strict { 8 } else if seg.wtype == T_Q8_0 { 4 } else { 8 };
        seg.pad[0] = if strict { 0 } else { nr };
        let tg = seg.nrows.div_ceil(4 * nr);
        let a = LoopCdMvArgs {
            seg, early_off: in_early, n_vocab: self.n_vocab as u32, ntok: 1, tstride: 0, alpha,
            pad: [blend_q8 as u32, 0, 0],
        };
        self.go(e, C_LMHEAD, "k_mv_loopcd", &a, (tg as usize, 1, 1), 128);
    }

    /// The head of the model: the final output mix and lm_head on a hidden state, into `dst`.
    fn output_logits(&self, e: &Enc, cur: usize, blocks: &[usize], dst: u32) {
        let ar = self.ar;
        self.output_mix(e, cur, blocks, ar.fout);
        self.mv(e, C_LMHEAD, &[Self::seg(&self.output, ar.fout, dst)]);
    }

    /// `--loop-cd`: the contrast pass's post-tail hidden vector into `ar.fout2` (deferring lm_head
    /// so `mv_loopcd` reads output.weight once for both passes).
    ///
    /// The tail writes this position's K/V and advances the per-slot conv state, so it runs *before* the
    /// real tail (which overwrites the K/V at this position with the correct values) and the conv state of
    /// those slots is saved first, then put back: the real tail then sees exactly the inputs it would have
    /// seen without --loop-cd (the ring shift is not idempotent, so without the restore the real tail would
    /// read a history that had been advanced twice). Both `--kv-disk` tiers work: dense `step_on` plans
    /// cold reads for the contrast tail in execution order, and paged `pg_step_on` replays the cold rounds
    /// for the full-attention tail layer.
    fn contrast_logits(&self, cx: &mut Cx, seq: usize, pos: usize, cur: usize, blocks: &[usize], prelude: usize) {
        self.cs_bak(&cx.e, seq, 0);
        // `prelude` is pinned: passes after this one still feed it to their layers, and the scheduler is
        // the same round-robin pool the step's own layers draw their temporaries from
        let (mut early, pinned) = (cur, [prelude]);
        let mut st = blocks.to_vec();
        let mut va = VecAlloc { next: 1, n: N_VEC };
        for ip in LOOP_END..N_PHYS { early = self.layer(cx, seq, pos, ip, ip, early, &mut st, None, &mut va, &pinned); }
        self.output_mix(&cx.e, early, &st, self.ar.fout2);
        self.cs_bak(&cx.e, seq, 1);
    }

    /// --loop-cd at the prefill's last position: the gathered snapshot through the tail, into `ar.fout2`.
    /// Unlike the decode path this runs *after* the real tail, because the tail slots' keys for the earlier
    /// tokens of the chunk exist only then -- so both the K/V row at this position and the conv state are
    /// already written and have to be saved and put back around the contrast.
    fn prefill_contrast(&self, cx: &mut Cx, seq: usize, pos: usize, dv: &[usize]) {
        assert!(!self.tier_on(), "prefill needs the whole cache in memory: call tier_leave() first");
        let (blocks, cur) = dv.split_at(dv.len() - 1);
        self.cs_bak(&cx.e, seq, 0);
        self.kv_row_bak(&cx.e, seq, pos, 0);
        let (mut early, mut st) = (cur[0], blocks.to_vec());
        let mut va = VecAlloc { next: 1, n: N_VEC };
        // the prefill does not use the upload counter (`done`); the decode path derives arena offsets from
        // it, so start it at zero and hand it back untouched
        let saved = self.done.replace(0);
        for ip in LOOP_END..N_PHYS { early = self.layer(cx, seq, pos, ip, ip, early, &mut st, None, &mut va, dv); }
        self.done.set(saved);
        self.output_mix(&cx.e, early, &st, self.ar.fout2);
        self.kv_row_bak(&cx.e, seq, pos, 1);
        self.cs_bak(&cx.e, seq, 1);
    }

    /// --loop-cd: the six tail slots' conv state of one stream, out to `cs_bak` (dir 0) or back (dir 1).
    /// `tok` selects the backup set: a batched step saves every stream's tail.
    fn cs_bak_tok(&self, e: &Enc, seq: usize, tok: usize, dir: u32) {
        let slot = (NCH * 3) as u32;                                  // conv-state floats per K/V slot
        let (off, n) = (self.cs_off(seq, LOOP_END), ((N_PHYS - LOOP_END) as u32) * slot);
        e.buf(&self.cs_bak, tok * n as usize * 4, 8);
        self.go(e, C_LOOPCD, "k_loopcd_cs", &CsBakArgs { off, n, dir, pad: 0 }, ((n as usize).div_ceil(256), 1, 1), 256);
        e.unbind(8);
    }
    fn cs_bak(&self, e: &Enc, seq: usize, dir: u32) { self.cs_bak_tok(e, seq, seq, dir) }

    /// --loop-cd on the prefill path: the tail slots' K/V row at `pos`, out to `kv_bak` (dir 0) or back
    /// (dir 1). One table entry per (slot, K or V); the sliding-window slots and the full-attention slots
    /// live in different buffers, so they are two dispatches with an entry each per slot.
    fn kv_row_bak(&self, e: &Enc, seq: usize, pos: usize, dir: u32) {
        if self.paged_decode() { return self.kv_row_bak_paged(e, seq, pos, dir); }
        let nu = (HD * self.kvb / 4) as u32;                          // uints per kv row (128 halves / 4)
        for (swa, half) in [(true, 0usize), (false, 12 * NKV * nu as usize)] {
            let mut a = KvBakArgs { dir, nu, ..Default::default() };
            let mut owner = None;
            for slot in LOOP_END..N_PHYS {
                if self.slot_kind[slot].0 != swa { continue; }
                let (kb, vb, cap) = self.kv_slot(slot);
                let idx = if swa { pos % cap as usize } else { pos };
                // the engine's K/V offsets are in cache elements (kvb bytes each); the copy kernel works in
                // uints, and HD * kvb is a multiple of four for both cache element sizes
                let row = ((idx * HD) * self.kvb / 4) as u32;         // uint offset of group 0's row
                a.stride = (cap as usize * HD * self.kvb / 4) as u32;
                for base in [kb, vb] {
                    let n = a.n as usize;
                    a.src[n] = base * self.kvb as u32 / 4 + row;
                    a.dst[n] = (half + n * NKV * nu as usize) as u32;
                    a.n += 1;
                }
                owner = Some(swa);
            }
            let Some(swa) = owner else { continue };
            assert!(a.n as usize <= 12);
            let buf = if swa { self.kv_swa.borrow() } else { self.kv_full.borrow() };
            e.buf(&buf, 0, 3);
            e.buf(&self.kv_bak, 0, 8);
            self.go(e, C_LOOPCD, "k_loopcd_kv", &a, (NKV, a.n as usize, 1), 64);
            e.unbind(8);
            drop(buf);
        }
    }

    /// `kv_row_bak` on pages: the same row, addressed through the stream's page table (one dispatch per
    /// kind, since a kind's slots share a pool and a table). Byte copies, so a kv8 row moves whole.
    fn kv_row_bak_paged(&self, e: &Enc, seq: usize, pos: usize, dir: u32) {
        let pg = self.paged.borrow();
        let p = pg.as_ref().expect("paged pool");
        assert!(seq < p.seqs.len(), "stream {seq} of {}", p.seqs.len());
        for (kind, swa) in [(0usize, true), (1, false)] {
            let (class, table) = if swa { (&p.swa, &p.seqs[seq].swa) } else { (&p.full, &p.seqs[seq].full) };
            let use_kv4 = !swa && self.kv4;
            let base_off = (kind * 12 * NKV * HD * self.kvb) as u32;
            let row = if use_kv4 { 68u32 } else { (HD * self.kvb) as u32 };
            let mut a = KvBakPagedArgs { dir, n_pages: class.n_pages as u32, pt_wrap: table.wrap, pos: pos as u32, ..Default::default() };
            for slot in LOOP_END..N_PHYS {
                if self.slot_kind[slot].0 != swa { continue; }
                for _ in 0..2 {                                    // K and V
                    let n = a.n as usize;
                    a.slot[n] = self.slot_kind[slot].1 as u32;
                    a.dst[n] = base_off + n as u32 * NKV as u32 * row;
                    a.n += 1;
                }
            }
            if a.n == 0 { continue; }
            e.buf(&class.buf, 0, 3);
            e.buf(&self.kv_bak, 0, 8);
            e.buf(&p.tables[pos & 1], table.off * 4, 9);      // this stream's stripe of the table
            self.go(e, C_LOOPCD, if use_kv4 { "k_loopcd_kv4_paged" } else { "k_loopcd_kv_paged" }, &a, (NKV, a.n as usize, 1), if use_kv4 { 32 } else { 128 });
            e.unbind(8);
            e.unbind(9);
        }
        e.buf(&self.kv_swa.borrow(), 0, 3);
    }

    #[allow(clippy::too_many_arguments)]
    fn layer(&self, cx: &mut Cx, seq: usize, pos: usize, slot: usize, ip: usize, cur: usize, blocks: &mut Vec<usize>,
             msg: Option<(usize, usize)>, va: &mut VecAlloc, pinned: &[usize]) -> usize {
        if self.done.get() >= self.stop.get() { return cur; }
        self.done.set(self.done.get() + 1);
        let e = &cx.e;
        let l = &self.layers[ip];
        let ar = self.ar;
        let ctl = msg.map(|_| &self.loops[ip - LOOP_START]);
        let cs_slot = self.cs_off(seq, slot);

        // ---- attention inputs: depth mix (+ loop control) -> normalized q/k/v inputs
        let norms: [i32; 3] = if l.swa { [l.attn_norm; 3] } else { [l.q_inp_norm, l.k_inp_norm, l.v_inp_norm] };
        let mut st = blocks.clone(); st.push(cur);
        let nq = if l.attn_res_query >= 0 { l.n_attn_q } else { 1 };
        let xin: [u32; 3];
        if let Some(lw) = ctl {
            let (b0, b1) = msg.unwrap();
            // raw mixed inputs u_j -> inp[j]; RMSNorm'd copies -> cat[j][0:E]; messages m_j -> msg[j], normalized -> cat[j][E:2E]
            let mut ja = self.mix_job(&st, l.attn_res_query, nq, &ar.inp[..nq as usize], &[]);
            if l.swa { ja.ncopy[0] = [ar.cat[0] as i32, ar.cat[1] as i32, ar.cat[2] as i32]; }
            else { for j in 0..3 { ja.ncopy[j][0] = ar.cat[j] as i32; } }
            let mut jm = self.mix_job(&[b0, b1], lw.msg_query as i32, 4, &ar.msg, &[]);
            for j in 0..4 { jm.ncopy[j][0] = (ar.cat[j] + E as u32) as i32; }
            self.mix(e, C_MIXA, &[ja, jm]);
            let mut cj = Vec::new();
            for j in 0..3 {
                let u = if l.swa { ar.inp[0] } else { ar.inp[j] };
                cj.push(CtrlJob { u_off: u, m_off: ar.msg[j], d_off: lw.down[j], out_off: ar.ctrlg[j], gain_off: lw.gain[j],
                                  forget_off: lw.forget[j], res_out: ar.cin[j], ss_off: ar.ssp[j], norm_w: norms[j], ctr: 8 + j as u32 });
            }
            self.ctrl_dec(e, &cj, None);
            xin = ar.cin;
        } else {
            let nn: Vec<i32> = if l.swa { vec![l.attn_norm] } else { norms.to_vec() };
            self.mix(e, C_MIXA, &[self.mix_job(&st, l.attn_res_query, nq, &ar.inp[..nq as usize], &nn)]);
            xin = if l.swa { [ar.inp[0]; 3] } else { [ar.inp[0], ar.inp[1], ar.inp[2]] };
        }
        // ---- fused projections (one dispatch)
        let mut segs = vec![Self::seg(&l.wq, xin[0], ar.q), Self::seg(&l.wgate, xin[0], ar.gate), Self::seg(&l.wrel, xin[0], ar.rel),
                            Self::seg(&l.wsink, xin[0], ar.sink), Self::seg(&l.wk, xin[1], ar.k), Self::seg(&l.wv, xin[2], ar.v)];
        if let (Some(kp), Some(vp)) = (&l.kconvp, &l.vconvp) { segs.push(Self::seg(kp, xin[1], ar.kdyn)); segs.push(Self::seg(vp, xin[2], ar.vdyn)); }
        self.mv(e, C_QKV, &segs);
        if let Some(p) = self.persona.borrow().as_ref() {
            if p.has_attn_lora() {
                let (l0, l1) = (&p.ad0.layers[ip], &p.ad1.layers[ip]);
                use crate::persona::LinSpec;
                let specs = [
                    LinSpec { p0: l0.wq, p1: l1.wq, x_off: xin[0], y_off: ar.q, in_half: false, out_half: false },
                    LinSpec { p0: l0.wgate, p1: l1.wgate, x_off: xin[0], y_off: ar.gate, in_half: false, out_half: false },
                    LinSpec { p0: l0.wrel, p1: l1.wrel, x_off: xin[0], y_off: ar.rel, in_half: false, out_half: false },
                    LinSpec { p0: l0.wsink, p1: l1.wsink, x_off: xin[0], y_off: ar.sink, in_half: false, out_half: false },
                    LinSpec { p0: l0.wk, p1: l1.wk, x_off: xin[1], y_off: ar.k, in_half: false, out_half: false },
                    LinSpec { p0: l0.wv, p1: l1.wv, x_off: xin[2], y_off: ar.v, in_half: false, out_half: false },
                ];
                p.encode_lin(self, e, 1, ar.plora_tmp, &specs);
            }
        }
        // ---- attention (split-K) with the split combine + output gate fused into the last split per kv group
        let (kb, vb, kcap) = self.kv_slot(slot);
        let tau = if l.swa { 1.0 } else { 1.0 + self.log_alpha * (((pos + 1) as f32 / self.log_floor).max(1.0)).ln() };
        let base = AttnArgs {
            pos: pos as u32, cap: kcap, k_base: kb, v_base: vb, cs_off: cs_slot,
            q_off: ar.q, k_off: ar.k, v_off: ar.v, r_off: ar.rel, sink_off: ar.sink,
            kdyn_off: if l.swa { -1 } else { ar.kdyn as i32 }, vdyn_off: if l.swa { -1 } else { ar.vdyn as i32 }, part_off: ar.part,
            kconv_w: l.k_conv, vconv_w: l.v_conv, qclip_w: l.q_clip, relclip_w: l.rel_clip, relbias_w: l.rel_bias, tau,
            ctr: 0, gate_off: ar.gate, out_off: ar.attn_g, gstr: kcap * HD as u32, istr: HD as u32, ..Default::default()
        };
        let nsplit;
        if self.dense_tier_on() {
            // disk tier: the keys older than the hot ring come from the file (staged in chunks, each its own dispatch writing
            // its share of the split partials); the hot ring is one more dispatch and also stores this token's K/V
            let t = self.tier.as_ref().unwrap();
            let exec = self.done.get() - 1;
            let x = t.execs.borrow()[exec];
            let chunks: Vec<(usize, Chunk)> = t.plan.borrow().iter().cloned().enumerate().filter(|(_, c)| c.exec == exec).collect();
            for (k, c) in chunks {
                self.tier_load(cx, k);
                let e = &cx.e;
                let off = ((t.half.get() * (t.stg.borrow().length() / 2) + c.off) / self.kvb) as u32;  // in cache elements
                let a = AttnArgs { nkeys: (c.c1 - c.c0) as u32, first_pos: c.c0 as u32, ring: 0, idx0: c.c0 as u32, k_base: off, v_base: off + (NKV * HD) as u32,
                                   gstr: HD as u32, istr: (2 * NKV * HD) as u32, kps: c.kps as u32, nsplit: x.nsplit as u32, sp0: c.sp0 as u32, noown: 1, pad: 1, ..base };
                e.buf(&t.stg.borrow(), 0, 3);
                self.go(e, C_ATTN, "k_attn", &a, (c.ns, NKV, 1), 128);
            }
            let e = &cx.e;
            let a = AttnArgs { nkeys: (pos + 1 - x.b) as u32, first_pos: x.b as u32, ring: 1, kps: x.kps as u32, nsplit: x.nsplit as u32, sp0: x.sp0 as u32, pad: 1, ..base };
            self.bind_kv(e, l.swa);
            self.go(e, C_ATTN, "k_attn", &a, (x.ns, NKV, 1), 128);
            let total = x.nsplit;
            nsplit = total;
        } else if let (false, Some(pr)) = (l.swa, self.prune.borrow().as_ref()) {
            // dev: far keys from the selection, recent keys from the cache
            let fi = self.slot_kind[slot].1;
            let spl = |nk: usize| { let kps = KPS_CHUNK * nk.div_ceil(KPS_CHUNK * SPLITS); (kps, nk.div_ceil(kps)) };
            let nb = if pr.use_sum { pr.rows } else { pr.rows - 1 };
            let ((k1, n1), (k2, n2)) = (if nb > 0 { spl(nb) } else { (32, 0) }, spl(pos + 1 - pr.r0));
            if nb > 0 {
                let kb2 = (fi * 2 * NKV * pr.rows * HD) as u32;
                let a = AttnArgs { nkeys: nb as u32, first_pos: 0, ring: 0, cap: pr.rows as u32, k_base: kb2, v_base: kb2 + (NKV * pr.rows * HD) as u32,
                                   gstr: (pr.rows * HD) as u32, kps: k1 as u32, nsplit: (n1 + n2) as u32, sp0: 0, noown: 1, pad: 1,
                                   lastbias: if pr.use_sum { pr.lastbias } else { 0.0 }, ..base };
                e.buf(&pr.bag, 0, 3);
                self.go(e, C_ATTN, "k_attn", &a, (n1, NKV, 1), 128);
            }
            let a = AttnArgs { nkeys: (pos + 1 - pr.r0) as u32, first_pos: pr.r0 as u32, ring: 0, kps: k2 as u32, nsplit: (n1 + n2) as u32, sp0: n1 as u32, pad: 1, ..base };
            self.bind_kv(e, false);
            self.go(e, C_ATTN, "k_attn", &a, (n2, NKV, 1), 128);
            nsplit = n1 + n2;
        } else {
            let swa_floor = if l.swa && self.paged_decode() { self.swa_min_kpos(seq).min(pos) } else { 0 };
            let first_pos = if l.swa { (pos + 1).saturating_sub(EXT).max(swa_floor) } else { 0 };
            let nkeys = pos + 1 - first_pos;
            let kps = Self::split_kps(nkeys);
            let mut nsplit_local = nkeys.div_ceil(kps);
            if self.paged_decode() {
                // same split-K geometry over the page table; only the K/V row address differs from k_attn_d
                let parity = pos & 1;
                let tiered = !l.swa && self.pg_tier_on();
                let use_kv4 = !l.swa && self.kv4;
                let slot_i = self.slot_kind[slot].1;
                let total_pages = pos / crate::paged::KV_BLK + 1;
                let sparse_active = !l.swa && seq == 0 && cx.cb.is_some()
                    && self.sparse.borrow().as_ref().is_some_and(|st| {
                        st.cfg.candidate_range(total_pages).is_some_and(|(_, c1)| st.summarized_to.get() >= c1)
                    });
                let (stage_pages, res_page) = if tiered {
                    let d = self.pgd();
                    let d = d.as_ref().unwrap();
                    (2 * d.per_half, d.res_page.get())
                } else { (0, 0) };

                if sparse_active {
                    // Paged sparse full-attention: score candidate pages on GPU via Quest summaries,
                    // pick top-K + sink + recent, and (when --kv-disk is on) stream ONLY selected cold pages!
                    // Using MAX_SPLIT (pps = 1 for <=256 selected pages) puts 1 logical page per split in
                    // both resident and --kv-disk paths so the split-K reduction is bit-for-bit identical (0e0)
                    // and better saturates GPU CUs.
                    let sel = self.sparse_score_and_select(cx, slot_i, total_pages, ar.q, l.q_clip, tau);
                    let kname = if use_kv4 { "k_attn_paged_kv4_sparse_d" } else { "k_attn_paged_sparse_d" };
                    if tiered {
                        let (cold_sel, hot_sel) = crate::sparse::partition_disk_pages(&sel, res_page);
                        assert!(!hot_sel.is_empty(), "current position page must be resident");
                        if let Some(st) = self.sparse.borrow().as_ref() {
                            st.disk_pages_read.set(st.disk_pages_read.get() + cold_sel.len() as u64);
                            st.disk_pages_skipped.set(st.disk_pages_skipped.get() + res_page.saturating_sub(cold_sel.len()) as u64);
                        }
                        let per_half = { self.pgd().as_ref().unwrap().per_half };
                        let (pps_c, nsp_c) = if cold_sel.is_empty() { (1, 0) } else {
                            let (p, _) = crate::sparse::sparse_split_pages(cold_sel.len(), MAX_SPLIT / 2);
                            let p = p.min(per_half).max(1);
                            (p, cold_sel.len().div_ceil(p))
                        };
                        let (pps_h, nsp_h) = crate::sparse::sparse_split_pages(hot_sel.len(), MAX_SPLIT - nsp_c);
                        let tot_sp = nsp_c + nsp_h;
                        nsplit_local = tot_sp;
                        let rounds = crate::sparse::sparse_disk_rounds(cold_sel.len(), pps_c, per_half);
                        for r in rounds {
                            self.pg_sparse_round(cx, r, &cold_sel, slot_i, parity);
                            let e = &cx.e;
                            let d = self.pgd();
                            let db = d.as_ref().unwrap();
                            let st_ref = self.sparse.borrow();
                            let st = st_ref.as_ref().unwrap();
                            let sa = SparseAttnArgs {
                                pa: PagedAttnArgs {
                                    a: AttnArgs { nkeys: ((r.sel1 - r.sel0) * crate::paged::KV_BLK) as u32, first_pos: 0, ring: 0,
                                                  kps: (pps_c * crate::paged::KV_BLK) as u32, nsplit: tot_sp as u32, sp0: r.split0 as u32,
                                                  noown: 1, pad: 1, ..base },
                                    n_pages: stage_pages as u32, slot: 0, pt_wrap: 0, pad: (slot_i + 1) as u32,
                                },
                                n_sel: (r.sel1 - r.sel0) as u32, pps: pps_c as u32, sel_off: r.sel0 as u32, pad0: 0,
                            };
                            e.buf(&db.stg.borrow(), 0, 3);
                            e.buf(&db.tabs[parity], 0, 8);
                            e.buf(&st.sel_buf, 0, 9);
                            drop(st_ref);
                            drop(d);
                            self.go(e, C_ATTN, kname, &sa, (r.split1 - r.split0, NKV, 1), 128);
                            e.unbind(9);
                        }
                        let e = &cx.e;
                        let (n_pages, wrap) = {
                            let pg = self.paged.borrow();
                            let p = pg.as_ref().unwrap();
                            (p.full.n_pages as u32, p.seqs[seq].full.wrap)
                        };
                        let sa = SparseAttnArgs {
                            pa: PagedAttnArgs {
                                a: AttnArgs { nkeys: (hot_sel.len() * crate::paged::KV_BLK) as u32, first_pos: 0, ring: 0,
                                              kps: (pps_h * crate::paged::KV_BLK) as u32, nsplit: tot_sp as u32, sp0: nsp_c as u32,
                                              pad: 1, ..base },
                                n_pages, slot: slot_i as u32, pt_wrap: wrap, pad: 0,
                            },
                            n_sel: hot_sel.len() as u32, pps: pps_h as u32, sel_off: cold_sel.len() as u32, pad0: 0,
                        };
                        self.bind_paged(e, seq, false, parity);
                        { let st = self.sparse.borrow(); e.buf(&st.as_ref().unwrap().sel_buf, 0, 9); }
                        self.go(e, C_ATTN, kname, &sa, (nsp_h, NKV, 1), 128);
                        e.unbind(8);
                        e.unbind(9);
                    } else {
                        // Resident sparse full-attention: 1 page per split (pps=1 for <=256 selected pages),
                        // matching the tiered split-K reduction order bit-for-bit.
                        let (pps, nsp) = crate::sparse::sparse_split_pages(sel.len(), MAX_SPLIT);
                        nsplit_local = nsp;
                        let e = &cx.e;
                        self.bind_paged(e, seq, false, parity);
                        { let st = self.sparse.borrow(); e.buf(&st.as_ref().unwrap().sel_buf, 0, 9); }
                        let (n_pages, wrap) = {
                            let pg = self.paged.borrow();
                            let p = pg.as_ref().unwrap();
                            (p.full.n_pages as u32, p.seqs[seq].full.wrap)
                        };
                        let sa = SparseAttnArgs {
                            pa: PagedAttnArgs {
                                a: AttnArgs { nkeys: (sel.len() * crate::paged::KV_BLK) as u32, first_pos: 0, ring: 0,
                                              kps: (pps * crate::paged::KV_BLK) as u32, nsplit: nsp as u32, pad: 0, ..base },
                                n_pages, slot: slot_i as u32, pt_wrap: wrap, pad: 0,
                            },
                            n_sel: sel.len() as u32, pps: pps as u32, sel_off: 0, pad0: 0,
                        };
                        self.go(e, C_ATTN, kname, &sa, (nsp, NKV, 1), 128);
                        e.unbind(8);
                        e.unbind(9);
                    }
                } else if tiered {
                    // the cold splits read the file: each staging round is its own dispatch over the same
                    // split-K geometry, and the resident pages finish the remaining splits
                    let kname = if use_kv4 { "k_attn_paged_kv4_d" } else { "k_attn_paged_d" };
                    let (b, rkps) = { let d = self.pgd(); d.as_ref().unwrap().boundary.get() };
                    let sp0 = b / rkps;
                    let rounds: Vec<crate::pgdisk::Round> = self.pgd().as_ref().unwrap().rounds.borrow().clone();
                    for r in rounds {
                        self.pg_round(cx, r, slot_i, parity);
                        let e = &cx.e;
                        let d = self.pgd();
                        let db = d.as_ref().unwrap();
                        let pa = PagedAttnArgs { a: AttnArgs { nkeys: ((r.split1 - r.split0) * rkps) as u32, first_pos: (r.split0 * rkps) as u32,
                                                               ring: 0, kps: rkps as u32, nsplit: nsplit_local as u32, sp0: r.split0 as u32,
                                                               noown: 1, pad: 1, ..base },
                                                 n_pages: stage_pages as u32, slot: 0, pt_wrap: 0, pad: (slot_i + 1) as u32 };
                        e.buf(&db.stg.borrow(), 0, 3);
                        e.buf(&db.tabs[parity], 0, 8);
                        drop(d);
                        self.go(e, C_ATTN, kname, &pa, (r.split1 - r.split0, NKV, 1), 128);
                    }
                    let e = &cx.e;
                    let (n_pages, wrap) = {
                        let pg = self.paged.borrow();
                        let p = pg.as_ref().unwrap();
                        (p.full.n_pages as u32, p.seqs[seq].full.wrap)
                    };
                    let pa = PagedAttnArgs { a: AttnArgs { nkeys: (pos + 1 - b) as u32, first_pos: b as u32, ring: 0,
                                                           kps: rkps as u32, nsplit: nsplit_local as u32, sp0: sp0 as u32, pad: 1, ..base },
                                             n_pages, slot: slot_i as u32, pt_wrap: wrap, pad: 0 };
                    self.bind_paged(e, seq, false, parity);
                    self.go(e, C_ATTN, kname, &pa, (nsplit_local - sp0, NKV, 1), 128);
                    e.unbind(8);
                } else {
                    let kname = if use_kv4 { "k_attn_paged_kv4_d" } else { "k_attn_paged_d" };
                    self.bind_paged(e, seq, l.swa, parity);
                    let (n_pages, wrap) = {
                        let pg = self.paged.borrow();
                        let p = pg.as_ref().unwrap();
                        if l.swa { (p.swa.n_pages as u32, p.seqs[seq].swa.wrap) } else { (p.full.n_pages as u32, p.seqs[seq].full.wrap) }
                    };
                    let pa = PagedAttnArgs { a: AttnArgs { nkeys: nkeys as u32, first_pos: (pos + 1 - nkeys) as u32, ring: 0,
                                                           kps: kps as u32, nsplit: nsplit_local as u32, pad: 0, ..base },
                                             n_pages, slot: slot_i as u32, pt_wrap: wrap, pad: 0 };
                    self.go(e, C_ATTN, kname, &pa, (nsplit_local, NKV, 1), 128);
                    e.unbind(8);
                }
            } else {
                // ---- attention (split-K) with the split combine + output gate fused into the last split per kv group
                self.bind_kv(e, l.swa);
                let aa = AttnArgs { nkeys: nkeys as u32, first_pos: (pos + 1 - nkeys) as u32, ring: l.swa as u32, kps: kps as u32, nsplit: nsplit_local as u32,
                                    pad: 0, ..base };
                // k_attn_d is src/hip_attn.hip's copy of the generated kernel with the value pass's eight
                // loads issued up front (bit-identical; the tier and prune paths above keep k_attn)
                self.go(e, C_ATTN, "k_attn_d", &aa, (nsplit_local, NKV, 1), 128);
            }
            nsplit = nsplit_local;
        }
        let e = &cx.e;
        let need_combine = self.dense_tier_on() || (!l.swa && self.pg_tier_on()) || self.prune.borrow().is_some();
        if need_combine {
            let ca = CombineArgs { part_off: ar.part, nsplit: nsplit as u32, gate_off: ar.gate, out_off: ar.attn_g };
            if !l.swa && self.kv4 {
                let c4 = CombineKv4Args { c: ca, slot: self.slot_kind[slot].1 as u32, pad0: 0, pad1: 0, pad2: 0 };
                self.go(e, C_COMB, "k_attn_combine_kv4", &c4, (NH, 1, 1), 128);
            } else {
                self.go(e, C_COMB, "k_attn_combine", &ca, (NH, 1, 1), 128);
            }
        }
        // ---- output projection + post-conv (+ residual unless this layer starts a new block)
        let block_start = ip % BLOCK == 0;
        let mut live: Vec<usize> = blocks.clone(); live.push(cur); live.extend_from_slice(pinned);
        let mid = va.alloc(&live);
        let wo_lora = self.persona.borrow().as_ref().is_some_and(|p| p.has_attn_lora());
        if wo_lora {
            let so = Self::seg(&l.wo, ar.attn_g, ar.plora_wo);
            self.mv(e, C_WO, &[so]);
            if let Some(p) = self.persona.borrow().as_ref() {
                let (l0, l1) = (&p.ad0.layers[ip], &p.ad1.layers[ip]);
                let sp = [crate::persona::LinSpec { p0: l0.wo, p1: l1.wo, x_off: ar.attn_g, y_off: ar.plora_wo, in_half: false, out_half: false }];
                p.encode_lin(self, e, 1, ar.plora_tmp, &sp);
            }
            let pc = crate::persona::PostConvDecArgs {
                y_off: ar.plora_wo, out_off: Arena::vec(mid),
                cs_off: cs_slot + (2 * NKV * HD * 3) as u32, convw_off: l.attn_post_conv,
                res_off: if block_start { -1 } else { Arena::vec(cur) as i32 },
                pad0: 0, pad1: 0, pad2: 0,
            };
            self.go(e, C_WO, "k_postconv_dec", &pc, (E / 256, 1, 1), 256);
        } else {
            let mut so = Self::seg(&l.wo, ar.attn_g, Arena::vec(mid));
            so.epi = 1; so.res_off = if block_start { -1 } else { Arena::vec(cur) as i32 };
            so.cs_off = cs_slot + (2 * NKV * HD * 3) as u32; so.convw_off = l.attn_post_conv;
            self.mv(e, C_WO, &[so]);
        }
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::PostAttn, Arena::vec(mid), 0, 1, 0);
        if block_start { blocks.push(cur); }
        // ---- FFN input: depth mix (+ control) -> normalized
        let mut st = blocks.clone(); st.push(mid);
        // INK_FUSE_MIX: the mix runs on block 0 of the matvec that consumes it (ctrl_dec's controller, or the
        // router) instead of a dispatch of its own; default is the two-dispatch path
        let fuse = fuse_mix();
        let (x_off, mixf) = if let Some(lw) = ctl {
            let mut jf = self.mix_job(&st, l.ffn_res_query as i32, 1, &[ar.fin], &[]);
            jf.ncopy[0][0] = ar.cat[3] as i32;
            let job = CtrlJob { u_off: ar.fin, m_off: ar.msg[3], d_off: lw.down[3], out_off: ar.ctrlg[3], gain_off: lw.gain[3],
                                forget_off: lw.forget[3], res_out: ar.finc, ss_off: ar.ssp[3], norm_w: l.ffn_norm as i32, ctr: 11 };
            if fuse {
                self.ctrl_dec(e, &[job], Some(&jf));
            } else {
                self.mix(e, C_MIXF, &[jf]);
                self.ctrl_dec(e, &[job], None);
            }
            (ar.finc, None)
        } else {
            let jf = self.mix_job(&st, l.ffn_res_query as i32, 1, &[ar.fin], &[l.ffn_norm as i32]);
            if fuse { (ar.fin, Some(jf)) } else { self.mix(e, C_MIXF, &[jf]); (ar.fin, None) }
        };
        // ---- router with fused top-k (last threadgroup)
        let sel = ar.sel_log + ((self.done.get() - 1) * 16) as u32;
        let rpost = MvArgs { post: 1, ctr: 12, bias_off: l.exp_bias, sel_off: sel, wscale: self.wscale, ..Default::default() };
        self.mv_post_mix(e, C_ROUTER, &[Self::seg_pb(l.router, NEXP as u32, E as u32, x_off, ar.rlog)], rpost, mixf.as_ref());
        let mut live: Vec<usize> = blocks.clone(); live.push(mid); live.extend_from_slice(pinned);
        let out = va.alloc(&live);
        let ma = MoeArgs {
            logits_off: ar.rlog, bias_off: l.exp_bias, sel_off: sel, x_off,
            norm_off: -1, ss_off: -1, ss_n: 0, eps: self.eps,
            gu_lo: l.gu.off as u32, gu_hi: (l.gu.off >> 32) as u32, gu_expert_bytes: l.gu.expert_bytes as u32, gu_row_bytes: l.gu.row_bytes,
            gu_type: l.gu.ty, act_off: ar.act, wscale: self.wscale, beta: self.situ_beta, lbeta: self.situ_lbeta,
            dn_lo: l.dn.off as u32, dn_hi: (l.dn.off >> 32) as u32, dn_expert_bytes: l.dn.expert_bytes as u32, dn_row_bytes: l.dn.row_bytes,
            dn_type: l.dn.ty, out_off: Arena::vec(out), res_off: Arena::vec(mid) as i32, cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32,
            convw_off: l.ffn_post_conv, pad: [0; 3],
        };
        // ---- experts
        #[cfg(debug_moe)]
        {
            let selv: Vec<i32> = self.act.borrow().read_at::<f32>((sel as usize) * 4, 8).iter().map(|f| *f as i32).collect();
            let wv: Vec<f32> = self.act.borrow().read_at::<f32>((sel as usize + 8) * 4, 4);
            let xv: Vec<f32> = self.act.borrow().read_at::<f32>((x_off as usize) * 4, 4);
            eprintln!("[dbg] ip={ip} gu={:#x} dn={:#x} ebytes={} sel={:?} w={:?} x={:?}", l.gu.off, l.dn.off, l.gu.expert_bytes, selv, wv, xv);
        }
        let moe_lora = self.persona.borrow().as_ref().is_some_and(|p| p.has_moe_lora());
        // ---- host-tiered experts: the weights are in pinned host RAM already, so compute the whole branch
        // there (src/cpu_moe.rs) and leave the GPU only the short-conv epilogue. 9 KiB down + 9 KiB up
        // instead of ~46 MiB of expert weights per layer.
        let cpu_side = if moe_lora {
            crate::cpu_moe::MoeSide::None
        } else {
            self.cpu_moe.borrow().as_ref().map_or(crate::cpu_moe::MoeSide::None, |c| c.sides(l.gu.off, l.dn.off))
        };
        if cpu_side == crate::cpu_moe::MoeSide::Both {
            self.moe_cpu(e, &ma, l);
        } else if moe_lora {
            let p_ref = self.persona.borrow();
            let p = p_ref.as_ref().unwrap();
            p.encode_moe_a_dec(self, e, ip, false, sel, x_off, ar.plora_tmp);
            let la_gu = p.moe_b_args(ip, false, ar.plora_tmp);
            e.pso(&self.gpu.pso("k_moe_gu_lora"));
            e.bytes(&ma, 5);
            e.bytes(&la_gu, 8);
            e.dispatch((FF / 4, TOPK, 1), 128);
            e.barrier();

            p.encode_moe_a_dec(self, e, ip, true, sel, ar.act, ar.plora_tmp);
            let la_dn = p.moe_b_args(ip, true, ar.plora_tmp);
            e.pso(&self.gpu.pso("k_moe_down_lora"));
            e.bytes(&ma, 5);
            e.bytes(&la_dn, 8);
            e.dispatch((E / 4, 1, 1), 64);
            e.barrier();
        } else {
            // hip_dec.hip: 2 expert columns (4 rows) per wave, 4 waves per block
            self.go(e, C_GU, "k_moe_gu", &ma, (FF / 4, TOPK, 1), 128);
            // hip_dec.hip: rows per wave in MoeArgs.pad0 (4 default / 8 strict); 4 waves per block.
            // pad1 = 1 asks k_moe_down for the exact fp32-activation IQ4_NL dot; the default stages the
            // TOPK experts' SiTU activations as int8 (sdot4), which is 2x the GB/s in hip/gemmtest
            // (449 vs 224, 799 vs 398 GMAC/s) for a ~3e-3 activation error the greedy gates do not see.
            // INK_STRICT_PARITY=1 keeps the exact dot, like the rest of that geometry.
            let dn_rw: u32 = if strict_parity() { 8 } else { 4 };
            let dn_exact: u32 = strict_parity() as u32;
            let ma = MoeArgs { pad: [dn_rw, dn_exact, 0], ..ma };
            self.go(e, C_DOWN, "k_moe_down", &ma, ((E as u32 / dn_rw / 4) as usize, 1, 1), 128);
        }
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::PostFfn, Arena::vec(out), 0, 1, 0);
        self.last_out.set(out); self.last_mid.set(mid);
        out
    }

    /// The expert FFN of one decode step on the CPU (see `cpu_moe`): the branch itself runs on the host
    /// and the GPU only does the short-conv epilogue and the residual (`k_postconv_b` + `k_state_upd`,
    /// the pair the batched path already uses), so the conv state never leaves the device. This issues no
    /// GPU expert dispatch of its own: the geometry of `k_moe_gu`/`k_moe_down` lives in `layer` alone.
    fn moe_cpu(&self, e: &Enc, ma: &MoeArgs, l: &Layer) {
        let ar = self.ar;
        let gu_row = l.gu.row_bytes as usize;
        let dn_row = l.dn.row_bytes as usize;
        let gu_ty = crate::cpu_moe::GuTy::from_gguf(l.gu.ty).expect("cpu_moe: unsupported gate_up quant type");
        let dn_ty = crate::cpu_moe::DnTy::from_gguf(l.dn.ty).expect("cpu_moe: unsupported down quant type");
        let stream = self.gpu.stream();
        let act = self.act.borrow();
        let arena = act.dev_ptr();
        let yd = unsafe { (arena as *mut u8).add(ar.act as usize * 4) };
        {
            let mut cm_ref = self.cpu_moe.borrow_mut();
            let cm = cm_ref.as_mut().unwrap();
            // the host addresses (for an adopted half-tiered layer that is our own copy of the tensor)
            let (gp, dp) = cm.expert_ptrs(l.gu.off, l.dn.off).unwrap();
            let y = cm.layer(stream, arena, ma.x_off, ma.sel_off, gp, gu_row, gu_ty, dp, dn_row, dn_ty, ma.beta, ma.lbeta);
            unsafe { crate::cpu_moe::upload(stream, yd, y.as_ptr(), y.len() * 4) };
        }
        let cv = ConvBArgs { y_off: ar.act, ldy: E as u32, res_off: ma.res_off as u32, out_off: ma.out_off, cs_off: ma.cs_off, convw_off: ma.convw_off, has_res: 1, pad: 0 };
        self.go(e, C_DOWN, "k_postconv_b", &cv, (E / 256, 1, 1), 256);
        let su = StateArgs { x_off: ar.act, ldx: E as u32, cs_off: ma.cs_off, nch: E as u32, t: 1, pad: [0; 3] };
        self.go(e, C_DOWN, "k_state_upd", &su, (E / 256, 1, 1), 256);
    }

    // ======================================================================== batched decode (phase 3b)
    //
    // One token per stream, one token per dispatch: the decode kernels grow a token axis (`tstride`
    // floats between the arena slices, `cs_stride` between the conv-state regions) instead of running
    // the step once per stream. Each twin keeps a token's terms and their order, so a batched step is
    // bit-identical to `streams` single-stream steps; the weights are fetched once for every token
    // (the gate+up twin also unions the selected experts).
    //
    // Supported configuration: paged K/V, no disk tier, no prune, no persona/LoRA, no CPU experts,
    // no fused mix. Prefill stays per stream (`Session::prefill`).

    /// Allocate (or enlarge) the batched decode arena. Nothing may be in flight on the GPU.
    fn batch_arena(&self, ntok: usize) {
        let mut b = self.batched.borrow_mut();
        if b.as_ref().is_some_and(|d| d.ntok >= ntok) { return; }
        let stride = (self.ar.total as usize).div_ceil(64) * 64;
        let base = stride * ntok;
        let as_off = base as u32;
        let tiles_off = as_off + (ntok * TOPK) as u32;
        let ntiles_off = tiles_off + (ntok * TOPK * 3) as u32;
        // 3 slots of pre-quantized Q8_0 activations (aligned to 64 floats)
        const XQ_MAX: usize = 4096;
        const Q8_SLOTS: usize = 3;
        let xq_off = ((ntiles_off as usize + 4).div_ceil(64) * 64) as u32;
        let xq_floats = (Q8_SLOTS * MVB_MAX_NT * XQ_MAX) / 4;
        let xd_off = xq_off + xq_floats as u32;
        let xd_floats = Q8_SLOTS * MVB_MAX_NT * (XQ_MAX / 32);
        // Expert-grouped verify down-projection partials: [MVB_MAX_NT][TOPK][E] floats (~576 KiB)
        let dn_part_off = ((xd_off as usize + xd_floats).div_ceil(64) * 64) as u32;
        let dn_part_floats = MVB_MAX_NT * TOPK * E;
        let total = dn_part_off as usize + dn_part_floats;
        let buf = self.gpu.buffer(total * 4);
        *b = Some(BatchDec { buf, stride, ntok, as_off, tiles_off, ntiles_off, xq_off, xd_off, dn_part_off });
    }

    /// bytes the batched decode arena holds
    pub fn batch_bytes(&self) -> usize { self.batched.borrow().as_ref().map_or(0, |d| d.buf.length()) }

    fn bind_batch(&self, e: &Enc, d: &BatchDec) {
        e.buf(&self.w, 0, 0);
        e.buf(&self.pb, 0, 1);
        e.buf(&d.buf, 0, 2);
        e.buf(&self.kv_swa.borrow(), 0, 3);
        e.buf(&self.cs, 0, 4);
        e.buf(&self.toks, 0, 6);
        e.buf(&self.ctr, 0, 7);
    }

    /// Pack per-token stream slot IDs into one u32 (`seq + 1` in byte `b`; 0 falls back to `b`).
    fn pack_seq_map(items: &[(usize, usize)]) -> u32 {
        let mut map = 0u32;
        for (b, &(seq, _)) in items.iter().enumerate() {
            assert!(b < MVB_NT && seq < 255, "seq_map supports up to {MVB_NT} tokens and seq < 255");
            map |= ((seq as u32) + 1) << (b * 8);
        }
        map
    }

    /// one batched decode step: `poss[s]` is stream `s`'s position (its input token is in `toks`)
    pub fn step_batch(&self, poss: &[usize], logits: bool, argmax: bool) -> CmdBuf {
        let cb = self.gpu.cmd();
        self.encode_step_batch(&cb, poss, logits, argmax);
        cb.commit();
        cb
    }

    pub fn encode_step_batch(&self, cb: &CmdBuf, poss: &[usize], logits: bool, argmax: bool) {
        let items: Vec<(usize, usize)> = poss.iter().enumerate().map(|(s, &p)| (s, p)).collect();
        let greedy = vec![BatchSample::greedy(); poss.len()];
        self.encode_step_batch_seqs(cb, &items, logits, if argmax { Some(greedy.as_slice()) } else { None });
    }

    /// Fast single-stream decode step on `seq` (`encode_step_on` — uses the lean single-token
    /// `k_mv`/`k_moe_gu`/`k_moe_down`/`k_attn_paged*_d` kernels with zero `k_moe_tiles_dec_b`
    /// overhead) with GPU argmax or GPU top-k/top-p sampling writing directly into
    /// `TOKS[tok_base(seq) + pos + 1]`. Safe for 2-step GPU pipelining.
    pub fn step_single_sampled(&self, seq: usize, pos: usize, sample: BatchSample) -> CmdBuf {
        let cb = self.gpu.cmd();
        let mut cx = Cx { e: Enc::new(&cb), cb: None };
        self.encode_step_cx(&mut cx, seq, pos, true, sample.is_greedy());
        if !sample.is_greedy() {
            self.encode_batch_sample(
                &cx.e,
                &[(seq, pos)],
                &[sample],
                0,
                self.ar.logits,
                self.ar.amax,
                None,
            );
        }
        cx.e.end();
        cb.commit();
        cb
    }

    /// Batched decode step over an arbitrary active subset of streams `items[b] = (seq, pos)` with
    /// optional per-stream GPU sampling (greedy argmax or GPU top-k/top-p; never pulls full logits
    /// to host). Emitted tokens are written to `TOKS[tok_base(seq) + pos + 1]` and to the compact
    /// trailing slice `read_compact_tokens(items.len())`.
    pub fn step_batch_seqs(&self, items: &[(usize, usize)], logits: bool, sampling: Option<&[BatchSample]>) -> CmdBuf {
        let cb = self.gpu.cmd();
        self.encode_step_batch_seqs(&cb, items, logits, sampling);
        cb.commit();
        cb
    }

    pub fn encode_step_batch_seqs(&self, cb: &CmdBuf, items: &[(usize, usize)], logits: bool, sampling: Option<&[BatchSample]>) {
        assert!(self.paged_decode(), "the batched decode path is the paged path (INK_PAGED_KV=1)");
        assert!(items.len() >= 1 && items.len() <= self.streams,
            "a batched step decodes 1..=streams sequences");
        assert!(items.len() <= MVB_NT, "at most {MVB_NT} streams per batched dispatch");
        assert!(!self.tier_on(), "the disk tier is single-stream: batched decode cannot use it");
        assert!(self.prune.borrow().is_none(), "prune is a single-stream dev path");
        assert!(self.persona.borrow().is_none(), "persona/LoRA adapters are not part of the batched path");
        assert!(!fuse_mix(), "INK_FUSE_MIX is not part of the batched path");
        if let Some(samps) = sampling {
            assert_eq!(samps.len(), items.len(), "sampling slice length must match batch items");
        }
        for (i, &(seq, pos)) in items.iter().enumerate() {
            assert!(seq < self.streams, "stream {seq} of {}", self.streams);
            assert!(pos < self.max_ctx, "stream {seq} pos {pos} >= max_ctx {}", self.max_ctx);
            for &(other, _) in &items[..i] {
                assert_ne!(seq, other, "duplicate stream {seq} in batched decode step");
            }
        }
        self.batch_arena(items.len());
        let bd = self.batched.borrow();
        let d = bd.as_ref().unwrap();
        let ntok = items.len();
        let seq_map = Self::pack_seq_map(items);
        let e = Enc::new(cb);
        self.bind_batch(&e, d);
        self.encode_qualia_think_gpu(&e, items);
        // page mappings (+ COW if needed) first: both decode parities end up holding what this step reads
        for &(seq, pos) in items { self.paged_step_prepare(&e, seq, pos); }
        for (b, &(seq, pos)) in items.iter().enumerate() {
            let base = (b * d.stride) as u32;
            let ea = EmbedArgs { emb_lo: self.tok_embd.off as u32, emb_hi: (self.tok_embd.off >> 32) as u32, row_bytes: self.tok_embd.row_bytes,
                                 norm_off: self.tok_norm, out0: base, out1: base,
                                 tok_index: (self.tok_base(seq) + pos) as u32, ty: self.tok_embd.ty, eps: self.eps };
            self.go(&e, C_EMBED, "k_embed", &ea, (1, 1, 1), 256);
        }

        self.done.set(0);
        let mut va = VecAlloc { next: 1, n: N_VEC };
        let mut blocks: Vec<usize> = Vec::new();
        let mut cur = 0usize;
        // --loop-cd: contrast the logits of pass `cd_pass` against the final pass's (0 = off)
        let alpha = self.loop_cd.get();
        let cd_pass = self.loop_cd_pass.get().min(N_PASS - 1);
        let cd = logits && alpha != 0.0;
        for ip in 0..LOOP_START { cur = self.layer_batch(&e, items, seq_map, d, ip, ip, cur, &mut blocks, None, &mut va, &[]); }
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        let mut bank = (0usize, 0usize);
        for pass in 0..N_PASS {
            if pass > 0 { cur = prelude; blocks = prelude_blocks.clone(); }
            let msg = if pass > 0 { Some(bank) } else { None };
            let pinned: Vec<usize> = { let mut p = vec![prelude]; if pass > 0 { p.push(bank.0); p.push(bank.1); } p };
            for ip in LOOP_START..LOOP_END {
                cur = self.layer_batch(&e, items, seq_map, d, slot_of(pass, ip), ip, cur, &mut blocks, msg, &mut va, &pinned);
            }
            bank = (*blocks.get(prelude_blocks.len() + 1).unwrap_or(&0), cur);
            // the snapshot's arena vectors are handed back to the allocator by the next pass, so the
            // contrast tail has to run here, exactly as in the single-stream step
            if cd && pass == cd_pass { self.contrast_logits_batch(&e, items, seq_map, d, cur, &blocks, prelude); }
        }
        for ip in LOOP_END..N_PHYS { cur = self.layer_batch(&e, items, seq_map, d, ip, ip, cur, &mut blocks, None, &mut va, &[]); }

        if logits {
            if cd {
                self.output_mix_batch(&e, cur, &blocks, self.ar.fout, d, ntok);
                self.mv_loopcd_batch(&e, self.ar.fout, self.ar.fout2, self.ar.logits, alpha, d, ntok);
            } else {
                self.output_logits_batch(&e, cur, &blocks, self.ar.logits, d, ntok);
            }
        }
        if let Some(samps) = sampling {
            if logits {
                self.encode_batch_sample(&e, items, samps, d.stride as u32, self.ar.logits, self.ar.amax, Some(self.compact_tok_off() as u32));
            }
        }
        e.end();
    }

    /// Encode batched GPU argmax (if all streams are greedy) or GPU top-k/top-p sampling over `items`.
    fn encode_batch_sample(
        &self,
        e: &Enc,
        items: &[(usize, usize)],
        samps: &[BatchSample],
        tstride: u32,
        logits_off: u32,
        scratch_off: u32,
        compact_off: Option<u32>,
    ) {
        let ntok = items.len();
        let all_greedy = samps.iter().all(|s| s.is_greedy());
        let co = compact_off.unwrap_or(u32::MAX);
        if all_greedy {
            let nparts = 128u32;
            let mut am = ArgmaxBatchArgs {
                logits_off, n: self.n_vocab as u32, part_off: scratch_off, nparts,
                tstride, ntok: ntok as u32, compact_off: co, pad: 0, out_idx: [0; 8],
            };
            for (b, &(seq, pos)) in items.iter().enumerate() {
                am.out_idx[b] = (self.tok_base(seq) + pos + 1) as u32;
            }
            self.go(e, C_ARGMAX, "k_argmax_b1", &am, (nparts as usize, ntok, 1), 1024);
            self.go(e, C_ARGMAX, "k_argmax_b2", &am, (ntok, 1, 1), 32);
        } else {
            let mut tk = TopkLogitsBArgs {
                logits_off, n: self.n_vocab as u32, topk_off: scratch_off, tstride,
                ntok: ntok as u32, pad0: 0, pad1: 0, pad2: 0, top_k: [1; 8],
            };
            let mut sa = SampleBatchArgs {
                topk_off: scratch_off, tstride, ntok: ntok as u32, compact_off: co,
                softcap: self.softcap, pad0: 0, pad1: 0, pad2: 0, s: [SampleStream::default(); 8],
            };
            for (b, (&(seq, pos), &sp)) in items.iter().zip(samps).enumerate() {
                let k = if sp.is_greedy() { 1 } else { sp.top_k.clamp(1, 128) } as u32;
                tk.top_k[b] = k;
                sa.s[b] = SampleStream {
                    temp: if sp.is_greedy() { 0.0 } else { sp.temp },
                    top_p: sp.top_p,
                    top_k: k,
                    out_idx: (self.tok_base(seq) + pos + 1) as u32,
                    rng_idx: seq as u32,
                    pad: 0,
                };
            }
            self.go(e, C_ARGMAX, "k_topk_logits_b", &tk, (ntok, 1, 1), 256);
            e.buf(&self.rng, 0, 8);
            self.go(e, C_ARGMAX, "k_sample_topk_b", &sa, (ntok, 1, 1), 128);
            e.unbind(8);
        }
    }

    /// One stream's logits of the last batched step (test/dev read; a decode loop reads `token_at`).
    pub fn batch_logits(&self, seq: usize) -> Vec<f32> { self.batch_logits_at(seq, self.ar.logits) }
    /// One stream's vector at arena offset `off` of the last batched step.
    pub fn batch_logits_at(&self, seq: usize, off: u32) -> Vec<f32> {
        let bd = self.batched.borrow();
        let d = bd.as_ref().expect("batch_logits before the first batched step");
        assert!(seq < d.ntok, "stream {seq} of {}", d.ntok);
        d.buf.read_range::<f32>((seq * d.stride + off as usize) * 4, self.n_vocab)
    }

    /// state of the batched arena: (streams, bytes) or (0, 0) before the first batched step
    pub fn batch_info(&self) -> (usize, usize) {
        self.batched.borrow().as_ref().map_or((0, 0), |d| (d.ntok, d.buf.length()))
    }

    /// Final output mix + RMSNorm for every stream, into `dst` (per-slice offset).
    fn output_mix_batch(&self, e: &Enc, cur: usize, blocks: &[usize], dst: u32, d: &BatchDec, ntok: usize) {
        let mut st = blocks.to_vec(); st.push(cur);
        let j = self.mix_job(&st, self.output_res_query as i32, 1, &[dst], &[self.output_norm as i32]);
        self.mix_batch(e, C_OMIX, &[j], d, ntok);
    }

    /// Batched fused --loop-cd lm_head: one pass over output.weight for all streams' (last, early) pairs.
    fn mv_loopcd_batch(&self, e: &Enc, in_last: u32, in_early: u32, dst: u32, alpha: f32, d: &BatchDec, ntok: usize) {
        assert!(self.output.ty != T_Q8_0 || self.output.k as usize <= LM_XQ_MAX,
            "output.weight K={} exceeds LM_XQ_MAX={LM_XQ_MAX}", self.output.k);
        let mut seg = Self::seg(&self.output, in_last, dst);
        let strict = strict_parity();
        if !strict && self.output.ty == T_Q8_0 && (self.output.k as usize) <= 4096 && self.output.k % 32 == 0 {
            // Linearity of lm_head: W @ ((1+alpha)*fout - alpha*fout2) == (1+alpha)*(W@fout) - alpha*(W@fout2).
            // Blend in fp32 inside k_mv_quant_b (pad0=1, pad1=alpha.to_bits()) and run single-pass k_mv_q8_b!
            let qa = MvQuantBArgs {
                nslot: 1, ntok: ntok as u32, tstride: d.stride as u32,
                xq_off: d.xq_off, xd_off: d.xd_off, pad0: 1, pad1: alpha.to_bits(), pad2: 0,
                in_off: [in_last, in_early, 0, 0],
                k: [self.output.k, self.output.k, 0, 0],
            };
            self.go(e, C_LMHEAD, "k_mv_quant_b", &qa, ((self.output.k / 32) as usize, ntok, 1), 32);
            seg.nrows = self.n_vocab as u32;
            seg.tg_start = 0;
            seg.pad[0] = 0;
            let tg = seg.nrows.div_ceil(8);
            let mut a = MvArgs { nseg: 1, eps: self.eps, ..MvArgs::default() };
            a.seg[0] = seg;
            let q = MvQ8BArgs {
                b: MvBArgs { a, ntok: ntok as u32, tstride: d.stride as u32, cs_stride: CS_SEQ as u32, pad: 0 },
                xq_off: d.xq_off, xd_off: d.xd_off, pad0: 0, pad1: 0,
            };
            let kname = if ntok > MVB_NT { "k_mv_q8_b8" } else { "k_mv_q8_b" };
            self.go(e, C_LMHEAD, kname, &q, (tg as usize, 1, 1), 128);
            return;
        }
        let nr: u32 = if strict { 8 } else { 4 };
        seg.pad[0] = if strict { 0 } else { nr };
        let tg = seg.nrows.div_ceil(4 * nr);
        for c0 in (0..ntok).step_by(MVB_NT) {
            let cn = (ntok - c0).min(MVB_NT);
            let off = (c0 * d.stride) as u32;
            let mut s = seg;
            s.in_off += off;
            s.out_off += off;
            let a = LoopCdMvArgs {
                seg: s, early_off: in_early + off, n_vocab: self.n_vocab as u32, ntok: cn as u32,
                tstride: d.stride as u32, alpha, pad: [0; 3],
            };
            self.go(e, C_LMHEAD, "k_mv_loopcd_b", &a, (tg as usize, 1, 1), 128);
        }
    }

    /// The head of a batched step: the output mix and lm_head for every stream, into `dst`.
    fn output_logits_batch(&self, e: &Enc, cur: usize, blocks: &[usize], dst: u32, d: &BatchDec, ntok: usize) {
        let ar = self.ar;
        self.output_mix_batch(e, cur, blocks, ar.fout, d, ntok);
        self.mv_batch(e, C_LMHEAD, &[Self::seg(&self.output, ar.fout, dst)], MvArgs::default(), d, ntok, 0);
    }

    /// `--loop-cd` in a batched step: the contrast pass's post-tail hidden vector of every stream into `ar.fout2`.
    ///
    /// Same structure and the same traps as the single-stream `contrast_logits`: the tail runs on each
    /// stream's snapshot (its slice holds it) before the real tail, which overwrites the K/V rows the
    /// contrast tail writes at the current position, and every stream's tail conv state is saved and put
    /// back because the 3-tap ring is not idempotent.
    fn contrast_logits_batch(&self, e: &Enc, items: &[(usize, usize)], seq_map: u32, d: &BatchDec, cur: usize, blocks: &[usize], prelude: usize) {
        let ntok = items.len();
        for (b, &(seq, _)) in items.iter().enumerate() { self.cs_bak_tok(e, seq, b, 0); }
        let (mut early, pinned) = (cur, [prelude]);
        let mut st = blocks.to_vec();
        let mut va = VecAlloc { next: 1, n: N_VEC };
        for ip in LOOP_END..N_PHYS { early = self.layer_batch(e, items, seq_map, d, ip, ip, early, &mut st, None, &mut va, &pinned); }
        self.output_mix_batch(e, early, &st, self.ar.fout2, d, ntok);
        for (b, &(seq, _)) in items.iter().enumerate() { self.cs_bak_tok(e, seq, b, 1); }
    }

    /// `k_mv_b` over every stream: same segment list, one weight fetch per row for all tokens
    fn mv_batch(&self, e: &Enc, cls: u32, segs: &[Seg], post: MvArgs, d: &BatchDec, ntok: usize, seq_map: u32) {
        if self.skip.get() & (1 << cls) != 0 { return; }
        let strict = strict_parity();
        // Zero-LDS Q8_0 fast path: pre-quantize each unique (in_off, K) once into BatchDec scratch
        // and stream Q8_0 rows at NR=1 row/wave (4 rows/WG, 0 LDS) for full CU occupancy.
        if !strict && post.post == 0 && !segs.is_empty()
            && segs.iter().all(|s| s.wtype == T_Q8_0 && s.epi <= 1 && (s.k as usize) <= 4096 && s.k % 32 == 0)
        {
            let mut slots: [(u32, u32); 3] = [(0, 0); 3];
            let mut nslot = 0usize;
            let mut qidx = [0u32; 12];
            let mut ok = true;
            for (i, s) in segs.iter().enumerate() {
                if let Some(pos) = slots[..nslot].iter().position(|&(o, k)| o == s.in_off && k == s.k) {
                    qidx[i] = pos as u32;
                } else if nslot < 3 {
                    slots[nslot] = (s.in_off, s.k);
                    qidx[i] = nslot as u32;
                    nslot += 1;
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                let mut qa = MvQuantBArgs {
                    nslot: nslot as u32, ntok: ntok as u32, tstride: d.stride as u32,
                    xq_off: d.xq_off, xd_off: d.xd_off, pad0: 0, pad1: 0, pad2: 0,
                    in_off: [0; 4], k: [0; 4],
                };
                let mut max_nb = 0u32;
                for s in 0..nslot {
                    qa.in_off[s] = slots[s].0;
                    qa.k[s] = slots[s].1;
                    max_nb = max_nb.max(slots[s].1 / 32);
                }
                self.go(e, cls, "k_mv_quant_b", &qa, (max_nb as usize, ntok, nslot), 32);
                let mut a = MvArgs { nseg: segs.len() as u32, eps: self.eps, ..post };
                let mut tg = 0u32;
                for (i, s) in segs.iter().enumerate() {
                    a.seg[i] = *s;
                    a.seg[i].tg_start = tg;
                    a.seg[i].pad[0] = qidx[i];
                    tg += s.nrows.div_ceil(8);
                }
                let q = MvQ8BArgs {
                    b: MvBArgs { a, ntok: ntok as u32, tstride: d.stride as u32, cs_stride: CS_SEQ as u32, pad: seq_map },
                    xq_off: d.xq_off, xd_off: d.xd_off, pad0: 0, pad1: 0,
                };
                let kname = if ntok > MVB_NT { "k_mv_q8_b8" } else { "k_mv_q8_b" };
                self.go(e, cls, kname, &q, (tg as usize, 1, 1), 128);
                return;
            }
        }
        // Zero-LDS F16 fast path (router + loop controller down): 1 wave/WG (1 row/WG) for full CU fill.
        if !strict && !segs.is_empty()
            && segs.iter().all(|s| s.wtype == T_F16 && s.epi == 0 && s.k % 8 == 0)
        {
            let mut a = MvArgs { nseg: segs.len() as u32, eps: self.eps, ..post };
            let mut tg = 0u32;
            for (i, s) in segs.iter().enumerate() {
                a.seg[i] = *s;
                a.seg[i].tg_start = tg;
                tg += s.nrows;
            }
            let b = MvBArgs { a, ntok: ntok as u32, tstride: d.stride as u32, cs_stride: CS_SEQ as u32, pad: seq_map };
            let kname = if ntok > MVB_NT { "k_mv_f16_b8" } else { "k_mv_f16_b" };
            self.go(e, cls, kname, &b, (tg as usize, 1, 1), 32);
            return;
        }
        let mut a = MvArgs { nseg: segs.len() as u32, eps: self.eps, ..post };
        let mut tg = 0u32;
        for (i, s) in segs.iter().enumerate() {
            a.seg[i] = *s;
            a.seg[i].tg_start = tg;
            // Rows per wave only changes how rows map to waves, never a row's sum. The batch already
            // multiplies the work in flight by `ntok`, so the single path's 8-rows/wave case for long
            // segments is 4 here (8 with INK_STRICT_PARITY, which fixes the gate's geometry).
            let nr: u32 = if strict { 8 }
                else if s.wtype == T_Q8_0 || s.wtype == T_F16 || s.nrows >= 16384 { 4 }
                else { 2 };
            a.seg[i].pad[0] = if strict { 0 } else { nr };
            tg += s.nrows.div_ceil(4 * nr);
        }
        for c0 in (0..ntok).step_by(MVB_NT) {
            let cn = (ntok - c0).min(MVB_NT);
            let mut ac = a;
            if c0 > 0 {
                let off = (c0 * d.stride) as u32;
                for i in 0..segs.len() {
                    ac.seg[i].in_off += off;
                    ac.seg[i].out_off += off;
                }
                if ac.post == 1 { ac.sel_off += off; }
            }
            let b = MvBArgs { a: ac, ntok: cn as u32, tstride: d.stride as u32, cs_stride: CS_SEQ as u32, pad: seq_map };
            self.go(e, cls, "k_mv_b", &b, (tg as usize, 1, 1), 128);
        }
    }

    /// `k_mix` over every stream: one block per (job, token), so the Gram/reduction order is the
    /// decode kernel's own (the prefill `k_mix_b_*` reduces over one wave and is not bit-equal to it)
    fn mix_batch(&self, e: &Enc, cls: u32, jobs: &[MixJob], d: &BatchDec, ntok: usize) {
        if self.skip.get() & (1 << cls) != 0 { return; }
        let js: Vec<MixJob> = jobs.iter().map(|j| MixJob { ntok: ntok as u32, tstride: d.stride as u32, ..*j }).collect();
        e.pso(&self.gpu.pso("k_mix"));
        e.bytes_slice(&js, 5);
        e.dispatch((js.len(), ntok, 1), 768);
        e.barrier();
    }

    /// the loop controllers of one layer over every stream: `k_mv_b` on the fp16 controller rows, then
    /// `k_ctrl_apply_f16_b` for the gain/forget apply and the fused RMSNorm
    fn ctrl_dec_batch(&self, e: &Enc, jobs: &[CtrlJob], d: &BatchDec, ntok: usize) {
        let ar = self.ar;
        let segs: Vec<Seg> = jobs.iter().map(|j| {
            let c = ar.ctrlg.iter().position(|&o| o == j.out_off).unwrap();
            Self::seg_pb(j.d_off, 64, (2 * E) as u32, ar.cat[c], j.out_off)
        }).collect();
        self.mv_batch(e, C_CTRLD, &segs, MvArgs::default(), d, ntok, 0);
        let mut a = CtrlArgs { n_c: jobs.len() as u32, tstride: d.stride as u32, ..Default::default() };
        for (i, j) in jobs.iter().enumerate() { a.job[i] = *j; }
        self.go(e, C_CTRLA, "k_ctrl_apply_f16_b", &a, (E / 32, jobs.len(), ntok), 256);
    }

    /// One layer of a batched decode step: the single-token layer with a token axis. The arena offsets
    /// are the single-token `Arena` offsets, relative to each stream's slice.
    #[allow(clippy::too_many_arguments)]
    fn layer_batch(&self, e: &Enc, items: &[(usize, usize)], seq_map: u32, d: &BatchDec, slot: usize, ip: usize, cur: usize, blocks: &mut Vec<usize>,
                   msg: Option<(usize, usize)>, va: &mut VecAlloc, pinned: &[usize]) -> usize {
        let ntok = items.len();
        self.done.set(self.done.get() + 1);
        let l = &self.layers[ip];
        if let Some(c) = self.cpu_moe.borrow().as_ref() {
            assert!(c.sides(l.gu.off, l.dn.off) == crate::cpu_moe::MoeSide::None,
                "layer {ip} has its expert FFN on the host; the batched decode path has no host tier");
        }
        let ar = self.ar;
        let ctl = msg.map(|_| &self.loops[ip - LOOP_START]);
        let cs_slot = (slot * NCH * 3) as u32;
        let norms: [i32; 3] = if l.swa { [l.attn_norm; 3] } else { [l.q_inp_norm, l.k_inp_norm, l.v_inp_norm] };
        let mut st = blocks.clone(); st.push(cur);
        let nq = if l.attn_res_query >= 0 { l.n_attn_q } else { 1 };

        // ---- attention inputs: depth mix (+ loop control) -> normalized q/k/v inputs
        let xin: [u32; 3];
        if let Some(lw) = ctl {
            let (b0, b1) = msg.unwrap();
            let mut ja = self.mix_job(&st, l.attn_res_query, nq, &ar.inp[..nq as usize], &[]);
            if l.swa { ja.ncopy[0] = [ar.cat[0] as i32, ar.cat[1] as i32, ar.cat[2] as i32]; }
            else { for j in 0..3 { ja.ncopy[j][0] = ar.cat[j] as i32; } }
            let mut jm = self.mix_job(&[b0, b1], lw.msg_query as i32, 4, &ar.msg, &[]);
            for j in 0..4 { jm.ncopy[j][0] = (ar.cat[j] + E as u32) as i32; }
            self.mix_batch(e, C_MIXA, &[ja, jm], d, ntok);
            let mut cj = Vec::new();
            for j in 0..3 {
                let u = if l.swa { ar.inp[0] } else { ar.inp[j] };
                cj.push(CtrlJob { u_off: u, m_off: ar.msg[j], d_off: lw.down[j], out_off: ar.ctrlg[j], gain_off: lw.gain[j],
                                  forget_off: lw.forget[j], res_out: ar.cin[j], ss_off: ar.ssp[j], norm_w: norms[j], ctr: 8 + j as u32 });
            }
            self.ctrl_dec_batch(e, &cj, d, ntok);
            xin = ar.cin;
        } else {
            let nn: Vec<i32> = if l.swa { vec![l.attn_norm] } else { norms.to_vec() };
            self.mix_batch(e, C_MIXA, &[self.mix_job(&st, l.attn_res_query, nq, &ar.inp[..nq as usize], &nn)], d, ntok);
            xin = if l.swa { [ar.inp[0]; 3] } else { [ar.inp[0], ar.inp[1], ar.inp[2]] };
        }
        // ---- fused projections (one dispatch over every stream)
        let mut segs = vec![Self::seg(&l.wq, xin[0], ar.q), Self::seg(&l.wgate, xin[0], ar.gate), Self::seg(&l.wrel, xin[0], ar.rel),
                            Self::seg(&l.wsink, xin[0], ar.sink), Self::seg(&l.wk, xin[1], ar.k), Self::seg(&l.wv, xin[2], ar.v)];
        if let (Some(kp), Some(vp)) = (&l.kconvp, &l.vconvp) { segs.push(Self::seg(kp, xin[1], ar.kdyn)); segs.push(Self::seg(vp, xin[2], ar.vdyn)); }
        self.mv_batch(e, C_QKV, &segs, MvArgs::default(), d, ntok, seq_map);

        // ---- paged decode attention, one dispatch over (widest split count, kv groups, streams)
        let kind = if l.swa { 0 } else { 1 };
        let (n_pages, pt_wrap, pt_base, pt_stride) = {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("paged decode without a pool");
            let n = if l.swa { p.swa.n_pages } else { p.full.n_pages };
            let (b, s) = p.pt_stripe(kind);
            (n as u32, if l.swa { p.seqs[0].swa.wrap } else { p.seqs[0].full.wrap }, b, s)
        };
        let base = AttnArgs {
            cs_off: cs_slot, kdyn_off: if l.swa { -1 } else { ar.kdyn as i32 }, vdyn_off: if l.swa { -1 } else { ar.vdyn as i32 },
            q_off: ar.q, k_off: ar.k, v_off: ar.v, r_off: ar.rel, sink_off: ar.sink, part_off: ar.part,
            kconv_w: l.k_conv, vconv_w: l.v_conv, qclip_w: l.q_clip, relclip_w: l.rel_clip, relbias_w: l.rel_bias,
            ctr: 0, gate_off: ar.gate, out_off: ar.attn_g, istr: HD as u32, ..Default::default()
        };
        let mut ba = PagedAttnBArgs { pa: PagedAttnArgs { a: base, n_pages, slot: self.slot_kind[slot].1 as u32, pt_wrap, pad: 0 },
                                       ntok: ntok as u32, tstride: d.stride as u32, cs_stride: CS_SEQ as u32, pt_base, pt_stride,
                                       tok: [AttnTok::default(); 8] };
        let mut maxsplit = 1usize;
        for (b, &(seq, pos)) in items.iter().enumerate() {
            let swa_floor = if l.swa { self.swa_min_kpos(seq).min(pos) } else { 0 };
            let first_pos = if l.swa { (pos + 1).saturating_sub(EXT).max(swa_floor) } else { 0 };
            let nkeys = pos + 1 - first_pos;
            let kps = Self::split_kps(nkeys);
            let nsplit = nkeys.div_ceil(kps);
            let tau = if l.swa { 1.0 } else { 1.0 + self.log_alpha * (((pos + 1) as f32 / self.log_floor).max(1.0)).ln() };
            ba.tok[b] = AttnTok { pos: pos as u32, nkeys: nkeys as u32, first_pos: first_pos as u32, kps: kps as u32,
                                  nsplit: nsplit as u32, sp0: 0, tau, par: (((seq as u32) + 1) << 8) | ((pos & 1) as u32) };
            maxsplit = maxsplit.max(nsplit);
        }
        {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("paged decode without a pool");
            e.buf(if l.swa { &p.swa.buf } else { &p.full.buf }, 0, 3);
            e.buf(&p.tables[0], 0, 8);
            e.buf(&p.tables[1], 0, 9);
        }
        let attn_k = if !l.swa && self.kv4 { "k_attn_paged_kv4_b" } else { "k_attn_paged_b" };
        self.go(e, C_ATTN, attn_k, &ba, (maxsplit, NKV, ntok), 128);
        e.unbind(8);
        e.unbind(9);

        // ---- output projection + post-conv (+ residual unless this layer starts a new block)
        let block_start = ip % BLOCK == 0;
        let mut live: Vec<usize> = blocks.clone(); live.push(cur); live.extend_from_slice(pinned);
        let mid = va.alloc(&live);
        let mut so = Self::seg(&l.wo, ar.attn_g, Arena::vec(mid));
        so.epi = 1; so.res_off = if block_start { -1 } else { Arena::vec(cur) as i32 };
        so.cs_off = cs_slot + (2 * NKV * HD * 3) as u32; so.convw_off = l.attn_post_conv;
        self.mv_batch(e, C_WO, &[so], MvArgs::default(), d, ntok, seq_map);
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::PostAttn, Arena::vec(mid), d.stride as u32, ntok, 0);
        if block_start { blocks.push(cur); }

        // ---- FFN input: depth mix (+ control) -> normalized
        let mut st = blocks.clone(); st.push(mid);
        let x_off = if let Some(lw) = ctl {
            let mut jf = self.mix_job(&st, l.ffn_res_query as i32, 1, &[ar.fin], &[]);
            jf.ncopy[0][0] = ar.cat[3] as i32;
            self.mix_batch(e, C_MIXF, &[jf], d, ntok);
            let job = CtrlJob { u_off: ar.fin, m_off: ar.msg[3], d_off: lw.down[3], out_off: ar.ctrlg[3], gain_off: lw.gain[3],
                                forget_off: lw.forget[3], res_out: ar.finc, ss_off: ar.ssp[3], norm_w: l.ffn_norm as i32, ctr: 11 };
            self.ctrl_dec_batch(e, &[job], d, ntok);
            ar.finc
        } else {
            let jf = self.mix_job(&st, l.ffn_res_query as i32, 1, &[ar.fin], &[l.ffn_norm as i32]);
            self.mix_batch(e, C_MIXF, &[jf], d, ntok);
            ar.fin
        };
        // ---- router with fused per-token top-k
        let sel = ar.sel_log + ((self.done.get() - 1) * 16) as u32;
        let rpost = MvArgs { post: 1, ctr: 12, bias_off: l.exp_bias, sel_off: sel, wscale: self.wscale, ..Default::default() };
        self.mv_batch(e, C_ROUTER, &[Self::seg_pb(l.router, NEXP as u32, E as u32, x_off, ar.rlog)], rpost, d, ntok, seq_map);
        let mut live: Vec<usize> = blocks.clone(); live.push(mid); live.extend_from_slice(pinned);
        let out = va.alloc(&live);
        let dn_rw: u32 = if strict_parity() { 8 } else { 4 };
        let ma = MoeArgs {
            logits_off: ar.rlog, bias_off: l.exp_bias, sel_off: sel, x_off,
            norm_off: -1, ss_off: -1, ss_n: 0, eps: self.eps,
            gu_lo: l.gu.off as u32, gu_hi: (l.gu.off >> 32) as u32, gu_expert_bytes: l.gu.expert_bytes as u32, gu_row_bytes: l.gu.row_bytes,
            gu_type: l.gu.ty, act_off: ar.act, wscale: self.wscale, beta: self.situ_beta, lbeta: self.situ_lbeta,
            dn_lo: l.dn.off as u32, dn_hi: (l.dn.off >> 32) as u32, dn_expert_bytes: l.dn.expert_bytes as u32, dn_row_bytes: l.dn.row_bytes,
            dn_type: l.dn.ty, out_off: Arena::vec(out), res_off: Arena::vec(mid) as i32, cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32,
            convw_off: l.ffn_post_conv,
            pad: [dn_rw, strict_parity() as u32, 0],
        };
        // ---- experts: one tile list of the step's (token, slot) assignments, one gate+up per selected
        // expert (its rows fetched once for every token routed to it), then the down projection per token
        let bma = MoeBArgs { a: ma, ntok: ntok as u32, tstride: d.stride as u32, cs_stride: CS_SEQ as u32,
                             as_off: d.as_off, tiles_off: d.tiles_off, ntiles_off: d.ntiles_off, pad: seq_map };
        let ta = TileArgs { ntok: ntok as u32, tstride: d.stride as u32, sel_off: sel, as_off: d.as_off, tiles_off: d.tiles_off,
                            ntiles_off: d.ntiles_off, pad: [0; 2] };
        self.go(e, C_TOPK, "k_moe_tiles_dec_b", &ta, (1, 1, 1), 128);
        self.go(e, C_GU, "k_moe_gu_b", &bma, (FF / 4, ntok * TOPK, 1), 128);
        self.go(e, C_DOWN, "k_moe_down_b", &bma, ((E as u32 / dn_rw / 4) as usize, ntok, 1), 128);
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::PostFfn, Arena::vec(out), d.stride as u32, ntok, 0);
        self.last_out.set(out);
        self.last_mid.set(mid);
        out
    }

    // ======================================================================== lossless speculative verification (batched-decode GEMVs)

    /// Lazily allocate GPU scratch buffers for speculative verification & 48-slot CS rollback.
    /// Apply a `.qualia` ternary weight-edit + static residual-bias cartridge in-place on resident weights.
    /// Non-destructive (never mutates the GGUF on disk); ternary edits run at 0.00 ms runtime overhead.
    pub fn apply_qualia(&self, path: &str) {
        use crate::qualia::{patch_quant_row, QualiaBiases, QualiaFile, TernaryOp, TernaryTarget};
        let t0 = std::time::Instant::now();
        let qf = QualiaFile::load(path).unwrap_or_else(|e| panic!("load .qualia {path}: {e}"));
        let dev_base = self.w.dev_ptr() as u64;
        let dev_end = dev_base + self.w.length() as u64;
        let host_base = self.whost.dev_ptr() as u64;

        let mut n_flip = 0usize;
        let mut n_zero = 0usize;
        for ed in &qf.ternary {
            if ed.op == TernaryOp::Keep { continue; }
            assert!((ed.layer as usize) < N_PHYS, ".qualia layer {} >= {N_PHYS}", ed.layer);
            let l = &self.layers[ed.layer as usize];
            let (qw, is_expert, row_idx): (&QW, bool, usize) = match ed.target {
                TernaryTarget::MoeUp => (&l.gu, true, FF + ed.index as usize),
                TernaryTarget::MoeGate => (&l.gu, true, ed.index as usize),
                TernaryTarget::MoeDown => (&l.dn, true, ed.index as usize),
                TernaryTarget::AttnQ => (&l.wq, false, ed.index as usize),
                TernaryTarget::AttnO => (&l.wo, false, ed.index as usize),
                TernaryTarget::AttnGate => (&l.wgate, false, ed.index as usize),
            };
            assert!(row_idx < qw.rows as usize, ".qualia row {row_idx} >= {} for {:?}", qw.rows, ed.target);
            let (buf, base_off) = if is_expert {
                assert!((ed.expert as usize) < NEXP, ".qualia expert {} >= {NEXP}", ed.expert);
                let exp_off = (ed.expert as usize) * (qw.expert_bytes as usize);
                if qw.off >= dev_base && qw.off < dev_end {
                    (&self.w, (qw.off - dev_base) as usize + exp_off)
                } else {
                    (&self.whost, (qw.off - host_base) as usize + exp_off)
                }
            } else {
                (&self.w, qw.off as usize)
            };
            let rb = qw.row_bytes as usize;
            let byte_off = base_off + row_idx * rb;
            let mut row = buf.read_range::<u8>(byte_off, rb);
            patch_quant_row(&mut row, qw.ty, ed.op)
                .unwrap_or_else(|e| panic!(".qualia patch L{} {:?}: {e}", ed.layer, ed.target));
            buf.write_range(byte_off, &row);
            match ed.op {
                TernaryOp::Flip => n_flip += 1,
                TernaryOp::Zero => n_zero += 1,
                TernaryOp::Keep => {}
            }
        }
        let biases = QualiaBiases::build(&self.gpu, &qf.biases, E);
        let n_biases = qf.biases.len();
        *self.qualia_biases.borrow_mut() = biases;
        self.gpu.sync();
        let name = std::path::Path::new(path).file_name().and_then(|s| s.to_str()).unwrap_or(path);
        eprintln!(
            "[qualia] loaded {name}: {} ternary ({n_flip} flip, {n_zero} zero), {n_biases} bias(es) in {:.1}ms{}",
            n_flip + n_zero,
            t0.elapsed().as_secs_f64() * 1e3,
            if qf.meta.is_empty() { String::new() } else { format!(" | {}", qf.meta) },
        );
    }

    #[inline]
    fn advance_think_tok(&self, cur: bool, tok: u32) -> bool {
        if self.tok_think_open == Some(tok) {
            true
        } else if self.tok_think_close.contains(&tok) {
            false
        } else {
            cur
        }
    }

    #[inline]
    fn has_think_only_qualia(&self) -> bool {
        self.qualia_biases.borrow().as_ref().is_some_and(|b| b.has_think_only)
    }

    /// Advance stream `seq`'s `<|content_thinking|>` cursor up through token index `pos` (inclusive)
    /// and return whether `pos` is inside `<|content_thinking|>`.
    fn sync_think_state(&self, seq: usize, pos: usize) -> bool {
        let mut st = self.stream_think.borrow_mut();
        let (mut next_p, mut in_think) = st[seq];
        if pos < next_p {
            next_p = 0;
            in_think = false;
        }
        let base = self.tok_base(seq);
        let ptr = self.toks.contents().as_ptr() as *const i32;
        while next_p <= pos {
            let tok = unsafe { *ptr.add(base + next_p) } as u32;
            in_think = self.advance_think_tok(in_think, tok);
            next_p += 1;
        }
        st[seq] = (next_p, in_think);
        in_think
    }

    fn set_think_bits_from_vec(&self, bits: &[bool]) {
        let n = bits.len();
        let n_true = bits.iter().filter(|&&b| b).count();
        if n_true == 0 {
            self.qualia_think_mode.set(0);
            self.qualia_think_mask.set(0);
        } else if n_true == n {
            self.qualia_think_mode.set(1);
            self.qualia_think_mask.set(u64::MAX);
        } else if n <= 64 {
            let mut m = 0u64;
            for (i, &b) in bits.iter().enumerate() {
                if b { m |= 1u64 << i; }
            }
            self.qualia_think_mode.set(2);
            self.qualia_think_mask.set(m);
        } else {
            let n_words = n.div_ceil(32);
            let need_bytes = (n_words * 4).max(1024);
            {
                let mut buf = self.qualia_think_bits.borrow_mut();
                if buf.length() < need_bytes {
                    *buf = self.gpu.buffer_host(need_bytes);
                }
                let p = buf.contents().as_ptr() as *mut u32;
                unsafe { std::ptr::write_bytes(p, 0, n_words); }
                for (i, &b) in bits.iter().enumerate() {
                    if b {
                        unsafe { *p.add(i >> 5) |= 1u32 << (i & 31); }
                    }
                }
            }
            self.qualia_think_mode.set(3);
            self.qualia_think_mask.set(0);
        }
    }

    /// GPU-stream-ordered `<|content_thinking|>` update for pipelined single/batched decode.
    /// Safe under 2-step greedy/sampled pipelining because `k_think_upd` reads `TOKS` on the GPU
    /// stream after any preceding `k_argmax2` / `k_sample` write completes in stream order.
    fn encode_qualia_think_gpu(&self, e: &Enc, items: &[(usize, usize)]) {
        if !self.has_think_only_qualia() {
            self.qualia_think_mode.set(0);
            return;
        }
        let Some(tok_open) = self.tok_think_open else {
            self.qualia_think_mode.set(0);
            return;
        };
        assert!(items.len() <= 16, "k_think_upd supports up to 16 streams");
        let mut a = ThinkUpdArgs {
            ntok: items.len() as u32,
            tok_open,
            n_close: self.tok_think_close.len().min(12) as u32,
            pad: 0,
            tok_idx: [0; 16],
            seq_id: [0; 16],
            close_toks: [0; 12],
        };
        for (b, &(seq, pos)) in items.iter().enumerate() {
            a.tok_idx[b] = (self.tok_base(seq) + pos) as u32;
            a.seq_id[b] = seq as u32;
            // Invalidate host cursor since GPU will advance `qualia_think_state[seq]` asynchronously.
            self.stream_think.borrow_mut()[seq] = (0, false);
        }
        for (c, &ct) in self.tok_think_close.iter().take(12).enumerate() {
            a.close_toks[c] = ct;
        }
        e.buf(&self.qualia_think_state, 0, 8);
        {
            let tb = self.qualia_think_bits.borrow();
            e.buf(&tb, 0, 9);
        }
        self.go(e, C_LOOPCD, "k_think_upd", &a, (1, 1, 1), 32);
        e.unbind(9);
        e.unbind(8);
        self.qualia_think_mode.set(3);
        self.qualia_think_mask.set(0);
    }

    fn prepare_qualia_think_span(&self, seq: usize, p0: usize, n: usize) {
        if !self.has_think_only_qualia() {
            self.qualia_think_mode.set(0);
            return;
        }
        let mut cur = if p0 == 0 { false } else { self.sync_think_state(seq, p0 - 1) };
        let base = self.tok_base(seq);
        let ptr = self.toks.contents().as_ptr() as *const i32;
        let mut bits = Vec::with_capacity(n);
        for i in 0..n {
            let tok = unsafe { *ptr.add(base + p0 + i) } as u32;
            cur = self.advance_think_tok(cur, tok);
            bits.push(cur);
        }
        self.stream_think.borrow_mut()[seq] = (p0 + n, cur);
        unsafe { *(self.qualia_think_state.contents().as_ptr() as *mut u32).add(seq) = cur as u32; }
        self.set_think_bits_from_vec(&bits);
    }

    fn prepare_qualia_think_packed(&self, segs: &[PackedSeg]) {
        if !self.has_think_only_qualia() {
            self.qualia_think_mode.set(0);
            return;
        }
        let total: usize = segs.iter().map(|s| s.len).sum();
        let mut bits = Vec::with_capacity(total);
        let ptr = self.toks.contents().as_ptr() as *const i32;
        for s in segs {
            let mut cur = if s.p0 == 0 { false } else { self.sync_think_state(s.seq, s.p0 - 1) };
            let base = self.tok_base(s.seq);
            for i in 0..s.len {
                let tok = unsafe { *ptr.add(base + s.p0 + i) } as u32;
                cur = self.advance_think_tok(cur, tok);
                bits.push(cur);
            }
            self.stream_think.borrow_mut()[s.seq] = (s.p0 + s.len, cur);
            unsafe { *(self.qualia_think_state.contents().as_ptr() as *mut u32).add(s.seq) = cur as u32; }
        }
        self.set_think_bits_from_vec(&bits);
    }

    #[inline]
    fn apply_qualia_bias(
        &self,
        e: &Enc,
        ip: usize,
        slot: usize,
        target: crate::qualia::BiasTarget,
        out_off: u32,
        tstride: u32,
        ntok: usize,
        tok_off: usize,
    ) {
        let qb = self.qualia_biases.borrow();
        let Some(ref b) = *qb else { return; };
        let pass = if slot < N_PHYS { 0 } else { 1 + (slot - N_PHYS) / (LOOP_END - LOOP_START) };
        let tmode = self.qualia_think_mode.get();
        let tmask = self.qualia_think_mask.get();
        let mut bound8 = false;
        let mut bound9 = false;
        for (bias_off, flags) in b.matching(ip, pass, target) {
            let (mask_lo, mask_hi, kmode) = if (flags & crate::qualia::BIAS_FLAG_THINK_ONLY) != 0 {
                match tmode {
                    0 => continue, // zero thinking tokens -> 0 us overhead!
                    1 => (0u32, 0u32, 0u32), // all tokens in thinking -> unconditional
                    2 => (tmask as u32, (tmask >> 32) as u32, 1u32), // inline 64-bit mask
                    _ => (0u32, 0u32, 2u32), // bitset in slot 9
                }
            } else {
                (0u32, 0u32, 0u32)
            };
            if !bound8 {
                e.buf(&b.buf, 0, 8);
                bound8 = true;
            }
            if !bound9 {
                let tb = self.qualia_think_bits.borrow();
                e.buf(&tb, 0, 9);
                bound9 = true;
            }
            let a = AddBiasArgs {
                out_off,
                bias_off,
                tstride,
                ntok: ntok as u32,
                dim: E as u32,
                mask_lo,
                mask_hi,
                mode_off: kmode | ((tok_off as u32) << 2),
            };
            self.go(e, C_LOOPCD, "k_add_bias_f32", &a, (E.div_ceil(256), ntok, 1), 256);
        }
        if bound9 { e.unbind(9); }
        if bound8 { e.unbind(8); }
    }

    /// Attach an Inkling-2-Mini native DSpark block-8 drafter GGUF (`--dspark <path>`).
    pub fn attach_dspark(&self, path: &str, max_draft: usize) {
        let cap = self.chunk.max(crate::specdec::SPEC_MAX_VERIFY);
        let ds = crate::dspark::DsparkEngine::load(path, &self.gpu, self.max_ctx, self.n_vocab, max_draft);
        let taps = crate::dspark::DsparkTapBuf::new(&self.gpu, cap);
        *self.dspark.borrow_mut() = Some(ds);
        *self.dspark_taps.borrow_mut() = Some(taps);
    }

    #[inline]
    pub fn dspark_enabled(&self) -> bool {
        self.dspark.borrow().is_some()
    }

    pub fn dspark_reset(&self, seq: Option<usize>) {
        if let Some(ds) = self.dspark.borrow().as_ref() {
            ds.reset(seq);
        }
    }

    pub fn dspark_is_synced(&self, seq: usize, pos: usize) -> bool {
        self.dspark.borrow().as_ref().is_some_and(|ds| ds.is_synced(seq, pos))
    }

    pub fn dspark_max_draft(&self) -> usize {
        self.dspark.borrow().as_ref().map_or(0, |ds| ds.max_draft)
    }

    pub fn dspark_try_reattach(&self, seq: usize, prefix_keys: &[u32], exact: bool) -> bool {
        self.dspark.borrow().as_ref().is_some_and(|ds| ds.try_reattach(seq, prefix_keys, exact))
    }

    /// Inject `n_tok` committed target tokens (`p0 .. p0 + n_tok`) from the most recent target
    /// prefill/verify/step pass into DSpark's 3-layer draft KV cache and update `f_rnn`.
    pub fn dspark_inject_taps(&self, seq: usize, p0: usize, n_tok: usize) {
        let base = (self.tok_base(seq) + p0) * 4;
        let keys: Vec<u32> = self.toks.read_range::<u32>(base, n_tok);
        self.dspark_inject_taps_keys(seq, p0, n_tok, &keys);
    }

    pub fn dspark_inject_taps_keys(&self, seq: usize, p0: usize, n_tok: usize, keys: &[u32]) {
        let ds_b = self.dspark.borrow();
        let taps_b = self.dspark_taps.borrow();
        if let (Some(ds), Some(taps)) = (ds_b.as_ref(), taps_b.as_ref()) {
            ds.inject_taps(&self.gpu, taps, seq, p0, n_tok, keys);
        }
    }

    /// Draft up to `n_draft` tokens starting at `pos0` from `anchor_tok`.
    pub fn dspark_draft_block(
        &self,
        seq: usize,
        pos0: usize,
        anchor_tok: u32,
        n_draft: usize,
        temp: f32,
        rng_seed: u64,
    ) -> (Vec<u32>, Option<Vec<crate::specdec::DraftDist>>) {
        let ds_b = self.dspark.borrow();
        let Some(ds) = ds_b.as_ref() else { return (Vec::new(), None) };
        ds.draft_block(self, seq, pos0, anchor_tok, n_draft, temp, rng_seed)
    }

    /// Copy `ntok` target feature rows (`[ntok, E]` f32, strided by `src_stride` floats) into tap slot `tap_idx` (0..4).
    fn dspark_copy_tap(&self, cb: &CmdBuf, src: &Buf, src_off: u32, src_stride: u32, ntok: usize, tap_idx: usize) {
        let taps_b = self.dspark_taps.borrow();
        let Some(taps) = taps_b.as_ref() else { return };
        if ntok == 0 || ntok > taps.cap { return; }
        let de = Enc::new(cb);
        de.pso(&self.gpu.pso("k_dspark_copy_taps"));
        de.buf(src, 0, 0);
        de.buf(&taps.buf, 0, 1);
        de.bytes(&crate::dspark::DsCopyTapsArgs {
            ntok: ntok as u32,
            src_off,
            src_stride,
            dst_off: taps.tap_off_floats(tap_idx),
        }, 2);
        de.dispatch((ntok, E.div_ceil(256), 1), 256);
    }

    fn ensure_spec_scratch(&self) {
        if self.spec.borrow().is_some() { return; }
        let cs_pre = self.gpu.buffer(N_SLOT * NCH * 3 * 4);
        let hist = self.gpu.buffer(N_SLOT * crate::specdec::SPEC_MAX_VERIFY * NCH * 4);
        *self.spec.borrow_mut() = Some(SpecScratch { cs_pre, hist, cs_l0: None });
    }

    fn ensure_spec_loop_scratch(&self) {
        self.ensure_spec_scratch();
        let mut sp = self.spec.borrow_mut();
        let s = sp.as_mut().unwrap();
        if s.cs_l0.is_none() {
            // 18 slots (Prelude 0..6 + Loop 0 6..18) × NCH × 3 floats × SPEC_MAX_VERIFY snapshots
            let slots_l0 = LOOP_END; // 18
            s.cs_l0 = Some(self.gpu.buffer(crate::specdec::SPEC_MAX_VERIFY * slots_l0 * NCH * 3 * 4));
        }
    }

    fn copy_f32(&self, e: &Enc, src: &Buf, src_off: u32, dst: &Buf, dst_off: u32, n: u32) {
        if n == 0 { return; }
        e.buf(dst, 0, 2);
        e.buf(src, 0, 8);
        self.go(e, C_LOOPCD, "k_copy_f32", &CopyF32Args { src_off, dst_off, n, pad: 0 }, ((n as usize).div_ceil(256), 1, 1), 256);
        e.unbind(8);
    }

    /// Snapshot (`dir = 0`) or restore (`dir = 1`) all 48 slots' 3-tap conv state of `seq` into `spec.cs_pre`.
    pub fn cs_snapshot_all(&self, seq: usize) {
        self.ensure_spec_scratch();
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        let n = (N_SLOT * NCH * 3) as u32;
        let off = self.cs_off(seq, 0);
        { let sp = self.spec.borrow(); e.buf(&sp.as_ref().unwrap().cs_pre, 0, 8); }
        self.go(&e, C_LOOPCD, "k_loopcd_cs", &CsBakArgs { off, n, dir: 0, pad: 0 }, ((n as usize).div_ceil(256), 1, 1), 256);
        e.unbind(8);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
    }

    pub fn cs_restore_all(&self, seq: usize) {
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        let n = (N_SLOT * NCH * 3) as u32;
        let off = self.cs_off(seq, 0);
        { let sp = self.spec.borrow(); e.buf(&sp.as_ref().unwrap().cs_pre, 0, 8); }
        self.go(&e, C_LOOPCD, "k_loopcd_cs", &CsBakArgs { off, n, dir: 1, pad: 0 }, ((n as usize).div_ceil(256), 1, 1), 256);
        e.unbind(8);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
    }

    /// Verify `tokens` (`1..=8` consecutive tokens starting at `pos` on stream `seq`) in ONE
    /// batched-decode GEMV/MoE pass on paged KV, returning the `tokens.len()` greedy target argmaxes.
    /// Full logits for each verify position `b` remain readable via `self.batch_logits(b)`.
    /// Caller MUST follow with `self.commit_verify_on(seq, pos, acc, tokens.len())` to finalize
    /// the accepted prefix `1..=tokens.len()` and roll back conv state & rejected pages!
    pub fn verify_batch_on(&self, seq: usize, pos: usize, tokens: &[u32]) -> Vec<u32> {
        let ntok = tokens.len();
        assert!(self.paged_decode(), "verify_batch_on requires paged KV (INK_PAGED_KV=1)");
        assert!(ntok >= 1 && ntok <= crate::specdec::SPEC_MAX_VERIFY, "verify block {ntok} out of range 1..=8");
        assert!(seq < self.streams, "stream {seq} of {}", self.streams);
        assert!(pos + ntok < self.max_ctx, "verify block exceeds max_ctx");
        assert!(!self.tier_on(), "verify_batch_on does not run with --kv-disk active");
        assert!(self.prune.borrow().is_none() && self.persona.borrow().is_none() && !fuse_mix());

        self.ensure_spec_scratch();
        self.batch_arena(ntok);
        self.set_tokens_on(seq, pos, tokens);
        self.prepare_qualia_think_span(seq, pos, tokens.len());

        // All verify `mv_batch` dispatches have `epi == 0` (CS is updated solely by `k_verify_kvprep`
        // and `k_verify_postconv`), so `seq_map` is unused and works for any `ntok <= 8`.
        let seq_map = 0u32;
        let bd = self.batched.borrow();
        let d = bd.as_ref().unwrap();

        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind_batch(&e, d);

        // 1. Snapshot all 48 slots' CS of `seq` before verify so partial acceptance can restore exact CS.
        {
            let n = (N_SLOT * NCH * 3) as u32;
            let off = self.cs_off(seq, 0);
            let sp = self.spec.borrow();
            e.buf(&sp.as_ref().unwrap().cs_pre, 0, 8);
            self.go(&e, C_LOOPCD, "k_loopcd_cs", &CsBakArgs { off, n, dir: 0, pad: 0 }, ((n as usize).div_ceil(256), 1, 1), 256);
            e.unbind(8);
        }

        // 2. Prepare paged KV tables for [pos .. pos + ntok) (deferred SWA retirement) & sync BOTH parities.
        let copies = {
            let mut pg = self.paged.borrow_mut();
            pg.as_mut().unwrap().prepare_verify(seq, pos, ntok)
        };
        for (kind, src, dst) in copies { self.paged_page_copy(&e, kind, src, dst); }
        self.paged_write_dirty(&e, seq, 0);
        self.paged_write_dirty(&e, seq, 1);

        // 3. Embed all `ntok` consecutive tokens into slices 0..ntok.
        for b in 0..ntok {
            let base = (b * d.stride) as u32;
            let ea = EmbedArgs {
                emb_lo: self.tok_embd.off as u32, emb_hi: (self.tok_embd.off >> 32) as u32,
                row_bytes: self.tok_embd.row_bytes, norm_off: self.tok_norm, out0: base, out1: base,
                tok_index: (self.tok_base(seq) + pos + b) as u32, ty: self.tok_embd.ty, eps: self.eps,
            };
            self.go(&e, C_EMBED, "k_embed", &ea, (1, 1, 1), 256);
        }

        // 4. Forward pass through prelude, 3 loop passes (+ --loop-cd contrast), and tail.
        self.done.set(0);
        let mut va = VecAlloc { next: 1, n: N_VEC };
        let mut blocks: Vec<usize> = Vec::new();
        let mut cur = 0usize;
        let alpha = self.loop_cd.get();
        let cd_pass = self.loop_cd_pass.get().min(N_PASS - 1);
        let cd = alpha != 0.0;

        let tap_on = self.dspark_enabled();
        for ip in 0..LOOP_START {
            if tap_on && ip == 5 { self.dspark_copy_tap(&cb, &d.buf, Arena::vec(cur), d.stride as u32, ntok, 0); }
            cur = self.layer_verify_batch(&e, seq, pos, ntok, seq_map, d, ip, ip, cur, &mut blocks, None, &mut va, &[], true);
        }
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        let mut bank = (0usize, 0usize);
        for pass in 0..N_PASS {
            if pass > 0 { cur = prelude; blocks = prelude_blocks.clone(); }
            let msg = if pass > 0 { Some(bank) } else { None };
            let pinned: Vec<usize> = { let mut p = vec![prelude]; if pass > 0 { p.push(bank.0); p.push(bank.1); } p };
            for ip in LOOP_START..LOOP_END {
                if tap_on && pass == 1 && ip == 11 { self.dspark_copy_tap(&cb, &d.buf, Arena::vec(cur), d.stride as u32, ntok, 1); }
                if tap_on && pass == 2 && ip == 17 { self.dspark_copy_tap(&cb, &d.buf, Arena::vec(cur), d.stride as u32, ntok, 2); }
                cur = self.layer_verify_batch(&e, seq, pos, ntok, seq_map, d, slot_of(pass, ip), ip, cur, &mut blocks, msg, &mut va, &pinned, true);
            }
            bank = (*blocks.get(prelude_blocks.len() + 1).unwrap_or(&0), cur);
            if cd && pass == cd_pass {
                self.contrast_logits_verify(&e, seq, pos, ntok, seq_map, d, cur, &blocks, prelude);
            }
        }
        for ip in LOOP_END..N_PHYS {
            cur = self.layer_verify_batch(&e, seq, pos, ntok, seq_map, d, ip, ip, cur, &mut blocks, None, &mut va, &[], true);
        }

        // 5. Output mix + lm_head (fused --loop-cd if enabled) + greedy argmax into compact token slots.
        if cd {
            self.output_mix_batch(&e, cur, &blocks, self.ar.fout, d, ntok);
            if tap_on { self.dspark_copy_tap(&cb, &d.buf, self.ar.fout, d.stride as u32, ntok, 3); }
            self.mv_loopcd_batch(&e, self.ar.fout, self.ar.fout2, self.ar.logits, alpha, d, ntok);
        } else {
            self.output_logits_batch(&e, cur, &blocks, self.ar.logits, d, ntok);
            if tap_on { self.dspark_copy_tap(&cb, &d.buf, self.ar.fout, d.stride as u32, ntok, 3); }
        }
        let nparts = 128u32;
        let co = self.compact_tok_off() as u32;
        let mut am = ArgmaxBatchArgs {
            logits_off: self.ar.logits, n: self.n_vocab as u32, part_off: self.ar.amax, nparts,
            tstride: d.stride as u32, ntok: ntok as u32, compact_off: u32::MAX, pad: 0, out_idx: [0; 8],
        };
        for b in 0..ntok { am.out_idx[b] = co + b as u32; }
        self.go(&e, C_ARGMAX, "k_argmax_b1", &am, (nparts as usize, ntok, 1), 1024);
        self.go(&e, C_ARGMAX, "k_argmax_b2", &am, (ntok, 1, 1), 32);

        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        self.read_compact_tokens(ntok)
    }

    /// Commit the accepted prefix `[pos .. pos + acc)` (`1 <= acc <= ntok`) of a `verify_batch_on`
    /// call: releases any rejected pages, retires dead SWA pages, and restores all 48 slots' 3-tap
    /// conv state to exact position `pos + acc` when `acc < ntok`.
    pub fn commit_verify_on(&self, seq: usize, pos: usize, acc: usize, ntok: usize) {
        {
            let mut pg = self.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            p.commit_verify(seq, pos, acc, ntok);
        }
        if self.has_think_only_qualia() && pos + acc > 0 {
            let st = self.sync_think_state(seq, pos + acc - 1);
            unsafe { *(self.qualia_think_state.contents().as_ptr() as *mut u32).add(seq) = st as u32; }
        }
        if acc < ntok {
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind(&e);
            self.paged_write_dirty(&e, seq, 0);
            self.paged_write_dirty(&e, seq, 1);
            let a = SpecCsRestoreArgs {
                cs_base: self.cs_off(seq, 0),
                acc: acc as u32,
                n_total: (N_SLOT * NCH) as u32,
                pad: 0,
            };
            {
                let sp = self.spec.borrow();
                let s = sp.as_ref().unwrap();
                e.buf(&s.cs_pre, 0, 8);
                e.buf(&s.hist, 0, 9);
            }
            self.go(&e, C_LOOPCD, "k_spec_cs_restore", &a, ((N_SLOT * NCH).div_ceil(256), 1, 1), 256);
            e.unbind(8);
            e.unbind(9);
            e.end();
            cb.commit();
            // Same FIFO HIP stream: no host sync needed before `dspark_inject_taps` / next GPU step!
        }
        if self.dspark_enabled() {
            if let Some(ds) = self.dspark.borrow().as_ref() {
                ds.observe_accept(ntok.saturating_sub(1), acc.saturating_sub(1));
            }
            self.dspark_inject_taps(seq, pos, acc);
        }
        if self.sparse_on() && seq == 0 {
            let done_pages = (pos + acc) / crate::paged::KV_BLK;
            self.summarize_full_pages(0, done_pages, pos + acc);
        }
    }

    /// Zero-VRAM shared-prefix loop-skipping self-speculation round (`--spec-loop`).
    ///
    /// Drafts `k_draft` tokens (`1..=7`) from `tok0` at `pos0` using one of:
    /// - `SpecLoopMode::L2t`: `Prelude (6L) -> Pass 2 KV slots (12L, no-msg) -> Tail (6L)` (no loopcd;
    ///   reuses exact Prelude `slots 0..6` in verify)
    /// - `SpecLoopMode::L02`: `Prelude (6L) -> Loop 0 (12L) -> Loop 2 (12L) -> Tail (6L)` (no Loop 1, no loopcd;
    ///   reuses exact Prelude + Loop 0 `slots 0..18` in verify)
    /// - `SpecLoopMode::L0` : `Prelude (6L) -> Loop 0 (12L) -> Tail (6L)` (no Loop 1/2, no loopcd;
    ///   reuses exact Prelude + Loop 0 `slots 0..18` in verify)
    ///
    /// Restores every non-kept slot's conv state (`slots_keep..48`, including Tail `18..24` and
    /// Pass 2 `36..48`) back to `pos0` from `spec.cs_pre`, then verifies ALL `T = k_draft + 1`
    /// tokens starting directly at Pass 0 (`L2t`) or Pass 1 (`L02`/`L0`) + Real Tail + optional
    /// Contrast Tail / fused LoopCD LM head!
    ///
    /// Returns `(drafts, draft_dists, target_argmaxes)`. Full target logits for verify slot `b`
    /// remain readable via `self.batch_logits(b)`. Caller MUST follow with
    /// `self.commit_spec_loop_on(seq, pos0, acc, drafts.len() + 1, mode)`.
    pub fn spec_loop_round_on(
        &self,
        seq: usize,
        pos0: usize,
        tok0: u32,
        k_draft: usize,
        mode: crate::specdec::SpecLoopMode,
        mut draft_sampler: Option<&mut crate::sampler::Sampler>,
    ) -> (Vec<u32>, Option<Vec<crate::specdec::DraftDist>>, Vec<u32>) {
        use crate::specdec::{DraftDist, SpecLoopMode};
        assert!(mode != SpecLoopMode::Off && k_draft >= 1 && k_draft < crate::specdec::SPEC_MAX_VERIFY);
        assert!(self.paged_decode(), "spec_loop_round_on requires paged KV");
        assert!(seq < self.streams && pos0 + k_draft + 1 < self.max_ctx);
        assert!(!self.tier_on() && self.prune.borrow().is_none() && self.persona.borrow().is_none() && !fuse_mix());

        let ntok = k_draft + 1;
        self.ensure_spec_loop_scratch();
        self.batch_arena(ntok);

        let bd = self.batched.borrow();
        let d = bd.as_ref().unwrap();
        let is_l2t = mode == SpecLoopMode::L2t;
        let slots_keep = if is_l2t { LOOP_START } else { LOOP_END }; // 6 for L2t, 18 for L02/L0
        let cs_l0_stride = (slots_keep * NCH * 3) as u32;
        // Restore EVERY non-kept slot (`slots_keep..48`), crucially including Tail `slots 18..24`
        // (`slot_of(0, 18..24) == 18..24`) and Pass 2 `slots 36..48` touched during drafting!
        let cs_restore_off = (slots_keep * NCH * 3) as u32;
        let cs_restore_n = ((N_SLOT - slots_keep) * NCH * 3) as u32;
        let alpha = self.loop_cd.get();
        let cd_pass = self.loop_cd_pass.get().min(N_PASS - 1);
        let cd = alpha != 0.0;

        let greedy = draft_sampler.is_none();
        let ar = self.ar;
        let mut drafts = Vec::with_capacity(k_draft);
        let mut draft_dists = if greedy { None } else { Some(Vec::with_capacity(k_draft)) };

        // Write tok0 at pos0. In greedy mode, setup + all K drafts + bonus + full verify run in ONE
        // single GPU command buffer (zero intermediate CPU-GPU syncs!): each draft step's k_argmax2
        // writes `toks[pos0 + b + 1]` directly on GPU for the next step's k_embed!
        self.set_tokens_on(seq, pos0, &[tok0]);

        let cb_fused = if greedy { Some(self.gpu.cmd()) } else { None };
        let mut cx_fused = cb_fused.as_ref().map(|cb| Cx { e: Enc::new(cb), cb: None });

        // 0. Snapshot all 48 slots' CS at pos0 and prepare paged KV tables for [pos0 .. pos0 + ntok).
        {
            let copies = {
                let mut pg = self.paged.borrow_mut();
                pg.as_mut().unwrap().prepare_verify(seq, pos0, ntok)
            };
            let run_setup = |e: &Enc| {
                self.bind(e);
                let n = (N_SLOT * NCH * 3) as u32;
                let off = self.cs_off(seq, 0);
                {
                    let sp = self.spec.borrow();
                    e.buf(&sp.as_ref().unwrap().cs_pre, 0, 8);
                }
                self.go(e, C_LOOPCD, "k_loopcd_cs", &CsBakArgs { off, n, dir: 0, pad: 0 }, ((n as usize).div_ceil(256), 1, 1), 256);
                e.unbind(8);
                for &(kind, src, dst) in &copies { self.paged_page_copy(e, kind, src, dst); }
                self.paged_write_dirty(e, seq, 0);
                self.paged_write_dirty(e, seq, 1);
            };
            if let Some(cx) = cx_fused.as_mut() {
                run_setup(&cx.e);
            } else {
                let cb = self.gpu.cmd();
                let e = Enc::new(&cb);
                run_setup(&e);
                e.end();
                cb.commit();
                cb.waitUntilCompleted();
            }
        }

        // Deterministic VecAlloc indices captured on b = 0 (identical for all b).
        let mut saved_prelude = 0usize;
        let mut saved_prelude_blocks: Vec<usize> = Vec::new();
        let mut saved_bank0 = (0usize, 0usize);
        let mut saved_cur0 = 0usize;
        let mut saved_blocks0: Vec<usize> = Vec::new();
        let mut cur_tok = tok0;

        // 1. Draft `k_draft` tokens autoregressively, saving exact kept prefix states into `d.buf`.
        for b in 0..k_draft {
            let pos = pos0 + b;
            let cb_step = if !greedy {
                self.set_tokens_on(seq, pos, &[cur_tok]);
                Some(self.gpu.cmd())
            } else {
                None
            };
            let mut cx_step = cb_step.as_ref().map(|cb| Cx { e: Enc::new(cb), cb: None });
            let cx: &mut Cx = if let Some(c) = cx_fused.as_mut() { c } else { cx_step.as_mut().unwrap() };
            self.bind(&cx.e);

            let ea = EmbedArgs {
                emb_lo: self.tok_embd.off as u32, emb_hi: (self.tok_embd.off >> 32) as u32,
                row_bytes: self.tok_embd.row_bytes, norm_off: self.tok_norm,
                out0: Arena::vec(0), out1: Arena::vec(0),
                tok_index: (self.tok_base(seq) + pos) as u32, ty: self.tok_embd.ty, eps: self.eps,
            };
            self.go(&cx.e, C_EMBED, "k_embed", &ea, (1, 1, 1), 256);

            self.done.set(0);
            let mut va = VecAlloc { next: 1, n: N_VEC };
            let mut blocks: Vec<usize> = Vec::new();
            let mut cur = 0usize;
            for ip in 0..LOOP_START {
                cur = self.layer(cx, seq, pos, ip, ip, cur, &mut blocks, None, &mut va, &[]);
            }
            let prelude = cur;
            let prelude_blocks = blocks.clone();
            let (bank0, cur0, blocks0) = if !is_l2t {
                let pinned0 = [prelude];
                for ip in LOOP_START..LOOP_END {
                    cur = self.layer(cx, seq, pos, slot_of(0, ip), ip, cur, &mut blocks, None, &mut va, &pinned0);
                }
                let bk = (*blocks.get(prelude_blocks.len() + 1).unwrap_or(&0), cur);
                (bk, cur, blocks.clone())
            } else {
                ((0, 0), prelude, prelude_blocks.clone())
            };

            if b == 0 {
                saved_prelude = prelude;
                saved_prelude_blocks = prelude_blocks.clone();
                saved_bank0 = bank0;
                saved_cur0 = cur0;
                saved_blocks0 = blocks0.clone();
            }

            // Save exact kept CS snapshot (`slots 0..6` for L2t, `0..18` for L02/L0) and arena vectors (`0..N_VEC`)!
            {
                let sp = self.spec.borrow();
                let cs_l0 = sp.as_ref().unwrap().cs_l0.as_ref().unwrap();
                let act = self.act.borrow();
                self.copy_f32(&cx.e, &self.cs, self.cs_off(seq, 0), cs_l0, (b as u32) * cs_l0_stride, cs_l0_stride);
                self.copy_f32(&cx.e, &act, 0, &d.buf, (b * d.stride) as u32, (N_VEC * E) as u32);
                drop(act);
                self.bind(&cx.e);
            }

            // Produce draft token (NO loop-cd!)
            match mode {
                SpecLoopMode::L2t => {
                    let pinned2 = [prelude];
                    for ip in LOOP_START..LOOP_END {
                        cur = self.layer(cx, seq, pos, slot_of(2, ip), ip, cur, &mut blocks, None, &mut va, &pinned2);
                    }
                    for ip in LOOP_END..N_PHYS {
                        cur = self.layer(cx, seq, pos, ip, ip, cur, &mut blocks, None, &mut va, &[]);
                    }
                    self.output_logits(&cx.e, cur, &blocks, ar.logits);
                }
                SpecLoopMode::L02 => {
                    cur = prelude;
                    blocks = prelude_blocks;
                    let pinned2 = [prelude, bank0.0, bank0.1];
                    for ip in LOOP_START..LOOP_END {
                        cur = self.layer(cx, seq, pos, slot_of(2, ip), ip, cur, &mut blocks, Some(bank0), &mut va, &pinned2);
                    }
                    for ip in LOOP_END..N_PHYS {
                        cur = self.layer(cx, seq, pos, ip, ip, cur, &mut blocks, None, &mut va, &[]);
                    }
                    self.output_logits(&cx.e, cur, &blocks, ar.logits);
                }
                SpecLoopMode::L0 => {
                    for ip in LOOP_END..N_PHYS {
                        cur = self.layer(cx, seq, pos, ip, ip, cur, &mut blocks, None, &mut va, &[]);
                    }
                    self.output_logits(&cx.e, cur, &blocks, ar.logits);
                }
                SpecLoopMode::Off => unreachable!(),
            }

            if greedy {
                let nparts = 128u32;
                let am = ArgmaxArgs {
                    logits_off: ar.logits, n: self.n_vocab as u32, part_off: ar.amax, nparts,
                    out_index: (self.tok_base(seq) + pos + 1) as u32, pad: [0; 3],
                };
                self.go(&cx.e, C_ARGMAX, "k_argmax1", &am, (nparts as usize, 1, 1), 1024);
                self.go(&cx.e, C_ARGMAX, "k_argmax2", &am, (1, 1, 1), 32);
            } else {
                cx_step.take().unwrap().e.end();
                let cb = cb_step.unwrap();
                cb.commit();
                cb.waitUntilCompleted();
                let smp = draft_sampler.as_deref_mut().unwrap();
                let lg = self.logits();
                let probs = smp.probs(lg);
                let u = smp.next_u01() as f32;
                let mut acc = 0.0f32;
                let mut chosen = probs.first().map_or(0, |&(id, _)| id);
                for &(id, p) in &probs {
                    acc += p;
                    if u <= acc { chosen = id; break; }
                }
                draft_dists.as_mut().unwrap().push(DraftDist { probs });
                drafts.push(chosen);
                cur_tok = chosen;
            }
        }

        // 2. Bonus token kept-prefix, restore all non-kept slots (`slots_keep..48`) CS back to pos0,
        //    then batched verify ALL `ntok` tokens starting at Pass 0 (L2t) or Pass 1 (L02/L0)!
        let bonus_pos = pos0 + k_draft;
        let cb_ver = if !greedy {
            self.set_tokens_on(seq, bonus_pos, &[cur_tok]);
            Some(self.gpu.cmd())
        } else {
            None
        };
        let mut cx_ver = cb_ver.as_ref().map(|cb| Cx { e: Enc::new(cb), cb: None });
        {
            let cx: &mut Cx = if let Some(c) = cx_fused.as_mut() { c } else { cx_ver.as_mut().unwrap() };
            self.bind(&cx.e);

            // 2a. Bonus token kept-prefix
            let ea = EmbedArgs {
                emb_lo: self.tok_embd.off as u32, emb_hi: (self.tok_embd.off >> 32) as u32,
                row_bytes: self.tok_embd.row_bytes, norm_off: self.tok_norm,
                out0: Arena::vec(0), out1: Arena::vec(0),
                tok_index: (self.tok_base(seq) + bonus_pos) as u32, ty: self.tok_embd.ty, eps: self.eps,
            };
            self.go(&cx.e, C_EMBED, "k_embed", &ea, (1, 1, 1), 256);
            self.done.set(0);
            let mut va = VecAlloc { next: 1, n: N_VEC };
            let mut blocks: Vec<usize> = Vec::new();
            let mut cur = 0usize;
            for ip in 0..LOOP_START {
                cur = self.layer(cx, seq, bonus_pos, ip, ip, cur, &mut blocks, None, &mut va, &[]);
            }
            let prelude = cur;
            if !is_l2t {
                let pinned0 = [prelude];
                for ip in LOOP_START..LOOP_END {
                    cur = self.layer(cx, seq, bonus_pos, slot_of(0, ip), ip, cur, &mut blocks, None, &mut va, &pinned0);
                }
            }
            {
                let sp = self.spec.borrow();
                let cs_l0 = sp.as_ref().unwrap().cs_l0.as_ref().unwrap();
                let act = self.act.borrow();
                self.copy_f32(&cx.e, &self.cs, self.cs_off(seq, 0), cs_l0, (k_draft as u32) * cs_l0_stride, cs_l0_stride);
                self.copy_f32(&cx.e, &act, 0, &d.buf, (k_draft * d.stride) as u32, (N_VEC * E) as u32);
                drop(act);
                self.bind(&cx.e);
            }

            // 2b. Restore every non-kept slot (`slots_keep..48`, including Tail `18..24` and Pass 2 `36..48`)
            //     CS back to exact `pos0` state from `spec.cs_pre`.
            {
                let sp = self.spec.borrow();
                let cs_pre = &sp.as_ref().unwrap().cs_pre;
                self.copy_f32(&cx.e, cs_pre, cs_restore_off, &self.cs, self.cs_off(seq, slots_keep), cs_restore_n);
            }

            // 2c. Batched verify ALL `ntok` tokens starting at Pass 0 (L2t) or Pass 1 (L02/L0)!
            let e = &cx.e;
            self.bind_batch(e, d);
            self.done.set(slots_keep);
            let seq_map = 0u32;

            // If cd is enabled and Pass 0 already ran during kept-prefix (`L02`/`L0`, `cd_pass == 0`),
            // run exact batched Contrast Tail now (against the cleanly restored Tail CS[18..24] at pos0).
            if !is_l2t && cd && cd_pass == 0 {
                self.contrast_logits_verify(e, seq, pos0, ntok, seq_map, d, saved_cur0, &saved_blocks0, saved_prelude);
            }

            let mut v_va = VecAlloc { next: 1, n: N_VEC };
            let mut bank = saved_bank0;
            let mut cur = saved_prelude;
            let mut blocks = saved_prelude_blocks.clone();
            let start_pass = if is_l2t { 0 } else { 1 };
            for pass in start_pass..N_PASS {
                cur = saved_prelude;
                blocks = saved_prelude_blocks.clone();
                let msg = if pass > 0 { Some(bank) } else { None };
                let pinned: Vec<usize> = { let mut p = vec![saved_prelude]; if pass > 0 { p.push(bank.0); p.push(bank.1); } p };
                for ip in LOOP_START..LOOP_END {
                    cur = self.layer_verify_batch(e, seq, pos0, ntok, seq_map, d, slot_of(pass, ip), ip, cur, &mut blocks, msg, &mut v_va, &pinned, true);
                }
                bank = (*blocks.get(saved_prelude_blocks.len() + 1).unwrap_or(&0), cur);
                if cd && pass == cd_pass {
                    self.contrast_logits_verify(e, seq, pos0, ntok, seq_map, d, cur, &blocks, saved_prelude);
                }
            }
            for ip in LOOP_END..N_PHYS {
                cur = self.layer_verify_batch(e, seq, pos0, ntok, seq_map, d, ip, ip, cur, &mut blocks, None, &mut v_va, &[], true);
            }

            if cd {
                self.output_mix_batch(e, cur, &blocks, self.ar.fout, d, ntok);
                self.mv_loopcd_batch(e, self.ar.fout, self.ar.fout2, self.ar.logits, alpha, d, ntok);
            } else {
                self.output_logits_batch(e, cur, &blocks, self.ar.logits, d, ntok);
            }

            let nparts = 128u32;
            let co = self.compact_tok_off() as u32;
            let mut am = ArgmaxBatchArgs {
                logits_off: self.ar.logits, n: self.n_vocab as u32, part_off: self.ar.amax, nparts,
                tstride: d.stride as u32, ntok: ntok as u32, compact_off: u32::MAX, pad: 0, out_idx: [0; 8],
            };
            for b in 0..ntok { am.out_idx[b] = co + b as u32; }
            self.go(e, C_ARGMAX, "k_argmax_b1", &am, (nparts as usize, ntok, 1), 1024);
            self.go(e, C_ARGMAX, "k_argmax_b2", &am, (ntok, 1, 1), 32);
        }
        if let Some(cx) = cx_fused.take() {
            cx.e.end();
            let cb = cb_fused.unwrap();
            cb.commit();
            cb.waitUntilCompleted();
            let raw = self.toks.read_range::<i32>((self.tok_base(seq) + pos0 + 1) * 4, k_draft);
            for &t in &raw { drafts.push(t as u32); }
        } else {
            cx_ver.take().unwrap().e.end();
            let cb = cb_ver.unwrap();
            cb.commit();
            cb.waitUntilCompleted();
        }
        let target_am = self.read_compact_tokens(ntok);
        (drafts, draft_dists, target_am)
    }

    /// Commit the accepted prefix `[pos .. pos + acc)` (`1 <= acc <= ntok`) of a `spec_loop_round_on`
    /// call: rolls back rejected KV pages and restores exact 48-slot CS (verified slots via
    /// `k_spec_cs_restore`, kept prefix `slots 0..6` for `L2t` or `0..18` for `L02`/`L0` from `spec.cs_l0[acc - 1]`).
    pub fn commit_spec_loop_on(&self, seq: usize, pos: usize, acc: usize, ntok: usize, mode: crate::specdec::SpecLoopMode) {
        {
            let mut pg = self.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            p.commit_verify(seq, pos, acc, ntok);
        }
        if self.has_think_only_qualia() && pos + acc > 0 {
            let st = self.sync_think_state(seq, pos + acc - 1);
            unsafe { *(self.qualia_think_state.contents().as_ptr() as *mut u32).add(seq) = st as u32; }
        }
        if acc < ntok {
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind(&e);
            self.paged_write_dirty(&e, seq, 0);
            self.paged_write_dirty(&e, seq, 1);
            let a = SpecCsRestoreArgs {
                cs_base: self.cs_off(seq, 0),
                acc: acc as u32,
                n_total: (N_SLOT * NCH) as u32,
                pad: 0,
            };
            {
                let sp = self.spec.borrow();
                let s = sp.as_ref().unwrap();
                e.buf(&s.cs_pre, 0, 8);
                e.buf(&s.hist, 0, 9);
            }
            self.go(&e, C_LOOPCD, "k_spec_cs_restore", &a, ((N_SLOT * NCH).div_ceil(256), 1, 1), 256);
            e.unbind(8);
            e.unbind(9);
            // Overwrite kept prefix CS (`slots 0..6` for L2t, `0..18` for L02/L0) from exact snapshot `acc - 1`
            let slots_keep = if mode == crate::specdec::SpecLoopMode::L2t { LOOP_START } else { LOOP_END };
            let cs_l0_stride = (slots_keep * NCH * 3) as u32;
            {
                let sp = self.spec.borrow();
                let cs_l0 = sp.as_ref().unwrap().cs_l0.as_ref().unwrap();
                self.copy_f32(&e, cs_l0, ((acc - 1) as u32) * cs_l0_stride, &self.cs, self.cs_off(seq, 0), cs_l0_stride);
            }
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
        }
        if self.sparse_on() && seq == 0 {
            let done_pages = (pos + acc) / crate::paged::KV_BLK;
            self.summarize_full_pages(0, done_pages, pos + acc);
        }
    }

    /// `--loop-cd` contrast tail during `verify_batch_on` (does not record into `spec.hist`).
    #[allow(clippy::too_many_arguments)]
    fn contrast_logits_verify(&self, e: &Enc, seq: usize, pos: usize, ntok: usize, seq_map: u32, d: &BatchDec, cur: usize, blocks: &[usize], prelude: usize) {
        self.cs_bak_tok(e, seq, 0, 0);
        let (mut early, pinned) = (cur, [prelude, cur]);
        let mut st = blocks.to_vec();
        let mut va = VecAlloc { next: 1, n: N_VEC };
        for ip in LOOP_END..N_PHYS {
            early = self.layer_verify_batch(e, seq, pos, ntok, seq_map, d, ip, ip, early, &mut st, None, &mut va, &pinned, false);
        }
        self.output_mix_batch(e, early, &st, self.ar.fout2, d, ntok);
        self.cs_bak_tok(e, seq, 0, 1);
    }

    /// One layer of a speculative verify block `[pos .. pos + ntok)` on stream `seq`.
    /// Dense GEMVs (`QKV`, `WO`, `router`), loop controllers, depth mixes, and MoE experts run
    /// in parallel across all `ntok` tokens; the 4-tap convs (`k_verify_kvprep`, `k_verify_postconv`)
    /// run sequentially in registers across `0..ntok`, and `k_attn_paged[_kv4]_b` attends with `noown=1`.
    #[allow(clippy::too_many_arguments)]
    fn layer_verify_batch(
        &self, e: &Enc, seq: usize, pos0: usize, ntok: usize, seq_map: u32, d: &BatchDec,
        slot: usize, ip: usize, cur: usize, blocks: &mut Vec<usize>,
        msg: Option<(usize, usize)>, va: &mut VecAlloc, pinned: &[usize], save_hist: bool,
    ) -> usize {
        self.done.set(self.done.get() + 1);
        let l = &self.layers[ip];
        let ar = self.ar;
        let ctl = msg.map(|_| &self.loops[ip - LOOP_START]);
        let cs_slot = self.cs_off(seq, slot);
        let norms: [i32; 3] = if l.swa { [l.attn_norm; 3] } else { [l.q_inp_norm, l.k_inp_norm, l.v_inp_norm] };
        let mut st = blocks.clone(); st.push(cur);
        let nq = if l.attn_res_query >= 0 { l.n_attn_q } else { 1 };

        // ---- attention inputs
        let xin: [u32; 3];
        if let Some(lw) = ctl {
            let (b0, b1) = msg.unwrap();
            let mut ja = self.mix_job(&st, l.attn_res_query, nq, &ar.inp[..nq as usize], &[]);
            if l.swa { ja.ncopy[0] = [ar.cat[0] as i32, ar.cat[1] as i32, ar.cat[2] as i32]; }
            else { for j in 0..3 { ja.ncopy[j][0] = ar.cat[j] as i32; } }
            let mut jm = self.mix_job(&[b0, b1], lw.msg_query as i32, 4, &ar.msg, &[]);
            for j in 0..4 { jm.ncopy[j][0] = (ar.cat[j] + E as u32) as i32; }
            self.mix_batch(e, C_MIXA, &[ja, jm], d, ntok);
            let mut cj = Vec::new();
            for j in 0..3 {
                let u = if l.swa { ar.inp[0] } else { ar.inp[j] };
                cj.push(CtrlJob { u_off: u, m_off: ar.msg[j], d_off: lw.down[j], out_off: ar.ctrlg[j], gain_off: lw.gain[j],
                                  forget_off: lw.forget[j], res_out: ar.cin[j], ss_off: ar.ssp[j], norm_w: norms[j], ctr: 8 + j as u32 });
            }
            self.ctrl_dec_batch(e, &cj, d, ntok);
            xin = ar.cin;
        } else {
            let nn: Vec<i32> = if l.swa { vec![l.attn_norm] } else { norms.to_vec() };
            self.mix_batch(e, C_MIXA, &[self.mix_job(&st, l.attn_res_query, nq, &ar.inp[..nq as usize], &nn)], d, ntok);
            xin = if l.swa { [ar.inp[0]; 3] } else { [ar.inp[0], ar.inp[1], ar.inp[2]] };
        }
        // ---- fused QKV projections (parallel across all `ntok` verify tokens)
        let mut segs = vec![Self::seg(&l.wq, xin[0], ar.q), Self::seg(&l.wgate, xin[0], ar.gate), Self::seg(&l.wrel, xin[0], ar.rel),
                            Self::seg(&l.wsink, xin[0], ar.sink), Self::seg(&l.wk, xin[1], ar.k), Self::seg(&l.wv, xin[2], ar.v)];
        if let (Some(kp), Some(vp)) = (&l.kconvp, &l.vconvp) { segs.push(Self::seg(kp, xin[1], ar.kdyn)); segs.push(Self::seg(vp, xin[2], ar.vdyn)); }
        self.mv_batch(e, C_QKV, &segs, MvArgs::default(), d, ntok, seq_map);

        // ---- sequential 4-tap K/V conv + norm + paged KV write over [pos0 .. pos0 + ntok)
        let kind = if l.swa { 0 } else { 1 };
        let use_kv4 = !l.swa && self.kv4;
        let slot_i = self.slot_kind[slot].1 as u32;
        let (n_pages, pt_wrap, pt_base, pt_stride, tbl_off) = {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("paged decode without a pool");
            let n = if l.swa { p.swa.n_pages } else { p.full.n_pages };
            let (b, s) = p.pt_stripe(kind);
            let tbl = if l.swa { &p.seqs[seq].swa } else { &p.seqs[seq].full };
            (n as u32, tbl.wrap, b, s, tbl.off)
        };
        let vkp = VerifyKvPrepArgs {
            ntok: ntok as u32, tstride: d.stride as u32, pos0: pos0 as u32,
            n_pages, slot: slot_i, pt_wrap,
            k_off: ar.k, v_off: ar.v, kconv_w: l.k_conv, vconv_w: l.v_conv, cs_off: cs_slot,
            kdyn_off: if l.swa { -1 } else { ar.kdyn as i32 },
            vdyn_off: if l.swa { -1 } else { ar.vdyn as i32 },
            is_kv4: use_kv4 as u32, save_hist: save_hist as u32, hist_slot: slot as u32, pad: 0,
        };
        {
            let pg = self.paged.borrow();
            let p = pg.as_ref().unwrap();
            e.buf(if l.swa { &p.swa.buf } else { &p.full.buf }, 0, 3);
            e.buf(&p.tables[0], tbl_off * 4, 8);
            let sp = self.spec.borrow();
            e.buf(&sp.as_ref().unwrap().hist, 0, 9);
        }
        self.go(e, C_ATTN, "k_verify_kvprep", &vkp, (NKV, 2, 1), 128);
        e.unbind(8);
        e.unbind(9);

        // ---- causal paged decode attention across all `ntok` verify tokens (`noown = 1`: K/V already in pool)
        let base = AttnArgs {
            cs_off: (slot * NCH * 3) as u32,
            kdyn_off: if l.swa { -1 } else { ar.kdyn as i32 },
            vdyn_off: if l.swa { -1 } else { ar.vdyn as i32 },
            q_off: ar.q, k_off: ar.k, v_off: ar.v, r_off: ar.rel, sink_off: ar.sink, part_off: ar.part,
            kconv_w: l.k_conv, vconv_w: l.v_conv, qclip_w: l.q_clip, relclip_w: l.rel_clip, relbias_w: l.rel_bias,
            ctr: 0, gate_off: ar.gate, out_off: ar.attn_g, istr: HD as u32, noown: 1, ..Default::default()
        };
        let mut ba = PagedAttnBArgs {
            pa: PagedAttnArgs { a: base, n_pages, slot: slot_i, pt_wrap, pad: 0 },
            ntok: ntok as u32, tstride: d.stride as u32, cs_stride: CS_SEQ as u32, pt_base, pt_stride,
            tok: [AttnTok::default(); 8],
        };
        let mut maxsplit = 1usize;
        for b in 0..ntok {
            let pos = pos0 + b;
            let swa_floor = if l.swa { self.swa_min_kpos(seq).min(pos) } else { 0 };
            let first_pos = if l.swa { (pos + 1).saturating_sub(EXT).max(swa_floor) } else { 0 };
            let nkeys = pos + 1 - first_pos;
            let kps = Self::split_kps(nkeys);
            let nsplit = nkeys.div_ceil(kps);
            let tau = if l.swa { 1.0 } else { 1.0 + self.log_alpha * (((pos + 1) as f32 / self.log_floor).max(1.0)).ln() };
            ba.tok[b] = AttnTok {
                pos: pos as u32, nkeys: nkeys as u32, first_pos: first_pos as u32, kps: kps as u32,
                nsplit: nsplit as u32, sp0: 0, tau, par: (((seq as u32) + 1) << 8) | ((pos & 1) as u32),
            };
            maxsplit = maxsplit.max(nsplit);
        }
        {
            let pg = self.paged.borrow();
            let p = pg.as_ref().unwrap();
            e.buf(if l.swa { &p.swa.buf } else { &p.full.buf }, 0, 3);
            e.buf(&p.tables[0], 0, 8);
            e.buf(&p.tables[1], 0, 9);
        }
        let attn_k = if use_kv4 { "k_attn_paged_kv4_b" } else { "k_attn_paged_b" };
        self.go(e, C_ATTN, attn_k, &ba, (maxsplit, NKV, ntok), 128);
        e.unbind(8);
        e.unbind(9);

        // ---- output projection (raw, parallel) + sequential 4-tap attn_post_conv (+ residual)
        let block_start = ip % BLOCK == 0;
        let mut live: Vec<usize> = blocks.clone(); live.push(cur); live.extend_from_slice(pinned);
        let mid = va.alloc(&live);
        let mut so = Self::seg(&l.wo, ar.attn_g, Arena::vec(mid));
        so.epi = 0; so.res_off = -1;
        self.mv_batch(e, C_WO, &[so], MvArgs::default(), d, ntok, seq_map);
        {
            let pc = VerifyPostConvArgs {
                ntok: ntok as u32, tstride: d.stride as u32,
                in_off: Arena::vec(mid), out_off: Arena::vec(mid),
                convw_off: l.attn_post_conv, cs_off: cs_slot + (2 * NKV * HD * 3) as u32,
                res_off: if block_start { -1 } else { Arena::vec(cur) as i32 },
                save_hist: save_hist as u32, hist_slot: slot as u32, hist_ch_off: (2 * NKV * HD) as u32,
                pad0: 0, pad1: 0,
            };
            let sp = self.spec.borrow();
            e.buf(&sp.as_ref().unwrap().hist, 0, 8);
            self.go(e, C_WO, "k_verify_postconv", &pc, (E / 32, 1, 1), 32);
            e.unbind(8);
        }
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::PostAttn, Arena::vec(mid), d.stride as u32, ntok, 0);
        if block_start { blocks.push(cur); }

        // ---- FFN input + router + MoE experts (parallel across `ntok`, skip fused post-conv via pad[2]=1)
        let mut st = blocks.clone(); st.push(mid);
        let x_off = if let Some(lw) = ctl {
            let mut jf = self.mix_job(&st, l.ffn_res_query as i32, 1, &[ar.fin], &[]);
            jf.ncopy[0][0] = ar.cat[3] as i32;
            self.mix_batch(e, C_MIXF, &[jf], d, ntok);
            let job = CtrlJob { u_off: ar.fin, m_off: ar.msg[3], d_off: lw.down[3], out_off: ar.ctrlg[3], gain_off: lw.gain[3],
                                forget_off: lw.forget[3], res_out: ar.finc, ss_off: ar.ssp[3], norm_w: l.ffn_norm as i32, ctr: 11 };
            self.ctrl_dec_batch(e, &[job], d, ntok);
            ar.finc
        } else {
            let jf = self.mix_job(&st, l.ffn_res_query as i32, 1, &[ar.fin], &[l.ffn_norm as i32]);
            self.mix_batch(e, C_MIXF, &[jf], d, ntok);
            ar.fin
        };
        let sel = ar.sel_log + ((self.done.get() - 1) * 16) as u32;
        let rpost = MvArgs { post: 1, ctr: 12, bias_off: l.exp_bias, sel_off: sel, wscale: self.wscale, ..Default::default() };
        self.mv_batch(e, C_ROUTER, &[Self::seg_pb(l.router, NEXP as u32, E as u32, x_off, ar.rlog)], rpost, d, ntok, seq_map);
        let mut live: Vec<usize> = blocks.clone(); live.push(mid); live.extend_from_slice(pinned);
        let out = va.alloc(&live);
        let dn_rw: u32 = if strict_parity() { 8 } else { 4 };
        let ma = MoeArgs {
            logits_off: ar.rlog, bias_off: l.exp_bias, sel_off: sel, x_off,
            norm_off: -1, ss_off: -1, ss_n: 0, eps: self.eps,
            gu_lo: l.gu.off as u32, gu_hi: (l.gu.off >> 32) as u32, gu_expert_bytes: l.gu.expert_bytes as u32, gu_row_bytes: l.gu.row_bytes,
            gu_type: l.gu.ty, act_off: ar.act, wscale: self.wscale, beta: self.situ_beta, lbeta: self.situ_lbeta,
            dn_lo: l.dn.off as u32, dn_hi: (l.dn.off >> 32) as u32, dn_expert_bytes: l.dn.expert_bytes as u32, dn_row_bytes: l.dn.row_bytes,
            dn_type: l.dn.ty, out_off: Arena::vec(out), res_off: Arena::vec(mid) as i32, cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32,
            convw_off: l.ffn_post_conv,
            pad: [dn_rw, strict_parity() as u32, 1], // pad[2]=1: skip fused post-conv, output raw y into Arena::vec(out)
        };
        let bma = MoeBArgs {
            a: ma, ntok: ntok as u32, tstride: d.stride as u32, cs_stride: CS_SEQ as u32,
            as_off: d.as_off, tiles_off: d.tiles_off, ntiles_off: d.ntiles_off, pad: seq_map,
        };
        let ta = TileArgs {
            ntok: ntok as u32, tstride: d.stride as u32, sel_off: sel, as_off: d.as_off,
            tiles_off: d.tiles_off, ntiles_off: d.ntiles_off, pad: [0; 2],
        };
        self.go(e, C_TOPK, "k_moe_tiles_dec_b", &ta, (1, 1, 1), 128);
        if !strict_parity() && l.gu.ty == T_IQ4_XS {
            let qa = MvQuantBArgs {
                nslot: 1, ntok: ntok as u32, tstride: d.stride as u32,
                xq_off: d.xq_off, xd_off: d.xd_off, pad0: 0, pad1: 0, pad2: 0,
                in_off: [x_off, 0, 0, 0],
                k: [E as u32, 0, 0, 0],
            };
            self.go(e, C_GU, "k_mv_quant_b", &qa, (E / 32, ntok, 1), 32);
            let mut bma_gu = bma;
            bma_gu.a.norm_off = d.xq_off as i32;
            bma_gu.a.ss_off = d.xd_off as i32;
            let gu_k = if ntok > MVB_NT { "k_moe_gu_verify_b8" } else { "k_moe_gu_verify_b" };
            self.go(e, C_GU, gu_k, &bma_gu, (FF / 4, ntok * TOPK, 1), 128);
        } else {
            let gu_k = if ntok > MVB_NT { "k_moe_gu_b8" } else { "k_moe_gu_b" };
            self.go(e, C_GU, gu_k, &bma, (FF / 4, ntok * TOPK, 1), 128);
        }
        let use_tiled_dn = !strict_parity() && l.dn.ty == T_IQ4_NL;
        let dn_part_off = if use_tiled_dn {
            let mqa = MoeQuantActArgs {
                ntok: ntok as u32, tstride: d.stride as u32, act_off: ar.act,
                xq_off: d.xq_off, xd_off: d.xd_off, pad: [0; 3],
            };
            self.go(e, C_DOWN, "k_moe_quant_act_b", &mqa, (FF / 32, TOPK, ntok), 32);
            let mut bma_dn = bma;
            bma_dn.a.out_off = d.dn_part_off;
            bma_dn.a.norm_off = d.xq_off as i32;
            bma_dn.a.ss_off = d.xd_off as i32;
            let dn_k = if ntok > MVB_NT { "k_moe_down_verify_b8" } else { "k_moe_down_verify_b" };
            self.go(e, C_DOWN, dn_k, &bma_dn, (E / 16, ntok * TOPK, 1), 128);
            d.dn_part_off
        } else {
            self.go(e, C_DOWN, "k_moe_down_b", &bma, ((E as u32 / dn_rw / 4) as usize, ntok, 1), 128);
            0
        };
        {
            let pc = VerifyPostConvArgs {
                ntok: ntok as u32, tstride: d.stride as u32,
                in_off: Arena::vec(out), out_off: Arena::vec(out),
                convw_off: l.ffn_post_conv, cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32,
                res_off: Arena::vec(mid) as i32,
                save_hist: save_hist as u32, hist_slot: slot as u32, hist_ch_off: (2 * NKV * HD + E) as u32,
                pad0: dn_part_off, pad1: 0,
            };
            let sp = self.spec.borrow();
            e.buf(&sp.as_ref().unwrap().hist, 0, 8);
            self.go(e, C_DOWN, "k_verify_postconv", &pc, (E / 32, 1, 1), 32);
            e.unbind(8);
        }
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::PostFfn, Arena::vec(out), d.stride as u32, ntok, 0);
        self.last_out.set(out);
        self.last_mid.set(mid);
        out
    }

    // ======================================================================== batched prefill
    fn gemm(&self, e: &Enc, cls: u32, segs: &[GSeg], t: usize) {
        if self.skip.get() & (1 << cls) != 0 { return; }
        // dense segments go to the int8 consumer (k_gemm_qx) by default, or to the fdot2 fp16 consumer
        // (k_gemm_p) with INK_PF_F16=1, and to the legacy 64-row FMA consumer (k_gemm) with
        // INK_PF_LEGACY=1; the expert GEMMs pick their own kernel in `layer_b`
        if self.pf_f16 || self.pf_legacy || self.tensor { self.gemm_f16(e, cls, segs, t); }
        else { self.gemm_i8(e, cls, segs, t); }
    }

    /// One int8 GEMM per group of segments that share a (input, K): the group's f32 input rows are
    /// quantised once by k_quant8 into the xq slab, then k_gemm_qx dots them against the int8 weights.
    /// A call that is not entirely int8-able (a split input, fp16 PB weights, K not a multiple of 32) keeps
    /// its single fp16 dispatch: the fp16 controllers and the router are one dispatch there, not one per
    /// input slab.
    fn gemm_i8(&self, e: &Enc, cls: u32, segs: &[GSeg], t: usize) {
        let int8 = |s: &GSeg| s.in2 == 0 && s.k % 32 == 0
            && matches!(s.wtype, T_Q4_K | T_Q6_K | T_Q8_0 | T_IQ4_NL | T_IQ4_XS);
        if !segs.iter().all(int8) { return self.gemm_f16(e, cls, segs, t); }
        let mut i = 0;
        while i < segs.len() {
            let s0 = segs[i];
            let mut j = i + 1;
            while j < segs.len() && segs[j].in_off == s0.in_off && segs[j].k == s0.k && segs[j].in2 == 0
                && matches!(segs[j].wtype, T_Q4_K | T_Q6_K | T_Q8_0 | T_IQ4_NL | T_IQ4_XS) { j += 1; }
            self.gemm_i8_group(e, cls, &segs[i..j], t);
            i = j;
        }
    }

    fn gemm_i8_group(&self, e: &Enc, cls: u32, segs: &[GSeg], t: usize) {
        let k = segs[0].k as usize;
        let qbytes = self.chunk * k;
        let sbytes = self.chunk * (k / 32) * 4;
        self.ensure_xq(qbytes + sbytes);
        let xq = self.xq.borrow();
        let Some(xq) = xq.as_ref() else { return self.gemm_f16(e, cls, segs, t) };
        let qa = QuantArgs { src_off: segs[0].in_off, src_stride: k as u32, rows: t as u32, k: k as u32,
                             dst_off: 0, dst_stride: k as u32, s_off: 0, s_stride: (k / 32) as u32 };
        e.pso(&self.gpu.pso("k_quant8"));
        e.buf(&self.w, 0, 0);
        e.buf(&self.pb, 0, 1);
        e.buf(&self.act.borrow(), 0, 2);
        e.buf(xq, 0, 3);
        e.buf(xq, qbytes, 4);
        e.bytes(&qa, 5);
        e.dispatch(((t * (k / 32)).div_ceil(256), 1, 1), 256);
        e.barrier();
        let mut a = QxArgs { nseg: segs.len() as u32, t: t as u32, q_off: 0, s_off: 0, ..Default::default() };
        let mut tiles = 0u32;
        for (i, sg) in segs.iter().enumerate() {
            a.seg[i] = QxSeg { w_lo: sg.w_lo, w_hi: sg.w_hi, row_bytes: sg.row_bytes, wtype: sg.wtype, nrows: sg.nrows,
                               k: sg.k, tile_start: tiles, out_off: sg.out_off, ldo: sg.ldo, wsrc: sg.wsrc };
            tiles += sg.nrows.div_ceil(64);
        }
        e.pso(&self.gpu.pso("k_gemm_qx"));
        e.buf(&self.w, 0, 0);
        e.buf(&self.pb, 0, 1);
        e.buf(&self.act.borrow(), 0, 2);
        e.buf(xq, 0, 3);
        e.buf(xq, qbytes, 4);
        e.bytes(&a, 5);
        e.dispatch((tiles as usize, t.div_ceil(64), 1), 128);
        e.barrier();
        self.rebind_base(e);
    }

    /// Convert a dispatch's f32 GEMM input into the fp16 scratch (slot 3) and return its offset in halves,
    /// or None when the dispatch cannot be staged (several input slabs, a split input, K not a multiple of 64).
    fn stage_x(&self, e: &Enc, src_off: u32, k: u32, rows: u32, stride: u32, dst_half: u32) -> Option<u32> {
        if k % 64 != 0 || rows == 0 { return None; }
        self.ensure_gemm_scratch(self.xh_cap());
        let xg = self.xg.borrow();
        let xg = xg.as_ref()?;
        let fa = F2HArgs { src_off, dst_off: dst_half, k, rows, src_stride: stride, dst_stride: k };
        e.pso(&self.gpu.pso("k_f32_to_f16"));
        e.buf(&self.w, 0, 0);
        e.buf(&self.pb, 0, 1);
        e.buf(&self.act.borrow(), 0, 2);
        e.buf(xg, 0, 3);
        e.bytes(&fa, 5);
        e.dispatch((((k as usize) / 4).div_ceil(256).max(1), rows as usize, 1), 256);
        e.barrier();
        Some(dst_half + 1)          // 1-based, so a default-initialised pad means "not staged"
    }
    fn xh_cap(&self) -> usize { (self.chunk * E + self.chunk * TOPK * FF) * 2 }
    fn xh_dn_off(&self) -> u32 { (self.chunk * E) as u32 }

    fn gemm_f16(&self, e: &Enc, cls: u32, segs: &[GSeg], t: usize) {
        let mut a = GemmArgs { nseg: segs.len() as u32, t: t as u32, ..Default::default() };
        let mut tiles = 0u32;
        // rows per block: 64 for legacy FMA / tensor, 128 for the fdot2 consumer (k_gemm_p).
        let rowmul = if self.pf_legacy || self.tensor { 64 } else { 128 };
        for (i, sg) in segs.iter().enumerate() { a.seg[i] = *sg; a.seg[i].tile_start = tiles; tiles += sg.nrows.div_ceil(rowmul); }
        let k = if self.tensor { "k_gemm_t" } else if self.pf_legacy { "k_gemm" } else { "k_gemm_p" };
        let mut xh = None;
        if !(self.pf_legacy || self.tensor) {
            let one = segs.iter().all(|s| s.in_off == segs[0].in_off && s.k == segs[0].k && s.in2 == 0);
            if one { xh = self.stage_x(e, segs[0].in_off, segs[0].k, t as u32, segs[0].k, 0); }
        }
        a.pad[0] = xh.unwrap_or(0);
        self.go(e, cls, k, &a, (tiles as usize, t.div_ceil(32), 1), 128);
        if xh.is_some() { self.rebind_base(e); }
    }

    /// Pre-quantize `rows x k` f32 activations once into `self.xq` (int8 at slot 3, per-32 scales at slot 4)
    /// for int8 MoE GEMMs (`k_moe_gemm_q9`/`q10`, `k_moe_down_q`/`q10`), eliminating redundant per-block quantization.
    fn stage_xq(&self, e: &Enc, cls: u32, src_off: u32, rows: usize, k: usize) -> bool {
        if self.skip.get() & (1 << cls) != 0 || rows == 0 || k % 32 != 0 { return false; }
        let qbytes = (rows * k).div_ceil(64) * 64;
        let sbytes = rows * (k / 32) * 4;
        self.ensure_xq(qbytes + sbytes);
        let xq = self.xq.borrow();
        let Some(xq) = xq.as_ref() else { return false };
        let qa = QuantArgs {
            src_off, src_stride: k as u32, rows: rows as u32, k: k as u32,
            dst_off: 0, dst_stride: k as u32, s_off: 0, s_stride: (k / 32) as u32,
        };
        e.pso(&self.gpu.pso("k_quant8"));
        e.buf(&self.w, 0, 0);
        e.buf(&self.pb, 0, 1);
        e.buf(&self.act.borrow(), 0, 2);
        e.buf(xq, 0, 3);
        e.buf(xq, qbytes, 4);
        e.bytes(&qa, 5);
        e.dispatch(((rows * (k / 32)).div_ceil(256), 1, 1), 256);
        e.barrier();
        true
    }

    /// Hand the buffer slots the fp16 activation staging borrows back to their layer bindings: buffer
    /// bindings live on the command buffer and survive a dispatch, so a kernel that reads slot 3 (K/V) or
    /// slot 4 (conv state) after a GEMM would otherwise read the staging scratch, which is an illegal
    /// access on the first prefill.
    fn rebind_base(&self, e: &Enc) {
        if let Some(p) = self.persona.borrow().as_ref() { e.buf(&p.pb_live, 0, 1); } else { e.buf(&self.pb, 0, 1); }
        e.buf(&self.act.borrow(), 0, 2);
        e.buf(&self.kv_swa.borrow(), 0, 3);
        e.buf(&self.cs, 0, 4);
    }

    fn ensure_gemm_scratch(&self, xbytes: usize) {
        let mut xg = self.xg.borrow_mut();
        if xg.as_ref().map_or(true, |b| b.length() < xbytes) {
            if xg.is_some() { self.gpu.sync(); }
            *xg = Some(self.gpu.buffer(xbytes.max(1 << 20)));
        }
    }
    fn ensure_xq(&self, bytes: usize) {
        let mut xq = self.xq.borrow_mut();
        // Pre-allocate to max chunk MoE staging capacity on first use so an async prefill command
        // buffer never reallocates (and defensively sync before dropping any previous buffer).
        let max_need = ((self.chunk * TOPK * FF).div_ceil(64) * 64 + self.chunk * TOPK * (FF / 32) * 4)
            .max(bytes)
            .max(1 << 20);
        if xq.as_ref().map_or(true, |b| b.length() < bytes) {
            if xq.is_some() { self.gpu.sync(); }
            *xq = Some(self.gpu.buffer(max_need));
        }
    }
    /// batched loop controllers as GEMMs: g = D.[u^;m^] (split-input GEMM over the mix kernel's normalized copies),
    /// gain/forget pre-activations = G.g, F.g (K=64 GEMM), then a fused apply + RMSNorm per token
    /// jobs: (controller index c, loop weights, u_off, m_off, out_off, norm weight)
    /// fp16 path: the mix kernels already wrote [u^ | m^] as half into cath; `hout[i]` receives job i's output as half
    /// (`nof32[i]`: only as half)
    fn ctrl_b(&self, e: &Enc, lw: &LoopW, jobs: &[(usize, u32, u32, u32, u32)], t: usize, hout: &[(u32, bool)]) {
        let b = self.ba.get();
        let pb = |off: u32, rows: u32, k: u32, in_off: u32, in2: u32, out: u32| GSeg {
            w_lo: off, w_hi: 0, row_bytes: k * 2, wtype: T_F16, nrows: rows, k, in_off, out_off: out, ldo: rows, wsrc: 1, in2, ..Default::default() };
        if self.hgemm {
            let down: Vec<HSeg> = jobs.iter().map(|&(c, _, _, _, _)| {
                let mut s = Self::hseg_pb(lw.down[c], 64, (2 * E) as u32, b.cath[c], b.gh[c]);
                s.hout = 1;
                s
            }).collect();
            self.gemm_h(e, C_CTRLD, &down, t);
            // gain/forget GEMM with the apply fused into its epilogue: raw (un-normalized) outputs land in gain_o
            let mut ga = CtrlGfArgs { t: t as u32, njobs: jobs.len() as u32, ..Default::default() };
            for (i, &(c, u, m, _, _)) in jobs.iter().enumerate() {
                ga.job[i] = CtrlGfJob { gain_w: lw.gain[c], forget_w: lw.forget[c], gh_off: b.gh[c], u_off: u, m_off: m, raw_off: b.gain_o[c], pad: [0; 2] };
            }
            if t > 64 { self.go(e, C_CTRLA, "k_ctrl_gf", &ga, (t.div_ceil(128), jobs.len() * (E / 32), 1), 256); }
            else { self.go(e, C_CTRLA, "k_ctrl_gf4", &ga, (1, jobs.len() * (E / 32), 1), 128); }
        } else {
            let down: Vec<GSeg> = jobs.iter().map(|&(c, _, _, _, _)| pb(lw.down[c], 64, (2 * E) as u32, b.cat_u[c], b.cat_m[c], b.ctrlg[c])).collect();
            self.gemm(e, C_CTRLD, &down, t);
            let mut gf = Vec::new();
            for &(c, _, _, _, _) in jobs {
                gf.push(pb(lw.gain[c], E as u32, 64, b.ctrlg[c], 0, b.gain_o[c]));
                gf.push(pb(lw.forget[c], E as u32, 64, b.ctrlg[c], 0, b.forget_o[c]));
            }
            self.gemm(e, C_CTRLA, &gf, t);
        }
        let mut a = CtrlBArgs { n: jobs.len() as u32, ..Default::default() };
        for (i, &(c, u, m, out, nw)) in jobs.iter().enumerate() {
            let (h, nof) = hout.get(i).map(|&(h, n)| (h as i32, n as u32)).unwrap_or((-1, 0));
            a.job[i] = if self.hgemm { CtrlBJob { u_off: b.gain_o[c], m_off: u32::MAX, g_off: 0, f_off: 0, out_off: out, norm_w: nw, h_off: h, nof32: nof } }
                       else { CtrlBJob { u_off: u, m_off: m, g_off: b.gain_o[c], f_off: b.forget_o[c], out_off: out, norm_w: nw, h_off: h, nof32: nof } };
        }
        self.go(e, C_CTRLN, "k_ctrl_apply_b", &a, (t, jobs.len(), 1), 256);
    }

    /// f32 [rows][k] (row stride src_stride, optional row gather) -> half [rows][dst_stride] at dst
    #[allow(clippy::too_many_arguments)]
    fn tohalf(&self, e: &Enc, cls: u32, src: u32, src_stride: usize, dst: u32, dst_stride: usize, k: usize, rows: usize, perm: Option<u32>) {
        self.tohalf_x(e, cls, src, src_stride, dst, dst_stride, k, rows, perm, false)
    }
    /// `half_src`: the source is already half (row stride in halves): a plain (gathered) copy
    #[allow(clippy::too_many_arguments)]
    fn tohalf_x(&self, e: &Enc, cls: u32, src: u32, src_stride: usize, dst: u32, dst_stride: usize, k: usize, rows: usize, perm: Option<u32>, half_src: bool) {
        let a = ToHalfArgs { src_off: src, dst_off: dst, k: k as u32, rows: rows as u32, perm_off: perm.unwrap_or(0), gather: perm.is_some() as u32 | (half_src as u32) << 1,
                             src_stride: src_stride as u32, dst_stride: dst_stride as u32 };
        if self.skip.get() & (1 << cls) != 0 { return; }
        e.pso(&self.gpu.pso("k_tohalf")); e.bytes(&a, 5); e.dispatch((k.div_ceil(1024), rows, 1), 256);
    }
    /// fp16-activation tensor GEMM over segments (weight, wsrc, half input, output, ldo); barrier after
    fn gemm_h(&self, e: &Enc, cls: u32, segs: &[HSeg], t: usize) {
        let mut a = GemmHArgs { nseg: segs.len() as u32, t: t as u32, ..Default::default() };
        let mut tiles = 0u32;
        for (i, sg) in segs.iter().enumerate() { a.seg[i] = *sg; a.seg[i].tile_start = tiles; tiles += sg.nrows.div_ceil(64); }
        if t > 64 { self.go(e, cls, "k_gemm_sg8", &a, (t.div_ceil(128), tiles as usize, 1), 256); }
        else { self.go(e, cls, "k_gemm_sg4", &a, (1, tiles as usize, 1), 128); }
    }
    pub(crate) fn hseg(w: &QW, xh: u32, out: u32) -> HSeg {
        HSeg { w_lo: w.off as u32, w_hi: (w.off >> 32) as u32, row_bytes: w.row_bytes, wtype: w.ty, nrows: w.rows, k: w.k, xh_off: xh, out_off: out, ldo: w.rows, ..Default::default() }
    }
    pub(crate) fn hseg_pb(off: u32, rows: u32, k: u32, xh: u32, out: u32) -> HSeg {
        HSeg { w_lo: off, w_hi: 0, row_bytes: k * 2, wtype: T_F16, nrows: rows, k, xh_off: xh, out_off: out, ldo: rows, wsrc: 1, ..Default::default() }
    }

    fn gseg(w: &QW, in_off: u32, out_off: u32) -> GSeg {
        GSeg { w_lo: w.off as u32, w_hi: (w.off >> 32) as u32, row_bytes: w.row_bytes, wtype: w.ty, nrows: w.rows, k: w.k,
               in_off, out_off, ldo: w.rows, ..Default::default() }
    }

    /// Encode prefill of `t` tokens (toks[p0..p0+t]) as one batch. Optionally computes logits/argmax for the last token.
    pub fn encode_prefill(&self, cb: &CmdBuf, p0: usize, t: usize, logits: bool, argmax: bool) {
        self.encode_prefill_on(0, cb, p0, t, logits, argmax)
    }
    pub fn encode_prefill_on(&self, seq: usize, cb: &CmdBuf, p0: usize, t: usize, logits: bool, argmax: bool) {
        self.encode_prefill_ex(seq, cb, p0, t, logits, argmax, PrefillOpts::default())
    }
    /// Extended paged prefill supporting `PrefillOpts` (SWA bounded replay & SCR repair without
    /// overwriting exact full-attention K/V or reading unpopulated SWA keys below `swa_min_kpos`).
    pub fn encode_prefill_ex(&self, seq: usize, cb: &CmdBuf, p0: usize, t: usize, logits: bool, argmax: bool, opts: PrefillOpts) {
        assert!(t >= 1 && t <= self.chunk && p0 + t <= self.kv_capacity(), "K/V capacity: call reserve() first");
        assert!(t <= self.ba.get().cap, "batch arena: call ensure_batch() first");
        assert!(self.paged_mode || (!opts.skip_full_kv_write && !opts.skip_swa_kv_write && opts.swa_min_kpos == 0),
                "PrefillOpts (SWA bounded replay / SCR) requires INK_PAGED_KV=1");
        self.prepare_qualia_think_span(seq, p0, t);
        // paged prefill: the chunk's attention reads its whole window plus itself, so both must be in
        // the pool. When the free list runs low, drain the queued chunks and retire everything older
        // than this chunk's window; those pages are read by neither this chunk nor the completed ones.
        if self.paged_mode {
            let (need, free) = {
                let pg = self.paged.borrow();
                let p = pg.as_ref().expect("INK_PAGED_KV prefill without a page pool");
                (p.prefill_need_from(seq, 0, p0, t, opts.swa_min_kpos), p.free_pages(0))
            };
            if need > free {
                self.gpu.sync();
                let mut pg = self.paged.borrow_mut();
                let p = pg.as_mut().expect("INK_PAGED_KV prefill without a page pool");
                let (lo, _) = crate::paged::prefill_range_from(0, p0, t, opts.swa_min_kpos);
                p.retire_before(seq, 0, lo);
                assert!(p.prefill_need_from(seq, 0, p0, t, opts.swa_min_kpos) <= p.free_pages(0),
                    "sliding-window page pool too small for a {t}-token prefill chunk");
            }
        }
        let mut e = Enc::new(cb);
        self.bind(&e);
        // paged prefill: map this chunk's pages (+ COW if writing into a shared page) and put the
        // entries the prefill kernels read (parity 0) on the device
        if self.paged_mode {
            let (copies_full, copies_swa) = {
                let mut pg = self.paged.borrow_mut();
                let p = pg.as_mut().expect("INK_PAGED_KV prefill without a page pool");
                let cf = if opts.skip_full_kv_write {
                    Vec::new()
                } else {
                    p.prepare_prefill_cow(seq, 1, p0, t)
                };
                let cs = if opts.skip_swa_kv_write {
                    Vec::new()
                } else {
                    p.prepare_prefill_cow_from(seq, 0, p0, t, opts.swa_min_kpos)
                };
                p.seqs[seq].n_pos = p.seqs[seq].n_pos.max(p0 + t);
                p.seqs[seq].swa_min_kpos = opts.swa_min_kpos;
                (cf, cs)
            };
            for (src, dst) in copies_full { self.paged_page_copy(&e, 1, src, dst); }
            for (src, dst) in copies_swa { self.paged_page_copy(&e, 0, src, dst); }
            self.paged_write_dirty(&e, seq, 0);
            // --loop-cd's contrast tail runs the decode path at the chunk's last position, and a decode
            // step reads the table of parity `pos & 1`: both parities must be mapped before it runs
            if self.loop_cd.get() != 0.0 { self.paged_write_dirty(&e, seq, 1); }
        }
        // --loop-cd: the same contrast for the last position of the chunk, i.e. for the token a prefill
        // hands to the generation loop (the one a user looks at first)
        let alpha = self.loop_cd.get();
        let cd_pass = self.loop_cd_pass.get().min(N_PASS - 1);
        let cd = logits && alpha != 0.0;
        let mut snap: Option<Vec<usize>> = None;
        let b = self.ba.get();
        let ea = EmbedArgs { emb_lo: self.tok_embd.off as u32, emb_hi: (self.tok_embd.off >> 32) as u32, row_bytes: self.tok_embd.row_bytes,
                             norm_off: self.tok_norm, out0: b.vec(0), out1: b.vec(0),
                             tok_index: (self.tok_base(seq) + p0) as u32, ty: self.tok_embd.ty, eps: self.eps };
        self.go(&e, C_EMBED, "k_embed", &ea, (t, 1, 1), 256);
        self.apply_embd_overrides(&e, b.vec(0), &[(seq, p0, t, 0)]);
        // Last layer: nothing after the batch reads its outputs except the final token (logits) and the conv states (last 3
        // rows of the two branch outputs). It is a full-attention layer, so K/V still cover every token, but queries, attention,
        // output projection and FFN only run from row t-8: the conv/residual chain makes rows >= t-2 of the result exact.
        let tap_on = self.dspark_enabled();
        let mut trim = [0usize; N_PHYS];
        if self.hgemm && self.tail.get() && t > 16 && !tap_on { trim[N_PHYS - 1] = t - 8; }
        let mut va = VecAlloc { next: 1, n: B_NVEC };
        let mut blocks: Vec<usize> = Vec::new();
        let mut cur = 0usize;
        for ip in 0..LOOP_START {
            if tap_on && ip == 5 { self.dspark_copy_tap(cb, &self.act.borrow(), b.vec(cur), E as u32, t, 0); }
            cur = self.layer_b(&e, seq, p0, t, ip, ip, cur, &mut blocks, None, &mut va, &[], trim[ip], opts);
        }
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        let mut bank = (0usize, 0usize);
        for pass in 0..N_PASS {
            if pass > 0 { cur = prelude; blocks = prelude_blocks.clone(); }
            let msg = if pass > 0 { Some(bank) } else { None };
            let pinned: Vec<usize> = { let mut p = vec![prelude]; if pass > 0 { p.push(bank.0); p.push(bank.1); } p };
            for ip in LOOP_START..LOOP_END {
                if tap_on && pass == 1 && ip == 11 { self.dspark_copy_tap(cb, &self.act.borrow(), b.vec(cur), E as u32, t, 1); }
                if tap_on && pass == 2 && ip == 17 { self.dspark_copy_tap(cb, &self.act.borrow(), b.vec(cur), E as u32, t, 2); }
                cur = self.layer_b(&e, seq, p0, t, slot_of(pass, ip), ip, cur, &mut blocks, msg, &mut va, &pinned, 0, opts);
            }
            bank = (blocks[prelude_blocks.len() + 1], cur);
            // --loop-cd: gather this pass's last row out of the per-token vectors into decode vectors. The
            // contrast tail cannot run here: the tail slots' keys for the earlier tokens of the chunk only
            // exist once the real tail has run, so it runs at the end of the chunk on this snapshot.
            if cd && pass == cd_pass {
                let last = ((t - 1) * E) as u32;
                let mut va2 = VecAlloc { next: 1, n: N_VEC };
                let mut dv: Vec<usize> = Vec::new();
                for &v in blocks.iter().chain(std::iter::once(&cur)) {
                    let d = va2.alloc(&dv);
                    dv.push(d);
                    let a = RowCopyArgs { dst: Arena::vec(d), src: b.vec(v) + last, n: E as u32, pad: 0 };
                    self.go(&e, C_LOOPCD, "k_loopcd_row", &a, (E.div_ceil(1024), 1, 1), 1024);
                }
                snap = Some(dv);
            }
        }
        for ip in LOOP_END..N_PHYS { cur = self.layer_b(&e, seq, p0, t, ip, ip, cur, &mut blocks, None, &mut va, &[], trim[ip], opts); }
        if tap_on {
            let mut st_all: Vec<u32> = blocks.iter().map(|&v| b.vec(v)).collect();
            st_all.push(b.vec(cur));
            let j_all = self.mix_job_off(&st_all, self.output_res_query as i32, 1, &[b.inp[0]], &[self.output_norm as i32], E as u32);
            self.mix_t(&e, C_OMIX, &[j_all], t);
            self.dspark_copy_tap(cb, &self.act.borrow(), b.inp[0], E as u32, t, 3);
        }
        if let Some(dv) = snap {
            let mut cx = Cx { e, cb: None };
            self.prefill_contrast(&mut cx, seq, p0 + t - 1, &dv);
            e = cx.e;
            self.bind(&e);
        }
        if logits {
            let ar = self.ar;
            let last = ((t - 1) * E) as u32;
            let mut st: Vec<u32> = blocks.iter().map(|&v| b.vec(v) + last).collect();
            st.push(b.vec(cur) + last);
            let j = self.mix_job_off(&st, self.output_res_query as i32, 1, &[ar.fout], &[self.output_norm as i32], 0);
            self.mix(&e, C_OMIX, &[j]);
            if cd {
                self.mv_loopcd(&e, ar.fout, ar.fout2, ar.logits, alpha);
            } else {
                self.mv(&e, C_LMHEAD, &[Self::seg(&self.output, ar.fout, ar.logits)]);
            }
            if argmax {
                let nparts = 128u32;
                let am = ArgmaxArgs { logits_off: ar.logits, n: self.n_vocab as u32, part_off: ar.amax, nparts,
                                      out_index: (self.tok_base(seq) + p0 + t) as u32, pad: [0; 3] };
                self.go(&e, C_ARGMAX, "k_argmax1", &am, (nparts as usize, 1, 1), 1024);
                self.go(&e, C_ARGMAX, "k_argmax2", &am, (1, 1, 1), 32);
            }
        }
        e.end();
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_b(&self, e: &Enc, seq: usize, p0: usize, t: usize, slot: usize, ip: usize, cur: usize, blocks: &mut Vec<usize>,
               msg: Option<(usize, usize)>, va: &mut VecAlloc, pinned: &[usize], ts: usize, opts: PrefillOpts) -> usize {
        let l = &self.layers[ip];
        let b = self.ba.get();
        let vo = |i: usize| b.vec(i);
        let ctl = msg.map(|_| &self.loops[ip - LOOP_START]);
        let cs_slot = self.cs_off(seq, slot);
        let tt = t as u32;
        let es = E as u32;
        let hatt = self.hgemm;      // fp16 path: k_attn_h, half q / gate, router on the fp16 FFN input
        let (qgh, rth) = (hatt, hatt);
        // the query side (queries, attention, output projection, FFN) covers rows [ts, t); the key side always all rows
        assert!(ts == 0 || (ctl.is_none() && hatt));
        let n = t - ts;
        let nn_ = n as u32;
        let sh = |off: u32, dim: usize| off + (ts * dim) as u32;
        // ---- attention inputs
        let norms: [i32; 3] = if l.swa { [l.attn_norm; 3] } else { [l.q_inp_norm, l.k_inp_norm, l.v_inp_norm] };
        let mut st: Vec<u32> = blocks.iter().map(|&v| vo(v)).collect(); st.push(vo(cur));
        let nq = if l.attn_res_query >= 0 { l.n_attn_q } else { 1 };
        let xin: [u32; 3];
        if let Some(lw) = ctl {
            let (b0, b1) = msg.unwrap();
            let mut ja = self.mix_job_off(&st, l.attn_res_query, nq, &b.inp[..nq as usize], &[], es);
            let mut jm = self.mix_job_off(&[vo(b0), vo(b1)], lw.msg_query as i32, 4, &b.msg, &[], es);
            if self.hgemm {
                // normalized copies straight into the controllers' fp16 inputs [u^ | m^]
                if l.swa { ja.hcopy[0] = [b.cath[0] as i32, b.cath[1] as i32, b.cath[2] as i32]; }
                else { for j in 0..3 { ja.hcopy[j][0] = b.cath[j] as i32; } }
                for j in 0..4 { jm.hcopy[j][0] = (b.cath[j] + (E / 2) as u32) as i32; }
            } else {
                if l.swa { ja.ncopy[0] = [b.cat_u[0] as i32, b.cat_u[1] as i32, b.cat_u[2] as i32]; }
                else { for j in 0..3 { ja.ncopy[j][0] = b.cat_u[j] as i32; } }
                for j in 0..4 { jm.ncopy[j][0] = b.cat_m[j] as i32; }
            }
            self.mix_t(e, C_MIXA, &[ja, jm], t);
            let jobs: Vec<(usize, u32, u32, u32, u32)> = (0..3).map(|j| (j, if l.swa { b.inp[0] } else { b.inp[j] }, b.msg[j], b.cin[j], norms[j] as u32)).collect();
            let ho: Vec<(u32, bool)> = if self.hgemm { (0..3).map(|j| (b.xh[j], true)).collect() } else { vec![] };
            self.ctrl_b(e, lw, &jobs, t, &ho);
            xin = b.cin;
        } else {
            let nn: Vec<i32> = if l.swa { vec![l.attn_norm] } else { norms.to_vec() };
            let mut ja = self.mix_job_off(&st, l.attn_res_query, nq, &b.inp[..nq as usize], &nn, es);
            if self.hgemm { for q in 0..nq as usize { ja.hout[q] = b.xh[q] as i32; } ja.nof32 = 0xF; }
            self.mix_t(e, C_MIXA, &[ja], t);
            xin = if l.swa { [b.inp[0]; 3] } else { [b.inp[0], b.inp[1], b.inp[2]] };
        }
        // ---- projections (one batched GEMM over all segments)
        let mut segs = vec![Self::gseg(&l.wq, xin[0], b.q), Self::gseg(&l.wgate, xin[0], b.gate), Self::gseg(&l.wrel, xin[0], b.rel),
                            Self::gseg(&l.wsink, xin[0], b.sink), Self::gseg(&l.wk, xin[1], b.k), Self::gseg(&l.wv, xin[2], b.v)];
        if let (Some(kp), Some(vp)) = (&l.kconvp, &l.vconvp) { segs.push(Self::gseg(kp, xin[1], b.kdyn)); segs.push(Self::gseg(vp, xin[2], b.vdyn)); }
        if self.hgemm {
            // the fp16 inputs b.xh[..] were written by the mix / controller kernels: one shared input in an uncontrolled
            // sliding-window layer, separate q / k / v inputs otherwise
            let xi: [usize; 3] = if ctl.is_some() || !l.swa { [0, 1, 2] } else { [0, 0, 0] };
            let mut hq = vec![Self::hseg(&l.wq, b.xh[xi[0]], b.q), Self::hseg(&l.wgate, b.xh[xi[0]], b.gate), Self::hseg(&l.wrel, b.xh[xi[0]], b.rel),
                              Self::hseg(&l.wsink, b.xh[xi[0]], b.sink)];
            // q and the output gate are only read once more (K/V prep, attention epilogue): write them as half
            if hatt && qgh { hq[0].hout = 1; hq[1].hout = 1; }
            let mut hs = vec![Self::hseg(&l.wk, b.xh[xi[1]], b.k), Self::hseg(&l.wv, b.xh[xi[2]], b.v)];
            if let (Some(kp), Some(vp)) = (&l.kconvp, &l.vconvp) { hs.push(Self::hseg(kp, b.xh[xi[1]], b.kdyn)); hs.push(Self::hseg(vp, b.xh[xi[2]], b.vdyn)); }
            if ts == 0 { hq.extend_from_slice(&hs); self.gemm_h(e, C_QKV, &hq, t); }
            else {
                // query-side projections for the tail rows only (the two GEMMs are independent)
                for sg in hq.iter_mut() { sg.xh_off = sh(sg.xh_off, E / 2); sg.out_off = sh(sg.out_off, sg.nrows as usize / (1 + sg.hout as usize)); }
                self.gemm_h(e, C_QKV, &hs, t);
                self.gemm_h(e, C_QKV, &hq, n);
            }
            if let Some(p) = self.persona.borrow().as_ref() {
                if p.has_attn_lora() {
                    let (l0, l1) = (&p.ad0.layers[ip], &p.ad1.layers[ip]);
                    use crate::persona::LinSpec;
                    let qh = hatt && qgh;
                    if ts == 0 {
                        let specs = [
                            LinSpec { p0: l0.wq, p1: l1.wq, x_off: b.xh[xi[0]], y_off: b.q, in_half: true, out_half: qh },
                            LinSpec { p0: l0.wgate, p1: l1.wgate, x_off: b.xh[xi[0]], y_off: b.gate, in_half: true, out_half: qh },
                            LinSpec { p0: l0.wrel, p1: l1.wrel, x_off: b.xh[xi[0]], y_off: b.rel, in_half: true, out_half: false },
                            LinSpec { p0: l0.wsink, p1: l1.wsink, x_off: b.xh[xi[0]], y_off: b.sink, in_half: true, out_half: false },
                            LinSpec { p0: l0.wk, p1: l1.wk, x_off: b.xh[xi[1]], y_off: b.k, in_half: true, out_half: false },
                            LinSpec { p0: l0.wv, p1: l1.wv, x_off: b.xh[xi[2]], y_off: b.v, in_half: true, out_half: false },
                        ];
                        p.encode_lin(self, e, t, b.plora_tmp, &specs);
                    } else {
                        let kv_specs = [
                            LinSpec { p0: l0.wk, p1: l1.wk, x_off: b.xh[xi[1]], y_off: b.k, in_half: true, out_half: false },
                            LinSpec { p0: l0.wv, p1: l1.wv, x_off: b.xh[xi[2]], y_off: b.v, in_half: true, out_half: false },
                        ];
                        p.encode_lin(self, e, t, b.plora_tmp, &kv_specs);
                        let q_specs = [
                            LinSpec { p0: l0.wq, p1: l1.wq, x_off: sh(b.xh[xi[0]], E / 2), y_off: sh(b.q, if qh { NH * HD / 2 } else { NH * HD }), in_half: true, out_half: qh },
                            LinSpec { p0: l0.wgate, p1: l1.wgate, x_off: sh(b.xh[xi[0]], E / 2), y_off: sh(b.gate, if qh { NH * HD / 2 } else { NH * HD }), in_half: true, out_half: qh },
                            LinSpec { p0: l0.wrel, p1: l1.wrel, x_off: sh(b.xh[xi[0]], E / 2), y_off: sh(b.rel, NH * NREL), in_half: true, out_half: false },
                            LinSpec { p0: l0.wsink, p1: l1.wsink, x_off: sh(b.xh[xi[0]], E / 2), y_off: sh(b.sink, NH), in_half: true, out_half: false },
                        ];
                        p.encode_lin(self, e, n, b.plora_tmp, &q_specs);
                    }
                }
            }
        } else {
            self.gemm(e, C_QKV, &segs, t);
        }
        // ---- K/V conv + cache write, Q/R prep
        // Paged mode writes every layer's K/V rows through its page table (both kinds). The dense path
        // keeps the sliding-window scratch: window history in the arena, the chunk's own keys after it,
        // and the final window copied into the ring.
        let (kb, vb, kcap) = self.kv_slot(slot);
        let scap = (EXT + b.cap + 2 * KGUARD) as u32;
        let (pk, pv, cap, kpos0) = if self.paged_mode {
            (0, 0, 0, 0)
        } else if l.swa {
            (b.sk * (4 / self.kvb) as u32, b.sv * (4 / self.kvb) as u32, scap, p0 as i32 - (EXT + KGUARD) as i32)
        } else {
            (kb, vb, kcap, 0)
        };
        let kcopy = |n: usize, pos0: usize, to_ring: u32| {
            let a = KvCopyArgs { n: n as u32, pos0: pos0 as u32, ring_k: kb, ring_v: vb, cap: kcap, sk_off: b.sk, sv_off: b.sv, scap, kpos0, to_ring, pad: [0; 2] };
            e.buf(&self.kv_swa.borrow(), 0, 3);
            self.go(e, C_KVPREP, "k_kvcopy", &a, (n, NKV, 1), 32);
            e.buf(&self.act.borrow(), 0, 3);
        };
        if self.paged_mode {
            self.bind_paged(e, seq, l.swa, 0);
        } else if l.swa {
            if p0 > 0 { kcopy(p0.min(EXT), p0 - p0.min(EXT), 0); }
            e.buf(&self.act.borrow(), 0, 3);
        } else {
            self.bind_kv(e, false);
        }
        let ka = KvPrepArgs {
            t: tt, p0: p0 as u32, ring: 0, cap, k_base: pk, v_base: pv, cs_off: cs_slot, q_off: b.q,
            k_off: b.k, v_off: b.v, r_off: b.rel, kdyn_off: if l.swa { -1 } else { b.kdyn as i32 }, vdyn_off: if l.swa { -1 } else { b.vdyn as i32 },
            qp_off: b.qp, rp_off: b.rp, qhalf: hatt as u32 | ((hatt && qgh) as u32) << 1, kconv_w: l.k_conv, vconv_w: l.v_conv, qclip_w: l.q_clip, relclip_w: l.rel_clip,
            log_alpha: self.log_alpha, log_floor: self.log_floor, is_full: (!l.swa) as u32, kpos0,
        };
        if self.paged_mode {
            let (n_pages, slot_i) = self.paged_geometry(l.swa, slot);
            let wrap = {
                let pg = self.paged.borrow();
                let p = pg.as_ref().expect("paged prefill without a pool");
                if l.swa { p.seqs[seq].swa.wrap } else { p.seqs[seq].full.wrap }
            };
            let flags = if (!l.swa && opts.skip_full_kv_write) || (l.swa && opts.skip_swa_kv_write) { 1 } else { 0 };
            let pa = PagedPrepArgs { a: ka, n_pages, slot: slot_i, pt_wrap: wrap, flags };
            let kname = if !l.swa && self.kv4 { "k_kvprep_kv4_b" } else { "k_kvprep_paged_b" };
            self.go(e, C_KVPREP, kname, &pa, (t, NKV, 1), 128);
        } else {
            self.go(e, C_KVPREP, "k_kvprep_b", &ka, (t, NKV, 1), 128);
        }
        if let (false, Some((qc, ncap))) = (l.swa, self.qcap.borrow().as_ref()) {
            assert!(hatt && ts == 0 && p0 + t <= *ncap, "query capture needs the fp16 attention path, no tail trimming and room");
            let (fi, per) = (self.slot_kind[slot].1, ncap * (NH * HD / 2 + NH));
            e.buf(qc, 0, 3);
            let a = DevCopyArgs { src: b.qp, dst: (fi * per + p0 * (NH * HD / 2)) as u32, n: (t * NH * HD / 2) as u32, pad: 0 };
            self.go(e, C_KVPREP, "k_devcopy", &a, ((t * NH * HD / 2).div_ceil(1024), 1, 1), 1024);
            let a = DevCopyArgs { src: b.sink, dst: (fi * per + ncap * (NH * HD / 2) + p0 * NH) as u32, n: (t * NH) as u32, pad: 0 };
            self.go(e, C_KVPREP, "k_devcopy", &a, ((t * NH).div_ceil(1024), 1, 1), 1024);
            self.bind_kv(e, false);
        }
        if !self.paged_mode && l.swa { kcopy(t.min(EXT), p0 + t - t.min(EXT), 1); }
        let su = StateArgs { x_off: b.k, ldx: (NKV * HD) as u32, cs_off: cs_slot, nch: (NKV * HD) as u32, t: tt, pad: [0; 3] };
        self.go(e, C_KVPREP, "k_state_upd", &su, (NKV * HD / 256, 1, 1), 256);
        let su = StateArgs { x_off: b.v, ldx: (NKV * HD) as u32, cs_off: cs_slot + (NKV * HD * 3) as u32, nch: (NKV * HD) as u32, t: tt, pad: [0; 3] };
        self.go(e, C_KVPREP, "k_state_upd", &su, (NKV * HD / 256, 1, 1), 256);
        // ---- attention (causal, query-tiled)
        let aa = AttnBArgs { t: tt, p0: p0 as u32, ring: 0, cap, k_base: pk, v_base: pv,
                             window: if l.swa { EXT as u32 } else { 0 }, qp_off: b.qp, rp_off: b.rp, sink_off: b.sink, gate_off: b.gate,
                             out_off: b.attn_g, relbias_w: l.rel_bias, ghalf: 0, kpos0, pad: 0 };
        if self.paged_mode {
            let (n_pages, slot_i) = self.paged_geometry(l.swa, slot);
            let wrap = {
                let pg = self.paged.borrow();
                let p = pg.as_ref().expect("paged prefill without a pool");
                if l.swa { p.seqs[seq].swa.wrap } else { p.seqs[seq].full.wrap }
            };
            let min_kpos = if l.swa { opts.swa_min_kpos as u32 } else { 0 };
            let pa = PagedBAttnArgs { a: aa, n_pages, slot: slot_i, pt_wrap: wrap, min_kpos };
            // QT=16 is bit-exact to QT=8 whenever kstart_w==0 (all full-attention layers, and SWA while p0+t<=EXT).
            let use_qt16 = t > 16 && (!l.swa || p0 + t <= EXT);
            let (kname, aqt, atg) = if use_qt16 {
                (if !l.swa && self.kv4 { "k_attn_b_kv4_16" } else { "k_attn_b_paged16" }, 16usize, 256usize)
            } else {
                (if !l.swa && self.kv4 { "k_attn_b_kv4" } else { "k_attn_b_paged" }, 8usize, 128usize)
            };
            self.go(e, C_ATTN, kname, &pa, (t.div_ceil(aqt), NKV, 1), atg);
            e.unbind(8);
        }
        else if hatt {
            let ah = AttnBArgs { t: nn_, p0: (p0 + ts) as u32, qp_off: sh(b.qp, NH * HD / 2), rp_off: sh(b.rp, NH * NREL), sink_off: sh(b.sink, NH),
                                 gate_off: sh(b.gate, if qgh { NH * HD / 2 } else { NH * HD }), out_off: sh(b.agh, NH * HD / 2), ghalf: qgh as u32, ..aa };
            self.go(e, C_ATTN, "k_attn_h", &ah, (n.div_ceil(32), NH, 1), 256);
        }
        else if self.tensor { self.go(e, C_ATTN, "k_attn_bt", &aa, (t.div_ceil(32), NH, 1), 256); }
        else if t > 16 && (!l.swa || p0 + t <= EXT) { self.go(e, C_ATTN, "k_attn_b_16", &aa, (t.div_ceil(16), NKV, 1), 256); }
        else { self.go(e, C_ATTN, "k_attn_b", &aa, (t.div_ceil(8), NKV, 1), 128); }
        // ---- output projection + post-conv (+ residual)
        if self.hgemm {
            if !hatt { self.tohalf(e, C_WO, b.attn_g, NH * HD, b.agh, NH * HD, NH * HD, t, None); e.barrier(); }
            self.gemm_h(e, C_WO, &[Self::hseg(&l.wo, sh(b.agh, NH * HD / 2), sh(b.wo_y, E))], n);
            if let Some(p) = self.persona.borrow().as_ref() {
                if p.has_attn_lora() {
                    let (l0, l1) = (&p.ad0.layers[ip], &p.ad1.layers[ip]);
                    let sp = [crate::persona::LinSpec { p0: l0.wo, p1: l1.wo, x_off: sh(b.agh, NH * HD / 2), y_off: sh(b.wo_y, E), in_half: true, out_half: false }];
                    p.encode_lin(self, e, n, b.plora_tmp, &sp);
                }
            }
        } else {
            self.gemm(e, C_WO, &[Self::gseg(&l.wo, b.attn_g, b.wo_y)], t);
        }
        let block_start = ip % BLOCK == 0;
        let mut live: Vec<usize> = blocks.clone(); live.push(cur); live.extend_from_slice(pinned);
        let mid = va.alloc(&live);
        // (tail mode: the first 3 tail rows see the conv state instead of their real predecessors; they are never used)
        let cv = ConvBArgs { y_off: sh(b.wo_y, E), ldy: es, res_off: sh(vo(cur), E), out_off: sh(vo(mid), E), cs_off: cs_slot + (2 * NKV * HD * 3) as u32,
                             convw_off: l.attn_post_conv, has_res: (!block_start) as u32, pad: 0 };
        self.go(e, C_WOPOST, "k_postconv_b", &cv, (E / 256, n, 1), 256);
        let su = StateArgs { x_off: b.wo_y, ldx: es, cs_off: cs_slot + (2 * NKV * HD * 3) as u32, nch: es, t: tt, pad: [0; 3] };
        self.go(e, C_WOPOST, "k_state_upd", &su, (E / 256, 1, 1), 256);
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::PostAttn, sh(vo(mid), E), es, n, t - n);
        if block_start { blocks.push(cur); }
        // ---- FFN input
        let mut st: Vec<u32> = blocks.iter().map(|&v| sh(vo(v), E)).collect(); st.push(sh(vo(mid), E));
        let x = if let Some(lw) = ctl {
            let mut jf = self.mix_job_off(&st, l.ffn_res_query as i32, 1, &[b.fin], &[], es);
            if self.hgemm { jf.hcopy[0][0] = b.cath[3] as i32; } else { jf.ncopy[0][0] = b.cat_u[3] as i32; }
            self.mix_t(e, C_MIXF, &[jf], t);
            let ho: Vec<(u32, bool)> = if self.hgemm { vec![(b.fh, rth)] } else { vec![] };
            self.ctrl_b(e, lw, &[(3, b.fin, b.msg[3], b.finc, l.ffn_norm)], t, &ho);
            b.finc
        } else {
            let mut jf = self.mix_job_off(&st, l.ffn_res_query as i32, 1, &[sh(b.fin, E)], &[l.ffn_norm as i32], es);
            if self.hgemm { jf.hout[0] = sh(b.fh, E / 2) as i32; jf.nof32 = rth as u32; }
            self.mix_t(e, C_MIXF, &[jf], n);
            b.fin
        };
        // ---- router + top-k + expert grouping
        let rs = GSeg { w_lo: l.router, w_hi: 0, row_bytes: es * 2, wtype: T_F16, nrows: NEXP as u32, k: es, in_off: sh(x, E), out_off: b.rlog,
                        ldo: NEXP as u32, wsrc: 1, ..Default::default() };
        if rth { self.gemm_h(e, C_ROUTER, &[Self::hseg_pb(l.router, NEXP as u32, es, sh(b.fh, E / 2), b.rlog)], n); }
        else { self.gemm(e, C_ROUTER, &[rs], n); }
        let ta = TopkBArgs { logits_off: b.rlog, bias_off: l.exp_bias, sel_off: b.sel, t: nn_, wscale: self.wscale, pad: [0; 3] };
        self.go(e, C_TOPK, "k_topk_b", &ta, (n, 1, 1), 32);
        let tile = 32usize;
        // gate+up / down: int8 consumer only for dq8_block-supported weight types (IQ4_XS/IQ4_NL/Q8_0);
        // Q4_K/Q5_0 models cleanly use the fp16 fdot2 consumers (k_moe_gemm_p / k_moe_down_p).
        let q8_gu = matches!(l.gu.ty, T_IQ4_XS | T_IQ4_NL | T_Q8_0);
        let q8_dn = matches!(l.dn.ty, T_IQ4_XS | T_IQ4_NL | T_Q8_0);
        let mg = if self.tensor { "k_moe_gemm_t" } else if self.pf_legacy { "k_moe_gemm" }
                 else if self.pf_f16 || !q8_gu { "k_moe_gemm_p" } else { gu_kernel(t) };
        let use_dn_q10 = !(self.tensor || self.pf_legacy || self.pf_f16) && q8_dn && mg == "k_moe_gemm_q10";
        if self.hgemm {
            let ra = Route3Args { sel_off: b.sel, t: nn_, perm_off: b.perm, inv_off: b.inv, aw_off: b.aw, ind_off: b.ind, gu_y: (FF / 32) as u32,
                                  dn_y: (E / 64) as u32, tiles_off: b.tl, pad: [0; 2] };
            self.go(e, C_TOPK, "k_moe_route3", &ra, (1, 1, 1), 1024);
        } else if use_dn_q10 {
            // Both gate+up (k_moe_gemm_q10) and down (k_moe_down_q10) consume 64-wide tiles: one route pass!
            let ra = RouteArgs { sel_off: b.sel, t: tt, perm_off: b.perm, inv_off: b.inv, tiles_off: b.tiles_gu, ntiles_off: b.ntiles_gu, tile: 64, pad: 0 };
            self.go(e, C_ROUTER, "k_moe_route", &ra, (1, 1, 1), 1024);
        } else {
            let ra = RouteArgs { sel_off: b.sel, t: tt, perm_off: b.perm, inv_off: b.inv, tiles_off: b.tiles, ntiles_off: b.ntiles, tile: tile as u32, pad: 0 };
            self.go(e, C_ROUTER, "k_moe_route", &ra, (1, 1, 1), 1024);
            if mg == "k_moe_gemm_q10" {
                let ra = RouteArgs { tiles_off: b.tiles_gu, ntiles_off: b.ntiles_gu, tile: 64, ..ra };
                self.go(e, C_ROUTER, "k_moe_route", &ra, (1, 1, 1), 1024);
            }
        }
        let max_tiles = (t * TOPK).div_ceil(tile) + NEXP;
        let (gtiles, gntiles) = if mg == "k_moe_gemm_q10" { (b.tiles_gu, b.ntiles_gu) } else { (b.tiles, b.ntiles) };
        let gu = MoeGemmArgs {
            w_lo: l.gu.off as u32, w_hi: (l.gu.off >> 32) as u32, expert_bytes: l.gu.expert_bytes as u32, row_bytes: l.gu.row_bytes,
            wtype: l.gu.ty, nrows: (2 * FF) as u32, k: es, x_off: x, gather: 1, perm_off: b.perm, tiles_off: gtiles, ntiles_off: gntiles,
            out_off: b.act, ldo: FF as u32, situ: 1, pad: 0, beta: self.situ_beta, lbeta: self.situ_lbeta, pad2: [0.0; 2],
        };
        let mg_dn = if self.tensor { "k_moe_gemm_t" } else if self.pf_legacy { "k_moe_gemm" }
                    else if self.pf_f16 { "k_moe_gemm_p" } else if !q8_dn { "k_moe_down_p" }
                    else if use_dn_q10 { "k_moe_down_q10" } else { "k_moe_down_q" };
        // rows per block again: 32 gate rows (legacy) or 64 (fdot2) for gate+up, 64 / 128 / 256 for down
        let (gux, dnx, dtg) = if self.pf_legacy || self.tensor { (FF / 32, E / 64, 128) }
                              else if self.pf_f16 { (FF / 64, E / 128, 128) }
                              else if use_dn_q10 { (FF / 64, E / 128, 256) }
                              else { (FF / 64, E / 256, 256) };
        if self.hgemm {
            // gather the FFN input rows of every (token, expert) assignment into contiguous half rows
            // gather the FFN input rows of every (token, expert) assignment into contiguous half rows
            self.tohalf_x(e, C_GATHER, sh(b.fh, E / 2), E, b.xgh, E, E, n * TOPK, Some(b.perm), true);
            e.barrier();
            let moe_lora = self.persona.borrow().as_ref().is_some_and(|p| p.has_moe_lora());
            // tiles in four widths, sized on the GPU by the routing kernel (indirect dispatch); classes run concurrently
            if self.skip.get() & (1 << C_GU) == 0 {
                if moe_lora {
                    let p_ref = self.persona.borrow();
                    let p = p_ref.as_ref().unwrap();
                    p.encode_moe_a13_pf(self, e, ip, n, sh(b.fh, E / 2), b.sel, b.inv, b.plora_tmp);
                    let lora_names = ["k_moe_sg8_lora", "k_moe_sg4_lora"];
                    for (c, (_, _, tg)) in MOE_CLS.iter().enumerate() {
                        let g = MoeGemmHArgs {
                            w_lo: l.gu.off as u32, w_hi: (l.gu.off >> 32) as u32, expert_bytes: l.gu.expert_bytes as u32, row_bytes: l.gu.row_bytes,
                            wtype: l.gu.ty, nrows: (2 * FF) as u32, k: es, xh_off: b.xgh, tiles_off: b.tl[c], ntiles_off: b.ind + (c * 4) as u32,
                            out_off: b.acth, ldo: FF as u32, situ: 1, aw_off: b.aw, beta: self.situ_beta, lbeta: self.situ_lbeta,
                        };
                        p.encode_moe_gu_pf_lora(self, e, ip, &g, lora_names[c], (b.ind as usize + c * 4) * 4, *tg, b.plora_tmp);
                    }
                    e.barrier();
                } else {
                    for (c, (name, _, tg)) in MOE_CLS.iter().enumerate() {
                        let g = MoeGemmHArgs {
                            w_lo: l.gu.off as u32, w_hi: (l.gu.off >> 32) as u32, expert_bytes: l.gu.expert_bytes as u32, row_bytes: l.gu.row_bytes,
                            wtype: l.gu.ty, nrows: (2 * FF) as u32, k: es, xh_off: b.xgh, tiles_off: b.tl[c], ntiles_off: b.ind + (c * 4) as u32,
                            out_off: b.acth, ldo: FF as u32, situ: 1, aw_off: b.aw, beta: self.situ_beta, lbeta: self.situ_lbeta,
                        };
                        e.pso(&self.gpu.pso(name)); e.bytes(&g, 5);
                        e.dispatch_indirect(&self.act.borrow(), (b.ind as usize + c * 4) * 4, *tg);
                    }
                    e.barrier();
                }
            }
            if self.skip.get() & (1 << C_DOWN) == 0 {
                for (c, (name, _, tg)) in MOE_CLS.iter().enumerate() {
                    let d = MoeGemmHArgs {
                        w_lo: l.dn.off as u32, w_hi: (l.dn.off >> 32) as u32, expert_bytes: l.dn.expert_bytes as u32, row_bytes: l.dn.row_bytes,
                        wtype: l.dn.ty, nrows: es, k: FF as u32, xh_off: b.acth, tiles_off: b.tl[c], ntiles_off: b.ind + (c * 4) as u32,
                        out_off: b.yd, ldo: es, situ: 0, aw_off: 0, beta: 0.0, lbeta: 0.0,
                    };
                    e.pso(&self.gpu.pso(name)); e.bytes(&d, 5);
                    e.dispatch_indirect(&self.act.borrow(), (b.ind as usize + 4 * NTC + c * 4) * 4, *tg);
                }
                e.barrier();
            }

        } else {
        let stage_moe = !(self.pf_legacy || self.tensor);
        let mut gu = gu;
        let gu_xq = stage_moe && matches!(mg, "k_moe_gemm_q9" | "k_moe_gemm_q10")
            && self.stage_xq(e, C_GU, gu.x_off, t, E);
        let gu_xh = stage_moe && mg == "k_moe_gemm_p";
        gu.pad = if gu_xh { self.stage_x(e, gu.x_off, es, nn_, es, 0).unwrap_or(0) }
                 else if gu_xq { 1 } else { 0 };
        let (gx, gy, gtg) = if self.pf_legacy || self.tensor { (gux, max_tiles, 128) } else { gu_geom(mg, t) };
        self.go(e, C_GU, mg, &gu, (gx, gy, 1), gtg);
        if gu_xq || (gu_xh && gu.pad != 0) { self.rebind_base(e); }
        let (dtiles, dntiles, dny) = if use_dn_q10 { (b.tiles_gu, b.ntiles_gu, gu_tiles("k_moe_gemm_q10", t)) }
                                     else { (b.tiles, b.ntiles, max_tiles) };
        let mut dn = MoeGemmArgs {
            w_lo: l.dn.off as u32, w_hi: (l.dn.off >> 32) as u32, expert_bytes: l.dn.expert_bytes as u32, row_bytes: l.dn.row_bytes,
            wtype: l.dn.ty, nrows: es, k: FF as u32, x_off: b.act, gather: 0, perm_off: b.perm, tiles_off: dtiles, ntiles_off: dntiles,
            out_off: b.yd, ldo: es, situ: 0, pad: 0, beta: 0.0, lbeta: 0.0, pad2: [0.0; 2],
        };
        let dn_xq = stage_moe && matches!(mg_dn, "k_moe_down_q" | "k_moe_down_q10")
            && self.stage_xq(e, C_DOWN, b.act, t * TOPK, FF);
        let stage_dn = stage_moe && matches!(mg_dn, "k_moe_gemm_p" | "k_moe_down_p");
        if stage_dn { dn.pad = self.stage_x(e, b.act, FF as u32, nn_ * TOPK as u32, FF as u32, self.xh_dn_off()).unwrap_or(0); }
        else if dn_xq { dn.pad = 1; }
        self.go(e, C_DOWN, mg_dn, &dn, (dnx, dny, 1), dtg);
        if (stage_dn && dn.pad != 0) || dn_xq { self.rebind_base(e); }
        }
        let ca = MoeCombArgs { yd_off: b.yd, inv_off: b.inv, sel_off: b.sel, out_off: sh(b.ffn_y, E) };
        if self.hgemm {
            self.go(e, C_COMB2, "k_moe_comb_h", &ca, (n, E.div_ceil(1024), 1), 256);
            if let Some(p) = self.persona.borrow().as_ref() {
                if p.has_moe_lora() {
                    p.encode_moe_w2_pf(self, e, ip, n, b.acth, b.sel, b.inv, b.plora_tmp, sh(b.ffn_y, E));
                }
            }
        }
        else { self.go(e, C_DOWN, "k_moe_comb_b", &ca, (E / 256, t, 1), 256); }
        let mut live: Vec<usize> = blocks.clone(); live.push(mid); live.extend_from_slice(pinned);
        let out = va.alloc(&live);
        let cv = ConvBArgs { y_off: sh(b.ffn_y, E), ldy: es, res_off: sh(vo(mid), E), out_off: sh(vo(out), E), cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32,
                             convw_off: l.ffn_post_conv, has_res: 1, pad: 0 };
        self.go(e, C_FFNPOST, "k_postconv_b", &cv, (E / 256, n, 1), 256);
        let su = StateArgs { x_off: b.ffn_y, ldx: es, cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32, nch: es, t: tt, pad: [0; 3] };
        self.go(e, C_FFNPOST, "k_state_upd", &su, (E / 256, 1, 1), 256);
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::PostFfn, sh(vo(out), E), es, n, t - n);
        out
    }

    // ======================================================================== packed multi-sequence prefill (phase 3c)

    fn ensure_packed_meta(&self, n_u32: usize) {
        let bytes = (n_u32 * 4).max(4096);
        let mut m = self.packed_meta.borrow_mut();
        if m.as_ref().map_or(true, |b| b.length() < bytes) {
            *m = Some(self.gpu.buffer(bytes));
        }
    }

    /// Packed multi-sequence paged prefill: runs one chunk of up to `self.chunk` total tokens across
    /// one or more independent sequences in a single forward pass (shared dense & MoE GEMMs,
    /// `k_packed_kvprep_b`, `k_packed_postconv_b`, `k_packed_state_upd`, `k_attn_b_packed`).
    /// Bit-exact against running `encode_prefill_on` per segment, for both fp16 and `--kv8`, and
    /// compatible with `--loop-cd`.
    pub fn prefill_packed(&self, segs: &[PackedSeg]) -> CmdBuf {
        let cb = self.gpu.cmd();
        self.encode_prefill_packed(&cb, segs);
        cb.commit();
        cb
    }

    /// Like `prefill_packed`, synchronous, returning the raw logits vector for each segment that
    /// asked for `want_logits` (tests / verification).
    pub fn prefill_packed_with_logits(&self, segs: &[PackedSeg]) -> Vec<Option<Vec<f32>>> {
        let mut out = vec![None; segs.len()];
        let want_count = segs.iter().filter(|s| s.want_logits).count();
        if want_count <= 1 {
            self.prefill_packed(segs).waitUntilCompleted();
            for (i, s) in segs.iter().enumerate() {
                if s.want_logits { out[i] = Some(self.logits().to_vec()); }
            }
            return out;
        }
        // Multiple segments wanting logits: capture each into a BatchDec slice during the pass.
        self.batch_arena(want_count.min(MVB_NT).max(want_count));
        let cb = self.gpu.cmd();
        self.encode_prefill_packed_inner(&cb, segs, true);
        cb.commit();
        cb.waitUntilCompleted();
        let mut wi = 0usize;
        for (i, s) in segs.iter().enumerate() {
            if s.want_logits {
                out[i] = Some(self.batch_logits(wi));
                wi += 1;
            }
        }
        out
    }

    pub fn encode_prefill_packed(&self, cb: &CmdBuf, segs: &[PackedSeg]) {
        self.encode_prefill_packed_inner(cb, segs, false);
    }

    fn encode_prefill_packed_inner(&self, cb: &CmdBuf, segs: &[PackedSeg], capture_multi_logits: bool) {
        assert!(self.paged_mode, "packed prefill requires paged KV");
        assert!(!self.hgemm, "packed ROCm prefill runs on the scalar/int8 path");
        assert!(!segs.is_empty(), "packed prefill needs at least one segment");
        let total_t: usize = segs.iter().map(|s| s.len).sum();
        assert!(total_t >= 1 && total_t <= self.chunk, "packed prefill total {total_t} exceeds chunk {}", self.chunk);
        self.prepare_qualia_think_packed(segs);
        assert!(total_t <= self.ba.get().cap, "batch arena: call ensure_batch() first");
        for (i, s) in segs.iter().enumerate() {
            assert!(s.len >= 1, "empty packed prefill segment");
            assert!(s.seq < self.streams, "stream {} of {}", s.seq, self.streams);
            assert!(s.p0 + s.len <= self.max_ctx, "stream {} exceeds max_ctx {}", s.seq, self.max_ctx);
            for other in &segs[..i] {
                assert_ne!(s.seq, other.seq, "duplicate stream {} in packed prefill", s.seq);
            }
        }

        // Check SWA page headroom for all segments together; if tight, sync and retire stale SWA
        // pages older than each segment's read window before mapping.
        {
            let (need, free) = {
                let pg = self.paged.borrow();
                let p = pg.as_ref().expect("packed prefill without a page pool");
                let n: usize = segs.iter().map(|s| p.prefill_need_from(s.seq, 0, s.p0, s.len, s.swa_min_kpos)).sum();
                (n, p.free_pages(0))
            };
            if need > free {
                self.gpu.sync();
                let mut pg = self.paged.borrow_mut();
                let p = pg.as_mut().expect("packed prefill without a page pool");
                for s in segs {
                    let (mut lo, _) = crate::paged::prefill_range(0, s.p0, s.len);
                    if s.swa_min_kpos > 0 { lo = lo.max(s.swa_min_kpos / crate::paged::KV_BLK); }
                    p.retire_before(s.seq, 0, lo);
                }
                let need2: usize = segs.iter().map(|s| p.prefill_need_from(s.seq, 0, s.p0, s.len, s.swa_min_kpos)).sum();
                assert!(need2 <= p.free_pages(0),
                    "sliding-window page pool too small for packed prefill ({need2} pages needed, {} free)", p.free_pages(0));
            }
        }

        // Build flat uint32 metadata for the packed kernels.
        let mut seg_t0: Vec<usize> = Vec::with_capacity(segs.len());
        let mut meta: Vec<u32> = Vec::new();
        let tok_seg_off = meta.len() as u32;
        let mut cur_t = 0usize;
        for (si, s) in segs.iter().enumerate() {
            seg_t0.push(cur_t);
            for _ in 0..s.len { meta.push(si as u32); }
            cur_t += s.len;
        }
        let seg_seq_off = meta.len() as u32;
        for s in segs { meta.push(s.seq as u32); }
        let seg_t0_off = meta.len() as u32;
        for &t0 in &seg_t0 { meta.push(t0 as u32); }
        let seg_len_off = meta.len() as u32;
        for s in segs { meta.push(s.len as u32); }
        let seg_p0_off = meta.len() as u32;
        for s in segs { meta.push(s.p0 as u32); }
        let any_klo = segs.iter().any(|s| s.swa_min_kpos > 0);
        let any_swa_wrap = segs.iter().any(|s| s.p0 + s.len > EXT);
        let build_qtiles = |meta: &mut Vec<u32>, aqt: usize| -> (u32, u32, usize) {
            let off = meta.len() as u32;
            let mut n = 0usize;
            let mut klo: Vec<u32> = Vec::new();
            for (si, s) in segs.iter().enumerate() {
                let mut q = 0usize;
                while q < s.len {
                    let nq = aqt.min(s.len - q);
                    meta.push(s.seq as u32);
                    meta.push((seg_t0[si] + q) as u32);
                    meta.push((s.p0 + q) as u32);
                    meta.push(nq as u32);
                    if any_klo { klo.push(s.swa_min_kpos as u32); }
                    n += 1;
                    q += aqt;
                }
            }
            let klo_off = if any_klo {
                let ko = meta.len() as u32;
                meta.extend_from_slice(&klo);
                ko
            } else { 0u32 };
            (off, klo_off, n)
        };
        let (qtiles_off, qtile_klo_off, n_qtiles) = build_qtiles(&mut meta, if total_t > 16 { 16 } else { 8 });
        let (qtiles8_off, qtile8_klo_off, n_qtiles8) = if total_t > 16 && any_swa_wrap {
            build_qtiles(&mut meta, 8)
        } else {
            (qtiles_off, qtile_klo_off, n_qtiles)
        };
        self.ensure_packed_meta(meta.len());
        {
            let m = self.packed_meta.borrow();
            m.as_ref().unwrap().write_range(0, &meta);
        }

        let mut e = Enc::new(cb);
        self.bind(&e);
        // Map pages (+ COW if needed) and flush parity 0 (and parity 1 when --loop-cd is on).
        let alpha = self.loop_cd.get();
        let cd_pass = self.loop_cd_pass.get().min(N_PASS - 1);
        for s in segs {
            let (cf, cs) = {
                let mut pg = self.paged.borrow_mut();
                let p = pg.as_mut().expect("packed prefill without a page pool");
                let cf = p.prepare_prefill_cow(s.seq, 1, s.p0, s.len);
                let cs = p.prepare_prefill_cow_from(s.seq, 0, s.p0, s.len, s.swa_min_kpos);
                p.seqs[s.seq].n_pos = s.p0 + s.len;
                p.seqs[s.seq].swa_min_kpos = s.swa_min_kpos;
                (cf, cs)
            };
            for (src, dst) in cf { self.paged_page_copy(&e, 1, src, dst); }
            for (src, dst) in cs { self.paged_page_copy(&e, 0, src, dst); }
            self.paged_write_dirty(&e, s.seq, 0);
            if alpha != 0.0 { self.paged_write_dirty(&e, s.seq, 1); }
        }

        // Embed each segment straight into its packed slice of b.vec(0).
        let b = self.ba.get();
        let mut ovr_spans: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(segs.len());
        for (si, s) in segs.iter().enumerate() {
            let out = b.vec(0) + (seg_t0[si] * E) as u32;
            let ea = EmbedArgs {
                emb_lo: self.tok_embd.off as u32, emb_hi: (self.tok_embd.off >> 32) as u32,
                row_bytes: self.tok_embd.row_bytes, norm_off: self.tok_norm, out0: out, out1: out,
                tok_index: (self.tok_base(s.seq) + s.p0) as u32, ty: self.tok_embd.ty, eps: self.eps,
            };
            self.go(&e, C_EMBED, "k_embed", &ea, (s.len, 1, 1), 256);
            ovr_spans.push((s.seq, s.p0, s.len, seg_t0[si]));
        }
        self.apply_embd_overrides(&e, b.vec(0), &ovr_spans);

        let any_logits = segs.iter().any(|s| s.want_logits);
        let cd = any_logits && alpha != 0.0;
        let mut cd_snaps: Vec<(usize, usize, u32)> = Vec::new(); // (seg_idx, n_vecs, sk_off)
        let mut va = VecAlloc { next: 1, n: B_NVEC };
        let mut blocks: Vec<usize> = Vec::new();
        let mut cur = 0usize;
        let meta_offs = (tok_seg_off, seg_seq_off, seg_t0_off, seg_len_off, seg_p0_off, qtiles_off, qtile_klo_off, n_qtiles, qtiles8_off, qtile8_klo_off, n_qtiles8, any_swa_wrap, segs.len());

        let tap_on = self.dspark_enabled() && segs.len() == 1;
        for ip in 0..LOOP_START {
            if tap_on && ip == 5 { self.dspark_copy_tap(cb, &self.act.borrow(), b.vec(cur), E as u32, total_t, 0); }
            cur = self.layer_b_packed(&e, total_t, meta_offs, ip, ip, cur, &mut blocks, None, &mut va, &[]);
        }
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        let mut bank = (0usize, 0usize);
        for pass in 0..N_PASS {
            if pass > 0 { cur = prelude; blocks = prelude_blocks.clone(); }
            let msg = if pass > 0 { Some(bank) } else { None };
            let pinned: Vec<usize> = { let mut p = vec![prelude]; if pass > 0 { p.push(bank.0); p.push(bank.1); } p };
            for ip in LOOP_START..LOOP_END {
                if tap_on && pass == 1 && ip == 11 { self.dspark_copy_tap(cb, &self.act.borrow(), b.vec(cur), E as u32, total_t, 1); }
                if tap_on && pass == 2 && ip == 17 { self.dspark_copy_tap(cb, &self.act.borrow(), b.vec(cur), E as u32, total_t, 2); }
                cur = self.layer_b_packed(&e, total_t, meta_offs, slot_of(pass, ip), ip, cur, &mut blocks, msg, &mut va, &pinned);
            }
            bank = (blocks[prelude_blocks.len() + 1], cur);
            if cd && pass == cd_pass {
                // Save each want_logits segment's last-token (blocks..., cur) into unused b.sk.
                let nvec = blocks.len() + 1;
                let mut sk_off = b.sk;
                for (si, s) in segs.iter().enumerate() {
                    if !s.want_logits { continue; }
                    let last = ((seg_t0[si] + s.len - 1) * E) as u32;
                    let base = sk_off;
                    for &v in blocks.iter().chain(std::iter::once(&cur)) {
                        assert!(sk_off + E as u32 <= b.sv,
                            "packed --loop-cd snapshot overflowed b.sk ({} > {})", sk_off + E as u32, b.sv);
                        let a = RowCopyArgs { dst: sk_off, src: b.vec(v) + last, n: E as u32, pad: 0 };
                        self.go(&e, C_LOOPCD, "k_loopcd_row", &a, (E.div_ceil(1024), 1, 1), 1024);
                        sk_off += E as u32;
                    }
                    cd_snaps.push((si, nvec, base));
                }
            }
        }
        for ip in LOOP_END..N_PHYS {
            cur = self.layer_b_packed(&e, total_t, meta_offs, ip, ip, cur, &mut blocks, None, &mut va, &[]);
        }
        if tap_on {
            let mut st_all: Vec<u32> = blocks.iter().map(|&v| b.vec(v)).collect();
            st_all.push(b.vec(cur));
            let j_all = self.mix_job_off(&st_all, self.output_res_query as i32, 1, &[b.inp[0]], &[self.output_norm as i32], E as u32);
            self.mix_t(&e, C_OMIX, &[j_all], total_t);
            self.dspark_copy_tap(cb, &self.act.borrow(), b.inp[0], E as u32, total_t, 3);
        }

        // Compute logits + GPU argmax/sampling for each segment that finished its prompt.
        let mut wi = 0usize;
        for (si, s) in segs.iter().enumerate() {
            if !s.want_logits { continue; }
            if cd {
                if let Some(&(_, nvec, base)) = cd_snaps.iter().find(|x| x.0 == si) {
                    let mut va2 = VecAlloc { next: 1, n: N_VEC };
                    let mut dv = Vec::with_capacity(nvec);
                    for k in 0..nvec {
                        let d = va2.alloc(&dv);
                        dv.push(d);
                        let a = RowCopyArgs { dst: Arena::vec(d), src: base + (k * E) as u32, n: E as u32, pad: 0 };
                        self.go(&e, C_LOOPCD, "k_loopcd_row", &a, (E.div_ceil(1024), 1, 1), 1024);
                    }
                    let mut cx = Cx { e, cb: None };
                    self.prefill_contrast(&mut cx, s.seq, s.p0 + s.len - 1, &dv);
                    e = cx.e;
                    self.bind(&e);
                }
            }
            let ar = self.ar;
            let last = ((seg_t0[si] + s.len - 1) * E) as u32;
            let mut st: Vec<u32> = blocks.iter().map(|&v| b.vec(v) + last).collect();
            st.push(b.vec(cur) + last);
            let j = self.mix_job_off(&st, self.output_res_query as i32, 1, &[ar.fout], &[self.output_norm as i32], 0);
            self.mix(&e, C_OMIX, &[j]);
            if cd {
                self.mv_loopcd(&e, ar.fout, ar.fout2, ar.logits, alpha);
            } else {
                self.mv(&e, C_LMHEAD, &[Self::seg(&self.output, ar.fout, ar.logits)]);
            }
            if capture_multi_logits {
                let bd = self.batched.borrow();
                let d = bd.as_ref().unwrap();
                e.buf(&d.buf, 0, 3);
                let a = DevCopyArgs { src: ar.logits, dst: (wi * d.stride + ar.logits as usize) as u32, n: self.n_vocab as u32, pad: 0 };
                self.go(&e, C_OMIX, "k_devcopy", &a, (self.n_vocab.div_ceil(1024), 1, 1), 1024);
                e.buf(&self.kv_swa.borrow(), 0, 3);
            }
            let item = [(s.seq, s.p0 + s.len - 1)];
            let samp = [s.sample];
            self.encode_batch_sample(&e, &item, &samp, 0, ar.logits, ar.amax, None);
            wi += 1;
        }
        e.end();
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_b_packed(
        &self,
        e: &Enc,
        t: usize,
        meta_offs: (u32, u32, u32, u32, u32, u32, u32, usize, u32, u32, usize, bool, usize),
        slot: usize,
        ip: usize,
        cur: usize,
        blocks: &mut Vec<usize>,
        msg: Option<(usize, usize)>,
        va: &mut VecAlloc,
        pinned: &[usize],
    ) -> usize {
        let (tok_seg_off, seg_seq_off, seg_t0_off, seg_len_off, seg_p0_off, qtiles_off, qtile_klo_off, n_qtiles, qtiles8_off, qtile8_klo_off, n_qtiles8, any_swa_wrap, n_segs) = meta_offs;
        let l = &self.layers[ip];
        let b = self.ba.get();
        let vo = |i: usize| b.vec(i);
        let ctl = msg.map(|_| &self.loops[ip - LOOP_START]);
        let cs_slot = (slot * NCH * 3) as u32;
        let tt = t as u32;
        let es = E as u32;

        // ---- attention inputs (token-local across all T packed tokens)
        let norms: [i32; 3] = if l.swa { [l.attn_norm; 3] } else { [l.q_inp_norm, l.k_inp_norm, l.v_inp_norm] };
        let mut st: Vec<u32> = blocks.iter().map(|&v| vo(v)).collect();
        st.push(vo(cur));
        let nq = if l.attn_res_query >= 0 { l.n_attn_q } else { 1 };
        let xin: [u32; 3];
        if let Some(lw) = ctl {
            let (b0, b1) = msg.unwrap();
            let mut ja = self.mix_job_off(&st, l.attn_res_query, nq, &b.inp[..nq as usize], &[], es);
            let mut jm = self.mix_job_off(&[vo(b0), vo(b1)], lw.msg_query as i32, 4, &b.msg, &[], es);
            if l.swa { ja.ncopy[0] = [b.cat_u[0] as i32, b.cat_u[1] as i32, b.cat_u[2] as i32]; }
            else { for j in 0..3 { ja.ncopy[j][0] = b.cat_u[j] as i32; } }
            for j in 0..4 { jm.ncopy[j][0] = b.cat_m[j] as i32; }
            self.mix_t(e, C_MIXA, &[ja, jm], t);
            let jobs: Vec<(usize, u32, u32, u32, u32)> = (0..3).map(|j| (j, if l.swa { b.inp[0] } else { b.inp[j] }, b.msg[j], b.cin[j], norms[j] as u32)).collect();
            self.ctrl_b(e, lw, &jobs, t, &[]);
            xin = b.cin;
        } else {
            let nn: Vec<i32> = if l.swa { vec![l.attn_norm] } else { norms.to_vec() };
            let ja = self.mix_job_off(&st, l.attn_res_query, nq, &b.inp[..nq as usize], &nn, es);
            self.mix_t(e, C_MIXA, &[ja], t);
            xin = if l.swa { [b.inp[0]; 3] } else { [b.inp[0], b.inp[1], b.inp[2]] };
        }

        // ---- QKV projections (one batched GEMM across all T packed tokens)
        let mut segs = vec![
            Self::gseg(&l.wq, xin[0], b.q), Self::gseg(&l.wgate, xin[0], b.gate),
            Self::gseg(&l.wrel, xin[0], b.rel), Self::gseg(&l.wsink, xin[0], b.sink),
            Self::gseg(&l.wk, xin[1], b.k), Self::gseg(&l.wv, xin[2], b.v),
        ];
        if let (Some(kp), Some(vp)) = (&l.kconvp, &l.vconvp) {
            segs.push(Self::gseg(kp, xin[1], b.kdyn));
            segs.push(Self::gseg(vp, xin[2], b.vdyn));
        }
        self.gemm(e, C_QKV, &segs, t);

        // ---- Packed K/V prep + K/V state update + packed paged attention
        let kind = if l.swa { 0 } else { 1 };
        let (n_pages, slot_i) = self.paged_geometry(l.swa, slot);
        let (pt_wrap, pt_base, pt_stride) = {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("packed prefill without a pool");
            let (pb, ps) = p.pt_stripe(kind);
            let w = if l.swa { p.seqs[0].swa.wrap } else { p.seqs[0].full.wrap };
            e.buf(if l.swa { &p.swa.buf } else { &p.full.buf }, 0, 3);
            e.buf(&p.tables[0], 0, 8);
            (w, pb, ps)
        };
        {
            let pm = self.packed_meta.borrow();
            e.buf(pm.as_ref().unwrap(), 0, 9);
        }
        let ka = KvPrepArgs {
            t: tt, p0: 0, ring: 0, cap: 0, k_base: 0, v_base: 0, cs_off: cs_slot, q_off: b.q,
            k_off: b.k, v_off: b.v, r_off: b.rel,
            kdyn_off: if l.swa { -1 } else { b.kdyn as i32 }, vdyn_off: if l.swa { -1 } else { b.vdyn as i32 },
            qp_off: b.qp, rp_off: b.rp, qhalf: 0,
            kconv_w: l.k_conv, vconv_w: l.v_conv, qclip_w: l.q_clip, relclip_w: l.rel_clip,
            log_alpha: self.log_alpha, log_floor: self.log_floor, is_full: (!l.swa) as u32, kpos0: 0,
        };
        let use_kv4 = !l.swa && self.kv4;
        let pka = PackedKvPrepArgs {
            a: ka, n_pages, slot: slot_i, pt_wrap, cs_stride: CS_SEQ as u32,
            pt_base, pt_stride, tok_seg_off, seg_seq_off, seg_t0_off, seg_p0_off, pad0: 0, pad1: 0,
        };
        self.go(e, C_KVPREP, if use_kv4 { "k_packed_kvprep_kv4_b" } else { "k_packed_kvprep_b" }, &pka, (t, NKV, 1), 128);

        // Attention reads PT (slot 8) and META (slot 9) before we unbind 9 for state_upd.
        let aa = AttnBArgs {
            t: tt, p0: 0, ring: 0, cap: 0, k_base: 0, v_base: 0,
            window: if l.swa { EXT as u32 } else { 0 },
            qp_off: b.qp, rp_off: b.rp, sink_off: b.sink, gate_off: b.gate,
            out_off: b.attn_g, relbias_w: l.rel_bias, ghalf: 0, kpos0: 0, pad: 0,
        };
        let use_qt16 = t > 16 && (!l.swa || !any_swa_wrap);
        let (q_off, klo_off, nq_grid) = if use_qt16 {
            (qtiles_off, qtile_klo_off, n_qtiles)
        } else {
            (qtiles8_off, qtile8_klo_off, n_qtiles8)
        };
        let pba = PackedBAttnArgs {
            a: aa, n_pages, slot: slot_i, pt_wrap, pad0: if l.swa { klo_off } else { 0 }, pt_base, pt_stride, qtiles_off: q_off, pad1: 0,
        };
        let (akname, atg) = if use_qt16 {
            (if use_kv4 { "k_attn_b_kv4_packed16" } else { "k_attn_b_packed16" }, 256usize)
        } else {
            (if use_kv4 { "k_attn_b_kv4_packed" } else { "k_attn_b_packed" }, 128usize)
        };
        self.go(e, C_ATTN, akname, &pba, (nq_grid, NKV, 1), atg);
        e.unbind(9);

        // Update K/V conv state per segment (META at slot 8).
        {
            let pm = self.packed_meta.borrow();
            e.buf(pm.as_ref().unwrap(), 0, 8);
        }
        let su_k = PackedStateArgs {
            a: StateArgs { x_off: b.k, ldx: (NKV * HD) as u32, cs_off: cs_slot, nch: (NKV * HD) as u32, t: 0, pad: [0; 3] },
            cs_stride: CS_SEQ as u32, seg_seq_off, seg_t0_off, seg_len_off,
        };
        self.go(e, C_KVPREP, "k_packed_state_upd", &su_k, (NKV * HD / 256, n_segs, 1), 256);
        let su_v = PackedStateArgs {
            a: StateArgs { x_off: b.v, ldx: (NKV * HD) as u32, cs_off: cs_slot + (NKV * HD * 3) as u32, nch: (NKV * HD) as u32, t: 0, pad: [0; 3] },
            cs_stride: CS_SEQ as u32, seg_seq_off, seg_t0_off, seg_len_off,
        };
        self.go(e, C_KVPREP, "k_packed_state_upd", &su_v, (NKV * HD / 256, n_segs, 1), 256);
        e.unbind(8);
        e.buf(&self.kv_swa.borrow(), 0, 3);

        // ---- output projection + packed post-conv (+ residual) + packed state update
        self.gemm(e, C_WO, &[Self::gseg(&l.wo, b.attn_g, b.wo_y)], t);
        let block_start = ip % BLOCK == 0;
        let mut live: Vec<usize> = blocks.clone(); live.push(cur); live.extend_from_slice(pinned);
        let mid = va.alloc(&live);
        {
            let pm = self.packed_meta.borrow();
            e.buf(pm.as_ref().unwrap(), 0, 8);
        }
        let pc_wo = PackedPostConvArgs {
            a: ConvBArgs {
                y_off: b.wo_y, ldy: es, res_off: vo(cur), out_off: vo(mid),
                cs_off: cs_slot + (2 * NKV * HD * 3) as u32, convw_off: l.attn_post_conv,
                has_res: (!block_start) as u32, pad: 0,
            },
            cs_stride: CS_SEQ as u32, tok_seg_off, seg_seq_off, seg_t0_off,
        };
        self.go(e, C_WOPOST, "k_packed_postconv_b", &pc_wo, (E / 256, t, 1), 256);
        let su_wo = PackedStateArgs {
            a: StateArgs { x_off: b.wo_y, ldx: es, cs_off: cs_slot + (2 * NKV * HD * 3) as u32, nch: es, t: 0, pad: [0; 3] },
            cs_stride: CS_SEQ as u32, seg_seq_off, seg_t0_off, seg_len_off,
        };
        self.go(e, C_WOPOST, "k_packed_state_upd", &su_wo, (E / 256, n_segs, 1), 256);
        e.unbind(8);
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::PostAttn, vo(mid), es, t, 0);
        if block_start { blocks.push(cur); }

        // ---- FFN input + router + MoE experts (100% token-local across all T packed tokens)
        let mut st: Vec<u32> = blocks.iter().map(|&v| vo(v)).collect();
        st.push(vo(mid));
        let x = if let Some(lw) = ctl {
            let mut jf = self.mix_job_off(&st, l.ffn_res_query as i32, 1, &[b.fin], &[], es);
            jf.ncopy[0][0] = b.cat_u[3] as i32;
            self.mix_t(e, C_MIXF, &[jf], t);
            self.ctrl_b(e, lw, &[(3, b.fin, b.msg[3], b.finc, l.ffn_norm)], t, &[]);
            b.finc
        } else {
            let jf = self.mix_job_off(&st, l.ffn_res_query as i32, 1, &[b.fin], &[l.ffn_norm as i32], es);
            self.mix_t(e, C_MIXF, &[jf], t);
            b.fin
        };
        let rs = GSeg {
            w_lo: l.router, w_hi: 0, row_bytes: es * 2, wtype: T_F16, nrows: NEXP as u32, k: es,
            in_off: x, out_off: b.rlog, ldo: NEXP as u32, wsrc: 1, ..Default::default()
        };
        self.gemm(e, C_ROUTER, &[rs], t);
        let ta = TopkBArgs { logits_off: b.rlog, bias_off: l.exp_bias, sel_off: b.sel, t: tt, wscale: self.wscale, pad: [0; 3] };
        self.go(e, C_TOPK, "k_topk_b", &ta, (t, 1, 1), 32);
        let tile = 32usize;
        let q8_gu = matches!(l.gu.ty, T_IQ4_XS | T_IQ4_NL | T_Q8_0);
        let q8_dn = matches!(l.dn.ty, T_IQ4_XS | T_IQ4_NL | T_Q8_0);
        let mg = if self.tensor { "k_moe_gemm_t" } else if self.pf_legacy { "k_moe_gemm" }
                 else if self.pf_f16 || !q8_gu { "k_moe_gemm_p" } else { gu_kernel(t) };
        let use_dn_q10 = !(self.tensor || self.pf_legacy || self.pf_f16) && q8_dn && mg == "k_moe_gemm_q10";
        if use_dn_q10 {
            let ra64 = RouteArgs { sel_off: b.sel, t: tt, perm_off: b.perm, inv_off: b.inv, tiles_off: b.tiles_gu, ntiles_off: b.ntiles_gu, tile: 64, pad: 0 };
            self.go(e, C_ROUTER, "k_moe_route", &ra64, (1, 1, 1), 1024);
        } else {
            let ra = RouteArgs { sel_off: b.sel, t: tt, perm_off: b.perm, inv_off: b.inv, tiles_off: b.tiles, ntiles_off: b.ntiles, tile: tile as u32, pad: 0 };
            self.go(e, C_ROUTER, "k_moe_route", &ra, (1, 1, 1), 1024);
            if mg == "k_moe_gemm_q10" {
                let ra64 = RouteArgs { tiles_off: b.tiles_gu, ntiles_off: b.ntiles_gu, tile: 64, ..ra };
                self.go(e, C_ROUTER, "k_moe_route", &ra64, (1, 1, 1), 1024);
            }
        }
        let max_tiles = (t * TOPK).div_ceil(tile) + NEXP;
        let (gtiles, gntiles) = if mg == "k_moe_gemm_q10" { (b.tiles_gu, b.ntiles_gu) } else { (b.tiles, b.ntiles) };
        let mut gu = MoeGemmArgs {
            w_lo: l.gu.off as u32, w_hi: (l.gu.off >> 32) as u32, expert_bytes: l.gu.expert_bytes as u32, row_bytes: l.gu.row_bytes,
            wtype: l.gu.ty, nrows: (2 * FF) as u32, k: es, x_off: x, gather: 1, perm_off: b.perm, tiles_off: gtiles, ntiles_off: gntiles,
            out_off: b.act, ldo: FF as u32, situ: 1, pad: 0, beta: self.situ_beta, lbeta: self.situ_lbeta, pad2: [0.0; 2],
        };
        let mg_dn = if self.tensor { "k_moe_gemm_t" } else if self.pf_legacy { "k_moe_gemm" }
                    else if self.pf_f16 { "k_moe_gemm_p" } else if !q8_dn { "k_moe_down_p" }
                    else if use_dn_q10 { "k_moe_down_q10" } else { "k_moe_down_q" };
        let (gux, dnx, dtg) = if self.pf_legacy || self.tensor { (FF / 32, E / 64, 128) }
                              else if self.pf_f16 { (FF / 64, E / 128, 128) }
                              else if use_dn_q10 { (FF / 64, E / 128, 256) }
                              else { (FF / 64, E / 256, 256) };
        let stage_moe = !(self.pf_legacy || self.tensor);
        let gu_xq = stage_moe && matches!(mg, "k_moe_gemm_q9" | "k_moe_gemm_q10")
            && self.stage_xq(e, C_GU, gu.x_off, t, E);
        let gu_xh = stage_moe && mg == "k_moe_gemm_p";
        gu.pad = if gu_xh { self.stage_x(e, gu.x_off, es, tt, es, 0).unwrap_or(0) }
                 else if gu_xq { 1 } else { 0 };
        let (gx, gy, gtg) = if self.pf_legacy || self.tensor { (gux, max_tiles, 128) } else { gu_geom(mg, t) };
        self.go(e, C_GU, mg, &gu, (gx, gy, 1), gtg);
        if gu_xq || (gu_xh && gu.pad != 0) { self.rebind_base(e); }
        let (dtiles, dntiles, dny) = if use_dn_q10 { (b.tiles_gu, b.ntiles_gu, gu_tiles("k_moe_gemm_q10", t)) }
                                     else { (b.tiles, b.ntiles, max_tiles) };
        let mut dn = MoeGemmArgs {
            w_lo: l.dn.off as u32, w_hi: (l.dn.off >> 32) as u32, expert_bytes: l.dn.expert_bytes as u32, row_bytes: l.dn.row_bytes,
            wtype: l.dn.ty, nrows: es, k: FF as u32, x_off: b.act, gather: 0, perm_off: b.perm, tiles_off: dtiles, ntiles_off: dntiles,
            out_off: b.yd, ldo: es, situ: 0, pad: 0, beta: 0.0, lbeta: 0.0, pad2: [0.0; 2],
        };
        let dn_xq = stage_moe && matches!(mg_dn, "k_moe_down_q" | "k_moe_down_q10")
            && self.stage_xq(e, C_DOWN, b.act, t * TOPK, FF);
        let stage_dn = stage_moe && matches!(mg_dn, "k_moe_gemm_p" | "k_moe_down_p");
        if stage_dn { dn.pad = self.stage_x(e, b.act, FF as u32, tt * TOPK as u32, FF as u32, self.xh_dn_off()).unwrap_or(0); }
        else if dn_xq { dn.pad = 1; }
        self.go(e, C_DOWN, mg_dn, &dn, (dnx, dny, 1), dtg);
        if (stage_dn && dn.pad != 0) || dn_xq { self.rebind_base(e); }
        let ca = MoeCombArgs { yd_off: b.yd, inv_off: b.inv, sel_off: b.sel, out_off: b.ffn_y };
        self.go(e, C_DOWN, "k_moe_comb_b", &ca, (E / 256, t, 1), 256);

        // ---- FFN packed post-conv + residual + packed state update
        let mut live: Vec<usize> = blocks.clone(); live.push(mid); live.extend_from_slice(pinned);
        let out = va.alloc(&live);
        {
            let pm = self.packed_meta.borrow();
            e.buf(pm.as_ref().unwrap(), 0, 8);
        }
        let pc_ffn = PackedPostConvArgs {
            a: ConvBArgs {
                y_off: b.ffn_y, ldy: es, res_off: vo(mid), out_off: vo(out),
                cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32, convw_off: l.ffn_post_conv,
                has_res: 1, pad: 0,
            },
            cs_stride: CS_SEQ as u32, tok_seg_off, seg_seq_off, seg_t0_off,
        };
        self.go(e, C_FFNPOST, "k_packed_postconv_b", &pc_ffn, (E / 256, t, 1), 256);
        let su_ffn = PackedStateArgs {
            a: StateArgs { x_off: b.ffn_y, ldx: es, cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32, nch: es, t: 0, pad: [0; 3] },
            cs_stride: CS_SEQ as u32, seg_seq_off, seg_t0_off, seg_len_off,
        };
        self.go(e, C_FFNPOST, "k_packed_state_upd", &su_ffn, (E / 256, n_segs, 1), 256);
        e.unbind(8);
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::PostFfn, vo(out), es, t, 0);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `src/hip_dec.hip` and this file both carry XQ_MAX; a smaller value in the kernel is exactly the
    /// overflow `check_mv_segment` exists to prevent, so they must not drift apart silently.
    #[test]
    fn xq_max_matches_the_kernel() {
        let src = include_str!("hip_dec.hip");
        let line = src.lines().find(|l| l.trim_start().starts_with("#define XQ_MAX")).expect("#define XQ_MAX in src/hip_dec.hip");
        let n: usize = line.split_whitespace().nth(2).and_then(|v| v.parse().ok()).expect("#define XQ_MAX <number>");
        assert_eq!(n, XQ_MAX, "src/hip_dec.hip has XQ_MAX = {n}, src/engine.rs has {XQ_MAX}");
        let line2 = src.lines().find(|l| l.trim_start().starts_with("#define LM_XQ_MAX")).expect("#define LM_XQ_MAX in src/hip_dec.hip");
        let n2: usize = line2.split_whitespace().nth(2).and_then(|v| v.parse().ok()).expect("#define LM_XQ_MAX <number>");
        assert_eq!(n2, LM_XQ_MAX, "src/hip_dec.hip has LM_XQ_MAX = {n2}, src/engine.rs has {LM_XQ_MAX}");
    }

    #[test]
    fn mv_segment_fits_the_int8_staging_buffer() {
        // the two models on this box: Q4_K_M's longest Q8_0 segment is 2304, IQ4_XS's is 3072
        for k in [2304, 3072, XQ_MAX] { check_mv_segment("attn_output", T_Q8_0, k); }
        // Q4_K/Q6_K segments do not stage int8 activations, so XQ_MAX does not bound them
        check_mv_segment("attn_output", T_Q4_K, 8 * XQ_MAX);
        for k in [XQ_MAX + 1, 5120] {
            let e = std::panic::catch_unwind(|| check_mv_segment("attn_output", T_Q8_0, k)).expect_err("must reject");
            let m = *e.downcast::<String>().expect("assert! with a format string panics with a String");
            assert!(m.contains("attn_output") && m.contains(&k.to_string()) && m.contains(&XQ_MAX.to_string()), "{m}");
        }
    }

    #[test]
    fn default_loop_cd_is_in_recommended_range() {
        assert!(DEFAULT_LOOP_CD >= 0.25 && DEFAULT_LOOP_CD <= 0.5, "DEFAULT_LOOP_CD = {DEFAULT_LOOP_CD}");
    }

    #[test]
    fn tier_exec_order_matches_encode_step() {
        let plain = tier_exec_order(false, 0);
        assert_eq!(plain.len(), N_SLOT);
        assert_eq!(&plain[..LOOP_START], &[0, 1, 2, 3, 4, 5]);
        assert_eq!(&plain[N_SLOT - (N_PHYS - LOOP_END)..], &[18, 19, 20, 21, 22, 23]);
        let tail: Vec<usize> = (LOOP_END..N_PHYS).collect();
        for (req, eff) in [(0usize, 0usize), (1, 1), (2, 2), (5, 2)] {
            let ord = tier_exec_order(true, req);
            assert_eq!(ord.len(), N_SLOT + (N_PHYS - LOOP_END));
            assert!(ord.len() <= 64, "sel_log holds 64 layer executions");
            // contrast tail sits right after pass `eff`
            let at = LOOP_START + (eff + 1) * (LOOP_END - LOOP_START);
            assert_eq!(&ord[at..at + tail.len()], &tail[..], "pass {req}");
            // real tail still runs last
            assert_eq!(&ord[ord.len() - tail.len()..], &tail[..], "pass {req}");
            // removing the contrast tail reproduces the plain execution order
            let mut stripped = ord.clone();
            stripped.drain(at..at + tail.len());
            assert_eq!(stripped, plain, "pass {req}");
        }
    }

}
