//! Inkling 2 Mini decode engine: weight binding, GPU memory layout and the per-token dispatch schedule.

mod batch;
mod decode;
mod kv;
pub use kv::KvFormat;
mod prefill;
mod verify;

use crate::gguf::*;
use crate::hip::*;

use std::cell::{Cell, RefCell};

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

/// `INK_LOOP_KV`: which loop passes keep K/V rows (docs/loop-kv.md).
///
/// The loop block (layers 6..18) runs three times, and every execution slot has its own conv state.
/// A *cache* is a K/V row set; only its owner pass writes rows. Every other pass of the group reads
/// the owner's rows for the past and its own freshly computed K/V for the diagonal, so the cache
/// does not grow with the pass count.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LoopKv {
    /// one cache per pass: (0, 1, 2)
    PerLoop,
    /// keep pass 0 and pass 2; pass 1 reads pass 0: (0, 0, 2) (late reader)
    L02,
    /// keep pass 0 and pass 2; pass 1 reads pass 2: (0, 2, 2) (early reader, zero backup/restore)
    P12,
    /// keep pass 1 and pass 2; pass 0 reads pass 1: (1, 1, 2) (early reader)
    L12,
    /// keep pass 0 and pass 1; pass 2 reads pass 1: (0, 1, 1) (late reader)
    L01,
    /// keep only pass 0; passes 1 and 2 read pass 0: (0, 0, 0) (late readers)
    First,
    /// keep only pass 1; pass 0 (early) and pass 2 (late) read pass 1: (1, 1, 1)
    Mid,
    /// keep only pass 2; passes 0 and 1 read pass 2: (2, 2, 2) (HF `last_loop` shape)
    Last,
}

pub const N_LOOP_LAYERS: usize = LOOP_END - LOOP_START;

impl LoopKv {
    pub fn parse(s: &str) -> Option<LoopKv> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "per_loop" | "per-loop" | "off" | "p" | "012" => Some(LoopKv::PerLoop),
            "l02" | "loop0+loop2" | "002" => Some(LoopKv::L02),
            "p12" | "l02_p2" | "022" => Some(LoopKv::P12),
            "l12" | "loop1+loop2" | "112" => Some(LoopKv::L12),
            "l01" | "loop0+loop1" | "011" => Some(LoopKv::L01),
            "first" | "l0" | "loop0" | "000" => Some(LoopKv::First),
            "mid" | "l1" | "loop1" | "111" => Some(LoopKv::Mid),
            "last" | "l2" | "loop2" | "222" => Some(LoopKv::Last),
            _ => None,
        }
    }
    pub fn from_env() -> LoopKv {
        let raw = std::env::var("INK_LOOP_KV").unwrap_or_default();
        Self::parse(&raw).unwrap_or_else(|| panic!("INK_LOOP_KV={raw:?}: expected per_loop, l02, p12, l12, l01, first, mid or last"))
    }
    /// The pass whose K/V rows a group keeps. Passes outside the loop block own their rows.
    pub fn owner(self, pass: usize) -> usize {
        match self {
            LoopKv::PerLoop => pass,
            LoopKv::L02 if pass == 1 => 0,
            LoopKv::P12 if pass == 1 => 2,
            LoopKv::L12 if pass == 0 => 1,
            LoopKv::L01 if pass == 2 => 1,
            LoopKv::First => 0,
            LoopKv::Mid => 1,
            LoopKv::Last => 2,
            _ => pass,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            LoopKv::PerLoop => "per_loop",
            LoopKv::L02 => "l02",
            LoopKv::P12 => "p12",
            LoopKv::L12 => "l12",
            LoopKv::L01 => "l01",
            LoopKv::First => "first",
            LoopKv::Mid => "mid",
            LoopKv::Last => "last",
        }
    }
    /// An early reader runs before its owner within a prefill chunk or multi-token verify block
    /// (`p12`, `l12`, `mid`, `last`), so intra-block positions attend to the reader's own K/V.
    pub fn has_early_reader(self) -> bool { (0..N_PASS).any(|p| self.owner(p) > p) }
    /// A reader runs after its owner within a prefill chunk: the owner's chunk is already
    /// in the dense sliding-window ring, which therefore needs one chunk of slack.
    pub fn has_late_reader(self) -> bool { (1..N_PASS).any(|p| self.owner(p) < p) }
}

/// Per-layer loop K/V sharing policy across the 12 loop physical layers (`LOOP_START..LOOP_END`).
/// Supports uniform modes (`per_loop`, `l02`, `p12`, `l12`, `l01`, `first`, `mid`, `last`),
/// named mixed presets (`l02r`, `l02f`, `no_swa`), and explicit semicolon-separated clauses
/// such as `last;per_loop@11,17` or `p12@6-16;l02@17`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LoopKvPlan(pub [LoopKv; N_LOOP_LAYERS]);

impl LoopKvPlan {
    pub const fn uniform(mode: LoopKv) -> Self { Self([mode; N_LOOP_LAYERS]) }
    /// `l02r` preset: 36 rows (30 SWA + 6 full, zero Pass-1 KV). Pass 1 reads Pass 2 on L06..L15
    /// (`cosK(1,2) = 0.82-0.90`) and Pass 0 on the L16-L17 loop-exit divergence boundary.
    pub const fn preset_l02r() -> Self {
        let mut p = [LoopKv::P12; N_LOOP_LAYERS];
        p[16 - LOOP_START] = LoopKv::L02;
        p[17 - LOOP_START] = LoopKv::L02;
        Self(p)
    }
    /// `l02f` preset: 38 rows (30 SWA + 8 full, 1 late reader at L16). Keeps full-attention loop
    /// layers (L11, L17) `per_loop`, shares L06..L10 & L12..L15 via `p12`, and L16 via `l02`.
    pub const fn preset_l02f() -> Self {
        let mut p = [LoopKv::P12; N_LOOP_LAYERS];
        p[11 - LOOP_START] = LoopKv::PerLoop;
        p[16 - LOOP_START] = LoopKv::L02;
        p[17 - LOOP_START] = LoopKv::PerLoop;
        Self(p)
    }
    /// `no_swa` preset: 29 rows (21 SWA + 8 full, -47.5% SWA). Collapses loop SWA L06..L10 &
    /// L12..L15 to `mid` (Pass 1 owns the single SWA cache), keeps L16 on `l02`, and keeps
    /// full-attention loop layers (L11, L17) `per_loop`.
    pub const fn preset_no_swa() -> Self {
        let mut p = [LoopKv::Mid; N_LOOP_LAYERS];
        p[11 - LOOP_START] = LoopKv::PerLoop;
        p[16 - LOOP_START] = LoopKv::L02;
        p[17 - LOOP_START] = LoopKv::PerLoop;
        Self(p)
    }
    fn parse_preset(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "l02r" => Some(Self::preset_l02r()),
            "l02f" => Some(Self::preset_l02f()),
            "no_swa" | "no-swa" | "noswa" => Some(Self::preset_no_swa()),
            _ => None,
        }
    }
    pub fn parse(spec: &str) -> Result<Self, String> {
        let s = spec.trim();
        if s.is_empty() { return Ok(Self::uniform(LoopKv::PerLoop)); }
        if let Some(p) = Self::parse_preset(s) { return Ok(p); }
        if let Some(m) = LoopKv::parse(s) { return Ok(Self::uniform(m)); }
        let mut plan = [LoopKv::PerLoop; N_LOOP_LAYERS];
        for clause in s.split(';').map(str::trim).filter(|c| !c.is_empty()) {
            if let Some((mode_s, layers_s)) = clause.split_once('@') {
                let m = LoopKv::parse(mode_s).ok_or_else(|| format!("unknown LoopKv mode {mode_s:?} in {spec:?}"))?;
                for tok in layers_s.split(',').map(str::trim).filter(|t| !t.is_empty()) {
                    if let Some((a, b)) = tok.split_once('-') {
                        let lo: usize = a.parse().map_err(|_| format!("bad layer {a:?} in {spec:?}"))?;
                        let hi: usize = b.parse().map_err(|_| format!("bad layer {b:?} in {spec:?}"))?;
                        if lo < LOOP_START || hi >= LOOP_END || lo > hi {
                            return Err(format!("layer range {lo}-{hi} outside loop block {LOOP_START}..{LOOP_END}"));
                        }
                        for ip in lo..=hi { plan[ip - LOOP_START] = m; }
                    } else {
                        let ip: usize = tok.parse().map_err(|_| format!("bad layer {tok:?} in {spec:?}"))?;
                        if !(LOOP_START..LOOP_END).contains(&ip) {
                            return Err(format!("layer {ip} outside loop block {LOOP_START}..{LOOP_END}"));
                        }
                        plan[ip - LOOP_START] = m;
                    }
                }
            } else if let Some(p) = Self::parse_preset(clause) {
                plan = p.0;
            } else {
                let m = LoopKv::parse(clause).ok_or_else(|| format!("unknown LoopKv clause {clause:?} in {spec:?}"))?;
                plan = [m; N_LOOP_LAYERS];
            }
        }
        Ok(Self(plan))
    }
    pub fn from_env() -> Self {
        let raw = std::env::var("INK_LOOP_KV").unwrap_or_default();
        Self::parse(&raw).unwrap_or_else(|e| panic!("INK_LOOP_KV={raw:?}: {e}"))
    }
    #[inline]
    pub fn layer_mode(self, ip: usize) -> LoopKv {
        if (LOOP_START..LOOP_END).contains(&ip) { self.0[ip - LOOP_START] } else { LoopKv::PerLoop }
    }
    #[inline]
    pub fn owner(self, pass: usize, ip: usize) -> usize { self.layer_mode(ip).owner(pass) }
    #[inline]
    pub fn is_per_loop(self) -> bool { self.0.iter().all(|&m| m == LoopKv::PerLoop) }
    #[inline]
    pub fn uniform_mode(self) -> Option<LoopKv> {
        let m0 = self.0[0];
        self.0.iter().all(|&m| m == m0).then_some(m0)
    }
    #[inline]
    pub fn has_early_reader(self) -> bool { self.0.iter().any(|m| m.has_early_reader()) }
    #[inline]
    pub fn has_late_reader(self) -> bool { self.0.iter().any(|m| m.has_late_reader()) }
    #[inline]
    pub fn pass0_owns_all(self) -> bool {
        self.0.iter().all(|&m| matches!(m, LoopKv::PerLoop | LoopKv::L02 | LoopKv::P12 | LoopKv::L01 | LoopKv::First))
    }
    pub fn describe(self) -> String {
        if let Some(m) = self.uniform_mode() { return m.name().to_string(); }
        if self == Self::preset_l02r() { return "l02r".into(); }
        if self == Self::preset_l02f() { return "l02f".into(); }
        if self == Self::preset_no_swa() { return "no_swa".into(); }
        let mut parts = Vec::new();
        for m in [LoopKv::L02, LoopKv::P12, LoopKv::L12, LoopKv::L01, LoopKv::First, LoopKv::Mid, LoopKv::Last] {
            let ls: Vec<String> = (LOOP_START..LOOP_END)
                .filter(|&ip| self.0[ip - LOOP_START] == m)
                .map(|ip| ip.to_string())
                .collect();
            if !ls.is_empty() { parts.push(format!("{}@{}", m.name(), ls.join(","))); }
        }
        if parts.is_empty() { "per_loop".into() } else { parts.join(";") }
    }
    pub fn fingerprint(self) -> u64 {
        if self.is_per_loop() { return 0; }
        if let Some(m) = self.uniform_mode() {
            return (m as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        }
        let mut h = 0x94D0_49BB_1331_11EBu64;
        for (i, &m) in self.0.iter().enumerate() {
            h ^= ((m as u64 + 1) << ((i & 7) * 8)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h = h.rotate_left(13);
        }
        h
    }
}

/// Tile list a gate+up consumer reads: k_moe_gemm_q10 takes 64 assignments of one expert per tile, the
/// 32-wide consumers take the routing's own tiles. Upper bound over `t * TOPK` assignments, split over NEXP
/// experts (every expert may contribute a partial tile).
pub fn gu_tiles(name: &str, t: usize) -> usize { gu_tiles_t(name, t, TOPK) }
/// as `gu_tiles`, for `t * topk` assignments (`topk` = runtime selected-expert count)
pub fn gu_tiles_t(name: &str, t: usize, topk: usize) -> usize {
    let tile = if name == "k_moe_gemm_q10" { 64 } else { 32 };
    (t * topk).div_ceil(tile) + NEXP
}

/// Batch size at which the 64-assignment consumer starts winning: below it most experts still fit one
/// 32-assignment tile, and q9's smaller block wins; above it q10 stages each expert's 128 weight rows once
/// for two tiles' worth of assignments. Measured on the IQ4_XS file: q9 wins at 256, q10 at 384 and up.
pub const GU_WIDE_MIN: usize = 384;
pub fn gu_kernel(t: usize) -> &'static str {
    if t >= GU_WIDE_MIN { "k_moe_gemm_q10" } else { "k_moe_gemm_q9" }
}

/// Grid, tile-list bound and block size of the gate+up expert consumer `name` over `t` tokens.
pub fn gu_geom(name: &str, t: usize) -> (usize, usize, usize) { gu_geom_t(name, t, TOPK) }
pub fn gu_geom_t(name: &str, t: usize, topk: usize) -> (usize, usize, usize) {
    (FF / 64, gu_tiles_t(name, t, topk), if name == "k_moe_gemm_q10" { 256 } else { 128 })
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

static LOOP_CD_LAZY: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Runtime toggle for Lazy Read-Only Soft-APC LoopCD (used by 1-load parity tests).
pub fn set_loop_cd_lazy(v: bool) {
    LOOP_CD_LAZY.store(if v { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}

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
/// stream the older part from a temporary file on every token (`--kv-disk`; fp16, --kv8, --kivi64 or --kivi72 records)
pub static KV_DISK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// offload paged full-attention K/V pool to zero-copy pinned Host RAM (`--kv-host` / `INK_KV_HOST=1`;
/// 0 bytes VRAM for full-attention pages while SWA stays in VRAM; implies paged mode)
pub static KV_HOST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Host-RAM budget in MiB for `--kv-host` in page-budgeted serving (`--kv-host-mib N` / `INK_KV_HOST_MIB=N`, 0 = default 2048 MiB)
pub static KV_HOST_MIB: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// VRAM hot-page cache lines per full slot for `--kv-host --sparse-topk` (`--kv-host-cache-pages N` / `INK_KV_HOST_CACHE=N`; -1 = auto, 0 = off)
pub static KV_HOST_CACHE_PAGES: std::sync::atomic::AtomicIsize = std::sync::atomic::AtomicIsize::new(-1);
/// Minimum outer MoE layers (`0..6`, `18..24`) forced to Host RAM for async SDMA weight streaming
/// (`--weight-stream-layers N` / `INK_WEIGHT_STREAM_LAYERS=N`; 0 = auto-spill only when VRAM needs headroom)
pub static WEIGHT_STREAM_LAYERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// all-48 Polarity-Flipped LS-KIVI-64 (`--kivi64` / `INK_KIVI64=1`: 32 KiB/page, SWA K3/V4 + Full K4/V3)
pub static KIVI64: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// all-48 LS-KIVI-72 (`--kivi72` / `INK_KIVI72=1`: 36 KiB/page, symmetric K4/V4)
pub static KIVI72: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// SWA-only PF-KIVI-64 (`--swa-kivi64` / `INK_SWA_KIVI64=1`: SWA K3/V4, Full keeps its selected format)
pub static SWA_KIVI64: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// SWA-only LS-KIVI-72 (`--swa-kivi72` / `INK_SWA_KIVI72=1`: SWA K4/V4, Full keeps its selected format)
pub static SWA_KIVI72: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// active sliding-window size in tokens (`--swa-window N` / `INK_SWA_WINDOW=N`, multiple of 32 in `128..=1024`)
pub static SWA_WINDOW: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(EXT);

/// Validate an active SWA window size (multiple of 32 in `128..=EXT`).
pub fn validate_swa_window(w: usize) -> usize {
    assert!(w >= 128 && w <= EXT && w % crate::paged::KV_BLK == 0,
            "--swa-window / INK_SWA_WINDOW must be a multiple of {} in 128..={EXT}, got {w}", crate::paged::KV_BLK);
    w
}
/// paged sparse full-attention top-K candidate pages (`--sparse-topk K` / `INK_SPARSE_TOPK=K`, 0 = off)
pub static SPARSE_TOPK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// paged sparse full-attention wide read-ahead cutoff (`--sparse-prefetch-k K` / `INK_SPARSE_PREFETCH_K=K`)
pub static SPARSE_PREFETCH_K: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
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

/// Phase 3b / Gigabatch decode arena: `ntok` compact per-stream slices (all layer activations +
/// split-K partials, excluding per-token `logits` bloat), followed by routing tile list,
/// pre-quantized Q8_0 scratch, expert-grouped down partials, and a compact `logits_cap`-row logits
/// staging region (`<= 32` rows when sampling on GPU, `ntok` when caller pulls full logits).
struct BatchDec {
    buf: Buf,
    /// floats per compact stream slice (`ar.batch_stride`)
    stride: usize,
    ntok: usize,
    /// sorted (token, slot) assignments of this step, the expert tile list and its length
    as_off: u32, tiles_off: u32, ntiles_off: u32,
    /// pre-quantized Q8_0 activation scratch (float offsets inside `buf`)
    xq_off: u32, xd_off: u32,
    /// expert-grouped verify down-projection partials `[ntok][TOPK][E]` floats (summed in `k_verify_postconv_multi`)
    dn_part_off: u32,
    /// compact logits region (`[logits_cap][logits_stride]` floats, each row `[logits | amax | fout_tmp]`)
    logits_off: u32,
    logits_stride: usize,
    logits_cap: usize,
    amax_rel: u32,
    fout_tmp_rel: u32,
    /// pinned ring buffers for wide (>8 stream) `seq_map` & `AttnTok` descriptors (zero pipeline races)
    seq_map_ring: Buf,
    seq_map_cur: Cell<usize>,
    attn_tok_ring: Buf,
    attn_tok_cur: Cell<usize>,
}

/// Parse a boolean environment variable (`0`, `false`, `no`, `off`, or empty = false; any other value = true).
pub fn env_flag(name: &str) -> bool {
    match std::env::var(name) {
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "" | "0" | "false" | "no" | "off"),
        Err(_) => false,
    }
}

/// process-wide default for `Engine::load`: the opt-in 8-bit K/V cache (`--kv8`)
pub static KV8: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// initial capacity (positions) of the K/V buffers; they grow with the context
const KV_CAP0: usize = 64;
pub const MAX_SPLIT: usize = 256;
/// max split-K partitions per stream in `BatchDec` (covers dense `SPLITS=8`, sparse `top_k<=56`,
/// shared-PID `48+16`, and verify `<=16` while shrinking `BatchDec` by ~2.3 MiB/stream)
pub const BATCH_MAX_SPLIT: usize = 64;

/// kernel classes, for skip-mask profiling
pub const CLS_NAMES: &[&str] = &["embed", "mix_attn", "qkv", "attn", "combine", "wo", "mix_ffn", "router", "moe_gu", "moe_down",
                                 "ctrl_down", "ctrl_apply", "out_mix", "lm_head", "argmax",
                                 "kvprep", "wo_post", "gather", "moe_comb", "ffn_post", "ctrl_norm", "topk_route",
                                 "loop_cd"];
pub(crate) const C_KVPREP: u32 = 15; pub(crate) const C_WOPOST: u32 = 16; pub(crate) const C_FFNPOST: u32 = 19;
pub(crate) const C_CTRLN: u32 = 20; pub(crate) const C_TOPK: u32 = 21; pub(crate) const C_LOOPCD: u32 = 22;
pub(crate) const C_EMBED: u32 = 0; pub(crate) const C_MIXA: u32 = 1; pub(crate) const C_QKV: u32 = 2; pub(crate) const C_ATTN: u32 = 3; pub(crate) const C_COMB: u32 = 4; pub(crate) const C_WO: u32 = 5;
pub(crate) const C_MIXF: u32 = 6; pub(crate) const C_ROUTER: u32 = 7; pub(crate) const C_GU: u32 = 8; pub(crate) const C_DOWN: u32 = 9; pub(crate) const C_CTRLD: u32 = 10; pub(crate) const C_CTRLA: u32 = 11;
pub(crate) const C_OMIX: u32 = 12; pub(crate) const C_LMHEAD: u32 = 13; pub(crate) const C_ARGMAX: u32 = 14;

// ----------------------------------------------------------------------------- kernel arg structs (mirror kernels.metal)
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct EmbedArgs { pub emb_lo: u32, pub emb_hi: u32, pub row_bytes: u32, pub norm_off: u32, pub out0: u32, pub out1: u32, pub tok_index: u32, pub ty: u32, pub eps: f32 }
#[repr(C)] #[derive(Clone, Copy)]
struct EmbedBArgs {
    base: EmbedArgs,
    ntok: u32,
    pad: [u32; 3],
    out_off: [u32; 64],
    tok_idx: [u32; 64],
}
impl Default for EmbedBArgs {
    fn default() -> Self {
        Self { base: EmbedArgs::default(), ntok: 0, pad: [0; 3], out_off: [0; 64], tok_idx: [0; 64] }
    }
}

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
struct PagedAttnArgs {
    a: AttnArgs, n_pages: u32, slot: u32, pt_wrap: u32, pad: u32,
    local_n: u32, local_idx: u32, local_row_bytes: u32,
    hot_desc_lo: u32, hot_desc_hi: u32,
    stein_lo: u32, stein_hi: u32,
}
/// paged prefill K/V prep (`k_kvprep_paged_b`): KvPrepArgs + pool geometry (slot 8 = page table; flags bit 0 = skip_kv_write)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct PagedPrepArgs { a: KvPrepArgs, n_pages: u32, slot: u32, pt_wrap: u32, flags: u32 }
/// paged prefill attention (`k_attn_b_paged`): AttnBArgs + pool geometry (slot 8 = page table; min_kpos = key floor)
/// `nkeys != 0`: the attention reads a listed page set (slot 7, `sel_off` pages of `nkeys` keys) instead
/// of the contiguous range; the host chooses the instantiation from the page table.
#[repr(C)] #[derive(Clone, Copy, Default)]
struct PagedBAttnArgs {
    a: AttnBArgs, n_pages: u32, slot: u32, pt_wrap: u32, min_kpos: u32,
    sel_off: u32, nkeys: u32, pad: [u32; 2],
    /// fused per-row ProtoMem fold of the listed tile (`ProtoFold` in `src/hip_attn.hip`): the
    /// pointers of `proto_fold_ptrs`, the head's `(seq, n_slots)`, the sub-block's fold word
    /// (`u32::MAX` = the tile folds nothing), and `list_stride` (`0` = fold off)
    pf: ProtoFoldArgs,
}
/// Fused per-row ProtoMem fold fields of a listed attention dispatch (`ProtoFoldArgs` in
/// `src/hip_attn.hip`; `list_stride == 0` disables the fold).
#[repr(C)] #[derive(Clone, Copy, Default)]
struct ProtoFoldArgs {
    atom_lo: u32, atom_hi: u32, mod_lo: u32, mod_hi: u32, tcut_lo: u32, tcut_hi: u32,
    mod_n: u32, n_slots: u32, seq_or_fold0: u32, word: u32,
    mgf_c: f32, list_stride: u32,
}
/// page -> page across every slot of the kind (`k_page_copy`: COW / prefix pinning)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct PageCopyArgs { n_pages: u32, src: u32, dst: u32, pad: u32 }
/// one page-table entry (`k_pt_set`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct PtSetArgs { idx: u32, pid: u32, pad: [u32; 2] }
/// batched page-table entries (`k_pt_set_batch`, up to 128 `(idx, pid)` pairs per inline 1 KiB slot)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct PtSetBatchArgs { n: u32, pad0: u32, pad1: u32, pad2: u32 }
/// raw K/V row relocation across pages (`k_page_reloc_rows`: SCR / NoPE unaligned spans)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct PageRelocArgs { n: u32, src_pos0: u32, dst_pos0: u32, n_pages: u32, src_wrap: u32, dst_wrap: u32, n_slots: u32, pad: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct FakeQuantArgs { n_pages: u32, slot: u32, pt_wrap: u32, pos0: u32, k_bits: u32, v_bits: u32, pad0: u32, pad1: u32 }
// ---- Polarity-Flipped LS-KIVI-64 & LS-KIVI-72 arg structs (src/hip_kivi.hip)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct KiviSealTailArgs { n_pages: u32, n_slots: u32, seq: u32, pt_wrap: u32, lp: u32, shift_rem: u32, kivi_bits: u32, pad0: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct KiviPrepArgs { pa: PagedPrepArgs, n_slots: u32, seq: u32, kivi_bits: u32, pad0: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct KiviSealPrefillArgs { p0: u32, t: u32, pg0: u32, n_seal: u32, n_pages: u32, n_slots: u32, slot: u32, seq: u32, pt_wrap: u32, kivi_bits: u32, pad0: u32, pad1: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct PackedKiviPrepArgs { pa: PackedKvPrepArgs, n_slots: u32, total_t: u32, kivi_bits: u32, seg_len_off: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct KiviSealPackedArgs { n_desc: u32, desc_off: u32, total_t: u32, n_pages: u32, n_slots: u32, slot: u32, kivi_bits: u32, pad0: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct KiviTmpToTailArgs { t0_tmp: u32, n_rows: u32, total_t: u32, n_pages: u32, n_slots: u32, slot: u32, seq: u32, kivi_bits: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct KiviBAttnArgs { pa: PagedBAttnArgs, n_slots: u32, seq: u32, tail_pos0: u32, kivi_bits: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct PackedKiviBAttnArgs { pa: PackedBAttnArgs, n_slots: u32, kivi_bits: u32, tail_pos0_off: u32, pad0: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct KiviAttnArgs { pa: PagedAttnArgs, n_slots: u32, seq: u32, tail_pos0: u32, kivi_bits: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct KiviSparseAttnArgs { sa: SparseAttnArgs, n_slots: u32, seq: u32, tail_pos0: u32, kivi_bits: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct KiviAttnBArgs { ba: PagedAttnBArgs, n_slots: u32, kivi_bits: u32, pad0: u32, pad1: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct KiviTailCopyArgs { n_pages: u32, n_slots: u32, src_seq: u32, dst_seq: u32, kivi_bits: u32, pad0: u32, pad1: u32, pad2: u32 }
/// sparse paged decode attention over a sorted list of logical pages (`k_attn_paged_sparse_d`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct SparseAttnArgs { pa: PagedAttnArgs, n_sel: u32, pps: u32, sel_off: u32, pad0: u32 }
/// Universal Platonic E8 per-page descriptor builder (`k_summarize_e8_pages` in `src/hip_e8.hip`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct E8SumArgs {
    n_pages: u32, n_slots: u32, slot: u32, pt_wrap: u32,
    page0: u32, n_todo: u32, n_pos: u32, key_by_pid: u32,
    mode: u32, kivi_bits: u32, desc_pages: u32, pad1: u32,
    cb_ptr: u64,
}
/// CPU-fallback per-head Platonic E8 scorer (`k_score_pages_e8` for `--kv-disk`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct E8ScoreArgs {
    slot: u32, n_slots: u32, n_cand: u32, q_off: u32,
    qclip_w: u32, desc_pages: u32, pad1: u32, pad2: u32,
    tau: f32, pad3: u32,
    cb_ptr: u64,
}
/// Per-stream request entry in pinned ring for `k_e8_score_select_b` & `k_proto_eval_b` (`E8BatchReq` in `src/hip_e8.hip`)
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(super) struct E8BatchReq {
    pub q_off: u32,
    pub tau: f32,
    pub slice_off: u32,
    pub n_mapped: u32,
    pub n_sinks: u32,
    pub n_cand: u32,
    pub top_k: u32,
    pub sel_off: u32,
    pub prefetch_k: u32,
    pub pf_off: u32,
    pub seq: u32,
    pub list_slot: u32,
    pub sink_off: u32,
    pub cand_c0: u32,
    pub cand_c1: u32,
    pub proto_flags: u32,
}
/// Shared / per-stream GPU-resident 2-Hop Gaussian Splat index descriptor (`SubQStreamDesc` in `src/hip_e8.hip`)
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(super) struct SubQStreamDesc {
    pub mu_var_ptr: u64,
    pub off_ptr: u64,
    pub post_ptr: u64,
    pub skel_ptr: u64,
    pub remap_ptr: u64,
    pub idx_nc: u32,
    pub tail_start: u32,
    pub post_stride: u32,
    pub skel_m: u32,
    pub skel_n: u32,
    /// Low 16 bits = runtime `K` (128..=1024); high 16 bits = per-request Hop-1 `probe` (0 = use `E8ScoreSelectBArgs::subq_probe`)
    pub subq_k: u32,
}
/// GPU-native SubQ2 v2 fit / assign / CSR build args (`SubQBuildArgs` in `src/hip_e8.hip`)
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(super) struct SubQBuildArgs {
    pub n_slots: u32, pub nc: u32, pub post_stride: u32, pub subq_k: u32,
    pub keys_ptr: u64,
    pub desc_ptr: u64,
    pub cb_ptr: u64,
    pub assign_ptr: u64,
    pub mu_var_ptr: u64,
    pub off_ptr: u64,
    pub post_ptr: u64,
    pub norm_ptr: u64,
    pub skel_ptr: u64,
    pub norm_stride: u32,
    pub skel_m: u32,
    pub e8_cb_ptr: u64,
    pub desc_pages: u32,
    pub pad_s: u32,
}
/// Zero-sync batched Platonic E8 scorer + 2-Hop GPU SubQ2 + per-KV-group RR Top-K + Ballot Carry + T_cut
#[repr(C)] #[derive(Clone, Copy, Default)]
struct E8ScoreSelectBArgs {
    slot: u32, n_slots: u32, qclip_w: u32, n_reqs: u32,
    ballot_gen: u32, ballot_slots: u32, subq_probe: u32, desc_pages: u32,
    reqs_ptr: u64,
    ballot_ptr: u64,
    tcut_ptr: u64,
    subq_ptr: u64,
    cb_ptr: u64,
}
/// GPU-native 1-pass `e-means` shared codebook initializer (`k_proto_fit_codebook`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct ProtoFitArgs {
    n_slots: u32, n_pages: u32, n_todo: u32, mode: u32,
    kivi_bits: u32, pad0: u32, pad1: u32, pad2: u32,
}
/// Exact fixed-point int64 Abelian `e-means` page accumulator (`k_proto_accum_pages`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct ProtoAccumArgs {
    seq: u32, n_slots: u32, n_pages: u32, n_todo: u32,
    mode: u32, kivi_bits: u32, reset_first: u32,
    sign: i32,
}
/// Normalizes one stream's exact i64 `ProtoHeadState` into evaluator atoms (`k_proto_atoms`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct ProtoAtomArgs {
    seq: u32, n_slots: u32, pad0: u32, pad1: u32,
    state_ptr: u64, out_ptr: u64,
}
/// O(1) Modular `e-means` Parametric Memory evaluator (`k_proto_eval_b`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct ProtoEvalBArgs {
    slot: u32, n_slots: u32, qclip_w: u32, n_reqs: u32,
    mod_n_atoms: u32, pad1: u32, pad2: u32,
    mgf_c: f32,
    reqs_ptr: u64,
    tcut_ptr: u64,
    proto_ptr: u64,
    atom_ptr: u64,
    mod_ptr: u64,
    out_ptr: u64,
}
/// Per-stream request handed to `Engine::sparse_select_batch_gpu`
#[derive(Clone, Copy)]
pub(super) struct QuestSelectReq {
    pub seq: usize,
    pub list_slot: usize,
    pub total_pages: usize,
    /// Optional explicit upper bound on E8-scored candidate pages (`None` = standard decode
    /// `total_pages - recent_pages`; `Some(c1)` for prefill so current-chunk unsummarized pages
    /// `[done_pages .. total_pages)` stay unscored dense local context!).
    pub cand_end: Option<usize>,
    pub q_off: u32,
    /// Number of contiguous query tokens at `q_off` to mean-pool (`1` = single query; `>1` = sub-block mean-Q).
    pub q_len: u32,
    /// Float offset in `A` for `sink[24]` (`u32::MAX` disables Truncated-Stein evaluation for this req, e.g. prefill tiles).
    pub sink_off: u32,
    pub tau: f32,
    pub parity: usize,
    pub emit_pf: bool,
}
/// VRAM hot-page cache descriptor for `--kv-host --sparse-topk` (`HotCacheDesc` in `src/hip_paged.hip`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct HotCacheDesc {
    hot_buf: u64,
    pid_to_line: u64,
    line_to_pid: u64,
    line_stamp: u64,
    slot_clock: u64,
    cap_pages: u32,
    full_n_pages: u32,
    n_slots: u32,
    page_bytes: u32,
}
/// Per-stream request entry in pinned ring for `k_hot_cache_plan` (`HotPlanReq` in `src/hip_paged.hip`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct HotPlanReq {
    seq: u32, sel_off: u32, n_sel: u32, sealed_lim: u32, pf_off: u32, par: u32,
}
/// `k_hot_cache_plan` argument block (mirrors `HotPlanArgs` in `src/hip_paged.hip`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct HotPlanArgs {
    slot: u32, n_reqs: u32, max_act_miss: u32, max_pf_miss: u32,
    pt_base: u32, pt_stride: u32, has_pf: u32, pad0: u32,
    reqs_ptr: u64,
}
/// `k_hot_cache_fill` argument block (`HotFillArgs` in `src/hip_paged.hip`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct HotFillArgs { slot: u32, publish_map: u32, max_items: u32, pad0: u32 }
/// `k_hot_cache_inval` argument block (`HotInvalArgs` in `src/hip_paged.hip`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct HotInvalArgs { clear_all: u32, n_pids: u32, pad0: u32, pad1: u32 }
/// Per-stream request handed to `Engine::hot_cache_sync_and_prefetch`
#[derive(Clone, Copy, Default)]
pub(super) struct HotReq {
    pub seq: usize,
    pub sel_off: u32,
    pub n_sel: usize,
    pub sealed_lim: usize,
    pub pf_off: u32,
    pub par: usize,
}
/// Speculative 48-slot conv-state rollback (`k_spec_cs_restore`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct SpecCsRestoreArgs { cs_base: u32, acc: u32, n_total: u32, slice0: u32, hist_stride: u32, pad0: u32, pad1: u32, pad2: u32 }
/// Save one contiguous `[total_t, n_ch]` conv-input slab from `BArena` into `SpecScratch::hist` (`k_verify_hist_save_slab`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct VerifyHistSlabArgs { hist_slot: u32, hist_stride: u32, total_t: u32, src_off: u32, ch_off: u32, n_ch: u32, pad0: u32, pad1: u32 }
/// Multi-span packed verify K/V prep (`k_verify_kvprep_multi`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct VerifyKvPrepMultiArgs {
    n_spans: u32, tstride: u32, n_pages: u32, slot: u32, pt_wrap: u32, pt_base: u32, pt_stride: u32,
    k_off: u32, v_off: u32, kconv_w: u32, vconv_w: u32,
    kdyn_off: i32, vdyn_off: i32,
    kivi_cfg: u32, save_hist: u32, hist_slot: u32, is_local: u32, row_bytes: u32, pad0: u32, pad1: u32,
    seq: [u32; 8], pos0: [u32; 8], ntok: [u32; 8], slice0: [u32; 8], cs_off: [u32; 8],
}
/// Multi-span packed verify post-conv (`k_verify_postconv_multi`)
#[repr(C)] #[derive(Clone, Copy)]
struct VerifyPostConvMultiArgs {
    n_spans: u32, tstride: u32, in_off: u32, out_off: u32, convw_off: u32,
    res_off: i32,
    save_hist: u32, hist_slot: u32, hist_ch_off: u32, pad0: u32,
    ntok: [u32; 64], slice0: [u32; 64], cs_off: [u32; 64],
}
impl Default for VerifyPostConvMultiArgs {
    fn default() -> Self {
        Self {
            n_spans: 0, tstride: 0, in_off: 0, out_off: 0, convw_off: 0,
            res_off: -1, save_hist: 0, hist_slot: 0, hist_ch_off: 0, pad0: 0,
            ntok: [0; 64], slice0: [0; 64], cs_off: [0; 64],
        }
    }
}
/// Multi-span packed GQA shared-KV verify attention (`k_attn_verify[_kivi]_gqa_multi`, `k_attn_verify_combine_multi`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct VerifyAttnMultiArgs {
    a: AttnArgs,
    n_pages: u32, slot: u32, pt_wrap: u32, n_spans: u32,
    tstride: u32, pt_base: u32, pt_stride: u32, kivi_cfg: u32,
    seq: [u32; 8], pos0: [u32; 8], ntok: [u32; 8], slice0: [u32; 8],
    first_pos_u: [u32; 8], nkeys_u: [u32; 8], kps: [u32; 8], nsplit: [u32; 8],
    first_pos: [u32; 8],
    tau: [f32; 8],
    sel_stride: u32,
    n_sel: [u32; 8],
    stein_lo: u32,
    stein_hi: u32,
}
/// One shared physical full-attention page descriptor for `k_attn_paged[_kivi]_shared_b`
#[repr(C)] #[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct SharedPageDesc {
    pub(super) pid: u32,
    pub(super) mask: u32,
    pub(super) lpage: [u32; 8],
}
/// Multi-query shared-PID batched decode attention (`k_attn_paged[_kivi]_shared_b`, `k_attn_shared_combine_b`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct SharedAttnBArgs {
    a: AttnArgs,
    n_pages: u32, slot: u32, ntok: u32, tstride: u32,
    n_desc: u32, pps: u32, kivi_cfg: u32, pad: u32,
    slice: [u32; 8],
    pos: [u32; 8],
    total_nsplit: [u32; 8],
    tau: [f32; 8],
}
/// Generic D2D float slice copy (`k_copy_f32`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct CopyF32Args { src_off: u32, dst_off: u32, n: u32, pad: u32 }
/// Strided row gather for the dev probe (`k_copy_rows_f32`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct CopyRowsF32Args { src_off: u32, src_stride: u32, dst_off: u32, dim: u32, rows: u32, pad: u32 }
#[repr(C)] #[derive(Clone, Copy)]
struct ThinkUpdArgs { ntok: u32, tok_open: u32, n_close: u32, pad: u32, tok_idx: [u32; 64], seq_id: [u32; 64], close_toks: [u32; 12] }
impl Default for ThinkUpdArgs {
    fn default() -> Self {
        Self { ntok: 0, tok_open: 0, n_close: 0, pad: 0, tok_idx: [0; 64], seq_id: [0; 64], close_toks: [0; 12] }
    }
}
#[repr(C)] #[derive(Clone, Copy)]
struct GatherRowsF32Args {
    dim: u32, ntok: u32, nvec: u32, pad: u32,
    src_vec_off: [u32; 4],
    dst_vec_off: [u32; 4],
    src_row_off: [u32; 64],
    dst_row_off: [u32; 64],
}
impl Default for GatherRowsF32Args {
    fn default() -> Self {
        Self {
            dim: 0, ntok: 0, nvec: 0, pad: 0,
            src_vec_off: [0; 4], dst_vec_off: [0; 4],
            src_row_off: [0; 64], dst_row_off: [0; 64],
        }
    }
}
#[repr(C)] #[derive(Clone, Copy, Default)]
struct AddBiasArgs { out_off: u32, bias_off: u32, tstride: u32, ntok: u32, dim: u32, mask_lo: u32, mask_hi: u32, mode_off: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct TopkStridedArgs { logits_off: u32, bias_off: u32, sel_off: u32, tstride: u32, ntok: u32, wscale: f32, pad: [u32; 2] }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct RouteSoftArgs { rlog_off: u32, param_off: u32, gate_off: u32, tstride: u32, ntok: u32, n_exp: u32, pad: [u32; 2] }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct ProbeGateArgs { in_off: u32, param_off: u32, gate_off: u32, tstride: u32, ntok: u32, dim: u32, theta: f32, gamma: f32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct GatedBiasArgs { out_off: u32, bias_off: u32, gate_off: u32, tstride: u32, ntok: u32, dim: u32, mask_lo: u32, mask_hi: u32, mode_off: u32, pad: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct ScaleF32Args { out_off: u32, tstride: u32, ntok: u32, dim: u32, scale: f32, pad: [u32; 3] }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct LowRankArgs { x_off: u32, a_off: u32, b_off: u32, out_off: u32, tstride: u32, ntok: u32, dim: u32, r: u32, gate_off: u32, has_gate: u32, pad: [u32; 2] }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct LogitBiasArgs { logits_off: u32, tstride: u32, ntok: u32, n_pairs: u32 }

/// Lazy GPU scratch buffers for lossless speculative verification & rollback (`Engine::verify_batch_on`).
struct SpecScratch {
    /// Pre-verify snapshot of all 48 slots' 3-tap conv state (`streams * N_SLOT * NCH * 3` floats)
    cs_pre: Buf,
    /// Per-slot raw pre-conv inputs `(k, v, wo, moe)` for up to `hist_cap` verify tokens (`48 * hist_cap * NCH` floats)
    hist: Buf,
    /// Token stride of `hist` (`SPEC_MAX_VERIFY` initially, grown lazily up to `SPEC_MAX_VERIFY_WIDE`)
    hist_cap: usize,
    /// Stride used by the most recent verify round (`SPEC_MAX_VERIFY` for narrow/loop verify, `hist_cap` for wide verify)
    last_hist_stride: usize,
    /// Lazy Prelude+Loop-0 CS snapshots (`[8][18 * NCH * 3]` floats = 11.0 MiB) for `--spec-loop` rollback
    cs_l0: Option<Buf>,
}

/// Always-resident Platonic E8 page summaries & GPU selection scratch for paged sparse full-attention.
///
/// A summary belongs to the page, not to a reader: keyed by pid while the page is pool-resident,
/// by logical page in the single-stream disk tier, where pids are transient (spill releases them).
/// Zero-sync GPU-resident VRAM hot-page cache for pinned Host-RAM full KV (`--kv-host --sparse-topk`).
struct HostHotCache {
    cap_pages: usize,
    n_slots: usize,
    hot_buf: Buf,
    pid_to_line: Buf,
    line_to_pid: Buf,
    line_stamp: Buf,
    slot_clock: Buf,
    desc_buf: Buf,
    miss_act: Buf,
    miss_pf: Vec<Buf>,
    reqs_ring: Buf,
    reqs_cur: Cell<usize>,
    ev_plan_done: Vec<crate::hip::HipEvent>,
    ev_pf_done: Vec<crate::hip::HipEvent>,
    pf_inflight: Vec<Cell<bool>>,
}

impl HostHotCache {
    fn vram_bytes(&self) -> usize {
        self.hot_buf.length()
            + self.pid_to_line.length()
            + self.line_to_pid.length()
            + self.line_stamp.length()
            + self.desc_buf.length()
            + self.miss_act.length()
            + self.miss_pf.iter().map(|b| b.length()).sum::<usize>()
    }
}

/// Content-addressed zero-copy shareable GPU 2-Hop Gaussian Splat index (`SubQ2` v2).
/// Shared across streams with matching `(pid, gen)` prefixes and tombstoned without rebuild on `forget()`.
struct SubQIndex {
    id: u64,
    mu_var_buf: Buf,      // [n_slots][NKV][2][k_cap][HD] fp16 (also fp32 EMA sum scratch during fit)
    off_buf: Buf,         // [n_slots][NKV][k_cap + 1] u32
    post_buf: Buf,        // [n_slots][NKV][post_stride] u32
    skel_buf: Buf,        // [n_slots][NKV][SUBQ_SKEL_M] u32
    k: usize,             // active runtime power-of-2 bucket count (128, 256, 512, 1024)
    k_cap: usize,         // allocated capacity in buckets
    skel_m: usize,
    skel_n: usize,
    post_stride: usize,
    idx_c0: usize,
    idx_nc: usize,
    idx_hash: u64,        // exact hash of `(pid, gen)` for `0..idx_nc`
    pid_gens: Vec<(u32, u64)>, // exact `(pid, gen)` list at build time (for GC-safe sharing & forget remap)
    last_used: u64,
}

struct SparseState {
    cfg: crate::sparse::SparseCfg,
    /// one stream's logical pages: the selector's index space
    max_pages: usize,
    streams: usize,
    n_slots: usize,
    /// `true`: the E8 descriptor is keyed by pid; `false`: by logical page (disk tier)
    key_by_pid: bool,
    /// page capacity / stride of `desc_buf` (`[n_slots][NKV][desc_pages]`, contiguous across pages!)
    desc_pages: usize,
    /// `[n_slots][NKV][desc_pages]` of `PageE8Desc` (96 B each), always resident in VRAM across all KV formats
    desc_buf: Buf,
    /// optional GPU-resident VRAM hot-page cache + async dual-topK prefetch state (active under `--kv-host --sparse-topk`)
    hot_cache: Option<HostHotCache>,
    /// host-pinned `[max_pages * NKV * 3]` per-head f32 scores written by `k_score_pages_e8` (`--kv-disk`)
    scores_buf: Buf,
    /// double-buffered host-pinned `[2][streams][max_pages]` u32 dense candidate summary keys
    cand_keys_buf: Buf,
    /// double-buffered host-pinned `[2][streams][max_pages]` u32 dense ascending mapped logical pages
    mapped_pages_buf: Buf,
    /// per-stream count of complete logical pages `[0 .. summarized_to[seq])` already summarized
    summarized_to: Vec<Cell<usize>>,
    /// pinned host ring of `E8BatchReq` descriptors for single-dispatch wide-B `k_e8_score_select_b` & `k_stein_eval_b`
    e8_req_ring: Buf,
    e8_req_cur: Cell<usize>,
    /// per-list-slot Cross-Layer Ballot Carry scratchpad (`E8BallotSlot`, 16 B):
    /// `[ballot_slots][n_slots][NKV]`, one seat per request/sub-block so a launch's blocks never share one
    ballot_buf: Option<Buf>,
    ballot_slots: usize,
    /// Independent Cross-Layer Ballot generations: `[0]` = decode/verify, `[1]` = sparse prefill
    /// (their `list_slot` ranges are disjoint, so mixed Sarathi steps never clobber each other).
    ballot_gen: Cell<[u32; 2]>,
    /// host-pinned `[total_list_slots][NKV * 3]` f32 exact per-head `T_cut` cutoffs for `k_stein_eval_b`
    tcut_buf: Buf,
    /// optional pinned host-RAM `[streams][n_slots][NKV]` exact fixed-point 32-bit `ProtoHeadState` (`98,576 B` each)
    stein_buf: Option<Buf>,
    /// per-stream VRAM normalized evaluator atoms (`ProtoAtomFull`), refreshed after every accumulate
    atom_buf: Option<Buf>,
    /// optional VRAM `[total_list_slots][NKV]` evaluated `SteinTok` (`1,552 B` each)
    stein_tok_buf: Option<Buf>,
    /// shared model-wide FP16 `e-means` router codebook `[n_slots][NKV][PROTO_K][HD]` (`1.0 MiB` total)
    proto_cb_buf: Option<Buf>,
    /// number of pages used to fit `proto_cb_buf` (`0` = unfitted)
    proto_cb_pages: Cell<usize>,
    /// lazy GPU buffer holding mounted modular `.ipm` `ProtoAtom`s (`[n_slots][NKV][proto_mod_atoms]`, 0 B if none)
    proto_mod_buf: RefCell<Option<Buf>>,
    /// count of mounted `.ipm` atoms per `(slot, g)` (`0` = none mounted)
    proto_mod_atoms: Cell<usize>,
    /// `INK_PROTO_ONLY=1`: pure `k = 0` parametric mode (zero far exact KV page fetches!)
    proto_only: bool,
    /// Power-Law Log-Damped MGF damping `c` (`INK_PROTO_MGF_C`, default `0.25`; `0.0` = 0th-order Point-Mean)
    proto_mgf_c: f32,
    /// per-stream exact `(pid, gen)` list currently accumulated into `stein_buf[seq]` (for O(|delta|) forget/add!)
    stein_tracked: RefCell<Vec<Vec<(u32, u64)>>>,
    /// per-stream flag forcing `reset_first = 1` on next `sync_stein_stream`
    stein_needs_reset: RefCell<Vec<bool>>,
    /// scratch host-visible buffer holding direct physical pids for `k_proto_fit_codebook` / `k_proto_accum_pages`
    stein_pid_buf: RefCell<Option<Buf>>,
    /// last summarized `PageFreelist::gen(pid)` for each physical full-attention pid (pid-keyed mode)
    pid_gen: RefCell<Vec<u64>>,
    /// scratch host-visible buffer holding a direct list of physical pids to summarize
    pid_list_buf: RefCell<Option<Buf>>,
    /// telemetry for paged disk-tier (`--kv-disk`) interaction: cold pages read vs skipped
    disk_pages_read: Cell<u64>,
    disk_pages_skipped: Cell<u64>,
    disk_pages_prefetched: Cell<u64>,
    /// Telemetry: number of `k_proto_eval_b` parametric memory dispatches
    proto_eval_dispatches: Cell<u64>,
    /// Minimum candidate pages to activate GPU 2-Hop SubQ2 (`0` disables; env `INK_SUBQ_MIN_PAGES`)
    subq_min_pages: usize,
    /// Hop-1 splat probes per GQA head (`env INK_SUBQ_PROBE`, default 12 @ K=256)
    subq_probe: u32,
    /// Whether `INK_SUBQ_PROBE` was explicitly overridden by the caller (else scale with `K`)
    subq_probe_explicit: bool,
    /// Content-addressed zero-copy shared pool of GPU SubQ2 indices (LRU-capped; 0 B for short streams)
    subq_pool: RefCell<Vec<SubQIndex>>,
    /// Per-stream bound `SubQIndex::id` (for O(N) zero-rebuild `forget()` tombstone remap)
    subq_bound: RefCell<Vec<Option<u64>>>,
    /// Monotonic tick / ID counter for `subq_pool` LRU & index identity
    subq_tick: Cell<u64>,
    /// Reusable GPU scratch for `k_subq_fit_stream` (allocated lazily on first SubQ build)
    subq_cb_scratch: RefCell<Option<Buf>>,
    /// Reusable GPU scratch for `k_subq_assign_stream` (`[n_slots][NKV][2*nc] u16`, allocated lazily)
    subq_assign_scratch: RefCell<Option<Buf>>,
    /// Lazy pinned host ring of `u32` tombstone remap tables (allocated only when `forget()` remaps an index)
    subq_remap_ring: RefCell<Option<Buf>>,
    subq_remap_cur: Cell<usize>,
    /// Pinned host ring of `SubQStreamDesc` aligned with `e8_req_ring` (zero pipelining race!)
    subq_desc_ring: Buf,
    /// Telemetry: number of `k_e8_score_select_b` dispatches routed through GPU 2-Hop SubQ2
    subq_dispatches: Cell<u64>,
    /// Telemetry: number of GPU SubQ2 builds (`fit + assign + csr`)
    subq_builds: Cell<u64>,
}

impl SparseState {
    /// Device pointer to the immutable offline ProtoMem codebook (`ref/inkling2-proto-cb.pcb`)
    /// when loaded; `0` otherwise so `PageE8Desc` degrades cleanly to page-local Haar 2+3.
    #[inline]
    pub(super) fn e8_cb_ptr(&self) -> u64 {
        if self.proto_cb_pages.get() == usize::MAX {
            self.proto_cb_buf.as_ref().map_or(0, |b| b.dev_ptr() as u64)
        } else {
            0
        }
    }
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
/// max concurrent decode streams per gigabatch dispatch: `MAX_BATCH` in src/hip_dec.hip
pub const MAX_BATCH: usize = 64;
/// conv-state floats per stream: `cs_off(seq, 0)` of stream `seq + 1` minus stream `seq`
pub const CS_SEQ: usize = N_SLOT * NCH * 3;
/// conv-state floats per stream in `cs_bak` (tail slots `LOOP_END..N_PHYS` only)
pub const CS_TAIL_SEQ: usize = (N_PHYS - LOOP_END) * NCH * 3;
/// segmented matvec over every stream (`k_mv_b`)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct MvBArgs { a: MvArgs, ntok: u32, tstride: u32, cs_stride: u32, pad: u32 }
/// pre-quantize unique Q8_0 input slices for `k_mv_q8_b*`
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
/// one stream of a batched decode attention dispatch (`k_attn_paged_b` / `..._listed_b`).
/// `slice` is the token's arena slice (the dispatch packs a reader group, so it is not `blockIdx.z`);
/// `sel_off` is the page offset of the token's list when it reads the listed instantiation.
#[repr(C)] #[derive(Clone, Copy, Default)]
struct AttnTok { pos: u32, nkeys: u32, first_pos: u32, kps: u32, nsplit: u32, sp0: u32, tau: f32, par: u32, sel_off: u32, slice: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct PagedAttnBArgs {
    pa: PagedAttnArgs, ntok: u32, tstride: u32, cs_stride: u32, pt_base: u32, pt_stride: u32,
    tok: [AttnTok; 8], tok_ptr_lo: u32, tok_ptr_hi: u32,
    stein_base_lo: u32, stein_base_hi: u32, stein_list_stride: u32, stein_pad: u32,
}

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
/// INK_LOOP_KV `l02` packed prefill: save/restore the owner's chunk rows a late reader overwrites
#[repr(C)] #[derive(Clone, Copy, Default)]
struct PackedKvBakArgs {
    dir: u32, n_pages: u32, pt_wrap: u32, pt_base: u32, pt_stride: u32,
    tok_seg_off: u32, seg_seq_off: u32, seg_t0_off: u32, seg_p0_off: u32,
    n_entries: u32, row_bytes: u32,
    slot: [u32; 24], dst: [u32; 24],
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
    pt_base: u32, pt_stride: u32, qtiles_off: u32,
    /// META offsets of the per-tile page-set list offset (slot 7) and key count; 0: no listed tile
    sel_off0: u32, nkeys0: u32, pad: [u32; 3],
    /// fused per-row ProtoMem fold of a listed tile (`ProtoFold` in `src/hip_attn.hip`): the
    /// pointers of `proto_fold_ptrs`, `n_slots`, `fold0` (the META offset of the per-tile fold
    /// words; `u32::MAX` = the tile folds nothing; `0` = off), and `list_stride` (`0` = fold off)
    pf: ProtoFoldArgs,
}
#[repr(C)] #[derive(Clone, Copy)]
struct ArgmaxBatchArgs {
    logits_off: u32, n: u32, part_off: u32, nparts: u32,
    tstride: u32, ntok: u32, compact_off: u32, pad: u32,
    out_idx: [u32; 64],
}
impl Default for ArgmaxBatchArgs {
    fn default() -> Self {
        Self { logits_off: 0, n: 0, part_off: 0, nparts: 0, tstride: 0, ntok: 0, compact_off: u32::MAX, pad: 0, out_idx: [0; 64] }
    }
}
/// `k_logit_stats` (src/hip_stats.hip): `[lse, h, chosen, k, (logp, id) * k]` per stream row
#[repr(C)] #[derive(Clone, Copy, Default)]
struct LogitStatsArgs {
    logits_off: u32, n: u32, tstride: u32, out_off: u32,
    ntok: u32, k: u32, chosen_off: u32, cap_bits: u32,
    pad: [u32; 2],
}
#[repr(C)] #[derive(Clone, Copy, Default)]
struct SampleStream {
    temp: f32, top_p: f32,
    top_k: u32, out_idx: u32, rng_idx: u32, pad: u32,
}
#[repr(C)] #[derive(Clone, Copy)]
struct SampleBatchArgs {
    topk_off: u32, tstride: u32, ntok: u32, compact_off: u32,
    softcap: f32,
    pad0: u32, pad1: u32, pad2: u32,
    s: [SampleStream; 32],
}
impl Default for SampleBatchArgs {
    fn default() -> Self {
        Self { topk_off: 0, tstride: 0, ntok: 0, compact_off: u32::MAX, softcap: 0.0, pad0: 0, pad1: 0, pad2: 0, s: [SampleStream::default(); 32] }
    }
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
/// 60-CU parallel V_head extraction (`k_vhead_max_b` + `k_vhead_collect_b` + `k_vhead_finalize_b`)
#[repr(C)] #[derive(Clone, Copy)]
struct VHeadExtArgs {
    logits_off: u32, n_vocab: u32, topk_off: u32, l_stride: u32,
    tk_stride: u32, ntok: u32, compact_off: u32, write_tok_on_skip: u32,
    apc_thr: f32, softcap: f32,
    pad0: u32, pad1: u32,
    out_idx: [u32; 64],
}
impl Default for VHeadExtArgs {
    fn default() -> Self {
        Self {
            logits_off: 0, n_vocab: 0, topk_off: 0, l_stride: 0,
            tk_stride: 0, ntok: 0, compact_off: u32::MAX, write_tok_on_skip: 0,
            apc_thr: 0.0, softcap: 0.0, pad0: 0, pad1: 0, out_idx: [0; 64],
        }
    }
}
/// Post-softcap LSE-conserving Soft-APC over `V_head` (`k_mv_vhead_b` in `src/hip_dec.hip`)
#[repr(C)] #[derive(Clone, Copy)]
struct VHeadCdArgs {
    w_lo: u32, w_hi: u32, row_bytes: u32, wtype: u32,
    k_dim: u32, n_vocab: u32, ntok: u32, top_k: u32,
    early0_off: u32, h_stride: u32, logits_off: u32, l_stride: u32,
    topk_off: u32, tk_stride: u32, flags: u32, compact_off: u32,
    alpha: f32, apc_thr: f32, softcap: f32,
    pad0: u32,
    dst_b: [u8; 64],
    out_idx: [u32; 64],
}
impl Default for VHeadCdArgs {
    fn default() -> Self {
        Self {
            w_lo: 0, w_hi: 0, row_bytes: 0, wtype: 0,
            k_dim: 0, n_vocab: 0, ntok: 0, top_k: 64,
            early0_off: 0, h_stride: 0, logits_off: 0, l_stride: 0,
            topk_off: 0, tk_stride: 0, flags: 0, compact_off: u32::MAX,
            alpha: 0.0, apc_thr: 0.0, softcap: 0.0, pad0: 0,
            dst_b: [0; 64], out_idx: [0; 64],
        }
    }
}
/// 60-CU adaptive parallel exact Top-K (`k_topk_max_b` + `k_topk_hist_b` + `k_topk_collect_b` + `k_topk_finalize_b`)
#[repr(C)] #[derive(Clone, Copy)]
struct TopkFastArgs {
    logits_off: u32, n_vocab: u32, topk_off: u32, l_stride: u32,
    tk_stride: u32, ntok: u32, n_parts: u32, compact_off: u32,
    flags: u32, pad0: u32,
    apc_thr: f32, softcap: f32,
    top_k: [u32; 64],
    out_idx: [u32; 64],
}
impl Default for TopkFastArgs {
    fn default() -> Self {
        Self {
            logits_off: 0, n_vocab: 0, topk_off: 0, l_stride: 0,
            tk_stride: 0, ntok: 0, n_parts: 64, compact_off: u32::MAX,
            flags: 0, pad0: 0, apc_thr: 0.0, softcap: 0.0,
            top_k: [1; 64], out_idx: [0; 64],
        }
    }
}
/// --loop-cd: the conv state of the tail slots, saved before the contrast tail and restored after it
#[repr(C)] #[derive(Clone, Copy, Default)]
struct CsBakArgs { off: u32, n: u32, dir: u32, pad: u32 }
/// Batched tail conv-state save/restore (`k_loopcd_cs_b`)
#[repr(C)] #[derive(Clone, Copy)]
struct CsBakBArgs {
    n: u32, dir: u32, ntok: u32, pad: u32,
    cs_off: [u32; 64],
    bak_off: [u32; 64],
}
impl Default for CsBakBArgs {
    fn default() -> Self {
        Self { n: 0, dir: 0, ntok: 0, pad: 0, cs_off: [0; 64], bak_off: [0; 64] }
    }
}
/// --loop-cd (prefill): one float row gathered out of a per-token vector into a decode vector
#[repr(C)] #[derive(Clone, Copy, Default)]
struct RowCopyArgs { dst: u32, src: u32, n: u32, pad: u32 }
/// --loop-cd (prefill): the tail slots' K/V row at the prefill's last position, saved and restored
#[repr(C)] #[derive(Clone, Copy, Default)]
struct KvBakArgs { n: u32, dir: u32, stride: u32, nu: u32, src: [u32; 24], dst: [u32; 24] }
/// the same row through a page table (`k_loopcd_kv_paged`): pool at 3, backup at 8, table at 9
#[repr(C)] #[derive(Clone, Copy, Default)]
struct KvBakPagedArgs { n: u32, dir: u32, n_pages: u32, pt_wrap: u32, pos: u32, pad: [u32; 3], slot: [u32; 24], dst: [u32; 24] }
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
struct QxSeg { w_lo: u32, w_hi: u32, row_bytes: u32, wtype: u32, nrows: u32, k: u32, tile_start: u32, out_off: u32, ldo: u32, wsrc: u32, q_off: u32, s_off: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct QxArgs { nseg: u32, t: u32, q_off: u32, s_off: u32, seg: [QxSeg; 10] }
/// f32 arena rows -> int8 rows + one fp32 scale per 32 values (k_quant8)
#[repr(C)] #[derive(Clone, Copy, Default)]
struct QuantArgs { src_off: u32, src_stride: u32, rows: u32, k: u32, dst_off: u32, dst_stride: u32, s_off: u32, s_stride: u32 }
/// f32 rows of the arena -> fp16 rows of a separate buffer (k_f32_to_f16: the destination is its own buffer slot)
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct F2HArgs { pub src_off: u32, pub dst_off: u32, pub k: u32, pub rows: u32, pub src_stride: u32, pub dst_stride: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct CtrlBJob { pub u_off: u32, pub m_off: u32, pub g_off: u32, pub f_off: u32, pub out_off: u32, pub norm_w: u32, pub h_off: i32, pub nof32: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct CtrlBArgs { pub n: u32, pub pad: [u32; 3], pub job: [CtrlBJob; 4] }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct GemmArgs { nseg: u32, t: u32, pad: [u32; 2], seg: [GSeg; 10] }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct MoeGemmArgs {
    w_lo: u32, w_hi: u32, expert_bytes: u32, row_bytes: u32, wtype: u32, nrows: u32, k: u32, x_off: u32,
    gather: u32, perm_off: u32, tiles_off: u32, ntiles_off: u32, out_off: u32, ldo: u32, situ: u32, pad: u32,
    beta: f32, lbeta: f32, pad2: [f32; 2],
}
#[repr(C)] #[derive(Clone, Copy, Default)]
pub(crate) struct TopkBArgs { pub logits_off: u32, pub bias_off: u32, pub sel_off: u32, pub t: u32, pub wscale: f32, pub topk: u32, pub pad: [u32; 2] }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct RouteArgs { sel_off: u32, t: u32, perm_off: u32, inv_off: u32, tiles_off: u32, ntiles_off: u32, tile: u32, topk: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct MoeCombArgs { yd_off: u32, inv_off: u32, sel_off: u32, out_off: u32, topk: u32 }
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
                   rp_off: u32, sink_off: u32, gate_off: u32, out_off: u32, relbias_w: u32, ghalf: u32, kpos0: i32, pad: u32,
                   /// K/V reader pass: rows at positions >= `p0_2` come from the chunk scratch at `k2`/`v2`
                   /// (`kv_t` elements into the activation arena) with stride `cap2`; `cap2 == 0` disables it.
                   /// See docs/loop-kv.md.
                   k2: u32, v2: u32, cap2: u32, p0_2: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct KvCopyArgs { n: u32, pos0: u32, ring_k: u32, ring_v: u32, cap: u32, sk_off: u32, sv_off: u32, scap: u32, kpos0: i32, to_ring: u32, pad: [u32; 2] }

/// batch (prefill) arena: per-token activation arrays [T][dim], f32 offsets into the same arena buffer
#[derive(Clone, Copy, Default)]
pub struct BArena {
    vec0: u32, q: u32, gate: u32, k: u32, v: u32, rel: u32, sink: u32, kdyn: u32, vdyn: u32, qp: u32, rp: u32, attn_g: u32,
    inp: [u32; 3], msg: [u32; 4], cin: [u32; 3], fin: u32, finc: u32, ctrlg: [u32; 4],
    cat_u: [u32; 4], cat_m: [u32; 4], gain_o: [u32; 4], forget_o: [u32; 4],
    sk: u32, sv: u32,
    wo_y: u32, ffn_y: u32, rlog: u32, sel: u32, perm: u32, inv: u32, tiles: u32, ntiles: u32,
    tiles_gu: u32, ntiles_gu: u32, act: u32, yd: u32, end: u32,
    /// start of Phase 1/2 scratch (dead after all layers complete -> reused for batched LM-head logits)
    phase_base: u32,
    /// contiguous free scratch inside Phase 1 during attention (`cat_u[0]..wo_y_end`) for decode split-K partials
    attn_part_off: u32,
    attn_part_floats: u32,
    /// tokens this layout was sized for (0: no batch arena allocated)
    cap: usize,
}
impl BArena {
    /// offsets for a batch of up to `t` tokens.
    fn new(start: u32, t: usize, kvb: usize) -> BArena {
        let mut o = start;
        let align = |n: usize| ((n + 63) / 64 * 64) as u32;
        let mut b = BArena { cap: t, ..Default::default() };

        // Persistent across Phase 1 (Attention) and Phase 2 (FFN/MoE) within a layer:
        let take_p = |o: &mut u32, n: usize| { let r = *o; *o += align(n); r };
        b.vec0 = take_p(&mut o, B_NVEC * t * E);
        for i in 0..4 { b.msg[i] = take_p(&mut o, t * E); }
        // `cat_m[3]` is written alongside `msg[0..4]` before Phase 1 and read in Phase 2.
        b.cat_m[3] = take_p(&mut o, t * E);
        // sliding-window K/V scratch of the batch (also reused by packed --loop-cd snapshot)
        b.sk = take_p(&mut o, NKV * (EXT + t + 2 * KGUARD) * HD * kvb / 4);
        b.sv = take_p(&mut o, NKV * (EXT + t + 2 * KGUARD) * HD * kvb / 4);

        let phase_base = o;
        b.phase_base = phase_base;

        // Phase 1 (Attention): dead as soon as `k_postconv_b` writes `mid` into `b.vec0`.
        let mut o1 = phase_base;
        b.q = take_p(&mut o1, t * NH * HD);
        b.gate = take_p(&mut o1, t * NH * HD);
        b.k = take_p(&mut o1, t * NKV * HD);
        b.v = take_p(&mut o1, t * NKV * HD);
        b.rel = take_p(&mut o1, t * NH * NREL);
        b.sink = take_p(&mut o1, t * NH);
        b.kdyn = take_p(&mut o1, t * 32);
        b.vdyn = take_p(&mut o1, t * 32);
        b.qp = take_p(&mut o1, t * NH * HD);
        b.rp = take_p(&mut o1, t * NH * NREL);
        b.attn_g = take_p(&mut o1, t * NH * HD);
        for i in 0..3 { b.inp[i] = take_p(&mut o1, t * E); }
        for i in 0..3 { b.cin[i] = take_p(&mut o1, t * E); }
        for i in 0..3 {
            b.cat_u[i] = take_p(&mut o1, t * E);
            b.cat_m[i] = take_p(&mut o1, t * E);
            b.gain_o[i] = take_p(&mut o1, t * E);
            b.forget_o[i] = take_p(&mut o1, t * E);
            b.ctrlg[i] = take_p(&mut o1, t * 64);
        }
        b.wo_y = take_p(&mut o1, t * E);
        b.attn_part_off = b.cat_u[0];
        b.attn_part_floats = o1 - b.cat_u[0];

        // Phase 2 (FFN / MoE): aliased cleanly over Phase 1 scratch (`mid` lives in `b.vec0`, `msg[3]` & `cat_m[3]` in persistent).
        let mut o2 = phase_base;
        b.fin = take_p(&mut o2, t * E);
        b.finc = take_p(&mut o2, t * E);
        b.cat_u[3] = take_p(&mut o2, t * E);
        b.gain_o[3] = take_p(&mut o2, t * E);
        b.forget_o[3] = take_p(&mut o2, t * E);
        b.ctrlg[3] = take_p(&mut o2, t * 64);
        b.ffn_y = take_p(&mut o2, t * E);
        b.rlog = take_p(&mut o2, t * NEXP);
        b.sel = take_p(&mut o2, t * 16);
        b.perm = take_p(&mut o2, t * TOPK);
        b.inv = take_p(&mut o2, t * TOPK);
        b.tiles = take_p(&mut o2, (t * TOPK / 32 + NEXP + 1) * 4);
        b.ntiles = take_p(&mut o2, 64);
        // the gate+up consumer reads 64-assignment tiles when it runs k_moe_gemm_q10; down keeps the 32-wide list
        b.tiles_gu = take_p(&mut o2, (t * TOPK / 64 + NEXP + 1) * 4);
        b.ntiles_gu = take_p(&mut o2, 64);
        b.act = take_p(&mut o2, t * TOPK * FF);
        b.yd = take_p(&mut o2, t * TOPK * E);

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
    // The port places weights itself (VRAM + pinned-host overflow), so offsets/addresses come from
    // the tier plan; without a plan the tensor's offset in the mapped file is used.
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
    pub cat: [u32; 4], pub fin: u32, pub finc: u32, pub fout: u32, pub fout2: u32, pub rlog: u32, pub sel: u32, pub sel_log: u32, pub act: u32, pub part: u32, pub amax: u32, pub batch_stride: u32, pub logits: u32, pub vocab_pad: u32, pub total: u32,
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
        let amax = take(2 * 256);
        let part = take(NH * max_split * (HD + 2));
        let batch_stride = part + ((NH * BATCH_MAX_SPLIT * (HD + 2) + 63) / 64 * 64) as u32;
        let logits = take(vocab_pad);
        Arena { q, gate, k, v, rel, sink, kdyn, vdyn, attn_g, inp, msg, cin, ctrlg, ssp, cat, fin, finc, fout, fout2, rlog, sel, sel_log, act, part, amax, batch_stride, logits, vocab_pad: vocab_pad as u32, total: o }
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
}

/// Dev-only in-stream activation probe collector (`inkling probe`). `None` in production = 0 overhead.
pub struct ProbeCollector {
    pub taps: Vec<String>,
    pub execs: Vec<usize>,
    pub stage: Buf,
    /// (tap, exec, stage_float_off, dim, rows); rows is the token count of the flush (1 for a decode step,
    /// the prefill chunk size otherwise) and every record in one flush carries the same value
    pub step_records: Vec<(String, usize, usize, usize, usize)>,
    pub cursor: usize,
    pub captured: std::collections::HashMap<String, Vec<f32>>,
    /// token ids of the captured rows, in capture order (prompt rows first for a `both` capture)
    pub tokens: Vec<u32>,
    /// `(first_row, rows)` per captured sample; a single `-p` run is `[(0, n_tokens)]`
    pub samples: Vec<(usize, usize)>,
    pub n_tokens: usize,
    /// rows (tokens) the stage was sized for: `execs * taps * max_dim` floats per row
    pub rows_cap: usize,
    /// false skips recording (e.g. during prefill of a `mode: "decode"` capture)
    pub enabled: bool,
    /// when true, prefill records only the last token of the final chunk (1 row/prompt)
    pub last_only: bool,
}

impl ProbeCollector {
    /// `rows_cap` is the number of tokens one flush may hold (1 for a decode-only capture, the prefill
    /// chunk for a teacher-forced capture). Stage bytes = `rows_cap * execs * taps * max(dim) * 4`.
    pub fn new(gpu: &Gpu, taps: Vec<String>, execs: Vec<usize>, rows_cap: usize) -> Self {
        let max_dim = taps.iter().map(|t| probe_tap_dim(t)).max().unwrap_or(E);
        let cap_floats = (rows_cap.max(1) * execs.len().max(1) * taps.len().max(1) * max_dim).max(65536);
        let mut captured = std::collections::HashMap::new();
        for t in &taps {
            captured.insert(t.clone(), Vec::new());
        }
        Self {
            taps,
            execs,
            stage: gpu.buffer(cap_floats * 4),
            step_records: Vec::new(),
            cursor: 0,
            captured,
            tokens: Vec::new(),
            samples: Vec::new(),
            n_tokens: 0,
            rows_cap: rows_cap.max(1),
            enabled: true,
            last_only: false,
        }
    }

    #[inline]
    pub fn wants(&self, tap: &str, exec: usize) -> bool {
        self.enabled && self.execs.contains(&exec) && self.taps.iter().any(|t| t == tap)
    }

    #[inline]
    pub fn stage_floats(&self) -> usize { self.stage.length() / 4 }

    pub fn begin_step(&mut self) {
        self.step_records.clear();
        self.cursor = 0;
    }

    /// Flush all tapped rows from the completed GPU step/chunk into per-tap host arrays in `execs` order.
    /// The arrays stay `[tokens, execs, dim]` across flushes, so decode steps and prefill chunks append.
    pub fn finish_step(&mut self, ids: &[u32]) {
        if self.cursor == 0 { return; }
        let rows = self.step_records[0].4;
        assert!(self.step_records.iter().all(|r| r.4 == rows), "probe flush mixes row counts");
        assert_eq!(ids.len(), rows, "probe flush ids/rows mismatch");
        if std::env::var_os("INK_PROBE_DEBUG").is_some() {
            eprintln!("[probe] flush rows {rows} cursor {} records {:?}", self.cursor,
                      self.step_records.iter().map(|r| (&r.0, r.1, r.2, r.3, r.4)).collect::<Vec<_>>());
        }
        let raw = self.stage.read_range::<f32>(0, self.cursor);
        // the stage is appended in record order (per exec), the host array is [row][exec][dim]:
        // rebuild the transposition here, padding taps that did not fire (e.g. ctrl_g on non-loop execs)
        let recs = std::mem::take(&mut self.step_records);
        let execs = self.execs.clone();
        let taps = self.taps.clone();
        for tap in &taps {
            let dim = probe_tap_dim(tap);
            let dst = self.captured.get_mut(tap).unwrap();
            dst.extend_from_slice(&probe_rows_for(&raw, &recs, tap, dim, &execs, rows));
        }
        self.n_tokens += rows;
        self.tokens.extend_from_slice(ids);
        self.step_records.clear();
        self.cursor = 0;
    }
}

/// `[rows][execs][dim]` for one tap from a staged flush, whose append order is `[exec][row][dim]`.
/// A tap that did not fire at an exec (e.g. `ctrl_g` outside the loop passes) is padded with zeros.
fn probe_rows_for(raw: &[f32], recs: &[(String, usize, usize, usize, usize)], tap: &str, dim: usize,
                  execs: &[usize], rows: usize) -> Vec<f32> {
    let at: std::collections::HashMap<(&str, usize), (usize, usize)> =
        recs.iter().map(|r| ((r.0.as_str(), r.1), (r.2, r.3))).collect();
    let mut out = Vec::with_capacity(rows * execs.len() * dim);
    for r in 0..rows {
        for &ex in execs {
            match at.get(&(tap, ex)) {
                Some(&(off, d)) => {
                    assert_eq!(d, dim, "probe tap {tap} dim {d} != {dim}");
                    let s = off + r * dim;
                    out.extend_from_slice(&raw[s..s + dim]);
                }
                None => out.resize(out.len() + dim, 0.0),
            }
        }
    }
    out
}

/// `probe_tap_dim` for a tap name the engine does not record: the spec parser rejects it instead of
/// capturing an all-zero array that looks valid (`probe_io` cannot tell a missing tap from a real one).
pub fn probe_tap_known(tap: &str) -> bool {
    matches!(tap, "res_post_attn" | "res_post_ffn" | "mix_in" | "ffn_in" | "ffn_y" | "head_in"
                  | "ctrl_g" | "ctrl_g0" | "ctrl_g1" | "ctrl_g2" | "ctrl_g3"
                  | "rlog" | "sel" | "gate" | "attn_z" | "q" | "k" | "v" | "sink")
}

pub fn probe_tap_dim(tap: &str) -> usize {
    match tap {
        "res_post_attn" | "res_post_ffn" | "mix_in" | "ffn_in" | "ffn_y" | "head_in" => E,
        "ctrl_g" | "ctrl_g0" | "ctrl_g1" | "ctrl_g2" | "ctrl_g3" => 64,
        "rlog" => NEXP,
        "sel" => 2 * TOPK,
        "gate" | "attn_z" | "q" => NH * HD,
        "rel" => NH * NREL,
        "k" | "v" => NKV * HD,
        "sink" => NH,
        _ => E,
    }
}

pub struct Engine {
    pub g: Gguf,
    pub gpu: Gpu,
    pub(crate) w: Buf, pub pb: Buf, pub cs: Buf, pub toks: Buf, pub(crate) ctr: Buf,
    /// expert weights that did not fit in VRAM (pinned host memory, read over PCIe by the MoE kernels)
    pub whost: Buf,
    /// CPU expert FFN for the host-tiered experts (`None` when INK_CPU_MOE=0 or the CPU lacks AVX2)
    pub cpu_moe: std::cell::RefCell<Option<crate::cpu_moe::CpuMoe>>,
    /// Async double-buffered outer-layer MoE weight streaming over `Gpu::w_stream` (`None` when all
    /// outer MoE layers are VRAM-resident or `INK_NO_WEIGHT_STREAM=1`)
    pub weight_stream: Option<crate::wstream::WeightStream>,
    /// True while the current forward pass is actively streaming host-tiered outer MoE layers
    wstream_active: Cell<bool>,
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
    /// initial `per_loop` slot mapping (when loaded as `per_loop`, lets `set_loop_kv_probe` sweep plans in 1 load)
    base_slot_kind: Vec<(bool, usize)>,
    /// `INK_LOOP_KV`: per-layer loop K/V sharing policy (docs/loop-kv.md)
    pub loop_kv: LoopKvPlan,
    /// active sliding-window size in tokens (`128..=EXT`, multiple of 32; default `EXT = 1024`)
    pub swa_win: usize,
    /// Per-slot SWA window override for 1-load `kv-atlas` probes (default `[swa_win; N_SLOT]`).
    pub swa_win_probe: [u32; N_SLOT],
    /// Per-slot `(k_bits, v_bits)` fake-quant override on fp16 paged pools (`0 = fp16`, `2|3|4|8`).
    pub kv_qbits_probe: [(u8, u8); N_SLOT],
    /// per execution slot: true when this pass owns the K/V rows it addresses (false = reader)
    pub kv_writes: Vec<bool>,
    /// distinct K/V rows of each kind (the buffers and page pools are sized by these)
    pub kv_n_swa: usize, pub kv_n_full: usize,
    tier: Option<Tier>,
    /// `--kv-disk` with `INK_PAGED_KV=1`: the full-attention pages that are not resident, and the staging
    /// pool a step streams them into
    pgd: RefCell<Option<PgDiskState>>,
    /// paged sparse full-attention (`--sparse-topk K`): always-resident Platonic E8 summaries + selection scratch
    sparse: RefCell<Option<SparseState>>,
    /// host-pinned page-set lists of the paged readers (`[slot][list_stride]` u32)
    page_sets: Option<Buf>,
    /// u32 stride per slot in `page_sets` (sized for both dense hole lists and per-KV-group E8 lists/prefetch)
    page_set_stride: usize,
    /// host-pinned `SharedPageDesc` buffer for multi-query shared-pid batched decode attention
    shared_read_buf: RefCell<Option<Buf>>,
    /// `INK_PF_LISTED=1` (or [`Engine::set_prefill_listed`]): every paged prefill's full-attention
    /// layers read their identity page list through the listed instantiation (a differential of the
    /// contiguous one: bit-identical). Full attention only: its list grows at the end, so a forced list
    /// cannot be seen shifting under an in-flight chunk (see `prefill_page_set`).
    pf_listed: std::cell::Cell<bool>,
    /// attention launches that read a page set (a differential of the listed instantiation's use)
    pub listed_prefills: std::cell::Cell<usize>,
    /// lossless speculative verification & 48-slot CS rollback scratch (allocated lazily on first verify)
    spec: RefCell<Option<SpecScratch>>,
    /// optional native GPU DSpark block-8 drafter (`--dspark <gguf>`)
    pub dspark: RefCell<Option<crate::dspark::DsparkEngine>>,
    /// device scratch `[4, cap, E]` f32 for capturing DSpark target visits `[5, 23, 41, 48]`
    dspark_taps: RefCell<Option<crate::dspark::DsparkTapBuf>>,
    /// optional `.qualia` (`QUALIA02`) steering tables (`--qualia <path>`)
    qualia_biases: RefCell<Option<crate::qualia::QualiaBiases>>,
    qualia_gates: RefCell<Option<crate::qualia::QualiaGates>>,
    qualia_lowranks: RefCell<Option<crate::qualia::QualiaLowRanks>>,
    qualia_logits: RefCell<Option<crate::qualia::QualiaLogits>>,
    /// Diagnostic FNV-1a fingerprint of loaded `.qualia` cartridge(s) (0 = base model; never gates KV/.ikv caches)
    qualia_fp: std::cell::Cell<u64>,
    /// Applied `.qualia` records retained for `CpuModel` parity under `--cpu-offload`
    qualia_ternary: RefCell<Vec<crate::qualia::TernaryEdit>>,
    qualia_gains: RefCell<Vec<crate::qualia::GainEdit>>,
    qualia_bias_edits: RefCell<Vec<crate::qualia::BiasEdit>>,
    qualia_gates_src: RefCell<Vec<crate::qualia::Gate>>,
    qualia_ctrlscales: RefCell<Vec<crate::qualia::CtrlScale>>,
    qualia_lowranks_src: RefCell<Vec<crate::qualia::LowRank>>,
    qualia_logits_src: RefCell<Vec<crate::qualia::LogitBias>>,
    /// True while encoding multi-stream packed prefill / unified gigadecode (`encode_prefill_packed_ex`)
    in_packed: std::cell::Cell<bool>,
    /// True while encoding `--loop-cd` contrast tail passes (skips `BIAS_FLAG_NO_CD_TAIL` biases)
    in_cd_tail: std::cell::Cell<bool>,
    /// When `verify_batch_multi_wide` captured full target logits directly in `self.act` (`BArena`),
    /// stores `(logits_off_floats, row_stride_floats, total_ntok)` so `Engine::batch_logits(slot)` reads zero-copy.
    wide_logits_view: std::cell::Cell<Option<(usize, usize, usize)>>,
    /// When `verify_batch_multi_wide` extracted compact GPU top-K (`k_topk_logits_b`, 256 floats/row)
    /// directly in `self.act`, stores `(topk_base_off_floats, total_ntok)`.
    wide_topk_view: std::cell::Cell<Option<(usize, usize)>>,
    /// Dev-only mechinterp probe collector (`inkling probe`, `None` in production = 0 overhead)
    pub probe: RefCell<Option<ProbeCollector>>,
    /// Dev-only router logit capture for `routes --scores` (`None` in production = 0 overhead)
    pub route_logits_buf: RefCell<Option<Buf>>,
    /// `--logits-dump`: per-stream `k_logit_stats` rows of one batched step (`None` in production)
    logit_stats: RefCell<Option<Buf>>,
    /// special token IDs for `<|content_thinking|>` gating of `BIAS_FLAG_THINK_ONLY` biases
    pub(crate) tok_think_open: Option<u32>,
    pub(crate) tok_think_close: Vec<u32>,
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
    pub(crate) tok_embd: QW, pub(crate) tok_embd_host: bool, pub(crate) tok_norm: u32, pub(crate) output: QW, pub(crate) output_norm: u32, pub(crate) output_res_query: u32,
    pub ar: Arena,
    pub kv8: bool, pub kv_host: bool, pub full_fmt: crate::kivi::KvFmt, pub swa_fmt: crate::kivi::KvFmt, pub(crate) kvb: usize, ba: std::cell::Cell<BArena>, pub chunk: usize,
    /// reusable fp16 chunk staging `[2][chunk][NKV][HD]` for lossless KIVI prefill sealing (2 MiB at chunk=512)
    kivi_chunk_tmp: RefCell<Option<Buf>>,
    /// active `tail_pos0` override during `--spec-loop` draft rounds crossing a 32-token page boundary
    kivi_tail_pos0_override: Cell<Option<usize>>,
    /// dense sliding-window ring capacity: `EXT` (one window), or `EXT + chunk` when a loop pass reads
    /// a cache its owner already wrote in the same prefill chunk, so the owner's chunk cannot clobber
    /// the window the reader still needs (`INK_LOOP_KV=l02`, docs/loop-kv.md)
    pub swa_ring: usize,
    pf_legacy: bool, pf_f16: bool,
    /// Opt-in `--prefill-fast`: runs prompt chunks outside the trailing 512-token exact window
    /// with MoE top-6 + 256-token SWA window (~1.18x prefill, KLD < 0.01, exact decode/tail).
    pub pf_fast: std::cell::Cell<bool>,
    pub pf_cheat: std::cell::Cell<bool>,
    pub skip: std::cell::Cell<u32>,
    pub stop: std::cell::Cell<usize>, done: std::cell::Cell<usize>, pub last_out: std::cell::Cell<usize>, pub last_mid: std::cell::Cell<usize>,
    /// `--loop-cd <alpha>`: loop-wise contrastive decoding on prefill's last token and decode steps
    /// (default `DEFAULT_LOOP_CD`, 0 = off), and which loop pass the contrast snapshot is taken at.
    /// Shaping (`softcap`) stays where it was: it is monotone, so capping the contrasted logits is the
    /// same as capping both sides.
    pub loop_cd: std::cell::Cell<f32>, pub loop_cd_pass: std::cell::Cell<usize>,
    /// --loop-cd: the contrast tail's own copy of the tail slots' conv state (see `contrast_logits`)
    cs_bak: Buf,
    /// Lazy Soft-APC LoopCD: per-stream saved early-pass hidden state `[streams][4][E]` f32 (`36 KiB/stream`)
    cd_snap_buf: Buf,
    /// Lazy Soft-APC LoopCD: host-pinned `[MAX_BATCH]` u32 `|V_head|` counts
    vhead_cnt_buf: Buf,
    /// 60-CU parallel exact Top-K scratch (`MAX_BATCH * 1536` u32s = 384 KiB VRAM)
    vhead_topk_buf: Buf,
    /// True while running a post-real-tail Read-Only Contrast Coda (reads `cs_bak`, skips KV & CS writes)
    ro_cd_tail: std::cell::Cell<bool>,
    /// True during Lazy LoopCD CB #1 so tail layers stay cached in `wstream` for CB #2
    lazy_cd_p1_active: std::cell::Cell<bool>,
    /// Lazy Soft-APC telemetry: `(streams_skipped_khead_le_1, streams_ran_coda_khead_gt_1)`
    lazy_cd_skips: std::cell::Cell<u64>,
    lazy_cd_runs: std::cell::Cell<u64>,
    /// --loop-cd (prefill): the same for the tail slots' K/V row at the prefill's last position
    kv_bak: Buf,
    /// INK_LOOP_KV: owner rows a reader pass overwrites at the current position (decode only)
    loop_kv_bak: Buf,
    /// INK_LOOP_KV `l02` packed prefill: the owner's chunk rows, sized to the largest packed batch seen
    packed_kv_bak: RefCell<Option<Buf>>, packed_kv_bak_bytes: std::cell::Cell<usize>,
    /// INK_LOOP_KV `l02` verify: the late reader's own rows for the block (the owner's rows stay in the pool)
    verify_loopkv_scratch: Buf,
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
    /// phase 3c / unified gigadecode: 4-slot VRAM metadata ring (`u32[]`) async-copied from pinned host staging
    packed_meta: std::cell::RefCell<[Option<Buf>; 4]>,
    packed_meta_host: std::cell::RefCell<[Option<Buf>; 4]>,
    packed_meta_slot: std::cell::Cell<usize>,
    /// pinned host ring buffer for wide (>8 stream) `AttnTok` descriptors in packed decode attention
    packed_attn_tok_ring: std::cell::RefCell<Option<Buf>>,
    packed_attn_tok_cur: std::cell::Cell<usize>,
    /// multimodal vision embedding overrides per stream (`pos -> [f32; E]`), bypassing `tok_embd` + `tok_norm`
    embd_overrides: RefCell<Vec<std::collections::HashMap<usize, Vec<f32>>>>,
    /// lazy GPU staging buffers `(embds_f32, rows_u32)` for `k_embed_override` (0 VRAM when unused)
    embd_ovr_buf: RefCell<Option<(Buf, Buf)>>,
    /// staging buffer for batched latent-input injection (`Engine::step_batch_latent`)
    latent_buf: RefCell<Option<Buf>>,
    pub max_ctx: usize,
    /// independent sequences this engine is sized for; `run`/`bench` always use stream 0
    pub streams: usize,
    pub n_vocab: usize,
    /// GGUF `tokenizer.ggml.padding_token_id` (checked once at load; no fallback).
    pub pad_tok: u32,
    /// GGUF `rope.dimension_count`: must be 0 (NoPE) for page sharing / relocation
    pub rope_dim: u64,
    pub(crate) eps: f32, pub(crate) log_alpha: f32, pub(crate) log_floor: f32, pub situ_beta: f32, pub situ_lbeta: f32, pub(crate) wscale: f32, pub softcap: f32,
}

/// Panic-safe RAII guard for `Engine::in_cd_tail`.
pub(super) struct CdTailGuard<'a>(&'a Engine, bool);
impl Drop for CdTailGuard<'_> {
    fn drop(&mut self) {
        self.0.in_cd_tail.set(self.1);
    }
}

/// Panic-safe RAII guard for Read-Only Contrast Coda (`in_cd_tail = true`, `ro_cd_tail = true`).
pub(super) struct RoCdTailGuard<'a>(&'a Engine, bool, bool);
impl Drop for RoCdTailGuard<'_> {
    fn drop(&mut self) {
        self.0.in_cd_tail.set(self.1);
        self.0.ro_cd_tail.set(self.2);
    }
}

pub(super) struct LazyCdP1Guard<'a>(&'a Engine, bool);
impl Drop for LazyCdP1Guard<'_> {
    fn drop(&mut self) {
        self.0.lazy_cd_p1_active.set(self.1);
    }
}

/// Panic-safe RAII guard for `Engine::wstream_active` (restores prior value on scope exit/panic).
pub(super) struct WstreamGuard<'a>(&'a Engine, bool);
impl Drop for WstreamGuard<'_> {
    fn drop(&mut self) {
        self.0.wstream_active.set(self.1);
    }
}

/// `#define XQ_MAX 4096` in `src/hip_dec.hip`. `k_mv` stages a Q8_0 segment's activation vector as int8
/// in one `__shared__ signed char xq[XQ_MAX]` per workgroup (`quant_x_i8`), so a Q8_0 segment longer than
/// this writes past that array -- and nothing in the kernel checks. `xq_max_matches_the_kernel` keeps the
/// two numbers together.
pub(crate) const XQ_MAX: usize = 4096;

/// one `k_mv` segment has to fit the int8 activation staging buffer (see `XQ_MAX`)
fn check_mv_segment(role: &str, ty: u32, k: usize) {
    assert!(ty != T_Q8_0 || k <= XQ_MAX,
        "{role}: a Q8_0 k_mv segment of K = {k} exceeds XQ_MAX = {XQ_MAX}, the int8 activation staging \
         buffer in src/hip_dec.hip (quant_x_i8), and k_mv would write past it. Split the segment, or raise \
         XQ_MAX in both files.");
}

pub fn slot_of(pass: usize, ip: usize) -> usize {
    if pass == 0 || !(LOOP_START..LOOP_END).contains(&ip) { ip } else { N_PHYS + (pass - 1) * (LOOP_END - LOOP_START) + (ip - LOOP_START) }
}

/// K/V row layout of the 48 execution slots: (is sliding-window, row index among its kind) per slot,
/// whether the slot owns its rows, and the number of distinct rows of each kind. Reader slots alias
/// their group owner's `(kind, index)`, so `kv_slot`, `paged_geometry` and the page pools see one
/// row, while `cs_off` and the `.qualia`/probe slot ids keep one per execution.
pub fn kv_slot_layout(swa_phys: &[bool], plan: LoopKvPlan) -> (Vec<(bool, usize)>, Vec<bool>, usize, usize) {
    let pass_ip = |s: usize| if s < N_PHYS { (0usize, s) } else {
        let k = s - N_PHYS;
        (1 + k / (LOOP_END - LOOP_START), LOOP_START + k % (LOOP_END - LOOP_START))
    };
    let owner_slot = |s: usize| {
        let (pass, ip) = pass_ip(s);
        let owner = if (LOOP_START..LOOP_END).contains(&ip) { plan.owner(pass, ip) } else { pass };
        slot_of(owner, ip)
    };
    let mut kind = vec![(false, 0usize); N_SLOT];
    let mut writes = vec![true; N_SLOT];
    let (mut n_swa, mut n_full) = (0usize, 0usize);
    for s in 0..N_SLOT {
        if owner_slot(s) != s { continue; }
        let (_, ip) = pass_ip(s);
        if swa_phys[ip] { kind[s] = (true, n_swa); n_swa += 1; } else { kind[s] = (false, n_full); n_full += 1; }
    }
    for s in 0..N_SLOT {
        let o = owner_slot(s);
        kind[s] = kind[o];
        writes[s] = o == s;
    }
    (kind, writes, n_swa, n_full)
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
    /// optional explicit full-attention KV format override (`Kivi64`, `Kivi72`, `Kv8`, `Fp16`)
    pub full_fmt: Option<crate::kivi::KvFmt>,
    /// optional explicit SWA KV format override (`Kivi64`, `Kivi72`, `Kv8`, `Fp16`)
    pub swa_fmt: Option<crate::kivi::KvFmt>,
    /// optional sliding-window size override (`128..=1024`, multiple of 32; `None` = env/CLI/default 1024)
    pub swa_window: Option<usize>,
    /// paged sparse full-attention configuration (`top_k > 0` enables Platonic E8 page selection + disk-tier skipping)
    pub sparse: crate::sparse::SparseCfg,
    /// offload paged full-attention K/V pool to zero-copy pinned Host RAM (`--kv-host` / `INK_KV_HOST=1`)
    pub kv_host: bool,
    /// optional pinned Host-RAM budget in MiB for `--kv-host` in page-budgeted mode (default 2048 MiB)
    pub kv_host_mib: Option<usize>,
    /// optional VRAM hot-page cache lines per full slot for `--kv-host --sparse-topk` (`Some(0)` disables; `None` = auto)
    pub kv_host_cache_pages: Option<usize>,
    /// independent sequences: per-sequence page tables, conv state and token rows
    pub streams: usize,
    /// optional Phase 3c page budget for multi-stream serving (`None` = fixed `streams * max_ctx`)
    pub page_budget: Option<crate::paged::PageBudget>,
    /// extra VRAM bytes withheld from `page_budget` (e.g. for `--dspark` weights + draft KV)
    pub extra_reserve_bytes: usize,
    /// optional minimum outer MoE layers to spill to pinned Host RAM for async SDMA weight streaming
    pub weight_stream_layers: usize,
}

impl Default for LoadOpts {
    fn default() -> Self {
        LoadOpts {
            max_ctx: 4096,
            kv8: false,
            full_fmt: None,
            swa_fmt: None,
            swa_window: None,
            sparse: crate::sparse::SparseCfg::default(),
            kv_host: false,
            kv_host_mib: None,
            kv_host_cache_pages: None,
            streams: 1,
            page_budget: None,
            extra_reserve_bytes: 0,
            weight_stream_layers: 0,
        }
    }
}

fn env_sparse_cfg() -> crate::sparse::SparseCfg {
    let top_k = SPARSE_TOPK.load(std::sync::atomic::Ordering::Relaxed)
        .max(std::env::var("INK_SPARSE_TOPK").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    let prefetch_k = SPARSE_PREFETCH_K.load(std::sync::atomic::Ordering::Relaxed)
        .max(std::env::var("INK_SPARSE_PREFETCH_K").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    let recent_pages = std::env::var("INK_SPARSE_RECENT").ok().and_then(|v| v.parse().ok())
        .unwrap_or_else(|| SPARSE_RECENT.load(std::sync::atomic::Ordering::Relaxed));
    crate::sparse::SparseCfg { top_k, prefetch_k, sink_pages: crate::sparse::DEFAULT_SINK_PAGES, recent_pages }
}

impl Engine {
    #[inline]
    pub fn slot_fmt(&self, swa: bool) -> crate::kivi::KvFmt { if swa { self.swa_fmt } else { self.full_fmt } }
    #[inline]
    pub fn kind_fmt(&self, kind: usize) -> crate::kivi::KvFmt { if kind == 0 { self.swa_fmt } else { self.full_fmt } }
    #[inline]
    pub fn slot_kivi(&self, swa: bool) -> bool { self.slot_fmt(swa).is_kivi() }
    #[inline]
    pub fn kind_kivi(&self, kind: usize) -> bool { self.kind_fmt(kind).is_kivi() }
    #[inline]
    pub fn any_kivi(&self) -> bool { self.full_fmt.is_kivi() || self.swa_fmt.is_kivi() }
    #[inline]
    pub fn kivi_bits(&self, swa: bool) -> u32 { self.slot_fmt(swa).kivi_mode_bits(swa) }
    #[inline]
    pub(super) fn assert_stream(&self, seq: usize) {
        assert!(seq < self.streams, "stream {seq} of {}", self.streams);
    }
    #[inline]
    pub(super) fn kivi_tail_pos0(&self, pos: usize) -> u32 {
        self.kivi_tail_pos0_override.get().unwrap_or(pos & !(crate::paged::KV_BLK - 1)) as u32
    }
    pub(super) fn ensure_kivi_chunk_tmp(&self, t: usize) {
        let need = 2 * t.max(self.chunk) * NKV * HD * 2;
        let mut slot = self.kivi_chunk_tmp.borrow_mut();
        if slot.as_ref().map_or(true, |b| b.length() < need) {
            if slot.is_some() { self.gpu.sync(); }
            *slot = Some(self.gpu.buffer(need));
        }
    }
    /// Seal completed logical page `lp` from stream `seq`'s KIVI active `kv8` tail staging into
    /// packed PF-KIVI64 / LS-KIVI72 storage across all KIVI kinds (SWA and/or Full).
    /// `shift_rem`: number of already-written rows in `[32 .. 32 + shift_rem)` to shift down to
    /// `[0 .. shift_rem)` after sealing (0 for single/batched decode; `(pos0 + acc) % 32` for specdec).
    pub(super) fn kivi_seal_tail_on(&self, e: &Enc, seq: usize, lp: usize, shift_rem: usize, parity: usize) {
        if !self.any_kivi() { return; }
        let pg = self.paged.borrow();
        let Some(p) = pg.as_ref() else { return };
        for (_kind, swa) in [(0usize, true), (1usize, false)] {
            if !self.slot_kivi(swa) { continue; }
            let (class, table) = if swa { (&p.swa, &p.seqs[seq].swa) } else { (&p.full, &p.seqs[seq].full) };
            let sa = KiviSealTailArgs {
                n_pages: class.n_pages as u32,
                n_slots: class.n_slots as u32,
                seq: seq as u32,
                pt_wrap: table.wrap,
                lp: lp as u32,
                shift_rem: shift_rem as u32,
                kivi_bits: self.kivi_bits(swa),
                pad0: 0,
            };
            e.buf(&class.buf, 0, 3);
            e.buf(&p.tables[parity], table.off * 4, 8);
            self.go(e, C_KVPREP, "k_kivi_seal_tail", &sa, (class.n_slots, NKV, 2), 128);
            e.unbind(8);
        }
        e.buf(&self.kv_swa.borrow(), 0, 3);
    }
    #[inline]
    pub fn swa_window(&self) -> usize { self.swa_win }
    #[inline]
    pub fn swa_keep_pages(&self) -> usize { crate::paged::swa_keep_pages(self.swa_win) }

    /// Minimum batch size for full-layer async SDMA weight streaming (default `16`, matching
    /// `INK_GEMM_DECODE_MIN`; below 16, `cpu_moe` / active-expert reads + resident ring hits beat
    /// full-layer PCIe DMA by 1.5x-2.6x!).
    #[inline]
    fn wstream_min_ntok() -> usize {
        static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *MIN.get_or_init(|| {
            std::env::var("INK_WEIGHT_STREAM_MIN")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(16)
        })
    }

    #[inline]
    fn wstream_would_activate(&self, ntok: usize) -> bool {
        self.weight_stream.is_some()
            && !env_flag("INK_NO_WEIGHT_STREAM")
            && (env_flag("INK_WEIGHT_STREAM") || ntok >= Self::wstream_min_ntok())
    }

    /// Begin an optional async outer-layer weight-streaming pass (`ntok >= 16` or forced via
    /// `INK_WEIGHT_STREAM=1`). Returns a panic-safe RAII guard that restores `wstream_active`.
    #[must_use]
    pub(super) fn wstream_begin(&self, ntok: usize) -> WstreamGuard<'_> {
        let active = self.wstream_would_activate(ntok);
        let prev = self.wstream_active.replace(active);
        if active {
            if let Some(ws) = self.weight_stream.as_ref() {
                ws.begin_step(&self.gpu);
            }
        }
        WstreamGuard(self, prev)
    }

    /// Activate weight streaming for a tail-only pass (Read-Only Lazy Contrast Coda) without
    /// priming stem layers `0..LOOP_START` (tail layers acquire/hit on demand and wrap cleanly).
    #[must_use]
    pub(super) fn wstream_begin_tail(&self, ntok: usize) -> WstreamGuard<'_> {
        let active = self.wstream_would_activate(ntok);
        let prev = self.wstream_active.replace(active);
        WstreamGuard(self, prev)
    }

    #[inline]
    pub(super) fn wstream_acquire(&self, e: &Enc, ip: usize) -> Option<(usize, Option<u64>, Option<u64>)> {
        let ws = self.weight_stream.as_ref()?;
        if self.wstream_active.get() {
            ws.acquire_layer(&self.gpu, e, ip)
        } else if !env_flag("INK_NO_WEIGHT_STREAM") {
            ws.acquire_resident_only(e, ip)
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn wstream_release(&self, e: &Enc, ip: usize, slot_idx: usize) {
        if let Some(ws) = self.weight_stream.as_ref() {
            if self.wstream_active.get() {
                let wrap_to_tail = !self.ro_cd_tail.get()
                    && (self.in_cd_tail.get() || self.lazy_cd_p1_active.get());
                ws.release_layer(&self.gpu, e, ip, slot_idx, wrap_to_tail);
            } else {
                ws.release_resident_only(e, slot_idx);
            }
        }
    }

    /// Telemetry for async outer-layer weight streaming: `(n_layers, n_slots, dma_bytes, dma_copies, hits)`.
    pub fn weight_stream_stats(&self) -> Option<(usize, usize, u64, u64, u64)> {
        let ws = self.weight_stream.as_ref()?;
        let (bytes, copies, hits) = ws.stats();
        Some((ws.order.len(), ws.slots.len(), bytes, copies, hits))
    }

    pub fn load(path: &str, max_ctx: usize) -> Engine {
        let kv8 = KV8.load(std::sync::atomic::Ordering::Relaxed);
        Engine::load_with_opts(path, LoadOpts { max_ctx, kv8, sparse: env_sparse_cfg(), ..Default::default() })
    }
    /// `kv8`: keep the K/V cache as 8-bit integers with a per-vector scale (half the memory, not exact) instead of fp16
    pub fn load_with(path: &str, max_ctx: usize, kv8: bool) -> Engine {
        Engine::load_with_opts(path, LoadOpts { max_ctx, kv8, sparse: env_sparse_cfg(), ..Default::default() })
    }
    pub fn load_with_opts(path: &str, o: LoadOpts) -> Engine {
        let LoadOpts { max_ctx, kv8: kv8_in, full_fmt: full_fmt_in, swa_fmt: swa_fmt_in, swa_window, sparse, kv_host: kv_host_in, kv_host_mib: kv_host_mib_in, kv_host_cache_pages: kv_host_cache_in, streams, page_budget, extra_reserve_bytes, weight_stream_layers: ws_layers_in } = o;
        let swa_win = validate_swa_window(
            swa_window
                .or_else(|| std::env::var("INK_SWA_WINDOW").ok().and_then(|v| v.parse().ok()))
                .unwrap_or_else(|| SWA_WINDOW.load(std::sync::atomic::Ordering::Relaxed))
        );
        let swa_keep = crate::paged::swa_keep_pages(swa_win);
        let kivi64_flag = KIVI64.load(std::sync::atomic::Ordering::Relaxed) || env_flag("INK_KIVI64");
        let kivi72_flag = KIVI72.load(std::sync::atomic::Ordering::Relaxed) || env_flag("INK_KIVI72");
        let swa_kivi64_flag = SWA_KIVI64.load(std::sync::atomic::Ordering::Relaxed) || env_flag("INK_SWA_KIVI64");
        let swa_kivi72_flag = SWA_KIVI72.load(std::sync::atomic::Ordering::Relaxed) || env_flag("INK_SWA_KIVI72");
        let kv_host = kv_host_in || KV_HOST.load(std::sync::atomic::Ordering::Relaxed) || env_flag("INK_KV_HOST");
        let kv_host_mib = kv_host_mib_in
            .or_else(|| std::env::var("INK_KV_HOST_MIB").ok().and_then(|v| v.parse().ok()))
            .or_else(|| { let m = KV_HOST_MIB.load(std::sync::atomic::Ordering::Relaxed); (m > 0).then_some(m) });

        let base_kv8 = kv8_in || KV8.load(std::sync::atomic::Ordering::Relaxed);
        let full_fmt = full_fmt_in.unwrap_or_else(|| {
            if kivi72_flag { crate::kivi::KvFmt::Kivi72 }
            else if kivi64_flag { crate::kivi::KvFmt::Kivi64 }
            else if base_kv8 { crate::kivi::KvFmt::Kv8 }
            else { crate::kivi::KvFmt::Fp16 }
        });
        let swa_fmt = swa_fmt_in.unwrap_or_else(|| {
            if swa_kivi72_flag { crate::kivi::KvFmt::Kivi72 }
            else if swa_kivi64_flag { crate::kivi::KvFmt::Kivi64 }
            else if kivi72_flag { crate::kivi::KvFmt::Kivi72 }
            else if kivi64_flag { crate::kivi::KvFmt::Kivi64 }
            else if base_kv8 { crate::kivi::KvFmt::Kv8 }
            else { crate::kivi::KvFmt::Fp16 }
        });
        let any_kivi = full_fmt.is_kivi() || swa_fmt.is_kivi();
        // Use the -DKV8 kernel .so whenever neither kind is fp16 (keeps BArena & kv_bak compact).
        // When --swa-kivi64/72 is paired with fp16 Full, keep kv8=false so Full stays exact fp16!
        let kv8 = base_kv8 || (full_fmt != crate::kivi::KvFmt::Fp16 && swa_fmt != crate::kivi::KvFmt::Fp16);
        let sparse = if sparse.enabled() { sparse } else { env_sparse_cfg() };
        assert!(streams >= 1, "an engine serves at least one stream");
        let t0 = std::time::Instant::now();
        let mut g = Gguf::open(path).expect("open gguf");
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
        let paged_mode = page_budget.is_some() || any_kivi || sparse.enabled() || kv_host || env_flag("INK_PAGED_KV");
        if paged_mode {
            assert_eq!(rope_dim, 0,
                "INK_PAGED_KV needs a NoPE model: page rows are relocatable only if K/V carry no position");
            assert_eq!(EXT % crate::paged::KV_BLK, 0, "the sliding window must be a whole number of pages");
            assert_eq!(crate::paged::SWA_PAGES * crate::paged::KV_BLK, EXT + crate::paged::KV_BLK,
                "33 pages = 32 visible + one slack page");
            let fmt_name = |f: crate::kivi::KvFmt| match f {
                crate::kivi::KvFmt::Fp16 => "fp16",
                crate::kivi::KvFmt::Kv8 => "kv8",
                crate::kivi::KvFmt::Kivi64 => "kivi64",
                crate::kivi::KvFmt::Kivi72 => "kivi72",
            };
            let kv_tag = if full_fmt == swa_fmt {
                match full_fmt {
                    crate::kivi::KvFmt::Fp16 => String::new(),
                    crate::kivi::KvFmt::Kv8 => " (kv8 pages)".into(),
                    crate::kivi::KvFmt::Kivi64 => " (all-48 pf-kivi64: 32 KiB/pg)".into(),
                    crate::kivi::KvFmt::Kivi72 => " (all-48 ls-kivi72: 36 KiB/pg)".into(),
                }
            } else {
                format!(" (hybrid {}-full + {}-swa)", fmt_name(full_fmt), fmt_name(swa_fmt))
            };
            let win_tag = if swa_win != EXT { format!(" (swa={swa_win})") } else { String::new() };
            let host_tag = if kv_host { " (full KV on pinned host RAM)" } else { "" };
            let disk_pre = KV_DISK.load(std::sync::atomic::Ordering::Relaxed);
            let in_place_sp = sparse.enabled() && full_fmt.is_kivi() && !disk_pre && !kv_host;
            let sp_tag = if sparse.enabled() {
                if in_place_sp {
                    format!(" (sparse topk={} recent={}, Platonic E8+Stein)", sparse.top_k, sparse.recent_pages)
                } else {
                    format!(" (sparse topk={} recent={})", sparse.top_k, sparse.recent_pages)
                }
            } else { String::new() };
            let src_tag = if page_budget.is_some() { "page-budgeted" }
                else if full_fmt == crate::kivi::KvFmt::Kivi64 && swa_fmt == crate::kivi::KvFmt::Kivi64 { "--kivi64" }
                else if full_fmt == crate::kivi::KvFmt::Kivi72 && swa_fmt == crate::kivi::KvFmt::Kivi72 { "--kivi72" }
                else if swa_fmt.is_kivi() { "--swa-kivi" }
                else if kv_host { "--kv-host" }
                else if sparse.enabled() { "--sparse-topk" }
                else { "INK_PAGED_KV=1" };
            eprintln!("[inkling] paged KV: {src_tag}, paged prefill and decode, {streams} sequence(s){kv_tag}{win_tag}{host_tag}{sp_tag}");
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
        let disk_flag = KV_DISK.load(std::sync::atomic::Ordering::Relaxed);
        assert!(!(kv_host && disk_flag), "--kv-host and --kv-disk are mutually exclusive (both tier full-attention pages)");
        let full_vram_extra = if sparse.enabled() { NKV * crate::sparse::E8_DESC_BYTES } else { 0 };
        let want_stein = sparse.enabled()
            && !env_flag("INK_SPARSE_STEIN_OFF")
            && std::env::var("INK_SPARSE_STEIN").ok().as_deref() != Some("0");
        let want_ballot = sparse.enabled()
            && std::env::var("INK_SPARSE_BALLOT").ok().as_deref() != Some("0");
        let page_set_total_slots = if paged_mode {
            kv::page_set_slots(streams)
                + verify::page_set_slots()
                + streams
                + kv::pf_sparse_slots(streams, chunk)
        } else { 0 };
        let max_pages_ctx = max_ctx.div_ceil(crate::paged::KV_BLK);
        let page_set_stride = if sparse.enabled() {
            let sparse_max_sel = (sparse.sink_pages + sparse.top_k + sparse.recent_pages
                + chunk.div_ceil(crate::paged::KV_BLK) + 2).min(max_pages_ctx);
            (max_pages_ctx + 1)
                .max(NKV * sparse_max_sel)
                .max(NKV * crate::sparse::E8_PF_G_STRIDE)
        } else {
            max_pages_ctx + 1
        };
        let sparse_fixed_vram = if sparse.enabled() {
            let n_str = streams.max(1);
            let stein_b = if want_stein {
                // `stein_buf` (ProtoHeadState) lives in pinned host RAM; only normalized VRAM `atom_buf`
                // plus the codebook and decode `SteinTok` table consume VRAM.
                n_str * crate::paged::FULL_SLOTS * NKV * crate::proto_mem::PROTO_K * crate::sparse::PROTO_ATOM_FULL_BYTES
                    + crate::sparse::proto_codebook_bytes(crate::paged::FULL_SLOTS)
                    + page_set_total_slots * NKV * crate::sparse::STEIN_TOK_BYTES
            } else { 0 };
            let ballot_b = if want_ballot {
                n_str * crate::paged::FULL_SLOTS * NKV * crate::sparse::E8_BALLOT_SLOT_BYTES
            } else { 0 };
            stein_b + ballot_b
        } else { 0 };
        let hot_cache_ovr: Option<usize> = kv_host_cache_in
            .or_else(|| {
                let v = KV_HOST_CACHE_PAGES.load(std::sync::atomic::Ordering::Relaxed);
                (v >= 0).then_some(v as usize)
            })
            .or_else(|| std::env::var("INK_KV_HOST_CACHE").ok().and_then(|v| v.parse().ok()));
        let want_hot_lines = if kv_host && !disk_flag && sparse.enabled() {
            match hot_cache_ovr {
                Some(0) => 0,
                Some(n) => n.min(65534),
                None => {
                    let per_s = sparse.top_k.max(sparse.prefetch_k) + sparse.sink_pages + sparse.recent_pages + 8;
                    (streams * per_s).max(64).min(2048)
                }
            }
        } else { 0 };
        let hot_pre_reserve = if page_budget.is_none() && want_hot_lines > 0 {
            let max_fp = max_ctx.div_ceil(crate::paged::KV_BLK) * streams;
            want_hot_lines.min(max_fp) * crate::paged::FULL_SLOTS * full_fmt.page_bytes()
        } else { 0 };
        let min_outer_spill = ws_layers_in
            .max(std::env::var("INK_WEIGHT_STREAM_LAYERS").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
            .max(WEIGHT_STREAM_LAYERS.load(std::sync::atomic::Ordering::Relaxed));
        let budget = crate::hip::weight_budget_with_kv(
            max_ctx, chunk, kvb0, paged_mode, streams, page_budget, extra_reserve_bytes + hot_pre_reserve + sparse_fixed_vram,
            kv_host, kv_host_mib, Some(swa_win), Some(swa_fmt.page_bytes()), Some(full_fmt.page_bytes()), full_vram_extra,
        );
        let allow_ws = !env_flag("INK_NO_WEIGHT_STREAM");
        let force_ws = min_outer_spill > 0 || env_flag("INK_WEIGHT_STREAM");
        let mut pl = crate::tier::plan_with_spill(&g, budget, min_outer_spill);
        let (n_outer0, max_gu0, max_dn0) = pl.outer_host_moe_stats();
        let want_ws = allow_ws && n_outer0 >= 1 && (force_ws || streams >= 4 || n_outer0 >= 2);
        let mut ws_slots = 0usize;
        if want_ws {
            // Reserve exact VRAM for the staging ring + a healthy hot-page cache floor on
            // `--kv-host --sparse-topk` so high-B long-ctx configs (e.g. B=40, c=32K) fit their
            // entire active sparse working set (`streams * (top_k + sink + recent + prefetch)`)
            // without LRU thrashing!
            let hot_floor = if page_budget.is_some() && want_hot_lines > 0 {
                let max_fp = max_ctx.div_ceil(crate::paged::KV_BLK) * streams;
                want_hot_lines.min(1536).min(max_fp) * crate::paged::FULL_SLOTS * full_fmt.page_bytes()
            } else { 0 };
            // Fixed-point loop: re-plan whenever either `ws_slots` or `max_gu + max_dn` grows
            // (e.g. pass 1 spills only `gu` -> pass 2 spills `dn` too -> ring bytes grow by `dn`).
            ws_slots = crate::wstream::WeightStream::choose_slots(n_outer0.max(min_outer_spill));
            let mut stage_bytes = ws_slots * (max_gu0 + max_dn0);
            for _ in 0..4 {
                pl = crate::tier::plan_with_spill(&g, budget.saturating_sub(stage_bytes + hot_floor), min_outer_spill);
                let (n_outer1, max_gu1, max_dn1) = pl.outer_host_moe_stats();
                let slots1 = crate::wstream::WeightStream::choose_slots(n_outer1.max(min_outer_spill));
                let stage1 = slots1 * (max_gu1 + max_dn1);
                if slots1 == ws_slots && stage1 == stage_bytes {
                    break;
                }
                ws_slots = slots1;
                stage_bytes = stage1;
            }
        }
        let (w, whost) = gpu.load_weights(&g, &mut pl);
        let ws_infos: Vec<crate::wstream::StreamLayerInfo> = if want_ws {
            let mut infos = Vec::new();
            for l in 0..N_PHYS {
                if l >= LOOP_START && l < LOOP_END { continue; }
                let gu_n = format!("blk.{l}.ffn_gate_up_exps.weight");
                let dn_n = format!("blk.{l}.ffn_down_exps.weight");
                let gu_t = pl.by_name.get(&gu_n).map(|&i| &pl.tensors[i]);
                let dn_t = pl.by_name.get(&dn_n).map(|&i| &pl.tensors[i]);
                let gu_host = gu_t.filter(|t| t.tier == crate::tier::Tier::Host);
                let dn_host = dn_t.filter(|t| t.tier == crate::tier::Tier::Host);
                if gu_host.is_some() || dn_host.is_some() {
                    infos.push(crate::wstream::StreamLayerInfo {
                        layer: l,
                        gu_host_ptr: gu_host.map(|t| unsafe { (whost.dev_ptr() as *const u8).add(t.off as usize) as *const std::ffi::c_void }),
                        gu_bytes: gu_host.map_or(0, |t| t.bytes as usize),
                        dn_host_ptr: dn_host.map(|t| unsafe { (whost.dev_ptr() as *const u8).add(t.off as usize) as *const std::ffi::c_void }),
                        dn_bytes: dn_host.map_or(0, |t| t.bytes as usize),
                    });
                }
            }
            infos
        } else { Vec::new() };
        crate::tier::set_plan(pl);
        let weight_stream = if want_ws { crate::wstream::WeightStream::new(&gpu, ws_infos, ws_slots) } else { None };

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
        let mut tok_embd = qw(&g, "token_embd.weight");
        let tok_embd_host = crate::tier::is_host("token_embd.weight");
        if tok_embd_host {
            // `k_embed` and `k_dspark_build_inp` index relative to their bound buffer 0 (`whost`).
            tok_embd.off = crate::tier::host_offset_of("token_embd.weight").expect("token_embd host offset");
        }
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
        // K/V cache layout: per row [K: NKV x cap x HD][V: NKV x cap x HD] halfs, sliding-window and full rows in separate
        // buffers that both grow with the context (capacity is committed device memory)
        let loop_kv = LoopKvPlan::from_env();
        let swa_phys: Vec<bool> = layers.iter().map(|l| l.swa).collect();
        let (slot_kind, kv_writes, n_swa, n_full) = kv_slot_layout(&swa_phys, loop_kv);
        let base_slot_kind = slot_kind.clone();
        // a reader that runs after its owner: the owner's chunk is already in the ring when the reader
        // copies the window, so keep one chunk of slack in the dense sliding-window ring
        let late_reader = loop_kv.has_late_reader();
        let swa_ring = EXT + if late_reader && !paged_mode { chunk } else { 0 };
        if !loop_kv.is_per_loop() {
            eprintln!("[inkling] INK_LOOP_KV={}: {} K/V rows ({n_swa} SWA + {n_full} full) instead of {N_SLOT}; SWA ring {}",
                      loop_kv.describe(), n_swa + n_full, swa_ring);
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
        // INK_LOOP_KV: a reader pass runs after its owner and must put the owner's row at `pos` back
        // (docs/loop-kv.md). One 2-kind x 24-entry group per stream, byte copies (KIVI tail=128 B).
        let bak_row = (HD * kvb).max(if any_kivi { HD } else { 0 });
        let loop_kv_bak = gpu.buffer(streams.max(1) * 2 * 24 * NKV * bak_row);
        let verify_loopkv_scratch = gpu.buffer(2 * crate::specdec::SPEC_MAX_VERIFY * NKV * bak_row);
        let toks = gpu.buffer_host((streams * (max_ctx + 8) + crate::specdec::SPEC_MAX_VERIFY_WIDE.max(MAX_BATCH).max(streams) + 16) * 4);
        let rng = gpu.buffer_host(streams.max(1) * 8);
        let ctr = gpu.buffer((streams.max(MAX_BATCH) * 2 * 64).max(4096) * 4);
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
        // Weights are now resident in VRAM + pinned `whost`. When `--kv-host` will allocate a
        // multi-GiB pool (>= 4 GiB), unmap the 14 GiB read-only GGUF file and drop its page cache
        // so KFD `hipHostRegister` succeeds without colliding with the file VMA; smaller `--kv-host`
        // runs keep the GGUF hot in page cache for fast reloads.
        let mmap_experts_hot = cpu_moe.as_ref().is_some_and(|cm| {
            matches!(cm.mode(), crate::cpu_moe::Mode::All | crate::cpu_moe::Mode::FirstN(_))
        });
        let kv_host_est_mib = kv_host_mib.unwrap_or_else(|| {
            let pages = max_ctx.div_ceil(crate::paged::KV_BLK) * streams;
            (pages * n_full * full_fmt.page_bytes()) >> 20
        });
        if kv_host && !mmap_experts_hot && kv_host_est_mib >= 4096 {
            g.release_mmap();
        }
        let kv_file = || {
            let path = std::env::temp_dir().join(format!("inkling-kv-{}.bin", std::process::id()));
            // uncached I/O: posix_fadvise(POSIX_FADV_DONTNEED)
            crate::pgdisk::open_temp_uncached(&path).expect("create the K/V file")
        };
        let disk = KV_DISK.load(std::sync::atomic::Ordering::Relaxed);
        assert!(loop_kv.is_per_loop() || paged_mode || !disk,
                "--kv-disk (dense) assumes a one-window SWA ring; run INK_PAGED_KV=1 with INK_LOOP_KV={}", loop_kv.describe());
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
            let page_bytes = full_fmt.page_bytes();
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
        // the one channel a reader is handed: `[slot][page_set_stride]` u32 lists of ascending logical pages.
        // Two builders: `Engine::page_set` (the pages of a range) and the Platonic E8 per-group selector.
        let page_sets = if paged_mode {
            Some(gpu.buffer_host(page_set_total_slots * page_set_stride * 4))
        } else { None };
        let pad_tok = match g.kv.get("tokenizer.ggml.padding_token_id") {
            Some(crate::gguf::Value::U(u)) if (*u as usize) < n_vocab => *u as u32,
            Some(other) => panic!("invalid tokenizer.ggml.padding_token_id in GGUF: {other:?} (n_vocab={n_vocab})"),
            None => panic!("GGUF checkpoint is missing required tokenizer.ggml.padding_token_id"),
        };
        let cd_snap_buf = gpu.buffer((streams * 4 * E * 4).max(64));
        let vhead_cnt_buf = gpu.buffer_host(MAX_BATCH * 4);
        vhead_cnt_buf.write_range(0, &[0u32; MAX_BATCH]);
        let vhead_topk_buf = gpu.buffer(MAX_BATCH * 1536 * 4);
        let eng = Engine {
            eps: g.f(&a("attention.layer_norm_rms_epsilon")) as f32,
            log_alpha: g.f(&a("attention.log_scale_alpha")) as f32,
            log_floor: g.f(&a("attention.log_scale_floor")) as f32,
            situ_beta: g.f(&a("activation.situ_beta")) as f32,
            situ_lbeta: g.f(&a("activation.situ_linear_beta")) as f32,
            wscale: g.f(&a("expert_weights_scale")) as f32,
            softcap: g.f(&a("final_logit_softcapping")) as f32,
            g, gpu, w, whost, cpu_moe: std::cell::RefCell::new(cpu_moe), weight_stream, wstream_active: Cell::new(false), xg: Default::default(), xq: Default::default(), pb: pbuf, act: std::cell::RefCell::new(act), kv_swa: std::cell::RefCell::new(kv_swa), kv_full: std::cell::RefCell::new(kv_full),
            swa_cap: std::cell::Cell::new(cap0), full_cap: std::cell::Cell::new(cap0), slot_kind, base_slot_kind,
            loop_kv, swa_win, swa_win_probe: [swa_win as u32; N_SLOT], kv_qbits_probe: [(0, 0); N_SLOT], kv_writes, kv_n_swa: n_swa, kv_n_full: n_full, tier,
            qualia_biases: RefCell::new(None), qualia_gates: RefCell::new(None), qualia_lowranks: RefCell::new(None), qualia_logits: RefCell::new(None),
            qualia_fp: std::cell::Cell::new(0), qualia_ternary: RefCell::new(Vec::new()), qualia_gains: RefCell::new(Vec::new()),
            qualia_bias_edits: RefCell::new(Vec::new()), qualia_gates_src: RefCell::new(Vec::new()),
            qualia_ctrlscales: RefCell::new(Vec::new()), qualia_lowranks_src: RefCell::new(Vec::new()),
            qualia_logits_src: RefCell::new(Vec::new()), in_packed: std::cell::Cell::new(false), in_cd_tail: std::cell::Cell::new(false), wide_logits_view: std::cell::Cell::new(None), wide_topk_view: std::cell::Cell::new(None),
            probe: RefCell::new(None), route_logits_buf: RefCell::new(None), logit_stats: RefCell::new(None),
            tok_think_open, tok_think_close, stream_think: RefCell::new(vec![(0, false); streams]), qualia_think_mode: std::cell::Cell::new(0), qualia_think_mask: std::cell::Cell::new(0), qualia_think_state, qualia_think_bits: RefCell::new(qualia_think_bits), cs, kv_bak, loop_kv_bak, toks, ctr, layers, loops, tok_embd, tok_embd_host, tok_norm, output, output_norm, output_res_query,
            ar, kv8, kv_host, full_fmt, swa_fmt, kvb, ba: Default::default(), chunk, swa_ring,
            kivi_chunk_tmp: RefCell::new(None), kivi_tail_pos0_override: Cell::new(None),
            paged_mode, paged: Default::default(), pgd: RefCell::new(pgd), sparse: RefCell::new(None),
            page_sets, page_set_stride,
            shared_read_buf: RefCell::new(None),
            pf_listed: std::cell::Cell::new(std::env::var("INK_PF_LISTED").is_ok()),
            listed_prefills: std::cell::Cell::new(0),
            spec: RefCell::new(None), dspark: RefCell::new(None), dspark_taps: RefCell::new(None), batched: Default::default(),
            rng, packed_meta: RefCell::new([None, None, None, None]), packed_meta_host: RefCell::new([None, None, None, None]), packed_meta_slot: Cell::new(0),
            packed_attn_tok_ring: RefCell::new(None), packed_attn_tok_cur: Cell::new(0),
            embd_overrides: RefCell::new((0..streams).map(|_| std::collections::HashMap::new()).collect()),
            embd_ovr_buf: RefCell::new(None),
            latent_buf: RefCell::new(None),
            // prefill GEMM levels: INK_PF_LEGACY=1 selects the original 64x32 FMA consumer (k_gemm /
            // k_moe_gemm), INK_PF_F16=1 the fp16 fdot2 MoE consumer (k_moe_gemm_p). The default is
            // k_gemm_qx for dense segments and the int8 consumers for IQ4_XS/IQ4_NL/Q8_0 experts.
            pf_f16: std::env::var("INK_PF_F16").is_ok(),
            pf_legacy: std::env::var("INK_PF_LEGACY").is_ok(),
            pf_fast: std::cell::Cell::new(false),
            pf_cheat: std::cell::Cell::new(false),
            skip: Default::default(), stop: std::cell::Cell::new(usize::MAX), done: std::cell::Cell::new(0),
            loop_cd: std::cell::Cell::new(DEFAULT_LOOP_CD), loop_cd_pass: std::cell::Cell::new(0),
            cs_bak, cd_snap_buf, vhead_cnt_buf, vhead_topk_buf, ro_cd_tail: std::cell::Cell::new(false),
            lazy_cd_p1_active: std::cell::Cell::new(false),
            lazy_cd_skips: std::cell::Cell::new(0), lazy_cd_runs: std::cell::Cell::new(0),
            verify_loopkv_scratch,
            packed_kv_bak: RefCell::new(None), packed_kv_bak_bytes: std::cell::Cell::new(0),
            last_out: Default::default(), last_mid: Default::default(),
            max_ctx, streams, n_vocab, pad_tok, rope_dim,
        };
        if paged_mode {
            let (n_swa, n_full) = eng.paged_slots();
            let swa_pb = swa_fmt.page_bytes();
            let full_pb = full_fmt.page_bytes();
            let swa_tail_bytes = if swa_fmt.is_kivi() { crate::kivi::tail_region_bytes(streams, n_swa) } else { 0 };
            let full_tail_bytes = if full_fmt.is_kivi() { crate::kivi::tail_region_bytes(streams, n_full) } else { 0 };
            let vram_tail_overhead = swa_tail_bytes + if kv_host { 0 } else { full_tail_bytes };
            let kivi_tmp_bytes = if any_kivi { 2 * chunk * NKV * HD * 2 } else { 0 };
            // A prefill keeps its chunk's own pages live beside the window, so each sequence's
            // sliding-window table length is `swa_pages_for(swa_win, chunk)`.
            let swa_tbl = crate::paged::swa_pages_for(swa_win, chunk);
            let (free, _) = crate::hip::mem_info();
            let reserve: usize = std::env::var("INK_VRAM_RESERVE").ok().and_then(|v| v.parse().ok()).unwrap_or(1 << 30);
            let mut hot_cap_pages = 0usize;
            if let Some(pb) = page_budget {
                // Phase 3c page-budgeted pool sizing: subtract prefill arena + batched decode arena
                // + page tables + reserve from `free` after weights are resident.
                let full_tbl = max_ctx.div_ceil(crate::paged::KV_BLK);
                let tbl_bytes = crate::paged::table_bytes(swa_tbl * streams, full_tbl * streams);
                let ba_ref = BArena::new(eng.ar.total, chunk.div_ceil(64) * 64, kvb0);
                let wide_hist_cap = if streams > crate::specdec::SPEC_MAX_VERIFY / 2 {
                    (streams * 5).min(crate::specdec::SPEC_MAX_VERIFY_WIDE).min(chunk)
                } else {
                    crate::specdec::SPEC_MAX_VERIFY
                };
                let wide_logits_bytes = if wide_hist_cap > crate::specdec::SPEC_MAX_VERIFY && crate::logit_dump::enabled() {
                    let row_stride = (eng.ar.vocab_pad as usize).div_ceil(64) * 64 + 512;
                    let fout_floats = (wide_hist_cap * E).div_ceil(64) * 64;
                    (ba_ref.phase_base as usize + fout_floats + wide_hist_cap * row_stride) * 4
                } else if wide_hist_cap > crate::specdec::SPEC_MAX_VERIFY {
                    // Wide stochastic verify reuses MAX_BATCH (64) logit rows + compact GPU top-K
                    // (256 floats/row = <=160 KiB), avoiding a 160 MiB full-vocab logits buffer!
                    let row_stride = (eng.ar.vocab_pad as usize).div_ceil(64) * 64 + 512;
                    let fout_floats = (wide_hist_cap * E).div_ceil(64) * 64;
                    let topk_floats = (wide_hist_cap * 256).div_ceil(64) * 64;
                    (ba_ref.phase_base as usize + fout_floats + topk_floats + wide_hist_cap.min(MAX_BATCH) * row_stride) * 4
                } else {
                    0
                };
                let ba_bytes = (ba_ref.end as usize * 4).max(wide_logits_bytes);
                let bdec_slots = if streams <= MVB_MAX_NT {
                    streams.max(crate::specdec::SPEC_MAX_VERIFY) * 2
                } else {
                    streams
                };
                let bdec_stride = eng.ar.batch_stride as usize;
                let bdec_logits = streams.min(32) * ((eng.ar.vocab_pad as usize + 512 + 2 * E).div_ceil(64) * 64);
                let bdec_bytes = (bdec_stride * bdec_slots + bdec_slots * TOPK * (4 + E) + bdec_logits + 131072) * 4;
                // Reserve lazy SpecScratch headroom (per-stream cs_pre + wide hist + cs_l0) so first
                // --spec-loop / wide multi-stream verify round never OOMs an auto-sized page pool.
                let spec_scratch_bytes = (streams * N_SLOT * NCH * 3
                    + N_SLOT * NCH * wide_hist_cap
                    + LOOP_END * NCH * 3 * crate::specdec::SPEC_MAX_VERIFY) * 4;
                let xq_moe = (chunk * TOPK * FF).div_ceil(64) * 64 + chunk * TOPK * (FF / 32) * 4;
                let xq_dense = (chunk * NH * HD).div_ceil(64) * 64 + chunk * (NH * HD / 32) * 4;
                let xq_bytes = xq_moe.max(xq_dense).max(1 << 20);
                // Lazy packed-prefill buffers not covered above: fp16 GEMM scratch (`xg`, ctrl_b
                // uses K=2*E), 4-slot packed metadata ring, late-reader loop-KV backup, plus a
                // 128 MiB ROCm/KFD allocator cushion (`hipMemGetInfo` over-reports allocatable
                // VRAM by ~62 MiB vs sysfs and first-dispatch/fragmentation needs headroom so
                // auto-sized pools honor `INK_VRAM_RESERVE` under full B-stream load).
                let xg_bytes = (chunk * 2 * E * 2).max(1 << 20);
                let packed_meta_bytes = 4 * 65536;
                let packed_kv_bak_bytes = if loop_kv.has_late_reader() {
                    2 * 24 * chunk * NKV * HD * kvb0
                } else { 0 };
                let rocm_alloc_cushion = 128 << 20;
                let act_headroom = ba_bytes.saturating_sub(eng.ar.total as usize * 4)
                    + bdec_bytes + spec_scratch_bytes + xq_bytes + xg_bytes
                    + packed_meta_bytes + packed_kv_bak_bytes + tbl_bytes
                    + kivi_tmp_bytes + sparse_fixed_vram + rocm_alloc_cushion;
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
                let page_budget_bytes = budget_bytes.saturating_sub(vram_tail_overhead);
                // every stream can hold its window at once; packed prefill adds at most
                // one chunk of pages in total. Under-provisioning below this floor used to fail
                // mid-prefill ("page pool too small"); fail at load instead.
                let swa_min = swa_tbl.max(swa_keep * streams + chunk.div_ceil(crate::paged::KV_BLK));
                let full_min = chunk.div_ceil(crate::paged::KV_BLK).max(1);
                let compact_full = full_fmt.is_kivi();
                let (swa_max, swa_split) = crate::paged::dynamic_swa_plan_for(
                    page_budget_bytes, n_swa, swa_pb, swa_min, streams, chunk, compact_full, swa_keep, pb.swa_split,
                );
                let full_max = (full_tbl * streams).max(full_min) * 2;
                let (n_swa_pages, n_full_pages) = if kv_host {
                    // Full-attention pages live in pinned Host RAM; 100% of VRAM budget goes to SWA
                    // (minus VRAM E8 `desc_buf` and VRAM hot-page cache when `--sparse-topk` is active).
                    let host_mib = kv_host_mib.unwrap_or(2048).max(16);
                    let host_avail = (host_mib << 20).saturating_sub(full_tail_bytes);
                    let host_cap_pages = (host_avail / (n_full * full_pb)).max(full_min);
                    // On `--kv-host --sparse-topk`, each full page consumes 6 KiB of VRAM E8
                    // descriptors; cap at `streams * full_tbl` (+256 slack) when `sparse.enabled()` so
                    // surplus Host-RAM pages beyond `streams * max_ctx` don't steal VRAM from hot-cache!
                    let full_cap_hi = if sparse.enabled() {
                        (full_tbl * streams + 256).max(full_min)
                    } else {
                        full_max
                    };
                    let mut n_full_p = host_cap_pages.min(full_cap_hi).max(full_min);
                    let sum_per_page = if sparse.enabled() { n_full * NKV * crate::sparse::E8_DESC_BYTES } else { 0 };
                    let swa_min_bytes = swa_min * n_swa * swa_pb;
                    assert!(page_budget_bytes >= swa_min_bytes,
                        "page budget {:.1} MiB is smaller than minimum SWA {:.1} MiB ({swa_min} pages)",
                        page_budget_bytes as f64 / 1048576.0, swa_min_bytes as f64 / 1048576.0);
                    if sum_per_page > 0 {
                        let max_sum_pages = ((page_budget_bytes - swa_min_bytes) / sum_per_page).max(full_min);
                        n_full_p = n_full_p.min(max_sum_pages);
                    }
                    let spare_after_sum = page_budget_bytes.saturating_sub(swa_min_bytes + n_full_p * sum_per_page);
                    if want_hot_lines > 0 && spare_after_sum > 0 {
                        // Once mandatory `swa_min` (+ 1 extra chunk of SWA prefill slack) and E8
                        // descriptors are covered, let the VRAM hot-page cache absorb surplus VRAM:
                        // - up to `want_hot_lines.max((streams * 64).min(4096))` ahead of extra SWA
                        // - and any remaining surplus beyond `swa_max` (which would otherwise stay
                        //   unallocated) up to `4096` lines/slot so per-head (`NKV=8`) sparse
                        //   working sets stay resident at `k=32..128` without PCIe thrashing.
                        let p2l_bytes = n_full * n_full_p * 2;
                        // Keep at least `max(chunk/32, streams*2)` SWA slack pages beyond `swa_min` so
                        // all `B` concurrent prefilling requests admit simultaneously without SWA 503s.
                        let swa_slack_bytes = chunk.div_ceil(crate::paged::KV_BLK).max(streams * 2) * n_swa * swa_pb;
                        let max_hot_vram = spare_after_sum.saturating_sub(p2l_bytes + swa_slack_bytes);
                        let line_bytes = n_full * full_pb + n_full * 8;
                        let hot_from_surplus = max_hot_vram / line_bytes;
                        let target_hot = match hot_cache_ovr {
                            Some(n) => n.min(65534),
                            None => {
                                let base_hi = want_hot_lines.max((streams * 64).min(4096));
                                let base_hot = hot_from_surplus.max(want_hot_lines).min(base_hi);
                                let swa_want_bytes = swa_max.max(swa_min) * n_swa * swa_pb;
                                let extra_after_swa_max = page_budget_bytes
                                    .saturating_sub(swa_want_bytes + n_full_p * sum_per_page + p2l_bytes)
                                    / line_bytes;
                                base_hot.max(extra_after_swa_max.min(4096))
                            }
                        };
                        hot_cap_pages = target_hot.min(n_full_p).min(max_hot_vram / line_bytes);
                    }
                    let hot_vram = hot_cap_pages * (n_full * full_pb + n_full * 8) + n_full * n_full_p * 2;
                    let vram_for_swa = page_budget_bytes.saturating_sub(n_full_p * sum_per_page + if hot_cap_pages > 0 { hot_vram } else { 0 });
                    let n_swa_p = (vram_for_swa / (n_swa * swa_pb)).clamp(swa_min, swa_max.max(swa_min));
                    (n_swa_p, n_full_p)
                } else {
                    // Platonic E8 descriptor (`96 B/hd-pg`) is part of a full page's VRAM cost when sparse is active.
                    let full_unit = full_pb + if sparse.enabled() {
                        NKV * crate::sparse::E8_DESC_BYTES
                    } else { 0 };
                    crate::paged::budget_pages_hybrid(
                        page_budget_bytes, n_swa, n_full, swa_min, full_min, swa_max, full_max, swa_pb, full_unit, swa_split,
                    ).unwrap_or_else(|e| panic!("page-budgeted pool init failed: {e}"))
                };
                let swa_mib = (n_swa * n_swa_pages * swa_pb + swa_tail_bytes) as f64 / 1048576.0;
                let full_quest_bytes = if sparse.enabled() {
                    n_full_pages * n_full * NKV * crate::sparse::E8_DESC_BYTES
                } else { 0 };
                let hot_mib = (hot_cap_pages * n_full * full_pb) as f64 / 1048576.0;
                let full_mib = (n_full * n_full_pages * full_pb + full_tail_bytes) as f64 / 1048576.0;
                let win_tag = if swa_win != EXT { format!(", swa={swa_win}") } else { String::new() };
                let fmt_tag = if full_fmt == crate::kivi::KvFmt::Kivi64 && swa_fmt == crate::kivi::KvFmt::Kivi64 { " (pf-kivi64)" }
                    else if full_fmt == crate::kivi::KvFmt::Kivi72 && swa_fmt == crate::kivi::KvFmt::Kivi72 { " (ls-kivi72)" }
                    else if any_kivi { " (hybrid kivi)" }
                    else if kv8 { " (kv8)" }
                    else { "" };
                if kv_host {
                    let q_note = if full_quest_bytes > 0 { format!(" + {:.0} MiB VRAM E8", full_quest_bytes as f64 / 1048576.0) } else { String::new() };
                    let h_note = if hot_cap_pages > 0 { format!(" + {:.0} MiB VRAM hot-cache ({hot_cap_pages} pg/slot)", hot_mib) } else { String::new() };
                    eprintln!(
                        "[inkling] paged KV budget: {:.0} MiB VRAM avail -> {} SWA pages ({:.0} MiB VRAM) + {} full pages ({:.0} MiB Host RAM{q_note}{h_note}), {} streams{}{}",
                        budget_bytes as f64 / 1048576.0, n_swa_pages, swa_mib, n_full_pages, full_mib, streams, fmt_tag, win_tag,
                    );
                } else {
                    let full_vram_mib = full_mib + full_quest_bytes as f64 / 1048576.0;
                    eprintln!(
                        "[inkling] paged KV budget: {:.0} MiB avail -> {} SWA pages ({:.0} MiB) + {} full pages ({:.0} MiB), {} streams{}{}",
                        budget_bytes as f64 / 1048576.0, n_swa_pages, swa_mib, n_full_pages, full_vram_mib, streams, fmt_tag, win_tag,
                    );
                }
                *eng.paged.borrow_mut() = Some(crate::paged::PagedKv::new_budgeted_with_fmts_loc(
                    &eng.gpu, max_ctx, n_swa, n_full, streams, swa_tbl, n_swa_pages, n_full_pages, kvb0, full_fmt, swa_fmt, kv_host,
                ).with_swa_keep(swa_keep));
            } else {
                let full_extra = if sparse.enabled() { NKV * crate::sparse::E8_DESC_BYTES } else { 0 };
                let fp = max_ctx.div_ceil(crate::paged::KV_BLK) * streams;
                if kv_host && want_hot_lines > 0 {
                    hot_cap_pages = want_hot_lines.min(fp);
                }
                let hot_vram = if hot_cap_pages > 0 {
                    hot_cap_pages * (n_full * full_pb + n_full * 8) + n_full * fp * 2
                } else { 0 };
                let pool_vram = if kv_host {
                    let sp = swa_tbl * streams;
                    n_swa * sp * swa_pb + swa_tail_bytes
                        + fp * n_full * full_extra
                        + hot_vram
                        + sparse_fixed_vram
                        + crate::paged::table_bytes(sp, fp)
                } else {
                    crate::paged::pool_bytes_with_fmts(max_ctx, n_swa, n_full, streams, swa_tbl, swa_fmt, full_fmt, full_extra)
                        + sparse_fixed_vram
                };
                assert!(pool_vram + reserve <= free,
                    "INK_PAGED_KV: {streams} x {max_ctx} tokens need {:.0} MiB of VRAM page pool + {:.0} MiB reserve; {:.0} MiB is free",
                    pool_vram as f64 / 1048576.0, reserve as f64 / 1048576.0, free as f64 / 1048576.0);
                *eng.paged.borrow_mut() = Some(crate::paged::PagedKv::new_with_fmts_loc(
                    &eng.gpu, max_ctx, n_swa, n_full, streams, swa_tbl, kvb0, full_fmt, swa_fmt, kv_host,
                ).with_swa_keep(swa_keep));
            }
            // Always-resident Platonic E8 descriptor table (`96 B/hd-pg`, 2.75x smaller than old Quest)
            // + race-free Cross-Layer Ballot scratchpad + numerically stable fixed-point Truncated-Stein state.
            if sparse.enabled() {
                let (n_pages, key_by_pid) = {
                    let d = eng.pgd();
                    match d.as_ref() {
                        Some(d) => (d.n_pages_max, false),
                        None => (eng.paged.borrow().as_ref().expect("paged pool").full.n_pages, true),
                    }
                };
                let max_pages = max_ctx.div_ceil(crate::paged::KV_BLK);
                let n_str = streams.max(1);
                let desc_buf = eng.gpu.buffer(n_pages * n_full * NKV * crate::sparse::E8_DESC_BYTES);
                let ballot_buf = if want_ballot {
                    let bsz = page_set_total_slots * n_full * NKV * crate::sparse::E8_BALLOT_SLOT_BYTES;
                    Some(eng.gpu.buffer_with(&vec![0u8; bsz]))
                } else { None };
                let tcut_buf = eng.gpu.buffer_host((page_set_total_slots * NKV * 3 * 4).max(64));
                unsafe { std::ptr::write_bytes(tcut_buf.contents().as_ptr() as *mut u8, 0, tcut_buf.length()); }
                let (stein_buf, atom_buf, stein_tok_buf, proto_cb_buf, proto_cb_pages) = if want_stein {
                    // `ProtoHeadState` (32-bit exact Abelian accumulators) lives in pinned host RAM (0 B VRAM);
                    // `atom_buf` (normalized fp16 atoms + `M_tot` on atom 0) stays in VRAM for hot-path folds.
                    let sb = eng.gpu.buffer_host(n_str * n_full * NKV * crate::sparse::PROTO_HEAD_BYTES);
                    let ab = eng.gpu.buffer(n_str * n_full * NKV * crate::proto_mem::PROTO_K * crate::sparse::PROTO_ATOM_FULL_BYTES);
                    let stb = eng.gpu.buffer((page_set_total_slots * NKV * crate::sparse::STEIN_TOK_BYTES).max(crate::sparse::STEIN_TOK_BYTES));
                    // Prefer the offline e-means v2 codebook (`ref/inkling2-proto-cb.pcb`, or `INK_PROTO_CB=<path>`);
                    // `INK_PROTO_CB=0|off` forces the on-GPU cold-start fit (`k_proto_fit_codebook`).
                    let cb_loaded: Option<Vec<u8>> = match std::env::var("INK_PROTO_CB").ok().as_deref() {
                        Some("0" | "off" | "OFF" | "false") => None,
                        Some(p) => Some(
                            crate::proto_mem::load_proto_codebook(std::path::Path::new(p), n_full, NKV, crate::proto_mem::PROTO_K)
                                .unwrap_or_else(|e| panic!("failed to load INK_PROTO_CB={p}: {e}")),
                        ),
                        None => crate::proto_mem::resolve_default_proto_codebook(path).and_then(|p| {
                            crate::proto_mem::load_proto_codebook(&p, n_full, NKV, crate::proto_mem::PROTO_K).ok()
                        }),
                    };
                    let (cb, cb_pages) = match cb_loaded {
                        Some(bytes) => (eng.gpu.buffer_with(&bytes), usize::MAX),
                        None => (eng.gpu.buffer(crate::sparse::proto_codebook_bytes(n_full)), 0),
                    };
                    (Some(sb), Some(ab), Some(stb), Some(cb), cb_pages)
                } else { (None, None, None, None, 0) };
                let proto_only = env_flag("INK_PROTO_ONLY");
                let hot_cache = if kv_host && key_by_pid && hot_cap_pages > 0 {
                    let cap = hot_cap_pages.min(n_pages).min(65534);
                    let hot_buf = eng.gpu.buffer(n_full * cap * full_pb);
                    let pid_to_line = eng.gpu.buffer((n_full * n_pages * 2).max(16));
                    let line_to_pid = eng.gpu.buffer((n_full * cap * 4).max(16));
                    let line_stamp = eng.gpu.buffer((n_full * cap * 4).max(16));
                    let slot_clock = eng.gpu.buffer_host((n_full * 4 * 4).max(16));
                    let desc = HotCacheDesc {
                        hot_buf: hot_buf.dev_ptr() as u64,
                        pid_to_line: pid_to_line.dev_ptr() as u64,
                        line_to_pid: line_to_pid.dev_ptr() as u64,
                        line_stamp: line_stamp.dev_ptr() as u64,
                        slot_clock: slot_clock.dev_ptr() as u64,
                        cap_pages: cap as u32,
                        full_n_pages: n_pages as u32,
                        n_slots: n_full as u32,
                        page_bytes: full_pb as u32,
                    };
                    let desc_bytes = unsafe {
                        std::slice::from_raw_parts(&desc as *const HotCacheDesc as *const u8, std::mem::size_of::<HotCacheDesc>())
                    };
                    let desc_buf = eng.gpu.buffer_with(desc_bytes);
                    let miss_act = eng.gpu.buffer((1 + 1024 * 2) * 4);
                    let miss_pf: Vec<Buf> = (0..n_full).map(|_| eng.gpu.buffer((1 + 512 * 2) * 4)).collect();
                    let reqs_ring = eng.gpu.buffer_host(128 * MAX_BATCH * std::mem::size_of::<HotPlanReq>());
                    let ev_plan_done = (0..n_full).map(|_| eng.gpu.new_event()).collect();
                    let ev_pf_done = (0..n_full).map(|_| eng.gpu.new_event()).collect();
                    let pf_inflight = (0..n_full).map(|_| Cell::new(false)).collect();
                    // Initialize pid_to_line = 0xFFFF, line_to_pid = INVALID, line_stamp/slot_clock = 0 on GPU.
                    let sub = eng.gpu.sub_enc();
                    sub.buf(&desc_buf, 0, 0);
                    let dummy = [0u32];
                    sub.bytes_slice(&dummy, 1);
                    let ia = HotInvalArgs { clear_all: 1, n_pids: 0, pad0: 0, pad1: 0 };
                    sub.bytes(&ia, 2);
                    sub.pso(&eng.gpu.pso("k_hot_cache_inval"));
                    sub.dispatch((n_full, 1, 1), 256);
                    sub.end();
                    eng.gpu.sync();
                    Some(HostHotCache {
                        cap_pages: cap, n_slots: n_full,
                        hot_buf, pid_to_line, line_to_pid, line_stamp, slot_clock, desc_buf,
                        miss_act, miss_pf, reqs_ring, reqs_cur: Cell::new(0), ev_plan_done, ev_pf_done, pf_inflight,
                    })
                } else { None };
                *eng.sparse.borrow_mut() = Some(SparseState {
                    cfg: sparse,
                    max_pages,
                    streams: n_str,
                    n_slots: n_full,
                    key_by_pid,
                    desc_pages: n_pages,
                    desc_buf,
                    hot_cache,
                    scores_buf: eng.gpu.buffer_host((max_pages * NKV * 3 * 4).max(64)),
                    cand_keys_buf: eng.gpu.buffer_host((2 * n_str * max_pages * 4).max(64)),
                    mapped_pages_buf: eng.gpu.buffer_host((2 * n_str * max_pages * 4).max(64)),
                    summarized_to: (0..n_str).map(|_| Cell::new(0)).collect(),
                    e8_req_ring: eng.gpu.buffer_host(128 * MAX_BATCH * std::mem::size_of::<E8BatchReq>()),
                    e8_req_cur: Cell::new(0),
                    ballot_buf,
                    ballot_slots: page_set_total_slots,
                    ballot_gen: Cell::new([0, 0]),
                    tcut_buf,
                    stein_buf,
                    atom_buf,
                    stein_tok_buf,
                    proto_cb_buf,
                    proto_cb_pages: Cell::new(proto_cb_pages),
                    proto_mod_buf: RefCell::new(None),
                    proto_mod_atoms: Cell::new(0),
                    proto_only,
                    proto_mgf_c: std::env::var("INK_PROTO_MGF_C")
                        .ok()
                        .and_then(|v| v.parse::<f32>().ok())
                        .unwrap_or(0.25)
                        .max(0.0),
                    stein_tracked: RefCell::new((0..n_str).map(|_| Vec::new()).collect()),
                    stein_needs_reset: RefCell::new(vec![true; n_str]),
                    stein_pid_buf: RefCell::new(None),
                    pid_gen: RefCell::new(vec![0u64; if key_by_pid { n_pages } else { 0 }]),
                    pid_list_buf: RefCell::new(None),
                    disk_pages_read: Cell::new(0),
                    disk_pages_skipped: Cell::new(0),
                    disk_pages_prefetched: Cell::new(0),
                    proto_eval_dispatches: Cell::new(0),
                    subq_min_pages: std::env::var("INK_SUBQ_MIN_PAGES")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(crate::sparse::SUBQ_DEFAULT_MIN_PAGES),
                    subq_probe: std::env::var("INK_SUBQ_PROBE")
                        .ok()
                        .and_then(|v| v.parse::<u32>().ok())
                        .unwrap_or(crate::sparse::SUBQ_DEFAULT_PROBE as u32)
                        .clamp(1, 32),
                    subq_probe_explicit: std::env::var("INK_SUBQ_PROBE").ok().and_then(|v| v.parse::<u32>().ok()).is_some(),
                    subq_pool: RefCell::new(Vec::new()),
                    subq_bound: RefCell::new(vec![None; n_str]),
                    subq_tick: Cell::new(0),
                    subq_cb_scratch: RefCell::new(None),
                    subq_assign_scratch: RefCell::new(None),
                    subq_remap_ring: RefCell::new(None),
                    subq_remap_cur: Cell::new(0),
                    subq_desc_ring: eng.gpu.buffer_host(128 * MAX_BATCH * std::mem::size_of::<SubQStreamDesc>()),
                    subq_dispatches: Cell::new(0),
                    subq_builds: Cell::new(0),
                });
                if let Ok(paths) = std::env::var("INK_PROTO_MOUNT") {
                    let mut mods: Vec<crate::proto_mem::ProtoModule> = Vec::new();
                    for raw_p in paths.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                        let m = crate::proto_mem::ProtoModule::load(std::path::Path::new(raw_p))
                            .unwrap_or_else(|e| panic!("failed to load INK_PROTO_MOUNT {raw_p}: {e}"));
                        mods.push(m);
                    }
                    if !mods.is_empty() {
                        let refs: Vec<&crate::proto_mem::ProtoModule> = mods.iter().collect();
                        let combined = if refs.len() == 1 { mods.remove(0) } else { crate::proto_mem::ProtoModule::concat(&refs) };
                        eng.mount_proto_module(&combined);
                    }
                }
            }
        }
        eng.warm();
        eng
    }

    /// Rebind loop K/V aliasing in-place on a `per_loop`-loaded engine (zero reload, zero buffer resize).
    /// Allows 1-load causal sweeps across arbitrary per-layer `LoopKvPlan` configs; callers must `reset()`
    /// before evaluating the new plan.
    pub fn set_loop_kv_probe(&mut self, plan: LoopKvPlan) {
        assert_eq!(self.kv_n_swa + self.kv_n_full, N_SLOT,
                   "set_loop_kv_probe requires an engine loaded with per_loop (all {N_SLOT} KV slots)");
        assert!(self.paged_mode || !plan.has_late_reader() || self.swa_ring >= EXT + self.chunk,
                "set_loop_kv_probe with a late reader requires paged mode or dense swa_ring >= EXT + chunk");
        let pass_ip = |s: usize| if s < N_PHYS { (0usize, s) } else {
            let k = s - N_PHYS;
            (1 + k / (LOOP_END - LOOP_START), LOOP_START + k % (LOOP_END - LOOP_START))
        };
        for s in 0..N_SLOT {
            let (pass, ip) = pass_ip(s);
            let owner = if (LOOP_START..LOOP_END).contains(&ip) { plan.owner(pass, ip) } else { pass };
            let os = slot_of(owner, ip);
            self.slot_kind[s] = self.base_slot_kind[os];
            self.kv_writes[s] = os == s;
        }
        self.loop_kv = plan;
    }

    /// Apply in-place fake-quantization on fp16 paged rows `[pos0 .. pos0 + ntok)` when
    /// `kv_qbits_probe[slot] != (0, 0)`. Used only by `inkling kv-atlas` quantization sweeps.
    pub(super) fn fakequant_paged(&self, e: &Enc, seq: usize, swa: bool, slot: usize, parity: usize, pos0: usize, ntok: usize) {
        if !self.paged_mode || self.kv8 || self.any_kivi() { return; }
        let (kb, vb) = self.kv_qbits_probe[slot];
        if kb == 0 && vb == 0 { return; }
        let (n_pages, slot_i) = self.paged_geometry(swa, slot);
        let wrap = {
            let pg = self.paged.borrow();
            let p = pg.as_ref().unwrap();
            if swa { p.seqs[seq].swa.wrap } else { p.seqs[seq].full.wrap }
        };
        let kb_lo = kb & 0x3F;
        let vb_lo = vb & 0x3F;
        let k_tok = if kb_lo > 0 && kb_lo < 10 { kb_lo as u32 } else { 0 };
        let v_tok = if vb_lo > 0 && vb_lo < 10 { vb_lo as u32 } else { 0 };
        let k_kivi = if kb_lo >= 10 { kb as u32 } else { 0 };
        let v_kivi = if vb_lo >= 10 { vb as u32 } else { 0 };
        self.bind_paged(e, seq, swa, parity);
        if k_tok != 0 || v_tok != 0 {
            let fa = FakeQuantArgs {
                n_pages, slot: slot_i, pt_wrap: wrap, pos0: pos0 as u32,
                k_bits: k_tok, v_bits: v_tok, pad0: 0, pad1: 0,
            };
            self.go(e, C_KVPREP, "k_kv_fakequant_paged", &fa, (ntok, NKV, 2), 128);
        }
        if k_kivi != 0 || v_kivi != 0 {
            let pg0 = pos0 / crate::paged::KV_BLK;
            let pg1 = (pos0 + ntok) / crate::paged::KV_BLK;
            if pg1 > pg0 {
                let fa = FakeQuantArgs {
                    n_pages, slot: slot_i, pt_wrap: wrap, pos0: pg0 as u32,
                    k_bits: k_kivi, v_bits: v_kivi, pad0: 0, pad1: 0,
                };
                self.go(e, C_KVPREP, "k_kv_fakequant_kivi_page", &fa, (pg1 - pg0, NKV, 2), 128);
            }
            // Active partial tail page: quantize newly written unsealed rows to kv8 unless bit 6 (0x40) requests fp16 tail
            let tail0 = pos0.max(pg1 * crate::paged::KV_BLK);
            let tail_n = (pos0 + ntok).saturating_sub(tail0);
            if tail_n > 0 {
                let kt8 = if k_kivi != 0 && (kb & 0x40) == 0 { 8u32 } else { 0 };
                let vt8 = if v_kivi != 0 && (vb & 0x40) == 0 { 8u32 } else { 0 };
                if kt8 != 0 || vt8 != 0 {
                    let fa = FakeQuantArgs {
                        n_pages, slot: slot_i, pt_wrap: wrap, pos0: tail0 as u32,
                        k_bits: kt8, v_bits: vt8, pad0: 0, pad1: 0,
                    };
                    self.go(e, C_KVPREP, "k_kv_fakequant_paged", &fa, (tail_n, NKV, 2), 128);
                }
            }
        }
        e.unbind(8);
    }

    /// Owner slots in `LOOP_START..LOOP_END` whose row at `pos` would be overwritten by a late reader
    /// running during `pass` (i.e. `!kv_writes[slot]` and `owner(pass, ip) < pass`).
    pub(super) fn loop_kv_late_bak_slots(&self, pass: usize) -> Vec<usize> {
        let mut out = Vec::new();
        for ip in LOOP_START..LOOP_END {
            let s = slot_of(pass, ip);
            let owner_pass = self.loop_kv.owner(pass, ip);
            if !self.kv_writes[s] && owner_pass < pass {
                out.push(slot_of(owner_pass, ip));
            }
        }
        out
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
            // paged sparse Platonic E8 descriptor table + Truncated-Stein / Ballot state
            + self.sparse_summary_bytes()
            // VRAM hot-page cache for `--kv-host --sparse-topk`
            + self.sparse.borrow().as_ref().and_then(|s| s.hot_cache.as_ref()).map_or(0, |h| h.vram_bytes())
    }
    /// bytes of K/V cache offloaded to zero-copy pinned Host RAM (`--kv-host`)
    pub fn kv_host_bytes(&self) -> usize {
        self.paged.borrow().as_ref().map_or(0, |p| p.host_bytes())
    }
    /// legacy helper (false: Platonic E8 always uses compact 96 B page descriptors across all formats)
    pub fn sparse_in_place_kivi(&self) -> bool { false }
    /// Total VRAM bytes of sparse E8 descriptor table + VRAM ProtoMem atoms/SteinTok + Ballot buffers
    pub fn sparse_summary_bytes(&self) -> usize {
        self.sparse.borrow().as_ref().map_or(0, |s| {
            s.desc_buf.length()
                + s.atom_buf.as_ref().map_or(0, |b| b.length())
                + s.stein_tok_buf.as_ref().map_or(0, |b| b.length())
                + s.ballot_buf.as_ref().map_or(0, |b| b.length())
        })
    }
    /// Count live Cross-Layer Ballot hits (matching current decode/verify `ballot_gen` with valid
    /// `page != u32::MAX`) published in `ballot_buf` seat `seq` after a decode/verify step.
    pub fn sparse_ballot_live_hits(&self, seq: usize) -> usize {
        self.gpu.sync();
        let sref = self.sparse.borrow();
        let Some(st) = sref.as_ref() else { return 0; };
        let Some(bb) = st.ballot_buf.as_ref() else { return 0; };
        if seq >= st.ballot_slots { return 0; }
        let gen = st.ballot_gen.get()[0];
        if gen == 0 { return 0; }
        let n_entries = st.n_slots * NKV;
        let byte_off = seq * n_entries * crate::sparse::E8_BALLOT_SLOT_BYTES;
        let words: Vec<u32> = bb.read_range(byte_off, n_entries * 4);
        let mut hits = 0usize;
        for c in words.chunks_exact(4) {
            if c[0] == gen && c[1] != u32::MAX {
                hits += 1;
            }
        }
        hits
    }
    /// RAII guard setting `in_cd_tail = true` and restoring the prior value on drop (panic-safe).
    pub(super) fn enter_cd_tail(&self) -> CdTailGuard<'_> {
        let prev = self.in_cd_tail.replace(true);
        CdTailGuard(self, prev)
    }
    /// RAII guard for post-real-tail Read-Only Contrast Coda (`in_cd_tail = true`, `ro_cd_tail = true`).
    pub(super) fn enter_ro_cd_tail(&self) -> RoCdTailGuard<'_> {
        let p_cd = self.in_cd_tail.replace(true);
        let p_ro = self.ro_cd_tail.replace(true);
        RoCdTailGuard(self, p_cd, p_ro)
    }
    /// Conv-state per-stream stride: `CS_TAIL_SEQ` when reading `cs_bak` in Read-Only Contrast Coda, else `CS_SEQ`.
    #[inline]
    pub(super) fn active_cs_stride(&self) -> u32 {
        if self.ro_cd_tail.get() { CS_TAIL_SEQ as u32 } else { CS_SEQ as u32 }
    }
    /// Whether Lazy Read-Only Contrast Coda is enabled (default `true`; `INK_LOOPCD_LAZY=0` forces eager).
    pub fn loop_cd_lazy(&self) -> bool {
        match LOOP_CD_LAZY.load(std::sync::atomic::Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => {
                let v = std::env::var("INK_LOOPCD_LAZY").ok().as_deref() != Some("0");
                LOOP_CD_LAZY.store(if v { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
                v
            }
        }
    }
    /// True when a paged in-memory decode step can run Lazy Read-Only Contrast Coda.
    #[inline]
    pub fn lazy_loop_cd_on(&self, logits: bool) -> bool {
        logits
            && self.loop_cd.get() != 0.0
            && self.loop_cd_pass.get().min(N_PASS - 1) < N_PASS - 1
            && self.paged_decode()
            && !self.tier_on()
            && self.stop.get() == usize::MAX
            && self.loop_cd_lazy()
    }
    /// True if any `.qualia` logit biases are currently loaded.
    #[inline]
    pub(super) fn has_qualia_logits(&self) -> bool {
        !self.qualia_logits_src.borrow().is_empty()
    }
    /// Panic-safe RAII guard setting `lazy_cd_p1_active` during Lazy LoopCD CB #1.
    pub(super) fn enter_lazy_cd_p1(&self, active: bool) -> LazyCdP1Guard<'_> {
        let prev = self.lazy_cd_p1_active.replace(active);
        LazyCdP1Guard(self, prev)
    }
    /// Read `|V_head|` counts written by `k_vhead_finalize_b` / `k_topk_finalize_b` into pinned `vhead_cnt_buf[0..n]`.
    #[inline]
    pub(super) fn read_vhead_counts(&self, n: usize) -> Vec<u32> {
        let p = self.vhead_cnt_buf.contents().as_ptr() as *const u32;
        unsafe { std::slice::from_raw_parts(p, n).to_vec() }
    }
    /// Lazy Soft-APC telemetry: `(skipped_khead_le_1, ran_coda_khead_gt_1)`.
    pub fn loop_cd_lazy_stats(&self) -> (u64, u64) {
        (self.lazy_cd_skips.get(), self.lazy_cd_runs.get())
    }
    /// APC cutoff threshold `ln(1 / alpha_apc)` (`INK_LOOPCD_APC`, default `0.10` -> `2.302585`).
    pub fn loop_cd_apc_thr(&self) -> f32 {
        static THR: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        *THR.get_or_init(|| {
            let apc = std::env::var("INK_LOOPCD_APC").ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(0.10)
                .clamp(1e-4, 0.99);
            (1.0 / apc).ln()
        })
    }
    /// VRAM hot-page cache bytes (`--kv-host --sparse-topk`; 0 when inactive)
    pub fn hot_cache_bytes(&self) -> usize {
        self.sparse.borrow().as_ref().and_then(|s| s.hot_cache.as_ref()).map_or(0, |h| h.vram_bytes())
    }
    /// VRAM hot-page cache capacity in pages per full slot (0 when inactive)
    pub fn hot_cache_cap_pages(&self) -> usize {
        self.sparse.borrow().as_ref().and_then(|s| s.hot_cache.as_ref()).map_or(0, |h| h.cap_pages)
    }
    /// Read cumulative VRAM hot-page cache telemetry across all full slots: `(hits, act_misses, pf_queued)`.
    /// Syncs the GPU before reading device counters.
    pub fn hot_cache_stats(&self) -> (u64, u64, u64) {
        self.gpu.sync();
        let sref = self.sparse.borrow();
        let Some(hc) = sref.as_ref().and_then(|s| s.hot_cache.as_ref()) else { return (0, 0, 0); };
        let bytes = hc.slot_clock.contents();
        let words = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u32, hc.n_slots * 4) };
        let (mut hits, mut misses, mut pf) = (0u64, 0u64, 0u64);
        for s in 0..hc.n_slots {
            hits += words[s * 4 + 1] as u64;
            misses += words[s * 4 + 2] as u64;
            pf += words[s * 4 + 3] as u64;
        }
        (hits, misses, pf)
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
        let (n_swa, n_full) = (self.kv_n_swa, self.kv_n_full);
        grow(&self.kv_swa, &self.swa_cap, n.min(self.swa_ring), self.swa_ring, n_swa);
        assert!(n_full * 2 * NKV * n * HD < u32::MAX as usize, "single-stream dense KV cache ({n} tok) exceeds 32-bit offsets; use 64-bit Kv256kPool for 256K+");
        grow(&self.kv_full, &self.full_cap, n, self.max_ctx, n_full);
    }
    /// Allocate (or enlarge) the batch arena for a prefill of `t` tokens. Nothing may be in flight on the GPU.
    pub fn ensure_batch(&self, t: usize) {
        let t = t.div_ceil(64) * 64;
        if t <= self.ba.get().cap { return; }
        let nb = BArena::new(self.ar.total, t, self.kvb);
        let cur_bytes = self.act.borrow().length();
        let need_bytes = (nb.end as usize * 4).max(cur_bytes);
        self.realloc_act(need_bytes);
        self.ba.set(nb);
    }

    /// Ensure `self.act` has room after `b.phase_base` for `want_count` batched LM-head output rows
    /// (`fout` + `[want_count][vocab_pad + 512]` logits/amax scratch) so all streams run in ONE
    /// `k_gemm_qx` pass with zero extra buffer allocation (at `cap=512`, `b.end` already covers 64+ rows!).
    pub(super) fn ensure_batch_logits(&self, total_t: usize, want_count: usize) {
        self.ensure_batch_logits_cap(total_t, want_count, want_count.min(MAX_BATCH));
    }

    pub(super) fn ensure_batch_logits_cap(&self, total_t: usize, want_count: usize, logits_rows: usize) {
        self.ensure_batch_logits_cap_ex(total_t, want_count, logits_rows, 0);
    }

    pub(super) fn ensure_batch_logits_cap_ex(&self, total_t: usize, want_count: usize, logits_rows: usize, extra_floats: usize) {
        if logits_rows == 0 { return; }
        let b = self.ba.get();
        let align64 = |n: usize| n.div_ceil(64) * 64;
        let row_stride = align64(self.ar.vocab_pad as usize) + 512;
        let fout_floats = align64(total_t * E) + if want_count < total_t { align64(want_count * E) } else { 0 };
        let need_floats = (b.phase_base as usize) + fout_floats + align64(extra_floats) + logits_rows * row_stride;
        let need_bytes = (b.end as usize).max(need_floats) * 4;
        if self.act.borrow().length() < need_bytes {
            self.gpu.sync();
            self.realloc_act(need_bytes);
        }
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
        let cap0 = KV_CAP0.min(self.max_ctx);
        *self.kv_swa.borrow_mut() = self.gpu.buffer(self.kv_n_swa * 2 * NKV * cap0.min(self.swa_ring) * HD * self.kvb);
        *self.kv_full.borrow_mut() = self.gpu.buffer(self.kv_n_full * 2 * NKV * cap0 * HD * self.kvb);
        self.swa_cap.set(cap0);
        self.full_cap.set(cap0);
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

    /// dev: re-run only the expert GEMMs of every layer on the buffers of the last prefill.
    /// Times the arithmetic alone, with the routing the prefill left in place.
    /// Returns (gate/up ms per 24 layers, down ms per 24 layers).
    pub fn kbench_moe_pf_q(&self, t: usize, gu_kernel: &str, dn_kernel: &str) -> (f64, f64) {
        let b = self.ba.get();
        let es = E as u32;
        let max_tiles = (t * TOPK).div_ceil(32) + NEXP;
        let mg = if self.pf_legacy { "k_moe_gemm" } else { gu_kernel };
        let mg_dn = if self.pf_legacy { "k_moe_gemm" } else { dn_kernel };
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
                        let gu_xq = matches!(mg, "k_moe_gemm_q9" | "k_moe_gemm_q10" | "k_moe_gu_hyb")
                            && self.stage_xq(&e, C_GU, b.fin, t, E);
                        let gu = MoeGemmArgs {
                            w_lo: l.gu.off as u32, w_hi: (l.gu.off >> 32) as u32, expert_bytes: l.gu.expert_bytes as u32,
                            row_bytes: l.gu.row_bytes, wtype: l.gu.ty, nrows: (2 * FF) as u32, k: es, x_off: b.fin,
                            gather: 1, perm_off: b.perm, tiles_off: gtiles, ntiles_off: gntiles, out_off: b.act,
                            ldo: FF as u32, situ: 1, pad: if gu_xq { 1 } else { 0 }, beta: self.situ_beta, lbeta: self.situ_lbeta, pad2: [0.0; 2],
                        };
                        let (gx, gy, tg) = gu_geom(mg, t);
                        self.go(&e, C_GU, mg, &gu, (gx, gy, 1), tg);
                        if gu_xq { self.rebind_base(&e); }
                    } else {
                        let dn_xq = matches!(mg_dn, "k_moe_down_q" | "k_moe_down_q10" | "k_moe_dn_hyb")
                            && self.stage_xq(&e, C_DOWN, b.act, t * TOPK, FF);
                        let dn = MoeGemmArgs {
                            w_lo: l.dn.off as u32, w_hi: (l.dn.off >> 32) as u32, expert_bytes: l.dn.expert_bytes as u32,
                            row_bytes: l.dn.row_bytes, wtype: l.dn.ty, nrows: es, k: FF as u32, x_off: b.act, gather: 0,
                            perm_off: b.perm, tiles_off: b.tiles, ntiles_off: b.ntiles, out_off: b.yd, ldo: es,
                            situ: 0, pad: if dn_xq { 1 } else { self.xh_dn_off() + 1 }, beta: 0.0, lbeta: 0.0, pad2: [0.0; 2],
                        };
                        // rows per block and threads per block of the kernel under test
                        let (dnx, dtg) = if mg_dn == "k_moe_gemm" || mg_dn == "k_moe_gemm_q" { (E / 64, 128) }
                                         else if mg_dn == "k_moe_down_p" || mg_dn == "k_moe_down_q" || mg_dn == "k_moe_dn_hyb" { (E / 256, 256) } else { (E / 128, 128) };
                        self.go(&e, C_DOWN, mg_dn, &dn, (dnx, max_tiles, 1), dtg);
                        if dn_xq { self.rebind_base(&e); }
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

}

#[cfg(test)]
mod tests {
    use super::*;

    /// `src/hip_dec.hip` and this file both carry XQ_MAX; a smaller value in the kernel is exactly the
    /// overflow `check_mv_segment` exists to prevent, so they must not drift apart silently.
    #[test]
    fn xq_max_matches_the_kernel() {
        let src = include_str!("../hip_dec.hip");
        let line = src.lines().find(|l| l.trim_start().starts_with("#define XQ_MAX")).expect("#define XQ_MAX in src/hip_dec.hip");
        let n: usize = line.split_whitespace().nth(2).and_then(|v| v.parse().ok()).expect("#define XQ_MAX <number>");
        assert_eq!(n, XQ_MAX, "src/hip_dec.hip has XQ_MAX = {n}, src/engine.rs has {XQ_MAX}");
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

    /// The probe stage appends whole `[row][dim]` blocks in call order (one per exec), while the host
    /// array is `[row][exec][dim]`. A regression here silently interleaves tokens between execs.
    #[test]
    fn probe_rows_transpose_stage_order() {
        let recs = vec![
            ("ctrl_g".to_string(), 5usize, 0usize, 2usize, 2usize),
            ("ctrl_g".to_string(), 38usize, 4usize, 2usize, 2usize),   // 2 rows x dim 2 -> 4 floats
        ];
        let raw: Vec<f32> = (0..8).map(|i| i as f32).collect();
        let out = probe_rows_for(&raw, &recs, "ctrl_g", 2, &[5, 38, 47], 2);
        // row 0: exec 5 (0,1), exec 38 (4,5), exec 47 padded (0,0); row 1: (2,3), (6,7), (0,0)
        assert_eq!(out, vec![0., 1., 4., 5., 0., 0., 2., 3., 6., 7., 0., 0.]);
        // a tap that never fired is all zeros, not a shifted copy of another tap
        assert_eq!(probe_rows_for(&raw, &recs, "rlog", 2, &[5, 38], 2), vec![0.0; 8]);
    }

    #[test]
    fn kv_slot_layouts_share_rows_without_sharing_state() {
        // the real model's full-attention physical layers
        let swa: Vec<bool> = (0..N_PHYS).map(|p| !matches!(p, 5 | 11 | 17 | 23)).collect();
        let (kind, writes, n_swa, n_full) = kv_slot_layout(&swa, LoopKvPlan::uniform(LoopKv::PerLoop));
        assert_eq!((n_swa, n_full), (40, 8));
        assert!(writes.iter().all(|&w| w));
        // per_loop keeps one row per execution slot
        let rows: std::collections::BTreeSet<(bool, usize)> = kind.iter().copied().collect();
        assert_eq!(rows.len(), N_SLOT);

        let cases = [
            (LoopKv::L02, 30usize, 6usize, &[1usize][..]),
            (LoopKv::P12, 30, 6, &[1][..]),
            (LoopKv::L12, 30, 6, &[0][..]),
            (LoopKv::L01, 30, 6, &[2][..]),
            (LoopKv::First, 20, 4, &[1, 2][..]),
            (LoopKv::Mid, 20, 4, &[0, 2][..]),
            (LoopKv::Last, 20, 4, &[0, 1][..]),
        ];
        for (mode, want_swa, want_full, readers) in cases {
            let plan = LoopKvPlan::uniform(mode);
            let (kind, writes, n_swa, n_full) = kv_slot_layout(&swa, plan);
            assert_eq!((n_swa, n_full), (want_swa, want_full), "{}", mode.name());
            assert_eq!(plan.has_late_reader(), matches!(mode, LoopKv::L02 | LoopKv::L01 | LoopKv::First | LoopKv::Mid));
            for pass in 0..N_PASS {
                for ip in LOOP_START..LOOP_END {
                    let slot = slot_of(pass, ip);
                    let owner = slot_of(plan.owner(pass, ip), ip);
                    assert_eq!(kind[slot], kind[owner], "{} pass {pass} layer {ip}", mode.name());
                    assert_eq!(writes[slot], pass == plan.owner(pass, ip), "{} pass {pass} layer {ip}", mode.name());
                    if readers.contains(&pass) { assert!(!writes[slot]); }
                }
            }
            // prelude/tail always own their rows, and only owners allocate row indices
            for s in (0..LOOP_START).chain(LOOP_END..N_PHYS) { assert!(writes[s]); }
            // every distinct row has exactly one owner execution slot
            let owner_rows: usize = (0..N_SLOT).filter(|&s| writes[s]).count();
            assert_eq!(owner_rows, want_swa + want_full);
        }

        // Named presets: l02r (30+6), l02f (30+8), no_swa (21+8)
        for (name, want_swa, want_full, p0_owns) in [
            ("l02r", 30usize, 6usize, true),
            ("l02f", 30, 8, true),
            ("no_swa", 21, 8, false),
        ] {
            let p = LoopKvPlan::parse(name).unwrap();
            assert_eq!(p.describe(), name);
            assert_eq!(p.pass0_owns_all(), p0_owns, "{name}");
            let (_k, w, ns, nf) = kv_slot_layout(&swa, p);
            assert_eq!((ns, nf), (want_swa, want_full), "{name}");
            assert_eq!(w.iter().filter(|&&x| x).count(), want_swa + want_full, "{name}");
        }

        // Mixed per-layer plan: `last` on SWA 6-10, `l02` on 12-16, `per_loop` on full 11 & 17
        let mixed = LoopKvPlan::parse("last@6-10;l02@12-16;per_loop@11,17").unwrap();
        assert!(mixed.has_late_reader());
        assert!(!mixed.pass0_owns_all());
        assert!(!mixed.is_per_loop());
        let (_k, w, n_swa, n_full) = kv_slot_layout(&swa, mixed);
        // SWA: 5 prelude + 5 tail + 5*1 (6..10 last) + 5*2 (12..16 l02) = 25; full: 1+1+2*3 = 8
        assert_eq!((n_swa, n_full), (25, 8));
        assert_eq!(w.iter().filter(|&&x| x).count(), 33);
        assert_eq!(LoopKvPlan::parse("l02;per_loop@11,17").unwrap().pass0_owns_all(), true);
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
