//! Paged K/V foundation (docs/paged-kv.md, Phase 0): 32-token pages shared across the slots of a kind,
//! a per-sequence page table with copy-on-write, and the byte accounting of the layout below.
//!
//! ```text
//! kv_swa : [40 slots][swa_pages][2][NKV][32][HD] * kv_t
//! kv_full: [ 8 slots][full_pages][2][NKV][32][HD] * kv_t
//! ```
//!
//! A page id indexes that page *across all slots of its kind*; one pid shares the whole 40-slot (or
//! 8-slot) block atomically. That is what makes prefix sharing and COW a single table edit.
//! The kernels that read this layout are in `src/hip_paged.hip`; keep the address arithmetic here and
//! in `pg_row` in step.

use crate::engine::{EXT, HD, NKV};
use crate::metal::{Buf, Gpu};

pub const KV_BLK: usize = 32;
/// 32 visible pages + one slack page for a window that does not start on a page boundary (default W=1024)
pub const SWA_PAGES: usize = EXT.div_ceil(KV_BLK) + 1;
/// Decode-window SWA pages for a custom sliding window `swa_win` (multiple of 32 in `128..=EXT`).
pub const fn swa_keep_pages(swa_win: usize) -> usize { swa_win.div_ceil(KV_BLK) + 1 }
/// sliding-window pages a sequence needs while a prefill chunk is in flight: the decode window
/// plus the chunk's own pages (one attention dispatch reads its whole window and itself)
pub fn swa_pages(chunk: usize) -> usize { swa_pages_for(EXT, chunk) }
/// `swa_pages` for an arbitrary active sliding window `swa_win`.
pub fn swa_pages_for(swa_win: usize, chunk: usize) -> usize { swa_keep_pages(swa_win) + chunk.div_ceil(KV_BLK) }
/// first/last logical page a prefill chunk's queries read: full attention from its first position,
/// sliding-window from the oldest key of the first query's window
pub fn prefill_range(kind: usize, p0: usize, t: usize) -> (usize, usize) {
    prefill_range_win(kind, p0, t, 0, EXT)
}
/// `prefill_range` with an optional key-position floor `min_kpos` (used during SWA bounded replay
/// so unpopulated pages before `min_kpos` are never allocated or read).
pub fn prefill_range_from(kind: usize, p0: usize, t: usize, min_kpos: usize) -> (usize, usize) {
    prefill_range_win(kind, p0, t, min_kpos, EXT)
}
/// `prefill_range_from` parameterized by active sliding window `swa_win`.
pub fn prefill_range_win(kind: usize, p0: usize, t: usize, min_kpos: usize, swa_win: usize) -> (usize, usize) {
    let end = p0 + t;
    let lo = if kind == 0 {
        (p0 + 1).saturating_sub(swa_win).max(min_kpos) / KV_BLK
    } else {
        p0 / KV_BLK
    };
    (lo, (end - 1) / KV_BLK)
}
pub const SWA_SLOTS: usize = 40;
pub const FULL_SLOTS: usize = 8;
/// kv_t elements per page per slot: K then V, NKV groups of 32 rows of HD
pub const PAGE_ELEMS: usize = 2 * NKV * KV_BLK * HD;
/// bytes of one page of one slot: `kvb` bytes per K/V element (2 fp16, 1 with --kv8)
pub fn page_bytes(kvb: usize) -> usize { PAGE_ELEMS * kvb }
/// kv_t element offset of (pid, slot, which, group, offset-in-page) in a pool of `n_pages` pages
pub fn row_elems(n_pages: usize, pid: u32, slot: usize, which: usize, g: usize, off: usize) -> usize {
    ((slot * n_pages + pid as usize) * 2 * NKV + which * NKV + g) * (KV_BLK * HD) + off * HD
}
/// index into a page table: a sliding-window table wraps, a full-attention table does not
pub fn table_index(page: usize, wrap: u32) -> usize { if wrap > 0 { page % wrap as usize } else { page } }
pub const INVALID: u32 = u32::MAX;

/// page ids and refcounts; no buffers, so the allocator is unit-testable.
///
/// The free list is first-in-first-out: a pid is handed out again only after every other free pid. The
/// paged disk tier depends on that (a page released while a decode step is in flight must not be the
/// next one written), so `alloc` must not return the pid `release` just put back.
pub struct PageFreelist {
    pub n_pages: usize,
    refs: Vec<u32>,
    gen: Vec<u64>,
    free: std::collections::VecDeque<u32>,
    /// Physical page IDs mutated/recycled since the last VRAM hot-cache invalidation flush.
    inval_pids: Vec<u32>,
    /// True when the entire VRAM hot-cache should be wiped (snapshot restore, full reset, or bulk churn).
    inval_all: bool,
}

impl PageFreelist {
    pub fn new(n_pages: usize) -> PageFreelist {
        assert!(n_pages <= INVALID as usize, "too many pages");
        PageFreelist {
            n_pages, refs: vec![0; n_pages], gen: vec![0; n_pages],
            free: (0..n_pages as u32).collect(),
            inval_pids: Vec::new(), inval_all: false,
        }
    }
    pub fn live(&self) -> usize { self.refs.iter().filter(|&&r| r > 0).count() }
    pub fn free_count(&self) -> usize { self.free.len() }
    pub fn refs(&self, pid: u32) -> u32 { self.refs[pid as usize] }
    /// Monotonic per-pid generation counter bumped on every allocation and in-place row overwrite.
    pub fn gen(&self, pid: u32) -> u64 { self.gen[pid as usize] }
    pub fn mark_inval(&mut self, pid: u32) {
        if !self.inval_all {
            if self.inval_pids.len() >= 256 {
                self.inval_all = true;
                self.inval_pids.clear();
            } else {
                self.inval_pids.push(pid);
            }
        }
    }
    pub fn mark_inval_all(&mut self) {
        self.inval_all = true;
        self.inval_pids.clear();
    }
    pub fn has_pending_inval(&self) -> bool { self.inval_all || !self.inval_pids.is_empty() }
    pub fn take_inval(&mut self) -> (bool, Vec<u32>) {
        let all = std::mem::take(&mut self.inval_all);
        let pids = std::mem::take(&mut self.inval_pids);
        (all, pids)
    }
    pub fn bump_gen(&mut self, pid: u32) {
        if (pid as usize) < self.gen.len() {
            self.gen[pid as usize] = self.gen[pid as usize].wrapping_add(1).max(1);
            self.mark_inval(pid);
        }
    }

    /// the free page ids in the order allocations will take them (a snapshot's meta blob stores it)
    pub fn free_ids(&self) -> impl Iterator<Item = u32> + '_ { self.free.iter().copied() }
    /// rebuild an allocator from owner counts and a free list, e.g. a snapshot restore: every pid must
    /// be owned or free exactly once, and the free order is kept
    pub fn from_parts(n_pages: usize, refs: Vec<u32>, free: Vec<u32>) -> PageFreelist {
        assert_eq!(refs.len(), n_pages, "owner counts of a {n_pages}-page pool");
        assert_eq!(free.len(), n_pages - refs.iter().filter(|&&r| r > 0).count(),
                   "snapshot free list does not complement its page tables");
        let mut seen = vec![false; n_pages];
        for &pid in &free {
            assert!((pid as usize) < n_pages && refs[pid as usize] == 0 && !seen[pid as usize],
                    "snapshot free list repeats or frees a live page");
            seen[pid as usize] = true;
        }
        let gen: Vec<u64> = refs.iter().map(|&r| if r > 0 { 1 } else { 0 }).collect();
        PageFreelist {
            n_pages, refs, gen, free: free.into_iter().collect(),
            inval_pids: Vec::new(), inval_all: true,
        }
    }
    /// a fresh page has one owner
    pub fn alloc(&mut self) -> u32 {
        let pid = self.free.pop_front().expect("paged KV pool exhausted: no free page id");
        debug_assert_eq!(self.refs[pid as usize], 0);
        self.refs[pid as usize] = 1;
        self.gen[pid as usize] = self.gen[pid as usize].wrapping_add(1).max(1);
        self.mark_inval(pid);
        pid
    }
    pub fn incref(&mut self, pid: u32) {
        assert_ne!(pid, INVALID, "incref of an invalid page id");
        self.refs[pid as usize] += 1;
    }
    /// drop one reference, returning true when the page became free
    pub fn release(&mut self, pid: u32) -> bool {
        assert_ne!(pid, INVALID, "release of an invalid page id");
        let r = &mut self.refs[pid as usize];
        assert!(*r > 0, "double release of page {pid}");
        *r -= 1;
        if *r == 0 {
            self.free.push_back(pid);
            self.mark_inval(pid);
            true
        } else {
            false
        }
    }
}

/// a page pool: the device buffer plus the allocator. Slot/page addressing matches hip_paged.hip
/// (hip_kv4.hip when `fmt == KvFmt::Kv4`, or hip_kivi.hip when `fmt.is_kivi()`, with per-stream
/// active `kv8` tail staging appended at `tail_base()`).
pub struct PageClass {
    pub buf: Buf,
    pub n_slots: usize,
    pub n_pages: usize,
    /// bytes per K/V element: 2 fp16, 1 with --kv8
    pub kvb: usize,
    /// bytes of one 32-token page of one slot (128 KiB fp16, 64 KiB kv8, 34 KiB kv4, 32 KiB kivi64, 36 KiB kivi72)
    pub page_bytes: usize,
    /// storage format of pages in this class
    pub fmt: crate::kivi::KvFmt,
    /// trailing bytes appended after sealed pages for per-stream active `kv8` tail staging (0 unless KIVI)
    pub tail_bytes: usize,
    /// true when this page pool lives in zero-copy pinned Host RAM (`--kv-host`) instead of VRAM
    pub host: bool,
    pub pages: PageFreelist,
}

impl PageClass {
    pub fn new(gpu: &Gpu, n_slots: usize, n_pages: usize, kvb: usize) -> PageClass {
        Self::new_with_page_bytes(gpu, n_slots, n_pages, kvb, page_bytes(kvb))
    }
    pub fn new_with_page_bytes(gpu: &Gpu, n_slots: usize, n_pages: usize, kvb: usize, pb: usize) -> PageClass {
        let fmt = if pb == crate::kv4::KV4_PAGE_BYTES {
            crate::kivi::KvFmt::Kv4
        } else if kvb == 1 {
            crate::kivi::KvFmt::Kv8
        } else {
            crate::kivi::KvFmt::Fp16
        };
        assert!(n_pages > 0, "a page pool needs at least one page");
        let buf = gpu.buffer(n_slots * n_pages * pb);
        PageClass { buf, n_slots, n_pages, kvb, page_bytes: pb, fmt, tail_bytes: 0, host: false, pages: PageFreelist::new(n_pages) }
    }
    pub fn new_with_fmt(gpu: &Gpu, n_slots: usize, n_pages: usize, kvb: usize, fmt: crate::kivi::KvFmt, n_streams: usize) -> PageClass {
        Self::new_with_fmt_loc(gpu, n_slots, n_pages, kvb, fmt, n_streams, false)
    }
    pub fn new_with_fmt_loc(
        gpu: &Gpu, n_slots: usize, n_pages: usize, kvb: usize, fmt: crate::kivi::KvFmt, n_streams: usize, host: bool,
    ) -> PageClass {
        assert!(n_pages > 0, "a page pool needs at least one page");
        let pb = fmt.page_bytes();
        let tail_bytes = if fmt.is_kivi() { crate::kivi::tail_region_bytes(n_streams, n_slots) } else { 0 };
        let total = n_slots * n_pages * pb + tail_bytes;
        let buf = if host { gpu.buffer_host(total) } else { gpu.buffer(total) };
        PageClass { buf, n_slots, n_pages, kvb, page_bytes: pb, fmt, tail_bytes, host, pages: PageFreelist::new(n_pages) }
    }
    pub fn bytes(&self) -> usize { self.buf.length() }
    /// byte offset where KIVI per-stream active `kv8` tail staging begins inside `self.buf`
    #[inline]
    pub fn tail_base(&self) -> usize { self.n_slots * self.n_pages * self.page_bytes }
    /// byte offset of stream `seq`'s KIVI tail slice (`n_slots * KIVI_TAIL_SLOT_BYTES` bytes)
    #[inline]
    pub fn tail_stream_off(&self, seq: usize) -> usize {
        self.tail_base() + seq * self.n_slots * crate::kivi::KIVI_TAIL_SLOT_BYTES
    }
    /// byte length of one stream's KIVI tail slice (0 for non-KIVI classes)
    #[inline]
    pub fn tail_stream_bytes(&self) -> usize {
        if self.fmt.is_kivi() { self.n_slots * crate::kivi::KIVI_TAIL_SLOT_BYTES } else { 0 }
    }
    /// kv_t element offset of (pid, slot, which, group, offset-in-page)
    pub fn row(&self, pid: u32, slot: usize, which: usize, g: usize, off: usize) -> usize {
        row_elems(self.n_pages, pid, slot, which, g, off)
    }
    pub fn alloc(&mut self) -> u32 { self.pages.alloc() }
    pub fn release(&mut self, pid: u32) { self.pages.release(pid); }
    /// replace the pool with a buffer of `n_pages` pages and the given allocator (the disk tier sizes
    /// the pool to what stays resident); the caller has copied the pages that live on
    pub fn set_pool(&mut self, buf: Buf, n_pages: usize, pages: PageFreelist) {
        assert_eq!(pages.n_pages, n_pages, "page class and allocator disagree on the pool size");
        self.buf = buf;
        self.n_pages = n_pages;
        self.pages = pages;
    }
}

/// one sequence's page tables. `wrap` is the table's length for the sliding-window table (index =
/// page % len: SWA_PAGES plus the prefill chunk's own pages) and 0 for the full-attention table
/// (index = page). `off` is the u32 index of this table in `PagedKv.tables[parity]`: one buffer holds
/// every sequence's tables of both kinds, so a batched dispatch addresses a sequence's table by an
/// offset instead of a bind. `dirty[parity]` holds the (index, pid) entries that parity has not seen yet.
pub struct PageTable {
    pub entries: Vec<u32>,
    /// logical page each entry maps (-1: none); a sliding-window table reuses an index for page + len
    pub page_of: Vec<i64>,
    pub wrap: u32,
    pub off: usize,
    pub dirty: [Vec<(u32, u32)>; 2],
}

impl PageTable {
    /// `off`: this table's u32 index in both parities' buffers (see `PagedKv::new`)
    pub fn new(entries: Vec<u32>, wrap: u32, off: usize) -> PageTable {
        let n = entries.len();
        PageTable { entries, page_of: vec![-1; n], wrap, off, dirty: [Vec::new(), Vec::new()] }
    }
    pub fn len(&self) -> usize { self.entries.len() }
    pub fn index_of(&self, page: usize) -> usize { table_index(page, self.wrap) }
    pub fn entry(&self, page: usize) -> u32 { self.entries[self.index_of(page)] }
    /// forget every mapping; the device tables keep stale entries, which no read reaches because a
    /// prefill re-maps every page of the new context before anything reads it
    pub fn clear(&mut self) {
        self.entries.fill(INVALID);
        self.page_of.fill(-1);
        self.dirty[0].clear();
        self.dirty[1].clear();
    }
    /// the pid is now the page for logical page `page`, in both parity tables
    pub fn set(&mut self, page: usize, pid: u32) {
        assert_ne!(pid, INVALID);
        let idx = self.index_of(page);
        self.entries[idx] = pid;
        self.page_of[idx] = page as i64;
        self.dirty[0].push((idx as u32, pid));
        self.dirty[1].push((idx as u32, pid));
    }
    /// clear a logical page's mapping on the host and return its pid. No device write: a retired
    /// page is outside every live window, and its index is rewritten before a kernel reads it.
    pub fn unset(&mut self, page: usize) -> Option<u32> {
        let idx = self.index_of(page);
        if self.page_of[idx] != page as i64 { return None; }
        let pid = self.entries[idx];
        self.entries[idx] = INVALID;
        self.page_of[idx] = -1;
        Some(pid)
    }
    /// unmap a logical page and queue INVALID for both device parities: a forgotten page stays
    /// unmapped until a later write maps it again, and no reader reaches it in between (the next
    /// reader is handed the mapped page set, docs/shared-kv.md §7)
    pub fn unmap(&mut self, page: usize) -> Option<u32> {
        let pid = self.unset(page)?;
        let idx = self.index_of(page) as u32;
        self.dirty[0].push((idx, INVALID));
        self.dirty[1].push((idx, INVALID));
        Some(pid)
    }
    /// mark every mapping dirty in both parities (a prefill leaves entries both tables have not seen)
    pub fn mark_all(&mut self) {
        for (idx, &pid) in self.entries.iter().enumerate() {
            if pid != INVALID { self.dirty[0].push((idx as u32, pid)); self.dirty[1].push((idx as u32, pid)); }
        }
    }
    pub fn take_dirty(&mut self, parity: usize) -> Vec<(u32, u32)> { std::mem::take(&mut self.dirty[parity]) }
}

pub struct SeqSlot {
    pub swa: PageTable,
    pub full: PageTable,
    /// highest logical page the sequence has a page for, per kind (-1: none)
    pub last_page: [i64; 2],
    /// positions whose K/V rows are in the pool
    pub n_pos: usize,
    /// oldest logical position whose SWA K/V row is populated (0 on normal runs; `r0` after
    /// bounded SWA replay with `swa_replay < EXT` so decode & `--loop-cd` never read unmapped pages)
    pub swa_min_kpos: usize,
    /// index into the conv-state pool: `cs` selects `[N_SLOT][NCH][3]` floats in `Engine::cs`
    pub cs: usize,
}

pub struct PagedKv {
    pub swa: PageClass,
    pub full: PageClass,
    /// bytes per K/V element (2 fp16, 1 with --kv8); set at load, never changes
    pub kvb: usize,
    /// true when full-attention pages use WHT-KV4 (`KV4_PAGE_BYTES = 34,816 B`)
    pub full_kv4: bool,
    /// true when SWA pages also use WHT-KV4 (`--kv4-all` / `INK_KV4_SWA=1`)
    pub swa_kv4: bool,
    /// storage format of full-attention pages (`Fp16`, `Kv8`, `Kv4`, `Kivi64`, `Kivi72`)
    pub full_fmt: crate::kivi::KvFmt,
    /// storage format of SWA pages (`Fp16`, `Kv8`, `Kv4`, `Kivi64`, `Kivi72`)
    pub swa_fmt: crate::kivi::KvFmt,
    /// active SWA decode retention in pages (`swa_win / 32 + 1`; default `SWA_PAGES = 33`)
    pub swa_keep: usize,
    /// one page table pair per stream; `seqs[0]` is the single-stream cache
    pub seqs: Vec<SeqSlot>,
    pub max_ctx: usize,
    /// one page-table buffer per step parity, holding every sequence's tables of both kinds at
    /// `[kind][seq][entry]`: a batched dispatch addresses a sequence's table by `pt_off`/`pt_stride`
    /// instead of a bind, and the single-stream path binds its stripe
    pub tables: [Buf; 2],
    /// entries per table of each kind (sliding-window, full-attention)
    pub table_len: [usize; 2],
    /// pages returned to the allocator (a sliding-window page falls out of the table every 32 tokens)
    pub freed: u64,
}

pub fn table_bytes(n_swa_pages: usize, n_full_pages: usize) -> usize { (n_swa_pages + n_full_pages) * 4 * 2 }

/// Page pool budget for multi-stream serving (docs/multi-stream.md, Phase 3c).
///
/// Configured via `INK_PAGE_MIB` (total MiB for SWA + full page pools; default: all free VRAM after
/// weights, activations and `INK_VRAM_RESERVE`) and `INK_PAGE_SPLIT` (fraction of page bytes given
/// to sliding-window pages in `(0.05..0.95)`, default `0.5`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PageBudget {
    pub total_mib: Option<usize>,
    pub swa_split: Option<f32>,
}

impl PageBudget {
    pub fn from_env() -> PageBudget {
        let total_mib = std::env::var("INK_PAGE_MIB").ok().and_then(|v| v.parse().ok());
        let swa_split = std::env::var("INK_PAGE_SPLIT").ok().and_then(|v| v.parse().ok());
        PageBudget { total_mib, swa_split }
    }
    pub fn with_mib(mib: usize) -> PageBudget {
        PageBudget { total_mib: Some(mib), swa_split: None }
    }
    pub fn with_mib_and_split(mib: usize, swa_split: f32) -> PageBudget {
        PageBudget { total_mib: Some(mib), swa_split: Some(swa_split) }
    }
}

/// Split a byte budget between the sliding-window (40-slot) and full-attention (8-slot) page pools.
/// Pure function so it is unit-testable without a GPU.
///
/// Guarantees at least `(swa_min, full_min)` pages or returns `Err` explaining how many MiB are
/// needed; caps each pool at `(swa_max, full_max)` and redistributes any leftover bytes to the other
/// pool so no VRAM budget is wasted.
#[allow(clippy::too_many_arguments)]
pub fn budget_pages(
    budget_bytes: usize,
    n_swa_slots: usize,
    n_full_slots: usize,
    swa_min: usize,
    full_min: usize,
    swa_max: usize,
    full_max: usize,
    kvb: usize,
    swa_split: Option<f32>,
) -> Result<(usize, usize), String> {
    let pb = page_bytes(kvb);
    budget_pages_hybrid(budget_bytes, n_swa_slots, n_full_slots, swa_min, full_min, swa_max, full_max, pb, pb, swa_split)
}

/// Compute dynamic `(swa_max, swa_split)` when `INK_PAGE_SPLIT` is not explicitly set.
///
/// Under `--kv4` (40 KV8 SWA slots = 2.5 MiB/page vs 8 KV4 Full slots = 0.266 MiB/page), sizes SWA
/// to the real concurrent active working set (`SWA_PAGES * streams + chunk_pages`) so dense KV4
/// Full pages absorb all surplus VRAM for long contexts and prefix caches without manual tuning.
#[allow(clippy::too_many_arguments)]
pub fn dynamic_swa_plan(
    budget_bytes: usize,
    n_swa_slots: usize,
    swa_pb: usize,
    swa_min: usize,
    streams: usize,
    chunk: usize,
    kv4: bool,
    explicit_split: Option<f32>,
) -> (usize, Option<f32>) {
    dynamic_swa_plan_for(budget_bytes, n_swa_slots, swa_pb, swa_min, streams, chunk, kv4, SWA_PAGES, explicit_split)
}

#[allow(clippy::too_many_arguments)]
pub fn dynamic_swa_plan_for(
    budget_bytes: usize,
    n_swa_slots: usize,
    swa_pb: usize,
    swa_min: usize,
    streams: usize,
    chunk: usize,
    kv4: bool,
    swa_keep: usize,
    explicit_split: Option<f32>,
) -> (usize, Option<f32>) {
    let active_swa = swa_keep * streams + chunk.div_ceil(KV_BLK);
    let swa_max = (active_swa + streams * swa_keep.min(16)).max(swa_min);
    let swa_split = explicit_split.or_else(|| {
        if kv4 {
            // Add 1 page of rounding margin so floor division in `budget_pages_hybrid`
            // never lands 1 page shy of `active_swa` when unconstrained by the 0.45 cap.
            let want_swa_bytes = (active_swa + 1) * n_swa_slots * swa_pb;
            let frac = (want_swa_bytes as f64 / budget_bytes.max(1) as f64) as f32;
            Some(frac.clamp(0.02, 0.45))
        } else {
            None
        }
    });
    (swa_max, swa_split)
}

#[allow(clippy::too_many_arguments)]
pub fn budget_pages_hybrid(
    budget_bytes: usize,
    n_swa_slots: usize,
    n_full_slots: usize,
    swa_min: usize,
    full_min: usize,
    swa_max: usize,
    full_max: usize,
    swa_pb: usize,
    full_pb: usize,
    swa_split: Option<f32>,
) -> Result<(usize, usize), String> {
    let swa_unit = n_swa_slots * swa_pb;
    let full_unit = n_full_slots * full_pb;
    let min_bytes = swa_min * swa_unit + full_min * full_unit;
    if budget_bytes < min_bytes {
        return Err(format!(
            "page budget {:.1} MiB is smaller than the minimum {:.1} MiB ({swa_min} SWA + {full_min} full pages)",
            budget_bytes as f64 / 1048576.0,
            min_bytes as f64 / 1048576.0,
        ));
    }
    let split = swa_split.unwrap_or(0.5).clamp(0.02, 0.95) as f64;
    let swa_cap = swa_max.max(swa_min);
    let full_cap = full_max.max(full_min);

    let max_swa_leaving_full_min = (budget_bytes - full_min * full_unit) / swa_unit;
    let target_swa = ((budget_bytes as f64 * split) as usize) / swa_unit;
    let mut n_swa = target_swa.clamp(swa_min, swa_cap.min(max_swa_leaving_full_min));

    let rem = budget_bytes - n_swa * swa_unit;
    let mut n_full = (rem / full_unit).clamp(full_min, full_cap);

    // If full hit its cap, hand leftover bytes back to SWA up to swa_cap.
    let leftover = budget_bytes - n_swa * swa_unit - n_full * full_unit;
    if leftover >= swa_unit && n_swa < swa_cap {
        let extra = (leftover / swa_unit).min(swa_cap - n_swa);
        n_swa += extra;
    }
    // And vice versa if SWA hit its cap.
    let leftover2 = budget_bytes - n_swa * swa_unit - n_full * full_unit;
    if leftover2 >= full_unit && n_full < full_cap {
        let extra = (leftover2 / full_unit).min(full_cap - n_full);
        n_full += extra;
    }
    Ok((n_swa, n_full))
}

/// Page demand `(swa_pages, full_pages)` for a sequence of `total_tokens` (prompt + max_new).
///
/// Full attention keeps every page (`ceil(L/32)`). Sliding-window decode keeps `SWA_PAGES` (33)
/// pages, plus 1 transient boundary page when `L > SWA_PAGES * 32` because `PagedKv::prepare`
/// allocates the new page before retiring `page - 33` (so an in-flight step at `pos - 2` cannot have
/// its oldest page overwritten).
pub fn seq_page_demand(total_tokens: usize) -> (usize, usize) {
    seq_page_demand_for(total_tokens, SWA_PAGES)
}

pub fn seq_page_demand_for(total_tokens: usize, swa_keep: usize) -> (usize, usize) {
    let full = total_tokens.div_ceil(KV_BLK);
    let swa = if total_tokens > swa_keep * KV_BLK { swa_keep + 1 } else { full };
    (swa, full)
}

/// bytes `PagedKv::new` allocates, without touching the GPU. `n_swa`/`n_full` are slot counts;
/// each of `n_seqs` sequences owns `swa_pages` sliding-window pages and `ceil(max_ctx/32)`
/// full-attention pages, and a table for each kind.
pub fn pool_bytes(max_ctx: usize, n_swa: usize, n_full: usize, n_seqs: usize, swa_pages: usize, kvb: usize) -> usize {
    let pb = page_bytes(kvb);
    pool_bytes_hybrid(max_ctx, n_swa, n_full, n_seqs, swa_pages, pb, pb)
}

pub fn pool_bytes_hybrid(max_ctx: usize, n_swa: usize, n_full: usize, n_seqs: usize, swa_pages: usize, swa_pb: usize, full_pb: usize) -> usize {
    let (sp, fp) = (swa_pages * n_seqs, max_ctx.div_ceil(KV_BLK) * n_seqs);
    n_swa * sp * swa_pb + n_full * fp * full_pb + table_bytes(sp, fp)
}

#[allow(clippy::too_many_arguments)]
pub fn pool_bytes_with_fmts(
    max_ctx: usize,
    n_swa: usize,
    n_full: usize,
    n_seqs: usize,
    swa_pages: usize,
    swa_fmt: crate::kivi::KvFmt,
    full_fmt: crate::kivi::KvFmt,
    full_extra_per_page: usize,
) -> usize {
    let tail_swa = if swa_fmt.is_kivi() { crate::kivi::tail_region_bytes(n_seqs, n_swa) } else { 0 };
    let tail_full = if full_fmt.is_kivi() { crate::kivi::tail_region_bytes(n_seqs, n_full) } else { 0 };
    pool_bytes_hybrid(max_ctx, n_swa, n_full, n_seqs, swa_pages, swa_fmt.page_bytes(), full_fmt.page_bytes() + full_extra_per_page)
        + tail_swa + tail_full
}

impl PagedKv {
    /// allocate the two pools and one empty page table pair per sequence; the prefill fills them.
    /// `n_swa`/`n_full` are slot counts; the pools hold one set of pages per sequence.
    pub fn new(gpu: &Gpu, max_ctx: usize, n_swa: usize, n_full: usize, n_seqs: usize, swa_pages: usize, kvb: usize) -> PagedKv {
        Self::new_hybrid(gpu, max_ctx, n_swa, n_full, n_seqs, swa_pages, kvb, false)
    }

    pub fn new_hybrid(gpu: &Gpu, max_ctx: usize, n_swa: usize, n_full: usize, n_seqs: usize, swa_pages: usize, kvb: usize, full_kv4: bool) -> PagedKv {
        Self::new_hybrid_all(gpu, max_ctx, n_swa, n_full, n_seqs, swa_pages, kvb, full_kv4, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_hybrid_all(gpu: &Gpu, max_ctx: usize, n_swa: usize, n_full: usize, n_seqs: usize, swa_pages: usize, kvb: usize, full_kv4: bool, swa_kv4: bool) -> PagedKv {
        let n_pages = max_ctx.div_ceil(KV_BLK);
        Self::new_budgeted_hybrid_all(gpu, max_ctx, n_swa, n_full, n_seqs, swa_pages, swa_pages * n_seqs, n_pages * n_seqs, kvb, full_kv4, swa_kv4)
    }

    /// Allocate pools with explicit page counts `(swa_pool_pages, full_pool_pages)` chosen by the
    /// page budget, independent of `n_seqs * ctx`. Each sequence still gets a full-width page table
    /// (`swa_table_len` and `ceil(max_ctx/32)` entries) so any sequence can grow up to `max_ctx`
    /// while the pool is shared across all active sequences and cached prefixes.
    #[allow(clippy::too_many_arguments)]
    pub fn new_budgeted(
        gpu: &Gpu,
        max_ctx: usize,
        n_swa: usize,
        n_full: usize,
        n_seqs: usize,
        swa_table_len: usize,
        swa_pool_pages: usize,
        full_pool_pages: usize,
        kvb: usize,
    ) -> PagedKv {
        Self::new_budgeted_hybrid_all(gpu, max_ctx, n_swa, n_full, n_seqs, swa_table_len, swa_pool_pages, full_pool_pages, kvb, false, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_budgeted_hybrid(
        gpu: &Gpu,
        max_ctx: usize,
        n_swa: usize,
        n_full: usize,
        n_seqs: usize,
        swa_table_len: usize,
        swa_pool_pages: usize,
        full_pool_pages: usize,
        kvb: usize,
        full_kv4: bool,
    ) -> PagedKv {
        Self::new_budgeted_hybrid_all(gpu, max_ctx, n_swa, n_full, n_seqs, swa_table_len, swa_pool_pages, full_pool_pages, kvb, full_kv4, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_fmts(
        gpu: &Gpu,
        max_ctx: usize,
        n_swa: usize,
        n_full: usize,
        n_seqs: usize,
        swa_pages: usize,
        kvb: usize,
        full_fmt: crate::kivi::KvFmt,
        swa_fmt: crate::kivi::KvFmt,
    ) -> PagedKv {
        Self::new_with_fmts_loc(gpu, max_ctx, n_swa, n_full, n_seqs, swa_pages, kvb, full_fmt, swa_fmt, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_fmts_loc(
        gpu: &Gpu,
        max_ctx: usize,
        n_swa: usize,
        n_full: usize,
        n_seqs: usize,
        swa_pages: usize,
        kvb: usize,
        full_fmt: crate::kivi::KvFmt,
        swa_fmt: crate::kivi::KvFmt,
        full_host: bool,
    ) -> PagedKv {
        let n_pages = max_ctx.div_ceil(KV_BLK);
        Self::new_budgeted_with_fmts_loc(gpu, max_ctx, n_swa, n_full, n_seqs, swa_pages, swa_pages * n_seqs, n_pages * n_seqs, kvb, full_fmt, swa_fmt, full_host)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_budgeted_hybrid_all(
        gpu: &Gpu,
        max_ctx: usize,
        n_swa: usize,
        n_full: usize,
        n_seqs: usize,
        swa_table_len: usize,
        swa_pool_pages: usize,
        full_pool_pages: usize,
        kvb: usize,
        full_kv4: bool,
        swa_kv4: bool,
    ) -> PagedKv {
        let base_fmt = if kvb == 1 { crate::kivi::KvFmt::Kv8 } else { crate::kivi::KvFmt::Fp16 };
        let full_fmt = if full_kv4 { crate::kivi::KvFmt::Kv4 } else { base_fmt };
        let swa_fmt = if swa_kv4 { crate::kivi::KvFmt::Kv4 } else { base_fmt };
        Self::new_budgeted_with_fmts_loc(gpu, max_ctx, n_swa, n_full, n_seqs, swa_table_len, swa_pool_pages, full_pool_pages, kvb, full_fmt, swa_fmt, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_budgeted_with_fmts(
        gpu: &Gpu,
        max_ctx: usize,
        n_swa: usize,
        n_full: usize,
        n_seqs: usize,
        swa_table_len: usize,
        swa_pool_pages: usize,
        full_pool_pages: usize,
        kvb: usize,
        full_fmt: crate::kivi::KvFmt,
        swa_fmt: crate::kivi::KvFmt,
    ) -> PagedKv {
        Self::new_budgeted_with_fmts_loc(gpu, max_ctx, n_swa, n_full, n_seqs, swa_table_len, swa_pool_pages, full_pool_pages, kvb, full_fmt, swa_fmt, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_budgeted_with_fmts_loc(
        gpu: &Gpu,
        max_ctx: usize,
        n_swa: usize,
        n_full: usize,
        n_seqs: usize,
        swa_table_len: usize,
        swa_pool_pages: usize,
        full_pool_pages: usize,
        kvb: usize,
        full_fmt: crate::kivi::KvFmt,
        swa_fmt: crate::kivi::KvFmt,
        full_host: bool,
    ) -> PagedKv {
        assert!(n_seqs > 0, "a paged pool needs at least one sequence");
        let swa_keep = SWA_PAGES.min(swa_table_len);
        assert!(swa_table_len >= 5, "the sliding-window table must hold at least W=128 (5 pages)");
        assert!(swa_pool_pages >= swa_keep, "the sliding-window pool must hold at least one window");
        assert!(full_pool_pages > 0, "the full-attention pool needs at least one page");
        let n_pages = max_ctx.div_ceil(KV_BLK);
        let swa = PageClass::new_with_fmt_loc(gpu, n_swa, swa_pool_pages, kvb, swa_fmt, n_seqs, false);
        let full = PageClass::new_with_fmt_loc(gpu, n_full, full_pool_pages, kvb, full_fmt, n_seqs, full_host);
        // both parity buffers start fully unmapped (0xFF bytes = INVALID); every mapping is a device write
        let total = (swa_table_len + n_pages) * n_seqs;
        let init = vec![0xFFu8; total * 4];
        let tables = [gpu.buffer_with(&init), gpu.buffer_with(&init)];
        let seqs = (0..n_seqs).map(|cs| SeqSlot {
            swa: PageTable::new(vec![INVALID; swa_table_len], swa_table_len as u32, cs * swa_table_len),
            full: PageTable::new(vec![INVALID; n_pages], 0, swa_table_len * n_seqs + cs * n_pages),
            last_page: [-1, -1], n_pos: 0, swa_min_kpos: 0, cs,
        }).collect();
        PagedKv {
            swa, full, kvb,
            full_kv4: full_fmt.is_kv4(), swa_kv4: swa_fmt.is_kv4(),
            full_fmt, swa_fmt,
            swa_keep, seqs, max_ctx, tables, table_len: [swa_table_len, n_pages], freed: 0,
        }
    }

    pub fn with_swa_keep(mut self, swa_keep: usize) -> Self {
        assert!(swa_keep >= 5 && swa_keep <= SWA_PAGES && swa_keep <= self.table_len[0],
                "invalid swa_keep {swa_keep} (table_len={})", self.table_len[0]);
        self.swa_keep = swa_keep;
        self
    }

    /// u32 offset of a sequence's table of `kind` in `tables[parity]`, and the stride between sequences
    pub fn pt_stripe(&self, kind: usize) -> (u32, u32) {
        let (base, len) = if kind == 0 { (0, self.table_len[0]) } else { (self.table_len[0] * self.seqs.len(), self.table_len[1]) };
        (base as u32, len as u32)
    }

    /// forget everything every sequence held; no buffer is reallocated (stale device table entries
    /// are unreachable because the next prefill maps every page it reads)
    pub fn clear(&mut self) {
        self.swa.pages = PageFreelist::new(self.swa.n_pages);
        self.full.pages = PageFreelist::new(self.full.n_pages);
        self.full.pages.mark_inval_all();
        for s in &mut self.seqs { s.swa.clear(); s.full.clear(); s.last_page = [-1, -1]; s.n_pos = 0; s.swa_min_kpos = 0; }
        self.freed = 0;
    }

    /// drop one sequence's pages and page tables; the other sequences keep theirs
    pub fn clear_seq(&mut self, seq: usize) {
        for kind in 0..2 {
            let pids: Vec<u32> = self.table(seq, kind).entries.iter().cloned().filter(|&p| p != INVALID).collect();
            for pid in pids { self.class(kind).pages.release(pid); }
            self.table(seq, kind).clear();
            self.seqs[seq].last_page[kind] = -1;
        }
        self.seqs[seq].n_pos = 0;
        self.seqs[seq].swa_min_kpos = 0;
    }

    pub fn free_pages(&self, kind: usize) -> usize {
        if kind == 0 { self.swa.pages.free_count() } else { self.full.pages.free_count() }
    }

    /// Pages a chunk of `t` positions at `p0` allocates: the unmapped pages of the range it *writes*
    /// (the rest of its read range is whatever the stream maps, and the reader gets that set).
    pub fn prefill_need(&self, seq: usize, kind: usize, p0: usize, t: usize) -> usize {
        let tab = if kind == 0 { &self.seqs[seq].swa } else { &self.seqs[seq].full };
        (p0 / KV_BLK..=(p0 + t - 1) / KV_BLK).filter(|&pg| tab.page_of[tab.index_of(pg)] != pg as i64).count()
    }

    /// Forget `at .. at + remove` of a stream (docs/shared-kv.md §7): unmap every page the range covers
    /// entirely, in both kinds, release their pids and mark them INVALID on the device. The frontier does
    /// not move and no other page moves: rows computed after the range keep its influence, and the range's
    /// pages are simply absent from the next reader's page set. A later prefill of the stream takes that
    /// set (the listed instantiation of the prefill tile); the decode readers do not take a page set yet.
    /// Returns the number of pages unmapped.
    pub fn forget(&mut self, seq: usize, at: usize, remove: usize) -> usize {
        let first = at.div_ceil(KV_BLK);
        let last = (at + remove) / KV_BLK;
        let mut n = 0;
        for kind in 0..2 {
            for page in first..last.max(first) {
                if let Some(pid) = self.table(seq, kind).unmap(page) {
                    self.class(kind).pages.release(pid);
                    self.freed += 1;
                    n += 1;
                }
            }
        }
        n
    }

    /// True when `seq` maps every logical page of `[lo, hi]` in `kind`: the range is the identity list.
    pub fn maps_range(&self, seq: usize, kind: usize, lo: usize, hi: usize) -> bool {
        let tab = if kind == 0 { &self.seqs[seq].swa } else { &self.seqs[seq].full };
        (lo..=hi).all(|page| tab.page_of[tab.index_of(page)] == page as i64)
    }

    /// The ascending logical pages of `[lo, hi]` that `seq` maps in `kind`: the page set a reader of
    /// that range is handed. An unmapped page is not in it; nothing else is recorded about it.
    pub fn mapped_pages(&self, seq: usize, kind: usize, lo: usize, hi: usize) -> Vec<u32> {
        let tab = if kind == 0 { &self.seqs[seq].swa } else { &self.seqs[seq].full };
        (lo..=hi).filter(|&page| tab.page_of[tab.index_of(page)] == page as i64).map(|page| page as u32).collect()
    }

    /// release every logical page below `first_page`. Host table only: a retired page is outside the
    /// live window, so no kernel reads its table index until a new page is set there. GPU idle.
    pub fn retire_before(&mut self, seq: usize, kind: usize, first_page: usize) {
        let tab = if kind == 0 { &self.seqs[seq].swa } else { &self.seqs[seq].full };
        let stale: Vec<usize> = (0..tab.len()).filter_map(|i| {
            let pg = tab.page_of[i];
            (pg >= 0 && (pg as usize) < first_page).then_some(pg as usize)
        }).collect();
        for pg in stale {
            if let Some(pid) = self.table(seq, kind).unset(pg) {
                self.class(kind).pages.release(pid);
                self.freed += 1;
            }
        }
    }

    /// Map the pages a paged prefill chunk of `t` positions ending at `p0 + t` *writes*; the history it
    /// reads is whatever the stream already maps (the attention runs page-direct, so the sliding window
    /// reads its history and the chunk's own pages through the table at once, `swa_pages`).
    ///
    /// Only the *configured* chunk size is page aligned; the last chunk of a prompt (and the start of a
    /// resumed prefill) can end anywhere, so the first/last page can be one an earlier chunk already
    /// maps — its rows are then appended into the existing page.
    pub fn prepare_prefill(&mut self, seq: usize, kind: usize, p0: usize, t: usize) {
        let copies = self.prepare_prefill_cow(seq, kind, p0, t);
        assert!(copies.is_empty(),
            "prepare_prefill cannot write to a shared page without COW copy; use prepare_prefill_cow");
    }

    /// Like `prepare_prefill`, but if any page inside the *written* range `[p0/32 ..= (p0+t-1)/32]`
    /// is already mapped and shared (`refs > 1`), allocates a private copy via `cow` and returns
    /// `(src_pid, dst_pid)` pairs for `k_page_copy` to execute before the write kernels run.
    pub fn prepare_prefill_cow(&mut self, seq: usize, kind: usize, p0: usize, t: usize) -> Vec<(u32, u32)> {
        let (_, hi) = prefill_range_from(kind, p0, t, 0);
        let mut copies = Vec::new();
        for page in p0 / KV_BLK..=hi {
            let idx = self.table(seq, kind).index_of(page);
            let old = self.table(seq, kind).page_of[idx];
            if old == page as i64 {
                // a page shared with another stream is copied before this chunk writes into it;
                // an existing private full page being written/overwritten bumps its generation so
                // per-pid Quest summarization re-scores it.
                if let Some(pair) = self.cow(seq, kind, page) {
                    copies.push(pair);
                } else if kind == 1 {
                    let pid = self.table(seq, 1).entries[idx];
                    if pid != INVALID {
                        self.full.pages.bump_gen(pid);
                    }
                }
                continue;
            }
            if old >= 0 {
                // only a wrapping sliding-window table can hold another page at this index
                assert!(kind == 0, "full-attention page {page} is already mapped by page {old}");
                let pid = self.table(seq, kind).entries[idx];
                self.class(kind).release(pid);
                self.freed += 1;
            }
            let pid = self.class(kind).alloc();
            self.table(seq, kind).set(page, pid);
        }
        if hi as i64 > self.seqs[seq].last_page[kind] { self.seqs[seq].last_page[kind] = hi as i64; }
        copies
    }

    /// Device VRAM bytes held by paged pools + page tables (excludes host-offloaded `--kv-host` pools).
    pub fn bytes(&self) -> usize {
        (if self.swa.host { 0 } else { self.swa.bytes() })
            + (if self.full.host { 0 } else { self.full.bytes() })
            + self.tables[0].length() + self.tables[1].length()
    }

    /// Pinned Host-RAM bytes held by host-offloaded paged pools (`--kv-host`).
    pub fn host_bytes(&self) -> usize {
        (if self.swa.host { self.swa.bytes() } else { 0 })
            + (if self.full.host { self.full.bytes() } else { 0 })
    }

    fn class(&mut self, kind: usize) -> &mut PageClass { if kind == 0 { &mut self.swa } else { &mut self.full } }
    fn table(&mut self, seq: usize, kind: usize) -> &mut PageTable {
        if kind == 0 { &mut self.seqs[seq].swa } else { &mut self.seqs[seq].full }
    }

    /// Give this step the pages it will write/read: allocate the page it starts (if any) and retire the
    /// page that just fell out of the sliding-window ring. Two steps may be in flight; the page written
    /// to an index here is never read by them (a full-attention step reads at most page
    /// `floor((pos-1)/32)`, a sliding-window ring's wrapped-out index is older than the previous step's
    /// window), which is why the table entry can be updated in both parities.
    pub fn prepare(&mut self, seq: usize, pos: usize) {
        let copies = self.prepare_cow(seq, pos);
        assert!(copies[0].is_none() && copies[1].is_none(),
            "prepare cannot write to a shared page without COW copy; use prepare_cow");
    }

    /// Like `prepare`, plus COW on `pos / KV_BLK` when a sequence forks mid-page (e.g. shared
    /// unaligned prefix). Returns `[swa_copy, full_copy]` as `Option<(src_pid, dst_pid)>` for
    /// `k_page_copy` before the decode attention kernel writes the new row.
    pub fn prepare_cow(&mut self, seq: usize, pos: usize) -> [Option<(u32, u32)>; 2] {
        assert_eq!(pos, self.seqs[seq].n_pos, "paged decode steps must be encoded in position order");
        let mut copies = [None, None];
        for kind in 0..2 {
            let page = pos / KV_BLK;
            let lastp = self.seqs[seq].last_page[kind];
            if lastp == page as i64 {
                copies[kind] = self.cow(seq, kind, page);
                continue;
            }
            assert_eq!(page as i64, lastp + 1, "paged KV positions jumped a page (kind {kind}, pos {pos})");
            let (wrap, old) = { let t = self.table(seq, kind); (t.wrap, t.entry(page)) };
            if old != INVALID {
                assert!(wrap > 0, "full-attention page table ran out at {pos}");
                self.class(kind).release(old);
                self.freed += 1;
            }
            let pid = self.class(kind).alloc();
            self.table(seq, kind).set(page, pid);
            self.seqs[seq].last_page[kind] = page as i64;
            // the decode window keeps `self.swa_keep` pages; with the prefill table wider than that, retire
            // the page that just left it (`page - swa_keep` is older than the previous step's window)
            let swa_keep = self.swa_keep;
            if kind == 0 && page >= swa_keep {
                if let Some(pid) = self.table(seq, kind).unset(page - swa_keep) {
                    self.class(kind).pages.release(pid);
                    self.freed += 1;
                }
            }
        }
        self.seqs[seq].n_pos = pos + 1;
        copies
    }

    /// Prepare pages for a speculative verify block `[pos .. pos + ntok)` (`1 <= ntok <= 8`) on `seq`.
    /// Defers SWA page retirement until `commit_verify` so rolling back a newly allocated page never
    /// evicts a still-live SWA page (`swa.wrap > SWA_PAGES`).
    pub fn prepare_verify(&mut self, seq: usize, pos: usize, ntok: usize) -> Vec<(usize, u32, u32)> {
        assert!(ntok >= 1 && ntok <= KV_BLK, "verify block size {ntok} out of range");
        assert_eq!(pos, self.seqs[seq].n_pos, "verify block must start at seq.n_pos");
        let mut copies = Vec::new();
        for p in pos..pos + ntok {
            let page = p / KV_BLK;
            for kind in 0..2 {
                let lastp = self.seqs[seq].last_page[kind];
                if lastp == page as i64 {
                    if let Some((src, dst)) = self.cow(seq, kind, page) {
                        copies.push((kind, src, dst));
                    }
                    continue;
                }
                assert_eq!(page as i64, lastp + 1, "verify jumped a page (kind {kind}, pos {p})");
                let (wrap, old) = { let t = self.table(seq, kind); (t.wrap, t.entry(page)) };
                if old != INVALID {
                    assert!(wrap > 0, "full-attention page table ran out at {p}");
                    self.class(kind).release(old);
                    self.freed += 1;
                }
                let pid = self.class(kind).alloc();
                self.table(seq, kind).set(page, pid);
                self.seqs[seq].last_page[kind] = page as i64;
            }
        }
        self.seqs[seq].n_pos = pos + ntok;
        copies
    }

    /// Finalize a speculative verify block `[pos .. pos + ntok)` keeping the committed prefix
    /// `[pos .. pos + acc)` (`1 <= acc <= ntok`). Releases any freshly allocated rejected pages
    /// and retires SWA pages outside the committed window.
    pub fn commit_verify(&mut self, seq: usize, pos: usize, acc: usize, ntok: usize) {
        assert!(acc >= 1 && acc <= ntok, "commit_verify acc={acc} ntok={ntok}");
        assert_eq!(self.seqs[seq].n_pos, pos + ntok, "commit_verify n_pos mismatch");
        let first_page = pos / KV_BLK;
        let last_committed = (pos + acc - 1) / KV_BLK;
        let last_alloc = (pos + ntok - 1) / KV_BLK;
        for kind in 0..2 {
            for page in (last_committed + 1)..=last_alloc {
                if let Some(pid) = self.table(seq, kind).unset(page) {
                    self.class(kind).pages.release(pid);
                    self.freed += 1;
                }
            }
            self.seqs[seq].last_page[kind] = last_committed as i64;
        }
        let swa_keep = self.swa_keep;
        for page in first_page..=last_committed {
            if page >= swa_keep {
                if let Some(pid) = self.table(seq, 0).unset(page - swa_keep) {
                    self.class(0).pages.release(pid);
                    self.freed += 1;
                }
            }
        }
        self.seqs[seq].n_pos = pos + acc;
    }

    /// copy-on-write: make the page at `page` writable, returning (src, dst) for `k_page_copy` when it
    /// was shared. No-op for a page with a single owner.
    pub fn cow(&mut self, seq: usize, kind: usize, page: usize) -> Option<(u32, u32)> {
        let pid = self.table(seq, kind).entry(page);
        assert_ne!(pid, INVALID, "cow of an unmapped page");
        if self.class(kind).pages.refs(pid) == 1 { return None; }
        let dst = self.class(kind).alloc();
        self.class(kind).pages.release(pid);
        self.table(seq, kind).set(page, dst);
        Some((pid, dst))
    }

    /// share every page of a table with another sequence, for prefix pinning
    pub fn share(&mut self, seq: usize, kind: usize) {
        let pids: Vec<u32> = self.table(seq, kind).entries.iter().cloned().filter(|&p| p != INVALID).collect();
        for pid in pids { self.class(kind).pages.incref(pid); }
    }

    /// Map an already-live physical page `pid` into `dst_seq`'s table at logical page `dst_page`,
    /// incrementing its refcount (Phase 3d prefix sharing & NoPE full-slot assembly).
    pub fn share_page(&mut self, dst_seq: usize, kind: usize, dst_page: usize, pid: u32) {
        assert_ne!(pid, INVALID, "share_page of INVALID pid");
        let n_pages = self.class(kind).n_pages;
        assert!((pid as usize) < n_pages, "share_page pid {pid} out of range ({n_pages})");
        assert!(self.class(kind).pages.refs(pid) > 0, "share_page of unallocated pid {pid}");
        let idx = self.table(dst_seq, kind).index_of(dst_page);
        let old = self.table(dst_seq, kind).entries[idx];
        if old != INVALID {
            self.class(kind).pages.release(old);
            self.freed += 1;
        }
        self.class(kind).pages.incref(pid);
        self.table(dst_seq, kind).set(dst_page, pid);
        if dst_page as i64 > self.seqs[dst_seq].last_page[kind] {
            self.seqs[dst_seq].last_page[kind] = dst_page as i64;
        }
    }

    /// Share `count` consecutive logical pages from `src_seq[src_page0..]` into `dst_seq[dst_page0..]`.
    /// For full-attention slots (`kind == 1`), `src_page0` and `dst_page0` may differ arbitrarily
    /// because global attention is NoPE (caller asserts `rope.dimension_count == 0`).
    pub fn share_range(&mut self, src_seq: usize, dst_seq: usize, kind: usize, src_page0: usize, dst_page0: usize, count: usize) {
        let mut pids = Vec::with_capacity(count);
        for i in 0..count {
            let sp = src_page0 + i;
            let tab = if kind == 0 { &self.seqs[src_seq].swa } else { &self.seqs[src_seq].full };
            let idx = tab.index_of(sp);
            assert_eq!(tab.page_of[idx], sp as i64, "share_range: src seq {src_seq} kind {kind} page {sp} is not mapped");
            pids.push(tab.entries[idx]);
        }
        for (i, pid) in pids.into_iter().enumerate() {
            self.share_page(dst_seq, kind, dst_page0 + i, pid);
        }
    }

    /// Pin an existing live page (e.g. held by a PrefixCache entry).
    pub fn pin_pid(&mut self, kind: usize, pid: u32) {
        assert!(self.class(kind).pages.refs(pid) > 0, "pin_pid of unallocated pid {pid}");
        self.class(kind).pages.incref(pid);
    }

    /// Unpin a page held by a PrefixCache entry, returning true if it became free.
    pub fn unpin_pid(&mut self, kind: usize, pid: u32) -> bool {
        let freed = self.class(kind).pages.release(pid);
        if freed { self.freed += 1; }
        freed
    }

    /// Refcount of a physical page id.
    pub fn pid_refs(&self, kind: usize, pid: u32) -> u32 {
        if kind == 0 { self.swa.pages.refs(pid) } else { self.full.pages.refs(pid) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alloc_release_reuses_ids() {
        let mut f = PageFreelist::new(3);
        assert_eq!(f.free_count(), 3);
        let a = f.alloc();
        let b = f.alloc();
        assert_ne!(a, b);
        assert_eq!(f.live(), 2);
        assert!(f.release(a));
        assert_eq!(f.free_count(), 2);       // page 2 was never handed out
        assert_eq!(f.alloc(), 2);            // first in, first out: `a` goes to the back
        assert_eq!(f.alloc(), a);
        assert_eq!(f.live(), 3);
    }

    #[test]
    fn refcounts_hold_until_last_owner() {
        let mut f = PageFreelist::new(1);
        let p = f.alloc();
        f.incref(p);
        assert_eq!(f.refs(p), 2);
        assert!(!f.release(p));              // 2 -> 1: still shared
        assert_eq!(f.free_count(), 0);
        assert!(f.release(p));               // last owner: the page goes back to the free list
        assert_eq!(f.free_count(), 1);
        // a COW target comes from the page that was just released
        assert_eq!(f.alloc(), p);
    }

    #[test]
    fn alloc_is_first_in_first_out() {
        // the disk tier keeps pid reuse at least a whole page boundary away from a release, which only
        // works if a released pid goes to the back of the queue
        let mut f = PageFreelist::new(3);
        let (a, _b) = (f.alloc(), f.alloc());   // 0, 1; free: [2]
        f.release(a);                          // free: [2, 0]
        assert_eq!(f.alloc(), 2);
        assert_eq!(f.alloc(), a);
    }

    #[test]
    #[should_panic(expected = "double release")]
    fn double_release_panics() {
        let mut f = PageFreelist::new(1);
        let p = f.alloc();
        f.release(p);
        f.release(p);
    }

    #[test]
    fn swa_table_wraps_and_full_table_does_not() {
        assert_eq!(SWA_PAGES, 33);
        assert_eq!(table_index(0, SWA_PAGES as u32), 0);
        assert_eq!(table_index(SWA_PAGES, SWA_PAGES as u32), 0);
        assert_eq!(table_index(SWA_PAGES + 7, SWA_PAGES as u32), 7);
        assert_eq!(table_index(127, 0), 127);
    }

    #[test]
    fn layout_bytes_match_the_design_table() {
        // one page per slot is 2 * NKV * 32 * HD elements: 128 KiB in fp16, 64 KiB with kv8
        assert_eq!(page_bytes(2), 128 << 10);
        assert_eq!(page_bytes(1), 64 << 10);
        // 33 swa pages + 128 full pages at a 4K context, 40 + 8 slots
        for (kvb, pages) in [(2usize, 128usize << 10), (1, 64 << 10)] {
            let b = pool_bytes(4096, SWA_SLOTS, FULL_SLOTS, 1, SWA_PAGES, kvb);
            assert_eq!(b, 40 * 33 * pages + 8 * 128 * pages + (33 + 128) * 8);
        }
        assert_eq!(pool_bytes(4096, SWA_SLOTS, FULL_SLOTS, 1, SWA_PAGES, 2), 173_015_040 + 134_217_728 + 1288);
        assert_eq!(pool_bytes(4096, SWA_SLOTS, FULL_SLOTS, 1, SWA_PAGES, 1), (173_015_040 + 134_217_728) / 2 + 1288);
        // a second sequence doubles the pages and adds its own tables, nothing else
        assert_eq!(pool_bytes(4096, SWA_SLOTS, FULL_SLOTS, 2, SWA_PAGES, 2),
            2 * (173_015_040 + 134_217_728) + 2 * 1288);
        // a prefill needs the window plus the chunk's pages; 256 adds 8 pages per sequence
        assert_eq!(swa_pages(256), 41);
        assert_eq!(swa_pages(1024), 65);
        assert_eq!(pool_bytes(4096, SWA_SLOTS, FULL_SLOTS, 1, 41, 2),
            40 * 41 * (128 << 10) + 8 * 128 * (128 << 10) + (41 + 128) * 8);
        // one page id spans every slot of its kind: 2.5 MiB for the 40 sliding-window slots and 512 KiB
        // for the 8 full-attention slots in kv8 (double that in fp16)
        assert_eq!(SWA_SLOTS * page_bytes(1), 2_621_440);   // 2.5 MiB
        assert_eq!(FULL_SLOTS * page_bytes(1), 512 << 10);
        assert_eq!(SWA_SLOTS * page_bytes(2), 5 << 20);
    }

    #[test]
    fn row_addresses_follow_the_slot_major_layout() {
        // page 2, slot 3 of 5, K, group 0, offset 0
        assert_eq!(row_elems(5, 2, 3, 0, 0, 0), ((3 * 5 + 2) * 2 * NKV) * (KV_BLK * HD));
        assert_eq!(row_elems(5, 2, 3, 1, 0, 0), ((3 * 5 + 2) * 2 * NKV + NKV) * (KV_BLK * HD));
        assert_eq!(row_elems(5, 2, 3, 0, 7, 31), ((3 * 5 + 2) * 2 * NKV + 7) * (KV_BLK * HD) + 31 * HD);
    }

    #[test]
    fn budget_pages_splits_and_respects_bounds() {
        // 1000 MiB fp16: SWA page = 5 MiB (40 slots), full page = 1 MiB (8 slots)
        let (s, f) = budget_pages(1000 << 20, SWA_SLOTS, FULL_SLOTS, 41, 8, 200, 1000, 2, Some(0.5)).unwrap();
        assert_eq!(s, 100);
        assert_eq!(f, 500);
        assert!(s * SWA_SLOTS * page_bytes(2) + f * FULL_SLOTS * page_bytes(2) <= (1000 << 20));

        // kv8 halves page bytes: same 1000 MiB gives 2x pages
        let (s8, f8) = budget_pages(1000 << 20, SWA_SLOTS, FULL_SLOTS, 41, 8, 400, 2000, 1, Some(0.5)).unwrap();
        assert_eq!(s8, 200);
        assert_eq!(f8, 1000);

        // If full hits cap, leftover bytes spill to SWA
        let (s2, f2) = budget_pages(1000 << 20, SWA_SLOTS, FULL_SLOTS, 41, 8, 200, 100, 2, Some(0.5)).unwrap();
        assert_eq!(f2, 100);
        assert_eq!(s2, 180); // 100 MiB full + 900 MiB SWA = 180 SWA pages

        // Too small for minimums -> Err
        let err = budget_pages(100 << 20, SWA_SLOTS, FULL_SLOTS, 41, 8, 200, 1000, 2, None).unwrap_err();
        assert!(err.contains("smaller than the minimum"), "{err}");
    }

    #[test]
    fn dynamic_kv4_plan_sizes_swa_to_active_streams_and_gives_surplus_to_full() {
        let swa_pb = page_bytes(1); // KV8 SWA
        let full_pb = crate::kv4::KV4_PAGE_BYTES;
        let chunk = 256;
        let swa_min = swa_pages(chunk);

        // 4 streams @ 984 MiB & 32K ctx: SWA covers all 4 active windows + chunk, Full gets >2000 pages (>64K tok)
        let (swa_max, split) = dynamic_swa_plan(984 << 20, SWA_SLOTS, swa_pb, swa_min, 4, chunk, true, None);
        let (s4, f4) = budget_pages_hybrid(984 << 20, SWA_SLOTS, FULL_SLOTS, swa_min, 8, swa_max, 8192, swa_pb, full_pb, split).unwrap();
        assert!(s4 >= SWA_PAGES * 4 + 8 && s4 <= swa_max, "s4={s4} swa_max={swa_max}");
        assert!(f4 > 2000, "expected >2000 KV4 full pages, got {f4}");

        // 1 stream @ 984 MiB: SWA stays lean (~42 pages), Full absorbs almost entire budget (>3000 pages)
        let (swa_max1, split1) = dynamic_swa_plan(984 << 20, SWA_SLOTS, swa_pb, swa_min, 1, chunk, true, None);
        let (s1, f1) = budget_pages_hybrid(984 << 20, SWA_SLOTS, FULL_SLOTS, swa_min, 8, swa_max1, 8192, swa_pb, full_pb, split1).unwrap();
        assert!(s1 >= swa_min && s1 < s4, "s1={s1} should be leaner than s4={s4}");
        assert!(f1 > 3000, "expected >3000 KV4 full pages for 1 stream, got {f1}");

        // Tight budget (256 MiB, 4 streams): clamps split to 0.45 without failing or starving Full
        let (swa_max_t, split_t) = dynamic_swa_plan(256 << 20, SWA_SLOTS, swa_pb, swa_min, 4, chunk, true, None);
        let (st, ft) = budget_pages_hybrid(256 << 20, SWA_SLOTS, FULL_SLOTS, swa_min, 8, swa_max_t, 8192, swa_pb, full_pb, split_t).unwrap();
        assert!(st >= swa_min && ft > 400, "st={st} ft={ft}");

        // Explicit INK_PAGE_SPLIT override is always respected verbatim
        let (_, ov) = dynamic_swa_plan(984 << 20, SWA_SLOTS, swa_pb, swa_min, 4, chunk, true, Some(0.6));
        assert_eq!(ov, Some(0.6));

        // --kv4-all (WHT-KV4 SWA = 34 KiB/slot) frees ~160 MiB at 4 streams -> >550 extra full pages (>17K tok)
        let (swa_max_all, split_all) = dynamic_swa_plan(984 << 20, SWA_SLOTS, full_pb, swa_min, 4, chunk, true, None);
        let (s4_all, f4_all) = budget_pages_hybrid(984 << 20, SWA_SLOTS, FULL_SLOTS, swa_min, 8, swa_max_all, 8192, full_pb, full_pb, split_all).unwrap();
        assert!(s4_all >= SWA_PAGES * 4 + 8 && f4_all > f4 + 550, "expected kv4-all f4_all={f4_all} > f4+550 ({})", f4 + 550);

        // --swa-window 128 (swa_keep=5) + --kv4-all shrinks 4-stream SWA to ~28-48 pages -> >3200 full pages (>100K tok)
        assert_eq!(swa_keep_pages(128), 5);
        assert_eq!(swa_keep_pages(256), 9);
        assert_eq!(swa_keep_pages(1024), SWA_PAGES);
        let swa_min_128 = swa_pages_for(128, chunk);
        let (swa_max_128, split_128) = dynamic_swa_plan_for(984 << 20, SWA_SLOTS, full_pb, swa_min_128, 4, chunk, true, 5, None);
        let (s4_128, f4_128) = budget_pages_hybrid(984 << 20, SWA_SLOTS, FULL_SLOTS, swa_min_128, 8, swa_max_128, 8192, full_pb, full_pb, split_128).unwrap();
        assert!(s4_128 >= 5 * 4 + 8 && s4_128 < 64 && f4_128 > f4_all + 500, "s4_128={s4_128} f4_128={f4_128} f4_all={f4_all}");
    }

    #[test]
    fn seq_page_demand_accounts_for_boundary_slack() {
        assert_eq!(seq_page_demand(1), (1, 1));
        assert_eq!(seq_page_demand(32), (1, 1));
        assert_eq!(seq_page_demand(33), (2, 2));
        assert_eq!(seq_page_demand(1024), (32, 32));
        assert_eq!(seq_page_demand(1056), (33, 33));
        // Past 33 pages (1056 tokens), prepare() allocates before retiring page-33 -> 34 SWA pages peak
        assert_eq!(seq_page_demand(1057), (34, 34));
        assert_eq!(seq_page_demand(4096), (34, 128));
    }

    #[test]
    fn freelist_stress_invariants() {
        // Deterministic pseudo-random alloc/incref/release stress: live + free == n_pages always,
        // no double allocation, refcounts strictly non-negative.
        let n = 64;
        let mut f = PageFreelist::new(n);
        let mut held: Vec<u32> = Vec::new();
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            rng >> 32
        };
        for _ in 0..5000 {
            let op = next() % 3;
            if op == 0 && f.free_count() > 0 {
                let p = f.alloc();
                assert_eq!(f.refs(p), 1);
                held.push(p);
            } else if op == 1 && !held.is_empty() {
                let idx = (next() as usize) % held.len();
                let p = held[idx];
                f.incref(p);
                held.push(p);
            } else if !held.is_empty() {
                let idx = (next() as usize) % held.len();
                let p = held.swap_remove(idx);
                let became_free = f.release(p);
                assert_eq!(became_free, f.refs(p) == 0);
            }
            assert_eq!(f.live() + f.free_count(), n);
        }
        for p in held { f.release(p); }
        assert_eq!(f.live(), 0);
        assert_eq!(f.free_count(), n);
    }
}
