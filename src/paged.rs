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
/// 32 visible pages + one slack page for a window that does not start on a page boundary
pub const SWA_PAGES: usize = EXT.div_ceil(KV_BLK) + 1;
/// sliding-window pages a sequence needs while a prefill chunk is in flight: the 33-page decode
/// window plus the chunk's own pages (one attention dispatch reads its whole window and itself)
pub fn swa_pages(chunk: usize) -> usize { SWA_PAGES + chunk.div_ceil(KV_BLK) }
/// first/last logical page a prefill chunk's queries read: full attention from its first position,
/// sliding-window from the oldest key of the first query's window
pub fn prefill_range(kind: usize, p0: usize, t: usize) -> (usize, usize) {
    prefill_range_from(kind, p0, t, 0)
}
/// `prefill_range` with an optional key-position floor `min_kpos` (used during SWA bounded replay
/// so unpopulated pages before `min_kpos` are never allocated or read).
pub fn prefill_range_from(kind: usize, p0: usize, t: usize, min_kpos: usize) -> (usize, usize) {
    let end = p0 + t;
    let lo = if kind == 0 {
        (p0 + 1).saturating_sub(EXT).max(min_kpos) / KV_BLK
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
pub struct PageFreelist { pub n_pages: usize, refs: Vec<u32>, free: std::collections::VecDeque<u32> }

impl PageFreelist {
    pub fn new(n_pages: usize) -> PageFreelist {
        assert!(n_pages <= INVALID as usize, "too many pages");
        PageFreelist { n_pages, refs: vec![0; n_pages], free: (0..n_pages as u32).collect() }
    }
    pub fn live(&self) -> usize { self.refs.iter().filter(|&&r| r > 0).count() }
    pub fn free_count(&self) -> usize { self.free.len() }
    pub fn refs(&self, pid: u32) -> u32 { self.refs[pid as usize] }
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
        PageFreelist { n_pages, refs, free: free.into_iter().collect() }
    }
    /// a fresh page has one owner
    pub fn alloc(&mut self) -> u32 {
        let pid = self.free.pop_front().expect("paged KV pool exhausted: no free page id");
        debug_assert_eq!(self.refs[pid as usize], 0);
        self.refs[pid as usize] = 1;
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
        if *r == 0 { self.free.push_back(pid); true } else { false }
    }
}

/// a page pool: the device buffer plus the allocator. Slot/page addressing matches hip_paged.hip.
pub struct PageClass {
    pub buf: Buf,
    pub n_slots: usize,
    pub n_pages: usize,
    /// bytes per K/V element: 2 fp16, 1 with --kv8
    pub kvb: usize,
    pub pages: PageFreelist,
}

impl PageClass {
    pub fn new(gpu: &Gpu, n_slots: usize, n_pages: usize, kvb: usize) -> PageClass {
        assert!(n_pages > 0, "a page pool needs at least one page");
        let buf = gpu.buffer(n_slots * n_pages * page_bytes(kvb));
        PageClass { buf, n_slots, n_pages, kvb, pages: PageFreelist::new(n_pages) }
    }
    pub fn bytes(&self) -> usize { self.buf.length() }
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

/// bytes `PagedKv::new` allocates, without touching the GPU. `n_swa`/`n_full` are slot counts;
/// each of `n_seqs` sequences owns `swa_pages` sliding-window pages and `ceil(max_ctx/32)`
/// full-attention pages, and a table for each kind.
pub fn pool_bytes(max_ctx: usize, n_swa: usize, n_full: usize, n_seqs: usize, swa_pages: usize, kvb: usize) -> usize {
    let pb = page_bytes(kvb);
    let (sp, fp) = (swa_pages * n_seqs, max_ctx.div_ceil(KV_BLK) * n_seqs);
    (n_swa * sp + n_full * fp) * pb + table_bytes(sp, fp)
}

impl PagedKv {
    /// allocate the two pools and one empty page table pair per sequence; the prefill fills them.
    /// `n_swa`/`n_full` are slot counts; the pools hold one set of pages per sequence.
    pub fn new(gpu: &Gpu, max_ctx: usize, n_swa: usize, n_full: usize, n_seqs: usize, swa_pages: usize, kvb: usize) -> PagedKv {
        assert!(n_seqs > 0, "a paged pool needs at least one sequence");
        assert!(swa_pages >= SWA_PAGES, "the sliding-window table must hold the whole window");
        let n_pages = max_ctx.div_ceil(KV_BLK);
        let swa = PageClass::new(gpu, n_swa, swa_pages * n_seqs, kvb);
        let full = PageClass::new(gpu, n_full, n_pages * n_seqs, kvb);
        // both parity buffers start fully unmapped (0xFF bytes = INVALID); every mapping is a device write
        let total = (swa_pages + n_pages) * n_seqs;
        let init = vec![0xFFu8; total * 4];
        let tables = [gpu.buffer_with(&init), gpu.buffer_with(&init)];
        let seqs = (0..n_seqs).map(|cs| SeqSlot {
            swa: PageTable::new(vec![INVALID; swa_pages], swa_pages as u32, cs * swa_pages),
            full: PageTable::new(vec![INVALID; n_pages], 0, swa_pages * n_seqs + cs * n_pages),
            last_page: [-1, -1], n_pos: 0, swa_min_kpos: 0, cs,
        }).collect();
        PagedKv { swa, full, kvb, seqs, max_ctx, tables, table_len: [swa_pages, n_pages], freed: 0 }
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

    /// pages of a prefill chunk's read range that are not mapped yet
    pub fn prefill_need(&self, seq: usize, kind: usize, p0: usize, t: usize) -> usize {
        self.prefill_need_from(seq, kind, p0, t, 0)
    }
    pub fn prefill_need_from(&self, seq: usize, kind: usize, p0: usize, t: usize, min_kpos: usize) -> usize {
        let (lo, hi) = prefill_range_from(kind, p0, t, min_kpos);
        let tab = if kind == 0 { &self.seqs[seq].swa } else { &self.seqs[seq].full };
        (lo..=hi).filter(|&pg| tab.page_of[tab.index_of(pg)] != pg as i64).count()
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

    /// Map the pages a paged prefill chunk of `t` positions ending at `p0 + t` reads. Both kinds map
    /// every page of their read range: the chunk's attention runs page-direct, so the sliding window
    /// needs its history *and* the chunk's own pages live at once (`swa_pages`).
    ///
    /// Only the *configured* chunk size is page aligned; the last chunk of a prompt (and the start of a
    /// resumed prefill) can end anywhere, so the first/last page can be one an earlier chunk already
    /// maps — its rows are then appended into the existing page.
    pub fn prepare_prefill(&mut self, seq: usize, kind: usize, p0: usize, t: usize) {
        self.prepare_prefill_from(seq, kind, p0, t, 0);
    }
    pub fn prepare_prefill_from(&mut self, seq: usize, kind: usize, p0: usize, t: usize, min_kpos: usize) {
        let (lo, hi) = prefill_range_from(kind, p0, t, min_kpos);
        for page in lo..=hi {
            let idx = self.table(seq, kind).index_of(page);
            let old = self.table(seq, kind).page_of[idx];
            if old == page as i64 { continue; }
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
    }

    pub fn bytes(&self) -> usize {
        self.swa.bytes() + self.full.bytes() + self.tables[0].length() + self.tables[1].length()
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
        assert_eq!(pos, self.seqs[seq].n_pos, "paged decode steps must be encoded in position order");
        for kind in 0..2 {
            let page = pos / KV_BLK;
            let lastp = self.seqs[seq].last_page[kind];
            if lastp == page as i64 { continue; }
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
            // the decode window keeps SWA_PAGES pages; with the prefill table wider than that, retire
            // the page that just left it (page - 33 is older than the previous step's window)
            if kind == 0 && page >= SWA_PAGES {
                if let Some(pid) = self.table(seq, kind).unset(page - SWA_PAGES) {
                    self.class(kind).pages.release(pid);
                    self.freed += 1;
                }
            }
        }
        self.seqs[seq].n_pos = pos + 1;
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
}
