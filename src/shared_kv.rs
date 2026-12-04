//! Shared K/V contexts: one registry for every computed K/V range that another stream can read.
//!
//! A [`Ctx`] is the K/V of a closed, page-aligned token range **plus the two pieces of state a page
//! list cannot express**: the sliding-window tail and the 3-tap conv seam after the last token. With
//! those three, attaching a context is a page-table edit and a conv-state write — the reader never
//! recomputes a row it did not compute, and the rows it reads are exactly the rows its own decoder
//! would have produced for the same tokens (NoPE: a K/V row carries no position; the reader derives
//! `d = pos - p` from the logical page the row lands on).
//!
//! This is the *only* sharing protocol. Prefix reuse (`serve::ChunkCache`), `.ikv` cartridges and
//! the latent swarm all move K/V through this type; there is no second page registry and no
//! synthetic cache key, because a context carries the tokens its K/V belongs to.
//!
//! ```ignore
//! let id = kv.publish(&eng, slot, &tokens, 0, aligned, "solver-a", "attempt 2", 0, Publish::Share)?;
//! let m = kv.attach(&eng, reader, id, 0, 1, Aperture::Near)?;   // full + window + conv seam
//! assert_mounted_dense(&eng, &m)?;
//! kv.detach(&eng, m);
//! kv.release(&eng, id)?;
//! ```
//!
//! What the registry enforces before anyone reads:
//! - a published range is non-empty, page aligned, inside the source stream, and dense in the
//!   source's full-attention table; `tokens.len()` must equal the range length, so the token vector
//!   a reader keys on is the one the rows were computed from;
//! - `Share` pins the source pages, so a later write into a shared page COWs (the page table's
//!   refcount triggers `k_page_copy`) and cannot corrupt a context;
//! - `attach` validates the id, its length and gain against `max_ctx` and the pool, maps every
//!   logical page (a hole is an out-of-bounds GPU address, not a wrong answer) and installs the
//!   seam only for the reader's frontier — the position the seam actually describes;
//! - an attached context cannot be freed: `release` closes it, the last `detach` frees the pins.

use std::collections::BTreeMap;

use crate::engine::Engine;
use crate::engine::EXT;
use crate::paged::{KV_BLK, INVALID, SWA_PAGES};

/// Opaque handle to one published context.
pub type CtxId = u64;

/// `Near` also maps the context's sliding-window tail and installs its conv seam, so all 48 layer
/// executions of the reader's first query see it. `Far` maps full-attention pages only (8 layers;
/// the content-only control).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aperture { Near, Far }

impl Aperture {
    pub fn parse(s: &str) -> Option<Aperture> {
        match s.to_ascii_lowercase().as_str() {
            "near" => Some(Aperture::Near),
            "far" => Some(Aperture::Far),
            _ => None,
        }
    }
    pub fn label(&self) -> &'static str { match self { Aperture::Near => "near", Aperture::Far => "far" } }
}

/// How a context owns its pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Publish {
    /// refcounted page sharing (zero copies)
    Share,
    /// copy the rows into private pages (`share ≡ copy` gate, publisher-reuse safety)
    Copy,
    /// private zero-filled pages (the content-free control arm)
    Zero,
    /// real first full page, zero body and window (header-only control)
    Header,
}

impl Publish {
    pub fn parse(s: &str) -> Option<Publish> {
        match s.to_ascii_lowercase().as_str() {
            "real" | "share" | "pin" | "" => Some(Publish::Share),
            "copy" => Some(Publish::Copy),
            "zero" => Some(Publish::Zero),
            "header" => Some(Publish::Header),
            _ => None,
        }
    }
    pub fn label(&self) -> &'static str {
        match self { Publish::Share => "share", Publish::Copy => "copy", Publish::Zero => "zero", Publish::Header => "header" }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KvError {
    UnknownCtx(CtxId),
    AlreadyReleased(CtxId),
    Misaligned { what: &'static str, value: usize },
    EmptyRange,
    TokenCount { got: usize, want: usize },
    BeyondStream { end: usize, n_pos: usize },
    Hole { stream: usize, page: usize },
    OutOfRange { what: &'static str, value: usize, max: usize },
    NoPagedKv,
}

impl std::fmt::Display for KvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KvError::UnknownCtx(id) => write!(f, "unknown context {id}"),
            KvError::AlreadyReleased(id) => write!(f, "context {id} was already released"),
            KvError::Misaligned { what, value } => write!(f, "{what} {value} is not a multiple of {KV_BLK}"),
            KvError::EmptyRange => write!(f, "empty context range"),
            KvError::TokenCount { got, want } => write!(f, "context has {got} tokens for a {want}-token range"),
            KvError::BeyondStream { end, n_pos } => write!(f, "context end {end} beyond stream n_pos {n_pos}"),
            KvError::Hole { stream, page } => write!(f, "stream {stream} has a hole at page {page}"),
            KvError::OutOfRange { what, value, max } => write!(f, "{what} {value} exceeds {max}"),
            KvError::NoPagedKv => write!(f, "sharing requires paged K/V"),
        }
    }
}

impl std::error::Error for KvError {}

/// One published context: the tokens, the pages their K/V lives in, and the continuation seam.
#[derive(Clone, Debug)]
pub struct Ctx {
    pub id: CtxId,
    /// content key: a hash over (lineage, tokens, kind). Two entries with the same key are the same
    /// K/V, so publishing it again returns the same id.
    pub key: u64,
    /// the key of the run that produced this range (`0` for a root)
    pub lineage: u64,
    pub tokens: Vec<u32>,
    pub sender: String,
    pub summary: String,
    /// logical clock at which an unattached context expires (`0` = never)
    pub ttl: u64,
    pub kind: Publish,
    /// pinned full-attention pages, one per `KV_BLK` tokens
    pub full: Vec<u32>,
    /// pinned sliding-window pages: `(logical page relative to the context, pid)`, the tail window
    /// a query at the context's end can read
    pub swa: Vec<(usize, u32)>,
    /// 48-slot 3-tap conv seam after the context's last token
    pub cs: Vec<u8>,
    /// live claims: every lease plus every attached mount
    pub refcount: usize,
    /// number of held leases; publishing the same content twice is two leases on one entry
    pub leases: usize,
}

impl Ctx {
    pub fn len(&self) -> usize { self.tokens.len() }
    pub fn pages(&self) -> usize { self.full.len() }
    pub fn n_pages(&self) -> usize { self.full.len() + self.swa.len() }

    /// The text a reader is shown before its own turn. Ordinary tokens on the normal 48-layer path;
    /// the id is the real pointer and `attach` validates it.
    pub fn notice(&self) -> String {
        format!("[shared context from {}: {} tokens, id {}]\n{}\n", self.sender, self.tokens.len(), self.id, self.summary)
    }
}

/// What a reader actually attached. Dropping it without [`SharedKv::detach`] leaks pins (the tests
/// assert the live-page count, which is the point).
#[derive(Clone, Debug)]
pub struct Mount {
    pub id: CtxId,
    pub reader: usize,
    pub at: usize,
    /// token length including `gain` copies
    pub len: usize,
    /// full-attention pages mapped, including `gain` copies
    pub pages: usize,
    pub aperture: Aperture,
    /// whether the conv seam was installed at the reader's frontier
    pub seam: bool,
    /// `(kind, logical page, pid)` written by this mount; detach undoes exactly these
    pub refs: Vec<(usize, usize, u32)>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvStats {
    pub published: u64,
    pub copied: u64,
    pub zeroed: u64,
    pub released: u64,
    pub attached: u64,
    pub detached: u64,
    pub expired: u64,
    pub denied: u64,
    pub live: usize,
    pub live_pages: usize,
    pub attached_ctx: usize,
    pub live_cs_bytes: usize,
}

/// Public view of one context (the discovery surface: `GET /context`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CtxInfo {
    pub id: CtxId,
    pub sender: String,
    pub summary: String,
    pub tokens: usize,
    pub pages: usize,
    pub refcount: usize,
    /// leases still held (a released entry with no mounts is freed)
    pub leases: usize,
    pub ttl: u64,
    pub kind: Publish,
}

/// The registry. One per GPU-owning thread; not `Sync`.
#[derive(Default)]
pub struct SharedKv {
    next: CtxId,
    clock: u64,
    entries: BTreeMap<CtxId, Ctx>,
    /// content key -> entry: the map itself. Its key is identity, the id is just a handle.
    by_key: std::collections::HashMap<u64, CtxId>,
    stats: KvStats,
}

impl SharedKv {
    pub fn new() -> SharedKv {
        SharedKv { next: 1, clock: 1, entries: BTreeMap::new(), by_key: Default::default(), stats: KvStats::default() }
    }

    /// The content key: lineage, tokens and kind. Same key => same K/V => same entry.
    pub fn content_key(lineage: u64, tokens: &[u32], kind: Publish) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64 ^ lineage;
        for &t in tokens { h ^= t as u64; h = h.wrapping_mul(0x0000_0100_0000_01b3); }
        h ^= match kind { Publish::Share => 1, Publish::Copy => 2, Publish::Zero => 3, Publish::Header => 4 };
        h.wrapping_mul(0x0000_0100_0000_01b3)
    }

    /// Look an entry up by content. `lineage` is the parent's key (`0` for a root).
    pub fn find(&self, lineage: u64, tokens: &[u32], kind: Publish) -> Option<&Ctx> {
        let key = Self::content_key(lineage, tokens, kind);
        self.by_key.get(&key).and_then(|id| self.entries.get(id))
    }

    pub fn get(&self, id: CtxId) -> Option<&Ctx> { self.entries.get(&id) }
    pub fn live(&self) -> usize { self.entries.len() }
    pub fn tick(&mut self) -> u64 { self.clock += 1; self.clock }
    pub fn now(&self) -> u64 { self.clock }

    pub fn list(&self) -> Vec<CtxInfo> {
        self.entries.values().map(|e| CtxInfo {
            id: e.id, sender: e.sender.clone(), summary: e.summary.clone(), tokens: e.tokens.len(),
            pages: e.pages(), refcount: e.refcount, leases: e.leases, ttl: e.ttl, kind: e.kind,
        }).collect()
    }

    pub fn stats(&mut self) -> KvStats {
        self.stats.live = self.entries.len();
        self.stats.live_pages = self.entries.values().map(|e| e.n_pages()).sum();
        self.stats.live_cs_bytes = self.entries.values().map(|e| e.cs.len()).sum();
        self.stats.attached_ctx = self.entries.values().filter(|e| e.refcount > e.leases).count();
        self.stats
    }

    /// Publish `tokens` (the exact token vector of `start..end` in `src`) as a context.
    ///
    /// `seam` captures the conv state after the last token (3.66 MiB). Only a mount that ends at a
    /// reader's frontier can install it, so a span that is only ever read — a far/control arm, or
    /// every agent but the last of a concatenation — should pass `false`.
    pub fn publish(&mut self, eng: &Engine, src: usize, tokens: &[u32], start: usize, end: usize,
                   lineage: u64, sender: &str, summary: &str, ttl: u64, kind: Publish, seam: bool)
                   -> Result<CtxId, KvError> {
        let mut deny = |e: KvError| { self.stats.denied += 1; e };
        if end <= start { return Err(deny(KvError::EmptyRange)); }
        if start % KV_BLK != 0 { return Err(deny(KvError::Misaligned { what: "context start", value: start })); }
        if end % KV_BLK != 0 { return Err(deny(KvError::Misaligned { what: "context end", value: end })); }
        if tokens.len() != end - start { return Err(deny(KvError::TokenCount { got: tokens.len(), want: end - start })); }
        let base = start / KV_BLK;
        let np = (end - start) / KV_BLK;
        // the sliding-window pages a query at `end - 1` can read
        let swa_lo = end.saturating_sub(EXT) / KV_BLK;
        let swa_hi = (end - 1) / KV_BLK;

        // a context owns only the window inside its own range; pages before `start` belong to a
        // different (unpublished) range and cannot be captured
        let swa_lo = swa_lo.max(base);
        let (mut full, mut swa, mut cs) = (Vec::with_capacity(np), Vec::new(), Vec::new());
        if kind != Publish::Zero {
            let n_pos = {
                let pg = eng.paged.borrow();
                let p = pg.as_ref().ok_or_else(|| deny(KvError::NoPagedKv))?;
                p.seqs[src].n_pos
            };
            if end > n_pos { return Err(deny(KvError::BeyondStream { end, n_pos })); }
            let pg = eng.paged.borrow();
            let p = pg.as_ref().unwrap();
            for lp in base..base + np {
                let idx = p.seqs[src].full.index_of(lp);
                if p.seqs[src].full.page_of[idx] != lp as i64 || p.seqs[src].full.entries[idx] == INVALID {
                    return Err(deny(KvError::Hole { stream: src, page: lp }));
                }
                full.push(p.seqs[src].full.entries[idx]);
            }
            for lp in swa_lo..=swa_hi {
                let idx = p.seqs[src].swa.index_of(lp);
                if p.seqs[src].swa.page_of[idx] == lp as i64 && p.seqs[src].swa.entries[idx] != INVALID {
                    swa.push((lp - base, p.seqs[src].swa.entries[idx]));
                }
            }
            drop(pg);
            if seam { cs = eng.snapshot_stream_cs(src); }
        }

        // own the pages before the source stream can move on
        let (full, swa, cs) = match kind {
            Publish::Share => {
                let mut pg = eng.paged.borrow_mut();
                let p = pg.as_mut().ok_or_else(|| deny(KvError::NoPagedKv))?;
                for &pid in &full { p.pin_pid(1, pid); }
                for &(_, pid) in &swa { p.pin_pid(0, pid); }
                (full, swa, cs)
            }
            Publish::Copy => {
                reserve_pages(eng, 1, full.len())?;
                reserve_pages(eng, 0, swa.len())?;
                let mut out_full = Vec::with_capacity(full.len());
                for &pid in &full { let dst = alloc_page(eng, 1)?; eng.copy_page_rows(1, pid, dst); out_full.push(dst); }
                let mut out_swa = Vec::with_capacity(swa.len());
                for &(lp, pid) in &swa { let dst = alloc_page(eng, 0)?; eng.copy_page_rows(0, pid, dst); out_swa.push((lp, dst)); }
                (out_full, out_swa, cs)
            }
            Publish::Header | Publish::Zero => {
                // a control arm owns every window page it will map, so `near` has no holes
                let win: Vec<usize> = if swa.is_empty() {
                    (swa_lo..=swa_hi).map(|lp| lp - base).collect()
                } else {
                    swa.iter().map(|&(lp, _)| lp).collect()
                };
                reserve_pages(eng, 1, np)?;
                reserve_pages(eng, 0, win.len())?;
                let keep_first = kind == Publish::Header && !full.is_empty();
                let mut out_full = Vec::with_capacity(np);
                for k in 0..np {
                    let dst = alloc_page(eng, 1)?;
                    if keep_first && k == 0 {
                        eng.copy_page_rows(1, full[0], dst);
                    } else {
                        let z = vec![0u8; page_bytes(eng, 1)];
                        eng.write_page_all_slots_raw(1, dst, &z);
                    }
                    out_full.push(dst);
                }
                let zeros = vec![0u8; page_bytes(eng, 0)];
                let mut out_swa = Vec::with_capacity(win.len());
                for lp in win {
                    let dst = alloc_page(eng, 0)?;
                    eng.write_page_all_slots_raw(0, dst, &zeros);
                    out_swa.push((lp, dst));
                }
                // a control owns a content-free seam of the same width when one was requested
                let n = if seam { crate::engine::CS_SEQ * 4 } else { 0 };
                (out_full, out_swa, vec![0u8; n])
            }
        };

        let key = Self::content_key(lineage, tokens, kind);
        if let Some(&id) = self.by_key.get(&key) {
            // same content: the entry already exists, so this publish is another claim on it
            drop_captured(eng, &full, &swa);
            if let Some(e) = self.entries.get_mut(&id) {
                e.refcount += 1;
                e.leases += 1;
                if e.cs.is_empty() && !cs.is_empty() { e.cs = cs; }
                self.stats.published += 1;
                return Ok(id);
            }
        }
        let id = self.next;
        self.next += 1;
        let deadline = if ttl == 0 { 0 } else { self.tick() + ttl };
        self.by_key.insert(key, id);
        self.entries.insert(id, Ctx {
            id, key, lineage, tokens: tokens.to_vec(), sender: sender.into(), summary: summary.into(),
            ttl: deadline, kind, full, swa, cs, refcount: 1, leases: 1,
        });
        self.stats.published += 1;
        match kind {
            Publish::Copy | Publish::Header => self.stats.copied += 1,
            Publish::Zero => self.stats.zeroed += 1,
            Publish::Share => {}
        }
        Ok(id)
    }

    /// Map `id` into `reader` at logical token `at`, `gain` consecutive copies of the same pages.
    ///
    /// `Near` installs the context's conv seam, which describes the state after its last token:
    /// mount contexts contiguously from the reader's frontier, so the last mount's seam is the
    /// reader's own.
    pub fn attach(&mut self, eng: &Engine, reader: usize, id: CtxId, at: usize, gain: usize,
                  aperture: Aperture) -> Result<Mount, KvError> {
        self.attach_ordered(eng, reader, id, at, gain, aperture, None)
    }

    /// `attach` with an explicit permutation of the context's logical pages (the shuffled-content
    /// control). The sliding-window tail is always the context's own tail.
    pub fn attach_ordered(&mut self, eng: &Engine, reader: usize, id: CtxId, at: usize, gain: usize,
                          aperture: Aperture, order: Option<&[usize]>) -> Result<Mount, KvError> {
        let mut deny = |e: KvError| { self.stats.denied += 1; e };
        let e = self.entries.get(&id).ok_or_else(|| deny(KvError::UnknownCtx(id)))?;
        if gain == 0 { return Err(deny(KvError::OutOfRange { what: "gain", value: 0, max: 1 })); }
        if at % KV_BLK != 0 { return Err(deny(KvError::Misaligned { what: "attach position", value: at })); }
        let np = e.full.len();
        let len = e.tokens.len();
        let end = at + len * gain;
        if end > eng.max_ctx {
            return Err(deny(KvError::OutOfRange { what: "attached end", value: end, max: eng.max_ctx }));
        }
        let cap = {
            let pg = eng.paged.borrow();
            let p = pg.as_ref().ok_or_else(|| deny(KvError::NoPagedKv))?;
            p.full.n_pages
        };
        let base = at / KV_BLK;
        if base + np * gain > cap {
            return Err(deny(KvError::OutOfRange { what: "attached pages", value: base + np * gain, max: cap }));
        }
        let perm: Vec<usize> = match order {
            Some(o) => {
                assert_eq!(o.len(), np, "attach order must cover every page");
                let mut seen = vec![false; np];
                for &x in o { assert!(x < np && !seen[x], "attach order is not a permutation"); seen[x] = true; }
                o.to_vec()
            }
            None => (0..np).collect(),
        };
        let (full, swa, cs): (Vec<u32>, Vec<(usize, u32)>, Vec<u8>) =
            (e.full.clone(), e.swa.clone(), e.cs.clone());
        let mut refs = Vec::with_capacity(np * gain + swa.len());
        {
            let mut pg = eng.paged.borrow_mut();
            let p = pg.as_mut().ok_or_else(|| deny(KvError::NoPagedKv))?;
            for g in 0..gain {
                for (k, &src_page) in perm.iter().enumerate() {
                    let lp = base + g * np + k;
                    let pid = full[src_page];
                    p.share_page(reader, 1, lp, pid);
                    refs.push((1usize, lp, pid));
                }
            }
            // The reader's first query sits at `end`, so it reads the window ending there: the last
            // `SWA_PAGES-1` bus pages. `gain` repeats the same rows, so bus page `q` carries entry
            // page `q % np`; a page the entry has no window row for is simply not mapped.
            if aperture == Aperture::Near && !swa.is_empty() {
                let last = base + gain * np;
                let first = last.saturating_sub(SWA_PAGES - 1).max(base);
                for q in first..last {
                    let local = (q - base) % np;
                    if let Some(&(_, pid)) = swa.iter().find(|&&(lp, _)| lp == local) {
                        p.share_page(reader, 0, q, pid);
                        refs.push((0usize, q, pid));
                    }
                }
            }
            if end > p.seqs[reader].n_pos { p.seqs[reader].n_pos = end; }
        }
        let seam = aperture == Aperture::Near && !cs.is_empty();
        if seam { eng.restore_stream_cs(reader, &cs); }
        eng.sync_stream_tables(reader);
        if let Some(entry) = self.entries.get_mut(&id) { entry.refcount += 1; }
        self.stats.attached += 1;
        Ok(Mount { id, reader, at, len: len * gain, pages: np * gain, aperture, seam, refs })
    }

    /// Undo one mount. A page the reader has since retired or COW'd no longer holds the published
    /// pid; its reference was dropped by the page table, so it is skipped.
    pub fn detach(&mut self, eng: &Engine, m: &Mount) {
        {
            let mut pg = eng.paged.borrow_mut();
            let Some(p) = pg.as_mut() else { return };
            for &(kind, page, pid) in m.refs.iter().rev() {
                let tab = if kind == 0 { &mut p.seqs[m.reader].swa } else { &mut p.seqs[m.reader].full };
                if tab.unset(page) == Some(pid) {
                    if kind == 0 { p.swa.pages.release(pid); } else { p.full.pages.release(pid); }
                }
            }
        }
        eng.sync_stream_tables(m.reader);
        self.stats.detached += 1;
        // a released context dies with its last mount; a leased one stays
        let free = match self.entries.get_mut(&m.id) {
            Some(e) => {
                e.refcount = e.refcount.saturating_sub(1);
                e.refcount == 0
            }
            None => false,
        };
        if free {
            if let Some(e) = self.entries.remove(&m.id) {
                self.by_key.remove(&e.key);
                drop_pins(eng, &e);
                self.stats.released += 1;
            }
        }
    }

    /// Edit a context: replace `at..at + remove` of its tokens with `insert`, reuse everything that
    /// survived, and publish the result as a new context. The old context is untouched.
    ///
    /// The caller owns `scratch`; it is reset before and after.
    ///
    /// `scratch` is a free engine stream; it is reset before and after. The result is truncated to a
    /// whole number of pages, like any published context.
    #[allow(clippy::too_many_arguments)]
    pub fn edit(&mut self, eng: &Engine, scratch: usize, id: CtxId, at: usize, remove: usize,
                insert: &[u32], sender: &str, summary: &str, ttl: u64, cfg: crate::scr::ScrConfig)
                -> Result<CtxId, KvError> {
        let e = self.entries.get(&id).ok_or(KvError::UnknownCtx(id))?.clone();
        if at > e.tokens.len() || at + remove > e.tokens.len() {
            return Err(KvError::OutOfRange { what: "edit range", value: at + remove, max: e.tokens.len() });
        }
        let mut new_tokens = Vec::with_capacity(e.tokens.len() - remove + insert.len());
        new_tokens.extend_from_slice(&e.tokens[..at]);
        new_tokens.extend_from_slice(insert);
        new_tokens.extend_from_slice(&e.tokens[at + remove..]);
        let aligned = (new_tokens.len() / KV_BLK) * KV_BLK;
        if aligned == 0 { return Err(KvError::EmptyRange); }
        if aligned >= eng.max_ctx {
            return Err(KvError::OutOfRange { what: "edited length", value: aligned, max: eng.max_ctx });
        }
        new_tokens.truncate(aligned);

        // materialise the ancestor in the scratch stream: shared pages, no copies
        eng.reset_stream(scratch);
        {
            let mut pg = eng.paged.borrow_mut();
            let p = pg.as_mut().ok_or(KvError::NoPagedKv)?;
            for (logical, &pid) in e.full.iter().enumerate() {
                if (logical + 1) * KV_BLK > e.tokens.len() { break; }
                p.share_page(scratch, 1, logical, pid);
            }
            for &(lp, pid) in &e.swa { p.share_page(scratch, 0, lp, pid); }
            p.seqs[scratch].n_pos = e.tokens.len();
        }
        eng.restore_stream_cs(scratch, &e.cs);
        eng.sync_stream_tables(scratch);
        let _ = eng.scr_apply(scratch, &e.tokens, &new_tokens, cfg);
        let out = self.publish(eng, scratch, &new_tokens, 0, aligned, e.key, sender, summary, ttl,
                               Publish::Share, true);
        eng.reset_stream(scratch);
        out
    }

    /// Drop the publisher's lease. The context stays usable while mounts hold it, and its pins go
    /// when the last claim does; a `ttl` can also retire it (see `expire`).
    pub fn release(&mut self, eng: &Engine, id: CtxId) -> Result<(), KvError> {
        let e = self.entries.get_mut(&id).ok_or(KvError::UnknownCtx(id))?;
        if e.leases == 0 { return Err(KvError::AlreadyReleased(id)); }
        e.leases -= 1;
        e.refcount -= 1;
        if e.refcount > 0 { return Ok(()); }
        let e = self.entries.remove(&id).unwrap();
        self.by_key.remove(&e.key);
        drop_pins(eng, &e);
        self.stats.released += 1;
        Ok(())
    }

    /// Free leases whose deadline has passed while no mount holds them. A `ttl` retires a context
    /// whose owner has gone away; it never cuts a live reader off.
    pub fn expire(&mut self, eng: &Engine, now: u64) -> Vec<CtxId> {
        let due: Vec<CtxId> = self.entries.values()
            .filter(|e| e.ttl != 0 && e.ttl <= now && e.refcount == e.leases)
            .map(|e| e.id).collect();
        for id in &due {
            if let Some(e) = self.entries.remove(id) {
                self.by_key.remove(&e.key);
                drop_pins(eng, &e);
                self.stats.expired += 1;
            }
        }
        due
    }
}

fn page_bytes(eng: &Engine, kind: usize) -> usize {
    let (n_swa, n_full) = eng.paged_slot_counts();
    (if kind == 0 { n_swa } else { n_full }) * eng.kind_page_bytes(kind)
}

fn alloc_page(eng: &Engine, kind: usize) -> Result<u32, KvError> {
    let mut pg = eng.paged.borrow_mut();
    let p = pg.as_mut().ok_or(KvError::NoPagedKv)?;
    if p.free_pages(kind) == 0 { return Err(KvError::OutOfRange { what: "free pages", value: 0, max: 0 }); }
    Ok(if kind == 0 { p.swa.pages.alloc() } else { p.full.pages.alloc() })
}

/// Check the whole allocation before touching the pool, so a failed publish never leaks pages.
fn reserve_pages(eng: &Engine, kind: usize, n: usize) -> Result<(), KvError> {
    let pg = eng.paged.borrow();
    let p = pg.as_ref().ok_or(KvError::NoPagedKv)?;
    let free = p.free_pages(kind);
    if free < n { return Err(KvError::OutOfRange { what: "free pages", value: n, max: free }); }
    Ok(())
}

/// Release pages a publish captured but did not need (the content was already in the map).
fn drop_captured(eng: &Engine, full: &[u32], swa: &[(usize, u32)]) {
    let mut pg = eng.paged.borrow_mut();
    let Some(p) = pg.as_mut() else { return };
    for &pid in full { p.full.pages.release(pid); }
    for &(_, pid) in swa { p.swa.pages.release(pid); }
}

fn drop_pins(eng: &Engine, e: &Ctx) {
    let mut pg = eng.paged.borrow_mut();
    let Some(p) = pg.as_mut() else { return };
    for &pid in &e.full {
        debug_assert!(p.full.pages.refs(pid) >= 1, "context {pid} lost its pin");
        p.full.pages.release(pid);
    }
    for &(_, pid) in &e.swa {
        debug_assert!(p.swa.pages.refs(pid) >= 1, "context {pid} lost its pin");
        p.swa.pages.release(pid);
    }
}

/// Admission check before the reader's first forward: every page this mount mapped is still there.
pub fn assert_mounted_dense(eng: &Engine, m: &Mount) -> Result<(), KvError> {
    let pg = eng.paged.borrow();
    let p = pg.as_ref().ok_or(KvError::NoPagedKv)?;
    for &(kind, page, _) in &m.refs {
        let tab = if kind == 0 { &p.seqs[m.reader].swa } else { &p.seqs[m.reader].full };
        let idx = tab.index_of(page);
        if tab.page_of[idx] != page as i64 || tab.entries[idx] == INVALID {
            return Err(KvError::Hole { stream: m.reader, page });
        }
    }
    Ok(())
}

/// Post-forward invariant: every logical page the attention actually reads at `pos` is mapped.
/// Full attention reads `[0, pos]`; the sliding window reads
/// `[max(pos+1-EXT, min_kpos) / 32, pos / 32]`.
pub fn assert_dense(eng: &Engine, seq: usize, pos: usize, min_kpos: usize) -> Result<(), KvError> {
    let pg = eng.paged.borrow();
    let p = pg.as_ref().ok_or(KvError::NoPagedKv)?;
    let last = pos / KV_BLK;
    for page in 0..=last {
        let idx = p.seqs[seq].full.index_of(page);
        if p.seqs[seq].full.page_of[idx] != page as i64 {
            return Err(KvError::Hole { stream: seq, page });
        }
    }
    let first_pos = (pos + 1).saturating_sub(EXT).max(min_kpos);
    for page in first_pos / KV_BLK..=last {
        let idx = p.seqs[seq].swa.index_of(page);
        if p.seqs[seq].swa.page_of[idx] != page as i64 {
            return Err(KvError::Hole { stream: seq, page });
        }
    }
    Ok(())
}

// ======================================================================== generic stream helpers

/// Prefill `toks` at logical `p0` on one stream. The caller owns admission and page budget.
pub fn prefill_stream(eng: &Engine, seq: usize, toks: &[u32], p0: usize, min_kpos: usize) {
    eng.reserve(p0 + toks.len() + 2, true);
    eng.ensure_batch(toks.len().min(eng.chunk));
    eng.set_tokens_on(seq, p0, toks);
    let opts = crate::engine::PrefillOpts {
        skip_full_kv_write: false, skip_swa_kv_write: false, swa_min_kpos: min_kpos,
    };
    let mut at = 0usize;
    let mut last = None;
    while at < toks.len() {
        let t = (toks.len() - at).min(eng.chunk);
        let cb = eng.gpu.cmd();
        eng.encode_prefill_ex(seq, &cb, p0 + at, t, at + t == toks.len(), true, opts);
        cb.commit();
        last = Some(cb);
        at += t;
    }
    if let Some(cb) = last { cb.waitUntilCompleted(); }
    eng.paged_finish_prefill_on(seq);
}

/// Greedy-decode `n` tokens from `pos`; the vector starts with the prefill's own argmax.
pub fn decode_stream(eng: &Engine, seq: usize, pos: usize, n: usize) -> Vec<u32> {
    let mut pos = pos;
    let mut out = vec![eng.token_at_on(seq, pos)];
    for _ in 1..n {
        if pos + 1 >= eng.max_ctx { break; }
        let tok = *out.last().unwrap();
        eng.set_tokens_on(seq, pos, &[tok]);
        eng.step_on(seq, pos, true, true).waitUntilCompleted();
        pos += 1;
        out.push(eng.token_at_on(seq, pos));
    }
    out
}

/// The reader's real token sequence when it mounts `contexts`: each context's own tokens, `gain`
/// copies, then the request prompt. This is what the page table holds, so the cache key, the
/// position accounting and the K/V agree by construction.
pub fn mount_tokens(kv: &SharedKv, contexts: &[(CtxId, usize)]) -> Result<Vec<u32>, KvError> {
    let mut out = Vec::new();
    for &(id, gain) in contexts {
        let e = kv.get(id).ok_or(KvError::UnknownCtx(id))?;
        if gain == 0 { return Err(KvError::OutOfRange { what: "gain", value: 0, max: 1 }); }
        for _ in 0..gain { out.extend_from_slice(&e.tokens); }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx(id: CtxId, len: usize, ttl: u64) -> Ctx {
        let tokens: Vec<u32> = (0..len as u32).collect();
        Ctx {
            id, key: SharedKv::content_key(0, &tokens, Publish::Share), lineage: 0,
            tokens, sender: "solver-a".into(), summary: "attempt 2".into(),
            ttl, kind: Publish::Share, full: vec![1, 2, 3], swa: vec![(0, 4)], cs: vec![7u8; 8],
            refcount: 1, leases: 1,
        }
    }

    #[test]
    fn notice_names_the_context_and_its_length() {
        let t = ctx(7, 96, 0).notice();
        assert!(t.contains("solver-a"));
        assert!(t.contains("96 tokens"));
        assert!(t.contains("id 7"));
        assert!(t.contains("attempt 2"));
        assert_eq!(ctx(7, 96, 0).pages(), 3);
        assert_eq!(ctx(7, 96, 0).n_pages(), 4);
    }

    #[test]
    fn mount_tokens_concatenates_the_real_sequences() {
        let mut kv = SharedKv::new();
        kv.entries.insert(1, ctx(1, 4, 0));
        kv.entries.insert(2, ctx(2, 3, 0));
        assert_eq!(mount_tokens(&kv, &[]).unwrap(), Vec::<u32>::new());
        assert_eq!(mount_tokens(&kv, &[(1, 1)]).unwrap(), vec![0, 1, 2, 3]);
        assert_eq!(mount_tokens(&kv, &[(1, 2), (2, 1)]).unwrap(), vec![0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2]);
        assert_eq!(mount_tokens(&kv, &[(9, 1)]), Err(KvError::UnknownCtx(9)));
        assert_eq!(mount_tokens(&kv, &[(1, 0)]), Err(KvError::OutOfRange { what: "gain", value: 0, max: 1 }));
    }

    #[test]
    fn a_released_context_still_mounts_until_its_mounts_end() {
        let mut kv = SharedKv::new();
        let mut e = ctx(4, 3, 0);
        e.leases = 0;                 // released
        e.refcount = 1;               // still held by a mount
        kv.entries.insert(4, e);
        assert_eq!(mount_tokens(&kv, &[(4, 1)]).unwrap(), vec![0, 1, 2]);
        assert_eq!(mount_tokens(&kv, &[(9, 1)]), Err(KvError::UnknownCtx(9)));
    }

    #[test]
    fn stats_and_list_track_the_registry() {
        let mut kv = SharedKv::new();
        kv.entries.insert(1, ctx(1, 4, 0));
        kv.entries.insert(2, ctx(2, 8, 9));
        let s = kv.stats();
        assert_eq!((s.live, s.live_pages, s.live_cs_bytes, s.attached_ctx), (2, 8, 16, 0));
        let l = kv.list();
        assert_eq!(l.len(), 2);
        assert_eq!((l[0].tokens, l[0].pages, l[1].ttl), (4, 3, 9));
    }
}
