//! The shared page-table context bus.
//!
//! A publisher's already-computed K/V pages become a [`Needle`] in a [`ContextBus`] registry; a
//! reader attaches that needle at a page-aligned logical position in its own page table. The bus
//! is a page-table edit plus a refcount, not a copy and not a new attention kernel: the model is
//! NoPE, so a K/V row carries no position and the reader derives `d = pos - p` from the logical
//! page it lands on.
//!
//! ```
//! let needle = bus.publish(&eng, 0, 0..96, "solver-a", "page-aligned prefix", 0)?;
//! let att = bus.attach(&eng, 1, needle, 0, 1, 0)?;    // reader 1 reads it at logical 0
//! assert_bus_dense(&eng, &att)?;
//! bus.detach(&eng, att);
//! bus.release(&eng, needle)?;
//! ```
//!
//! Invariants the registry enforces before anyone reads:
//! - a published range is closed, non-empty and page aligned (`start % 32 == 0`, `end % 32 == 0`,
//!   `end <= n_pos`), and every source page is dense;
//! - the publisher's pages are pinned, so a later write to a shared page COWs (the page table's
//!   refcount triggers `k_page_copy`) and cannot corrupt a needle;
//! - `attach` validates the needle, its sender/length, the gain and the page bound, then maps every
//!   logical page: a hole is an out-of-bounds GPU address, not a wrong answer;
//! - an attached needle cannot be released; detach brings the reader's table and the refcount back.
//!
//! Provenance is a content hash over (sender, length, page ids, payload fingerprint). It is part of
//! the session cache key ([`provenance_key`]), so the same tokens attached to different needles do
//! not alias the same prefix-cache entry.

use std::collections::BTreeMap;
use std::ops::Range;

use crate::engine::Engine;
use crate::paged::{KV_BLK, INVALID};

/// Opaque handle to one published context. A needle outlives the publisher's stream.
pub type Needle = u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublishMode {
    /// share the publisher's pages (refcount only)
    Pin,
    /// copy the rows into private pages (`share ≡ copy` gate, publisher reuse safety)
    Copy,
    /// private, zero-filled pages (the content-free control arm)
    Zero,
    /// real first page, zero-filled body (header-only control)
    Header,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BusError {
    UnknownNeedle(Needle),
    Closed(Needle),
    StillAttached(Needle, usize),
    Misaligned { what: &'static str, value: usize },
    EmptyRange,
    RangeBeyondStream { end: usize, n_pos: usize },
    Hole { stream: usize, page: usize },
    OutOfRange { what: &'static str, value: usize, max: usize },
    TtlExpired(Needle),
}

impl std::fmt::Display for BusError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BusError::UnknownNeedle(n) => write!(f, "unknown needle {n}"),
            BusError::Closed(n) => write!(f, "needle {n} is closed"),
            BusError::StillAttached(n, r) => write!(f, "needle {n} still has {r} attachment(s)"),
            BusError::Misaligned { what, value } => write!(f, "{what} {value} is not a multiple of {KV_BLK}"),
            BusError::EmptyRange => write!(f, "empty publish range"),
            BusError::RangeBeyondStream { end, n_pos } => write!(f, "publish end {end} beyond stream n_pos {n_pos}"),
            BusError::Hole { stream, page } => write!(f, "stream {stream} has a hole at page {page}"),
            BusError::OutOfRange { what, value, max } => write!(f, "{what} {value} exceeds {max}"),
            BusError::TtlExpired(n) => write!(f, "needle {n} expired"),
        }
    }
}

impl std::error::Error for BusError {}

/// One published context. `header_page` is the first bus page (a 32-token hint the reader can be
/// shown before committing to the body); `body_pages` are the rest.
#[derive(Clone, Debug)]
pub struct BusEntry {
    pub needle: Needle,
    pub sender: String,
    pub length: usize,
    pub header_page: u32,
    pub body_pages: Vec<u32>,
    /// number of live attachments
    pub refcount: usize,
    pub closed: bool,
    /// logical clock at which an unattached entry expires (`0` = never)
    pub ttl: u64,
    /// content fingerprint over (sender, length, pages)
    pub provenance: u64,
    pub summary: String,
}

impl BusEntry {
    pub fn pages(&self) -> impl Iterator<Item = u32> + '_ {
        std::iter::once(self.header_page).chain(self.body_pages.iter().copied())
    }
    pub fn n_pages(&self) -> usize { 1 + self.body_pages.len() }
    pub fn tokens(&self) -> usize { self.length }
    /// The notification a reader gets at its turn boundary. Text, so it rides the normal 48-layer
    /// token path; the needle is the real pointer and is validated by `attach`.
    pub fn notice(&self) -> BusNotice {
        BusNotice {
            sender: self.sender.clone(),
            needle: self.needle,
            length: self.length,
            summary: self.summary.clone(),
            provenance: self.provenance,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BusNotice {
    pub sender: String,
    pub needle: Needle,
    pub length: usize,
    pub summary: String,
    pub provenance: u64,
}

impl BusNotice {
    /// Short, ordinary text a session can put at the reader's boundary before the bus pages.
    pub fn text(&self) -> String {
        format!("[peer context from {}: {} tokens, needle {}]\n{}\n",
                self.sender, self.length, self.needle, self.summary)
    }
}

/// One `(kind, logical page, pid)` mapping made by `attach`; detach undoes exactly these.
pub type PageRef = (usize, usize, u32);

#[derive(Clone, Debug)]
pub struct Attachment {
    pub reader: usize,
    pub needle: Needle,
    /// logical token position the first bus page starts at
    pub at: usize,
    pub pages: usize,
    pub gain: usize,
    pub marker: u64,
    pub provenance: u64,
    /// page order within each gain copy (`0..pages` for the published order)
    pub order: Vec<usize>,
    pub refs: Vec<PageRef>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BusStats {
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
    pub attached_entries: usize,
}

/// The registry and its pin lifetime. One per GPU-owning thread; not `Sync`.
#[derive(Default)]
pub struct ContextBus {
    next: Needle,
    clock: u64,
    entries: BTreeMap<Needle, BusEntry>,
    pub stats: BusStats,
}

fn fnv64(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes { h ^= b as u64; h = h.wrapping_mul(0x100_0000_01b3); }
    h
}

impl ContextBus {
    pub fn new() -> ContextBus { ContextBus { next: 1, clock: 1, entries: BTreeMap::new(), stats: BusStats::default() } }

    pub fn get(&self, needle: Needle) -> Option<&BusEntry> { self.entries.get(&needle) }
    pub fn is_empty(&self) -> bool { self.entries.is_empty() }
    pub fn live(&self) -> usize { self.entries.len() }
    pub fn tick(&mut self) -> u64 { self.clock += 1; self.clock }

    pub fn stats(&mut self) -> BusStats {
        self.stats.live = self.entries.len();
        self.stats.live_pages = self.entries.values().map(|e| e.n_pages()).sum();
        self.stats.attached_entries = self.entries.values().filter(|e| e.refcount > 0).count();
        self.stats.clone()
    }

    /// Publish `range` of `src` as a needle. The range is copied/pinned immediately; the source
    /// stream may be reset afterwards.
    pub fn publish(
        &mut self, eng: &Engine, src: usize, range: Range<usize>, sender: &str,
        summary: &str, ttl: u64,
    ) -> Result<Needle, BusError> { self.publish_mode(eng, src, range, sender, summary, ttl, PublishMode::Pin) }

    pub fn publish_mode(
        &mut self, eng: &Engine, src: usize, range: Range<usize>, sender: &str,
        summary: &str, ttl: u64, mode: PublishMode,
    ) -> Result<Needle, BusError> {
        let mut deny = |e: BusError| { self.stats.denied += 1; e };
        if range.is_empty() { return Err(deny(BusError::EmptyRange)); }
        if range.start % KV_BLK != 0 { return Err(deny(BusError::Misaligned { what: "publish start", value: range.start })); }
        if range.end % KV_BLK != 0 { return Err(deny(BusError::Misaligned { what: "publish end", value: range.end })); }
        eng.assert_nope("context bus");
        let np = (range.end - range.start) / KV_BLK;
        let mut pids = Vec::with_capacity(np);
        // A zero-filled control arm needs only a length, not a source.
        if mode != PublishMode::Zero {
            let n_pos = {
                let pg = eng.paged.borrow();
                let p = pg.as_ref().ok_or_else(|| deny(BusError::OutOfRange { what: "paged pool pages", value: 0, max: 0 }))?;
                p.seqs[src].n_pos
            };
            if range.end > n_pos { return Err(deny(BusError::RangeBeyondStream { end: range.end, n_pos })); }
            let pg = eng.paged.borrow();
            let p = pg.as_ref().unwrap();
            for lp in range.start / KV_BLK..range.end / KV_BLK {
                let idx = p.seqs[src].full.index_of(lp);
                if p.seqs[src].full.page_of[idx] != lp as i64 {
                    return Err(deny(BusError::Hole { stream: src, page: lp }));
                }
                pids.push(p.seqs[src].full.entries[idx]);
            }
        }
        // Own the pages before the source can move on.
        let owned: Vec<u32> = match mode {
            PublishMode::Pin => {
                let mut pg = eng.paged.borrow_mut();
                let p = pg.as_mut().unwrap();
                for &pid in &pids { p.pin_pid(1, pid); }
                pids
            }
            PublishMode::Copy => {
                let mut out = Vec::with_capacity(np);
                for &pid in &pids {
                    let dst = alloc_full(eng);
                    eng.copy_page_rows(1, pid, dst);
                    out.push(dst);
                }
                out
            }
            PublishMode::Header => {
                let (n_slots, page_bytes) = {
                    let pg = eng.paged.borrow();
                    let p = pg.as_ref().unwrap();
                    (p.full.n_slots, p.full.page_bytes)
                };
                let zeros = vec![0u8; n_slots * page_bytes];
                let mut out = Vec::with_capacity(np);
                for k in 0..np {
                    let dst = alloc_full(eng);
                    if k == 0 { eng.copy_page_rows(1, pids[0], dst); } else { eng.write_page_all_slots_raw(1, dst, &zeros); }
                    out.push(dst);
                }
                out
            }
            PublishMode::Zero => {
                let (n_slots, page_bytes) = {
                    let pg = eng.paged.borrow();
                    let p = pg.as_ref().unwrap();
                    (p.full.n_slots, p.full.page_bytes)
                };
                let zeros = vec![0u8; n_slots * page_bytes];
                let mut out = Vec::with_capacity(np);
                for _ in 0..np {
                    let dst = alloc_full(eng);
                    eng.write_page_all_slots_raw(1, dst, &zeros);
                    out.push(dst);
                }
                out
            }
        };
        let needle = self.next;
        self.next += 1;
        let mut prov = 0xcbf29ce484222325u64;
        prov = fnv64(prov, sender.as_bytes());
        prov = fnv64(prov, &(range.end - range.start).to_le_bytes());
        for &pid in &owned { prov = fnv64(prov, &pid.to_le_bytes()); }
        let header_page = owned[0];
        let body_pages = owned[1..].to_vec();
        self.entries.insert(needle, BusEntry {
            needle, sender: sender.into(), length: range.end - range.start, header_page,
            body_pages, refcount: 0, closed: false, ttl, provenance: prov, summary: summary.into(),
        });
        self.stats.published += 1;
        match mode {
            PublishMode::Copy => self.stats.copied += 1,
            PublishMode::Zero => self.stats.zeroed += 1,
            PublishMode::Header => self.stats.copied += 1,
            PublishMode::Pin => {}
        }
        Ok(needle)
    }

    /// Map `needle` into `reader` at logical token `at`, `gain` consecutive copies. `marker` is the
    /// caller's session tag (recorded in the attachment and in the provenance key).
    pub fn attach(
        &mut self, eng: &Engine, reader: usize, needle: Needle, at: usize, gain: usize, marker: u64,
    ) -> Result<Attachment, BusError> {
        self.attach_ordered(eng, reader, needle, at, gain, marker, None)
    }

    /// `attach` with an explicit permutation of the entry's logical pages (the shuffled-content
    /// control). `order` must be a permutation of `0..n_pages`.
    pub fn attach_ordered(
        &mut self, eng: &Engine, reader: usize, needle: Needle, at: usize, gain: usize, marker: u64,
        order: Option<&[usize]>,
    ) -> Result<Attachment, BusError> {
        let mut deny = |e: BusError| { self.stats.denied += 1; e };
        let entry = self.entries.get(&needle).ok_or_else(|| deny(BusError::UnknownNeedle(needle)))?;
        if entry.closed { return Err(deny(BusError::Closed(needle))); }
        if gain == 0 { return Err(deny(BusError::OutOfRange { what: "gain", value: 0, max: 1 })); }
        if at % KV_BLK != 0 { return Err(deny(BusError::Misaligned { what: "attach position", value: at })); }
        if at + entry.length * gain > eng.max_ctx {
            return Err(deny(BusError::OutOfRange { what: "attached end", value: at + entry.length * gain, max: eng.max_ctx }));
        }
        let np = entry.n_pages();
        let base = at / KV_BLK;
        let (cap, prov, pids) = {
            let pg = eng.paged.borrow();
            let p = pg.as_ref().ok_or_else(|| deny(BusError::OutOfRange { what: "paged pool", value: 0, max: 0 }))?;
            (p.full.n_pages, entry.provenance, entry.pages().collect::<Vec<_>>())
        };
        if base + np * gain > cap {
            return Err(deny(BusError::OutOfRange { what: "attached pages", value: base + np * gain, max: cap }));
        }
        let perm: Vec<usize> = match order {
            Some(o) => {
                assert_eq!(o.len(), np, "attach order must cover every page");
                let mut seen = vec![false; np];
                for &x in o {
                    assert!(x < np && !seen[x], "attach order is not a permutation");
                    seen[x] = true;
                }
                o.to_vec()
            }
            None => (0..np).collect(),
        };
        let mut refs = Vec::with_capacity(np * gain);
        {
            let mut pg = eng.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            for g in 0..gain {
                for (k, &src_page) in perm.iter().enumerate() {
                    let lp = base + g * np + k;
                    let pid = pids[src_page];
                    p.share_page(reader, 1, lp, pid);
                    refs.push((1usize, lp, pid));
                }
            }
        }
        eng.sync_stream_tables(reader);
        self.entries.get_mut(&needle).unwrap().refcount += 1;
        self.stats.attached += 1;
        Ok(Attachment { reader, needle, at, pages: np * gain, gain, marker, provenance: prov, order: perm, refs })
    }

    /// Undo `attach`'s mappings. A page the reader has since retired or COWed no longer holds the
    /// published pid; its reference was dropped by the page table, so it is skipped.
    pub fn detach(&mut self, eng: &Engine, att: &Attachment) {
        {
            let mut pg = eng.paged.borrow_mut();
            let Some(p) = pg.as_mut() else { return };
            for &(kind, page, pid) in att.refs.iter().rev() {
                let tab = if kind == 0 { &mut p.seqs[att.reader].swa } else { &mut p.seqs[att.reader].full };
                if tab.unset(page) == Some(pid) {
                    if kind == 0 { p.swa.pages.release(pid); } else { p.full.pages.release(pid); }
                }
            }
        }
        eng.sync_stream_tables(att.reader);
        if let Some(e) = self.entries.get_mut(&att.needle) { e.refcount = e.refcount.saturating_sub(1); }
        self.stats.detached += 1;
    }

    /// Close a needle and drop its pin once every attachment is gone.
    pub fn release(&mut self, eng: &Engine, needle: Needle) -> Result<(), BusError> {
        let entry = self.entries.get_mut(&needle).ok_or(BusError::UnknownNeedle(needle))?;
        entry.closed = true;
        if entry.refcount > 0 { return Err(BusError::StillAttached(needle, entry.refcount)); }
        let entry = self.entries.remove(&needle).unwrap();
        drop_pins(eng, &entry);
        self.stats.released += 1;
        Ok(())
    }

    /// Expire unattached entries whose TTL has come due. Returns the needles freed.
    pub fn expire(&mut self, eng: &Engine, now: u64) -> Vec<Needle> {
        let due: Vec<Needle> = self.entries.values()
            .filter(|e| e.ttl != 0 && e.ttl <= now && e.refcount == 0)
            .map(|e| e.needle).collect();
        for n in &due {
            if let Some(e) = self.entries.remove(n) {
                drop_pins(eng, &e);
                self.stats.expired += 1;
            }
        }
        due
    }

    /// Admission check before the reader's first forward: every attached logical page is dense.
    pub fn assert_attached_dense(eng: &Engine, att: &Attachment) -> Result<(), BusError> {
        let pg = eng.paged.borrow();
        let p = pg.as_ref().ok_or(BusError::OutOfRange { what: "paged pool", value: 0, max: 0 })?;
        for &(kind, page, _) in &att.refs {
            let tab = if kind == 0 { &p.seqs[att.reader].swa } else { &p.seqs[att.reader].full };
            let idx = tab.index_of(page);
            if tab.page_of[idx] != page as i64 || tab.entries[idx] == INVALID {
                return Err(BusError::Hole { stream: att.reader, page });
            }
        }
        Ok(())
    }
}

/// Fresh private full-attention page; the allocator's single reference is the needle's pin.
fn alloc_full(eng: &Engine) -> u32 {
    eng.paged.borrow_mut().as_mut().expect("context bus requires paged KV").full.pages.alloc()
}

fn drop_pins(eng: &Engine, entry: &BusEntry) {
    let mut pg = eng.paged.borrow_mut();
    let Some(p) = pg.as_mut() else { return };
    for pid in entry.pages() {
        debug_assert!(p.full.pages.refs(pid) >= 1, "needle {pid} lost its pin");
        p.full.pages.release(pid);
    }
}

/// The four cache-key tokens a bus attachment contributes to a session's content address. Two
/// sessions with the same prompt text but different needles (or markers) must not share a prefix.
pub fn provenance_key(needle: Needle, marker: u64, provenance: u64) -> [u32; 4] {
    [0x00C0_0001, marker as u32, needle as u32, (provenance ^ (provenance >> 32)) as u32]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notice_is_stable_and_names_the_needle() {
        let e = BusEntry {
            needle: 7, sender: "solver-a".into(), length: 96, header_page: 3,
            body_pages: vec![4, 5], refcount: 0, closed: false, ttl: 0,
            provenance: 0xdead_beef, summary: "candidate 3".into(),
        };
        let t = e.notice().text();
        assert!(t.contains("solver-a"));
        assert!(t.contains("96 tokens"));
        assert!(t.contains("needle 7"));
        assert!(t.contains("candidate 3"));
        assert_eq!(e.n_pages(), 3);
    }

    #[test]
    fn provenance_key_distinguishes_needles_and_markers() {
        let a = provenance_key(1, 0, 11);
        let b = provenance_key(2, 0, 11);
        let c = provenance_key(1, 9, 11);
        assert_ne!(a, b);
        assert_ne!(a, c);
        assert_eq!(a, provenance_key(1, 0, 11));
    }
}

// ======================================================================== peer API

/// Prefill `toks` at logical `p0` on one stream. The caller owns admission and page budget.
pub fn prefill_tokens(eng: &Engine, seq: usize, toks: &[u32], p0: usize, min_kpos: usize) {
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
pub fn decode_tokens(eng: &Engine, seq: usize, pos: usize, n: usize) -> Vec<u32> {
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

/// The server/tool-facing facade: publish a peer's context, attach it at a turn boundary, detach,
/// and read stats. One per GPU-owning thread (the registry owns pinned page ids).
#[derive(Default)]
pub struct PeerBus {
    bus: ContextBus,
    next_marker: u64,
}

impl PeerBus {
    pub fn new() -> PeerBus { PeerBus { bus: ContextBus::new(), next_marker: 1 } }

    /// Prefill `tokens` on `scratch_seq`, publish it as a needle and reset the scratch stream. The
    /// token sequence is padded to a page with `pad` (the semantic-noise caveat: a page-aligned
    /// range cannot be masked, so the pad rows are real keys too). Returns the needle and the
    /// notification a reader should place at its boundary.
    pub fn publish_context(
        &mut self, eng: &Engine, scratch_seq: usize, sender: &str, summary: &str,
        tokens: &[u32], pad: u32, ttl: u64,
    ) -> Result<(Needle, BusNotice), BusError> {
        if tokens.is_empty() { return Err(BusError::EmptyRange); }
        let mut t = tokens.to_vec();
        while t.len() % KV_BLK != 0 { t.push(pad); }
        if t.len() > eng.max_ctx { return Err(BusError::OutOfRange { what: "context length", value: t.len(), max: eng.max_ctx }); }
        eng.reset_stream(scratch_seq);
        prefill_tokens(eng, scratch_seq, &t, 0, 0);
        let needle = self.bus.publish(eng, scratch_seq, 0..t.len(), sender, summary, ttl)?;
        let notice = self.bus.get(needle).unwrap().notice();
        eng.reset_stream(scratch_seq);
        Ok((needle, notice))
    }

    /// Attach at a turn boundary. `at` must be page aligned; the reader's notification (if any) is
    /// prefilled by the caller before `at`.
    pub fn attach_peer_context(
        &mut self, eng: &Engine, reader: usize, needle: Needle, at: usize, gain: usize,
    ) -> Result<Attachment, BusError> {
        let marker = self.next_marker;
        self.next_marker += 1;
        self.bus.attach(eng, reader, needle, at, gain, marker)
    }

    pub fn detach(&mut self, eng: &Engine, att: &Attachment) { self.bus.detach(eng, att); }
    pub fn release(&mut self, eng: &Engine, needle: Needle) -> Result<(), BusError> { self.bus.release(eng, needle) }
    pub fn expire(&mut self, eng: &Engine, now: u64) -> Vec<Needle> { self.bus.expire(eng, now) }
    pub fn stats(&mut self) -> BusStats { self.bus.stats() }
    pub fn entry(&self, needle: Needle) -> Option<&BusEntry> { self.bus.get(needle) }
    pub fn bus(&self) -> &ContextBus { &self.bus }
    pub fn bus_mut(&mut self) -> &mut ContextBus { &mut self.bus }
}
