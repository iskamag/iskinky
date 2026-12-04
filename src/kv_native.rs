//! The KV-native API: a stream is a **sparse map of logical page → source**, and the engine
//! computes exactly the pages the map does not supply. This module is the vocabulary of
//! `docs/shared-kv.md`; the engine (serving, the swarm, `.ikv`, SCR) is expected to speak it, not to
//! pass prompt lengths around.
//!
//! Objects (§2):
//! - a **span** is a page-aligned K/V range identified by its content, with an optional repair seam;
//! - a **placement** is `logical page → Write(tokens) | Map{span, src_page}`. A page with no source
//!   is a **hole**: not computed, not mapped, never attended;
//! - **padding** normalises an edit onto page boundaries with the model's own pad token, so a mount
//!   never needs a position that a page table cannot address.
//!
//! A page carries no position (the reader derives `d = pos - p`), so mapping it anywhere is a table
//! write — never a recompute. It does not carry its history either: a mounted page's rows were
//! produced by its own causal input, which is the approximation the protocol makes on purpose (§1).
//! The engine's obligation is that a mapped page is attended (§9 of the doc), not that it was made
//! here.

use std::collections::{BTreeMap, HashSet};

use crate::paged::{prefill_range_from, seq_page_demand, KV_BLK, SWA_PAGES};

/// Opaque, content-addressed handle to a span.
pub type SpanId = u64;

/// Control lanes (§6). A token lookup must never return a control span as real content.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lane {
    Real,
    Zero,
    Header,
}

impl Lane {
    pub fn label(self) -> &'static str {
        match self {
            Lane::Real => "real",
            Lane::Zero => "zero",
            Lane::Header => "header",
        }
    }
}

/// Where a span's pages live (§10). Storage is a tier of the value, not a kind of entry: demotion
/// changes latency, never correctness and never the id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    Vram,
    Host,
    Disk,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ApiError {
    UnknownSpan(SpanId),
    OutOfRange { what: &'static str, value: usize, max: usize },
    /// The protocol defines the operation; the engine has not been brought up to it yet.
    Unsupported(&'static str),
    /// A page table cannot express this: a control lane split by an edit has no tokens to write, or
    /// a mount was asked for at a position that is not a page boundary.
    Message(String),
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ApiError::UnknownSpan(id) => write!(f, "unknown span {id}"),
            ApiError::OutOfRange { what, value, max } => write!(f, "{what} {value} exceeds {max}"),
            ApiError::Unsupported(what) => write!(f, "not implemented by the engine: {what}"),
            ApiError::Message(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for ApiError {}

/// The causal-input digest of a token sequence: FNV-1a over the tokens with the length mixed in.
///
/// This is a **lookup hint**, not a span id: it says which context produced some pages (so a
/// same-path candidate can be preferred). Whether the pages are the same is decided by their pids.
pub fn context_digest(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (tokens.len() as u64);
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The causal-input digest of a span that ends at `start + len` of a stream whose tokens are `causal`.
/// For `start == 0` this is [`context_digest`] of the span's own tokens. A lookup hint, not an id.
pub fn context_digest_at(causal: &[u32], start: usize, len: usize) -> u64 {
    assert!(start + len <= causal.len(), "span {start}+{len} beyond {} causal tokens", causal.len());
    context_digest(&causal[..start + len])
}

/// What one logical page holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Page {
    /// Tokens this stream computes (prefill, or the write-on-copy of a shared page). Only the
    /// stream's last page may hold fewer than [`KV_BLK`] tokens.
    Write(Vec<u32>),
    /// One page of a published span. `len` is [`KV_BLK`] everywhere except possibly the last page,
    /// where the rows past the stream's end are simply never read.
    Map { id: SpanId, src_page: u32, len: u8 },
}

impl Page {
    fn tokens(&self) -> usize {
        match self {
            Page::Write(t) => t.len(),
            Page::Map { len, .. } => *len as usize,
        }
    }
}

/// One part of a splice (§7): computed tokens, or a span slice mapped here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Part {
    Write(Vec<u32>),
    /// `pages == 0` maps through the span's end; `copies` repeats the same pages.
    Map { id: SpanId, from_page: u32, pages: u32, copies: u32 },
}

/// A stream: logical page → source, holes allowed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Placement {
    pages: BTreeMap<u32, Page>,
}

impl Placement {
    pub fn new() -> Placement {
        Placement { pages: BTreeMap::new() }
    }

    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    /// Token length of the stream: the end of its last page.
    pub fn len(&self, _spans: &dyn SpanLookup) -> usize {
        match self.pages.iter().next_back() {
            Some((p, page)) => *p as usize * KV_BLK + page.tokens(),
            None => 0,
        }
    }

    /// `page → source`, ascending.
    pub fn pages(&self) -> impl Iterator<Item = (u32, &Page)> {
        self.pages.iter().map(|(&p, page)| (p, page))
    }

    pub fn page(&self, page: u32) -> Option<&Page> {
        self.pages.get(&page)
    }

    /// Append tokens at the end of the stream. Fills a partial last page (`Write` only: a mapped
    /// page's rows are the span's own, so appending to one is not a table operation).
    pub fn append(&mut self, tokens: &[u32]) -> Result<(), ApiError> {
        if tokens.is_empty() { return Ok(()); }
        let mut at = 0usize;
        if let Some((&last, _)) = self.pages.iter().next_back() {
            let end = last as usize * KV_BLK;
            let have = self.pages[&last].tokens();
            if have < KV_BLK {
                match self.pages.get_mut(&last) {
                    Some(Page::Write(t)) => {
                        let take = (KV_BLK - have).min(tokens.len());
                        t.extend_from_slice(&tokens[..take]);
                        at = take;
                        if take == tokens.len() { return Ok(()); }
                    }
                    _ => {
                        return Err(ApiError::Message(
                            "a mapped page cannot be extended: map whole pages, or write them".into()));
                    }
                }
                let _ = end;
            }
        }
        let mut page = match self.pages.iter().next_back() {
            Some((&p, _)) => {
                let have = self.pages[&p].tokens();
                if have < KV_BLK { p } else { p + 1 }
            }
            None => 0,
        };
        while at < tokens.len() {
            let take = (tokens.len() - at).min(KV_BLK);
            self.pages.insert(page, Page::Write(tokens[at..at + take].to_vec()));
            at += take;
            page += 1;
        }
        Ok(())
    }

    /// Map `pages` pages of a span (through its end when `pages == 0`), `copies` times, at the end of
    /// the stream. The stream must end on a page boundary: padding is the caller's business (§2).
    pub fn map(&mut self, spans: &dyn SpanLookup, id: SpanId, from_page: u32, pages: u32, copies: u32) -> Result<(), ApiError> {
        let end = self.len(spans);
        if end % KV_BLK != 0 {
            return Err(ApiError::Message(format!(
                "a mount at {end} is not page aligned: pad the stream to the boundary first")));
        }
        let np = Self::span_np(spans, id)?;
        let from = from_page as usize;
        let n = if pages == 0 { np.saturating_sub(from) } else { pages as usize };
        if n == 0 || from + n > np {
            return Err(ApiError::OutOfRange { what: "mount pages", value: from + n, max: np });
        }
        if copies == 0 { return Err(ApiError::Message("a mount needs at least one copy".into())); }
        let mut page = (end / KV_BLK) as u32;
        for _ in 0..copies {
            for k in 0..n {
                self.pages.insert(page, Page::Map { id, src_page: (from + k) as u32, len: KV_BLK as u8 });
                page += 1;
            }
        }
        Ok(())
    }

    /// Replace `[at, at + remove)` with `parts`, keeping the tail's mounts (§7).
    ///
    /// The two boundaries are normalised with `pad` tokens: the page `at` falls inside is completed
    /// (its prefix tokens stay), and the tail is shifted to a page boundary. What a splice never does
    /// is recompute a page it can re-address, or drop a mount because the edit moved it. Returns the
    /// number of pad tokens inserted.
    pub fn splice(&mut self, spans: &dyn SpanLookup, at: usize, remove: usize, parts: &[Part], pad: u32) -> Result<usize, ApiError> {
        let len = self.len(spans);
        if at > len || at + remove > len {
            return Err(ApiError::OutOfRange { what: "splice range", value: at + remove, max: len });
        }
        let tail = at + remove;
        let mut out = Placement::new();
        let mut padded = 0usize;

        // Prefix: every page that ends at or before `at`, plus the kept prefix of the page `at`
        // falls inside.
        let last = if at == 0 { None } else { Some(((at - 1) / KV_BLK) as u32) };
        for p in self.pages.range(..=last.unwrap_or(0)) {
            let (&idx, page) = p;
            if last.is_none() { break; }
            let keep = if idx as usize == at / KV_BLK { at % KV_BLK } else { page.tokens() };
            if keep == 0 { continue; }
            out.pages.insert(idx, Self::slice_page(spans, page, keep)?);
        }
        // Complete the boundary page with padding so the parts land on a page boundary.
        if at % KV_BLK != 0 {
            let p = (at / KV_BLK) as u32;
            let fill = KV_BLK - at % KV_BLK;
            padded += Self::pad_page(&mut out, p, fill, pad);
        }

        // The replacement.
        for part in parts {
            match part {
                Part::Write(t) => out.append(t)?,
                Part::Map { id, from_page, pages, copies } => {
                    if out.len(spans) % KV_BLK != 0 {
                        let p = (out.len(spans) / KV_BLK) as u32;
                        let fill = KV_BLK - out.len(spans) % KV_BLK;
                        padded += Self::pad_page(&mut out, p, fill, pad);
                    }
                    out.map(spans, *id, *from_page, *pages, *copies)?;
                }
            }
        }

        // Tail: the same pages, shifted by whole pages. The page `tail` falls inside cannot be
        // mapped from its middle, so its suffix is written and completed with padding.
        if tail < len {
            if out.len(spans) % KV_BLK != 0 {
                let p = (out.len(spans) / KV_BLK) as u32;
                let fill = KV_BLK - out.len(spans) % KV_BLK;
                padded += Self::pad_page(&mut out, p, fill, pad);
            }
            let first_src = (tail / KV_BLK) as u32;
            let skip = tail % KV_BLK;
            let mut next_src = first_src;
            if skip != 0 {
                let page = self.pages.get(&first_src).ok_or_else(|| ApiError::Message(format!(
                    "a splice boundary inside a hole ({tail}) is not expressible")))?;
                let mut t = Self::page_tokens(spans, page)?[skip..].to_vec();
                let p = (out.len(spans) / KV_BLK) as u32;
                let fill = KV_BLK - t.len();
                t.extend(std::iter::repeat(pad).take(fill));
                padded += fill;
                out.pages.insert(p, Page::Write(t));
                next_src += 1;
            }
            let out_page = (out.len(spans) / KV_BLK) as u32;
            let shift = out_page as i64 - next_src as i64;
            for (&idx, page) in self.pages.range(next_src..) {
                out.pages.insert((idx as i64 + shift) as u32, page.clone());
            }
        }
        *self = out;
        Ok(padded)
    }

    /// Forget the pages `[at, at + remove)` covers **entirely**: they become holes, the stream keeps
    /// its length and every other page keeps its position. Returns the pages forgotten.
    pub fn forget(&mut self, at: usize, remove: usize) -> usize {
        let end = at + remove;
        let first = at.div_ceil(KV_BLK);
        let last = end / KV_BLK;
        let mut n = 0;
        for p in first..last {
            if self.pages.remove(&(p as u32)).is_some() { n += 1; }
        }
        n
    }

    /// Discard everything at and after `at`.
    pub fn truncate(&mut self, spans: &dyn SpanLookup, at: usize) -> Result<(), ApiError> {
        let len = self.len(spans);
        if at >= len { return Ok(()); }
        let keep_page = (at / KV_BLK) as u32;
        let keep = at % KV_BLK;
        self.pages.split_off(&(keep_page + 1));
        match self.pages.get(&keep_page).cloned() {
            None => { self.pages.remove(&keep_page); }
            Some(_) if keep == 0 => { self.pages.remove(&keep_page); }
            Some(page) if page.tokens() == keep => { let _ = page; }
            Some(page) => {
                // A partial page is legal at the end of a stream: its rows past `keep` are never read.
                let page = match page {
                    Page::Map { id, src_page, .. } => Page::Map { id, src_page, len: keep as u8 },
                    Page::Write(t) => Page::Write(t[..keep].to_vec()),
                };
                self.pages.insert(keep_page, page);
            }
        }
        Ok(())
    }

    pub fn tokens(&self, spans: &dyn SpanLookup) -> Vec<u32> {
        self.tokens_opt(spans).unwrap_or_default()
    }

    /// The stream's tokens. Holes contribute nothing; `None` if a page's tokens are unavailable
    /// (a control lane's rows are synthetic, so it has no token vector).
    pub fn tokens_opt(&self, spans: &dyn SpanLookup) -> Option<Vec<u32>> {
        let mut out = Vec::new();
        for (_, page) in self.pages.iter() {
            match page {
                Page::Write(t) => out.extend_from_slice(t),
                Page::Map { id, src_page, len } => {
                    let t = spans.span_tokens(*id)?;
                    let lo = *src_page as usize * KV_BLK;
                    let hi = (lo + *len as usize).min(t.len());
                    out.extend_from_slice(&t[lo.min(hi)..hi]);
                }
            }
        }
        Some(out)
    }

    /// Compact `page:source` rendering for diagnostics; token vectors are not printable.
    pub fn shape(&self, _spans: &dyn SpanLookup) -> String {
        let mut out = String::new();
        let mut prev: Option<u32> = None;
        for (&p, page) in self.pages.iter() {
            if let Some(q) = prev {
                for hole in q + 1..p { out += &format!("p{hole}:hole "); }
            }
            let s = match page {
                Page::Write(t) => format!("write({})", t.len()),
                Page::Map { id, src_page, len } => format!("map({id}@{src_page},{len})"),
            };
            out += &format!("p{p}:{s} ");
            prev = Some(p);
        }
        out.trim_end().to_string()
    }

    /// Resolve into page-table writes, written runs and holes (§3).
    pub fn resolve(&self, _spans: &dyn SpanLookup) -> Result<Resolved, ApiError> {
        let mut mounts: Vec<MountPlan> = Vec::new();
        let mut gaps: Vec<Gap> = Vec::new();
        let mut holes: Vec<Hole> = Vec::new();
        // (id, src0, pages, at) of the mount run being extended
        let mut run: Option<(SpanId, u32, u32, usize)> = None;
        let mut next = 0usize; // first token position with no source yet
        for (&p, page) in self.pages.iter() {
            let at = p as usize * KV_BLK;
            if at > next {
                holes.push(Hole { at: next, tokens: at - next });
            }
            match page {
                Page::Map { id, src_page, .. } => {
                    let extends = match run {
                        Some((rid, src0, pages, rat)) =>
                            rid == *id && *src_page == src0 + pages && at == rat + pages as usize * KV_BLK,
                        None => false,
                    };
                    if extends {
                        let (id, src0, pages, rat) = run.take().unwrap();
                        run = Some((id, src0, pages + 1, rat));
                    } else {
                        if let Some((id, src0, pages, rat)) = run.take() {
                            mounts.push(MountPlan { id, from_page: src0 as usize, pages: pages as usize, at: rat });
                        }
                        run = Some((*id, *src_page, 1, at));
                    }
                }
                Page::Write(t) => {
                    if let Some((id, src0, pages, rat)) = run.take() {
                        mounts.push(MountPlan { id, from_page: src0 as usize, pages: pages as usize, at: rat });
                    }
                    match gaps.last_mut() {
                        Some(g) if g.at + g.tokens.len() == at => g.tokens.extend_from_slice(t),
                        _ => gaps.push(Gap { at, tokens: t.clone() }),
                    }
                }
            }
            next = at + page.tokens();
        }
        if let Some((id, src0, pages, rat)) = run.take() {
            mounts.push(MountPlan { id, from_page: src0 as usize, pages: pages as usize, at: rat });
        }
        Ok(Resolved { mounts, gaps, holes, len: next })
    }

    fn span_np(spans: &dyn SpanLookup, id: SpanId) -> Result<usize, ApiError> {
        let np = spans.span_pages(id).ok_or(ApiError::UnknownSpan(id))?;
        if np == 0 { return Err(ApiError::Message(format!("span {id} has no full-attention pages"))); }
        Ok(np)
    }

    /// Tokens of one source page of a span.
    fn span_page_tokens(spans: &dyn SpanLookup, id: SpanId, src_page: u32, keep: usize) -> Result<Vec<u32>, ApiError> {
        let t = spans.span_tokens(id).ok_or_else(|| ApiError::Message(format!(
            "span {id} has no token vector: a control lane cannot be written")))?;
        let lo = src_page as usize * KV_BLK;
        let hi = (lo + keep).min(t.len());
        Ok(t[lo.min(hi)..hi].to_vec())
    }

    /// Keep the first `keep` tokens of `page`; a partial span page becomes a written page.
    fn slice_page(spans: &dyn SpanLookup, page: &Page, keep: usize) -> Result<Page, ApiError> {
        if keep >= page.tokens() {
            return Ok(page.clone());
        }
        match page {
            Page::Write(t) => Ok(Page::Write(t[..keep].to_vec())),
            Page::Map { id, src_page, .. } => Ok(Page::Write(Self::span_page_tokens(spans, *id, *src_page, keep)?)),
        }
    }

    fn page_tokens(spans: &dyn SpanLookup, page: &Page) -> Result<Vec<u32>, ApiError> {
        match page {
            Page::Write(t) => Ok(t.clone()),
            Page::Map { id, src_page, len } => Self::span_page_tokens(spans, *id, *src_page, *len as usize),
        }
    }

    /// Fill page `p` up to `KV_BLK` tokens with pad tokens. Returns the pads used.
    fn pad_page(out: &mut Placement, p: u32, fill: usize, pad: u32) -> usize {
        if fill == 0 { return 0; }
        let mut t = match out.pages.remove(&p) {
            Some(Page::Write(t)) => t,
            Some(other) => { out.pages.insert(p, other); return 0; }
            None => Vec::new(),
        };
        let n = fill.min(KV_BLK - t.len());
        t.extend(std::iter::repeat(pad).take(n));
        out.pages.insert(p, Page::Write(t));
        n
    }
}

/// What a placement needs from the span store.
pub trait SpanLookup {
    fn span_len(&self, id: SpanId) -> Option<usize>;
    fn span_tokens(&self, id: SpanId) -> Option<&[u32]>;
    fn span_lane(&self, id: SpanId) -> Option<Lane>;
    /// Full-attention pages the span pins (`tokens.len() / KV_BLK`).
    fn span_pages(&self, id: SpanId) -> Option<usize>;
}

/// One page-table write: map `pages` pages of `id` from `from_page`, at logical token `at`. The
/// last mapped page of a stream may hold fewer than [`KV_BLK`] tokens: the rows past the end are
/// simply never read, so `pages * KV_BLK` may exceed `Resolved::len - at` for the final mount.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MountPlan {
    pub id: SpanId,
    pub from_page: usize,
    pub pages: usize,
    pub at: usize,
}

/// One run of pages this stream writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gap {
    pub at: usize,
    pub tokens: Vec<u32>,
}

/// Pages with no source: not computed, not mapped, never attended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hole {
    pub at: usize,
    pub tokens: usize,
}

/// The resolution of a placement.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Resolved {
    pub mounts: Vec<MountPlan>,
    pub gaps: Vec<Gap>,
    pub holes: Vec<Hole>,
    pub len: usize,
}

/// Pages a placement must allocate (§5): the pages it writes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Demand {
    pub full: usize,
    pub swa: usize,
}

impl Resolved {
    /// Charge the placement for the pages it writes. `chunk` is the prefill chunk size the engine
    /// will use. A mounted page is a refcount and a table write; a hole is nothing at all.
    pub fn demand(&self, spans: &dyn SpanLookup, chunk: usize) -> Demand {
        let chunk = chunk.max(1);
        let mut supplied_full: HashSet<usize> = HashSet::new();
        let mut supplied_swa: HashSet<usize> = HashSet::new();
        for m in &self.mounts {
            let whole = spans.span_pages(m.id).unwrap_or(0);
            let base = m.at / KV_BLK;
            for p in base..base + m.pages { supplied_full.insert(p); }
            // a near aperture exists only where the mount reaches the span's own tail
            if m.from_page + m.pages == whole && whole > 0 {
                let w = (SWA_PAGES - 1).min(m.pages);
                for p in base + m.pages - w..base + m.pages { supplied_swa.insert(p); }
            }
        }
        let mut written: HashSet<usize> = HashSet::new();
        let mut peak_swa_new = 0usize;
        for g in &self.gaps {
            if g.tokens.is_empty() { continue; }
            for p in g.at / KV_BLK..=(g.at + g.tokens.len() - 1) / KV_BLK {
                if !supplied_full.contains(&p) { written.insert(p); }
            }
            let end = g.at + g.tokens.len();
            let mut p0 = g.at;
            while p0 < end {
                let t = (end - p0).min(chunk);
                let (lo, hi) = prefill_range_from(0, p0, t, 0);
                let mut new_pages = 0usize;
                for p in lo..=hi {
                    if supplied_swa.contains(&p) { continue; }
                    new_pages += 1;
                }
                peak_swa_new = peak_swa_new.max(new_pages);
                p0 += t;
            }
        }
        let (final_swa, _) = seq_page_demand(self.len);
        let end_page = self.len.div_ceil(KV_BLK);
        let final_need = (end_page.saturating_sub(final_swa)..end_page)
            .filter(|p| written.contains(p) && !supplied_swa.contains(p))
            .count();
        Demand { full: written.len(), swa: final_need.max(peak_swa_new) }
    }
}

/// The engine surface the KV-native API requires. Implemented by `serve::PagedBatchEngine`.
pub trait KvNative {
    /// Publish the stream's range `[0, tokens.len())` as a content-addressed span.
    fn kv_publish(&mut self, stream: usize, tokens: &[u32], lane: Lane, seam: bool) -> Result<SpanId, ApiError>;
    /// Longest prefix of `tokens` this store can supply, `(id, matched tokens)`. Real lanes only.
    fn kv_lookup_prefix(&self, tokens: &[u32]) -> Option<(SpanId, usize)>;
    /// Resolve a placement into mounts, written runs and holes.
    fn kv_resolve(&self, placement: &Placement) -> Result<Resolved, ApiError>;
    /// Serve a placement: mount its spans, compute its written pages, decode `max_new`.
    fn kv_serve(&mut self, placement: &Placement, max_new: usize, seed: u64) -> Result<u64, ApiError>;
    /// The pages this placement must allocate before it runs.
    fn kv_demand(&self, placement: &Placement) -> Result<Demand, ApiError>;
    fn kv_tier(&self, id: SpanId) -> Option<Tier>;
    /// Demote a span's pages under pressure. Identity and mounts are unchanged.
    fn kv_demote(&mut self, id: SpanId) -> Result<(), ApiError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Store(Vec<(SpanId, Vec<u32>, Lane)>);

    impl SpanLookup for Store {
        fn span_len(&self, id: SpanId) -> Option<usize> {
            self.0.iter().find(|s| s.0 == id).map(|s| s.1.len())
        }
        fn span_tokens(&self, id: SpanId) -> Option<&[u32]> {
            // a control lane has rows but no token vector (§6)
            self.0.iter().find(|s| s.0 == id).filter(|s| s.2 == Lane::Real).map(|s| s.1.as_slice())
        }
        fn span_lane(&self, id: SpanId) -> Option<Lane> {
            self.0.iter().find(|s| s.0 == id).map(|s| s.2)
        }
        fn span_pages(&self, id: SpanId) -> Option<usize> {
            self.span_len(id).map(|n| n / KV_BLK)
        }
    }

    fn toks(n: usize) -> Vec<u32> { (0..n as u32).collect() }

    /// xorshift64*: deterministic, no dependency.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Rng { Rng(seed ^ 0x9e37_79b9_7f4a_7c15) }
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
        fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
    }

    #[test]
    fn context_digest_is_the_causal_input_not_an_identity() {
        let a = toks(64);
        assert_eq!(context_digest(&a), context_digest(&a));
        let mut shifted = vec![7];
        shifted.extend_from_slice(&a);
        assert_ne!(context_digest_at(&a, 0, 32), context_digest_at(&shifted, 1, 32));
        assert_eq!(context_digest_at(&a, 0, 64), context_digest(&a));
    }

    #[test]
    fn resolve_splits_the_map_into_mounts_runs_and_holes() {
        let spans = Store(vec![(1, toks(4096), Lane::Real), (2, toks(256), Lane::Real)]);
        let mut p = Placement::new();
        p.map(&spans, 1, 0, 0, 1).unwrap();
        p.append(&toks(64)).unwrap();
        p.map(&spans, 2, 0, 0, 1).unwrap();
        let r = p.resolve(&spans).unwrap();
        assert_eq!(r.len, 4096 + 64 + 256);
        assert_eq!(r.mounts, vec![
            MountPlan { id: 1, from_page: 0, pages: 128, at: 0 },
            MountPlan { id: 2, from_page: 0, pages: 8, at: 4160 },
        ]);
        assert!(r.gaps.iter().any(|g| g.at == 4096 && g.tokens.len() == 64));
        assert!(r.holes.is_empty());
        assert_eq!(p.tokens(&spans).len(), r.len);
    }

    #[test]
    fn a_hole_is_charged_for_nothing_and_shifts_no_position() {
        let spans = Store(vec![(1, toks(4096), Lane::Real)]);
        let mut p = Placement::new();
        p.map(&spans, 1, 0, 0, 1).unwrap();
        p.append(&toks(320)).unwrap();
        let before = p.tokens(&spans);
        let len = p.len(&spans);
        assert_eq!(p.forget(2048, 64), 2, "two whole pages");
        assert_eq!(p.len(&spans), len, "forgetting does not shift the stream");
        let r = p.resolve(&spans).unwrap();
        assert_eq!(r.holes, vec![Hole { at: 2048, tokens: 64 }]);
        assert_eq!(r.mounts.len(), 2, "the mount is split around the hole");
        assert_eq!(r.demand(&spans, 512).full, 10, "only the written tail pages");
        let after = p.tokens(&spans);
        assert_eq!(&after[..2048], &before[..2048]);
        assert_eq!(&after[2048..], &before[2112..], "the gap contributes no tokens");
    }

    #[test]
    fn a_fresh_prompt_allocates_its_whole_footprint_and_the_prefill_peak() {
        let spans = Store(vec![]);
        let mut p = Placement::new();
        p.append(&toks(1280)).unwrap();
        let r = p.resolve(&spans).unwrap();
        let d = r.demand(&spans, 512);
        assert_eq!(d.full, 40);
        assert_eq!(d.swa, 40, "the last chunk reads 32 window + 8 own pages");
        assert_eq!(seq_page_demand(1280).0, 34, "the decode footprint is smaller");
    }

    #[test]
    fn a_mount_lowers_the_charge() {
        let spans = Store(vec![(1, toks(4096), Lane::Real), (2, toks(256), Lane::Real)]);
        let mut p = Placement::new();
        p.map(&spans, 1, 0, 0, 1).unwrap();
        p.append(&toks(32)).unwrap();
        p.map(&spans, 2, 0, 0, 1).unwrap();
        let r = p.resolve(&spans).unwrap();
        assert_eq!(r.demand(&spans, 512).full, 1, "one 32-token gap is one page");
    }

    #[test]
    fn an_unaligned_map_is_refused_and_padding_is_the_answer() {
        let spans = Store(vec![(1, toks(64), Lane::Real)]);
        let mut p = Placement::new();
        p.append(&toks(33)).unwrap();
        assert!(matches!(p.map(&spans, 1, 0, 0, 1), Err(ApiError::Message(_))));
        // the same stream, padded to the boundary, takes the mount
        let mut q = Placement::new();
        q.append(&toks(40)).unwrap();
        q.splice(&spans, 33, 0, &[Part::Map { id: 1, from_page: 0, pages: 0, copies: 1 }], 0).unwrap();
        let r = q.resolve(&spans).unwrap();
        assert_eq!(r.mounts[0].at % KV_BLK, 0);
        assert_eq!(r.mounts[0].id, 1);
    }

    #[test]
    fn a_splice_inserts_a_span_mid_context_and_keeps_the_tail_mounts() {
        // [written 128 | mount 1 (64) | written 64]
        let spans = Store(vec![(1, toks(64), Lane::Real), (2, toks(96), Lane::Real)]);
        let mut p = Placement::new();
        p.append(&toks(128)).unwrap();
        p.map(&spans, 1, 0, 0, 1).unwrap();
        p.append(&toks(64)).unwrap();
        let before = p.tokens(&spans);
        let padded = p.splice(&spans, 128, 0, &[Part::Map { id: 2, from_page: 0, pages: 0, copies: 1 }], 0).unwrap();
        assert_eq!(padded, 0, "the insertion point is already a page boundary");
        let r = p.resolve(&spans).unwrap();
        assert_eq!(r.len, before.len() + 96);
        let ids: Vec<SpanId> = r.mounts.iter().map(|m| m.id).collect();
        assert_eq!(ids, vec![2, 1], "the inserted span and the re-addressed tail");
        assert_eq!(r.mounts[1].at, 224);
        assert_eq!(r.demand(&spans, 512).full, (128 + 64) / KV_BLK, "only the written pages");
    }

    #[test]
    fn a_splice_that_removes_a_token_pads_and_keeps_every_mount() {
        let spans = Store(vec![(1, toks(96), Lane::Real)]);
        let mut p = Placement::new();
        p.append(&toks(32)).unwrap();
        p.map(&spans, 1, 0, 0, 1).unwrap();
        p.append(&toks(32)).unwrap();
        let padded = p.splice(&spans, 40, 1, &[], 9).unwrap();
        // the page at 40 is completed with 23 pads; the tail (written 32 + the rest) shifts
        assert!(padded > 0 && padded < 2 * KV_BLK);
        let r = p.resolve(&spans).unwrap();
        assert!(r.mounts.iter().any(|m| m.id == 1), "the mount survives: {:?}", p.shape(&spans));
        assert_eq!(r.demand(&spans, 512).full <= 4, true);
    }

    #[test]
    fn a_control_lane_split_by_an_edit_is_the_only_refusal() {
        let spans = Store(vec![(1, toks(64), Lane::Zero)]);
        let mut p = Placement::new();
        p.map(&spans, 1, 0, 0, 1).unwrap();
        p.append(&toks(32)).unwrap();
        let before = p.clone();
        // cutting inside the control page would have to write it, and it has no tokens
        assert!(p.splice(&spans, 16, 0, &[Part::Write(toks(1))], 0).is_err());
        assert_eq!(p, before, "a refused splice does not mutate");
        // truncating at a page boundary is a table edit
        p.truncate(&spans, 32).unwrap();
        assert_eq!(p.len(&spans), 32);
    }

    #[test]
    fn truncate_keeps_a_partial_last_page_when_it_can() {
        let spans = Store(vec![(1, toks(64), Lane::Real)]);
        let mut p = Placement::new();
        p.map(&spans, 1, 0, 0, 1).unwrap();
        p.truncate(&spans, 40).unwrap();
        assert_eq!(p.len(&spans), 40);
        assert_eq!(p.tokens(&spans), toks(40));
        // 40 is mid-page: the first page stays a mount (its rows past 40 are simply not read)
        let r = p.resolve(&spans).unwrap();
        assert_eq!(r.mounts[0].at, 0);
        assert_eq!(r.mounts[0].pages, 2);
    }

    #[test]
    fn random_maps_charge_exactly_their_written_pages() {
        let mut rng = Rng::new(0x5eed);
        let mut spans = Store(Vec::new());
        for id in 1..=8u64 { spans.0.push((id, toks((1 + rng.below(8)) * KV_BLK), Lane::Real)); }
        for _ in 0..200 {
            let mut p = Placement::new();
            let mut written = 0usize;
            for _ in 0..1 + rng.below(4) {
                if rng.below(2) == 0 {
                    let n = (1 + rng.below(3)) * KV_BLK;
                    p.append(&toks(n)).unwrap();
                    written += n / KV_BLK;
                } else {
                    let id = 1 + rng.below(8) as u64;
                    p.map(&spans, id, 0, 0, 1 + rng.below(2) as u32).unwrap();
                }
            }
            let r = p.resolve(&spans).unwrap();
            let d = r.demand(&spans, 512);
            assert_eq!(d.full, written, "{}", p.shape(&spans));
            assert_eq!(r.len, p.len(&spans));
            assert_eq!(p.tokens(&spans).len(), r.len);
        }
    }
}
