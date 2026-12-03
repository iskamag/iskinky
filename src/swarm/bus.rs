//! The swarm bus: publish agent K/V pages into a reader's page table as a logical concatenation.
//!
//! NoPE makes the bus a page-table edit: the agent's rows carry no position, and the reader's
//! attention derives `d = pos - p` from the logical page they land on. Agents must be page
//! aligned: a partial last page cannot be masked and would be attended as real keys, so
//! [`publish`] rejects an agent cache that is not a whole number of pages.
//!
//! The aperture decides which tables receive the bus:
//! - `Near` maps the 8 full-attention slots and the part of the 40-slot sliding-window table the
//!   reader's first query can see (the last `SWA_PAGES - 1` bus pages), so every one of the 48
//!   layer executions sees the bus while it is inside the reader's first 1024 logical positions.
//! - `Far` maps the 8 full-attention slots only; the reader prefills with `swa_min_kpos = 32 *
//!   pages`, so the sliding-window slots never read it (content-only bus at all real distances).
//!
//! Every logical page in the reader's read range must be mapped: an `INVALID` entry is an
//! out-of-bounds GPU address, not a wrong answer. [`assert_bus_dense`] is the admission check and
//! must run *before* the reader's first forward.

use crate::engine::Engine;
use crate::paged::{KV_BLK, SWA_PAGES};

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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Publish {
    /// refcounted page sharing: one table entry per (page, reader), no copy (`PageTable::share_page`)
    Share,
    /// copy the rows into a page the reader allocated itself (the `share ≡ copy` gate)
    Copy,
}

/// One published logical page: (kind, logical page in the reader, pid mapped there). `release` undoes it.
pub type PageRef = (usize, usize, u32);

/// Which agent (and which of its logical pages) supplies a bus logical page.
#[derive(Clone, Copy, Debug)]
pub struct Source { pub stream: usize, pub local_page: usize, pub n_pages: usize }

pub struct Mounted {
    pub reader: usize,
    pub pages: usize,
    pub sources: Vec<Source>,
    pub refs: Vec<PageRef>,
    pub aperture: Aperture,
}

impl Mounted {
    pub fn release(self, eng: &Engine) { release(eng, self.reader, &self.refs); }
}

fn table(p: &crate::paged::PagedKv, seq: usize, kind: usize) -> &crate::paged::PageTable {
    if kind == 0 { &p.seqs[seq].swa } else { &p.seqs[seq].full }
}

/// The source pid for logical page `page` of `src`, asserting it is exactly that page.
fn src_pid(eng: &Engine, src: usize, kind: usize, page: usize, what: &str) -> u32 {
    let pg = eng.paged.borrow();
    let p = pg.as_ref().expect("swarm bus requires paged KV");
    let tab = table(p, src, kind);
    let idx = tab.index_of(page);
    assert_eq!(tab.page_of[idx], page as i64,
        "swarm {what}: stream {src} kind {kind} page {page} is not mapped (agent cache not page aligned?)");
    tab.entries[idx]
}

/// Map one logical page of `src` at logical page `dst_page` of `dst` and return the pid.
fn map_one(eng: &Engine, src: usize, dst: usize, kind: usize, src_page: usize, dst_page: usize, mode: Publish) -> u32 {
    let pid = src_pid(eng, src, kind, src_page, "publish");
    match mode {
        Publish::Share => {
            eng.paged.borrow_mut().as_mut().unwrap().share_page(dst, kind, dst_page, pid);
            pid
        }
        Publish::Copy => {
            let dpid = eng.alloc_page_at(dst, kind, dst_page);
            eng.copy_page_rows(kind, pid, dpid);
            dpid
        }
    }
}

/// Publish `agents` (in bus order, with `gain` copies each) into `reader` at logical pages starting
/// at 0. `agents` is `(stream, n_past)`; every cache must be a whole number of pages.
pub fn publish(eng: &Engine, agents: &[(usize, usize)], reader: usize, gain: usize, aperture: Aperture, mode: Publish) -> Mounted {
    eng.assert_nope("swarm bus");
    assert!(gain >= 1, "bus gain must be >= 1");
    let mut sources = Vec::new();
    let mut bases: Vec<usize> = Vec::new();
    let mut full_refs: Vec<PageRef> = Vec::new();
    let mut page = 0usize;
    for &(src, n_past) in agents {
        assert_eq!(n_past % KV_BLK, 0, "agent cache of {n_past} tokens is not page aligned");
        let np = n_past / KV_BLK;
        // the source's whole cache must be dense before anything is mapped
        {
            let pg = eng.paged.borrow();
            let p = pg.as_ref().expect("swarm bus requires paged KV");
            for lp in 0..np {
                let idx = p.seqs[src].full.index_of(lp);
                assert_eq!(p.seqs[src].full.page_of[idx], lp as i64,
                    "agent {src} has a full-attention hole at page {lp}");
            }
        }
        for _ in 0..gain {
            for lp in 0..np {
                let pid = map_one(eng, src, reader, 1, lp, page + lp, mode);
                full_refs.push((1, page + lp, pid));
            }
            bases.push(page);
            sources.push(Source { stream: src, local_page: 0, n_pages: np });
            page += np;
        }
    }
    let mut refs = full_refs;
    if aperture == Aperture::Near {
        // Only the bus pages the reader's first query can see: the window at pos = 32*pages starts
        // at page `pages - 32` (SWA_PAGES - 1 = 32). Mapping the older ones would only collide with
        // the reader's own first page in the 33-entry wrapping table.
        let start = page.saturating_sub(SWA_PAGES - 1);
        for lp in start..page {
            let (s, base) = sources.iter().zip(&bases)
                .find(|(s, b)| lp >= **b && lp < **b + s.n_pages)
                .expect("bus page has no source");
            let pid = map_one(eng, s.stream, reader, 0, lp - base, lp, mode);
            refs.push((0, lp, pid));
        }
    }
    eng.sync_stream_tables(reader);
    Mounted { reader, pages: page, sources, refs, aperture }
}

/// Undo `publish`. A logical page the reader has since reused or retired no longer holds the
/// published pid (and its reference was already dropped by `prepare`), so it is skipped.
pub fn release(eng: &Engine, dst: usize, refs: &[PageRef]) {
    for &(kind, page, pid) in refs {
        let mut pg = eng.paged.borrow_mut();
        let p = pg.as_mut().expect("release of a swarm bus without a pool");
        let tab = if kind == 0 { &mut p.seqs[dst].swa } else { &mut p.seqs[dst].full };
        if tab.unset(page) == Some(pid) {
            if kind == 0 { p.swa.pages.release(pid); } else { p.full.pages.release(pid); }
        }
    }
    eng.sync_stream_tables(dst);
}

/// Admission check, before the reader's first forward: every bus full page is dense, and (near)
/// the sliding-window tail the first query reads is mapped too.
pub fn assert_bus_dense(eng: &Engine, reader: usize, pages: usize, aperture: Aperture) -> Result<(), String> {
    let pg = eng.paged.borrow();
    let p = pg.as_ref().ok_or("swarm bus without paged KV")?;
    for page in 0..pages {
        let idx = p.seqs[reader].full.index_of(page);
        if p.seqs[reader].full.page_of[idx] != page as i64 {
            return Err(format!("full-attention hole at bus page {page} of reader {reader}"));
        }
    }
    if aperture == Aperture::Near {
        let start = pages.saturating_sub(SWA_PAGES - 1);
        for page in start..pages {
            let idx = p.seqs[reader].swa.index_of(page);
            if p.seqs[reader].swa.page_of[idx] != page as i64 {
                return Err(format!("sliding-window hole at bus page {page} of reader {reader}"));
            }
        }
    }
    Ok(())
}

/// Post-forward invariant walk: every logical page in `[0, pos]` the attention actually reads is
/// mapped. Full attention reads `[0, pos]`; the sliding window reads
/// `[max(pos+1-EXT, min_kpos) / 32, pos / 32]`.
pub fn assert_dense(eng: &Engine, seq: usize, pos: usize, min_kpos: usize) -> Result<(), String> {
    let pg = eng.paged.borrow();
    let p = pg.as_ref().ok_or("assert_dense without paged KV")?;
    let last = pos / KV_BLK;
    for page in 0..=last {
        let idx = p.seqs[seq].full.index_of(page);
        if p.seqs[seq].full.page_of[idx] != page as i64 {
            return Err(format!("full-attention hole at logical page {page} of stream {seq} (pos {pos})"));
        }
    }
    let first_pos = (pos + 1).saturating_sub(crate::engine::EXT).max(min_kpos);
    for page in first_pos / KV_BLK..=last {
        let idx = p.seqs[seq].swa.index_of(page);
        if p.seqs[seq].swa.page_of[idx] != page as i64 {
            return Err(format!("sliding-window hole at logical page {page} of stream {seq} (pos {pos})"));
        }
    }
    Ok(())
}
