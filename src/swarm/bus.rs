//! The swarm's view of the shared [`ContextBus`]: publish every kept agent's cache and attach the
//! concatenation to one reader, with the near/far aperture.
//!
//! `Near` also maps the last `SWA_PAGES-1` bus pages into the reader's sliding-window table, so all
//! 48 layer executions see the bus while it is inside the reader's first 1024 logical positions.
//! `Far` leaves it to the 8 full-attention slots (content-only: the sliding-window slots never read
//! it), which is what a peer attaches at a turn boundary. `Copy` maps the same rows through a private
//! copy instead of a shared page (the `share ≡ copy` gate).

use crate::context_bus::{Attachment, BusError, ContextBus, Needle, PublishMode};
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
    /// refcounted page sharing: one table entry per (page, reader), no copy
    Share,
    /// copy the rows into private pages (the `share ≡ copy` gate)
    Copy,
}

/// One published agent: `(stream, n_past)` in bus order, `n_past` a whole number of pages.
pub type Source = (usize, usize);

/// What the reader actually sees on the bus. `Real` is the measured channel; the rest are controls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BusLayout {
    /// the agents' own K/V rows
    Real,
    /// zero-filled pages of the same length (content-free, same page count and layout)
    Zero,
    /// real rows, logical pages reversed within every entry (a permutation with no new content)
    Shuffle,
    /// only the first page of the first agent is real; the rest are zero (notification-only hint)
    Header,
}

impl BusLayout {
    pub fn parse(s: &str) -> Option<BusLayout> {
        match s.to_ascii_lowercase().as_str() {
            "real" => Some(BusLayout::Real),
            "zero" => Some(BusLayout::Zero),
            "shuffle" => Some(BusLayout::Shuffle),
            "header" => Some(BusLayout::Header),
            _ => None,
        }
    }
    pub fn label(&self) -> &'static str {
        match self { BusLayout::Real => "real", BusLayout::Zero => "zero", BusLayout::Shuffle => "shuffle", BusLayout::Header => "header" }
    }
}

/// An attached bus. Dropping it without [`Mounted::release`] leaks pins (the test harness asserts
/// the live-page count, which is the point).
pub struct Mounted {
    pub reader: usize,
    pub pages: usize,
    pub aperture: Aperture,
    pub bus: ContextBus,
    pub needles: Vec<Needle>,
    pub atts: Vec<Attachment>,
}

impl Mounted {
    pub fn release(mut self, eng: &Engine) {
        for att in &self.atts { self.bus.detach(eng, att); }
        for &n in &self.needles { let _ = self.bus.release(eng, n); }
        self.atts.clear();
        self.needles.clear();
    }
}

/// Publish `agents` (in bus order, with `gain` copies each) into `reader` at logical pages starting
/// at 0. Every cache must be a whole number of pages and dense.
pub fn publish(eng: &Engine, agents: &[Source], reader: usize, gain: usize, aperture: Aperture, mode: Publish) -> Mounted {
    publish_layout(eng, agents, reader, gain, aperture, mode, BusLayout::Real)
}

pub fn publish_layout(eng: &Engine, agents: &[Source], reader: usize, gain: usize, aperture: Aperture,
                      mode: Publish, layout: BusLayout) -> Mounted {
    eng.assert_nope("swarm bus");
    assert!(gain >= 1, "bus gain must be >= 1");
    let mut bus = ContextBus::new();
    let mut needles = Vec::new();
    let mut atts = Vec::new();
    let mut bases: Vec<usize> = Vec::new();
    let mut page = 0usize;
    let pmode = match mode { Publish::Share => PublishMode::Pin, Publish::Copy => PublishMode::Copy };
    for (i, &(src, n_past)) in agents.iter().enumerate() {
        assert_eq!(n_past % KV_BLK, 0, "agent cache of {n_past} tokens is not page aligned");
        let np = n_past / KV_BLK;
        let real = bus.publish_mode(eng, src, 0..n_past, &format!("agent-{i}"), "", 0, pmode)
            .unwrap_or_else(|e| panic!("swarm bus publish: {e}"));
        needles.push(real);
        let at = page * KV_BLK;
        let att = match layout {
            BusLayout::Real => bus.attach(eng, reader, real, at, gain, i as u64),
            BusLayout::Shuffle => {
                let order: Vec<usize> = (0..np).rev().collect();
                bus.attach_ordered(eng, reader, real, at, gain, i as u64, Some(&order))
            }
            BusLayout::Zero | BusLayout::Header => {
                let z = bus.publish_mode(eng, src, 0..n_past, &format!("agent-{i}-zero"), "", 0, PublishMode::Zero)
                    .unwrap_or_else(|e| panic!("swarm bus zero publish: {e}"));
                needles.push(z);
                let mut a = bus.attach(eng, reader, z, at, gain, i as u64)
                    .unwrap_or_else(|e| panic!("swarm bus zero attach: {e}"));
                if layout == BusLayout::Header && i == 0 {
                    // overlay only the real first page; every other page stays zero
                    let pid = bus.get(real).unwrap().header_page;
                    map_over(eng, &mut a, 0, pid);
                }
                Ok(a)
            }
        }.unwrap_or_else(|e| panic!("swarm bus attach: {e}"));
        bases.push(page);
        page += np * gain;
        atts.push(att);
    }
    if aperture == Aperture::Near {
        // Only the bus pages the reader's first query can see: the window at pos = 32*pages starts
        // at page `pages - 32` (SWA_PAGES - 1 = 32). Mapping older ones would collide with the
        // reader's own first page in the 33-entry wrapping table. A sliding-window tile is a
        // different page class, so this maps the SOURCE's SWA pid for the same logical page (the
        // near aperture was always the window view of the same content, not a copy of the body).
        let start = page.saturating_sub(SWA_PAGES - 1);
        for lp in start..page {
            let ai = (0..atts.len()).rev().find(|&i| lp >= bases[i]).expect("bus page has no source");
            let a = &atts[ai];
            let g = a.pages / a.gain;
            let local = (lp - bases[ai]) % g;
            let (src, n_past) = agents[ai];
            let pid = source_swa_pid(eng, src, local, n_past / KV_BLK);
            map_swa(eng, &mut atts[ai], lp, pid);
        }
    }
    eng.sync_stream_tables(reader);
    Mounted { reader, pages: page, aperture, bus, needles, atts }
}

/// The source agent's sliding-window pid for logical page `local` (0..n_pages).
fn source_swa_pid(eng: &Engine, src: usize, local: usize, _n_pages: usize) -> u32 {
    let pg = eng.paged.borrow();
    let p = pg.as_ref().expect("swarm bus requires paged KV");
    let tab = &p.seqs[src].swa;
    let idx = tab.index_of(local);
    assert_eq!(tab.page_of[idx], local as i64, "agent {src} has no sliding-window page {local}");
    tab.entries[idx]
}

/// Replace the mapping at one logical page with `pid` (header-only control).
fn map_over(eng: &Engine, att: &mut Attachment, logical: usize, pid: u32) {
    let mut pg = eng.paged.borrow_mut();
    let p = pg.as_mut().expect("swarm bus requires paged KV");
    p.share_page(att.reader, 1, logical, pid);
    att.refs.push((1usize, logical, pid));
}

fn map_swa(eng: &Engine, att: &mut Attachment, logical: usize, pid: u32) {
    let mut pg = eng.paged.borrow_mut();
    let p = pg.as_mut().expect("swarm bus requires paged KV");
    p.share_page(att.reader, 0, logical, pid);
    att.refs.push((0usize, logical, pid));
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

/// A readable error for a failed publication, used by the CLI.
pub fn publish_error(e: BusError) -> String { e.to_string() }
