//! The swarm's view of [`SharedKv`]: publish every kept agent's cache and attach the concatenation
//! to one reader, with the near/far aperture.
//!
//! `Near` maps the context's own sliding-window tail and installs its conv seam, so all 48 layer
//! executions see the bus while it is inside the reader's first 1024 logical positions. `Far` leaves
//! it to the 8 full-attention slots (content-only: the sliding-window slots never read it), which is
//! what a peer attaches at a turn boundary. `Copy` owns private rows instead of a shared page (the
//! `share ≡ copy` gate).

use crate::engine::Engine;
use crate::paged::KV_BLK;
use crate::shared_kv::{assert_dense as kv_assert_dense, assert_mounted_dense, CtxId, Mount, SharedKv};

pub use crate::shared_kv::Aperture;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Publish {
    /// refcounted page sharing: one table entry per (page, reader), no copy
    Share,
    /// copy the rows into private pages (the `share ≡ copy` gate)
    Copy,
}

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

/// One agent in bus order: its stream, the whole-page cache length, and the tokens those rows were
/// computed from (the context's identity; a reader keys its cache on them).
#[derive(Clone, Copy, Debug)]
pub struct Source<'a> {
    pub stream: usize,
    pub n_past: usize,
    pub tokens: &'a [u32],
}

impl<'a> Source<'a> {
    pub fn new(stream: usize, n_past: usize, tokens: &'a [u32]) -> Source<'a> {
        Source { stream, n_past, tokens }
    }
}

/// An attached bus. Dropping it without [`Mounted::release`] leaks pins (the test harness asserts
/// the live-page count, which is the point).
pub struct Mounted {
    pub reader: usize,
    /// bus length in whole pages and in tokens
    pub pages: usize,
    pub len: usize,
    pub aperture: Aperture,
    pub kv: SharedKv,
    pub ids: Vec<CtxId>,
    pub mounts: Vec<Mount>,
}

impl Mounted {
    pub fn release(mut self, eng: &Engine) {
        for m in &self.mounts { self.kv.detach(eng, m); }
        for &id in &self.ids { let _ = self.kv.release(eng, id); }
        self.mounts.clear();
        self.ids.clear();
    }
}

/// Publish `agents` (in bus order, with `gain` copies each) into `reader` at logical pages starting
/// at 0. Every cache must be a whole number of pages and dense.
pub fn publish(eng: &Engine, agents: &[Source], reader: usize, gain: usize, aperture: Aperture, mode: Publish) -> Mounted {
    publish_layout(eng, agents, reader, gain, aperture, mode, BusLayout::Real)
}

pub fn publish_layout(eng: &Engine, agents: &[Source], reader: usize, gain: usize, aperture: Aperture,
                      mode: Publish, layout: BusLayout) -> Mounted {
    assert!(gain >= 1, "bus gain must be >= 1");
    let publish = match layout {
        BusLayout::Real | BusLayout::Shuffle => match mode { Publish::Share => crate::shared_kv::Publish::Share, Publish::Copy => crate::shared_kv::Publish::Copy },
        BusLayout::Zero => crate::shared_kv::Publish::Zero,
        BusLayout::Header => crate::shared_kv::Publish::Header,
    };
    let mut kv = SharedKv::new();
    let mut ids = Vec::with_capacity(agents.len());
    let mut mounts = Vec::with_capacity(agents.len());
    let mut page = 0usize;
    for (i, a) in agents.iter().enumerate() {
        assert_eq!(a.n_past % KV_BLK, 0, "agent cache of {} tokens is not page aligned", a.n_past);
        assert_eq!(a.tokens.len(), a.n_past, "agent {i} published {} tokens for a {}-token cache", a.tokens.len(), a.n_past);
        // only the mount that ends at the reader's frontier can install a seam
        let seam = aperture == Aperture::Near && i + 1 == agents.len();
        let id = kv.publish(eng, a.stream, a.tokens, 0, a.n_past, &format!("agent-{i}"), "", 0, publish, seam)
            .unwrap_or_else(|e| panic!("swarm bus publish: {e}"));
        ids.push(id);
        let np = a.n_past / KV_BLK;
        // Only the last copy's window is ever read, and each entry's window covers its own tail.
        let order: Option<Vec<usize>> = match layout {
            BusLayout::Shuffle => Some((0..np).rev().collect()),
            _ => None,
        };
        let m = kv.attach_ordered(eng, reader, id, page * KV_BLK, gain, aperture, order.as_deref())
            .unwrap_or_else(|e| panic!("swarm bus attach: {e}"));
        page += m.pages;
        mounts.push(m);
    }
    Mounted { reader, pages: page, len: page * KV_BLK, aperture, kv, ids, mounts }
}

/// Admission check, before the reader's first forward: every page of the bus range is mapped in the
/// reader's table (a published span is mapped), and (near) the sliding-window tail the first query
/// reads too.
pub fn assert_bus_dense(eng: &Engine, reader: usize, pages: usize, aperture: Aperture) -> Result<(), String> {
    let pg = eng.paged.borrow();
    let p = pg.as_ref().ok_or("swarm bus without paged KV")?;
    for page in 0..pages {
        let idx = p.seqs[reader].full.index_of(page);
        if p.seqs[reader].full.page_of[idx] != page as i64 {
            return Err(format!("bus page {page} of reader {reader} is not mapped"));
        }
    }
    if aperture == Aperture::Near {
        let start = pages.saturating_sub(crate::paged::SWA_PAGES - 1);
        for page in start..pages {
            let idx = p.seqs[reader].swa.index_of(page);
            if p.seqs[reader].swa.page_of[idx] != page as i64 {
                return Err(format!("sliding-window page {page} of reader {reader} is not mapped"));
            }
        }
    }
    Ok(())
}

/// Post-forward invariant walk: every logical page in `[0, pos]` the attention actually reads is
/// mapped. Full attention reads `[0, pos]`; the sliding window reads
/// `[max(pos+1-EXT, min_kpos) / 32, pos / 32]`.
pub fn assert_dense(eng: &Engine, seq: usize, pos: usize, min_kpos: usize) -> Result<(), String> {
    kv_assert_dense(eng, seq, pos, min_kpos).map_err(|e| e.to_string())
}

/// Assert every page a mount mapped is still live (post-attach, pre-forward).
pub fn assert_mount(eng: &Engine, m: &Mount) -> Result<(), String> {
    assert_mounted_dense(eng, m).map_err(|e| e.to_string())
}
