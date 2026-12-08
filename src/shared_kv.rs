//! Shared K/V contexts: the page-addressed span store's mount/lease API. A context is a published
//! page range plus a repair seam; mounting it is a page-table edit with a refcount, and identity is
//! the pages (a shared page is immutable while `refs > 1`). The store itself is [`crate::serve::ChunkCache`];
//! `SharedKv` is the same store under the name the swarm and the `/context` endpoints use.

use crate::engine::Engine;
use crate::engine::EXT;
use crate::paged::{KV_BLK, INVALID};

pub use crate::serve::ChunkCache as SharedKv;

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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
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
    Unmapped { stream: usize, page: usize },
    OutOfRange { what: &'static str, value: usize, max: usize },
    /// A control span has no seam and no rows a mid-range mount could replay.
    MidRangeControl(CtxId),
    NoPagedKv,
    Io(String),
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
            KvError::Unmapped { stream, page } => write!(f, "stream {stream} has no page at {page}"),
            KvError::OutOfRange { what, value, max } => write!(f, "{what} {value} exceeds {max}"),
            KvError::MidRangeControl(id) => write!(f, "control context {id} cannot be mounted mid-range: it has no seam and no rows to replay"),
            KvError::NoPagedKv => write!(f, "sharing requires paged K/V"),
            KvError::Io(msg) => write!(f, "disk tier I/O error: {msg}"),
        }
    }
}

impl std::error::Error for KvError {}

/// One published context: the tokens, the pages their K/V lives in, and the continuation seam.

pub struct Mount {
    pub id: CtxId,
    pub reader: usize,
    pub at: usize,
    /// token length including `gain` copies
    pub len: usize,
    /// full-attention pages mapped, including `gain` copies
    pub pages: usize,
    pub aperture: Aperture,
    /// the range reaches the span's tail: its seam and `first_logits` apply at the reader's frontier
    pub tail: bool,
    /// whether the conv seam was installed at the reader's frontier
    pub seam: bool,
    /// tokens re-run through the prefill after the mount to rebuild the sliding window and conv
    /// seam a range that stops short of the span's tail has none of (at most `EXT`)
    pub replay: usize,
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

/// Public view of one context (the discovery surface: `GET /context`, `GET /kv/{id}`).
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
    pub tier: crate::kv_native::Tier,
    /// Resident footprint on the span's current tier (VRAM, Host RAM, or `.ikv` bytes on disk).
    pub bytes: usize,
    /// True when the span carries a trailing SWA + conv continuation seam.
    pub has_seam: bool,
    /// True when the span carries cached next-token logits (may end a placement without a write step).
    pub has_first_logits: bool,
}

pub fn assert_mounted_dense(eng: &Engine, m: &Mount) -> Result<(), KvError> {
    let pg = eng.paged.borrow();
    let p = pg.as_ref().ok_or(KvError::NoPagedKv)?;
    for &(kind, page, _) in &m.refs {
        let tab = if kind == 0 { &p.seqs[m.reader].swa } else { &p.seqs[m.reader].full };
        let idx = tab.index_of(page);
        if tab.page_of[idx] != page as i64 || tab.entries[idx] == INVALID {
            return Err(KvError::Unmapped { stream: m.reader, page });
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
            return Err(KvError::Unmapped { stream: seq, page });
        }
    }
    let first_pos = (pos + 1).saturating_sub(EXT).max(min_kpos);
    for page in first_pos / KV_BLK..=last {
        let idx = p.seqs[seq].swa.index_of(page);
        if p.seqs[seq].swa.page_of[idx] != page as i64 {
            return Err(KvError::Unmapped { stream: seq, page });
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
    let (probe_on, probe_last_only) = eng.probe.borrow().as_ref()
        .map(|p| (p.enabled, p.last_only)).unwrap_or((false, false));
    let mut at = 0usize;
    let mut last = None;
    while at < toks.len() {
        let t = (toks.len() - at).min(eng.chunk);
        let is_last = at + t == toks.len();
        let flush_chunk = probe_on && (!probe_last_only || is_last);
        if probe_on && probe_last_only {
            eng.probe.borrow_mut().as_mut().unwrap().enabled = is_last;
        }
        let cb = eng.gpu.cmd();
        eng.encode_prefill_ex(seq, &cb, p0 + at, t, is_last, true, opts);
        cb.commit();
        if flush_chunk {
            cb.waitUntilCompleted();
            let ids = if probe_last_only { &toks[toks.len() - 1..] } else { &toks[at..at + t] };
            eng.probe.borrow_mut().as_mut().unwrap().finish_step(ids);
        } else {
            last = Some(cb);
        }
        at += t;
    }
    if probe_on && probe_last_only {
        eng.probe.borrow_mut().as_mut().unwrap().enabled = true;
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

