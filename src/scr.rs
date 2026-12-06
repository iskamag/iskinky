//! SCR (Suffix Cache Reuse) & arbitrary NoPE chunk relocation (docs/parallelism.md, docs/paged-kv.md).
//!
//! Because Inkling 2 Mini's 8 global full-attention slots are NoPE (`rope.dimension_count == 0`),
//! stored K/V rows carry no positional encoding:
//! - Any cached full-attention 32-token page whose logical offset modulo 32 is unchanged can be
//!   mapped to ANY new logical page in ANY order via a **zero-copy page-table edit** (`new_pid == old_pid`).
//! - Any cached full-attention span whose shift is not a multiple of 32 (length-changing mid-context
//!   insert/delete or unaligned chunk move) is relocated via raw byte row copies (`k_page_reloc_rows`,
//!   supporting both fp16 and `--kv8` without re-quantisation) — still zero re-prefill of the suffix.
//! - Relative bias and attention tau are recomputed from logical positions at attention time.
//! - Only the 40 sliding-window slots (`EXT = 1024`) and the 3-tap conv seam (`3.66 MiB`) depend on
//!   local order, and are repaired via `W = 3` (conv-exact seam) / configurable repair window `W` and
//!   bounded SWA replay (or intact SWA tail preservation when edits precede the final 1024 tokens).

use std::collections::{HashMap, HashSet};

use crate::engine::{Engine, PrefillOpts, EXT, HD, NKV};
use crate::paged::{INVALID, KV_BLK};

/// Default cap on relocated spans (Context Language Models, arXiv:2609.37725 §4.3).
pub const DEFAULT_MAX_SPANS: usize = 6;
/// Default repair window: `W = 3` makes the 4-tap short convolution seam exact.
pub const DEFAULT_REPAIR_W: usize = 3;
/// Default minimum reusable span length (one 32-token page).
pub const DEFAULT_MIN_SPAN_LEN: usize = KV_BLK;

#[derive(Clone, Copy, Debug)]
pub struct ScrConfig {
    /// Maximum number of relocated spans to retain (default `K = 6`).
    pub max_spans: usize,
    /// Repair window `W` tokens recomputed at the start of any discontinuous/post-edit reused span
    /// (`W = 3` makes the 3-tap conv seam exact; `W = 16/32/64` is a quality heuristic for attention drift).
    pub repair_w: usize,
    /// Minimum matching token span length to consider for reuse (default 32).
    pub min_span_len: usize,
    /// Bounded SWA replay window (tokens) when SWA cannot be preserved intact (default `EXT = 1024`).
    pub swa_replay: usize,
    /// When the tail `[new_len - EXT .. new_len)` is an intact suffix from `old_toks`, preserve/relocate
    /// its SWA pages and replay only the tail seam instead of replaying all `EXT` SWA tokens.
    pub preserve_intact_swa: bool,
}

impl Default for ScrConfig {
    fn default() -> ScrConfig {
        ScrConfig {
            max_spans: DEFAULT_MAX_SPANS,
            repair_w: DEFAULT_REPAIR_W,
            min_span_len: DEFAULT_MIN_SPAN_LEN,
            swa_replay: EXT,
            preserve_intact_swa: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Span {
    /// Reuse cached full-attention K/V from `old_toks[old_start .. old_start + len]` at
    /// `new_toks[new_start .. new_start + len]`.
    Reuse { old_start: usize, new_start: usize, len: usize },
    /// Compute fresh K/V via prefill for `new_toks[new_start .. new_start + len]`.
    Compute { new_start: usize, len: usize },
}

impl Span {
    pub fn new_start(&self) -> usize {
        match *self {
            Span::Reuse { new_start, .. } | Span::Compute { new_start, .. } => new_start,
        }
    }
    pub fn len(&self) -> usize {
        match *self {
            Span::Reuse { len, .. } | Span::Compute { len, .. } => len,
        }
    }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    pub fn new_end(&self) -> usize { self.new_start() + self.len() }
}

/// Explicit chunk specification for arbitrary NoPE chunk assembly (`plan_assembly`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkSpec {
    /// Reuse `old_toks[old_start .. old_start + len]`.
    Reuse { old_start: usize, len: usize },
    /// Newly inserted tokens of length `len` (must be prefilled).
    New(usize),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScrPlan {
    pub old_len: usize,
    pub new_len: usize,
    pub spans: Vec<Span>,
    pub reused_tokens: usize,
    pub computed_tokens: usize,
    pub relocated_spans: usize,
    pub repair_tokens: usize,
}

/// Complete 32-token page reused via pure page-table remap (0 bytes copied).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZeroCopyPage {
    pub old_page: usize,
    pub new_page: usize,
}

/// Row-level raw K/V relocation (unaligned span or partial page boundary).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowReloc {
    pub old_pos: usize,
    pub new_pos: usize,
    pub len: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FullRelocPlan {
    pub old_n_pages: usize,
    pub new_n_pages: usize,
    pub zero_copy_pages: Vec<ZeroCopyPage>,
    pub row_copies: Vec<RowReloc>,
    pub zero_copy_tokens: usize,
    pub row_copied_tokens: usize,
}

#[derive(Clone, Debug)]
pub struct ScrStats {
    pub plan: ScrPlan,
    pub reloc: FullRelocPlan,
    /// Total tokens actually passed through prefill kernels (compute + warmup + SWA replay).
    pub prefilled_tokens: usize,
    /// True if intact tail SWA pages were preserved/relocated rather than full SWA replay.
    pub preserved_swa_tail: bool,
    /// True if GPU `k_page_reloc_rows` was used (false if no row copies or host-staged fallback).
    pub used_gpu_row_reloc: bool,
    /// Greedy next token at `new_len - 1`.
    pub first_token: u32,
}

/// Polynomial hash of `anchor` tokens.
fn hash_slice(s: &[u32]) -> u64 {
    let mut h = 0u64;
    for &t in s {
        h = h.wrapping_mul(1_000_003).wrapping_add(t as u64 + 1);
    }
    h
}

/// Plan SCR reuse + arbitrary NoPE chunk relocation from `old_toks` to `new_toks`.
///
/// Finds non-overlapping reusable spans (supporting prefix reuse, same-length replacement,
/// length-changing mid-context edits, and arbitrary chunk permutations), caps relocated spans at
/// `cfg.max_spans`, and trims `cfg.repair_w` tokens at every seam into `Compute`.
pub fn plan_scr(old_toks: &[u32], new_toks: &[u32], cfg: ScrConfig) -> ScrPlan {
    let old_len = old_toks.len();
    let new_len = new_toks.len();
    if new_len == 0 {
        return ScrPlan {
            old_len,
            new_len: 0,
            spans: Vec::new(),
            reused_tokens: 0,
            computed_tokens: 0,
            relocated_spans: 0,
            repair_tokens: 0,
        };
    }
    let min_len = cfg.min_span_len.max(1);
    if old_len < min_len || new_len < min_len || cfg.max_spans == 0 {
        return ScrPlan {
            old_len,
            new_len,
            spans: vec![Span::Compute { new_start: 0, len: new_len }],
            reused_tokens: 0,
            computed_tokens: new_len,
            relocated_spans: 0,
            repair_tokens: 0,
        };
    }

    let anchor = min_len.min(16).max(4).min(old_len).min(new_len);
    let mut pow = 1u64;
    for _ in 1..anchor {
        pow = pow.wrapping_mul(1_000_003);
    }

    // Build rolling-hash index of `old_toks` (cap per bucket to stay O(N) on repetitive prompts).
    let mut index: HashMap<u64, Vec<usize>> = HashMap::with_capacity(old_len);
    if old_len >= anchor {
        let mut h = hash_slice(&old_toks[..anchor]);
        index.entry(h).or_default().push(0);
        for pos in 1..=old_len - anchor {
            let out = (old_toks[pos - 1] as u64 + 1).wrapping_mul(pow);
            h = h.wrapping_sub(out).wrapping_mul(1_000_003).wrapping_add(old_toks[pos + anchor - 1] as u64 + 1);
            let bucket = index.entry(h).or_default();
            if bucket.len() < 16 {
                bucket.push(pos);
            }
        }
    }

    let mut raw_reuses: Vec<(usize, usize, usize)> = Vec::new(); // (old_start, new_start, len)

    // Fast path: longest exact common prefix at (0, 0)
    let mut i = 0usize;
    let mut pref = 0usize;
    while pref < old_len && pref < new_len && old_toks[pref] == new_toks[pref] {
        pref += 1;
    }
    if pref >= min_len {
        raw_reuses.push((0, 0, pref));
        i = pref;
    }

    // Scan remaining `new_toks` with rolling hash to find surviving suffixes & relocated chunks
    if i + anchor <= new_len {
        let mut h = hash_slice(&new_toks[i..i + anchor]);
        let mut h_pos = i;
        while i + anchor <= new_len {
            if h_pos != i {
                if i == h_pos + 1 {
                    let out = (new_toks[h_pos] as u64 + 1).wrapping_mul(pow);
                    h = h.wrapping_sub(out).wrapping_mul(1_000_003).wrapping_add(new_toks[i + anchor - 1] as u64 + 1);
                } else {
                    h = hash_slice(&new_toks[i..i + anchor]);
                }
                h_pos = i;
            }
            let mut best: Option<(usize, usize)> = None; // (old_start, len)
            if let Some(cands) = index.get(&h) {
                for &op in cands {
                    if old_toks[op..op + anchor] != new_toks[i..i + anchor] {
                        continue;
                    }
                    let mut l = anchor;
                    let max_l = (old_len - op).min(new_len - i);
                    while l < max_l && old_toks[op + l] == new_toks[i + l] {
                        l += 1;
                    }
                    if l < min_len {
                        continue;
                    }
                    let better = match best {
                        None => true,
                        Some((bo, bl)) => {
                            if l != bl {
                                l > bl
                            } else {
                                // Prefer page-aligned relocation (zero-copy!), then smaller displacement
                                let a_new = op % KV_BLK == i % KV_BLK;
                                let a_old = bo % KV_BLK == i % KV_BLK;
                                if a_new != a_old {
                                    a_new
                                } else {
                                    op.abs_diff(i) < bo.abs_diff(i)
                                }
                            }
                        }
                    };
                    if better {
                        best = Some((op, l));
                    }
                }
            }
            if let Some((op, l)) = best {
                raw_reuses.push((op, i, l));
                i += l;
            } else {
                i += 1;
            }
        }
    }

    finalize_plan(old_len, new_len, raw_reuses, cfg)
}

/// Build an `ScrPlan` from explicit arbitrary `ChunkSpec`s (e.g. reordered documents / RAG blocks).
pub fn plan_assembly(old_len: usize, chunks: &[ChunkSpec], cfg: ScrConfig) -> ScrPlan {
    let mut new_pos = 0usize;
    let mut raw_reuses = Vec::new();
    for &c in chunks {
        match c {
            ChunkSpec::Reuse { old_start, len } => {
                assert!(old_start + len <= old_len, "ChunkSpec::Reuse out of old_len bounds");
                if len > 0 {
                    raw_reuses.push((old_start, new_pos, len));
                }
                new_pos += len;
            }
            ChunkSpec::New(len) => {
                new_pos += len;
            }
        }
    }
    finalize_plan(old_len, new_pos, raw_reuses, cfg)
}

fn finalize_plan(
    old_len: usize,
    new_len: usize,
    mut raw_reuses: Vec<(usize, usize, usize)>,
    cfg: ScrConfig,
) -> ScrPlan {
    // Coalesce directly adjacent contiguous reuse spans first
    raw_reuses.sort_by_key(|&(_, ns, _)| ns);
    let mut merged: Vec<(usize, usize, usize)> = Vec::with_capacity(raw_reuses.len());
    for (os, ns, len) in raw_reuses {
        if len == 0 {
            continue;
        }
        if let Some(last) = merged.last_mut() {
            if last.0 + last.2 == os && last.1 + last.2 == ns {
                last.2 += len;
                continue;
            }
        }
        merged.push((os, ns, len));
    }

    // Cap relocated spans at `cfg.max_spans` (keep the longest spans)
    if merged.len() > cfg.max_spans {
        let mut by_len: Vec<(usize, usize, usize)> = merged;
        by_len.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.1.cmp(&b.1)));
        by_len.truncate(cfg.max_spans);
        by_len.sort_by_key(|&(_, ns, _)| ns);
        merged = by_len;
    }

    // Apply repair window `W` at every discontinuity / post-edit seam
    let mut kept: Vec<(usize, usize, usize)> = Vec::with_capacity(merged.len());
    let mut repair_tokens = 0usize;
    for (mut os, mut ns, mut len) in merged {
        let is_exact_prefix = ns == 0 && os == 0;
        let is_contiguous = kept.last().is_some_and(|&(po, pn, pl)| po + pl == os && pn + pl == ns);
        if !is_exact_prefix && !is_contiguous && cfg.repair_w > 0 {
            let w = cfg.repair_w.min(len);
            os += w;
            ns += w;
            len -= w;
            repair_tokens += w;
        }
        if len > 0 {
            kept.push((os, ns, len));
        }
    }

    // Partition [0..new_len) into alternating Compute and Reuse spans
    let mut spans = Vec::new();
    let mut cur = 0usize;
    let mut reused_tokens = 0usize;
    let mut computed_tokens = 0usize;
    let mut relocated_spans = 0usize;
    for (os, ns, len) in kept {
        if ns > cur {
            spans.push(Span::Compute { new_start: cur, len: ns - cur });
            computed_tokens += ns - cur;
        }
        spans.push(Span::Reuse { old_start: os, new_start: ns, len });
        reused_tokens += len;
        relocated_spans += 1;
        cur = ns + len;
    }
    if cur < new_len {
        spans.push(Span::Compute { new_start: cur, len: new_len - cur });
        computed_tokens += new_len - cur;
    }
    debug_assert_eq!(reused_tokens + computed_tokens, new_len);

    ScrPlan {
        old_len,
        new_len,
        spans,
        reused_tokens,
        computed_tokens,
        relocated_spans,
        repair_tokens,
    }
}

/// Plan page-level zero-copy remaps vs raw row relocations for the 8 NoPE full-attention slots.
///
/// Any complete aligned 32-token page inside a `Reuse` span with `old_start % 32 == new_start % 32`
/// is mapped via `ZeroCopyPage` (0 bytes copied). Partial boundary rows and unaligned shifts use
/// `RowReloc` (raw byte copy via `k_page_reloc_rows`, fp16 or kv8).
pub fn plan_full_reloc(plan: &ScrPlan) -> FullRelocPlan {
    let old_n_pages = plan.old_len.div_ceil(KV_BLK);
    let new_n_pages = plan.new_len.div_ceil(KV_BLK);
    let mut zero_copy_pages = Vec::new();
    let mut row_copies = Vec::new();
    let mut zero_copy_tokens = 0usize;
    let mut row_copied_tokens = 0usize;

    for &sp in &plan.spans {
        let Span::Reuse { old_start, new_start, len } = sp else { continue };
        if len == 0 {
            continue;
        }
        if old_start % KV_BLK == new_start % KV_BLK {
            let mut o = old_start;
            let mut n = new_start;
            let mut rem = len;
            // Leading partial page
            if n % KV_BLK != 0 {
                let head = (KV_BLK - (n % KV_BLK)).min(rem);
                row_copies.push(RowReloc { old_pos: o, new_pos: n, len: head });
                row_copied_tokens += head;
                o += head;
                n += head;
                rem -= head;
            }
            // Complete aligned 32-token pages -> ZERO COPY!
            while rem >= KV_BLK {
                zero_copy_pages.push(ZeroCopyPage { old_page: o / KV_BLK, new_page: n / KV_BLK });
                zero_copy_tokens += KV_BLK;
                o += KV_BLK;
                n += KV_BLK;
                rem -= KV_BLK;
            }
            // Trailing partial page
            if rem > 0 {
                row_copies.push(RowReloc { old_pos: o, new_pos: n, len: rem });
                row_copied_tokens += rem;
            }
        } else {
            // Unaligned shift: raw row copy (still zero re-prefill!)
            row_copies.push(RowReloc { old_pos: old_start, new_pos: new_start, len });
            row_copied_tokens += len;
        }
    }

    FullRelocPlan {
        old_n_pages,
        new_n_pages,
        zero_copy_pages,
        row_copies,
        zero_copy_tokens,
        row_copied_tokens,
    }
}

/// Apply `FullRelocPlan` in-place to stream `seq`'s full-attention page table & pool.
/// Returns `true` if GPU `k_page_reloc_rows` was used for row copies.
fn execute_full_reloc(eng: &Engine, seq: usize, reloc: &FullRelocPlan, old_n_pos: usize, new_len: usize) -> bool {
    let pb = eng.kind_page_bytes(1);
    let (_, n_full_slots) = eng.paged_slot_counts();
    let new_n_pages = reloc.new_n_pages;

    // Snapshot old full page table
    let (old_entries, pool_cap) = {
        let pg = eng.paged.borrow();
        let p = pg.as_ref().expect("SCR requires paged KV");
        assert!(new_n_pages <= p.seqs[seq].full.len(), "new_len exceeds max_ctx page table");
        (p.seqs[seq].full.entries.clone(), p.full.n_pages)
    };

    // Map new_page -> old_pid for zero-copy pages
    let mut zc_map: HashMap<usize, u32> = HashMap::with_capacity(reloc.zero_copy_pages.len());
    for zc in &reloc.zero_copy_pages {
        let pid = old_entries[zc.old_page];
        assert_ne!(pid, INVALID, "SCR zero-copy references unmapped old_page {}", zc.old_page);
        zc_map.insert(zc.new_page, pid);
    }

    // Old pids needed by row_copies
    let mut rc_old_pids: HashSet<u32> = HashSet::new();
    for rc in &reloc.row_copies {
        let p0 = rc.old_pos / KV_BLK;
        let p1 = (rc.old_pos + rc.len - 1) / KV_BLK;
        for p in p0..=p1 {
            let pid = old_entries[p];
            assert_ne!(pid, INVALID, "SCR row copy references unmapped old_page {p}");
            rc_old_pids.insert(pid);
        }
    }
    let zc_pids: HashSet<u32> = zc_map.values().copied().collect();

    // Release completely unused old pages first to maximize free pids for the GPU fast path
    let mut kept_old_entries = old_entries.clone();
    {
        let mut pg = eng.paged.borrow_mut();
        let p = pg.as_mut().unwrap();
        for (lpg, &pid) in old_entries.iter().enumerate() {
            if pid != INVALID && !zc_pids.contains(&pid) && !rc_old_pids.contains(&pid) {
                if let Some(rel_pid) = p.seqs[seq].full.unset(lpg) {
                    p.full.release(rel_pid);
                }
                kept_old_entries[lpg] = INVALID;
            }
        }
    }

    // Count how many new pages need a freshly allocated destination pid
    let need_fresh = (0..new_n_pages).filter(|pg_idx| !zc_map.contains_key(pg_idx)).count();
    let free_now = eng.paged.borrow().as_ref().unwrap().free_pages(1);

    let mut new_entries = vec![INVALID; old_entries.len()];
    let used_gpu_reloc;

    if free_now >= need_fresh {
        // Fast path: 100% GPU-side zero-copy + k_page_reloc_rows (disjoint src & dst pids)
        {
            let mut pg = eng.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            for np in 0..new_n_pages {
                if let Some(&old_pid) = zc_map.get(&np) {
                    p.full.pages.incref(old_pid);
                    new_entries[np] = old_pid;
                } else {
                    new_entries[np] = p.full.alloc();
                }
            }
        }
        if !reloc.row_copies.is_empty() {
            let dst_tail = Some((seq, 0, (new_len % KV_BLK != 0).then_some(new_len / KV_BLK)));
            eng.gpu_reloc_paged_rows_ex(1, &old_entries, &new_entries, 0, 0, &reloc.row_copies, Some((seq, old_n_pos)), dst_tail);
            used_gpu_reloc = true;
        } else {
            used_gpu_reloc = false;
        }
        // Release the remaining old_entries references (zero-copied pids drop refcount 2->1; row-copied old pids free)
        {
            let mut pg = eng.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            for (lpg, &pid) in kept_old_entries.iter().enumerate() {
                if pid != INVALID {
                    let _ = p.seqs[seq].full.unset(lpg);
                    p.full.release(pid);
                }
            }
            p.seqs[seq].full.clear();
            for np in 0..new_n_pages {
                p.seqs[seq].full.set(np, new_entries[np]);
            }
            p.seqs[seq].last_page[1] = if new_n_pages == 0 { -1 } else { new_n_pages as i64 - 1 };
            p.seqs[seq].n_pos = new_len;
        }
    } else {
        // Tight-pool fallback: stage only the source pages of row_copies on host, release old pids,
        // allocate destination pids, and pack raw fp16/kv8/kv4/kivi rows without OOMing.
        used_gpu_reloc = false;
        let orig_src_tail = (eng.kind_kivi(1) && old_n_pos % KV_BLK != 0)
            .then(|| eng.read_tail_stream_raw(1, seq));
        let mut staged: HashMap<u32, Vec<u8>> = HashMap::with_capacity(rc_old_pids.len());
        {
            let pg = eng.paged.borrow();
            let p = pg.as_ref().unwrap();
            for &pid in &rc_old_pids {
                let mut blk = vec![0u8; n_full_slots * pb];
                for s in 0..n_full_slots {
                    let raw = p.full.buf.read_range::<u8>((s * pool_cap + pid as usize) * pb, pb);
                    blk[s * pb..(s + 1) * pb].copy_from_slice(&raw);
                }
                staged.insert(pid, blk);
            }
        }
        {
            let mut pg = eng.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            // Hold zero-copy pids alive before releasing old_entries
            for (&np, &old_pid) in &zc_map {
                p.full.pages.incref(old_pid);
                new_entries[np] = old_pid;
            }
            for (lpg, &pid) in kept_old_entries.iter().enumerate() {
                if pid != INVALID {
                    let _ = p.seqs[seq].full.unset(lpg);
                    p.full.release(pid);
                }
            }
            for np in 0..new_n_pages {
                if new_entries[np] == INVALID {
                    new_entries[np] = p.full.alloc();
                }
            }
            p.seqs[seq].full.clear();
            for np in 0..new_n_pages {
                p.seqs[seq].full.set(np, new_entries[np]);
            }
            p.seqs[seq].last_page[1] = if new_n_pages == 0 { -1 } else { new_n_pages as i64 - 1 };
            p.seqs[seq].n_pos = new_len;
        }
        // Pack rows per destination page on host and write H2D (supports fp16, --kv8, --kv4, and KIVI)
        let mut dst_pages: HashMap<usize, Vec<u8>> = HashMap::new();
        let mut kivi_dst_tail: Option<Vec<u8>> = None;
        if eng.kind_kivi(1) {
            let fmt = eng.full_fmt;
            let hb = fmt.head_bytes();
            let k_4b = fmt.k_is_4b(false);
            let v_4b = fmt.v_is_4b(false);
            let half_len = [
                if k_4b { crate::kivi::KIVI4_HALF_BYTES } else { crate::kivi::KIVI3_HALF_BYTES },
                if v_4b { crate::kivi::KIVI4_HALF_BYTES } else { crate::kivi::KIVI3_HALF_BYTES },
            ];
            let half_sub = [0usize, crate::kivi::half_sub_off(1, k_4b)];
            let src_tail_pos0 = (old_n_pos % KV_BLK != 0).then_some(old_n_pos & !(KV_BLK - 1));
            let write_tail_pg = (new_len % KV_BLK != 0).then_some(new_len / KV_BLK);
            let mut per_dpg: std::collections::BTreeMap<usize, Vec<(usize, usize)>> = std::collections::BTreeMap::new();
            for rc in &reloc.row_copies {
                for i in 0..rc.len {
                    let sp = rc.old_pos + i;
                    let dp = rc.new_pos + i;
                    per_dpg.entry(dp / KV_BLK).or_default().push((dp % KV_BLK, sp));
                }
            }
            for (dpg, rows) in per_dpg {
                let mut dst_blk = vec![0u8; n_full_slots * pb];
                let is_tail_pg = write_tail_pg == Some(dpg);
                if is_tail_pg && kivi_dst_tail.is_none() {
                    kivi_dst_tail = Some(vec![0u8; n_full_slots * crate::kivi::KIVI_TAIL_SLOT_BYTES]);
                }
                for s in 0..n_full_slots {
                    for which in 0..2usize {
                        let is_4b = if which == 0 { k_4b } else { v_4b };
                        for g in 0..NKV {
                            let mut mat = [[0.0f32; HD]; KV_BLK];
                            let mut written = [false; KV_BLK];
                            let mut first_w: Option<usize> = None;
                            for &(doff, sp) in &rows {
                                if let Some(t0) = src_tail_pos0.filter(|&t0| sp >= t0) {
                                    let st = orig_src_tail.as_ref().unwrap();
                                    let tbase = (s * 2 * NKV + which * NKV + g) * crate::kivi::KIVI_TAIL_HEAD_BYTES;
                                    let srow = sp - t0;
                                    crate::kvrec::row_to_f32(&st[tbase + srow * HD..tbase + (srow + 1) * HD], 1, &mut mat[doff]);
                                } else {
                                    let spid = old_entries[sp / KV_BLK];
                                    let src_blk = &staged[&spid];
                                    let hoff = s * pb + g * hb + half_sub[which];
                                    crate::kivi::unpack_row(&src_blk[hoff..hoff + half_len[which]], is_4b, sp % KV_BLK, &mut mat[doff]);
                                }
                                written[doff] = true;
                                if first_w.is_none() { first_w = Some(doff); }
                            }
                            if let Some(fw) = first_w {
                                let fill = mat[fw];
                                for r in 0..KV_BLK { if !written[r] { mat[r] = fill; } }
                            }
                            let dhoff = s * pb + g * hb + half_sub[which];
                            crate::kivi::pack_half_block(&mat, is_4b, &mut dst_blk[dhoff..dhoff + half_len[which]]);
                            if is_tail_pg {
                                if let Some(ref mut dt) = kivi_dst_tail {
                                    let tbase = (s * 2 * NKV + which * NKV + g) * crate::kivi::KIVI_TAIL_HEAD_BYTES;
                                    for r in 0..KV_BLK {
                                        if written[r] {
                                            crate::kvrec::f32_to_row(&mat[r], 1, &mut dt[tbase + r * HD..tbase + (r + 1) * HD]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                dst_pages.insert(dpg, dst_blk);
            }
        } else if eng.kv4 {
            const KV4_BLK_BYTES: usize = crate::kv4::KV4_BLK_BYTES;
            const KV4_WORDS_B: usize = crate::kv4::KV4_BLK_WORDS_BYTES;
            for rc in &reloc.row_copies {
                for i in 0..rc.len {
                    let sp = rc.old_pos + i;
                    let dp = rc.new_pos + i;
                    let spid = old_entries[sp / KV_BLK];
                    let soff = sp % KV_BLK;
                    let dpg = dp / KV_BLK;
                    let doff = dp % KV_BLK;
                    let src_blk = &staged[&spid];
                    let dst_blk = dst_pages.entry(dpg).or_insert_with(|| vec![0u8; n_full_slots * pb]);
                    for s in 0..n_full_slots {
                        for wg in 0..2 * NKV {
                            let blk0 = s * pb + wg * KV4_BLK_BYTES;
                            let sw = blk0 + soff * (HD / 2);
                            let dw = blk0 + doff * (HD / 2);
                            dst_blk[dw..dw + (HD / 2)].copy_from_slice(&src_blk[sw..sw + (HD / 2)]);
                            let ss = blk0 + KV4_WORDS_B + soff * 4;
                            let ds = blk0 + KV4_WORDS_B + doff * 4;
                            dst_blk[ds..ds + 4].copy_from_slice(&src_blk[ss..ss + 4]);
                        }
                    }
                }
            }
        } else {
            let row_bytes = HD * eng.kvb;
            for rc in &reloc.row_copies {
                for i in 0..rc.len {
                    let sp = rc.old_pos + i;
                    let dp = rc.new_pos + i;
                    let spid = old_entries[sp / KV_BLK];
                    let soff = sp % KV_BLK;
                    let dpg = dp / KV_BLK;
                    let doff = dp % KV_BLK;
                    let src_blk = &staged[&spid];
                    let dst_blk = dst_pages.entry(dpg).or_insert_with(|| vec![0u8; n_full_slots * pb]);
                    for s in 0..n_full_slots {
                        for wg in 0..2 * NKV {
                            let s_off = s * pb + (wg * KV_BLK + soff) * row_bytes;
                            let d_off = s * pb + (wg * KV_BLK + doff) * row_bytes;
                            dst_blk[d_off..d_off + row_bytes].copy_from_slice(&src_blk[s_off..s_off + row_bytes]);
                        }
                    }
                }
            }
        }
        {
            let pg = eng.paged.borrow();
            let p = pg.as_ref().unwrap();
            for (dpg, blk) in dst_pages {
                let dpid = new_entries[dpg];
                for s in 0..n_full_slots {
                    p.full.buf.write_range((s * pool_cap + dpid as usize) * pb, &blk[s * pb..(s + 1) * pb]);
                }
            }
        }
        if let Some(dt) = kivi_dst_tail {
            eng.write_tail_stream_raw(1, seq, &dt);
        }
    }

    // If the very last logical page is shared (refs > 1, e.g. duplicate chunk at end), COW it now so
    // subsequent decode writes into `new_len` cannot corrupt another logical page!
    if new_len > 0 && new_len % KV_BLK != 0 {
        let last_pg = (new_len - 1) / KV_BLK;
        let cow = eng.paged.borrow_mut().as_mut().unwrap().cow(seq, 1, last_pg);
        if let Some((src, dst)) = cow {
            eng.gpu_page_copy(1, src, dst);
        }
    }

    eng.sync_paged_tables(seq);
    used_gpu_reloc
}

/// Apply an `ScrPlan` on stream `seq`, relocating full-attention pages (zero-copy for aligned pages,
/// raw row copy for unaligned shifts), computing edited/repaired spans, and rebuilding or preserving
/// the bounded SWA window and 3-tap conv seam.
pub fn apply_scr_plan(
    eng: &Engine,
    seq: usize,
    old_toks: &[u32],
    new_toks: &[u32],
    plan: ScrPlan,
    cfg: ScrConfig,
) -> ScrStats {
    assert!(eng.paged_decode(), "SCR requires INK_PAGED_KV=1");
    assert_eq!(eng.rope_dim(), 0, "SCR NoPE relocation requires rope.dimension_count == 0");
    assert!(seq < eng.streams, "stream {seq} of {}", eng.streams);
    assert_eq!(plan.old_len, old_toks.len());
    assert_eq!(plan.new_len, new_toks.len());
    assert!(!new_toks.is_empty() && new_toks.len() < eng.max_ctx, "new_toks length out of context bounds");

    eng.gpu.sync();
    // Invalidate DSpark draft cache for `seq` so same-length edits / image swaps never reuse stale taps.
    eng.dspark_reset(Some(seq));
    // Leave streaming disk tier if active so every full-attention page is in the pool for relocation/prefill
    eng.tier_leave(old_toks.len());

    let new_len = new_toks.len();
    let reloc = plan_full_reloc(&plan);

    // Check if the final `EXT` tokens of `new_toks` are an intact suffix of `old_toks` whose SWA pages
    // are currently live in `paged.swa` (allows preserving SWA pages without replaying all 1024 tokens!).
    let intact_swa_tail: Option<(usize, usize)> = if cfg.preserve_intact_swa && new_len > EXT {
        match plan.spans.last() {
            Some(&Span::Reuse { old_start, new_start, len })
                if old_start + len == old_toks.len()
                    && new_start + len == new_len
                    && len >= EXT
                    && old_start % KV_BLK == new_start % KV_BLK =>
            {
                // Verify old SWA pages for [old_len - EXT .. old_len) are actually mapped right now
                let old_lo = (old_toks.len() - EXT) / KV_BLK;
                let old_hi = (old_toks.len() - 1) / KV_BLK;
                let pg = eng.paged.borrow();
                let p = pg.as_ref().unwrap();
                let all_mapped = (old_lo..=old_hi).all(|lpg| {
                    let idx = p.seqs[seq].swa.index_of(lpg);
                    p.seqs[seq].swa.page_of[idx] == lpg as i64 && p.seqs[seq].swa.entries[idx] != INVALID
                });
                if all_mapped { Some((old_lo, old_hi)) } else { None }
            }
            _ => None,
        }
    } else {
        None
    };

    // Pin intact tail SWA pids if we can preserve them (only if total Compute tokens fit in the spare SWA pages)
    let total_compute_pages: usize = plan
        .spans
        .iter()
        .filter_map(|s| match *s {
            Span::Compute { new_start, len } => {
                let lo = new_start.saturating_sub(3) / KV_BLK;
                let hi = (new_start + len - 1) / KV_BLK;
                Some(hi - lo + 1)
            }
            _ => None,
        })
        .sum();
    let max_compute_span_pages: usize = plan
        .spans
        .iter()
        .filter_map(|s| match *s {
            Span::Compute { new_start, len } => {
                let lo = new_start.saturating_sub(3) / KV_BLK;
                let hi = (new_start + len - 1) / KV_BLK;
                Some(hi - lo + 1)
            }
            _ => None,
        })
        .max()
        .unwrap_or(0);

    let pinned_tail_swa: Option<(Vec<(usize, u32)>, usize)> = if let Some((old_lo, old_hi)) = intact_swa_tail {
        let shift_pages = (new_len as isize - old_toks.len() as isize) / KV_BLK as isize;
        let tail_count = old_hi - old_lo + 1;
        let swa_pool_cap = eng.paged.borrow().as_ref().unwrap().swa.n_pages;
        // Spare SWA pages available while tail is pinned must hold each Compute span's pages
        if tail_count + max_compute_span_pages.min(total_compute_pages) <= swa_pool_cap
            && max_compute_span_pages <= eng.chunk.div_ceil(KV_BLK)
        {
            let mut pg = eng.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            let mut pinned = Vec::with_capacity(tail_count);
            for old_lpg in old_lo..=old_hi {
                let pid = p.seqs[seq].swa.entry(old_lpg);
                p.swa.pages.incref(pid);
                let new_lpg = (old_lpg as isize + shift_pages) as usize;
                pinned.push((new_lpg, pid));
            }
            Some((pinned, new_len - EXT))
        } else {
            None
        }
    } else {
        None
    };

    let saved_swa_tail = (pinned_tail_swa.is_some() && eng.kind_kivi(0) && old_toks.len() % KV_BLK != 0)
        .then(|| eng.read_tail_stream_raw(0, seq));

    // 1. Relocate all reused full-attention pages/rows
    let used_gpu_reloc = execute_full_reloc(eng, seq, &reloc, old_toks.len(), new_len);

    // 2. Write new token IDs to device token buffer
    eng.set_tokens_on(seq, 0, new_toks);

    // Helper to clear SWA table for `seq` cleanly (pinned tail pids stay alive via refcount!)
    let clear_swa = || {
        let mut pg = eng.paged.borrow_mut();
        let p = pg.as_mut().unwrap();
        let pids: Vec<u32> = p.seqs[seq].swa.entries.iter().copied().filter(|&x| x != INVALID).collect();
        for pid in pids {
            p.swa.release(pid);
        }
        p.seqs[seq].swa.clear();
        p.seqs[seq].last_page[0] = -1;
    };

    // Helper to run a contiguous prefill range [start..end) with given `PrefillOpts`
    let mut prefilled_tokens = 0usize;
    let mut run_range = |start: usize, end: usize, opts: PrefillOpts, want_logits: bool| {
        if start >= end {
            return;
        }
        eng.ensure_batch((end - start).min(eng.chunk));
        let mut p0 = start;
        let mut last = None;
        while p0 < end {
            let t = (end - p0).min(eng.chunk);
            let is_last = p0 + t == end;
            let cb = eng.gpu.cmd();
            eng.encode_prefill_ex(seq, &cb, p0, t, want_logits && is_last, want_logits && is_last, opts);
            cb.commit();
            last = Some(cb);
            p0 += t;
            prefilled_tokens += t;
        }
        if let Some(cb) = last {
            cb.waitUntilCompleted();
        }
    };

    // 3. Execute Compute spans (with W_conv = 3 warmup before any mid-context Compute span)
    clear_swa();
    eng.zero_cs_stream(seq);
    let mut swa_valid_from: Option<usize> = None;
    let mut swa_valid_to: usize = 0;
    let mut logits_computed = false;

    let compute_spans: Vec<(usize, usize)> = plan
        .spans
        .iter()
        .filter_map(|s| match *s {
            Span::Compute { new_start, len } if len > 0 => Some((new_start, new_start + len)),
            _ => None,
        })
        .collect();

    let want_r0 = new_len.saturating_sub(cfg.swa_replay.min(EXT).max(1));
    for (idx, &(c0, c1)) in compute_spans.iter().enumerate() {
        let is_final_end = idx + 1 == compute_spans.len() && c1 == new_len;
        let contiguous = swa_valid_from.is_some() && swa_valid_to == c0;
        let needs_tail_swa_prefix = is_final_end && swa_valid_from.is_none_or(|v| v > want_r0) && c0 > want_r0;
        if !contiguous || needs_tail_swa_prefix {
            clear_swa();
            eng.zero_cs_stream(seq);
            // A mid-context Compute span needs the sliding window *before* it, and that window is
            // not in the ring: it has to be rebuilt. `3` only fixes the conv seam; replaying
            // `cfg.swa_replay` tokens (or the whole prefix, when `swa_replay` is huge) is what makes
            // the recomputed rows match a full prefill.
            let warm0 = if is_final_end {
                want_r0.min(c0.saturating_sub(3))
            } else {
                c0.saturating_sub(cfg.swa_replay.min(c0))
            };
            swa_valid_from = Some(warm0);
            if warm0 < c0 {
                // Warm up the 3-tap conv seam (and bounded SWA tail prefix when this Compute span
                // ends at `new_len`) without overwriting exact relocated full-attention K/V!
                run_range(
                    warm0,
                    c0,
                    PrefillOpts { skip_full_kv_write: true, skip_swa_kv_write: false, swa_min_kpos: warm0 },
                    false,
                );
            }
        }
        let min_kpos = swa_valid_from.unwrap_or(c0);
        // For KIVI full slots, preserve untouched leading/trailing rows when a mid-context Compute span
        // starts or ends inside an existing page, and preserve the final partial page tail across mid edits.
        let kivi_full = eng.kind_kivi(1);
        let mut saved_full_tail = (kivi_full && c1 < new_len && new_len % KV_BLK != 0)
            .then(|| eng.read_tail_stream_raw(1, seq));
        let kivi_hi_saved: Option<(usize, usize, Vec<u8>)> = if kivi_full && c1 < new_len && c1 % KV_BLK != 0 {
            let pg_hi = (c1 - 1) / KV_BLK;
            let hi_end = ((pg_hi + 1) * KV_BLK).min(new_len) - pg_hi * KV_BLK;
            if pg_hi < new_len / KV_BLK {
                let pid = eng.paged.borrow().as_ref().unwrap().seqs[seq].full.entry(pg_hi);
                Some((pg_hi, hi_end, eng.read_page_all_slots_raw(1, pid)))
            } else {
                Some((pg_hi, hi_end, Vec::new()))
            }
        } else {
            None
        };
        if kivi_full && c0 % KV_BLK != 0 {
            let pg_lo = c0 / KV_BLK;
            if pg_lo < new_len / KV_BLK {
                let pid = eng.paged.borrow().as_ref().unwrap().seqs[seq].full.entry(pg_lo);
                let raw = eng.read_page_all_slots_raw(1, pid);
                let (_, n_full_slots) = eng.paged_slot_counts();
                let fmt = eng.full_fmt;
                let pb = fmt.page_bytes();
                let hb = fmt.head_bytes();
                let k_4b = fmt.k_is_4b(false);
                let v_4b = fmt.v_is_4b(false);
                let half_len = [
                    if k_4b { crate::kivi::KIVI4_HALF_BYTES } else { crate::kivi::KIVI3_HALF_BYTES },
                    if v_4b { crate::kivi::KIVI4_HALF_BYTES } else { crate::kivi::KIVI3_HALF_BYTES },
                ];
                let half_sub = [0usize, crate::kivi::half_sub_off(1, k_4b)];
                let mut tbuf = vec![0u8; n_full_slots * crate::kivi::KIVI_TAIL_SLOT_BYTES];
                let mut frow = [0.0f32; HD];
                for s in 0..n_full_slots {
                    for which in 0..2usize {
                        let is_4b = if which == 0 { k_4b } else { v_4b };
                        for g in 0..NKV {
                            let hoff = s * pb + g * hb + half_sub[which];
                            let tbase = (s * 2 * NKV + which * NKV + g) * crate::kivi::KIVI_TAIL_HEAD_BYTES;
                            for r in 0..(c0 % KV_BLK) {
                                crate::kivi::unpack_row(&raw[hoff..hoff + half_len[which]], is_4b, r, &mut frow);
                                crate::kvrec::f32_to_row(&frow, 1, &mut tbuf[tbase + r * HD..tbase + (r + 1) * HD]);
                            }
                        }
                    }
                }
                eng.write_tail_stream_raw(1, seq, &tbuf);
            }
        }
        run_range(
            c0,
            c1,
            PrefillOpts { skip_full_kv_write: false, skip_swa_kv_write: false, swa_min_kpos: min_kpos },
            is_final_end,
        );
        if let Some((pg_hi, hi_end, old_page_raw)) = kivi_hi_saved {
            let new_tail = eng.read_tail_stream_raw(1, seq);
            let (_, n_full_slots) = eng.paged_slot_counts();
            let fmt = eng.full_fmt;
            let pb = fmt.page_bytes();
            let hb = fmt.head_bytes();
            let k_4b = fmt.k_is_4b(false);
            let v_4b = fmt.v_is_4b(false);
            let half_len = [
                if k_4b { crate::kivi::KIVI4_HALF_BYTES } else { crate::kivi::KIVI3_HALF_BYTES },
                if v_4b { crate::kivi::KIVI4_HALF_BYTES } else { crate::kivi::KIVI3_HALF_BYTES },
            ];
            let half_sub = [0usize, crate::kivi::half_sub_off(1, k_4b)];
            let split_r = c1 % KV_BLK;
            if pg_hi < new_len / KV_BLK {
                let mut merged = vec![0u8; n_full_slots * pb];
                let mut mat = [[0.0f32; HD]; KV_BLK];
                for s in 0..n_full_slots {
                    for which in 0..2usize {
                        let is_4b = if which == 0 { k_4b } else { v_4b };
                        for g in 0..NKV {
                            let tbase = (s * 2 * NKV + which * NKV + g) * crate::kivi::KIVI_TAIL_HEAD_BYTES;
                            let hoff = s * pb + g * hb + half_sub[which];
                            for r in 0..split_r {
                                crate::kvrec::row_to_f32(&new_tail[tbase + r * HD..tbase + (r + 1) * HD], 1, &mut mat[r]);
                            }
                            for r in split_r..KV_BLK {
                                crate::kivi::unpack_row(&old_page_raw[hoff..hoff + half_len[which]], is_4b, r, &mut mat[r]);
                            }
                            crate::kivi::pack_half_block(&mat, is_4b, &mut merged[hoff..hoff + half_len[which]]);
                        }
                    }
                }
                let pid = eng.paged.borrow().as_ref().unwrap().seqs[seq].full.entry(pg_hi);
                eng.write_page_all_slots_raw(1, pid, &merged);
            } else if let Some(ref mut st) = saved_full_tail {
                for s in 0..n_full_slots {
                    for wg in 0..(2 * NKV) {
                        let tbase = (s * 2 * NKV + wg) * crate::kivi::KIVI_TAIL_HEAD_BYTES;
                        let nbytes = split_r.min(hi_end) * HD;
                        st[tbase..tbase + nbytes].copy_from_slice(&new_tail[tbase..tbase + nbytes]);
                    }
                }
            }
        }
        if let Some(st) = saved_full_tail {
            eng.write_tail_stream_raw(1, seq, &st);
        }
        swa_valid_to = c1;
        if is_final_end {
            logits_computed = true;
        }
    }

    // 4. Tail SWA window + final logits at `new_len - 1`
    let preserved_swa_tail;
    if !logits_computed {
        if let Some((pinned, tail_kpos0)) = pinned_tail_swa {
            // Restore the preserved intact SWA tail pages into `seqs[seq].swa` and run a short
            // seam pass (`skip_full_kv_write = true`, `skip_swa_kv_write = true`) so intact SWA
            // K/V rows are never overwritten by cold-conv values while all conv taps (K/V, post-attn,
            // post-FFN) warm cleanly and logits attend to the edited full-attention history + intact SWA!
            clear_swa();
            {
                let mut pg = eng.paged.borrow_mut();
                let p = pg.as_mut().unwrap();
                let mut max_pg = -1i64;
                for (lpg, pid) in pinned {
                    p.seqs[seq].swa.set(lpg, pid);
                    max_pg = max_pg.max(lpg as i64);
                }
                p.seqs[seq].last_page[0] = max_pg;
            }
            eng.sync_paged_tables(seq);
            if let Some(st) = saved_swa_tail {
                eng.write_tail_stream_raw(0, seq, &st);
            }
            eng.zero_cs_stream(seq);
            let seam_start = new_len.saturating_sub(cfg.repair_w.max(3) + 3).max(tail_kpos0);
            run_range(
                seam_start,
                new_len,
                PrefillOpts { skip_full_kv_write: true, skip_swa_kv_write: true, swa_min_kpos: tail_kpos0 },
                true,
            );
            preserved_swa_tail = true;
        } else {
            // Bounded SWA replay over the tail `[want_r0 .. new_len)` with `skip_full_kv_write = true`
            // so relocated full-attention K/V rows are NEVER overwritten.
            let want_r0 = new_len.saturating_sub(cfg.swa_replay.min(EXT).max(1));
            if swa_valid_from.is_some_and(|v| v <= want_r0) && swa_valid_to >= want_r0 && swa_valid_to < new_len {
                // Continue directly from where the last Compute span ended — zero duplicate work!
                let min_kpos = swa_valid_from.unwrap();
                run_range(
                    swa_valid_to,
                    new_len,
                    PrefillOpts { skip_full_kv_write: true, skip_swa_kv_write: false, swa_min_kpos: min_kpos },
                    true,
                );
            } else {
                clear_swa();
                eng.zero_cs_stream(seq);
                run_range(
                    want_r0,
                    new_len,
                    PrefillOpts { skip_full_kv_write: true, skip_swa_kv_write: false, swa_min_kpos: want_r0 },
                    true,
                );
            }
            preserved_swa_tail = false;
        }
    } else {
        // Release pinned tail pids if we ended up computing all the way to `new_len`
        if let Some((pinned, _)) = pinned_tail_swa {
            let mut pg = eng.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            for (_, pid) in pinned {
                p.swa.release(pid);
            }
        }
        preserved_swa_tail = false;
    }

    // Ensure `n_pos` is exact and both decode parity tables are published
    {
        let mut pg = eng.paged.borrow_mut();
        let p = pg.as_mut().unwrap();
        p.seqs[seq].n_pos = new_len;
        p.seqs[seq].last_page[1] = new_len.div_ceil(KV_BLK) as i64 - 1;
    }
    eng.paged_finish_prefill_on(seq);
    let first_token = eng.token_at_on(seq, new_len);

    ScrStats {
        plan,
        reloc,
        prefilled_tokens,
        preserved_swa_tail,
        used_gpu_row_reloc: used_gpu_reloc,
        first_token,
    }
}

/// High-level SCR entry point: diff `old_toks` -> `new_toks` and apply relocation + bounded repair.
pub fn apply_scr(
    eng: &Engine,
    seq: usize,
    old_toks: &[u32],
    new_toks: &[u32],
    cfg: ScrConfig,
) -> ScrStats {
    let plan = plan_scr(old_toks, new_toks, cfg);
    apply_scr_plan(eng, seq, old_toks, new_toks, plan, cfg)
}

/// Multimodal / content-addressed SCR entry point:
/// - Diffs `old_keys` -> `new_keys` (where vision token positions carry content-addressed virtual
///   key tokens from `vision::build_vision_cache_keys`), so identical images relocate cleanly via
///   zero-copy / `k_kv4_reloc_rows` while swapped images of identical dimensions NEVER falsely match.
/// - Installs `new_embd_overrides` on `seq` BEFORE any Compute span or SWA seam replay so
///   `k_embed_override` injects exact vision embeddings at every new/relocated position.
/// - Feeds `new_real_toks` (real vocab IDs `< 0x8000_0000`) to `k_embed`.
pub fn apply_scr_with_keys(
    eng: &Engine,
    seq: usize,
    old_keys: &[u32],
    new_keys: &[u32],
    new_real_toks: &[u32],
    new_embd_overrides: &[(usize, Vec<f32>)],
    cfg: ScrConfig,
) -> ScrStats {
    assert_eq!(new_keys.len(), new_real_toks.len(), "new_keys and new_real_toks length mismatch");
    let plan = plan_scr(old_keys, new_keys, cfg);
    eng.clear_embd_overrides(seq);
    eng.set_embd_overrides(seq, new_embd_overrides);
    apply_scr_plan(eng, seq, old_keys, new_real_toks, plan, cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seq(start: u32, len: usize) -> Vec<u32> {
        (0..len).map(|i| start + i as u32).collect()
    }

    #[test]
    fn same_length_mid_edit_zero_copies_prefix_and_aligned_suffix() {
        let old = seq(100, 1024);
        let mut new = old.clone();
        // Replace tokens [256..320) with fresh distinct tokens
        for i in 256..320 {
            new[i] = 90_000 + i as u32;
        }
        let cfg = ScrConfig::default(); // K=6, W=3, min_span=32
        let plan = plan_scr(&old, &new, cfg);
        assert_eq!(plan.spans.len(), 3);
        assert_eq!(plan.spans[0], Span::Reuse { old_start: 0, new_start: 0, len: 256 });
        assert_eq!(plan.spans[1], Span::Compute { new_start: 256, len: 64 + 3 });
        assert_eq!(plan.spans[2], Span::Reuse { old_start: 323, new_start: 323, len: 701 });
        assert_eq!(plan.repair_tokens, 3);
        assert_eq!(plan.relocated_spans, 2);

        let reloc = plan_full_reloc(&plan);
        // Prefix 0..256 = 8 zero-copy pages; suffix 323..1024 = 29 boundary rows (323..352) + 21 zero-copy pages (352..1024)
        assert_eq!(reloc.zero_copy_pages.len(), 8 + 21);
        assert_eq!(reloc.row_copied_tokens, 29);
        assert_eq!(reloc.zero_copy_tokens + reloc.row_copied_tokens, plan.reused_tokens);
    }

    #[test]
    fn length_changing_insert_and_delete_plan_unaligned_row_reloc() {
        let old = seq(100, 1024);
        // Insert 13 tokens at position 200
        let mut inserted = Vec::new();
        inserted.extend_from_slice(&old[..200]);
        inserted.extend_from_slice(&seq(80_000, 13));
        inserted.extend_from_slice(&old[200..]);
        let plan = plan_scr(&old, &inserted, ScrConfig::default());
        assert_eq!(plan.spans[0], Span::Reuse { old_start: 0, new_start: 0, len: 200 });
        assert_eq!(plan.spans[1], Span::Compute { new_start: 200, len: 13 + 3 });
        assert_eq!(plan.spans[2], Span::Reuse { old_start: 203, new_start: 216, len: 821 });
        let reloc = plan_full_reloc(&plan);
        // Prefix has 6 zero-copy pages (0..192) + 8 boundary rows (192..200); suffix is shifted by +13 -> row_copy
        assert_eq!(reloc.zero_copy_pages.len(), 6);
        assert_eq!(reloc.row_copied_tokens, 8 + 821);

        // Delete 47 tokens at [300..347)
        let mut deleted = Vec::new();
        deleted.extend_from_slice(&old[..300]);
        deleted.extend_from_slice(&old[347..]);
        let dplan = plan_scr(&old, &deleted, ScrConfig::default());
        assert_eq!(dplan.spans[0], Span::Reuse { old_start: 0, new_start: 0, len: 300 });
        assert_eq!(dplan.spans[1], Span::Compute { new_start: 300, len: 3 });
        assert_eq!(dplan.spans[2], Span::Reuse { old_start: 350, new_start: 303, len: 674 });
    }

    #[test]
    fn arbitrary_nope_chunk_reorder_maps_pages_zero_copy() {
        // 3 page-aligned 256-token chunks: [A | B | C] -> [C | B | A] (true 3-way permutation)
        let a = seq(1000, 256);
        let b = seq(2000, 256);
        let c = seq(3000, 256);
        let mut old = Vec::new();
        old.extend_from_slice(&a);
        old.extend_from_slice(&b);
        old.extend_from_slice(&c);
        let mut new = Vec::new();
        new.extend_from_slice(&c);
        new.extend_from_slice(&b);
        new.extend_from_slice(&a);

        // Pure zero-copy with repair_w = 0
        let plan0 = plan_scr(&old, &new, ScrConfig { repair_w: 0, ..Default::default() });
        assert_eq!(plan0.computed_tokens, 0);
        assert_eq!(plan0.reused_tokens, 768);
        assert_eq!(plan0.relocated_spans, 3);
        let reloc0 = plan_full_reloc(&plan0);
        assert_eq!(reloc0.zero_copy_pages.len(), 24);
        assert_eq!(reloc0.row_copied_tokens, 0);
        // C: 16..24 -> 0..8, B: 8..16 -> 8..16, A: 0..8 -> 16..24
        assert_eq!(reloc0.zero_copy_pages[0], ZeroCopyPage { old_page: 16, new_page: 0 });
        assert_eq!(reloc0.zero_copy_pages[8], ZeroCopyPage { old_page: 8, new_page: 8 });
        assert_eq!(reloc0.zero_copy_pages[16], ZeroCopyPage { old_page: 0, new_page: 16 });

        // With W=3 conv-exact repair at each discontinuity
        let plan3 = plan_scr(&old, &new, ScrConfig { repair_w: 3, ..Default::default() });
        assert_eq!(plan3.repair_tokens, 9); // 3 seams x 3 tokens
        assert_eq!(plan3.computed_tokens, 9);
        assert_eq!(plan3.reused_tokens, 759);

        // Also check [C | A | B]: A|B stays coalesced into one 512-token span -> only 2 seams!
        let mut rot = Vec::new();
        rot.extend_from_slice(&c);
        rot.extend_from_slice(&a);
        rot.extend_from_slice(&b);
        let prot = plan_scr(&old, &rot, ScrConfig { repair_w: 3, ..Default::default() });
        assert_eq!(prot.relocated_spans, 2);
        assert_eq!(prot.repair_tokens, 6);
    }

    #[test]
    fn span_cap_k_keeps_longest_spans_and_partitions_cleanly() {
        let old = seq(100, 2000);
        // Construct 10 alternating reused/edited chunks
        let mut new = Vec::new();
        for k in 0..10usize {
            let len = 40 + k * 10;
            new.extend_from_slice(&old[k * 180..k * 180 + len]);
            new.extend_from_slice(&seq(50_000 + (k as u32) * 100, 20));
        }
        let plan = plan_scr(&old, &new, ScrConfig { max_spans: 6, repair_w: 3, min_span_len: 32, ..Default::default() });
        assert!(plan.relocated_spans <= 6);
        assert_eq!(plan.reused_tokens + plan.computed_tokens, new.len());
        // Verify contiguous partition
        let mut cur = 0;
        for s in &plan.spans {
            assert_eq!(s.new_start(), cur);
            assert!(s.len() > 0);
            cur = s.new_end();
        }
        assert_eq!(cur, new.len());
    }

    #[test]
    fn explicit_chunk_assembly_supports_duplicate_and_reordered_chunks() {
        let chunks = [
            ChunkSpec::Reuse { old_start: 128, len: 64 },
            ChunkSpec::New(32),
            ChunkSpec::Reuse { old_start: 128, len: 64 }, // duplicate chunk!
        ];
        let plan = plan_assembly(512, &chunks, ScrConfig { repair_w: 3, ..Default::default() });
        assert_eq!(plan.new_len, 160);
        assert_eq!(plan.relocated_spans, 2);
        assert_eq!(plan.repair_tokens, 6);
    }
}
