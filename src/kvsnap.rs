//! The meta blob of a paged K/V snapshot (`Engine::snapshot` / `restore`).
//!
//! A paged cache has no position-indexed rings to copy: the sliding-window pages are the part a rerun
//! of the decode steps needs, but their *pids* and the page tables that map them are engine state that
//! does not live in the K/V payload. This module serializes that state -- per stream, both tables
//! (pid and logical page per entry), `n_pos`/`last_page`, and each kind's allocator free list -- so
//! `restore` can put the tables back, re-own exactly the pids the snapshot mapped and copy the saved
//! page blocks into them. The page contents themselves stay in the snapshot's `kv` blob as raw
//! records, so fp16 and kv8 need no separate format.
//!
//! Full-attention pages are deliberately not copied: like the dense snapshot, which saves only the
//! sliding-window ring, this restores the *mapping* of the full pages (their rows are below the
//! snapshot's position and cannot change on a rerun), but not their bytes. A restore therefore only
//! works in the process that took the snapshot, with nothing that cleared the pool in between.

use crate::paged::{PageFreelist, PagedKv, INVALID};

const MAGIC: u32 = 0x4b56_534d; // "KVSM"
const VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeqMeta {
    pub n_pos: usize,
    pub last_page: [i64; 2],
    /// per kind (sliding window, full attention): the pid of every table entry, `INVALID` if unmapped
    pub entries: [Vec<u32>; 2],
    /// per kind: the logical page each entry maps (-1 if unmapped); a sliding-window table wraps
    pub page_of: [Vec<i64>; 2],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Meta {
    pub kvb: usize,
    /// pages in each kind's pool, i.e. the size of the allocators this restores
    pub n_swa_pool: usize,
    pub n_full_pool: usize,
    pub freed: u64,
    pub seqs: Vec<SeqMeta>,
    /// free page ids of each kind, in the allocator's first-in-first-out order
    pub free: [Vec<u32>; 2],
}

/// one stream's state, copied out of a live pool
pub fn capture(p: &PagedKv) -> Meta {
    Meta {
        kvb: p.kvb,
        n_swa_pool: p.swa.n_pages,
        n_full_pool: p.full.n_pages,
        freed: p.freed,
        seqs: p.seqs.iter().map(|s| SeqMeta {
            n_pos: s.n_pos,
            last_page: s.last_page,
            entries: [s.swa.entries.clone(), s.full.entries.clone()],
            page_of: [s.swa.page_of.clone(), s.full.page_of.clone()],
        }).collect(),
        free: [p.swa.pages.free_ids().collect(), p.full.pages.free_ids().collect()],
    }
}

impl Meta {
    pub fn encode(&self) -> Vec<u8> {
        let mut w = Writer(Vec::with_capacity(64 + self.seqs.len() * 128));
        w.u32(MAGIC);
        w.u32(VERSION);
        w.u32(self.kvb as u32);
        w.u32(self.seqs.len() as u32);
        w.u32(self.n_swa_pool as u32);
        w.u32(self.n_full_pool as u32);
        w.u64(self.freed);
        for s in &self.seqs {
            w.u64(s.n_pos as u64);
            w.i64(s.last_page[0]);
            w.i64(s.last_page[1]);
            for kind in 0..2 {
                w.u32(s.entries[kind].len() as u32);
                for (&pid, &page) in s.entries[kind].iter().zip(&s.page_of[kind]) { w.u32(pid); w.i64(page); }
            }
        }
        for kind in 0..2 {
            w.u32(self.free[kind].len() as u32);
            for &pid in &self.free[kind] { w.u32(pid); }
        }
        w.0
    }

    pub fn decode(b: &[u8]) -> Meta {
        let mut r = Reader { b, at: 0 };
        assert_eq!(r.u32(), MAGIC, "not a paged K/V snapshot meta blob");
        assert_eq!(r.u32(), VERSION, "paged K/V snapshot meta version");
        let kvb = r.u32() as usize;
        let n_seq = r.u32() as usize;
        let n_swa_pool = r.u32() as usize;
        let n_full_pool = r.u32() as usize;
        let freed = r.u64();
        let mut seqs = Vec::with_capacity(n_seq);
        for _ in 0..n_seq {
            let mut s = SeqMeta { n_pos: r.u64() as usize, last_page: [r.i64(), r.i64()], entries: [Vec::new(), Vec::new()], page_of: [Vec::new(), Vec::new()] };
            for kind in 0..2 {
                let n = r.u32() as usize;
                for _ in 0..n { s.entries[kind].push(r.u32()); s.page_of[kind].push(r.i64()); }
            }
            seqs.push(s);
        }
        let mut free: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
        for kind in 0..2 {
            let n = r.u32() as usize;
            for _ in 0..n { free[kind].push(r.u32()); }
        }
        assert!(r.at == b.len(), "trailing bytes in a paged K/V snapshot meta blob");
        Meta { kvb, n_swa_pool, n_full_pool, freed, seqs, free }
    }

    /// number of page blocks the `kv` blob must hold, in the order `apply` returns their pids
    pub fn page_count(&self) -> usize {
        self.seqs.iter().map(|s| s.entries[0].iter().filter(|&&p| p != INVALID).count()).sum()
    }

    /// put this state back into `p`: rebuild each kind's allocator from the saved tables, restore the
    /// tables, and return the pid of every page block of the `kv` blob (stream-major, then table
    /// index, then slot). The caller copies the block bytes and publishes the tables to the device.
    pub fn apply(&self, p: &mut PagedKv) -> Vec<u32> {
        assert_eq!(self.kvb, p.kvb, "snapshot of a {}-byte cache in a {}-byte one", self.kvb, p.kvb);
        assert_eq!((self.n_swa_pool, self.n_full_pool), (p.swa.n_pages, p.full.n_pages),
                   "snapshot of a pool that no longer exists");
        assert_eq!(self.seqs.len(), p.seqs.len(), "snapshot of {} streams in a {}-stream engine", self.seqs.len(), p.seqs.len());
        let mut used: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
        for (seq, s) in self.seqs.iter().enumerate() {
            for kind in 0..2 {
                let (entries, page_of, len) = if kind == 0 {
                    (&s.entries[0], &s.page_of[0], p.seqs[seq].swa.len())
                } else {
                    (&s.entries[1], &s.page_of[1], p.seqs[seq].full.len())
                };
                assert_eq!((entries.len(), page_of.len()), (len, len), "snapshot table shape");
                for (i, (&pid, &page)) in entries.iter().zip(page_of).enumerate() {
                    assert_eq!(pid == INVALID, page < 0, "snapshot entry {i} disagrees with its logical page");
                    if kind == 1 && pid != INVALID { assert_eq!(page, i as i64, "full-attention entry {i} maps page {page}"); }
                }
                used[kind].extend(entries.iter().cloned().filter(|&pid| pid != INVALID));
            }
        }
        let n = [self.n_swa_pool, self.n_full_pool];
        let mut lists: [Option<PageFreelist>; 2] = [None, None];
        for kind in 0..2 { lists[kind] = Some(freelist(n[kind], &used[kind], &self.free[kind])); }
        // every table, both parities: a restore is not read by anything already in flight
        let mut pids = Vec::with_capacity(self.page_count());
        for (seq, s) in self.seqs.iter().enumerate() {
            p.seqs[seq].n_pos = s.n_pos;
            p.seqs[seq].last_page = s.last_page;
            for kind in 0..2 {
                let t = if kind == 0 { &mut p.seqs[seq].swa } else { &mut p.seqs[seq].full };
                t.entries.copy_from_slice(&s.entries[kind]);
                t.page_of.copy_from_slice(&s.page_of[kind]);
                t.dirty[0].clear();
                t.dirty[1].clear();
                t.mark_all();
            }
            pids.extend(s.entries[0].iter().cloned().filter(|&pid| pid != INVALID));
        }
        p.swa.pages = lists[0].take().unwrap();
        p.full.pages = lists[1].take().unwrap();
        p.freed = self.freed;
        pids
    }
}

impl Default for Meta {
    fn default() -> Meta {
        Meta { kvb: 0, n_swa_pool: 0, n_full_pool: 0, freed: 0, seqs: Vec::new(), free: [Vec::new(), Vec::new()] }
    }
}

/// the allocator the snapshot had: `used` holds one entry per table mapping (a shared page more than
/// once), `free_order` is the exact free list, which must be its complement
fn freelist(n_pages: usize, used: &[u32], free_order: &[u32]) -> PageFreelist {
    let mut refs = vec![0u32; n_pages];
    for &pid in used {
        assert!((pid as usize) < n_pages, "snapshot page id {pid} outside a {n_pages}-page pool");
        refs[pid as usize] += 1;
    }
    PageFreelist::from_parts(n_pages, refs, free_order.to_vec())
}

struct Writer(Vec<u8>);
impl Writer {
    fn u32(&mut self, v: u32) { self.0.extend_from_slice(&v.to_le_bytes()); }
    fn i64(&mut self, v: i64) { self.0.extend_from_slice(&v.to_le_bytes()); }
    fn u64(&mut self, v: u64) { self.0.extend_from_slice(&v.to_le_bytes()); }
}
struct Reader<'a> { b: &'a [u8], at: usize }
impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> [u8; N] {
        let v = self.b.get(self.at..self.at + N).unwrap_or_else(|| panic!("truncated K/V snapshot meta blob"));
        self.at += N;
        v.try_into().unwrap()
    }
    fn u32(&mut self) -> u32 { u32::from_le_bytes(self.take()) }
    fn i64(&mut self) -> i64 { i64::from_le_bytes(self.take()) }
    fn u64(&mut self) -> u64 { u64::from_le_bytes(self.take()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Meta {
        Meta {
            kvb: 1, n_swa_pool: 6, n_full_pool: 5, freed: 17,
            seqs: vec![
                SeqMeta { n_pos: 130, last_page: [4, 4],
                          entries: [vec![3, 4, INVALID, 1, 2, 5], vec![0, 3, 1, 2, 4]],
                          page_of: [vec![2, 3, -1, 0, 1, 4], vec![0, 1, 2, 3, 4]] },
                SeqMeta { n_pos: 0, last_page: [-1, -1],
                          entries: [vec![INVALID; 6], vec![INVALID; 5]],
                          page_of: [vec![-1; 6], vec![-1; 5]] },
            ],
            free: [vec![], vec![]],
        }
    }

    #[test]
    fn meta_round_trips() {
        let m = sample();
        assert_eq!(Meta::decode(&m.encode()), m);
        assert_eq!(m.page_count(), 5);
    }

    fn panics_with(f: impl FnOnce() + std::panic::UnwindSafe, needle: &str) {
        let e = std::panic::catch_unwind(f).unwrap_err();
        let msg = e.downcast_ref::<String>().map(String::as_str).or_else(|| e.downcast_ref::<&str>().copied()).unwrap_or("");
        assert!(msg.contains(needle), "panic {msg:?} does not name {needle:?}");
    }

    #[test]
    fn the_free_list_must_complement_the_tables() {
        panics_with(|| { freelist(6, &[3, 4, 1, 2, 5], &[3]); }, "frees a live page");
        panics_with(|| { freelist(6, &[3, 4, 1, 2, 5], &[0, 1]); }, "does not complement");
        panics_with(|| { freelist(6, &[3, 3, 1, 2, 5], &[0]); }, "does not complement");
        assert_eq!(freelist(6, &[3, 4, 1, 2, 5], &[0]).free_count(), 1);
    }

    #[test]
    fn shared_pages_keep_their_refcount() {
        let f = freelist(4, &[1, 1, 2], &[0, 3]);
        assert_eq!(f.refs(1), 2);
        assert_eq!(f.refs(2), 1);
        assert_eq!((f.free_count(), f.live()), (2, 2));
    }

    #[test]
    fn a_truncated_blob_is_rejected() {
        let b = sample().encode();
        for cut in [0, 3, 8, b.len() - 1] {
            assert!(std::panic::catch_unwind(|| Meta::decode(&b[..cut])).is_err(), "cut at {cut}");
        }
    }
}
