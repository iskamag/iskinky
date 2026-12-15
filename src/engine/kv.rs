//! Paged KV management, GPU<->CPU stream handoff, disk tiers, sparse full-attention, snapshots & stream state.

use std::os::unix::fs::FileExt;

use super::*;

/// Page-list slots of the prefill and the decode: one per (stream, kind) each. Both can be live in
/// one command buffer (the `--loop-cd` contrast runs a decode inside a prefill chunk's).
pub(super) fn page_set_slots(streams: usize) -> usize { 4 * streams }

/// Dedicated `page_sets` slots for per-sub-block 16-tok E8 sparse prefill (`encode_prefill_packed_core`
/// and `encode_prefill_ex`), disjoint from decode/verify/prefetch slots.
pub(super) fn pf_sparse_slots(streams: usize, chunk: usize) -> usize {
    (chunk.div_ceil(8) + streams).max(64)
}

impl Engine {
    // ==================================================================== paged KV (INK_PAGED_KV)
    /// slots of each kind: sliding-window and full-attention
    pub(crate) fn paged_slots(&self) -> (usize, usize) {
        (self.kv_n_swa, self.kv_n_full)
    }
    /// Copy `self.pb` (norms, conv weights, fp16 router/controllers, rel_bias) to host for `CpuModel`.
    pub(crate) fn pb_bytes(&self) -> Vec<u8> {
        self.pb.read_range::<u8>(0, self.pb.length())
    }

    /// Demote a live GPU paged sequence `seq` to host RAM (`CpuStreamState`) and release all of its
    /// GPU KV pages immediately so VRAM and the GPU stream slot become free for prefill or other streams.
    pub fn demote_stream_to_cpu(&self, seq: usize, next_tok: u32) -> crate::cpu_decode::CpuStreamState {
        assert!(self.paged_decode(), "demote_stream_to_cpu requires paged KV");
        self.assert_stream(seq);
        assert!(!self.tier_on(), "demote_stream_to_cpu does not support active --kv-disk tier");
        self.gpu.sync();

        let (n_swa, n_full) = self.paged_slots();
        let swa_pb = self.kind_page_bytes(0);
        let full_pb = self.kind_page_bytes(1);
        let cs_off = self.cs_off(seq, 0) as usize;
        let cs = self.cs.read_range::<f32>(cs_off * 4, N_SLOT * NCH * 3);

        let (n_pos, swa_min_kpos, swa_pages, full_pages) = {
            let pg = self.paged.borrow();
            let p = pg.as_ref().unwrap();
            let ss = &p.seqs[seq];
            let mut swa_map = std::collections::HashMap::new();
            let swa_stride = p.swa.n_pages;
            for idx in 0..ss.swa.entries.len() {
                let page = ss.swa.page_of[idx];
                let pid = ss.swa.entries[idx];
                if page >= 0 && pid != crate::paged::INVALID {
                    let mut buf = vec![0u8; n_swa * swa_pb];
                    for s in 0..n_swa {
                        let chunk = p.swa.buf.read_range::<u8>((s * swa_stride + pid as usize) * swa_pb, swa_pb);
                        buf[s * swa_pb..(s + 1) * swa_pb].copy_from_slice(&chunk);
                    }
                    swa_map.insert(page as usize, buf);
                }
            }
            let mut full_map = std::collections::HashMap::new();
            let full_stride = p.full.n_pages;
            for idx in 0..ss.full.entries.len() {
                let page = ss.full.page_of[idx];
                let pid = ss.full.entries[idx];
                if page >= 0 && pid != crate::paged::INVALID {
                    let mut buf = vec![0u8; n_full * full_pb];
                    for s in 0..n_full {
                        let chunk = p.full.buf.read_range::<u8>((s * full_stride + pid as usize) * full_pb, full_pb);
                        buf[s * full_pb..(s + 1) * full_pb].copy_from_slice(&chunk);
                    }
                    full_map.insert(page as usize, buf);
                }
            }
            (ss.n_pos, ss.swa_min_kpos, swa_map, full_map)
        };

        let in_think = if self.has_think_only_qualia() {
            unsafe { *(self.qualia_think_state.contents().as_ptr() as *const u32).add(seq) != 0 }
        } else if n_pos > 0 {
            self.sync_think_state(seq, n_pos - 1)
        } else {
            false
        };

        let swa_tail = self.read_tail_stream_raw(0, seq);
        let full_tail = self.read_tail_stream_raw(1, seq);

        // Release GPU pages & zero stream slot CS so VRAM and stream slot are immediately reusable.
        self.reset_stream(seq);

        crate::cpu_decode::CpuStreamState {
            n_pos,
            swa_min_kpos,
            next_tok,
            in_think,
            loop_kv: self.loop_kv,
            kv8: self.kv8,
            full_fmt: self.full_fmt,
            swa_fmt: self.swa_fmt,
            swa_win: self.swa_win,
            n_swa,
            n_full,
            swa_page_bytes: swa_pb,
            full_page_bytes: full_pb,
            cs,
            swa_pages,
            full_pages,
            swa_tail,
            full_tail,
        }
    }

    /// Promote a host-side `CpuStreamState` back onto GPU paged stream `seq`: allocates fresh GPU
    /// pages, uploads raw page bytes and 48-slot CS, and syncs both decode parity page tables so
    /// the stream can immediately resume GPU decode at full speed!
    pub fn promote_stream_to_gpu(&self, seq: usize, state: &crate::cpu_decode::CpuStreamState) {
        assert!(self.paged_decode(), "promote_stream_to_gpu requires paged KV");
        self.assert_stream(seq);
        assert_eq!(state.loop_kv, self.loop_kv, "loop_kv mode mismatch on CPU->GPU promotion");
        assert_eq!(state.kv8, self.kv8, "kv8 mode mismatch on CPU->GPU promotion");
        assert_eq!(state.full_fmt, self.full_fmt, "full_fmt mismatch on CPU->GPU promotion");
        assert_eq!(state.swa_fmt, self.swa_fmt, "swa_fmt mismatch on CPU->GPU promotion");
        assert_eq!(state.swa_win, self.swa_win, "swa_win mismatch on CPU->GPU promotion");
        self.reset_stream(seq);
        self.stream_think.borrow_mut()[seq] = (state.n_pos, state.in_think);
        unsafe { *(self.qualia_think_state.contents().as_ptr() as *mut u32).add(seq) = state.in_think as u32; }

        let (n_swa, n_full) = self.paged_slots();
        let swa_pb = self.kind_page_bytes(0);
        let full_pb = self.kind_page_bytes(1);
        assert_eq!(state.n_swa, n_swa, "n_swa slot count mismatch on CPU->GPU promotion");
        assert_eq!(state.n_full, n_full, "n_full slot count mismatch on CPU->GPU promotion");
        assert_eq!(state.swa_page_bytes, swa_pb);
        assert_eq!(state.full_page_bytes, full_pb);

        // Upload 48-slot CS
        let cs_off = self.cs_off(seq, 0) as usize;
        self.cs.write_range(cs_off * 4, &state.cs);

        // Allocate GPU pages and upload raw page bytes for every live SWA & full page
        {
            let mut pg = self.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            let swa_stride = p.swa.n_pages;
            let full_stride = p.full.n_pages;

            let mut swa_keys: Vec<usize> = state.swa_pages.keys().copied().collect();
            swa_keys.sort_unstable();
            let mut last_swa = -1i64;
            for page in swa_keys {
                let buf = &state.swa_pages[&page];
                let pid = p.swa.alloc();
                for s in 0..n_swa {
                    p.swa.buf.write_range((s * swa_stride + pid as usize) * swa_pb, &buf[s * swa_pb..(s + 1) * swa_pb]);
                }
                p.seqs[seq].swa.set(page, pid);
                last_swa = last_swa.max(page as i64);
            }

            let mut full_keys: Vec<usize> = state.full_pages.keys().copied().collect();
            full_keys.sort_unstable();
            let mut last_full = -1i64;
            for page in full_keys {
                let buf = &state.full_pages[&page];
                let pid = p.full.alloc();
                for s in 0..n_full {
                    p.full.buf.write_range((s * full_stride + pid as usize) * full_pb, &buf[s * full_pb..(s + 1) * full_pb]);
                }
                p.seqs[seq].full.set(page, pid);
                last_full = last_full.max(page as i64);
            }

            p.seqs[seq].n_pos = state.n_pos;
            p.seqs[seq].swa_min_kpos = state.swa_min_kpos;
            p.seqs[seq].last_page = [last_swa, last_full];
            p.seqs[seq].swa.mark_all();
            p.seqs[seq].full.mark_all();
        }
        if !state.swa_tail.is_empty() {
            self.write_tail_stream_raw(0, seq, &state.swa_tail);
        }
        if !state.full_tail.is_empty() {
            self.write_tail_stream_raw(1, seq, &state.full_tail);
        }

        // Sync both decode parity page tables on GPU
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        self.paged_write_dirty(&e, seq, 0);
        self.paged_write_dirty(&e, seq, 1);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();

        if self.sparse_on() {
            if let Some(st) = self.sparse.borrow().as_ref() {
                st.summarized_to[seq].set(0);
            }
            self.stein_reset_stream(seq);
            let done_pages = state.n_pos / crate::paged::KV_BLK;
            self.summarize_full_pages(seq, done_pages, state.n_pos);
        }
    }
    /// the paged pool exists and decode must go through `k_attn_paged_d`
    pub fn paged_decode(&self) -> bool { self.paged.borrow().is_some() }

    /// `page_sets` slot of a reader's page-set list. A prefill's lists are per (stream, kind); a
    /// decode's follow them, because a chunk's list is still in flight when the `--loop-cd` contrast
    /// builds its own inside the same command buffer (docs/shared-kv.md §4.1).
    pub(super) fn page_set_slot(&self, seq: usize, kind: usize, decode: bool) -> usize {
        (if decode { 2 * self.streams } else { 0 }) + 2 * seq + kind
    }


    /// `page_sets` slot holding dual-topK prefetch pages (`[count, pf_page_0, ...]`) for `seq`.
    pub(super) fn pf_list_slot(&self, seq: usize) -> usize {
        page_set_slots(self.streams) + super::verify::page_set_slots() + seq
    }

    /// Number of dedicated sparse-prefill page-set slots allocated in `self.page_sets`.
    pub(super) fn pf_sparse_slot_cap(&self) -> usize {
        pf_sparse_slots(self.streams, self.chunk)
    }

    /// Dedicated `page_sets` slot for sparse-prefill sub-block `sb` (`0..pf_sparse_slot_cap()`).
    pub(super) fn pf_sparse_list_slot(&self, sb: usize) -> usize {
        page_set_slots(self.streams) + super::verify::page_set_slots() + self.streams + sb
    }

    /// u32s between the page-set lists of `page_sets` (covers dense lists, per-KV-group E8 lists, and prefetch lists)
    pub(super) fn list_stride(&self) -> usize { self.page_set_stride }

    /// Whether the stream maps every page of `seq`'s `kind` range `lo ..= hi` (the identity page set).
    pub(super) fn maps_range(&self, seq: usize, kind: usize, lo: usize, hi: usize) -> bool {
        self.paged.borrow().as_ref().is_some_and(|p| p.maps_range(seq, kind, lo, hi))
    }

    /// The ascending mapped pages of the `kind` range `lo ..= hi` as a page-set list at `slot`:
    /// `(sel_off, n_pages)`, `sel_off` in pages (the offset the listed instantiation takes,
    /// `slot * list_stride`). `None` when the range holds no mapped page at all.
    pub(super) fn page_set_list(&self, seq: usize, kind: usize, lo: usize, hi: usize, slot: usize) -> Option<(u32, u32)> {
        let buf = self.page_sets.as_ref()?;
        let pages = self.paged.borrow().as_ref()?.mapped_pages(seq, kind, lo, hi);
        if pages.is_empty() { return None; }
        buf.write_range(slot * self.list_stride() * 4, &pages);
        Some(((slot * self.list_stride()) as u32, pages.len() as u32))
    }

    /// The page set a reader of the logical range `lo ..= hi` of `seq`'s `kind` table takes: `None` when
    /// the stream maps every page of it (the identity list, which the contiguous instantiation reads),
    /// otherwise the list of mapped pages (see `page_set_list`). `force` hands the identity list to the
    /// listed instantiation as well (`INK_PF_LISTED`).
    pub(super) fn page_set(&self, seq: usize, kind: usize, lo: usize, hi: usize, slot: usize, force: bool) -> Option<(u32, u32)> {
        if !force && self.maps_range(seq, kind, lo, hi) { return None; }   // identity: the contiguous read
        self.page_set_list(seq, kind, lo, hi, slot)
    }
    /// bytes of paged K/V held in memory (pools + the two page tables of each kind)
    pub fn paged_bytes(&self) -> usize { self.paged.borrow().as_ref().map_or(0, |p| p.bytes()) }

    /// write the page-table entries one parity has not seen yet (a device write per entry, slot 3)
    pub(super) fn paged_write_dirty(&self, e: &Enc, seq: usize, parity: usize) {
        let mut pg = self.paged.borrow_mut();
        let Some(p) = pg.as_mut() else { return };
        for kind in 0..2 {
            let t = if kind == 0 { &mut p.seqs[seq].swa } else { &mut p.seqs[seq].full };
            let items = t.take_dirty(parity);
            if items.is_empty() { continue; }
            e.buf(&p.tables[parity], t.off * 4, 3);
            if items.len() == 1 {
                let (idx, pid) = items[0];
                let a = PtSetArgs { idx, pid, pad: [0; 2] };
                e.pso(&self.gpu.pso("k_pt_set")); e.bytes(&a, 5); e.dispatch((1, 1, 1), 32);
            } else {
                // Inline staging slot is 1024 B = 128 `(idx, pid)` pairs per launch.
                let pairs: Vec<[u32; 2]> = items.into_iter().map(|(i, p)| [i, p]).collect();
                e.pso(&self.gpu.pso("k_pt_set_batch"));
                for chunk in pairs.chunks(128) {
                    let a = PtSetBatchArgs { n: chunk.len() as u32, pad0: 0, pad1: 0, pad2: 0 };
                    e.bytes(&a, 5);
                    e.bytes_slice(chunk, 8);
                    e.dispatch((chunk.len().div_ceil(64), 1, 1), 64);
                }
                e.unbind(8);
            }
        }
        // slot 3 was `bind`'s sliding-window ring; leave it as `bind` did
        e.buf(&self.kv_swa.borrow(), 0, 3);
    }

    /// After the last prefill chunk: both parity tables must hold every prefill mapping, because the
    /// first decode step reads either one. GPU idle. Cheap: one write per live entry.
    pub fn paged_finish_prefill(&self) { self.paged_finish_prefill_on(0) }
    pub fn paged_finish_prefill_on(&self, seq: usize) {
        if !self.paged_mode { return; }
        self.gpu.sync();                                  // every prefill chunk is done before pages retire
        {
            let mut pg = self.paged.borrow_mut();
            let Some(p) = pg.as_mut() else { return };
            // the decode window keeps `swa_keep` pages; the chunk's own pages go back to the pool
            let keep = (p.seqs[seq].n_pos + 1).saturating_sub(self.swa_win).max(p.seqs[seq].swa_min_kpos) / crate::paged::KV_BLK;
            p.retire_before(seq, 0, keep);
            p.seqs[seq].swa.mark_all();
            p.seqs[seq].full.mark_all();
        }
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        self.paged_write_dirty(&e, seq, 0);
        self.paged_write_dirty(&e, seq, 1);
        e.unbind(3);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        if self.sparse_on() {
            let n_pos = self.paged.borrow().as_ref().map_or(0, |p| p.seqs[seq].n_pos);
            let done_pages = n_pos / crate::paged::KV_BLK;
            self.summarize_full_pages(seq, done_pages, n_pos);
        }
    }

    // ---- SCR & persistent on-disk KV helpers (src/kvcache_disk.rs, src/scr.rs)

    /// RoPE dimension count from GGUF metadata (0 = NoPE; required for page relocation & disk paste).
    pub fn rope_dim(&self) -> u32 { self.g.u("inkling2_loop.rope.dimension_count") as u32 }
    /// Oldest logical position whose SWA K/V row is populated for `seq` (0 on normal runs).
    pub fn swa_min_kpos(&self, seq: usize) -> usize {
        self.paged.borrow().as_ref().map_or(0, |p| p.seqs[seq].swa_min_kpos)
    }
    /// Set the SWA key-position floor for `seq` (bounded SWA replay / SCR).
    pub fn set_swa_min_kpos(&self, seq: usize, min_kpos: usize) {
        if let Some(p) = self.paged.borrow_mut().as_mut() {
            p.seqs[seq].swa_min_kpos = min_kpos;
        }
    }
    /// Restore raw f32 logits (`n_vocab * 4` bytes) into the decode arena (used by exact-paste disk restore).
    pub fn set_logits_bytes(&self, bytes: &[u8]) {
        assert_eq!(bytes.len(), self.n_vocab * 4, "logits byte width");
        let off = self.ar.logits as usize * 4;
        let a = self.act.borrow();
        a.write_range(off, bytes);
        a.mark_dirty_down();
    }
    /// `(n_swa_slots, n_full_slots)` for the paged pools.
    pub fn paged_slot_counts(&self) -> (usize, usize) { self.paged_slots() }
    /// Geometry + KV-format fingerprint used to reject disk/.ikv caches from a different model or KV layout.
    pub fn model_fingerprint(&self) -> u64 {
        let (n_swa, n_full) = self.paged_slots();
        let mut base = crate::kvcache_disk::model_fingerprint(
            self.n_vocab, n_full, n_swa, self.rope_dim(),
            self.log_alpha, self.log_floor, self.tok_embd.rows, self.tok_embd.k,
        );
        // Distinguish loop-KV modes with equal slot counts (e.g. `l02` vs `l12`, both 30+6);
        // keep fp16/kv8 `PerLoop` bit-identical to pre-existing fingerprints.
        let lkv_fp = self.loop_kv.fingerprint();
        if lkv_fp != 0 {
            base ^= lkv_fp;
        }
        match self.full_fmt {
            crate::kivi::KvFmt::Kivi64 => base ^= 0x6B69_7669_3634_4631u64,
            crate::kivi::KvFmt::Kivi72 => base ^= 0x6B69_7669_3732_4631u64,
            _ => {}
        }
        match self.swa_fmt {
            crate::kivi::KvFmt::Kivi64 => base ^= 0x6B69_7669_3634_5331u64,
            crate::kivi::KvFmt::Kivi72 => base ^= 0x6B69_7669_3732_5331u64,
            _ => {}
        }
        if self.swa_win != EXT {
            base ^= (self.swa_win as u64).wrapping_mul(0x7377_6177_696E_0001u64);
        }
        // PageE8Desc scheme 2: CB1 + 4x sub-8 Haar 2+3 + 4x6-bit intra-sub-8 RMS spread.
        base ^= 0x4538_5355_4238_4832u64;
        base
    }
    /// Diagnostic FNV-1a hash of applied `.qualia` cartridge(s) (0 = base model; never gates KV/.ikv caches).
    pub fn qualia_fingerprint(&self) -> u64 {
        self.qualia_fp.get()
    }
    /// Copy stream `seq`'s 3-tap conv state (`N_SLOT * NCH * 3 * 4` bytes = 3.66 MiB) to host.
    pub fn cs_stream_bytes(&self, seq: usize) -> Vec<u8> {
        self.assert_stream(seq);
        self.gpu.sync();
        let off = self.cs_off(seq, 0) as usize * 4;
        let len = CS_SEQ * 4;
        unsafe { std::slice::from_raw_parts((self.cs.contents().as_ptr() as *const u8).add(off), len).to_vec() }
    }
    /// Restore stream `seq`'s 3-tap conv state from raw host bytes (`CS_SEQ * 4`).
    pub fn set_cs_stream_bytes(&self, seq: usize, bytes: &[u8]) {
        self.assert_stream(seq);
        assert_eq!(bytes.len(), CS_SEQ * 4, "conv-state stream width");
        self.gpu.sync();
        let off = self.cs_off(seq, 0) as usize * 4;
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (self.cs.contents().as_ptr() as *mut u8).add(off), bytes.len()); }
    }
    /// Zero stream `seq`'s 3-tap conv state.
    pub fn zero_cs_stream(&self, seq: usize) {
        self.assert_stream(seq);
        self.gpu.sync();
        let off = self.cs_off(seq, 0) as usize * 4;
        unsafe { std::ptr::write_bytes((self.cs.contents().as_ptr() as *mut u8).add(off), 0, CS_SEQ * 4); }
    }
    /// Read one raw full-attention page (`kind_page_bytes(1)`) of `(seq, slot_i, logical_page)` from
    /// either the paged disk tier file (if spilled) or the resident GPU page pool.
    pub fn read_full_page_raw(&self, seq: usize, slot_i: usize, page: usize, out: &mut [u8]) {
        let pb = self.kind_page_bytes(1);
        assert_eq!(out.len(), pb);
        let dref = self.pgd();
        let spilled = seq == 0 && dref.as_ref().is_some_and(|d| d.on.get() && page < d.res_page.get());
        if spilled {
            let d = dref.as_ref().unwrap();
            let off = crate::pgdisk::file_off(d.n_pages_max, d.page_bytes, slot_i, page);
            d.file.read_exact_at(out, off).expect("read spilled full-attention page");
            return;
        }
        drop(dref);
        let pg = self.paged.borrow();
        let p = pg.as_ref().expect("paged pool");
        let idx = p.seqs[seq].full.index_of(page);
        assert_eq!(p.seqs[seq].full.page_of[idx], page as i64, "full-attention page {page} is not mapped");
        let pid = p.seqs[seq].full.entries[idx];
        let raw = p.full.buf.read_range::<u8>((slot_i * p.full.n_pages + pid as usize) * pb, pb);
        out.copy_from_slice(&raw);
    }
    /// The K/V storage layout this engine produces. Every persisted or cross-device K/V blob carries
    /// enough of it to be refused on mismatch; [`KvFormat::check`] is the single predicate used by
    /// `.ikv`, the disk cache and CPU promotion, so the checks cannot drift apart.
    pub fn kv_format(&self) -> KvFormat {
        let (n_swa, n_full) = self.paged_slots();
        KvFormat {
            kvb: self.kvb,
            full_fmt: self.full_fmt,
            swa_fmt: self.swa_fmt,
            n_full_slots: n_full,
            n_swa_slots: n_swa,
            full_page_bytes: self.kind_page_bytes(1),
            swa_page_bytes: self.kind_page_bytes(0),
            cs_bytes: CS_SEQ * 4,
            fingerprint: self.model_fingerprint(),
        }
    }
    /// Per-slot byte size of one page of `kind` (`0` = SWA, `1` = full; covers fp16, kv8, kivi64, kivi72).
    pub fn kind_page_bytes(&self, kind: usize) -> usize {
        self.kind_fmt(kind).page_bytes()
    }
    /// Read stream `seq`'s raw KIVI active tail region (`n_slots * KIVI_TAIL_SLOT_BYTES`), or empty if not KIVI.
    pub fn read_tail_stream_raw(&self, kind: usize, seq: usize) -> Vec<u8> {
        if !self.kind_kivi(kind) { return Vec::new(); }
        let pg = self.paged.borrow();
        let Some(p) = pg.as_ref() else { return Vec::new() };
        let c = if kind == 0 { &p.swa } else { &p.full };
        let len = c.tail_stream_bytes();
        if len == 0 { return Vec::new(); }
        c.buf.read_range::<u8>(c.tail_stream_off(seq), len)
    }
    /// Write stream `seq`'s raw KIVI active tail region (`n_slots * KIVI_TAIL_SLOT_BYTES`).
    pub fn write_tail_stream_raw(&self, kind: usize, seq: usize, data: &[u8]) {
        if !self.kind_kivi(kind) { return; }
        let pg = self.paged.borrow();
        let Some(p) = pg.as_ref() else { return };
        let c = if kind == 0 { &p.swa } else { &p.full };
        let len = c.tail_stream_bytes();
        assert_eq!(data.len(), len, "write_tail_stream_raw size mismatch");
        c.buf.write_range(c.tail_stream_off(seq), data);
    }
    /// Zero stream `seq`'s KIVI active tail region (if KIVI is active for `kind`).
    pub fn zero_tail_stream(&self, kind: usize, seq: usize) {
        if !self.kind_kivi(kind) { return; }
        let pg = self.paged.borrow();
        let Some(p) = pg.as_ref() else { return };
        let c = if kind == 0 { &p.swa } else { &p.full };
        let len = c.tail_stream_bytes();
        if len == 0 { return; }
        let z = vec![0u8; len];
        c.buf.write_range(c.tail_stream_off(seq), &z);
    }
    /// Copy one stream's entire KIVI active tail buffer (`src_seq -> dst_seq`) on GPU.
    pub fn gpu_tail_copy(&self, kind: usize, src_seq: usize, dst_seq: usize) {
        if !self.kind_kivi(kind) { return; }
        let (n_slots, n_pages) = {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("paged pool");
            let c = if kind == 0 { &p.swa } else { &p.full };
            (c.n_slots, c.n_pages)
        };
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        {
            let pg = self.paged.borrow();
            let p = pg.as_ref().unwrap();
            let c = if kind == 0 { &p.swa } else { &p.full };
            e.buf(&c.buf, 0, 3);
        }
        let a = KiviTailCopyArgs {
            n_pages: n_pages as u32, n_slots: n_slots as u32,
            src_seq: src_seq as u32, dst_seq: dst_seq as u32,
            kivi_bits: self.kivi_bits(kind == 0), pad0: 0, pad1: 0, pad2: 0,
        };
        e.pso(&self.gpu.pso("k_kivi_tail_copy"));
        e.bytes(&a, 5);
        e.dispatch((n_slots, 2 * NKV, 1), 256);
        e.unbind(3);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
    }
    /// Read all slots' raw bytes (`n_slots_of_kind * kind_page_bytes(kind)`) for physical page `pid`.
    pub fn read_page_all_slots_raw(&self, kind: usize, pid: u32) -> Vec<u8> {
        let (n_swa, n_full) = self.paged_slots();
        let n_slots = if kind == 0 { n_swa } else { n_full };
        let pb = self.kind_page_bytes(kind);
        let pg = self.paged.borrow();
        let p = pg.as_ref().expect("paged pool");
        let class = if kind == 0 { &p.swa } else { &p.full };
        let stride = class.n_pages;
        let mut out = vec![0u8; n_slots * pb];
        for s in 0..n_slots {
            let chunk = class.buf.read_range::<u8>((s * stride + pid as usize) * pb, pb);
            out[s * pb..(s + 1) * pb].copy_from_slice(&chunk);
        }
        out
    }
    /// Write all slots' raw bytes (`n_slots_of_kind * kind_page_bytes(kind)`) into physical page `pid`.
    pub fn write_page_all_slots_raw(&self, kind: usize, pid: u32, data: &[u8]) {
        let (n_swa, n_full) = self.paged_slots();
        let n_slots = if kind == 0 { n_swa } else { n_full };
        let pb = self.kind_page_bytes(kind);
        assert_eq!(data.len(), n_slots * pb, "write_page_all_slots_raw size mismatch");
        let pg = self.paged.borrow();
        let p = pg.as_ref().expect("paged pool");
        let class = if kind == 0 { &p.swa } else { &p.full };
        let stride = class.n_pages;
        for s in 0..n_slots {
            class.buf.write_range((s * stride + pid as usize) * pb, &data[s * pb..(s + 1) * pb]);
        }
        drop(pg);
        if kind == 1 {
            if let Some(p) = self.paged.borrow_mut().as_mut() {
                p.full.pages.bump_gen(pid);
            }
        }
    }
    /// Upload precomputed 96-byte Platonic E8 descriptors (`PageE8Desc`, `n_full * NKV * 96` B/page)
    /// directly into `SparseState::desc_buf` for `pids` and stamp `pid_gen`, skipping GPU
    /// `k_summarize_e8_pages` for mounted `.ikv` v4 pages. No-op when sparse attention is disabled
    /// or in `--kv-disk` logical-page mode.
    pub fn write_page_e8_descs_raw(&self, pids: &[u32], descs: &[Vec<u8>]) {
        if pids.is_empty() {
            return;
        }
        assert_eq!(pids.len(), descs.len(), "write_page_e8_descs_raw len mismatch");
        let sref = self.sparse.borrow();
        let Some(st) = sref.as_ref() else { return };
        if !st.key_by_pid {
            return;
        }
        let db = crate::sparse::E8_DESC_BYTES;
        let n_heads = st.n_slots * NKV;
        let stride = n_heads * db;
        let head_bytes = st.desc_pages * db;
        let pg = self.paged.borrow();
        let Some(p) = pg.as_ref() else { return };
        let mut pid_gen = st.pid_gen.borrow_mut();
        let max_desc_pages = pid_gen.len().min(st.desc_pages);
        let mut i = 0usize;
        while i < pids.len() {
            let pid0 = pids[i] as usize;
            if pid0 >= max_desc_pages || descs[i].len() != stride {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            while j < pids.len()
                && (pids[j] as usize) == pid0 + (j - i)
                && (pids[j] as usize) < max_desc_pages
                && descs[j].len() == stride
            {
                j += 1;
            }
            let run_len = j - i;
            let mut run_buf = vec![0u8; run_len * db];
            for h in 0..n_heads {
                let h_off = h * db;
                for r in 0..run_len {
                    run_buf[r * db..(r + 1) * db].copy_from_slice(&descs[i + r][h_off..h_off + db]);
                }
                st.desc_buf.write_range(h * head_bytes + pid0 * db, &run_buf);
            }
            for &pid in &pids[i..j] {
                if (pid as usize) < pid_gen.len() {
                    pid_gen[pid as usize] = p.full.pages.gen(pid);
                }
            }
            i = j;
        }
    }
    /// Host copy of the always-resident `PageE8Desc` records (`n_full * NKV * 96` B each) for physical
    /// full-attention pages `pids`. Empty when sparse attention is off or in logical-page mode.
    pub fn read_page_e8_descs(&self, pids: &[u32]) -> Vec<Vec<u8>> {
        let sref = self.sparse.borrow();
        let Some(st) = sref.as_ref() else { return Vec::new() };
        if !st.key_by_pid {
            return Vec::new();
        }
        let db = crate::sparse::E8_DESC_BYTES;
        let n_heads = st.n_slots * NKV;
        let stride = n_heads * db;
        let head_bytes = st.desc_pages * db;
        let mut out = vec![vec![0u8; stride]; pids.len()];
        for h in 0..n_heads {
            let h_off = h * db;
            let base = h * head_bytes;
            for (pi, &pid) in pids.iter().enumerate() {
                let rec = st.desc_buf.read_range::<u8>(base + pid as usize * db, db);
                out[pi][h_off..h_off + db].copy_from_slice(&rec);
            }
        }
        out
    }
    /// Mark all live entries of stream `seq` dirty and publish them to both device step-parity tables.
    pub fn sync_paged_tables(&self, seq: usize) {
        if !self.paged_mode { return; }
        self.gpu.sync();
        {
            let mut pg = self.paged.borrow_mut();
            let Some(p) = pg.as_mut() else { return };
            p.seqs[seq].swa.dirty[0].clear();
            p.seqs[seq].swa.dirty[1].clear();
            p.seqs[seq].full.dirty[0].clear();
            p.seqs[seq].full.dirty[1].clear();
            p.seqs[seq].swa.mark_all();
            p.seqs[seq].full.mark_all();
        }
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        self.paged_write_dirty(&e, seq, 0);
        self.paged_write_dirty(&e, seq, 1);
        e.unbind(3);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        if self.sparse_on() {
            let n_pos = self.paged.borrow().as_ref().map_or(0, |p| p.seqs[seq].n_pos);
            let done_pages = n_pos / crate::paged::KV_BLK;
            self.summarize_full_pages(seq, done_pages, n_pos);
        }
    }
    /// Copy one physical page (`src_pid -> dst_pid`) across all slots of `kind` (0=swa, 1=full) on GPU.
    pub fn gpu_page_copy(&self, kind: usize, src_pid: u32, dst_pid: u32) {
        let (n_slots, n_pages) = {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("paged pool");
            let c = if kind == 0 { &p.swa } else { &p.full };
            (c.n_slots, c.n_pages)
        };
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        {
            let pg = self.paged.borrow();
            let p = pg.as_ref().unwrap();
            let c = if kind == 0 { &p.swa } else { &p.full };
            e.buf(&c.buf, 0, 3);
        }
        let is_kivi = self.kind_kivi(kind);
        let a = PageCopyArgs {
            n_pages: n_pages as u32, src: src_pid, dst: dst_pid,
            pad: if is_kivi { self.kind_fmt(kind).head_bytes() as u32 } else { 0 },
        };
        if is_kivi {
            e.pso(&self.gpu.pso("k_kivi_page_copy"));
            e.bytes(&a, 5);
            e.dispatch((n_slots, NKV, 1), 256);
        } else {
            e.pso(&self.gpu.pso("k_page_copy"));
            e.bytes(&a, 5);
            e.dispatch((n_slots, 2 * NKV, 1), 128);
        }
        e.unbind(3);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        if kind == 1 {
            if let Some(p) = self.paged.borrow_mut().as_mut() {
                p.full.pages.bump_gen(dst_pid);
            }
        }
    }
    /// Relocate raw K/V rows (`fp16`, `kv8`, or KIVI page-repack).
    pub fn gpu_reloc_paged_rows(
        &self,
        kind: usize,
        src_pt: &[u32],
        dst_pt: &[u32],
        src_wrap: u32,
        dst_wrap: u32,
        copies: &[crate::scr::RowReloc],
    ) {
        self.gpu_reloc_paged_rows_ex(kind, src_pt, dst_pt, src_wrap, dst_wrap, copies, None, None);
    }

    /// Extended row relocation supporting KIVI partial tail reads (`src_tail = Some((src_seq, src_n_pos))`)
    /// and partial destination tail preservation/writes (`dst_tail = Some((dst_seq, preserve_tail_pos, write_tail_pg))`).
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_reloc_paged_rows_ex(
        &self,
        kind: usize,
        src_pt: &[u32],
        dst_pt: &[u32],
        src_wrap: u32,
        dst_wrap: u32,
        copies: &[crate::scr::RowReloc],
        src_tail: Option<(usize, usize)>,
        dst_tail: Option<(usize, usize, Option<usize>)>,
    ) {
        if copies.is_empty() { return; }
        if self.kind_kivi(kind) {
            self.reloc_kivi_rows(kind, src_pt, dst_pt, src_wrap, dst_wrap, copies, src_tail, dst_tail);
            return;
        }
        let mut sb = Vec::with_capacity(src_pt.len() * 4);
        for &x in src_pt { sb.extend_from_slice(&x.to_le_bytes()); }
        let mut db = Vec::with_capacity(dst_pt.len() * 4);
        for &x in dst_pt { db.extend_from_slice(&x.to_le_bytes()); }
        let sbuf = self.gpu.buffer_with(&sb);
        let dbuf = self.gpu.buffer_with(&db);
        let (n_slots, n_pages) = {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("paged pool");
            let c = if kind == 0 { &p.swa } else { &p.full };
            (c.n_slots, c.n_pages)
        };
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        {
            let pg = self.paged.borrow();
            let p = pg.as_ref().unwrap();
            let c = if kind == 0 { &p.swa } else { &p.full };
            e.buf(&c.buf, 0, 3);
        }
        e.buf(&sbuf, 0, 8);
        e.buf(&dbuf, 0, 9);
        e.pso(&self.gpu.pso("k_page_reloc_rows"));
        for r in copies {
            if r.len == 0 { continue; }
            let a = PageRelocArgs {
                n: r.len as u32,
                src_pos0: r.old_pos as u32,
                dst_pos0: r.new_pos as u32,
                n_pages: n_pages as u32,
                src_wrap,
                dst_wrap,
                n_slots: n_slots as u32,
                pad: 0,
            };
            e.bytes(&a, 5);
            e.dispatch((r.len, NKV, n_slots), HD);
        }
        e.unbind(8);
        e.unbind(9);
        e.unbind(3);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        if kind == 1 {
            if let Some(p) = self.paged.borrow_mut().as_mut() {
                for r in copies {
                    if r.len == 0 { continue; }
                    let p0 = r.new_pos / crate::paged::KV_BLK;
                    let p1 = (r.new_pos + r.len - 1) / crate::paged::KV_BLK;
                    for page in p0..=p1 {
                        let idx = crate::paged::table_index(page, dst_wrap);
                        if idx < dst_pt.len() {
                            let pid = dst_pt[idx];
                            if pid != crate::paged::INVALID {
                                p.full.pages.bump_gen(pid);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Host-exact KIVI row relocation: unpacks source rows (from sealed KIVI pages or `src_tail`),
    /// merges any preserved leading rows from `dst_tail`, seals every touched destination page into
    /// `dst_pt`, and updates `dst_tail` for the active partial tail page if requested.
    #[allow(clippy::too_many_arguments)]
    fn reloc_kivi_rows(
        &self,
        kind: usize,
        src_pt: &[u32],
        dst_pt: &[u32],
        src_wrap: u32,
        dst_wrap: u32,
        copies: &[crate::scr::RowReloc],
        src_tail: Option<(usize, usize)>,
        dst_tail: Option<(usize, usize, Option<usize>)>,
    ) {
        use std::collections::{BTreeMap, HashMap};
        self.gpu.sync();
        let is_swa = kind == 0;
        let fmt = self.kind_fmt(kind);
        let hb = fmt.head_bytes();
        let pb = fmt.page_bytes();
        let k_4b = fmt.k_is_4b(is_swa);
        let v_4b = fmt.v_is_4b(is_swa);
        let half_len = [
            if k_4b { crate::kivi::KIVI4_HALF_BYTES } else { crate::kivi::KIVI3_HALF_BYTES },
            if v_4b { crate::kivi::KIVI4_HALF_BYTES } else { crate::kivi::KIVI3_HALF_BYTES },
        ];
        let half_sub = [0usize, crate::kivi::half_sub_off(1, k_4b)];
        let (n_slots, n_pages) = {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("paged pool");
            let c = if is_swa { &p.swa } else { &p.full };
            (c.n_slots, c.n_pages)
        };

        let src_tail_pos0 = src_tail
            .filter(|&(_, np)| np % crate::paged::KV_BLK != 0)
            .map(|(_, np)| np & !(crate::paged::KV_BLK - 1));
        let orig_src_tail = src_tail
            .filter(|&(_, np)| np % crate::paged::KV_BLK != 0)
            .map(|(s, _)| self.read_tail_stream_raw(kind, s));
        let orig_dst_tail = dst_tail
            .filter(|&(_, prev, _)| prev > 0 && prev % crate::paged::KV_BLK != 0)
            .map(|(s, _, _)| self.read_tail_stream_raw(kind, s));

        let mut per_dpg: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
        let mut needed_spids: HashMap<u32, Vec<u8>> = HashMap::new();
        for r in copies {
            for i in 0..r.len {
                let sp = r.old_pos + i;
                let dp = r.new_pos + i;
                per_dpg.entry(dp / crate::paged::KV_BLK).or_default().push((dp % crate::paged::KV_BLK, sp));
                if !src_tail_pos0.is_some_and(|t0| sp >= t0) {
                    let spid = src_pt[crate::paged::table_index(sp / crate::paged::KV_BLK, src_wrap)];
                    assert_ne!(spid, crate::paged::INVALID, "kivi reloc: unmapped source page {}", sp / crate::paged::KV_BLK);
                    needed_spids.entry(spid).or_default();
                }
            }
        }
        {
            let pg = self.paged.borrow();
            let p = pg.as_ref().unwrap();
            let c = if is_swa { &p.swa } else { &p.full };
            for (&spid, buf) in needed_spids.iter_mut() {
                buf.resize(n_slots * pb, 0);
                for s in 0..n_slots {
                    let raw = c.buf.read_range::<u8>((s * n_pages + spid as usize) * pb, pb);
                    buf[s * pb..(s + 1) * pb].copy_from_slice(&raw);
                }
            }
        }

        let mut dst_tail_out: Option<(usize, Vec<u8>)> = None;
        for (dpg, rows) in per_dpg {
            let mut dst_blk = vec![0u8; n_slots * pb];
            let write_tail = dst_tail.and_then(|(ds, _, wpg)| (wpg == Some(dpg)).then_some(ds));
            if let Some(ds) = write_tail {
                if dst_tail_out.is_none() {
                    dst_tail_out = Some((ds, vec![0u8; n_slots * crate::kivi::KIVI_TAIL_SLOT_BYTES]));
                }
            }
            let preserve_n = dst_tail
                .filter(|&(_, prev, _)| prev > 0 && prev % crate::paged::KV_BLK != 0 && dpg == prev / crate::paged::KV_BLK)
                .map_or(0, |(_, prev, _)| prev % crate::paged::KV_BLK);

            for s in 0..n_slots {
                for which in 0..2usize {
                    let is_4b = if which == 0 { k_4b } else { v_4b };
                    for g in 0..NKV {
                        let mut mat = [[0.0f32; HD]; crate::paged::KV_BLK];
                        let mut written = [false; crate::paged::KV_BLK];
                        let mut first_w: Option<usize> = None;
                        if preserve_n > 0 {
                            let ot = orig_dst_tail.as_ref().unwrap();
                            let tbase = (s * 2 * NKV + which * NKV + g) * crate::kivi::KIVI_TAIL_HEAD_BYTES;
                            for r in 0..preserve_n {
                                crate::kvrec::row_to_f32(&ot[tbase + r * HD..tbase + (r + 1) * HD], 1, &mut mat[r]);
                                written[r] = true;
                                if first_w.is_none() { first_w = Some(r); }
                            }
                        }
                        for &(doff, sp) in &rows {
                            if let Some(t0) = src_tail_pos0.filter(|&t0| sp >= t0) {
                                let st = orig_src_tail.as_ref().unwrap();
                                let tbase = (s * 2 * NKV + which * NKV + g) * crate::kivi::KIVI_TAIL_HEAD_BYTES;
                                let srow = sp - t0;
                                crate::kvrec::row_to_f32(&st[tbase + srow * HD..tbase + (srow + 1) * HD], 1, &mut mat[doff]);
                            } else {
                                let spid = src_pt[crate::paged::table_index(sp / crate::paged::KV_BLK, src_wrap)];
                                let sblk = &needed_spids[&spid];
                                let hoff = s * pb + g * hb + half_sub[which];
                                crate::kivi::unpack_row(&sblk[hoff..hoff + half_len[which]], is_4b, sp % crate::paged::KV_BLK, &mut mat[doff]);
                            }
                            written[doff] = true;
                            if first_w.is_none() { first_w = Some(doff); }
                        }
                        if let Some(fw) = first_w {
                            let fill = mat[fw];
                            for r in 0..crate::paged::KV_BLK {
                                if !written[r] { mat[r] = fill; }
                            }
                        }
                        let dhoff = s * pb + g * hb + half_sub[which];
                        crate::kivi::pack_half_block(&mat, is_4b, &mut dst_blk[dhoff..dhoff + half_len[which]]);
                        if let Some((_, ref mut dt)) = dst_tail_out {
                            if write_tail.is_some() {
                                let tbase = (s * 2 * NKV + which * NKV + g) * crate::kivi::KIVI_TAIL_HEAD_BYTES;
                                for r in 0..crate::paged::KV_BLK {
                                    if written[r] {
                                        crate::kvrec::f32_to_row(&mat[r], 1, &mut dt[tbase + r * HD..tbase + (r + 1) * HD]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let dpid = dst_pt[crate::paged::table_index(dpg, dst_wrap)];
            assert_ne!(dpid, crate::paged::INVALID, "kivi reloc: unmapped destination page {dpg}");
            self.write_page_all_slots_raw(kind, dpid, &dst_blk);
        }
        if let Some((ds, dt)) = dst_tail_out {
            self.write_tail_stream_raw(kind, ds, &dt);
        }
    }

    /// Direct host-to-GPU KIVI row relocation for `HostPages` spans (`.ikv` cartridges,
    /// chunk-cache host pages, and SWA tail seams). Unpacks source KIVI rows straight from
    /// `host_pages` in host RAM, merges any preserved leading rows from `dst_tail`, repacks
    /// each destination page once, and writes directly into `dst_pt` (+ `dst_tail` if partial)
    /// — eliminating temporary GPU pages, GPU upload→download bounce-backs, and intermediate
    /// KV8 tail precision loss on unaligned spans.
    #[allow(clippy::too_many_arguments)]
    pub fn reloc_kivi_from_host<P: AsRef<[u8]> + Sync>(
        &self,
        kind: usize,
        host_pages: &[P],
        dst_pt: &[u32],
        dst_wrap: u32,
        src_off: usize,
        dst_off: usize,
        len: usize,
        dst_tail: Option<(usize, usize, Option<usize>)>,
    ) {
        if len == 0 {
            return;
        }
        self.gpu.sync();
        let is_swa = kind == 0;
        let fmt = self.kind_fmt(kind);
        let hb = fmt.head_bytes();
        let pb = fmt.page_bytes();
        let k_4b = fmt.k_is_4b(is_swa);
        let v_4b = fmt.v_is_4b(is_swa);
        let half_len = [
            if k_4b { crate::kivi::KIVI4_HALF_BYTES } else { crate::kivi::KIVI3_HALF_BYTES },
            if v_4b { crate::kivi::KIVI4_HALF_BYTES } else { crate::kivi::KIVI3_HALF_BYTES },
        ];
        let half_sub = [0usize, crate::kivi::half_sub_off(1, k_4b)];
        let n_slots = {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("paged pool");
            if is_swa { p.swa.n_slots } else { p.full.n_slots }
        };

        let orig_dst_tail = dst_tail
            .filter(|&(_, prev, _)| prev > 0 && prev % crate::paged::KV_BLK != 0)
            .map(|(s, _, _)| self.read_tail_stream_raw(kind, s));

        let dpg0 = dst_off / crate::paged::KV_BLK;
        let dpg1 = (dst_off + len).div_ceil(crate::paged::KV_BLK);
        let n_dpg = dpg1 - dpg0;
        let stride_bytes = n_slots * pb;
        let mut dst_tail_out: Option<(usize, Vec<u8>)> = dst_tail
            .and_then(|(ds, _, wpg)| wpg.filter(|&p| p >= dpg0 && p < dpg1).map(|_| ds))
            .map(|ds| (ds, vec![0u8; n_slots * crate::kivi::KIVI_TAIL_SLOT_BYTES]));

        let pack_one = |dpg: usize, dst_blk: &mut [u8], mut tail_dst: Option<&mut [u8]>| {
            let row0 = if dpg == dpg0 { dst_off % crate::paged::KV_BLK } else { 0 };
            let row1 = if dpg + 1 == dpg1 {
                let rem = (dst_off + len) % crate::paged::KV_BLK;
                if rem == 0 { crate::paged::KV_BLK } else { rem }
            } else {
                crate::paged::KV_BLK
            };
            let preserve_n = dst_tail
                .filter(|&(_, prev, _)| prev > 0 && prev % crate::paged::KV_BLK != 0 && dpg == prev / crate::paged::KV_BLK)
                .map_or(0, |(_, prev, _)| prev % crate::paged::KV_BLK);

            for s in 0..n_slots {
                for which in 0..2usize {
                    let is_4b = if which == 0 { k_4b } else { v_4b };
                    for g in 0..NKV {
                        let mut mat = [[0.0f32; HD]; crate::paged::KV_BLK];
                        let mut written = [false; crate::paged::KV_BLK];
                        let mut first_w: Option<usize> = None;
                        if preserve_n > 0 {
                            let ot = orig_dst_tail.as_ref().unwrap();
                            let tbase = (s * 2 * NKV + which * NKV + g) * crate::kivi::KIVI_TAIL_HEAD_BYTES;
                            for r in 0..preserve_n {
                                crate::kvrec::row_to_f32(&ot[tbase + r * HD..tbase + (r + 1) * HD], 1, &mut mat[r]);
                                written[r] = true;
                                if first_w.is_none() { first_w = Some(r); }
                            }
                        }
                        let mut cached_spg: Option<usize> = None;
                        let mut hdr_lo = [0.0f32; HD];
                        let mut hdr_step = [0.0f32; HD];
                        for doff in row0..row1 {
                            let sp = src_off + (dpg * crate::paged::KV_BLK + doff - dst_off);
                            let spg = sp / crate::paged::KV_BLK;
                            let sblk = host_pages[spg].as_ref();
                            let hoff = s * pb + g * hb + half_sub[which];
                            let hslice = &sblk[hoff..hoff + half_len[which]];
                            if cached_spg != Some(spg) {
                                let (lo, step) = crate::kivi::decode_half_header(hslice, is_4b);
                                hdr_lo = lo;
                                hdr_step = step;
                                cached_spg = Some(spg);
                            }
                            crate::kivi::unpack_row_with_header(hslice, is_4b, sp % crate::paged::KV_BLK, &hdr_lo, &hdr_step, &mut mat[doff]);
                            written[doff] = true;
                            if first_w.is_none() { first_w = Some(doff); }
                        }
                        if let Some(fw) = first_w {
                            let fill = mat[fw];
                            for r in 0..crate::paged::KV_BLK {
                                if !written[r] { mat[r] = fill; }
                            }
                        }
                        let dhoff = s * pb + g * hb + half_sub[which];
                        crate::kivi::pack_half_block(&mat, is_4b, &mut dst_blk[dhoff..dhoff + half_len[which]]);
                        if let Some(ref mut dt) = tail_dst {
                            let tbase = (s * 2 * NKV + which * NKV + g) * crate::kivi::KIVI_TAIL_HEAD_BYTES;
                            for r in 0..crate::paged::KV_BLK {
                                if written[r] {
                                    crate::kvrec::f32_to_row(&mat[r], 1, &mut dt[tbase + r * HD..tbase + (r + 1) * HD]);
                                }
                            }
                        }
                    }
                }
            }
        };

        let write_tail_pg = dst_tail.and_then(|(_, _, wpg)| wpg);
        let n_threads = if n_dpg <= 4 {
            1
        } else {
            std::thread::available_parallelism().map_or(4, |n| n.get().clamp(1, 8)).min(n_dpg)
        };
        if n_threads == 1 {
            let mut dst_blk = vec![0u8; stride_bytes];
            for dpg in dpg0..dpg1 {
                let tail_slice = if write_tail_pg == Some(dpg) {
                    dst_tail_out.as_mut().map(|(_, v)| v.as_mut_slice())
                } else {
                    None
                };
                pack_one(dpg, &mut dst_blk, tail_slice);
                let dpid = dst_pt[crate::paged::table_index(dpg, dst_wrap)];
                assert_ne!(dpid, crate::paged::INVALID, "kivi host reloc: unmapped destination page {dpg}");
                self.write_page_all_slots_raw(kind, dpid, &dst_blk);
            }
        } else {
            const BATCH: usize = 512;
            let mut batch_buf = vec![0u8; BATCH.min(n_dpg) * stride_bytes];
            let mut off = 0usize;
            while off < n_dpg {
                let cnt = (n_dpg - off).min(BATCH);
                let cur_buf = &mut batch_buf[..cnt * stride_bytes];
                let dpg_start = dpg0 + off;
                let per_t = cnt.div_ceil(n_threads);
                std::thread::scope(|sc| {
                    let mut rem: &mut [u8] = cur_buf;
                    let mut local = 0usize;
                    while local < cnt {
                        let take = (cnt - local).min(per_t);
                        let (chunk, rest) = rem.split_at_mut(take * stride_bytes);
                        rem = rest;
                        let base_dpg = dpg_start + local;
                        sc.spawn(move || {
                            for i in 0..take {
                                let dpg = base_dpg + i;
                                if write_tail_pg != Some(dpg) {
                                    pack_one(dpg, &mut chunk[i * stride_bytes..(i + 1) * stride_bytes], None);
                                }
                            }
                        });
                        local += take;
                    }
                });
                if let Some(wpg) = write_tail_pg {
                    if wpg >= dpg_start && wpg < dpg_start + cnt {
                        let i = wpg - dpg_start;
                        let tail_slice = dst_tail_out.as_mut().map(|(_, v)| v.as_mut_slice());
                        pack_one(wpg, &mut cur_buf[i * stride_bytes..(i + 1) * stride_bytes], tail_slice);
                    }
                }
                for i in 0..cnt {
                    let dpg = dpg_start + i;
                    let dpid = dst_pt[crate::paged::table_index(dpg, dst_wrap)];
                    assert_ne!(dpid, crate::paged::INVALID, "kivi host reloc: unmapped destination page {dpg}");
                    self.write_page_all_slots_raw(kind, dpid, &cur_buf[i * stride_bytes..(i + 1) * stride_bytes]);
                }
                off += cnt;
            }
        }
        if let Some((ds, dt)) = dst_tail_out {
            self.write_tail_stream_raw(kind, ds, &dt);
        }
    }
    /// Persist stream `seq`'s paged KV cache to `path` (see `crate::kvcache_disk::save_stream`).
    pub fn save_disk_cache(
        &self,
        seq: usize,
        path: &std::path::Path,
        toks: &[u32],
        opts: crate::kvcache_disk::SaveOpts,
    ) -> std::io::Result<crate::kvcache_disk::SaveStats> {
        crate::kvcache_disk::save_stream(self, seq, path, toks, opts)
    }
    /// Load a persisted paged KV cache into stream `seq` with exact full-slot paste + SWA bounded replay.
    pub fn load_disk_cache(
        &self,
        seq: usize,
        path: &std::path::Path,
        opts: crate::kvcache_disk::LoadCacheOpts,
    ) -> std::io::Result<(Vec<u32>, crate::kvcache_disk::LoadStats)> {
        crate::kvcache_disk::load_stream(self, seq, path, opts)
    }
    /// Apply SCR (Suffix Cache Reuse) & arbitrary NoPE chunk relocation on stream `seq`.
    pub fn scr_apply(
        &self,
        seq: usize,
        old_toks: &[u32],
        new_toks: &[u32],
        cfg: crate::scr::ScrConfig,
    ) -> crate::scr::ScrStats {
        crate::scr::apply_scr(self, seq, old_toks, new_toks, cfg)
    }

    /// Raw page-to-page byte copy across every slot of `kind` (`k_page_copy`, works identically for
    /// fp16 and `--kv8` without re-quantizing). Used by COW before writing into a shared page.
    pub(super) fn paged_page_copy(&self, e: &Enc, kind: usize, src: u32, dst: u32) {
        let (n_pages, n_slots) = {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("paged page copy without a pool");
            let class = if kind == 0 { &p.swa } else { &p.full };
            e.buf(&class.buf, 0, 3);
            (class.n_pages as u32, class.n_slots)
        };
        let is_kivi = self.kind_kivi(kind);
        let a = PageCopyArgs {
            n_pages, src, dst,
            pad: if is_kivi { self.kind_fmt(kind).head_bytes() as u32 } else { 0 },
        };
        if is_kivi {
            self.go(e, C_KVPREP, "k_kivi_page_copy", &a, (n_slots, NKV, 1), 256);
        } else {
            self.go(e, C_KVPREP, "k_page_copy", &a, (n_slots, 2 * NKV, 1), 128);
        }
        e.buf(&self.kv_swa.borrow(), 0, 3);
    }

    /// The checkpoint's padding token (`tokenizer.ggml.padding_token_id`, validated at load with no
    /// fallback): what a page-aligned latent step, `Step::Pad`, or published context pads with.
    pub fn pad_token(&self) -> u32 {
        self.pad_tok
    }

    /// Unmap whole pages covering `[at, at + remove)` from stream `seq` (both SWA and full-attention
    /// page tables), freeing unshared physical pages and syncing both device parity tables.
    /// The stream's logical frontier `n_pos` does not move; subsequent prefill/decode/Quest reads
    /// attend only the remaining mapped pages (hole-free). Returns the number of unmapped entries.
    pub fn forget(&self, seq: usize, at: usize, remove: usize) -> usize {
        assert!(self.paged_decode(), "Engine::forget requires paged K/V");
        self.assert_stream(seq);
        self.gpu.sync();
        let freed = {
            let mut pg = self.paged.borrow_mut();
            pg.as_mut().expect("paged pool").forget(seq, at, remove)
        };
        self.sync_stream_tables(seq);
        freed
    }

    /// Assert the loaded model has no RoPE (`rope.dimension_count == 0`) before any page sharing or
    /// NoPE full-slot relocation/assembly.
    pub fn assert_nope(&self, what: &str) {
        assert_eq!(self.rope_dim, 0,
            "{what} requires a NoPE model (rope.dimension_count == 0), got {}", self.rope_dim);
    }

    /// Snapshot one stream's 48-slot conv seam (`N_SLOT * NCH * 3 * 4` = 3.66 MiB). GPU idle.
    pub fn snapshot_stream_cs(&self, seq: usize) -> Vec<u8> {
        self.assert_stream(seq);
        let bytes = CS_SEQ * 4;
        self.cs.read_range::<u8>(seq * bytes, bytes)
    }

    /// Restore one stream's 48-slot conv seam from a snapshot. GPU idle.
    pub fn restore_stream_cs(&self, seq: usize, data: &[u8]) {
        self.assert_stream(seq);
        let bytes = CS_SEQ * 4;
        assert_eq!(data.len(), bytes, "conv-state snapshot width mismatch");
        self.cs.write_range::<u8>(seq * bytes, data);
    }

    /// Flush all live page-table mappings of `seq` to both device step-parity tables. GPU idle.
    pub fn sync_stream_tables(&self, seq: usize) {
        if !self.paged_mode { return; }
        {
            let mut pg = self.paged.borrow_mut();
            let Some(p) = pg.as_mut() else { return };
            p.seqs[seq].swa.mark_all();
            p.seqs[seq].full.mark_all();
        }
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        self.paged_write_dirty(&e, seq, 0);
        self.paged_write_dirty(&e, seq, 1);
        e.unbind(3);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        if self.sparse_on() {
            let n_pos = self.paged.borrow().as_ref().map_or(0, |p| p.seqs[seq].n_pos);
            let done_pages = n_pos / crate::paged::KV_BLK;
            self.summarize_full_pages(seq, done_pages, n_pos);
        }
    }

    /// Phase 3d NoPE full-slot assembly: map an arbitrary ordered slice of live full-attention
    /// physical page IDs into `dst_seq`'s full-attention table (`0..full_pids.len()`), incrementing
    /// refcounts with zero page copies. Valid because global attention is NoPE (`rope_dim == 0`).
    pub fn assemble_full_pages(&self, dst_seq: usize, full_pids: &[u32]) {
        self.assert_nope("NoPE full-slot page assembly");
        assert!(self.paged_mode, "NoPE full-slot assembly requires paged KV");
        assert!(dst_seq < self.streams);
        self.gpu.sync();
        {
            let mut pg = self.paged.borrow_mut();
            let p = pg.as_mut().expect("paged pool");
            for (logical_page, &pid) in full_pids.iter().enumerate() {
                p.share_page(dst_seq, 1, logical_page, pid);
            }
        }
        self.sync_stream_tables(dst_seq);
    }

    /// Initialize one stream's SplitMix64 RNG state on the GPU (matches `Sampler::new`).
    pub fn set_stream_rng(&self, seq: usize, seed: u64) {
        self.assert_stream(seq);
        let st = seed ^ 0x9E37_79B9_7F4A_7C15;
        self.rng.write_range::<u64>(seq * 8, &[st]);
    }

    /// Trailing compact output slot offset in `toks` (`B` emitted tokens written together per batch step).
    pub(crate) fn compact_tok_off(&self) -> usize { self.streams * (self.max_ctx + 8) }

    /// Read `n` emitted tokens from the compact trailing slice of `toks` in one small D2H transfer.
    pub fn read_compact_tokens(&self, n: usize) -> Vec<u32> {
        assert!(n <= crate::specdec::SPEC_MAX_VERIFY_WIDE.max(MAX_BATCH).max(self.streams));
        let off = self.compact_tok_off();
        let raw = self.toks.read_range::<i32>(off * 4, n);
        raw.into_iter().map(|v| v as u32).collect()
    }

    /// allocate the page this step starts (if any), COW any shared page about to be written, retire
    /// the page that fell out of the ring, and write the entries the step's parity table has not
    /// seen yet. Called once per decode step, before any layer runs.
    pub(super) fn paged_step_prepare(&self, e: &Enc, seq: usize, pos: usize) {
        let copies = {
            let mut pg = self.paged.borrow_mut();
            match pg.as_mut() { Some(p) => p.prepare_cow(seq, pos), None => return }
        };
        for kind in 0..2 {
            if let Some((src, dst)) = copies[kind] {
                self.paged_page_copy(e, kind, src, dst);
            }
        }
        self.paged_write_dirty(e, seq, pos & 1);
    }

    /// (pages per slot, slot index among its kind) of a paged layer
    pub(super) fn paged_geometry(&self, swa: bool, slot: usize) -> (u32, u32) {
        let pg = self.paged.borrow();
        let p = pg.as_ref().expect("paged kernel without a page pool");
        let n = if swa { p.swa.n_pages } else { p.full.n_pages };
        (n as u32, self.slot_kind[slot].1 as u32)
    }

    /// conv-state offset of (stream, slot) in floats: the pool is `[stream][slot][NCH][3]`
    pub fn cs_off(&self, seq: usize, slot: usize) -> u32 {
        self.assert_stream(seq);
        let cs = self.paged.borrow().as_ref().map_or(seq, |p| p.seqs[seq].cs);
        ((cs * N_SLOT + slot) * NCH * 3) as u32
    }

    /// bind a paged layer's pool (slot 3) and the page table of this step's parity (slot 8)
    pub(super) fn bind_paged(&self, e: &Enc, seq: usize, swa: bool, parity: usize) {
        let pg = self.paged.borrow();
        let p = pg.as_ref().expect("paged decode without a pool");
        let (class, table) = if swa { (&p.swa, &p.seqs[seq].swa) } else { (&p.full, &p.seqs[seq].full) };
        e.buf(&class.buf, 0, 3);
        e.buf(&p.tables[parity], table.off * 4, 8);
    }

    /// Give the batch arena back (the decode arena and the last logits stay). Nothing may be in flight on the GPU.
    pub fn release_batch(&self) {
        if self.ba.get().cap == 0 { return; }
        self.realloc_act(self.ar.total as usize * 4);
        self.ba.set(BArena::default());
    }
    pub(super) fn realloc_act(&self, bytes: usize) {
        // Save the small (~4 MiB) decode prefix to host RAM and free the old arena BEFORE
        // allocating the new one so growing BArena never transiently double-allocates VRAM.
        let keep = self.ar.total as usize * 4;
        let mut saved = vec![0u8; keep];
        unsafe {
            std::ptr::copy_nonoverlapping(self.act.borrow().contents().as_ptr() as *const u8, saved.as_mut_ptr(), keep);
        }
        *self.act.borrow_mut() = self.gpu.buffer(64);
        let nb = self.gpu.buffer(bytes);
        unsafe {
            std::ptr::copy_nonoverlapping(saved.as_ptr(), nb.contents().as_ptr() as *mut u8, keep);
        }
        *self.act.borrow_mut() = nb;
    }
    /// bytes of GPU working memory besides the weights: (K/V cache, activations incl. the prefill and
    /// batched decode arenas if allocated)
    pub fn mem(&self) -> (usize, usize) { (self.kv_bytes(), self.act.borrow().length() + self.batch_bytes()) }

    // ======================================================================== disk tier of the K/V cache (--kv-disk)
    /// a disk tier is active: the dense rings' streaming half, or the paged cache's spilled pages
    pub fn tier_on(&self) -> bool { self.dense_tier_on() || self.pg_tier_on() }
    /// the dense `--kv-disk` tier (position rings streaming from a file)
    pub fn dense_tier_on(&self) -> bool { self.tier.as_ref().is_some_and(|t| t.on.get()) }
    pub(super) fn kind_bufs(&self, kind: usize) -> (&RefCell<Buf>, &Cell<usize>, usize) {
        if kind == 0 { (&self.kv_swa, &self.swa_cap, self.kv_n_swa) } else { (&self.kv_full, &self.full_cap, self.kv_n_full) }
    }
    /// what the cache would hold in memory for `n` positions without the tier, bytes
    /// bytes of one K/V record (one position of one slot, K then V)
    pub(super) fn rec(&self) -> usize { REC_ELEMS * self.kvb }
    pub fn kv_exact_bytes(&self, n: usize) -> usize {
        if self.paged_decode() { return self.pg_exact_bytes(); }
        (self.kv_n_swa * n.min(EXT) + self.kv_n_full * n) * self.rec()
    }
    /// bytes of the cache that are on disk only (read back for every token)
    pub fn kv_disk_bytes(&self, n: usize) -> usize {
        if let Some(l) = self.pg_disk_layout() {
            return l.disk_bytes(self.kv_n_full);
        }
        let Some(t) = &self.tier else { return 0 };
        if !t.on.get() { return 0; }
        let cold = |kind: usize, w0: usize| t.lo[kind].get().saturating_sub(w0);
        (self.kv_n_swa * cold(0, n.saturating_sub(EXT)) + self.kv_n_full * cold(1, 0)) * self.rec()
    }
    /// (bytes read from the K/V file, time spent reading) since the engine was loaded
    pub fn tier_io(&self) -> (u64, std::time::Duration) {
        if let Some(d) = self.pgd().as_ref() { return (d.read_bytes.get(), d.read_time.get()); }
        self.tier.as_ref().map_or((0, Default::default()), |t| (t.read_bytes.get(), t.read_time.get()))
    }
    /// hot ring sizes (positions) and staging bytes for a context of `n` positions: together at most half of what the
    /// cache would take in memory
    pub(super) fn tier_targets(&self, n: usize) -> (usize, usize, usize) {
        let c = self.kv_exact_bytes(n);
        // staging: two halves, each at least one split of the longest attention (see `step`)
        let rec = self.rec();
        let s = (((c / 16) >> 20).clamp(2, 32) << 20).max(2 * Self::split_kps(n) * rec);
        let hot = (c / 2).saturating_sub(s);
        ((n.min(EXT) * hot / c / 64 * 64).max(64), (n * hot / c / 64 * 64).max(64), s)
    }
    pub(super) fn tier_foff(&self, kind: usize, i: usize, p: usize) -> u64 {
        ((if kind == 0 { i * EXT + p % EXT } else { self.kv_n_swa * EXT + i * self.max_ctx + p }) * self.rec()) as u64
    }
    /// keys per split of a decode attention over `nk` keys (the same division with and without the disk tier, so both sum
    /// the same keys in the same order)
    pub(super) fn split_kps(nk: usize) -> usize { KPS_CHUNK * nk.div_ceil(KPS_CHUNK * SPLITS).max(nk.div_ceil(KPS_CHUNK * MAX_SPLIT)) }
    /// file pieces (offset, positions) that hold positions [a, b) of a slot, in position order (a sliding-window slot's
    /// file is a ring of one window)
    pub(super) fn tier_pieces(&self, kind: usize, i: usize, a: usize, b: usize) -> Vec<(u64, usize)> {
        let mut v = Vec::new();
        let mut p = a;
        while p < b { let e = if kind == 0 { b.min((p / EXT + 1) * EXT) } else { b }; v.push((self.tier_foff(kind, i, p), e - p)); p = e; }
        v
    }
    /// copy one position (16 rows of HD values, `kvb` bytes each) between two cache buffers / between a cache buffer and a file record
    unsafe fn rows_copy(w: usize, src: *const u8, i: usize, cap_s: usize, idx_s: usize, dst: *mut u8, cap_d: usize, idx_d: usize) {
        for r in 0..2 * NKV { std::ptr::copy_nonoverlapping(src.add(((i * 2 * NKV + r) * cap_s + idx_s) * w), dst.add(((i * 2 * NKV + r) * cap_d + idx_d) * w), w); }
    }
    unsafe fn rows_to_rec(w: usize, src: *const u8, i: usize, cap: usize, idx: usize, rec: *mut u8) {
        for r in 0..2 * NKV { std::ptr::copy_nonoverlapping(src.add(((i * 2 * NKV + r) * cap + idx) * w), rec.add(r * w), w); }
    }
    unsafe fn rec_to_rows(w: usize, rec: *const u8, dst: *mut u8, i: usize, cap: usize, idx: usize) {
        for r in 0..2 * NKV { std::ptr::copy_nonoverlapping(rec.add(r * w), dst.add(((i * 2 * NKV + r) * cap + idx) * w), w); }
    }
    /// write positions [a, b) of every slot of a kind to the file; `idx(p)` is where position p sits in the kind's buffer now
    pub(super) fn tier_write(&self, kind: usize, a: usize, b: usize, idx: impl Fn(usize) -> usize) {
        if a >= b { return; }
        let t = self.tier.as_ref().unwrap();
        let (buf, capc, nsl) = self.kind_bufs(kind);
        let (src, cap) = (buf.borrow().contents().as_ptr() as *const u8, capc.get());
        let rec = self.rec();
        let mut recs = vec![0u8; (b - a).min(2048) * rec];
        for i in 0..nsl {
            let mut p = a;
            while p < b {
                let e = b.min(p + 2048);
                for q in p..e { unsafe { Self::rows_to_rec(HD * self.kvb, src, i, cap, idx(q), recs.as_mut_ptr().add((q - p) * rec)); } }
                let mut o = 0;
                for (off, n) in self.tier_pieces(kind, i, p, e) { t.file.write_all_at(&recs[o..o + n * rec], off).expect("write the K/V file"); o += n * rec; }
                p = e;
            }
        }
    }
    /// read file pieces (offset, bytes, destination) into memory, several at a time (uncached reads; large pieces are split)
    pub(super) fn tier_read(&self, jobs: &[(u64, usize, *mut u8)]) {
        let t = self.tier.as_ref().unwrap();
        let t0 = std::time::Instant::now();
        let piece = TIER_PIECE;
        let nthreads = TIER_THREADS;
        let mut parts: Vec<(u64, usize, usize)> = Vec::new();        // (file offset, bytes, destination address)
        for &(off, bytes, dst) in jobs {
            let mut o = 0;
            while o < bytes { let n = (bytes - o).min(piece); parts.push((off + o as u64, n, dst as usize + o)); o += n; }
        }
        let total: usize = parts.iter().map(|p| p.1).sum();
        let file = &t.file;
        let read = |&(off, n, dst): &(u64, usize, usize)| {
            let sl = unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, n) };
            file.read_exact_at(sl, off).expect("read the K/V file");
        };
        if parts.len() <= 1 { parts.iter().for_each(read); }
        else {
            let next = std::sync::atomic::AtomicUsize::new(0);
            let (parts, next, read) = (&parts, &next, &read);
            std::thread::scope(|sc| {
                for _ in 0..parts.len().min(nthreads) {
                    sc.spawn(move || loop {
                        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if k >= parts.len() { break; }
                        read(&parts[k]);
                    });
                }
            });
        }
        t.read_bytes.set(t.read_bytes.get() + total as u64);
        t.read_time.set(t.read_time.get() + t0.elapsed());
    }
    pub(super) fn tier_wait(&self) {
        let t = self.tier.as_ref().unwrap();
        for p in t.pending.borrow_mut().iter_mut() { if let Some(cb) = p.take() { cb.waitUntilCompleted(); } }
    }
    /// Start keeping only the newest positions in memory: `n` positions are cached, in the normal layout. GPU idle.
    pub(super) fn tier_enter(&self, n: usize) {
        if self.paged_mode { return self.pg_enter(n); }
        let t = self.tier.as_ref().unwrap();
        if t.on.get() || n < t.min_n { return; }
        let (hs, hf, s) = self.tier_targets(n);
        for (kind, h) in [(0usize, hs), (1usize, hf)] {
            let (buf, capc, nsl) = self.kind_bufs(kind);
            let old_cap = capc.get();
            let h = h.min(n);
            let (first, lo) = (if kind == 0 { n.saturating_sub(EXT) } else { 0 }, n - h.min(n));
            let idx_old = |p: usize| if kind == 0 { p % old_cap } else { p };
            // the file runs one split ahead of the hot ring's start, so a split boundary always lies where both have the keys
            let cold = (lo + Self::split_kps(n + 1 - first) + 64).min(n);
            self.tier_write(kind, first.max(t.filed[kind].get()), cold, idx_old);
            t.filed[kind].set(cold.max(t.filed[kind].get()));
            let nb = self.gpu.buffer(nsl * 2 * NKV * h * HD * self.kvb);
            unsafe {
                let (src, dst) = (buf.borrow().contents().as_ptr() as *const u8, nb.contents().as_ptr() as *mut u8);
                for i in 0..nsl { for p in lo.max(first)..n { Self::rows_copy(HD * self.kvb, src, i, old_cap, idx_old(p), dst, h, p % h); } }
            }
            *buf.borrow_mut() = nb;
            capc.set(h);
            t.lo[kind].set(lo); t.cold[kind].set(cold);
        }
        *t.stg.borrow_mut() = self.gpu.buffer(s);
        t.half.set(0); t.loaded.set(usize::MAX);
        t.on.set(true);
        t.next.set(n + 64);
    }
    /// Bring the whole cache back into memory in the normal layout (a prefill attends through it directly). GPU idle.
    pub fn tier_leave(&self, n: usize) {
        if self.paged_mode { return self.pg_merge(); }
        let Some(t) = &self.tier else { return };
        if !t.on.get() { return; }
        self.tier_wait();
        for kind in 0..2 {
            let (buf, capc, nsl) = self.kind_bufs(kind);
            let (h, lo) = (capc.get(), t.lo[kind].get());
            let first = if kind == 0 { n.saturating_sub(EXT) } else { 0 };
            let cap = if kind == 0 { (n.min(EXT).div_ceil(64) * 64).clamp(KV_CAP0, EXT) } else { (n.div_ceil(64) * 64).clamp(KV_CAP0, self.max_ctx) };
            let idx_new = |p: usize| if kind == 0 { p % cap } else { p };
            let nb = self.gpu.buffer(nsl * 2 * NKV * cap * HD * self.kvb);
            let (src, dst) = (buf.borrow().contents().as_ptr() as *const u8, nb.contents().as_ptr() as *mut u8);
            let rec = self.rec();
            let mut recs = vec![0u8; 2048 * rec];
            let rp = recs.as_mut_ptr();
            let cold_end = lo.max(first).min(n);
            for i in 0..nsl {
                let mut p = first;
                while p < cold_end {
                    let e = cold_end.min(p + 2048);
                    let mut o = 0;
                    let mut jobs: Vec<(u64, usize, *mut u8)> = Vec::new();
                    for (off, k) in self.tier_pieces(kind, i, p, e) { jobs.push((off, k * rec, unsafe { rp.add(o) })); o += k * rec; }
                    self.tier_read(&jobs);
                    for q in p..e { unsafe { Self::rec_to_rows(HD * self.kvb, rp.add((q - p) * rec), dst, i, cap, idx_new(q)); } }
                    p = e;
                }
                for q in cold_end..n { unsafe { Self::rows_copy(HD * self.kvb, src, i, h, q % h, dst, cap, idx_new(q)); } }
            }
            drop(recs);
            *buf.borrow_mut() = nb;
            capc.set(cap);
        }
        *t.stg.borrow_mut() = self.gpu.buffer(16384);
        t.on.set(false);
    }
    /// forget the cache (a new session)
    pub(super) fn tier_reset(&self) {
        if self.paged_mode { return self.pg_merge(); }
        let Some(t) = &self.tier else { return };
        t.filed[0].set(0); t.filed[1].set(0);
        if !t.on.get() { return; }
        self.tier_wait();
        for kind in 0..2 {
            let (buf, capc, nsl) = self.kind_bufs(kind);
            *buf.borrow_mut() = self.gpu.buffer(nsl * 2 * NKV * KV_CAP0 * HD * self.kvb);
            capc.set(KV_CAP0);
        }
        *t.stg.borrow_mut() = self.gpu.buffer(16384);
        t.on.set(false);
    }
    /// Make room for the step at `pos` (positions 0..pos are cached). Nothing may be in flight on the GPU.
    pub fn gen_reserve(&self, pos: usize) {
        // paged: every page the context can reach was allocated at load, so growth is a capacity check -
        // except that --kv-disk swaps the pool for one that only holds the pages that stay resident
        if self.paged_decode() {
            assert!(pos < self.max_ctx, "context full ({} tokens)", self.max_ctx);
            if !self.pg_tier_on() { self.pg_enter(pos); }
            return;
        }
        let Some(t) = &self.tier else { self.reserve(pos + 1, true); return };
        if !t.on.get() { self.tier_enter(pos); }
        if !t.on.get() { self.reserve(pos + 1, true); return; }
        // the hot rings follow the context so memory stays at half of the cache
        self.tier_wait();
        let (hs, hf, s) = self.tier_targets(pos + 1);
        for (kind, h) in [(0usize, hs), (1usize, hf)] {
            let (buf, capc, nsl) = self.kind_bufs(kind);
            let cap = capc.get();
            if h < cap + 64 { continue; }
            let nb = self.gpu.buffer(nsl * 2 * NKV * h * HD * self.kvb);
            unsafe {
                let (src, dst) = (buf.borrow().contents().as_ptr() as *const u8, nb.contents().as_ptr() as *mut u8);
                for i in 0..nsl { for p in t.lo[kind].get()..pos { Self::rows_copy(HD * self.kvb, src, i, cap, p % cap, dst, h, p % h); } }
            }
            *buf.borrow_mut() = nb;
            capc.set(h);
        }
        if s > t.stg.borrow().length() { *t.stg.borrow_mut() = self.gpu.buffer(s); t.half.set(0); }
        t.next.set(pos + 64);
    }
    /// One decode step, committed: returns the command buffer whose completion means the step is done.
    pub fn step(&self, pos: usize, logits: bool, argmax: bool) -> CmdBuf { self.step_on(0, pos, logits, argmax) }
    pub fn step_on(&self, seq: usize, pos: usize, logits: bool, argmax: bool) -> CmdBuf {
        assert!(!self.tier_on() || seq == 0, "--kv-disk is a single-stream K/V cache");
        if self.pg_tier_on() { return self.pg_step_on(seq, pos, logits, argmax); }
        if self.sparse_on() {
            return self.sparse_step_on(seq, pos, logits, argmax);
        }
        if self.lazy_loop_cd_on(logits) {
            return self.step_lazy_on(seq, pos, argmax);
        }
        let cb = self.gpu.cmd();
        if !self.tier_on() { self.encode_step_on(seq, &cb, pos, logits, argmax); cb.commit(); return cb; }
        let t = self.tier.as_ref().unwrap();
        // Rows this step overwrites go to the file first - in fact one split earlier than that (and in batches of 16), so the
        // keys around the hot ring's start are in both places. Rows older than 32 steps are final (2 steps are in flight).
        for kind in 0..2 {
            let (_, capc, _) = self.kind_bufs(kind);
            let cap = capc.get();
            let need = (pos + 1).saturating_sub(cap);
            let lo = t.lo[kind].get().max(need);
            let done = pos.saturating_sub(32);
            let want = (lo + Self::split_kps(if kind == 0 { (pos + 1).min(EXT) } else { pos + 1 })).min(done).max(need);
            if t.cold[kind].get() < want {
                let upto = (want + 15).min(done).max(want);
                self.tier_write(kind, t.cold[kind].get().max(t.filed[kind].get()), upto, |p| p % cap);
                t.cold[kind].set(upto);
                t.filed[kind].set(upto.max(t.filed[kind].get()));
            }
            t.lo[kind].set(lo);
        }
        // Plan this step's file reads: per layer execution the splits older than its hot ring, packed into staging halves.
        // The layer's keys are divided into splits exactly as without the tier (same kps from the window start); the file
        // supplies whole splits up to a boundary b that the hot ring also reaches, so every split sums the same keys in the
        // same order as the in-memory path and the results are bit-identical.
        let rec = self.rec();
        let half_recs = t.stg.borrow().length() / 2 / rec;
        let (mut plan, mut execs) = (Vec::new(), Vec::new());
        let (mut round, mut room) = (0usize, half_recs);
        let order = tier_exec_order(logits && self.loop_cd.get() != 0.0, self.loop_cd_pass.get());
        for (exec, &slot) in order.iter().enumerate() {
            let (swa, i) = self.slot_kind[slot];
            let kind = if swa { 0 } else { 1 };
            let w0 = if swa { (pos + 1).saturating_sub(EXT) } else { 0 };
            let lo = t.lo[kind].get().max(w0);
            let nk = pos + 1 - w0;
            let kps = Self::split_kps(nk);
            let b = w0 + (lo - w0).div_ceil(kps) * kps;
            if b <= pos && b <= t.cold[kind].get().max(w0) && kps <= half_recs {
                let (mut c, mut sp) = (w0, 0usize);
                while c < b {
                    if room < kps { round += 1; room = half_recs; }
                    let ns = (room / kps).min((b - c) / kps);
                    plan.push(Chunk { exec, kind, i, c0: c, c1: c + ns * kps, round, off: (half_recs - room) * rec, sp0: sp, ns, kps });
                    c += ns * kps; sp += ns; room -= ns * kps;
                }
                let nsplit = nk.div_ceil(kps);
                execs.push(ExecPlan { b, kps, nsplit, sp0: sp, ns: nsplit - sp });
            } else {
                // (tiny hot rings in tests) no common boundary: divide the file part and the hot part separately - the same
                // keys, summed in a different grouping
                if lo > w0 && !t.unaligned.replace(true) { eprintln!("[inkling] --kv-disk: hot ring shorter than a split, sums are grouped differently from the in-memory path"); }
                let spl = |nk: usize| { let kps = KPS_CHUNK * nk.div_ceil(KPS_CHUNK * SPLITS); (kps, nk.div_ceil(kps)) };
                let (mut c, mut sp) = (w0, 0usize);
                while c < lo {
                    if room < (lo - c).min(64) { round += 1; room = half_recs; }
                    let n = room.min(lo - c);
                    let (kps, ns) = spl(n);
                    plan.push(Chunk { exec, kind, i, c0: c, c1: c + n, round, off: (half_recs - room) * rec, sp0: sp, ns, kps });
                    c += n; sp += ns; room -= n;
                }
                let (kps, ns) = spl(pos + 1 - lo);
                assert!(sp + ns <= MAX_SPLIT, "too many K/V file chunks for one layer");
                execs.push(ExecPlan { b: lo, kps, nsplit: sp + ns, sp0: sp, ns });
            }
        }
        *t.execs.borrow_mut() = execs;
        *t.plan.borrow_mut() = plan;
        t.loaded.set(usize::MAX);
        let mut cx = Cx { e: Enc::new(&cb), cb: Some(cb) };
        self.encode_step_cx(&mut cx, seq, pos, logits, argmax);
        let Cx { e, cb } = cx;
        e.end();
        let cb = cb.unwrap();
        cb.commit();
        // the next step starts in the other staging half
        let h = t.half.get();
        t.pending.borrow_mut()[h] = Some(cb.clone());
        t.half.set(h ^ 1);
        cb
    }
    /// make the staging round of chunk `k` of the plan available: switch halves if it is a new one and read it from the file
    pub(super) fn tier_load(&self, cx: &mut Cx, k: usize) {
        let t = self.tier.as_ref().unwrap();
        let plan = t.plan.borrow();
        let round = plan[k].round;
        if t.loaded.get() == round { return; }
        if round > 0 {
            // hand the commands written so far to the GPU; they keep reading the half we are leaving
            let ncb = self.gpu.cmd();
            let oe = std::mem::replace(&mut cx.e, Enc::new(&ncb));
            oe.end();
            let ocb = cx.cb.replace(ncb).unwrap();
            ocb.commit();
            let h = t.half.get();
            t.pending.borrow_mut()[h] = Some(ocb);
            t.half.set(h ^ 1);
            self.bind(&cx.e);
        }
        // whatever last used this half must be finished before it is overwritten
        let h = t.half.get();
        let prev = t.pending.borrow_mut()[h].take();
        if let Some(cb) = prev { cb.waitUntilCompleted(); }
        let stg = t.stg.borrow();
        let base = unsafe { (stg.contents().as_ptr() as *mut u8).add(h * (stg.length() / 2)) };
        let mut jobs = Vec::new();
        for c in plan.iter().filter(|c| c.round == round) {
            let mut o = c.off;
            let rec = self.rec();
            for (off, n) in self.tier_pieces(c.kind, c.i, c.c0, c.c1) { jobs.push((off, n * rec, unsafe { base.add(o) })); o += n * rec; }
        }
        self.tier_read(&jobs);
        t.loaded.set(round);
    }

    // ======================================================================== disk tier of the paged cache (--kv-disk with INK_PAGED_KV)
    pub(super) fn pgd(&self) -> std::cell::Ref<'_, Option<PgDiskState>> { self.pgd.borrow() }
    /// the paged disk tier is active: full-attention pages are partly in the file
    pub fn pg_tier_on(&self) -> bool { self.pgd().as_ref().is_some_and(|d| d.on.get()) }
    /// the paged disk tier's layout: pages spilled to the file, pages the pool holds, pages of the
    /// context, one page's bytes per slot and the staging shape
    pub fn pg_disk_layout(&self) -> Option<crate::pgdisk::PgLayout> {
        let d = self.pgd();
        d.as_ref().map(|d| crate::pgdisk::PgLayout {
            spilled_pages: if d.on.get() { d.res_page.get() } else { 0 },
            pool_pages: if d.on.get() { d.hold + 2 } else { d.n_pages_max },
            ctx_pages: d.n_pages_max, page_bytes: d.page_bytes, per_half: d.per_half,
        })
    }
    /// dev/test: raw bytes of one (slot, K|V, group) over the logical positions [p0, p1), in position
    /// order. Reads through whichever layout holds the cache: the dense rings, the dense disk tier's
    /// file, the page pool or the paged disk tier's file. A sliding-window slot holds one window.
    pub fn kv_rows_bytes(&self, slot: usize, which: usize, g: usize, p0: usize, p1: usize) -> Vec<u8> {
        assert!(slot < N_SLOT && which < 2 && g < NKV && p0 <= p1, "K/V row range");
        let w = HD * self.kvb;
        let (swa, i) = self.slot_kind[slot];
        let mut out = Vec::with_capacity((p1 - p0) * w);
        if self.paged_decode() {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("paged cache without a pool");
            let (class, table) = if swa { (&p.swa, &p.seqs[0].swa) } else { (&p.full, &p.seqs[0].full) };
            let dref = self.pgd();
            let spilled = !swa && dref.as_ref().is_some_and(|d| d.on.get());
            let res = dref.as_ref().map_or(0, |d| d.res_page.get());
            if self.slot_kivi(swa) {
                let fmt = if swa { self.swa_fmt } else { self.full_fmt };
                let hb = fmt.head_bytes();
                let k_4b = fmt.k_is_4b(swa);
                let is_4b = if which == 0 { k_4b } else { fmt.v_is_4b(swa) };
                let hlen = if is_4b { crate::kivi::KIVI4_HALF_BYTES } else { crate::kivi::KIVI3_HALF_BYTES };
                let hsub = crate::kivi::half_sub_off(which, k_4b);
                let tail_pos0 = p.seqs[0].n_pos & !(crate::paged::KV_BLK - 1);
                let mut frow = [0.0f32; HD];
                let mut qrow = vec![0u8; w];
                for pos in p0..p1 {
                    if pos >= tail_pos0 {
                        let toff = class.tail_base() + crate::kivi::tail_row_rel_off(class.n_slots, 0, i, which, g, pos - tail_pos0);
                        let raw = class.buf.read_range::<u8>(toff, HD);
                        if self.kvb == 1 {
                            out.extend_from_slice(&raw);
                        } else {
                            crate::kvrec::row_to_f32(&raw, 1, &mut frow);
                            crate::kvrec::f32_to_row(&frow, self.kvb, &mut qrow);
                            out.extend_from_slice(&qrow);
                        }
                    } else {
                        let page = pos / crate::paged::KV_BLK;
                        let off = pos % crate::paged::KV_BLK;
                        let half = if spilled && page < res {
                            let d = dref.as_ref().unwrap();
                            let at = crate::pgdisk::file_off(d.n_pages_max, d.page_bytes, i, page) + (g * hb + hsub) as u64;
                            let mut v = vec![0u8; hlen];
                            d.file.read_exact_at(&mut v, at).expect("read the K/V file");
                            v
                        } else {
                            let idx = table.index_of(page);
                            assert_eq!(table.page_of[idx], page as i64, "logical page {page} of slot {slot} is not mapped");
                            let pid = table.entries[idx];
                            let at = crate::kivi::head_byte_off(class.n_pages, pid, i, g, hb) + hsub;
                            class.buf.read_range::<u8>(at, hlen)
                        };
                        crate::kivi::unpack_row(&half, is_4b, off, &mut frow);
                        crate::kvrec::f32_to_row(&frow, self.kvb, &mut qrow);
                        out.extend_from_slice(&qrow);
                    }
                }
                return out;
            }
            let mut pos = p0;
            while pos < p1 {
                let page = pos / crate::paged::KV_BLK;
                let off = pos % crate::paged::KV_BLK;
                let end = (pos - off + crate::paged::KV_BLK).min(p1);
                let n = end - pos;
                if spilled && page < res {
                    // spilled: the file holds the page block the pool had
                    let d = dref.as_ref().unwrap();
                    let at = crate::pgdisk::file_off(d.n_pages_max, d.page_bytes, i, page)
                        + ((which * NKV + g) * crate::paged::KV_BLK + off) as u64 * w as u64;
                    let mut v = vec![0u8; n * w];
                    d.file.read_exact_at(&mut v, at).expect("read the K/V file");
                    out.extend_from_slice(&v);
                } else {
                    let idx = table.index_of(page);
                    assert_eq!(table.page_of[idx], page as i64, "logical page {page} of slot {slot} is not mapped");
                    let pid = table.entries[idx];
                    out.extend_from_slice(&class.buf.read_range::<u8>(class.row(pid, i, which, g, off) * self.kvb, n * w));
                }
                pos = end;
            }
            return out;
        }
        let (kb, vb, cap) = self.kv_slot(slot);
        let buf = if swa { self.kv_swa.borrow() } else { self.kv_full.borrow() };
        // with the dense tier, positions below the hot ring's start are in the file only
        let kind = if swa { 0 } else { 1 };
        let tiered = self.tier.as_ref().is_some_and(|t| t.on.get());
        let lo = if tiered { self.tier.as_ref().unwrap().lo[kind].get().max(p0) } else { p0 };
        let cold_end = lo.min(p1);
        if cold_end > p0 {
            let t = self.tier.as_ref().unwrap();
            let at = (which * NKV + g) * w;
            for (off, n) in self.tier_pieces(kind, i, p0, cold_end) {
                let mut v = vec![0u8; n * self.rec()];
                t.file.read_exact_at(&mut v, off).unwrap_or_else(|e| panic!("read the K/V file at {off} for kind {kind} slot {i} positions {p0}..{cold_end}: {e}"));
                for r in 0..n { out.extend_from_slice(&v[r * self.rec() + at..r * self.rec() + at + w]); }
            }
        }
        let base = (if which == 0 { kb } else { vb }) as usize + g * cap as usize * HD;
        let mut pos = p0.max(lo);
        assert!(pos >= p1 || p1 - pos <= cap as usize, "K/V row range wider than the hot ring ({cap} positions)");
        while pos < p1 {
            let idx = pos % cap as usize;
            let run = (cap as usize - idx).min(p1 - pos);
            out.extend_from_slice(&buf.read_range::<u8>((base + idx * HD) * self.kvb, run * w));
            pos += run;
        }
        out
    }
    /// dev/test: the K and V bytes of one KV group's `HD` row of (slot, position). Raw record bytes
    /// (fp16: HD halves; kv8: HD bytes with the scale in the first eight), so a difference is a real one.
    pub fn kv_row_bytes(&self, slot: usize, pos: usize, g: usize) -> (Vec<u8>, Vec<u8>) {
        (self.kv_rows_bytes(slot, 0, g, pos, pos + 1), self.kv_rows_bytes(slot, 1, g, pos, pos + 1))
    }
    /// `--kv-disk`'s answer for the paged cache: the pool a resident run would hold
    pub(super) fn pg_exact_bytes(&self) -> usize {
        let (n_swa, n_full) = self.paged_slots();
        crate::paged::pool_bytes_with_fmts(
            self.max_ctx, n_swa, n_full, self.streams,
            crate::paged::swa_pages_for(self.swa_win, self.chunk),
            self.swa_fmt, self.full_fmt, 0,
        )
    }
    /// write pages [from, to) of the full-attention kind to the file and release them. Their rows are
    /// final: the caller only spills pages below `pgdisk::done_page`. GPU may still be reading them (a
    /// concurrent read is fine); the pids go to the back of the free list, so a step in flight cannot
    /// have its page overwritten.
    pub(super) fn pg_spill(&self, from: usize, to: usize) {
        if from >= to { return; }
        let dref = self.pgd();
        let d = dref.as_ref().expect("spill without a disk tier");
        let (pb, np, nsl) = (d.page_bytes, d.n_pages_max, d.n_slots);
        for page in from..to {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("spill without a page pool");
            let (stride, pid) = (p.full.n_pages, p.seqs[0].full.entry(page));
            assert!(p.full.pages.refs(pid) > 0, "spill of an unmapped page {page}");
            for s in 0..nsl {
                let blk = p.full.buf.read_range::<u8>((s * stride + pid as usize) * pb, pb);
                let off = crate::pgdisk::file_off(np, pb, s, page);
                d.file.write_all_at(&blk, off).expect("write the K/V file");
                crate::pgdisk::advise_dontneed(&d.file, off, pb as u64);
            }
            drop(pg);
            let mut pg = self.paged.borrow_mut();
            let p = pg.as_mut().expect("spill without a page pool");
            let pid = p.seqs[0].full.unset(page).expect("spill of a page the table does not map");
            p.full.release(pid);
        }
    }
    /// bring every full-attention page back into memory: a prefill attends through the whole history, and
    /// a fresh session starts from a full pool again. GPU idle.
    pub(super) fn pg_merge(&self) {
        if !self.pg_tier_on() { return; }
        self.gpu.sync();
        let dref = self.pgd();
        let d = dref.as_ref().unwrap();
        let (pb, np, nsl, pages, res) = (d.page_bytes, d.n_pages_max, d.n_slots, d.n_pages_max, d.res_page.get());
        let (n_used, old_pages, tail_bytes) = {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("--kv-disk without a page pool");
            (p.seqs[0].n_pos, p.full.n_pages, p.full.tail_bytes)
        };
        let used = if n_used == 0 { 0 } else { (n_used - 1) / crate::paged::KV_BLK + 1 };
        // the resident run's layout: page p at pid p, everything above the newest page free
        let mut free = crate::paged::PageFreelist::new(pages);
        let nb = self.gpu.buffer(nsl * pages * pb + tail_bytes);
        if tail_bytes > 0 {
            let pg = self.paged.borrow();
            let p = pg.as_ref().unwrap();
            let tail = p.full.buf.read_range::<u8>(p.full.tail_base(), tail_bytes);
            nb.write_range(nsl * pages * pb, &tail);
        }
        for page in 0..used {
            let pid = free.alloc();
            assert_eq!(pid as usize, page);
            if page >= res {
                let src = self.paged.borrow();
                let p = src.as_ref().unwrap();
                let old = p.seqs[0].full.entry(page);
                for s in 0..nsl {
                    let v = p.full.buf.read_range::<u8>((s * old_pages + old as usize) * pb, pb);
                    nb.write_range((s * pages + pid as usize) * pb, &v);
                }
            } else {
                for s in 0..nsl {
                    let mut v = vec![0u8; pb];
                    d.file.read_exact_at(&mut v, crate::pgdisk::file_off(np, pb, s, page)).expect("read the K/V file");
                    nb.write_range((s * pages + pid as usize) * pb, &v);
                }
            }
        }
        let mut pg = self.paged.borrow_mut();
        let p = pg.as_mut().unwrap();
        p.full.set_pool(nb, pages, free);
        for page in 0..used { p.seqs[0].full.set(page, page as u32); }
        p.seqs[0].full.mark_all();
        drop(pg);
        d.res_page.set(0);
        d.on.set(false);
        d.cur.set(None);
    }
    /// Start keeping only the newest pages of the full-attention kind in memory (`n` positions are cached
    /// in the normal layout). GPU idle.
    pub(super) fn pg_enter(&self, n: usize) {
        {
            let dref = self.pgd();
            let Some(d) = dref.as_ref() else { return };
            if d.on.get() || n < TIER_MIN || !self.paged_decode() { return; }
            if d.hold < Self::split_kps(self.max_ctx) / crate::paged::KV_BLK + 1 {
                // rounding the resident floor up to a split would want a page whose rows are not final
                eprintln!("[inkling] --kv-disk: a {}-token context leaves too few pages to tier the paged cache", self.max_ctx);
                return;
            }
        }
        let (res, last) = {
            let dref = self.pgd();
            let d = dref.as_ref().unwrap();
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("--kv-disk without a page pool");
            (crate::pgdisk::resident_floor(n, d.hold, 0, Self::split_kps(n)),
             p.seqs[0].n_pos.saturating_sub(1) / crate::paged::KV_BLK)
        };
        {
            let dref = self.pgd();
            assert!(last + 1 - res <= dref.as_ref().unwrap().hold + 2, "the compact pool cannot hold the resident pages");
        }
        if self.sparse_on() {
            self.summarize_full_pages(0, res.max(n / crate::paged::KV_BLK), n);
        }
        self.pg_spill(0, res);
        // the pool keeps the pages [res, last] at fresh pids in order; a page that stays resident is a
        // raw byte copy per slot, a page below `res` is already in the file
        let dref = self.pgd();
        let d = dref.as_ref().unwrap();
        let (pb, nsl, pool) = (d.page_bytes, d.n_slots, d.hold + 2);
        let (old_pages, tail_bytes) = {
            let pg = self.paged.borrow();
            let p = pg.as_ref().unwrap();
            (p.full.n_pages, p.full.tail_bytes)
        };
        let mut free = crate::paged::PageFreelist::new(pool);
        let nb = self.gpu.buffer(nsl * pool * pb + tail_bytes);
        if tail_bytes > 0 {
            let pg = self.paged.borrow();
            let p = pg.as_ref().unwrap();
            let tail = p.full.buf.read_range::<u8>(p.full.tail_base(), tail_bytes);
            nb.write_range(nsl * pool * pb, &tail);
        }
        for page in res..=last {
            let pid = free.alloc();
            let src = self.paged.borrow();
            let p = src.as_ref().unwrap();
            let old = p.seqs[0].full.entry(page);
            for s in 0..nsl {
                let v = p.full.buf.read_range::<u8>((s * old_pages + old as usize) * pb, pb);
                nb.write_range((s * pool + pid as usize) * pb, &v);
            }
        }
        {
            let mut pg = self.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            p.full.set_pool(nb, pool, free);
            for page in res..=last { p.seqs[0].full.set(page, (page - res) as u32); }
            p.seqs[0].full.mark_all();
        }
        d.res_page.set(res);
        d.on.set(true);
        d.cur.set(None);
        let fmt_tag = match self.full_fmt {
            crate::kivi::KvFmt::Kivi64 => " (kivi64)",
            crate::kivi::KvFmt::Kivi72 => " (kivi72)",
            crate::kivi::KvFmt::Kv8 => " (kv8)",
            crate::kivi::KvFmt::Fp16 => "",
        };
        eprintln!("[inkling] --kv-disk (paged): {} of {} full-attention pages resident, {} in the K/V file ({:.0} MiB of page pool{}, staging {:.0} MiB)",
                  last + 1 - res, d.n_pages_max, res, (nsl * pool * pb) as f64 / 1048576.0,
                  fmt_tag,
                  (2 * d.per_half * pb) as f64 / 1048576.0);
    }
    /// A paged decode step with the disk tier: spill what fell out of the resident window, plan the cold
    /// rounds, encode, and hand back the final command buffer. The step spans several command buffers
    /// because the staging halves are refilled from the file between the dispatches that read them.
    pub(super) fn pg_step_on(&self, seq: usize, pos: usize, logits: bool, argmax: bool) -> CmdBuf {
        assert_eq!(seq, 0, "--kv-disk is a single-stream K/V cache");
        {
            let dref = self.pgd();
            let d = dref.as_ref().expect("paged disk step without a tier");
            let kps = Self::split_kps(pos + 1);            // full-attention slots: every key up to `pos`
            let floor = crate::pgdisk::resident_floor(pos, d.hold, d.res_page.get(), kps);
            assert!(floor >= d.res_page.get(), "the resident floor went back at {pos}");
            assert!(floor * crate::paged::KV_BLK <= pos, "the cold boundary is past the newest key at {pos}");
            if floor > d.res_page.get() {
                drop(dref);
                if self.sparse_on() {
                    self.summarize_full_pages(0, floor.max(pos / crate::paged::KV_BLK), pos);
                }
                self.pg_spill(self.pgd().as_ref().unwrap().res_page.get(), floor);
                let dref = self.pgd();
                dref.as_ref().unwrap().res_page.set(floor);
            } else if self.sparse_on() && pos > 0 && pos % crate::paged::KV_BLK == 0 {
                drop(dref);
                self.summarize_full_pages(0, pos / crate::paged::KV_BLK, pos);
            }
            let dref = self.pgd();
            let d = dref.as_ref().unwrap();
            let b = crate::pgdisk::cold_boundary(floor, kps);
            *d.rounds.borrow_mut() = crate::pgdisk::rounds(b / kps, kps, d.per_half);
            d.boundary.set((b, kps));
            d.cur.set(None);
        }
        let cb = self.gpu.cmd();
        let mut cx = Cx { e: Enc::new(&cb), cb: Some(cb) };
        self.encode_step_cx(&mut cx, seq, pos, logits, argmax);
        let Cx { e, cb } = cx;
        e.end();
        let cb = cb.unwrap();
        cb.commit();
        let dref = self.pgd();
        if let Some(h) = dref.as_ref().unwrap().cur.take() {
            dref.as_ref().unwrap().pending.borrow_mut()[h] = Some(cb.clone());
        }
        cb
    }
    /// Make one cold round's staging half available: hand the queued commands to the GPU, refill the half
    /// from the file with this slot's page blocks and point the cold page table at it.
    pub(super) fn pg_round(&self, cx: &mut Cx, r: crate::pgdisk::Round, slot_i: usize, parity: usize) {
        let dref = self.pgd();
        let d = dref.as_ref().expect("staging without a disk tier");
        let ncb = self.gpu.cmd();
        let oe = std::mem::replace(&mut cx.e, Enc::new(&ncb));
        oe.end();
        let ocb = cx.cb.replace(ncb).unwrap();
        ocb.commit();
        if let Some(h) = d.cur.replace(Some(r.half)) { d.pending.borrow_mut()[h] = Some(ocb); }
        if let Some(cb) = d.pending.borrow_mut()[r.half].take() { cb.waitUntilCompleted(); }
        self.bind(&cx.e);
        let (pb, np, ph) = (d.page_bytes, d.n_pages_max, d.per_half);
        // a slot's consecutive pages are adjacent in the file, so one read fills the half
        let stg = d.stg.borrow();
        let base = unsafe { (stg.dev_ptr() as *mut u8).add(r.half * ph * pb) };
        let bytes = (r.page1 - r.page0) * pb;
        let dst = unsafe { std::slice::from_raw_parts_mut(base, bytes) };
        let t0 = std::time::Instant::now();
        d.file.read_exact_at(dst, crate::pgdisk::file_off(np, pb, slot_i, r.page0)).expect("read the K/V file");
        d.read_bytes.set(d.read_bytes.get() + bytes as u64);
        d.read_time.set(d.read_time.get() + t0.elapsed());
        let pt = d.tabs[parity].dev_ptr() as *mut u32;
        for page in r.page0..r.page1 {
            unsafe { *pt.add(page) = (r.half * ph + page - r.page0) as u32 };
        }
    }

    // ======================================================================== paged sparse full-attention (Quest summaries + disk-tier skipping)
    /// Whether paged sparse full-attention (`--sparse-topk K`) is enabled.
    pub fn sparse_on(&self) -> bool { self.sparse.borrow().is_some() }

    /// Telemetry for paged sparse + `--kv-disk` (`ikv`) interaction: `(cold_pages_read, cold_pages_skipped)`.
    pub fn sparse_disk_stats(&self) -> (u64, u64) {
        self.sparse.borrow().as_ref().map_or((0, 0), |s| (s.disk_pages_read.get(), s.disk_pages_skipped.get()))
    }

    /// Cold-page read-ahead hints issued by dual top-K.
    pub fn sparse_prefetch_stats(&self) -> u64 {
        self.sparse.borrow().as_ref().map_or(0, |s| s.disk_pages_prefetched.get())
    }

    /// KV storage mode `(mode, kivi_bits)` for `k_summarize_e8_pages` / `k_stein_accum_pages`:
    /// `0` = fp16/kv8, `2` = kivi64/kivi72.
    fn e8_kv_mode(&self) -> (u32, u32) {
        if self.full_fmt.is_kivi() {
            (2u32, self.kivi_bits(false))
        } else {
            (0u32, 0u32)
        }
    }

    /// Device pointer `(lo, hi)` of `SteinTok[list_slot * NKV]` for single-stream decode (`(0, 0)` if disabled).
    pub(super) fn stein_tok_ptr(&self, list_slot: usize) -> (u32, u32) {
        let sref = self.sparse.borrow();
        let Some(buf) = sref.as_ref().and_then(|s| s.stein_tok_buf.as_ref()) else { return (0, 0); };
        let p = (buf.dev_ptr() as u64) + (list_slot * NKV * crate::sparse::STEIN_TOK_BYTES) as u64;
        (p as u32, (p >> 32) as u32)
    }

    /// Device base `(lo, hi, list_stride)` of `SteinTok` table for batched `PagedAttnBArgs` (`(0, 0, 0)` if disabled).
    pub(super) fn stein_tok_base_ptr(&self) -> (u32, u32, u32) {
        let sref = self.sparse.borrow();
        let Some(buf) = sref.as_ref().and_then(|s| s.stein_tok_buf.as_ref()) else { return (0, 0, 0); };
        let p = buf.dev_ptr() as u64;
        (p as u32, (p >> 32) as u32, self.list_stride() as u32)
    }

    /// `false` when `INK_PROTO_ATOMS=0` forces the exact i64-state evaluator path (A/B only).
    fn proto_atoms_on() -> bool { std::env::var("INK_PROTO_ATOMS").ok().as_deref() != Some("0") }

    /// Reset stream `seq`'s `e-means` parametric memory & GPU SubQ2 state.
    ///
    /// The reset is eager: the sparse-prefill background fold can read `ProtoHeadState` in the very
    /// first chunk, and `summarize_full_pages` is skipped for `done_pages == 0`, so a lazy
    /// `stein_needs_reset` flag would leave the previous sequence's mass live for prefill chunk 1.
    fn stein_reset_stream(&self, seq: usize) {
        if let Some(st) = self.sparse.borrow().as_ref() {
            let mut tr = st.stein_tracked.borrow_mut();
            if seq < tr.len() { tr[seq].clear(); }
            let mut nr = st.stein_needs_reset.borrow_mut();
            if seq < nr.len() { nr[seq] = true; }
            let mut bound = st.subq_bound.borrow_mut();
            if seq < bound.len() { bound[seq] = None; }
        }
        self.run_stein_accum(seq, &[], 1, true);
    }

    /// Mark all streams' `e-means` parametric memory & GPU SubQ2 state as needing reset.
    fn stein_reset_all(&self) {
        if let Some(st) = self.sparse.borrow().as_ref() {
            for v in st.stein_tracked.borrow_mut().iter_mut() { v.clear(); }
            st.stein_needs_reset.borrow_mut().fill(true);
            st.subq_bound.borrow_mut().fill(None);
            for idx in st.subq_pool.borrow_mut().iter_mut() {
                idx.idx_nc = 0;
                idx.pid_gens.clear();
            }
        }
        for seq in 0..self.streams { self.run_stein_accum(seq, &[], 1, true); }
    }

    /// Calibrate the shared model-wide FP16 `e-means` router codebook `proto_cb_buf` (`1 MiB`)
    /// ONCE on GPU (`< 1 ms`), then freeze it so every add and turn-boundary `forget()` is
    /// 100% deterministic and bit-exact (`0.00e+00` drift). If initially calibrated on a tiny
    /// warmup (`< 16` pages) and all streams are currently empty, upgrades cleanly on the first
    /// larger context.
    fn ensure_proto_codebook(&self, pids: &[u32]) {
        if pids.is_empty() { return; }
        let need_fit = {
            let sref = self.sparse.borrow();
            let Some(st) = sref.as_ref() else { return };
            if st.proto_cb_buf.is_none() { return; }
            let prev = st.proto_cb_pages.get();
            if prev == 0 {
                true
            } else if prev < 64 && pids.len() > prev {
                st.stein_tracked.borrow().iter().all(|v| v.is_empty())
            } else {
                false
            }
        };
        if !need_fit { return; }
        let (mode, kivi_bits) = self.e8_kv_mode();
        let need_bytes = (pids.len() * 4).max(64);
        {
            let sref = self.sparse.borrow();
            let st = sref.as_ref().unwrap();
            let mut lbuf = st.stein_pid_buf.borrow_mut();
            if lbuf.as_ref().map_or(true, |b| b.length() < need_bytes) {
                *lbuf = Some(self.gpu.buffer_host(need_bytes.next_power_of_two()));
            }
            lbuf.as_ref().unwrap().write_range(0, pids);
        }
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("proto codebook fit without paged pool");
            let sref = self.sparse.borrow();
            let st = sref.as_ref().unwrap();
            let lbuf = st.stein_pid_buf.borrow();
            e.buf(&p.full.buf, 0, 3);
            e.buf(lbuf.as_ref().unwrap(), 0, 8);
            e.buf(st.proto_cb_buf.as_ref().unwrap(), 0, 9);
            let a = ProtoFitArgs {
                n_slots: st.n_slots as u32,
                n_pages: p.full.n_pages as u32,
                n_todo: pids.len() as u32,
                mode,
                kivi_bits,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            };
            e.pso(&self.gpu.pso("k_proto_fit_codebook"));
            e.bytes(&a, 5);
            e.dispatch((st.n_slots, NKV, 1), 128);
            st.proto_cb_pages.set(pids.len());
        }
        e.unbind(3);
        e.unbind(8);
        e.unbind(9);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
    }

    /// Export stream `seq`'s live exact-Abelian `ProtoHeadState` into a portable `~2 MiB` FP16
    /// `.ipm` `ProtoModule` cartridge that can be saved, concatenated, consolidated, or mounted.
    pub fn export_proto_module(&self, seq: usize) -> Option<crate::proto_mem::ProtoModule> {
        self.gpu.sync();
        let sref = self.sparse.borrow();
        let st = sref.as_ref()?;
        let sb = st.stein_buf.as_ref()?;
        if seq >= st.streams { return None; }
        let n_heads = st.n_slots * NKV;
        let head_bytes = crate::proto_mem::PROTO_HEAD_BYTES;
        let off = seq * n_heads * head_bytes;
        let raw = sb.read_range::<u8>(off, n_heads * head_bytes);
        let states = unsafe {
            std::slice::from_raw_parts(raw.as_ptr() as *const crate::proto_mem::ProtoHeadState, n_heads)
        };
        Some(crate::proto_mem::ProtoModule::from_head_states(st.n_slots, NKV, states))
    }

    /// Mount a portable `.ipm` `ProtoModule` cartridge onto GPU for zero-copy reading alongside
    /// live stream memory in `k_proto_eval_b` (works even on fresh prompts with 0 far KV pages!).
    pub fn mount_proto_module(&self, module: &crate::proto_mem::ProtoModule) {
        let sref = self.sparse.borrow();
        let Some(st) = sref.as_ref() else { return };
        assert_eq!(module.n_slots, st.n_slots, "ProtoModule n_slots mismatch");
        assert_eq!(module.n_kv, NKV, "ProtoModule n_kv mismatch");
        let bytes = module.atoms_as_bytes();
        let need = bytes.len().max(64);
        let mut mb = st.proto_mod_buf.borrow_mut();
        if mb.as_ref().map_or(true, |b| b.length() < need) {
            if mb.is_some() { self.gpu.sync(); }
            *mb = Some(self.gpu.buffer_host(need.next_power_of_two()));
        }
        if !bytes.is_empty() {
            mb.as_ref().unwrap().write_range(0, bytes);
        }
        st.proto_mod_atoms.set(module.n_atoms);
    }

    /// Unmount any mounted `.ipm` parametric memory cartridges in `O(1)`.
    pub fn unmount_proto_modules(&self) {
        if let Some(st) = self.sparse.borrow().as_ref() {
            st.proto_mod_atoms.set(0);
        }
    }

    /// Parametric memory telemetry `(tracked_pages, mounted_atoms, codebook_ready)` for stream `seq`.
    pub fn proto_mem_stats(&self, seq: usize) -> (u64, usize, bool) {
        self.sparse.borrow().as_ref().map_or((0, 0, false), |st| {
            let tr = st.stein_tracked.borrow();
            let tracked = tr.get(seq).map_or(0, |v| v.len() as u64);
            (tracked, st.proto_mod_atoms.get(), st.proto_cb_pages.get() > 0)
        })
    }

    /// Telemetry: number of `k_proto_eval_b` GPU parametric memory dispatches.
    pub fn proto_mem_dispatches(&self) -> u64 {
        self.sparse.borrow().as_ref().map_or(0, |st| st.proto_eval_dispatches.get())
    }

    /// Telemetry: number of GPU 2-Hop SubQ2 dispatches (`k_e8_score_select_b` in 2-hop splat mode).
    pub fn subq_dispatches(&self) -> u64 {
        self.sparse.borrow().as_ref().map_or(0, |st| st.subq_dispatches.get())
    }

    /// Telemetry: number of per-stream GPU SubQ2 builds (`fit + assign + csr`).
    pub fn subq_builds(&self) -> u64 {
        self.sparse.borrow().as_ref().map_or(0, |st| st.subq_builds.get())
    }

    /// Dispatch `k_proto_accum_pages` for stream `seq` over direct physical page IDs `pids`
    /// (`sign = +1` add, `-1` exact fixed-point `i64` cancel, `reset_first = true` zero before add).
    fn run_stein_accum(&self, seq: usize, pids: &[u32], sign: i32, reset_first: bool) {
        if pids.is_empty() && !reset_first { return; }
        if sign >= 0 && !pids.is_empty() {
            self.ensure_proto_codebook(pids);
        }
        let (mode, kivi_bits) = self.e8_kv_mode();
        let need_bytes = (pids.len() * 4).max(64);
        {
            let sref = self.sparse.borrow();
            let Some(st) = sref.as_ref() else { return };
            if st.stein_buf.is_none() || st.proto_cb_buf.is_none() || seq >= st.streams { return; }
            if !pids.is_empty() && st.proto_cb_pages.get() == 0 { return; }
            let mut lbuf = st.stein_pid_buf.borrow_mut();
            if lbuf.as_ref().map_or(true, |b| b.length() < need_bytes) {
                *lbuf = Some(self.gpu.buffer_host(need_bytes.next_power_of_two()));
            }
            if !pids.is_empty() {
                lbuf.as_ref().unwrap().write_range(0, pids);
            }
        }
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("proto accum without paged pool");
            let sref = self.sparse.borrow();
            let st = sref.as_ref().unwrap();
            let lbuf = st.stein_pid_buf.borrow();
            e.buf(&p.full.buf, 0, 3);
            e.buf(st.proto_cb_buf.as_ref().unwrap(), 0, 6);
            e.buf(lbuf.as_ref().unwrap(), 0, 8);
            e.buf(st.stein_buf.as_ref().unwrap(), 0, 9);
            let a = ProtoAccumArgs {
                seq: seq as u32,
                n_slots: st.n_slots as u32,
                n_pages: p.full.n_pages as u32,
                n_todo: pids.len() as u32,
                mode,
                kivi_bits,
                reset_first: reset_first as u32,
                sign,
            };
            e.pso(&self.gpu.pso("k_proto_accum_pages"));
            e.bytes(&a, 5);
            e.dispatch((st.n_slots, NKV, 1), 128);
            // Refresh the evaluator atoms in the same encoder: both the fused per-row prefill fold
            // (`at_proto_fold`) and decode (`k_proto_eval_b`, unless `INK_PROTO_ATOMS=0`) read the
            // normalized fp16 form (4x less state traffic) instead of the i64 accumulator.
            if let Some(ab) = st.atom_buf.as_ref() {
                e.buf(ab, 0, 10);
                e.pso(&self.gpu.pso("k_proto_atoms"));
                let aa = ProtoAtomArgs {
                    seq: seq as u32, n_slots: st.n_slots as u32, pad0: 0, pad1: 0,
                    state_ptr: st.stein_buf.as_ref().unwrap().dev_ptr() as u64,
                    out_ptr: ab.dev_ptr() as u64,
                };
                e.bytes(&aa, 5);
                e.dispatch((st.n_slots, NKV, 1), 128);
                e.unbind(10);
            }
        }
        e.unbind(3);
        e.unbind(6);
        e.unbind(8);
        e.unbind(9);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
    }

    /// Synchronize stream `seq`'s exact fixed-point `SteinHeadState` with its mapped sealed pages `[0..upto_pages)`.
    /// Uses O(|delta|) exact integer subtraction (`sign = -1`) for unmapped/forgotten pages whose physical
    /// buffers are still live (0.00e+00 drift!), falling back to clean `reset_first = 1` rebuild only if
    /// an evicted physical page was already overwritten or the stream was reset.
    fn sync_stein_stream(&self, seq: usize, upto_pages: usize) {
        let (has_stein, key_by_pid, max_pages) = {
            let sref = self.sparse.borrow();
            let Some(st) = sref.as_ref() else { return };
            if seq >= st.streams { return; }
            (st.stein_buf.is_some(), st.key_by_pid, st.max_pages)
        };
        if !has_stein || !key_by_pid { return; }

        let end = upto_pages.min(max_pages);
        let (current, needs_reset, added, removed, can_sub) = {
            let pg = self.paged.borrow();
            let Some(p) = pg.as_ref() else { return };
            let sref = self.sparse.borrow();
            let st = sref.as_ref().unwrap();
            let entries = &p.seqs[seq].full.entries;
            // Exclude always-attended sink pages `[0..sink_pages)` from background Stein statistics
            // so extreme BOS sink keys never inflate background `var_k` / MGF mass.
            let p_start = st.cfg.sink_pages.min(end.min(entries.len()));
            let mut cur: Vec<(u32, u64)> = Vec::with_capacity(end.min(entries.len()).saturating_sub(p_start));
            for page in p_start..end.min(entries.len()) {
                let pid = entries[page];
                if pid != crate::paged::INVALID {
                    cur.push((pid, p.full.pages.gen(pid)));
                }
            }
            let tracked = st.stein_tracked.borrow();
            let nr = st.stein_needs_reset.borrow()[seq];
            if !nr && tracked[seq] == cur {
                return;
            }
            let mut diff: std::collections::HashMap<(u32, u64), i32> = std::collections::HashMap::new();
            for &k in &cur { *diff.entry(k).or_insert(0) += 1; }
            for &k in &tracked[seq] { *diff.entry(k).or_insert(0) -= 1; }
            let mut add = Vec::new();
            let mut rem = Vec::new();
            for ((pid, g), c) in diff {
                if c > 0 {
                    for _ in 0..c { add.push(pid); }
                } else if c < 0 {
                    for _ in 0..(-c) { rem.push((pid, g)); }
                }
            }
            let ok_sub = !nr && rem.iter().all(|&(pid, old_g)| p.full.pages.gen(pid) == old_g);
            (cur, nr, add, rem, ok_sub)
        };

        self.gpu.sync();
        if can_sub {
            if !removed.is_empty() {
                let rem_pids: Vec<u32> = removed.iter().map(|&(pid, _)| pid).collect();
                self.run_stein_accum(seq, &rem_pids, -1, false);
            }
            if !added.is_empty() {
                self.run_stein_accum(seq, &added, 1, false);
            }
        } else {
            let cur_pids: Vec<u32> = current.iter().map(|&(pid, _)| pid).collect();
            self.run_stein_accum(seq, &cur_pids, 1, true);
        }
        if let Some(st) = self.sparse.borrow().as_ref() {
            st.stein_tracked.borrow_mut()[seq] = current;
            st.stein_needs_reset.borrow_mut()[seq] = false;
            let _ = needs_reset;
        }
    }

    /// Build always-resident Platonic E8 descriptors (`PageE8Desc`, 96 B/hd-pg) and update the
    /// exact fixed-point Truncated-Stein accumulator for mapped complete full-attention pages
    /// `[0 .. upto_pages)` of `seq`.
    /// - In pid-keyed mode (resident & `--kv-host`): only physical pids whose `PageFreelist::gen` changed
    ///   since their last descriptor build are summarized (zero redundant GPU work for shared/mounted pages).
    /// - In logical-page mode (`--kv-disk`): summarizes `[summarized_to[seq] .. upto_pages)` while resident.
    pub(super) fn summarize_full_pages(&self, seq: usize, upto_pages: usize, n_pos: usize) {
        let (key_by_pid, n_slots, max_pages, has_stein) = {
            let sref = self.sparse.borrow();
            let Some(st) = sref.as_ref() else { return };
            if seq >= st.summarized_to.len() { return; }
            (st.key_by_pid, st.n_slots, st.max_pages, st.stein_buf.is_some())
        };
        if key_by_pid {
            let end = upto_pages.min(max_pages);
            let mut todo: Vec<(u32, u64)> = Vec::new();
            {
                let pg = self.paged.borrow();
                let Some(p) = pg.as_ref() else { return };
                let sref = self.sparse.borrow();
                let st = sref.as_ref().unwrap();
                let pid_gen = st.pid_gen.borrow();
                let entries = &p.seqs[seq].full.entries;
                for page in 0..end.min(entries.len()) {
                    let pid = entries[page];
                    if pid == crate::paged::INVALID { continue; }
                    let g = p.full.pages.gen(pid);
                    if (pid as usize) < pid_gen.len() && pid_gen[pid as usize] != g {
                        if !todo.iter().any(|&(q, _)| q == pid) {
                            todo.push((pid, g));
                        }
                    }
                }
            }
            if !todo.is_empty() {
                self.summarize_full_pids(&todo);
            }
            if has_stein {
                self.sync_stein_stream(seq, end);
            }
            if let Some(st) = self.sparse.borrow().as_ref() {
                st.summarized_to[seq].set(end);
            }
            return;
        }
        let (page0, n_todo, pt_wrap, new_pids, needs_reset) = {
            let sref = self.sparse.borrow();
            let Some(st) = sref.as_ref() else { return };
            let prev = st.summarized_to[seq].get();
            let end = upto_pages.min(st.max_pages);
            if end <= prev { return; }
            let pg = self.paged.borrow();
            let Some(p) = pg.as_ref() else { return };
            let entries = &p.seqs[seq].full.entries;
            let p_start = prev.max(st.cfg.sink_pages);
            let pids: Vec<u32> = (p_start..end.min(entries.len()))
                .filter_map(|pg_i| {
                    let pid = entries[pg_i];
                    (pid != crate::paged::INVALID).then_some(pid)
                })
                .collect();
            let nr = st.stein_needs_reset.borrow()[seq];
            (prev, end - prev, p.seqs[seq].full.wrap, pids, nr)
        };
        let (mode, kivi_bits) = self.e8_kv_mode();
        self.gpu.sync();
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("sparse summary without paged pool");
            let sref = self.sparse.borrow();
            let st = sref.as_ref().unwrap();
            e.buf(&p.full.buf, 0, 3);
            e.buf(&p.tables[0], p.seqs[seq].full.off * 4, 8);
            e.buf(&st.desc_buf, 0, 9);
            e.pso(&self.gpu.pso("k_summarize_e8_pages"));
            let cb_ptr = st.e8_cb_ptr();
            for slot_i in 0..n_slots {
                let a = E8SumArgs {
                    n_pages: p.full.n_pages as u32,
                    n_slots: n_slots as u32,
                    slot: slot_i as u32,
                    pt_wrap,
                    page0: page0 as u32,
                    n_todo: n_todo as u32,
                    n_pos: n_pos as u32,
                    key_by_pid: 0,
                    mode,
                    kivi_bits,
                    desc_pages: st.desc_pages as u32,
                    pad1: 0,
                    cb_ptr,
                };
                e.bytes(&a, 5);
                e.dispatch((n_todo, NKV, 1), 128);
            }
        }
        e.unbind(3);
        e.unbind(8);
        e.unbind(9);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        if has_stein && (!new_pids.is_empty() || page0 == 0 || needs_reset) {
            self.run_stein_accum(seq, &new_pids, 1, page0 == 0 || needs_reset);
            if let Some(st) = self.sparse.borrow().as_ref() {
                st.stein_needs_reset.borrow_mut()[seq] = false;
            }
        }
        if let Some(st) = self.sparse.borrow().as_ref() {
            st.summarized_to[seq].set(page0 + n_todo);
        }
    }

    /// Summarize a direct list of complete physical full-attention pids `(pid, gen)` into `DESC[pid]`.
    fn summarize_full_pids(&self, todo: &[(u32, u64)]) {
        if todo.is_empty() { return; }
        let n_todo = todo.len();
        let (mode, kivi_bits) = self.e8_kv_mode();
        self.gpu.sync();
        let pids: Vec<u32> = todo.iter().map(|&(pid, _)| pid).collect();
        let need_bytes = (n_todo * 4).max(64);
        {
            let sref = self.sparse.borrow();
            let st = sref.as_ref().expect("summarize_full_pids without SparseState");
            let mut lbuf = st.pid_list_buf.borrow_mut();
            if lbuf.as_ref().map_or(true, |b| b.length() < need_bytes) {
                *lbuf = Some(self.gpu.buffer_host(need_bytes.next_power_of_two()));
            }
            lbuf.as_ref().unwrap().write_range(0, &pids);
        }
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("sparse summary without paged pool");
            let sref = self.sparse.borrow();
            let st = sref.as_ref().unwrap();
            let lbuf = st.pid_list_buf.borrow();
            e.buf(&p.full.buf, 0, 3);
            e.buf(lbuf.as_ref().unwrap(), 0, 8);
            e.buf(&st.desc_buf, 0, 9);
            e.pso(&self.gpu.pso("k_summarize_e8_pages"));
            let cb_ptr = st.e8_cb_ptr();
            for slot_i in 0..st.n_slots {
                let a = E8SumArgs {
                    n_pages: p.full.n_pages as u32,
                    n_slots: st.n_slots as u32,
                    slot: slot_i as u32,
                    pt_wrap: u32::MAX, // direct pid-list mode
                    page0: 0,
                    n_todo: n_todo as u32,
                    n_pos: 0,
                    key_by_pid: 1,
                    mode,
                    kivi_bits,
                    desc_pages: st.desc_pages as u32,
                    pad1: 0,
                    cb_ptr,
                };
                e.bytes(&a, 5);
                e.dispatch((n_todo, NKV, 1), 128);
            }
        }
        e.unbind(3);
        e.unbind(8);
        e.unbind(9);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        if let Some(st) = self.sparse.borrow().as_ref() {
            let mut pid_gen = st.pid_gen.borrow_mut();
            for &(pid, g) in todo {
                if (pid as usize) < pid_gen.len() {
                    pid_gen[pid as usize] = g;
                }
            }
        }
    }

    /// Summarize the given complete physical full-attention pages into `DESC` for every slot.
    /// `pack_ikv` uses this so baked cartridge descriptors are the GPU summarizer's own output for
    /// exactly the stored page bytes (no host-side re-encoding to drift from it).
    pub fn summarize_pages_gpu(&self, pids: &[u32]) {
        let (enabled, key_by_pid) = {
            let sref = self.sparse.borrow();
            match sref.as_ref() {
                Some(st) => (true, st.key_by_pid),
                None => (false, false),
            }
        };
        if !enabled || !key_by_pid || pids.is_empty() {
            return;
        }
        let pg = self.paged.borrow();
        let Some(p) = pg.as_ref() else { return };
        let todo: Vec<(u32, u64)> = pids.iter().map(|&pid| (pid, p.full.pages.gen(pid))).collect();
        drop(pg);
        self.summarize_full_pids(&todo);
    }

    /// Summarize the complete full-attention pages `[page0..page1)` a prefill chunk just wrote for
    /// **one** slot into `DESC`, before this layer's sparse prefill scores them. Without this the
    /// eligible candidate set of a token depends on where the prompt was chunked, so a mounted span
    /// (which skips the replayed chunks) cannot reproduce a plain prefill. `pt_off` is the byte
    /// offset of the stream's full page table inside `PagedKv::tables[0]` (pid-keyed mode ignores it).
    pub(super) fn summarize_prefill_slot(&self, e: &Enc, seq: usize, slot_i: usize, page0: usize, page1: usize, pt_off: usize) {
        if page1 <= page0 || !self.paged_mode {
            return;
        }
        let (mode, kivi_bits) = self.e8_kv_mode();
        let pg = self.paged.borrow();
        let Some(p) = pg.as_ref() else { return };
        let sref = self.sparse.borrow();
        let Some(st) = sref.as_ref() else { return };
        let entries = &p.seqs[seq].full.entries;
        if page1 > entries.len() {
            return;
        }
        e.buf(&p.full.buf, 0, 3);
        e.buf(&st.desc_buf, 0, 9);
        e.pso(&self.gpu.pso("k_summarize_e8_pages"));
        let cb_ptr = st.e8_cb_ptr();
        if st.key_by_pid {
            let pids: Vec<u32> = (page0..page1)
                .map(|lp| match entries[lp] {
                    crate::paged::INVALID => u32::MAX,
                    pid => pid,
                })
                .collect();
            e.bytes_slice(&pids, 8);
            let a = E8SumArgs {
                n_pages: p.full.n_pages as u32,
                n_slots: st.n_slots as u32,
                slot: slot_i as u32,
                pt_wrap: u32::MAX, // direct pid list
                page0: 0,
                n_todo: pids.len() as u32,
                n_pos: 0,
                key_by_pid: 1,
                mode,
                kivi_bits,
                desc_pages: st.desc_pages as u32,
                pad1: 0,
                cb_ptr,
            };
            e.bytes(&a, 5);
            e.dispatch((pids.len(), NKV, 1), 128);
            e.unbind(8);
        } else {
            e.buf(&p.tables[0], pt_off, 8);
            let a = E8SumArgs {
                n_pages: p.full.n_pages as u32,
                n_slots: st.n_slots as u32,
                slot: slot_i as u32,
                pt_wrap: p.seqs[seq].full.wrap,
                page0: page0 as u32,
                n_todo: (page1 - page0) as u32,
                n_pos: (page1 * crate::paged::KV_BLK) as u32,
                key_by_pid: 0,
                mode,
                kivi_bits,
                desc_pages: st.desc_pages as u32,
                pad1: 0,
                cb_ptr,
            };
            e.bytes(&a, 5);
            e.dispatch((page1 - page0, NKV, 1), 128);
            e.unbind(8);
        }
        e.unbind(5);
        e.unbind(9);
    }

    /// True if stream `seq` has summarized E8 descriptors ready for sparse selection at `total_pages`
    /// and pruning drops at least one mapped candidate page (or a mounted `.ipm` module / `INK_PROTO_ONLY`
    /// is active so `k_proto_eval_b` folds parametric memory into attention).
    pub(super) fn sparse_can_select(&self, seq: usize, total_pages: usize) -> bool {
        self.sparse.borrow().as_ref().is_some_and(|st| {
            if seq >= st.summarized_to.len() || total_pages == 0 { return false; }
            if st.proto_mod_atoms.get() > 0 && st.stein_tok_buf.is_some() {
                return true;
            }
            let eff_k = if st.proto_only { 0 } else { st.cfg.top_k };
            let c0 = st.cfg.sink_pages;
            let c1 = total_pages.saturating_sub(st.cfg.recent_pages);
            if c1 <= c0 + eff_k { return false; }
            if st.summarized_to[seq].get() < c1 { return false; }
            if st.key_by_pid {
                let pg = self.paged.borrow();
                let Some(p) = pg.as_ref() else { return false };
                let entries = &p.seqs[seq].full.entries;
                let mapped_cands = (c0..c1.min(entries.len()))
                    .filter(|&page| entries[page] != crate::paged::INVALID)
                    .count();
                mapped_cands > eff_k
            } else {
                true
            }
        })
    }

    /// Whether sparse *prefill* can prune at all for this config: `top_k` must be below the
    /// context's page count. A `top_k` at or above it is the exact reference and must stay on the
    /// dense contiguous path (listed all-page reads are much slower, with no accuracy benefit).
    pub(super) fn sparse_prefill_wanted(&self) -> bool {
        if std::env::var("INK_SPARSE_PREFILL").ok().as_deref() == Some("0") {
            return false;
        }
        let sref = self.sparse.borrow();
        let Some(st) = sref.as_ref() else { return false };
        if !st.cfg.enabled() {
            return false;
        }
        let keep = st.cfg.sink_pages + st.cfg.recent_pages;
        st.cfg.top_k < st.max_pages.saturating_sub(keep)
    }

    /// `(sink_pages, recent_pages)` of the active sparse full-attention config.
    pub(super) fn sparse_window(&self) -> (usize, usize) {
        self.sparse.borrow().as_ref().map_or((0, 0), |st| (st.cfg.sink_pages, st.cfg.recent_pages))
    }

    /// Whether sparse prefill folds the ProtoMem background into the listed tiles (the default; the
    /// fold is the only carrier of the unselected far mass, so omitting it truncates the softmax
    /// denominator). `INK_SPARSE_PREFILL_FOLD=0` disables it for A/B measurement.
    pub(super) fn sparse_prefill_fold(&self) -> bool {
        std::env::var("INK_SPARSE_PREFILL_FOLD").ok().as_deref() != Some("0")
    }

    /// Fold word of a prefill sub-block over `total_pages` with candidate ceiling `cand_end`
    /// (`None` = the decode ceiling `total_pages - recent_pages`): the pages the selection drops
    /// (`n_cand - min(top_k, n_cand)`, the mass the fold claims) with `proto_only` in bit 31, or
    /// `u32::MAX` when it drops none. Counted exactly as `sparse_select_batch_gpu` counts `n_cand`.
    pub(super) fn sparse_prefill_fold_word(&self, seq: usize, cand_end: Option<usize>, total_pages: usize) -> u32 {
        let sref = self.sparse.borrow();
        let Some(st) = sref.as_ref() else { return u32::MAX };
        let c0 = st.cfg.sink_pages;
        let c1 = match cand_end {
            Some(ce) => ce,
            None => total_pages.saturating_sub(st.cfg.recent_pages).max(c0),
        };
        let pg = self.paged.borrow();
        let Some(p) = pg.as_ref() else { return u32::MAX };
        let entries = &p.seqs[seq].full.entries;
        let lim = total_pages.min(entries.len());
        let n_cand = (c0.min(lim)..c1.min(lim))
            .filter(|&page| !st.key_by_pid || entries[page] != crate::paged::INVALID)
            .count();
        let pages = n_cand.saturating_sub(if st.proto_only { 0 } else { st.cfg.top_k });
        // A dropped mass of zero still folds a mounted `.ipm` module, and `k = 0` mode folds the
        // whole state (`M_bg = M_tot`); only "nothing at all to fold" skips the tile.
        if pages == 0 && !st.proto_only && st.proto_mod_atoms.get() == 0 { return u32::MAX; }
        pages as u32 | ((st.proto_only as u32) << 31)
    }

    /// Fused-fold pointers of the listed prefill tile (`seq_or_fold0` and `word` are the caller's):
    /// the VRAM atoms (with `M_tot` on atom 0), `T_cut`, and mounted `.ipm` atoms. `None` when
    /// none of them exists (a mounted module alone still folds).
    pub(super) fn proto_fold_ptrs(&self) -> Option<ProtoFoldArgs> {
        let sref = self.sparse.borrow();
        let st = sref.as_ref()?;
        let atoms = st.atom_buf.as_ref().map_or(0, |b| b.dev_ptr() as u64);
        let (mod_lo, mod_hi) = st.proto_mod_buf.borrow().as_ref()
            .map_or((0, 0), |b| (b.dev_ptr() as u32, ((b.dev_ptr() as usize) >> 32) as u32));
        if atoms == 0 && mod_lo == 0 && mod_hi == 0 { return None; }
        let tcut = st.tcut_buf.dev_ptr() as u64;
        Some(ProtoFoldArgs {
            atom_lo: atoms as u32, atom_hi: (atoms >> 32) as u32,
            mod_lo, mod_hi,
            tcut_lo: tcut as u32, tcut_hi: (tcut >> 32) as u32,
            mod_n: st.proto_mod_atoms.get() as u32,
            n_slots: st.n_slots as u32,
            seq_or_fold0: 0,
            word: 0,
            mgf_c: st.proto_mgf_c,
            list_stride: self.list_stride() as u32,
        })
    }

    /// Whether sparse prefill publishes and reads the Cross-Layer Ballot Carry (off by default).
    /// A carried page spends one of `top_k` slots across an entire 16-token prefill sub-block,
    /// starving the other 15 tokens and amplifying end-of-sub-block distractors at small `k`.
    /// Decode ballot carry remains on by default; `INK_SPARSE_BALLOT_PREFILL=1` opts in for A/B.
    pub(super) fn sparse_ballot_prefill(&self) -> bool {
        std::env::var("INK_SPARSE_BALLOT_PREFILL").ok().as_deref() == Some("1")
    }

    /// Exact number of pages `sparse_select_batch_gpu` will emit for a prefill request with
    /// explicit candidate ceiling `cand_end` over `0..total_pages`.
    pub(super) fn sparse_selected_count_prefill(&self, seq: usize, cand_end: usize, total_pages: usize) -> usize {
        let sref = self.sparse.borrow();
        let Some(st) = sref.as_ref() else { return total_pages; };
        let c0 = st.cfg.sink_pages;
        let c1 = cand_end;
        let eff_k = if st.proto_only { 0 } else { st.cfg.top_k };
        let pg = self.paged.borrow();
        let Some(p) = pg.as_ref() else { return total_pages; };
        let entries = &p.seqs[seq].full.entries;
        let lim = total_pages.min(entries.len());
        let is_m = |page: usize| !st.key_by_pid || entries[page] != crate::paged::INVALID;
        let n_sinks = (0..c0.min(lim)).filter(|&pg| is_m(pg)).count();
        let n_cand = (c0..c1.min(lim)).filter(|&pg| is_m(pg)).count();
        let n_recent = (c1..lim).filter(|&pg| is_m(pg)).count();
        n_sinks + eff_k.min(n_cand) + n_recent
    }

    /// Exact number of logical pages that `sparse_select_batch_gpu` will emit for `(seq, total_pages)`.
    pub(super) fn sparse_selected_count(&self, seq: usize, total_pages: usize) -> usize {
        let sref = self.sparse.borrow();
        let st = sref.as_ref().expect("sparse_selected_count without SparseState");
        let eff_k = if st.proto_only { 0 } else { st.cfg.top_k };
        let c0 = st.cfg.sink_pages.min(total_pages);
        let c1 = total_pages.saturating_sub(st.cfg.recent_pages).max(c0);
        if !st.key_by_pid {
            let n_sinks = c0;
            let n_cand = c1.saturating_sub(c0);
            let n_recent = total_pages.saturating_sub(c1);
            return n_sinks + eff_k.min(n_cand) + n_recent;
        }
        let pg = self.paged.borrow();
        let p = pg.as_ref().expect("sparse_selected_count without paged pool");
        let entries = &p.seqs[seq].full.entries;
        let lim = total_pages.min(entries.len());
        let c0l = c0.min(lim);
        let c1l = c1.min(lim);
        let n_sinks = (0..c0l).filter(|&pg| entries[pg] != crate::paged::INVALID).count();
        let n_cand = (c0l..c1l).filter(|&pg| entries[pg] != crate::paged::INVALID).count();
        let n_recent = (c1l..lim).filter(|&pg| entries[pg] != crate::paged::INVALID).count();
        n_sinks + eff_k.min(n_cand) + n_recent
    }

    /// Collect dense, hole-free `(sinks, cands, recent)` mapped logical pages and parallel
    /// `cand_keys` (physical pids when `key_by_pid`, logical pages in disk-tier mode) for `seq`.
    fn sparse_collect_mapped(
        &self, seq: usize, total_pages: usize, c0: usize, c1: usize, key_by_pid: bool,
    ) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
        let mut sinks = Vec::with_capacity(c0);
        let mut cands = Vec::with_capacity(c1 - c0);
        let mut cand_keys = Vec::with_capacity(c1 - c0);
        let mut recent = Vec::with_capacity(total_pages - c1);
        let pg = self.paged.borrow();
        let p = pg.as_ref().expect("paged pool");
        let entries = &p.seqs[seq].full.entries;
        let lim = total_pages.min(entries.len());
        let is_mapped = |page: usize| -> Option<u32> {
            if !key_by_pid {
                // Disk-tier mode: cold pages (< res_page) were spilled from VRAM (`INVALID` in
                // resident ptab) but remain logically live on disk; summaries are keyed by page.
                return Some(page as u32);
            }
            let pid = entries[page];
            (pid != crate::paged::INVALID).then_some(pid)
        };
        for page in 0..c0.min(lim) {
            if is_mapped(page).is_some() { sinks.push(page as u32); }
        }
        for page in c0..c1.min(lim) {
            if let Some(key) = is_mapped(page) {
                cands.push(page as u32);
                cand_keys.push(key);
            }
        }
        for page in c1..lim {
            if is_mapped(page).is_some() { recent.push(page as u32); }
        }
        (sinks, cands, recent, cand_keys)
    }

    /// Zero-copy fused batched Platonic E8 scorer + per-KV-group Round-Robin Top-K + Cross-Layer
    /// Ballot Carry + `O(1)` Truncated-Stein U-Net bottleneck evaluation across `reqs` in ONE dispatch
    /// (`k_e8_score_select_b` + optional `k_stein_eval_b`). Unbounded context (streaming 256-page tiles,
    /// zero 4096-page cap!). Returns `(sel_off | SEL_PER_GROUP_BIT, n_sel)` per request.
    pub(super) fn sparse_select_batch_gpu(
        &self, e: &Enc, slot_i: usize, qclip_w: u32, reqs: &[QuestSelectReq],
    ) -> Vec<(u32, usize)> {
        self.sparse_select_batch_gpu_ex(e, slot_i, qclip_w, reqs)
            .into_iter()
            .map(|(sel_off, n_sel, _, _)| (sel_off, n_sel))
            .collect()
    }

    /// Extended fused GPU selector returning `(sel_off, n_sel, n_cand, k_pick)` per request so
    /// callers that decouple per-token `k_proto_eval_b` (narrow verify) reuse exact candidate counts.
    pub(super) fn sparse_select_batch_gpu_ex(
        &self, e: &Enc, slot_i: usize, qclip_w: u32, reqs: &[QuestSelectReq],
    ) -> Vec<(u32, usize, usize, usize)> {
        if reqs.is_empty() { return Vec::new(); }
        let sref = self.sparse.borrow();
        let st = sref.as_ref().expect("sparse_select_batch_gpu without SparseState");
        let pg = self.paged.borrow();
        let p = pg.as_ref().expect("sparse_select_batch_gpu without paged pool");

        let list_stride = self.list_stride();
        let has_hot_pf = st.hot_cache.is_some() && st.cfg.prefetch_k > st.cfg.top_k;
        let keys_base = st.cand_keys_buf.contents().as_ptr() as *mut u32;
        let mapped_base = st.mapped_pages_buf.contents().as_ptr() as *mut u32;
        let mut out = Vec::with_capacity(reqs.len());

        // Advance Cross-Layer Ballot generation ONCE at the first full slot of each step,
        // independently for decode/verify (`[0]`) and sparse prefill (`[1]`) so mixed Sarathi
        // steps never double-bump or invalidate each other's slot-0 ballots. Never bump during
        // `--loop-cd` contrast tails (`in_cd_tail`).
        let prefill_batch = reqs.iter().any(|r| r.cand_end.is_some());
        let in_cd = self.in_cd_tail.get();
        let gi = prefill_batch as usize;
        if slot_i == 0 && !in_cd && (!prefill_batch || self.sparse_ballot_prefill()) {
            let mut gens = st.ballot_gen.get();
            let nxt = gens[gi].wrapping_add(1);
            gens[gi] = if nxt == 0 { 1 } else { nxt };
            st.ballot_gen.set(gens);
        }
        let ballot_gen = st.ballot_gen.get()[gi].max(1);
        // Key decode/verify ballots by `rq.seq` whenever every request in this launch owns a
        // distinct stream (`!prefill_batch`): lets `dual_tail` Coda L23 (`span_set_slot`) read
        // ballots published by L05..L17 (`page_set_slot`). Multi-subblock launches stay on `list_slot`.
        let unique_seqs = !prefill_batch && reqs.iter().enumerate().all(|(i, r)| {
            reqs[..i].iter().all(|o| o.seq != r.seq)
        });
        let ballot_seq_bit = if unique_seqs { 8u32 } else { 0u32 };

        let mut batch_reqs: Vec<E8BatchReq> = Vec::with_capacity(reqs.len());
        let mut subq_descs: Vec<SubQStreamDesc> = Vec::with_capacity(reqs.len());
        // Stage Pass-2 remap vectors until after the loop so growing/wrapping `subq_remap_ring`
        // cannot free or overwrite pinned memory pointed to by an earlier request in this batch.
        let mut staged_remaps: Vec<(usize, Vec<u32>)> = Vec::new();
        // Pool entries bound by an earlier request in this batch must not be LRU-evicted by a later
        // request in the same batch before `k_e8_score_select_b` launches.
        let mut batch_pinned_pool: Vec<usize> = Vec::new();
        let mut any_proto = false;
        let mut any_subq = false;
        let eff_top_k = if st.proto_only { 0 } else { st.cfg.top_k };
        let proto_flags = if st.proto_only { 2u32 } else { 0u32 };
        let mut subq_pool = st.subq_pool.borrow_mut();
        let mut subq_bound = st.subq_bound.borrow_mut();
        let max_pool = st.streams.max(2).min(8);
        let mut cached_pfx: Option<(usize, usize, usize, u64)> = None; // (seq, c0, len, hash)

        for req in reqs {
            let entries = &p.seqs[req.seq].full.entries;
            let lim = req.total_pages.min(entries.len());
            let (c0, c1_lim) = match req.cand_end {
                Some(ce) => (st.cfg.sink_pages.min(lim), ce.min(lim)),
                None => {
                    let s0 = st.cfg.sink_pages.min(lim);
                    let e1 = lim.saturating_sub(st.cfg.recent_pages).max(s0);
                    (s0, e1)
                }
            };
            let slice_off = ((req.parity & 1) * st.streams + req.seq) * st.max_pages;
            let keys_dst = unsafe { std::slice::from_raw_parts_mut(keys_base.add(slice_off), st.max_pages) };
            let map_dst = unsafe { std::slice::from_raw_parts_mut(mapped_base.add(slice_off), st.max_pages) };

            let mut n_sinks = 0usize;
            let mut n_cand = 0usize;
            let mut n_mapped = 0usize;
            let mut n_recent = 0usize;
            let mut identity = true;
            // Only pay per-page `(pid, gen)` hashing when SubQ2 can actually use it!
            let want_subq_hash = st.subq_min_pages > 0
                && (req.cand_end.is_none() || subq_pool.iter().any(|x| x.idx_nc > 0));
            let mut full_hash: u64 = 0xcbf2_9ce4_8422_2325u64;

            for page in 0..c0 {
                if !st.key_by_pid || entries[page] != crate::paged::INVALID {
                    n_mapped += 1;
                    n_sinks += 1;
                } else {
                    identity = false;
                }
            }
            for page in c0..c1_lim {
                let key = if st.key_by_pid {
                    let pid = entries[page];
                    if pid == crate::paged::INVALID { identity = false; continue; }
                    pid
                } else {
                    page as u32
                };
                if keys_dst[n_cand] != key { keys_dst[n_cand] = key; }
                if want_subq_hash {
                    let g = if st.key_by_pid { p.full.pages.gen(key) } else { 0 };
                    full_hash = (full_hash ^ (key as u64)).wrapping_mul(0x0000_0100_0000_01b3u64);
                    full_hash = (full_hash ^ g).wrapping_mul(0x0000_0100_0000_01b3u64);
                }
                n_cand += 1;
                n_mapped += 1;
            }
            for page in c1_lim..lim {
                if !st.key_by_pid || entries[page] != crate::paged::INVALID {
                    n_mapped += 1;
                    n_recent += 1;
                } else {
                    identity = false;
                }
            }
            if !identity {
                // Sparse `forget()` holes present: materialize dense ascending logical page map.
                let mut wi = 0usize;
                for page in 0..lim {
                    if !st.key_by_pid || entries[page] != crate::paged::INVALID {
                        let pg_u = page as u32;
                        if map_dst[wi] != pg_u { map_dst[wi] = pg_u; }
                        wi += 1;
                    }
                }
            }
            let k_pick = eff_top_k.min(n_cand);

            // GPU-native 2-Hop SubQ2 v2 (`e-means v2` + `e-means-balanced` + growing `K(N)`):
            // 1. Zero-copy sharing across streams with matching `(pid, gen)` prefix in `subq_pool`
            // 2. Zero-rebuild `forget()` via O(N) two-pointer tombstone remap (ONLY when `!identity`)
            // 3. Geometric rebuild slack (`clamp(idx_nc / 4, 256, 1024)`) + growing `K = 128/256/512/1024`
            let mut sd = SubQStreamDesc::default();
            if want_subq_hash && n_cand >= st.subq_min_pages && k_pick > 0 && req.seq < subq_bound.len() {
                let want_k = crate::sparse::subq_k_for_pages(n_cand);
                let tick = st.subq_tick.get().wrapping_add(1);
                st.subq_tick.set(tick);

                // Zero-allocation hash of `keys_dst[0..len]` with `(pid, gen)` (cached across prefill sub-blocks!).
                let mut hash_prefix = |len: usize| -> u64 {
                    if len == n_cand { return full_hash; }
                    if let Some((cs, cc0, clen, ch)) = cached_pfx {
                        if cs == req.seq && cc0 == c0 && clen == len { return ch; }
                    }
                    let mut h: u64 = 0xcbf2_9ce4_8422_2325u64;
                    for &k in &keys_dst[..len] {
                        let g = if st.key_by_pid { p.full.pages.gen(k) } else { 0 };
                        h = (h ^ (k as u64)).wrapping_mul(0x0000_0100_0000_01b3u64);
                        h = (h ^ g).wrapping_mul(0x0000_0100_0000_01b3u64);
                    }
                    cached_pfx = Some((req.seq, c0, len, h));
                    h
                };

                // Pass 1: Exact zero-copy prefix match in `subq_pool` (0 rebuilds, 0 remap, 0 allocations).
                // Fast-path: check stream's bound index first; if its `idx_nc <= n_cand` and within slack,
                // verify first/last `(pid, gen)` + prefix hash.
                let bound_id = subq_bound[req.seq];
                let mut hit: Option<(usize, u64, u32)> = None; // (pool_idx, remap_ptr, tail_start)
                let mut best_nc = 0usize;
                for (pi, idx) in subq_pool.iter().enumerate() {
                    if idx.idx_nc == 0 || idx.idx_c0 != c0 || idx.k != want_k || idx.idx_nc > n_cand {
                        continue;
                    }
                    let slack = crate::sparse::subq_tail_slack(idx.idx_nc);
                    if n_cand - idx.idx_nc > slack { continue; }
                    if idx.idx_nc <= best_nc { continue; }
                    // O(1) endpoint pre-check avoids hashing non-matching streams!
                    let last_i = idx.idx_nc - 1;
                    let k0 = keys_dst[0];
                    let g0 = if st.key_by_pid { p.full.pages.gen(k0) } else { 0 };
                    let kl = keys_dst[last_i];
                    let gl = if st.key_by_pid { p.full.pages.gen(kl) } else { 0 };
                    if idx.pid_gens[0] != (k0, g0) || idx.pid_gens[last_i] != (kl, gl) { continue; }
                    if hash_prefix(idx.idx_nc) == idx.idx_hash {
                        best_nc = idx.idx_nc;
                        hit = Some((pi, 0u64, idx.idx_nc as u32));
                    }
                }

                // Pass 2: Position-free set match (zero prefix/order/offset assumptions!).
                // Handles cross-agent NoPE page sharing at different offsets, reordered chunks,
                // and `forget()` holes in one unified remap: `REMAP[0..idx_nc]` maps `orig_ci -> cur_ci`
                // (or `u32::MAX` tombstone) and `REMAP[idx_nc..idx_nc+n_unidx]` lists unindexed `cur_ci`s
                // at ANY position (before, between, or after the shared pages).
                if hit.is_none() && (req.cand_end.is_none() || !identity) && !subq_pool.is_empty() {
                    let mut cand_map: std::collections::HashMap<(u32, u64), u32> =
                        std::collections::HashMap::with_capacity(n_cand);
                    for (ci, &k) in keys_dst[..n_cand].iter().enumerate() {
                        let g = if st.key_by_pid { p.full.pages.gen(k) } else { 0 };
                        cand_map.entry((k, g)).or_insert(ci as u32);
                    }
                    let mut best_pi: Option<usize> = None;
                    let mut best_live = 0usize;
                    let mut order: Vec<usize> = Vec::with_capacity(subq_pool.len());
                    if let Some(bid) = bound_id {
                        if let Some(pi) = subq_pool.iter().position(|x| x.id == bid) { order.push(pi); }
                    }
                    for pi in 0..subq_pool.len() {
                        if !order.contains(&pi) { order.push(pi); }
                    }
                    for pi in order {
                        let idx = &subq_pool[pi];
                        if idx.idx_nc == 0 || idx.k != want_k { continue; }
                        let mut live = 0usize;
                        for pg in &idx.pid_gens {
                            if cand_map.contains_key(pg) { live += 1; }
                        }
                        let n_unidx = n_cand.saturating_sub(live);
                        let slack = crate::sparse::subq_tail_slack(idx.idx_nc);
                        if live * 2 >= idx.idx_nc && n_unidx <= slack && live > best_live {
                            best_live = live;
                            best_pi = Some(pi);
                        }
                    }
                    if let Some(pi) = best_pi {
                        let idx = &subq_pool[pi];
                        let mut covered = vec![false; n_cand];
                        let mut remap_vec: Vec<u32> = Vec::with_capacity(idx.idx_nc + n_cand.saturating_sub(best_live));
                        for pg in &idx.pid_gens {
                            if let Some(&cur_ci) = cand_map.get(pg) {
                                remap_vec.push(cur_ci);
                                covered[cur_ci as usize] = true;
                            } else {
                                remap_vec.push(u32::MAX);
                            }
                        }
                        let mut n_unidx = 0u32;
                        for (ci, &cov) in covered.iter().enumerate() {
                            if !cov {
                                remap_vec.push(ci as u32);
                                n_unidx += 1;
                            }
                        }
                        staged_remaps.push((subq_descs.len(), remap_vec));
                        hit = Some((pi, 0u64, n_unidx));
                    }
                }

                // Pass 3: Build a fresh `SubQIndex` on decode (`cand_end.is_none()`):
                // prefill's 64 sub-blocks share L2-hot flat `DESC` at full speed without Hop-1 overhead,
                // while decode reuses/builds `SubQ2` v2 across turns, shared prefixes, and `forget()`!
                let allow_build = req.cand_end.is_none() && !in_cd;
                if hit.is_none() && allow_build {
                    // Pick an invalid or LRU pool slot not already bound in this batch (or append
                    // if below `max_pool`). If every pool slot is already pinned by earlier streams
                    // in this same batch (`B > max_pool` unshared streams), skip SubQ2 for this
                    // stream (flat E8 scan) rather than UAF-evicting an in-flight batch index.
                    let slot_choice = if let Some(pi) = subq_pool.iter().enumerate()
                        .position(|(pi, x)| x.idx_nc == 0 && !batch_pinned_pool.contains(&pi))
                    {
                        Some(Some(pi))
                    } else if subq_pool.len() < max_pool {
                        Some(None)
                    } else {
                        subq_pool.iter().enumerate()
                            .filter(|(pi, _)| !batch_pinned_pool.contains(pi))
                            .min_by_key(|(_, x)| x.last_used)
                            .map(|(pi, _)| Some(pi))
                    };
                    if let Some(slot_idx) = slot_choice {
                    let cand_pgs: Vec<(u32, u64)> = keys_dst[..n_cand].iter().map(|&k| {
                        let g = if st.key_by_pid { p.full.pages.gen(k) } else { 0 };
                        (k, g)
                    }).collect();
                    let want_post = (n_cand * 2).next_power_of_two().max(4096);
                    let need_cb = crate::sparse::subq_cb_bytes_for(st.n_slots, want_k);
                    // Non-aliased layout in `as_sc`: `[ASSIGN: n_slots*NKV*nc*4 B | NORM: n_slots*NKV*nc*4 B]`
                    // so `k_subq_assign_stream` records exact IVF quantization residual over 100% of pages
                    // for Pass D's outlier skeleton without clobbering `ASSIGN` before Pass A/B/C!
                    let assign_bytes = st.n_slots * NKV * n_cand * 2 * 2;
                    let need_assign = assign_bytes * 2;
                    let mut cb_sc = st.subq_cb_scratch.borrow_mut();
                    let mut as_sc = st.subq_assign_scratch.borrow_mut();

                    let mut need_sync = false;
                    if cb_sc.as_ref().map_or(true, |b| b.length() < need_cb) { need_sync = true; }
                    if as_sc.as_ref().map_or(true, |b| b.length() < need_assign) { need_sync = true; }
                    if let Some(pi) = slot_idx {
                        let ex = &subq_pool[pi];
                        if ex.k_cap < want_k || ex.post_stride < want_post || ex.idx_nc > 0 { need_sync = true; }
                    }
                    if need_sync { self.gpu.sync(); }

                    if cb_sc.as_ref().map_or(true, |b| b.length() < need_cb) {
                        *cb_sc = Some(self.gpu.buffer(need_cb.next_power_of_two()));
                    }
                    if as_sc.as_ref().map_or(true, |b| b.length() < need_assign) {
                        *as_sc = Some(self.gpu.buffer(need_assign.next_power_of_two()));
                    }

                    let pi = if let Some(pi) = slot_idx {
                        let ex = &mut subq_pool[pi];
                        if ex.k_cap < want_k {
                            let mv_bytes = st.n_slots * NKV * 2 * want_k * HD * 2;
                            let off_bytes = st.n_slots * NKV * (want_k + 1) * 4;
                            ex.mu_var_buf = self.gpu.buffer(mv_bytes);
                            ex.off_buf = self.gpu.buffer(off_bytes);
                            ex.k_cap = want_k;
                        }
                        if ex.post_stride < want_post {
                            ex.post_buf = self.gpu.buffer(st.n_slots * NKV * want_post * 4);
                            ex.post_stride = want_post;
                        }
                        pi
                    } else {
                        let mv_bytes = st.n_slots * NKV * 2 * want_k * HD * 2;
                        let off_bytes = st.n_slots * NKV * (want_k + 1) * 4;
                        let post_bytes = st.n_slots * NKV * want_post * 4;
                        let skel_m = crate::sparse::SUBQ_SKEL_M;
                        subq_pool.push(SubQIndex {
                            id: tick,
                            mu_var_buf: self.gpu.buffer(mv_bytes),
                            off_buf: self.gpu.buffer(off_bytes),
                            post_buf: self.gpu.buffer(post_bytes),
                            skel_buf: self.gpu.buffer(st.n_slots * NKV * skel_m * 4),
                            k: want_k,
                            k_cap: want_k,
                            skel_m,
                            skel_n: 0,
                            post_stride: want_post,
                            idx_c0: 0,
                            idx_nc: 0,
                            idx_hash: 0,
                            pid_gens: Vec::new(),
                            last_used: tick,
                        });
                        subq_pool.len() - 1
                    };

                    let ss = &mut subq_pool[pi];
                    let ba = SubQBuildArgs {
                        n_slots: st.n_slots as u32,
                        nc: n_cand as u32,
                        post_stride: ss.post_stride as u32,
                        subq_k: want_k as u32,
                        keys_ptr: (st.cand_keys_buf.dev_ptr() as u64) + (slice_off * 4) as u64,
                        desc_ptr: st.desc_buf.dev_ptr() as u64,
                        cb_ptr: cb_sc.as_ref().unwrap().dev_ptr() as u64,
                        assign_ptr: as_sc.as_ref().unwrap().dev_ptr() as u64,
                        mu_var_ptr: ss.mu_var_buf.dev_ptr() as u64,
                        off_ptr: ss.off_buf.dev_ptr() as u64,
                        post_ptr: ss.post_buf.dev_ptr() as u64,
                        norm_ptr: (as_sc.as_ref().unwrap().dev_ptr() as u64) + (assign_bytes as u64),
                        skel_ptr: ss.skel_buf.dev_ptr() as u64,
                        norm_stride: n_cand as u32,
                        skel_m: ss.skel_m as u32,
                        e8_cb_ptr: st.e8_cb_ptr(),
                        desc_pages: st.desc_pages as u32,
                        pad_s: 0,
                    };
                    self.go(e, C_ATTN, "k_subq_fit_stream", &ba, (st.n_slots, NKV, 1), 128);
                    self.go(e, C_ATTN, "k_subq_assign_stream", &ba, (n_cand.div_ceil(8), NKV, st.n_slots), 128);
                    self.go(e, C_ATTN, "k_subq_build_csr", &ba, (st.n_slots, NKV, 1), 256);
                    ss.id = tick;
                    ss.k = want_k;
                    ss.idx_c0 = c0;
                    ss.idx_nc = n_cand;
                    ss.skel_n = ss.skel_m.min(n_cand);
                    ss.idx_hash = hash_prefix(n_cand);
                    ss.pid_gens = cand_pgs;
                    ss.last_used = tick;
                    st.subq_builds.set(st.subq_builds.get() + 1);
                    hit = Some((pi, 0u64, n_cand as u32));
                    }
                }

                if let Some((pi, remap_ptr, tail_start)) = hit {
                    if !batch_pinned_pool.contains(&pi) { batch_pinned_pool.push(pi); }
                    let ss = &mut subq_pool[pi];
                    ss.last_used = tick;
                    subq_bound[req.seq] = Some(ss.id);
                    let probe_k = crate::sparse::subq_probe_for_k(st.subq_probe, ss.k, k_pick, st.subq_probe_explicit);
                    sd = SubQStreamDesc {
                        mu_var_ptr: ss.mu_var_buf.dev_ptr() as u64,
                        off_ptr: ss.off_buf.dev_ptr() as u64,
                        post_ptr: ss.post_buf.dev_ptr() as u64,
                        skel_ptr: ss.skel_buf.dev_ptr() as u64,
                        remap_ptr,
                        idx_nc: ss.idx_nc as u32,
                        tail_start,
                        post_stride: ss.post_stride as u32,
                        skel_m: ss.skel_m as u32,
                        skel_n: ss.skel_n as u32,
                        subq_k: (probe_k << 16) | (ss.k as u32),
                    };
                    any_subq = true;
                }
            }
            subq_descs.push(sd);

            let sel_off = (req.list_slot * list_stride) as u32;
            let emit_pf = req.emit_pf && has_hot_pf && k_pick > 0;
            let pf_off = if emit_pf { (self.pf_list_slot(req.seq) * list_stride) as u32 } else { 0 };
            if req.sink_off != u32::MAX { any_proto = true; }
            batch_reqs.push(E8BatchReq {
                q_off: req.q_off,
                tau: req.tau,
                slice_off: slice_off as u32,
                n_mapped: (n_mapped as u32) | if identity { 0x8000_0000u32 } else { 0 },
                n_sinks: n_sinks as u32,
                n_cand: n_cand as u32,
                top_k: k_pick as u32,
                sel_off,
                prefetch_k: if emit_pf { st.cfg.prefetch_k.min(n_cand) as u32 } else { 0 },
                pf_off,
                seq: req.seq as u32,
                list_slot: req.list_slot as u32,
                sink_off: req.sink_off,
                cand_c0: c0 as u32,
                cand_c1: c1_lim as u32,
                proto_flags: proto_flags | ballot_seq_bit | (req.q_len.max(1) << 16),
            });
            out.push((sel_off | crate::sparse::SEL_PER_GROUP_BIT, n_sinks + k_pick + n_recent, n_cand, k_pick));
        }
        drop(subq_bound);
        drop(subq_pool);

        // Commit all Pass-2 remap tables into `subq_remap_ring` in one atomic batch reservation.
        // Sync before realloc OR wrap-around so queued GPU kernels never read freed or overwritten
        // pinned memory.
        if !staged_remaps.is_empty() {
            let total_remap_u32: usize = staged_remaps.iter().map(|(_, v)| v.len()).sum();
            let mut rbuf_opt = st.subq_remap_ring.borrow_mut();
            let min_cap_u32 = (total_remap_u32 * (st.n_slots + 2)).max(65536);
            if rbuf_opt.as_ref().map_or(true, |b| b.length() < min_cap_u32 * 4) {
                if rbuf_opt.is_some() { self.gpu.sync(); }
                *rbuf_opt = Some(self.gpu.buffer_host(min_cap_u32.next_power_of_two() * 4));
                st.subq_remap_cur.set(0);
            }
            let rbuf = rbuf_opt.as_ref().unwrap();
            let cap_u32 = rbuf.length() / 4;
            let mut rcur = st.subq_remap_cur.get();
            if rcur + total_remap_u32 > cap_u32 {
                self.gpu.sync();
                rcur = 0;
            }
            for (di, remap_vec) in staged_remaps {
                rbuf.write_range(rcur * 4, &remap_vec);
                subq_descs[di].remap_ptr = (rbuf.dev_ptr() as u64) + (rcur * 4) as u64;
                rcur += remap_vec.len();
            }
            st.subq_remap_cur.set(rcur);
        }

        let ring_cap = st.e8_req_ring.length() / std::mem::size_of::<E8BatchReq>();
        assert!(batch_reqs.len() <= ring_cap, "e8_req_ring capacity exceeded");
        let mut cur = st.e8_req_cur.get();
        if cur + batch_reqs.len() > ring_cap { cur = 0; }
        st.e8_req_cur.set(cur + batch_reqs.len());
        let byte_off = cur * std::mem::size_of::<E8BatchReq>();
        st.e8_req_ring.write_range(byte_off, &batch_reqs);
        let reqs_ptr = (st.e8_req_ring.dev_ptr() as u64) + (byte_off as u64);
        let subq_ptr = if any_subq {
            let sd_off = cur * std::mem::size_of::<SubQStreamDesc>();
            st.subq_desc_ring.write_range(sd_off, &subq_descs);
            st.subq_dispatches.set(st.subq_dispatches.get() + 1);
            (st.subq_desc_ring.dev_ptr() as u64) + (sd_off as u64)
        } else {
            0
        };

        e.buf(&st.desc_buf, 0, 8);
        e.buf(self.page_sets.as_ref().expect("sparse selection without page sets"), 0, 9);
        e.buf(&st.cand_keys_buf, 0, 10);
        e.buf(&st.mapped_pages_buf, 0, 11);

        // Disable ballot reads/writes during `--loop-cd` contrast tails (`in_cd`) so Pass-0
        // contrast L23 never stamps slot 3 before Passes 1–2 (and `dual_tail` early matches).
        let ballot_ptr = if in_cd || (prefill_batch && !self.sparse_ballot_prefill()) {
            0
        } else {
            st.ballot_buf.as_ref().map_or(0, |b| b.dev_ptr() as u64)
        };
        let ea = E8ScoreSelectBArgs {
            slot: slot_i as u32,
            n_slots: st.n_slots as u32,
            qclip_w,
            n_reqs: batch_reqs.len() as u32,
            ballot_gen,
            ballot_slots: st.ballot_slots as u32,
            subq_probe: st.subq_probe,
            desc_pages: st.desc_pages as u32,
            reqs_ptr,
            ballot_ptr,
            tcut_ptr: st.tcut_buf.dev_ptr() as u64,
            subq_ptr,
            cb_ptr: st.e8_cb_ptr(),
        };
        self.go(e, C_ATTN, "k_e8_score_select_b", &ea, (batch_reqs.len(), NKV, 1), 256);

        e.unbind(8);
        e.unbind(9);
        e.unbind(10);
        e.unbind(11);

        if any_proto {
            if let Some(stb) = st.stein_tok_buf.as_ref() {
                let mod_n = st.proto_mod_atoms.get();
                let mod_ptr = if mod_n > 0 {
                    st.proto_mod_buf.borrow().as_ref().map_or(0, |b| b.dev_ptr() as u64)
                } else { 0 };
                let proto_ptr = st.stein_buf.as_ref().map_or(0, |b| b.dev_ptr() as u64);
                if proto_ptr != 0 || mod_ptr != 0 {
                    let pa = ProtoEvalBArgs {
                        slot: slot_i as u32,
                        n_slots: st.n_slots as u32,
                        qclip_w,
                        n_reqs: batch_reqs.len() as u32,
                        mod_n_atoms: mod_n as u32,
                        pad1: 0,
                        pad2: 0,
                        mgf_c: st.proto_mgf_c,
                        reqs_ptr,
                        tcut_ptr: st.tcut_buf.dev_ptr() as u64,
                        proto_ptr,
                        atom_ptr: if Self::proto_atoms_on() { st.atom_buf.as_ref().map_or(0, |b| b.dev_ptr() as u64) } else { 0 },
                        mod_ptr,
                        out_ptr: stb.dev_ptr() as u64,
                    };
                    st.proto_eval_dispatches.set(st.proto_eval_dispatches.get() + 1);
                    self.go(e, C_ATTN, "k_proto_eval_b", &pa, (batch_reqs.len(), NKV, 1), 128);
                }
            }
        }
        out
    }

    /// Advance decode/verify `ballot_gen[0]` without writing ballots so a subsequent verify pass
    /// starting after `slot_i == 0` (e.g. `spec_loop_round_on` Step 2c after bonus-token Step 2a)
    /// cannot read future drafted/bonus tokens' ballots.
    pub(super) fn bump_ballot_gen(&self) {
        if let Some(st) = self.sparse.borrow().as_ref() {
            let mut gens = st.ballot_gen.get();
            let nxt = gens[0].wrapping_add(1);
            gens[0] = if nxt == 0 { 1 } else { nxt };
            st.ballot_gen.set(gens);
        }
    }

    /// Evaluate per-token `ProtoMem` (`k_proto_eval_b`) independently from `k_e8_score_select_b`
    /// (used by narrow speculative verify so each verify token `qb` gets its own `(q_qb, tau_qb, sink_qb)`
    /// `SteinTok` while reading its span's `T_cut` from `rq.list_slot`).
    pub(super) fn eval_proto_batch_gpu(
        &self, e: &Enc, slot_i: usize, qclip_w: u32, reqs: &[E8BatchReq],
    ) {
        if reqs.is_empty() { return; }
        let sref = self.sparse.borrow();
        let st = sref.as_ref().expect("eval_proto_batch_gpu without SparseState");
        let Some(stb) = st.stein_tok_buf.as_ref() else { return; };
        let mod_n = st.proto_mod_atoms.get();
        let mod_ptr = if mod_n > 0 {
            st.proto_mod_buf.borrow().as_ref().map_or(0, |b| b.dev_ptr() as u64)
        } else { 0 };
        let proto_ptr = st.stein_buf.as_ref().map_or(0, |b| b.dev_ptr() as u64);
        if proto_ptr == 0 && mod_ptr == 0 { return; }

        let ring_cap = st.e8_req_ring.length() / std::mem::size_of::<E8BatchReq>();
        assert!(reqs.len() <= ring_cap, "e8_req_ring capacity exceeded in eval_proto_batch_gpu");
        let mut cur = st.e8_req_cur.get();
        if cur + reqs.len() > ring_cap { cur = 0; }
        st.e8_req_cur.set(cur + reqs.len());
        let byte_off = cur * std::mem::size_of::<E8BatchReq>();
        st.e8_req_ring.write_range(byte_off, reqs);
        let reqs_ptr = (st.e8_req_ring.dev_ptr() as u64) + (byte_off as u64);

        let pa = ProtoEvalBArgs {
            slot: slot_i as u32,
            n_slots: st.n_slots as u32,
            qclip_w,
            n_reqs: reqs.len() as u32,
            mod_n_atoms: mod_n as u32,
            pad1: 0,
            pad2: 0,
            mgf_c: st.proto_mgf_c,
            reqs_ptr,
            tcut_ptr: st.tcut_buf.dev_ptr() as u64,
            proto_ptr,
            atom_ptr: if Self::proto_atoms_on() { st.atom_buf.as_ref().map_or(0, |b| b.dev_ptr() as u64) } else { 0 },
            mod_ptr,
            out_ptr: stb.dev_ptr() as u64,
        };
        st.proto_eval_dispatches.set(st.proto_eval_dispatches.get() + 1);
        self.go(e, C_ATTN, "k_proto_eval_b", &pa, (reqs.len(), NKV, 1), 128);
    }

    /// Single-stream wrapper over `sparse_select_batch_gpu` (used by `decode.rs`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sparse_select_gpu(
        &self, e: &Enc, seq: usize, list_slot: usize, slot_i: usize, total_pages: usize,
        q_off: u32, sink_off: u32, qclip_w: u32, tau: f32, parity: usize,
    ) -> (u32, usize) {
        let req = QuestSelectReq { seq, list_slot, total_pages, cand_end: None, q_off, q_len: 1, sink_off, tau, parity, emit_pf: true };
        self.sparse_select_batch_gpu(e, slot_i, qclip_w, &[req])[0]
    }

    /// Device pointer `(lo, hi)` of `HotCacheDesc` for `PagedAttnArgs` (`(0, 0)` when hot cache is inactive).
    pub(super) fn hot_cache_desc_ptr(&self) -> (u32, u32) {
        let sref = self.sparse.borrow();
        let Some(hc) = sref.as_ref().and_then(|s| s.hot_cache.as_ref()) else { return (0, 0); };
        let p = hc.desc_buf.dev_ptr() as u64;
        (p as u32, (p >> 32) as u32)
    }

    /// Flush any recycled/mutated full-attention physical page IDs out of the VRAM hot-page cache.
    /// Waits on any in-flight async `pf_stream` prefetches via GPU events before invalidating (zero CPU sync).
    fn hot_cache_flush_inval(&self) {
        let (clear_all, pids) = {
            let mut pg = self.paged.borrow_mut();
            let Some(p) = pg.as_mut() else { return };
            if !p.full.pages.has_pending_inval() { return; }
            p.full.pages.take_inval()
        };
        let sref = self.sparse.borrow();
        let Some(hc) = sref.as_ref().and_then(|s| s.hot_cache.as_ref()) else { return };
        let sub = self.gpu.sub_enc();
        for s in 0..hc.n_slots {
            if hc.pf_inflight[s].get() {
                sub.wait_event(&hc.ev_pf_done[s]);
                hc.pf_inflight[s].set(false);
            }
        }
        sub.buf(&hc.desc_buf, 0, 0);
        let dummy = [0u32];
        let slice = if clear_all || pids.is_empty() { &dummy[..] } else { &pids[..] };
        sub.bytes_slice(slice, 1);
        let ia = HotInvalArgs {
            clear_all: clear_all as u32,
            n_pids: if clear_all { 0 } else { pids.len() as u32 },
            pad0: 0,
            pad1: 0,
        };
        sub.bytes(&ia, 2);
        sub.pso(&self.gpu.pso("k_hot_cache_inval"));
        sub.dispatch((hc.n_slots, 1, 1), 256);
        sub.end();
    }

    /// Zero-sync GPU hot-page cache plan + active-miss Host->VRAM fill + async dual-topK prefetch
    /// on the non-blocking `pf_stream` for full-attention slot `slot_i` across `reqs` (`1..=MAX_BATCH` streams).
    pub(super) fn hot_cache_sync_and_prefetch(&self, slot_i: usize, reqs: &[HotReq]) {
        if reqs.is_empty() { return; }
        {
            let sref = self.sparse.borrow();
            if sref.as_ref().and_then(|s| s.hot_cache.as_ref()).is_none() { return; }
        }
        self.hot_cache_flush_inval();
        let sref = self.sparse.borrow();
        let st = sref.as_ref().unwrap();
        let hc = st.hot_cache.as_ref().unwrap();
        let pg = self.paged.borrow();
        let p = pg.as_ref().expect("hot_cache without paged pool");
        let (pt_base, pt_stride) = p.pt_stripe(1);
        let max_act_miss = reqs.iter().map(|r| r.n_sel * NKV).sum::<usize>().min(hc.cap_pages).min(1024);
        let pf_extra = st.cfg.prefetch_k.saturating_sub(st.cfg.top_k);
        let has_pf = pf_extra > 0;
        let max_pf_miss = if has_pf { (reqs.len() * pf_extra * NKV).min(hc.cap_pages).min(512) } else { 0 };

        let n_reqs = reqs.len();
        let ring_cap = hc.reqs_ring.length() / std::mem::size_of::<HotPlanReq>();
        assert!(n_reqs <= ring_cap, "hot_cache reqs {n_reqs} > ring cap {ring_cap}");
        let mut cur = hc.reqs_cur.get();
        if cur + n_reqs > ring_cap { cur = 0; }
        hc.reqs_cur.set(cur + n_reqs);
        let packed: Vec<HotPlanReq> = reqs.iter().map(|r| HotPlanReq {
            seq: r.seq as u32,
            sel_off: r.sel_off,
            n_sel: r.n_sel as u32,
            sealed_lim: r.sealed_lim as u32,
            pf_off: r.pf_off,
            par: r.par as u32,
        }).collect();
        let byte_off = cur * std::mem::size_of::<HotPlanReq>();
        hc.reqs_ring.write_range(byte_off, &packed);
        let reqs_ptr = (hc.reqs_ring.dev_ptr() as u64) + (byte_off as u64);

        let pa = HotPlanArgs {
            slot: slot_i as u32,
            n_reqs: n_reqs as u32,
            max_act_miss: max_act_miss as u32,
            max_pf_miss: max_pf_miss as u32,
            pt_base,
            pt_stride,
            has_pf: has_pf as u32,
            pad0: 0,
            reqs_ptr,
        };

        let sub = self.gpu.sub_enc();
        // Wait for any previous step's async prefetch on this slot before reading/mutating its metadata.
        if hc.pf_inflight[slot_i].get() {
            sub.wait_event(&hc.ev_pf_done[slot_i]);
            hc.pf_inflight[slot_i].set(false);
        }
        // 1. Plan active promotions + dual-topK prefetch victims (1 block of 256 threads, zero CPU sync).
        sub.buf(&hc.desc_buf, 0, 0);
        sub.buf(&hc.miss_act, 0, 1);
        sub.buf(&hc.miss_pf[slot_i], 0, 2);
        sub.buf(&p.tables[0], 0, 3);
        sub.buf(&p.tables[1], 0, 4);
        sub.buf(self.page_sets.as_ref().expect("hot_cache without page sets"), 0, 5);
        sub.bytes(&pa, 6);
        sub.pso(&self.gpu.pso("k_hot_cache_plan"));
        sub.dispatch((1, 1, 1), 256);

        // 2. Synchronously fill only the active misses on `main_stream` at full PCIe bandwidth before attention runs.
        if max_act_miss > 0 {
            sub.unbind(4);
            sub.unbind(5);
            sub.unbind(6);
            sub.buf(&p.full.buf, 0, 0);
            sub.buf(&hc.desc_buf, 0, 1);
            sub.buf(&hc.miss_act, 0, 2);
            let fa = HotFillArgs { slot: slot_i as u32, publish_map: 0, max_items: max_act_miss as u32, pad0: 0 };
            sub.bytes(&fa, 3);
            sub.pso(&self.gpu.pso("k_hot_cache_fill"));
            sub.dispatch((max_act_miss, 1, 1), 256);
        }

        // 3. Signal `pf_stream` right after active fills so dual-topK Host->VRAM prefetch overlaps
        //    with BOTH this layer's attention AND the next 5 SWA + MoE layers with zero PCIe contention!
        if has_pf && max_pf_miss > 0 {
            sub.record_event(&hc.ev_plan_done[slot_i]);
        }
        sub.end();

        // 4. Launch async dual-topK prefetch on non-blocking `pf_stream` (publishes `pid_to_line` after copy).
        if has_pf && max_pf_miss > 0 {
            let pf = self.gpu.pf_enc();
            pf.wait_event(&hc.ev_plan_done[slot_i]);
            pf.buf(&p.full.buf, 0, 0);
            pf.buf(&hc.desc_buf, 0, 1);
            pf.buf(&hc.miss_pf[slot_i], 0, 2);
            let fa = HotFillArgs { slot: slot_i as u32, publish_map: 1, max_items: max_pf_miss as u32, pad0: 0 };
            pf.bytes(&fa, 3);
            pf.pso(&self.gpu.pso("k_hot_cache_fill"));
            pf.dispatch((max_pf_miss, 1, 1), 256);
            pf.record_event(&hc.ev_pf_done[slot_i]);
            pf.end();
            hc.pf_inflight[slot_i].set(true);
        }
    }

    /// Resident paged decode step with sparse Quest page selection (owns `Cx.cb` for `--kv-disk` fallback).
    pub(super) fn sparse_step_on(&self, seq: usize, pos: usize, logits: bool, argmax: bool) -> CmdBuf {
        if pos > 0 && pos % crate::paged::KV_BLK == 0 {
            self.summarize_full_pages(seq, pos / crate::paged::KV_BLK, pos);
        }
        if self.lazy_loop_cd_on(logits) {
            return self.step_lazy_on(seq, pos, argmax);
        }
        let cb = self.gpu.cmd();
        let mut cx = Cx { e: Enc::new(&cb), cb: Some(cb) };
        self.encode_step_cx(&mut cx, seq, pos, logits, argmax);
        let Cx { e, cb } = cx;
        e.end();
        let cb = cb.unwrap();
        cb.commit();
        cb
    }

    /// Score candidate full-attention pages on GPU with Platonic E8 descriptors (`k_score_pages_e8`),
    /// sync, run exact 24-head Round-Robin selection on CPU (`--kv-disk` cold-page staging), and
    /// evaluate the O(1) Truncated-Stein U-Net bottleneck token from VRAM state.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sparse_score_and_select(&self, cx: &mut Cx, seq: usize, list_slot: usize, slot_i: usize, total_pages: usize, q_off: u32, sink_off: u32, qclip_w: u32, tau: f32, parity: usize) -> Vec<u32> {
        let res_page = self.pgd().as_ref().filter(|d| d.on.get()).map_or(usize::MAX, |d| d.res_page.get());
        let (cfg, n_slots, key_by_pid, c0, c1, slice_off) = {
            let sref = self.sparse.borrow();
            let st = sref.as_ref().expect("sparse_score_and_select without SparseState");
            let (c0, c1) = st.cfg.candidate_range(total_pages).expect("candidate_range");
            (st.cfg, st.n_slots, st.key_by_pid, c0, c1, ((parity & 1) * st.streams + seq) * st.max_pages)
        };
        let (sinks, cands, recent, cand_keys) = self.sparse_collect_mapped(seq, total_pages, c0, c1, key_by_pid);
        let n_cand = cands.len();
        {
            let e = &cx.e;
            let sref = self.sparse.borrow();
            let st = sref.as_ref().unwrap();
            st.cand_keys_buf.write_range(slice_off * 4, &cand_keys);
            let cchunk = crate::sparse::E8_SCORE_CHUNK;
            let ea = E8ScoreArgs {
                slot: slot_i as u32,
                n_slots: n_slots as u32,
                n_cand: n_cand as u32,
                q_off,
                qclip_w,
                desc_pages: st.desc_pages as u32,
                pad1: 0,
                pad2: 0,
                tau,
                pad3: 0,
                cb_ptr: st.e8_cb_ptr(),
            };
            e.buf(&st.desc_buf, 0, 8);
            e.buf(&st.scores_buf, 0, 9);
            e.buf(&st.cand_keys_buf, slice_off * 4, 10);
            self.go(e, C_ATTN, "k_score_pages_e8", &ea, (n_cand.div_ceil(cchunk), NKV, 1), 256);
            e.unbind(10);
            e.unbind(8);
            e.unbind(9);
        }
        // Flush current command buffer to read back the tiny (n_cand * NKV * 3 * 4 B) score array from pinned RAM.
        let ncb = self.gpu.cmd();
        let oe = std::mem::replace(&mut cx.e, Enc::new(&ncb));
        oe.end();
        let ocb = cx.cb.replace(ncb).unwrap();
        ocb.commit();
        ocb.waitUntilCompleted();
        self.bind(&cx.e);

        let selection = {
            let sref = self.sparse.borrow();
            let st = sref.as_ref().unwrap();
            let raw = unsafe { std::slice::from_raw_parts(st.scores_buf.dev_ptr() as *const f32, n_cand * NKV * 3) };
            let (selection, tcut) = crate::sparse::select_mapped_rr_dual(&sinks, &cands, &recent, cfg, raw, NKV * 3);
            let dst = unsafe {
                std::slice::from_raw_parts_mut((self.page_sets.as_ref().expect("page sets").dev_ptr() as *mut u32)
                    .add(list_slot * self.list_stride()), selection.active.len())
            };
            dst.copy_from_slice(&selection.active);
            // Evaluate O(1) modular `e-means` parametric memory token from VRAM state for split 0.
            if sink_off != u32::MAX {
                if let Some(stb) = st.stein_tok_buf.as_ref() {
                    let mod_n = st.proto_mod_atoms.get();
                    let mod_ptr = if mod_n > 0 {
                        st.proto_mod_buf.borrow().as_ref().map_or(0, |b| b.dev_ptr() as u64)
                    } else { 0 };
                    let proto_ptr = st.stein_buf.as_ref().map_or(0, |b| b.dev_ptr() as u64);
                    if proto_ptr != 0 || mod_ptr != 0 {
                        st.tcut_buf.write_range(list_slot * NKV * 3 * 4, &tcut);
                        let req = E8BatchReq {
                            q_off, tau, slice_off: 0, n_mapped: 0,
                            n_sinks: sinks.len() as u32, n_cand: n_cand as u32,
                            top_k: cfg.top_k.min(n_cand) as u32, sel_off: 0,
                            prefetch_k: 0, pf_off: 0, seq: seq as u32,
                            list_slot: list_slot as u32, sink_off, cand_c0: 0, cand_c1: 0, proto_flags: 0,
                        };
                        let ring_cap = st.e8_req_ring.length() / std::mem::size_of::<E8BatchReq>();
                        let mut cur = st.e8_req_cur.get();
                        if cur + 1 > ring_cap { cur = 0; }
                        st.e8_req_cur.set(cur + 1);
                        let byte_off = cur * std::mem::size_of::<E8BatchReq>();
                        st.e8_req_ring.write_range(byte_off, &[req]);
                        let pa = ProtoEvalBArgs {
                            slot: slot_i as u32, n_slots: n_slots as u32, qclip_w, n_reqs: 1,
                            mod_n_atoms: mod_n as u32, pad1: 0, pad2: 0, mgf_c: st.proto_mgf_c,
                            reqs_ptr: (st.e8_req_ring.dev_ptr() as u64) + (byte_off as u64),
                            tcut_ptr: st.tcut_buf.dev_ptr() as u64,
                            proto_ptr,
                            atom_ptr: if Self::proto_atoms_on() { st.atom_buf.as_ref().map_or(0, |b| b.dev_ptr() as u64) } else { 0 },
                            mod_ptr,
                            out_ptr: stb.dev_ptr() as u64,
                        };
                        st.proto_eval_dispatches.set(st.proto_eval_dispatches.get() + 1);
                        self.go(&cx.e, C_ATTN, "k_proto_eval_b", &pa, (1, NKV, 1), 128);
                    }
                }
            }
            selection
        };
        self.pg_prefetch_pages(&selection.prefetch, slot_i, res_page);
        selection.active
    }

    /// Warm the host page cache with the pages outside the attended set. Only cold pages (below the
    /// paged disk tier's resident floor) have a file range; hints are issued once per selection and
    /// change nothing the kernel reads.
    fn pg_prefetch_pages(&self, pages: &[u32], slot_i: usize, res_page: usize) {
        if pages.is_empty() { return; }
        let dref = self.pgd();
        let Some(d) = dref.as_ref().filter(|d| d.on.get()) else { return };
        let mut n = 0u64;
        for &page in pages {
            let page = page as usize;
            if page >= res_page { continue; }
            let off = crate::pgdisk::file_off(d.n_pages_max, d.page_bytes, slot_i, page);
            crate::pgdisk::advise_willneed(&d.file, off, d.page_bytes as u64);
            n += 1;
        }
        if n > 0 {
            if let Some(st) = self.sparse.borrow().as_ref() {
                st.disk_pages_prefetched.set(st.disk_pages_prefetched.get() + n);
            }
        }
    }

    /// Stage ONLY the selected cold pages `cold_sel[r.sel0..r.sel1]` from `--kv-disk` into staging half `r.half`,
    /// skipping all unselected cold pages on disk.
    pub(super) fn pg_sparse_round(&self, cx: &mut Cx, r: crate::sparse::SparseDiskRound, cold_sel: &[u32], slot_i: usize, parity: usize) {
        let dref = self.pgd();
        let d = dref.as_ref().expect("sparse staging without a disk tier");
        let ncb = self.gpu.cmd();
        let oe = std::mem::replace(&mut cx.e, Enc::new(&ncb));
        oe.end();
        let ocb = cx.cb.replace(ncb).unwrap();
        ocb.commit();
        if let Some(h) = d.cur.replace(Some(r.half)) { d.pending.borrow_mut()[h] = Some(ocb); }
        if let Some(cb) = d.pending.borrow_mut()[r.half].take() { cb.waitUntilCompleted(); }
        self.bind(&cx.e);
        let (pb, np, ph) = (d.page_bytes, d.n_pages_max, d.per_half);
        let stg = d.stg.borrow();
        let pt = d.tabs[parity].dev_ptr() as *mut u32;
        let t0 = std::time::Instant::now();
        let mut total_bytes = 0usize;
        for (local_i, &logical_page) in cold_sel[r.sel0..r.sel1].iter().enumerate() {
            let spid = r.half * ph + local_i;
            let dst = unsafe { std::slice::from_raw_parts_mut((stg.dev_ptr() as *mut u8).add(spid * pb), pb) };
            d.file.read_exact_at(dst, crate::pgdisk::file_off(np, pb, slot_i, logical_page as usize)).expect("read sparse K/V page");
            unsafe { *pt.add(logical_page as usize) = spid as u32; }
            total_bytes += pb;
        }
        d.read_bytes.set(d.read_bytes.get() + total_bytes as u64);
        d.read_time.set(d.read_time.get() + t0.elapsed());
    }

    /// conv state and sliding-window K/V, to rerun the same decode steps; every layout (dense or
    /// paged, fp16 or kv8). A paged snapshot also carries its page-table meta blob (see `KvSnapshot`).
    pub fn snapshot(&self) -> KvSnapshot {
        assert!(!self.tier_on(), "the K/V snapshot needs the whole cache in memory (--kv-disk keeps part of it in a file)");
        let cs = unsafe { std::slice::from_raw_parts(self.cs.contents().as_ptr() as *const u8, self.cs.length()).to_vec() };
        let (kv, meta) = if self.paged_decode() {
            self.paged_snapshot()
        } else {
            (self.kv_swa.borrow().read_range::<u8>(0, self.kv_swa.borrow().length()), Vec::new())
        };
        KvSnapshot { cs, kv, meta }
    }
    /// put a snapshot back. Like the dense snapshot, the full-attention rows below the snapshot's
    /// position are not part of it: they must still be in the pool (nothing cleared it in between).
    pub fn restore(&self, s: &KvSnapshot) {
        assert!(!self.tier_on(), "the K/V snapshot needs the whole cache in memory (--kv-disk keeps part of it in a file)");
        unsafe { std::ptr::copy_nonoverlapping(s.cs.as_ptr(), self.cs.contents().as_ptr() as *mut u8, s.cs.len()); }
        if !self.paged_decode() {
            assert!(s.meta.is_empty(), "a paged snapshot cannot be restored into the dense rings");
            let kv = self.kv_swa.borrow();
            assert_eq!(s.kv.len(), kv.length(), "dense K/V snapshot width");
            unsafe { std::ptr::copy_nonoverlapping(s.kv.as_ptr(), kv.contents().as_ptr() as *mut u8, s.kv.len()); }
            return;
        }
        assert!(!s.meta.is_empty(), "a paged K/V snapshot carries the page-table meta blob");
        let meta = crate::kvsnap::Meta::decode(&s.meta);
        let pb = self.kind_page_bytes(0);
        let pids = {
            let mut pg = self.paged.borrow_mut();
            let p = pg.as_mut().expect("paged restore without a page pool");
            let pids = meta.apply(p);
            assert_eq!(pids.len() * p.swa.n_slots * pb + p.swa.tail_bytes + p.full.tail_bytes, s.kv.len(), "paged K/V snapshot payload width");
            pids
        };
        {
            let pg = self.paged.borrow();
            let p = pg.as_ref().unwrap();
            let mut at = 0;
            for pid in pids {
                for slot in 0..p.swa.n_slots {
                    p.swa.buf.write_range((slot * p.swa.n_pages + pid as usize) * pb, &s.kv[at..at + pb]);
                    at += pb;
                }
            }
            if p.swa.tail_bytes > 0 {
                p.swa.buf.write_range(p.swa.tail_base(), &s.kv[at..at + p.swa.tail_bytes]);
                at += p.swa.tail_bytes;
            }
            if p.full.tail_bytes > 0 {
                p.full.buf.write_range(p.full.tail_base(), &s.kv[at..at + p.full.tail_bytes]);
            }
        }
        // every restored entry, both step parities
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        for seq in 0..self.streams { self.paged_write_dirty(&e, seq, 0); self.paged_write_dirty(&e, seq, 1); }
        e.unbind(3);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        if let Some(st) = self.sparse.borrow().as_ref() {
            st.pid_gen.borrow_mut().fill(0);
            for s in &st.summarized_to { s.set(0); }
        }
        self.stein_reset_all();
    }
    /// the sliding-window pages of every stream as raw blocks, plus the page-table meta blob
    pub(super) fn paged_snapshot(&self) -> (Vec<u8>, Vec<u8>) {
        let pg = self.paged.borrow();
        let p = pg.as_ref().expect("paged snapshot without a page pool");
        let meta = crate::kvsnap::capture(p);
        let pb = self.kind_page_bytes(0);
        let mut kv = Vec::with_capacity(meta.page_count() * p.swa.n_slots * pb + p.swa.tail_bytes + p.full.tail_bytes);
        for s in &p.seqs {
            for &pid in s.swa.entries.iter().filter(|&&pid| pid != crate::paged::INVALID) {
                for slot in 0..p.swa.n_slots {
                    kv.extend_from_slice(&p.swa.buf.read_range::<u8>((slot * p.swa.n_pages + pid as usize) * pb, pb));
                }
            }
        }
        if p.swa.tail_bytes > 0 {
            kv.extend_from_slice(&p.swa.buf.read_range::<u8>(p.swa.tail_base(), p.swa.tail_bytes));
        }
        if p.full.tail_bytes > 0 {
            kv.extend_from_slice(&p.full.buf.read_range::<u8>(p.full.tail_base(), p.full.tail_bytes));
        }
        (kv, meta.encode())
    }
    /// dev: how peaked is full attention? After a prefill of `n` tokens in one chunk the arena still
    /// holds the last layer's prepared queries. For the last `nq` query tokens and every head: how many of its keys
    /// score within `margin` logits of the best one (keys further down contribute less than e^-margin of it).
    /// Relative bias is ignored (it only exists within 1024 tokens). Returns per margin the mean fraction of keys
    /// that are within it, and the worst head's fraction. Reads the cache through `kv_rows_bytes`, so it covers
    /// fp16 and kv8 records, the dense rings and the page pool alike.
    pub fn kv_screen(&self, n: usize, nq: usize, margins: &[f32]) -> Vec<(f32, f64, f64)> {
        assert!(nq > 0 && nq <= n && n <= self.chunk, "kvscreen reads the prepared queries of one prefill chunk");
        let b = self.ba.get();
        assert!(n <= b.cap, "kvscreen: the batch arena does not hold {n} token rows");
        let slot = N_PHYS - 1;
        assert!(!self.slot_kind[slot].0, "last layer is expected to be a full-attention layer");
        let mut within = vec![(0.0f64, 0.0f64); margins.len()];
        let mut cnt = 0usize;
        for g in 0..NKV {
            let keys = crate::kvrec::rows_to_f32_vec(&self.kv_rows_bytes(slot, 0, g, 0, n), self.kvb, HD);
            for t in n - nq..n { for hh in 0..3 {
                let h = g * 3 + hh;
                let (q, sink) = self.prepared_q(t, h);
                let sc: Vec<f32> = (0..=t).map(|j| {
                    let k = &keys[j * HD..(j + 1) * HD];
                    let mut a = [0f32; 8];
                    for c in (0..HD).step_by(8) { for u in 0..8 { a[u] += q[c + u] * k[c + u]; } }
                    a.iter().sum::<f32>()
                }).collect();
                let m = sc.iter().cloned().fold(sink, f32::max);
                for (i, &mg) in margins.iter().enumerate() {
                    let f = sc.iter().filter(|&&x| x > m - mg).count() as f64 / sc.len() as f64;
                    within[i].0 += f; within[i].1 = within[i].1.max(f);
                }
                cnt += 1;
            } }
        }
        margins.iter().zip(within).map(|(&m, (s, w))| (m, s / cnt as f64, w)).collect()
    }
    /// dev: the prepared query vector of head `head` (0..NH) at arena row `t` of the last prefill chunk,
    /// and that head's logit sink. Half rows on the fp16 attention path, f32 on the fallback.
    pub fn prepared_q(&self, t: usize, head: usize) -> (Vec<f32>, f32) {
        let b = self.ba.get();
        assert!(t < b.cap && head < NH, "prepared query {t}/{head} outside the batch arena");
        let act = self.act.borrow();
        let base = act.contents().as_ptr();
        let elem = (t * NH + head) * HD;
        let q = unsafe { std::slice::from_raw_parts((base as *const f32).add(b.qp as usize + elem), HD) }.to_vec();
        let sink = unsafe { *((base as *const f32).add(b.sink as usize + t * NH + head)) };
        (q, sink)
    }
    /// dev: raw bytes of the K/V cache holding real keys after `n` positions: (sliding-window, full-attention),
    /// per slot, K then V, group by group, in position order. Every record width and layout.
    pub fn kv_dump(&self, n: usize) -> (Vec<u8>, Vec<u8>) {
        assert!(n <= self.kv_capacity(), "kvdump: {n} positions are not cached");
        let (mut swa, mut full) = (Vec::new(), Vec::new());
        for slot in 0..N_SLOT {
            let (is_swa, _) = self.slot_kind[slot];
            let p0 = if is_swa { n.saturating_sub(self.swa_win) } else { 0 };
            for which in 0..2 { for g in 0..NKV {
                let rows = self.kv_rows_bytes(slot, which, g, p0, n);
                if is_swa { swa.extend_from_slice(&rows); } else { full.extend_from_slice(&rows); }
            } }
        }
        (swa, full)
    }

    pub fn reset(&self) {
        // the disk tier first: a spill has to go back to a full pool before the pool forgets its tables
        self.tier_reset();
        // paged: the next prefill maps every page it reads, so the pool only has to forget its tables
        if let Some(p) = self.paged.borrow_mut().as_mut() {
            self.gpu.sync();
            p.clear();
        }
        for seq in 0..self.streams {
            self.zero_tail_stream(0, seq);
            self.zero_tail_stream(1, seq);
        }
        if let Some(st) = self.sparse.borrow().as_ref() {
            for s in &st.summarized_to { s.set(0); }
            st.pid_gen.borrow_mut().fill(0);
            st.disk_pages_read.set(0);
            st.disk_pages_skipped.set(0);
            st.disk_pages_prefetched.set(0);
        }
        self.stein_reset_all();
        unsafe { std::ptr::write_bytes(self.cs.contents().as_ptr() as *mut u8, 0, self.cs.length()); }
        for m in self.embd_overrides.borrow_mut().iter_mut() { m.clear(); }
        for st in self.stream_think.borrow_mut().iter_mut() { *st = (0, false); }
        unsafe { std::ptr::write_bytes(self.qualia_think_state.contents().as_ptr() as *mut u8, 0, self.qualia_think_state.length()); }
        self.dspark_reset(None);
    }

    /// Register per-position raw vision embeddings for stream `seq` (injected without `tok_norm` during prefill).
    pub fn set_embd_overrides(&self, seq: usize, overrides: &[(usize, Vec<f32>)]) {
        self.assert_stream(seq);
        let mut maps = self.embd_overrides.borrow_mut();
        let m = &mut maps[seq];
        for (pos, v) in overrides {
            assert_eq!(v.len(), E, "vision embedding dim {} != model E={E}", v.len());
            m.insert(*pos, v.clone());
        }
    }

    /// Clear all registered vision embedding overrides for stream `seq`.
    pub fn clear_embd_overrides(&self, seq: usize) {
        if seq < self.streams {
            self.embd_overrides.borrow_mut()[seq].clear();
        }
    }

    /// Apply any registered vision embedding overrides for `(seq, p0, len, local_t0)` into `A[out_off]`.
    pub(super) fn apply_embd_overrides(&self, e: &Enc, out_off: u32, spans: &[(usize, usize, usize, usize)]) {
        let mut rows: Vec<u32> = Vec::new();
        let mut flat: Vec<f32> = Vec::new();
        {
            let maps = self.embd_overrides.borrow();
            for &(seq, p0, len, local_t0) in spans {
                let m = &maps[seq];
                if m.is_empty() { continue; }
                for dt in 0..len {
                    if let Some(v) = m.get(&(p0 + dt)) {
                        rows.push((local_t0 + dt) as u32);
                        flat.extend_from_slice(v);
                    }
                }
            }
        }
        if rows.is_empty() { return; }
        let n_ovr = rows.len();
        let embd_bytes = flat.len() * 4;
        let row_bytes = rows.len() * 4;
        // Ensure prior GPU work finished before reusing the shared staging buffers.
        self.gpu.sync();
        let mut slot = self.embd_ovr_buf.borrow_mut();
        let need_alloc = match slot.as_ref() {
            Some((eb, rb)) => eb.length() < embd_bytes || rb.length() < row_bytes,
            None => true,
        };
        if need_alloc {
            let eb = self.gpu.buffer(embd_bytes.max(64 * E * 4));
            let rb = self.gpu.buffer(row_bytes.max(64 * 4));
            *slot = Some((eb, rb));
        }
        let (eb, rb) = slot.as_ref().unwrap();
        eb.write_range(0, &flat);
        rb.write_range(0, &rows);
        let a = EmbedOvrArgs { out_off, n_ovr: n_ovr as u32, dim: E as u32, pad: 0 };
        e.buf(eb, 0, 8);
        e.buf(rb, 0, 9);
        self.go(e, C_EMBED, "k_embed_override", &a, (E.div_ceil(256), n_ovr, 1), 256);
        e.unbind(8);
        e.unbind(9);
    }

    /// Clear one stream: its pages, page tables and conv state; the other streams are untouched.
    /// Nothing may be in flight on the GPU.
    pub fn reset_stream(&self, seq: usize) {
        self.assert_stream(seq);
        self.clear_embd_overrides(seq);
        self.stream_think.borrow_mut()[seq] = (0, false);
        unsafe { *(self.qualia_think_state.contents().as_ptr() as *mut u32).add(seq) = 0; }
        self.dspark_reset(Some(seq));
        if let Some(st) = self.sparse.borrow().as_ref() {
            if seq < st.summarized_to.len() {
                st.summarized_to[seq].set(0);
            }
            if seq == 0 {
                st.disk_pages_read.set(0);
                st.disk_pages_skipped.set(0);
                st.disk_pages_prefetched.set(0);
            }
        }
        self.stein_reset_stream(seq);
        if seq == 0 {
            self.tier_reset();
        }
        if self.paged_decode() {
            self.gpu.sync();
            let mut pg = self.paged.borrow_mut();
            pg.as_mut().expect("paged pool").clear_seq(seq);
        }
        self.zero_tail_stream(0, seq);
        self.zero_tail_stream(1, seq);
        let (lo, n) = ((seq * N_SLOT * NCH * 3) as usize, N_SLOT * NCH * 3);
        unsafe {
            let p = (self.cs.contents().as_ptr() as *mut u8).add(lo * 4);
            std::ptr::write_bytes(p, 0, n * 4);
        }
    }

    pub(super) fn tok_base(&self, seq: usize) -> usize {
        self.assert_stream(seq);
        seq * (self.max_ctx + 8)
    }
    pub fn set_tokens(&self, start: usize, toks: &[u32]) { self.set_tokens_on(0, start, toks) }
    pub fn set_tokens_on(&self, seq: usize, start: usize, toks: &[u32]) {
        {
            let mut st = self.stream_think.borrow_mut();
            if start < st[seq].0 {
                st[seq] = (0, false);
            }
        }
        let start = self.tok_base(seq) + start;
        let p = self.toks.contents().as_ptr() as *mut i32;
        for (i, &t) in toks.iter().enumerate() { unsafe { *p.add(start + i) = t as i32; } }
    }
    pub fn arena(&self, off: u32, n: usize) -> Vec<f32> {
        unsafe { std::slice::from_raw_parts((self.act.borrow().contents().as_ptr() as *const f32).add(off as usize), n).to_vec() }
    }
    /// expert ids chosen by each of the 48 layer executions of the last decode step
    pub fn routes(&self) -> Vec<[u8; TOPK]> {
        let v = self.arena(self.ar.sel_log, 48 * 16);
        (0..48).map(|l| { let mut r = [0u8; TOPK]; for k in 0..TOPK { r[k] = v[l * 16 + k] as u8; } r }).collect()
    }
    pub fn token_at(&self, i: usize) -> u32 { self.token_at_on(0, i) }
    pub fn token_at_on(&self, seq: usize, i: usize) -> u32 {
        let i = self.tok_base(seq) + i;
        // `contents_ro_range` returns the base of the host shadow; the value lives at index i
        let t = &self.toks;
        let p = t.contents_ro_range(i * 4, 4);
        unsafe { *((p.as_ptr() as *const u8).add(i * 4) as *const i32) as u32 }
    }
    /// Direct 4-byte device read of one emitted token (safe across back-to-back pipelined steps
    /// without clearing `dirty_down` on unread adjacent token slots).
    pub fn read_token_dev_on(&self, seq: usize, i: usize) -> u32 {
        let idx = self.tok_base(seq) + i;
        self.toks.read_range::<i32>(idx * 4, 1)[0] as u32
    }
    pub fn logits(&self) -> &[f32] {
        // ROCm: pull only the logits range out of the arena (a whole-buffer sync would copy 4.5 MiB
        // and re-upload it on the next launch, and the sampler reads this every token)
        let a = self.act.borrow();
        let off = self.ar.logits as usize * 4;
        let p = a.contents_ro_range(off, self.n_vocab * 4);
        unsafe { std::slice::from_raw_parts((p.as_ptr() as *const f32).add(self.ar.logits as usize), self.n_vocab) }
    }

    /// The vector the LM head consumes (`output_mix` + `output_norm`) of stream `seq`'s last step:
    /// `E` floats out of `ar.fout`. The latent step (`crate::swarm`) feeds this back through `W_a`.
    /// Not `batch_logits_at`: that reads `n_vocab` floats and would over-read a hidden vector.
    /// Single-stream path only: `ar.fout` lives in the shared arena, so this is the last
    /// single-stream forward that ran (any `seq`). The batched path uses `batch_hidden_slot`.
    pub fn hidden_at(&self, _seq: usize) -> Vec<f32> {
        self.act.borrow().read_range::<f32>(self.ar.fout as usize * 4, E)
    }

    /// The `token_embd_norm` weight (the RMSNorm the layers see on an embedding row), `E` floats.
    pub fn tok_norm_weights(&self) -> Vec<f32> { self.pb.read_range::<f32>(self.tok_norm as usize, E) }

    /// One token-embedding row (raw input-embedding space, no norm). Used by the soft latent step,
    /// which mixes the model's own next-token distribution in the embedding dictionary.
    pub fn token_embd_row(&self, id: u32) -> Vec<f32> {
        let t = self.g.tensor("token_embd.weight");
        crate::swarm::fit::dequant_row(&self.g, t, id)
    }

    /// Zero every layer's learned relative-position bias table. NoPE means `B[|d|]` is the only
    /// positional signal a short-`d` bus can use; this is the no-positional-bias measurement arm.
    /// One-way (the table is restored by a fresh load), which is all a per-configuration arm needs.
    pub fn zero_rel_bias(&self) {
        let n = crate::engine::EXT * crate::engine::NREL;
        let zeros = vec![0.0f32; n];
        for l in &self.layers {
            // `Layer::rel_bias` is a byte offset into the parameter buffer
            self.pb.write_range::<f32>(l.rel_bias as usize, &zeros);
        }
    }

    /// Allocate a private page in `dst_seq`'s table of `kind` at logical page `dst_page` and return
    /// its pid (replacing whatever was mapped there). Part of `crate::swarm::bus`'s copy mode.
    pub fn alloc_page_at(&self, dst_seq: usize, kind: usize, dst_page: usize) -> u32 {
        self.gpu.sync();
        let mut pg = self.paged.borrow_mut();
        let p = pg.as_mut().expect("alloc_page_at requires paged KV");
        let pid = if kind == 0 { p.swa.pages.alloc() } else { p.full.pages.alloc() };
        p.share_page(dst_seq, kind, dst_page, pid);
        // `share_page` incremented the fresh page; drop the allocator's own reference
        if kind == 0 { p.swa.pages.release(pid); } else { p.full.pages.release(pid); }
        pid
    }

    /// Copy every K/V row of pid `src` to pid `dst` of the same pool (one `k_page_copy`). GPU idle.
    pub fn copy_page_rows(&self, kind: usize, src: u32, dst: u32) {
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        self.paged_page_copy(&e, kind, src, dst);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        if kind == 1 {
            if let Some(p) = self.paged.borrow_mut().as_mut() {
                p.full.pages.bump_gen(dst);
            }
        }
    }


}


/// The K/V storage layout an engine produces. A blob that does not match must be refused, never
/// reinterpreted. `fingerprint` covers weights, quantisation, `.qualia`, rope and geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvFormat {
    /// bytes per K/V element: 2 fp16, 1 kv8
    pub kvb: usize,
    /// full-attention page format (fp16, kv8, kivi64, kivi72)
    pub full_fmt: crate::kivi::KvFmt,
    /// SWA page format (fp16, kv8, kivi64, kivi72)
    pub swa_fmt: crate::kivi::KvFmt,
    pub n_full_slots: usize,
    /// 0 when the blob does not record a seam (e.g. a v1 `.ikv`)
    pub n_swa_slots: usize,
    pub full_page_bytes: usize,
    /// 0 when the blob does not record a seam
    pub swa_page_bytes: usize,
    /// 0 when the blob does not record a seam
    pub cs_bytes: usize,
    pub fingerprint: u64,
}

impl KvFormat {
    pub fn label(&self) -> &'static str {
        match (self.full_fmt, self.swa_fmt) {
            (crate::kivi::KvFmt::Kivi64, crate::kivi::KvFmt::Kivi64) => "kivi64",
            (crate::kivi::KvFmt::Kivi72, crate::kivi::KvFmt::Kivi72) => "kivi72",
            (crate::kivi::KvFmt::Kivi64, _) => "kivi64-full",
            (crate::kivi::KvFmt::Kivi72, _) => "kivi72-full",
            (_, crate::kivi::KvFmt::Kivi64) => "swa-kivi64",
            (_, crate::kivi::KvFmt::Kivi72) => "swa-kivi72",
            _ if self.kvb == 1 => "kv8",
            _ => "fp16",
        }
    }

    /// Refuse a blob that came from a different layout or model. Optional fields (`0`)
    /// are skipped so a v1 `.ikv` without a seam still validates; the fingerprint already covers
    /// vocab/rope/geometry.
    pub fn check(&self, want: &KvFormat) -> Result<(), String> {
        if self.kvb != want.kvb || self.full_fmt != want.full_fmt
            || (self.swa_page_bytes != 0 && self.swa_fmt != want.swa_fmt)
        {
            return Err(format!(
                "KV mode mismatch: blob is {} ({:?}/{:?}, {} B/elt), engine is {} ({:?}/{:?}, {} B/elt)",
                self.label(), self.full_fmt, self.swa_fmt, self.kvb,
                want.label(), want.full_fmt, want.swa_fmt, want.kvb));
        }
        if self.full_page_bytes != want.full_page_bytes
            || (self.swa_page_bytes != 0 && self.swa_page_bytes != want.swa_page_bytes)
        {
            return Err(format!(
                "KV page geometry mismatch: blob {}B full / {}B SWA, engine {}B / {}B",
                self.full_page_bytes, self.swa_page_bytes, want.full_page_bytes, want.swa_page_bytes));
        }
        if self.n_full_slots != want.n_full_slots
            || (self.n_swa_slots != 0 && self.n_swa_slots != want.n_swa_slots)
        {
            return Err(format!(
                "KV slot count mismatch: blob {} full / {} SWA, engine {} / {}",
                self.n_full_slots, self.n_swa_slots, want.n_full_slots, want.n_swa_slots));
        }
        if self.cs_bytes != 0 && self.cs_bytes != want.cs_bytes {
            return Err(format!("KV conv-seam width mismatch: blob {} B, engine {} B", self.cs_bytes, want.cs_bytes));
        }
        if self.fingerprint != want.fingerprint {
            return Err("K/V blob was produced by a different model".into());
        }
        Ok(())
    }
}
