//! Speculative block verification (verify_batch_on, --spec-loop, DSpark verify) & CS rollback.

use super::*;

/// Page-list slots the verify path adds after the prefill's and the decode's: one list per span for
/// the real rows and one for the dual-tail early rows (the two lists of a layer can differ). A verify
/// dispatch holds at most `SPEC_MAX_VERIFY` tokens, so a run names at most that many spans.
pub(super) fn page_set_slots() -> usize { 2 * crate::specdec::SPEC_MAX_VERIFY }

#[derive(Clone, Copy)]
pub(super) struct VerifySpan {
    pub seq: usize,
    pub pos0: usize,
    pub slice0: usize,
    pub ntok: usize,
}

impl Engine {
    /// This run's page-set slot for span `span`: after the prefill's and the decode's lists.
    fn span_set_slot(&self, span: usize, early: bool) -> usize {
        kv::page_set_slots(self.streams) + if early { crate::specdec::SPEC_MAX_VERIFY } else { 0 } + span
    }

    /// Verify `tokens` (`1..=8` consecutive tokens starting at `pos` on stream `seq`) in ONE
    /// batched-decode GEMV/MoE pass on paged KV, returning the `tokens.len()` greedy target argmaxes.
    /// Full logits for each verify position `b` remain readable via `self.batch_logits(b)`.
    /// Caller MUST follow with `self.commit_verify_on(seq, pos, acc, tokens.len())` to finalize
    /// the accepted prefix `1..=tokens.len()` and roll back conv state & rejected pages!
    pub fn verify_batch_on(&self, seq: usize, pos: usize, tokens: &[u32]) -> Vec<u32> {
        self.verify_batch_multi(&[(seq, pos, tokens)]).pop().unwrap()
    }

    /// Multi-stream packed speculative verification: verifies `blocks = [(seq, pos0, tokens), ...]`
    /// with `sum(tokens.len()) <= SPEC_MAX_VERIFY_WIDE (160)` in ONE shared target forward pass.
    /// Small rounds (`<= 8` tokens) run the exact `BatchDec` GEMV path; wide rounds (`> 8` tokens,
    /// up to `MAX_BATCH = 64` streams) run the unified tiled-GEMM `BArena` path (`k_gemm_qx`,
    /// `k_moe_gemm_q9/q10`, `k_moe_down_q`, `k_gemm_f16_sm16`, `cd_batched`, Quest + VRAM hot-cache,
    /// async SDMA `w_stream`) with full 48-slot conv-state rollback.
    pub fn verify_batch_multi(&self, blocks: &[(usize, usize, &[u32])]) -> Vec<Vec<u32>> {
        self.verify_batch_multi_ex(blocks, true)
    }

    /// Like `verify_batch_multi`, with `need_logits = false` allowing wide greedy rounds to chunk
    /// the LM head inside existing `BArena` scratch (0 extra logits VRAM!).
    pub fn verify_batch_multi_ex(&self, blocks: &[(usize, usize, &[u32])], need_logits: bool) -> Vec<Vec<u32>> {
        self.verify_batch_multi_topk(blocks, None, need_logits).0
    }

    /// Multi-stream speculative verification with optional GPU top-K extraction (`row_topk`, length
    /// `sum(tokens.len())`, each `K` in `1..=128`): runs `k_topk_logits_b` on GPU and transfers only
    /// `<= 160 KiB` total instead of up to `160 MiB` of full-vocab logits!
    pub fn verify_batch_multi_topk(
        &self,
        blocks: &[(usize, usize, &[u32])],
        row_topk: Option<&[u32]>,
        need_logits: bool,
    ) -> (Vec<Vec<u32>>, Option<Vec<Vec<(f32, u32)>>>) {
        assert!(!blocks.is_empty(), "verify_batch_multi requires at least one block");
        assert!(self.paged_decode(), "verify_batch_multi requires paged KV (INK_PAGED_KV=1)");
        assert!(!self.tier_on(), "verify_batch_multi does not run with --kv-disk active");
        assert!(!fuse_mix());

        let mut spans = Vec::with_capacity(blocks.len());
        let mut total_ntok = 0usize;
        let mut qsegs = Vec::with_capacity(blocks.len());
        for &(seq, pos0, tokens) in blocks {
            let n = tokens.len();
            assert!(n >= 1 && n <= crate::specdec::SPEC_MAX_VERIFY,
                "verify block len {n} out of range 1..={}", crate::specdec::SPEC_MAX_VERIFY);
            assert!(seq < self.streams, "stream {seq} of {}", self.streams);
            assert!(pos0 + n < self.max_ctx, "verify block exceeds max_ctx");
            spans.push(VerifySpan { seq, pos0, slice0: total_ntok, ntok: n });
            qsegs.push(PackedSeg {
                seq, p0: pos0, len: n, want_logits: true,
                sample: BatchSample::greedy(), swa_min_kpos: self.swa_min_kpos(seq),
            });
            total_ntok += n;
        }
        assert!(total_ntok <= crate::specdec::SPEC_MAX_VERIFY_WIDE,
            "verify_batch_multi total_ntok={total_ntok} exceeds SPEC_MAX_VERIFY_WIDE ({})",
            crate::specdec::SPEC_MAX_VERIFY_WIDE);
        if let Some(ks) = row_topk {
            assert_eq!(ks.len(), total_ntok, "row_topk length mismatch");
        }

        if total_ntok > crate::specdec::SPEC_MAX_VERIFY {
            return self.verify_batch_multi_wide(blocks, &spans, &qsegs, total_ntok, row_topk, need_logits);
        }

        self.wide_logits_view.set(None);
        self.wide_topk_view.set(None);
        self.ensure_spec_scratch();
        self.spec.borrow_mut().as_mut().unwrap().last_hist_stride = crate::specdec::SPEC_MAX_VERIFY;
        let alpha = self.loop_cd.get();
        let cd_pass = self.loop_cd_pass.get().min(N_PASS - 1);
        let cd = alpha != 0.0;
        // One contrast tail pass for the whole block. A packed tail writes the contrast K/V row of every
        // token before any query runs, so the contrast at token `b` reads the contrast rows it wrote for
        // the tokens below it where decode reads the real ones: the verify is an approximation of decode
        // in the contrast term (docs/loop-cd.md), one tail pass for the block instead of one per token.
        // Spans of one token cannot read each other (each has its own page table).
        let dual_tail = cd && self.dual_tail_enabled(total_ntok);

        // The spare slices `total_ntok..2*total_ntok` hold the `cd_pass` state vectors until the tail
        // has run: `dual_tail` reads them as the extra rows, the per-token walk as its input states.
        self.batch_arena_ex(if dual_tail { total_ntok * 2 } else { total_ntok }, total_ntok);
        for &(seq, pos0, tokens) in blocks {
            self.set_tokens_on(seq, pos0, tokens);
            if self.sparse_on() {
                let done_pages = pos0 / crate::paged::KV_BLK;
                if done_pages > 0 {
                    self.summarize_full_pages(seq, done_pages, pos0);
                }
            }
        }
        self.prepare_qualia_think_packed(&qsegs);

        let seq_map = 0u64;
        let bd = self.batched.borrow();
        let d = bd.as_ref().unwrap();

        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind_batch(&e, d);
        self.wstream_begin(total_ntok);

        // 1. Snapshot all 48 slots' CS for every participating stream into its `spec.cs_pre` slot.
        {
            let n = (N_SLOT * NCH * 3) as u32;
            let sp = self.spec.borrow();
            let cs_pre = &sp.as_ref().unwrap().cs_pre;
            for s in &spans {
                let off = self.cs_off(s.seq, 0);
                e.buf(cs_pre, s.seq * (n as usize) * 4, 8);
                self.go(&e, C_LOOPCD, "k_loopcd_cs", &CsBakArgs { off, n, dir: 0, pad: 0 }, ((n as usize).div_ceil(256), 1, 1), 256);
            }
            e.unbind(8);
        }

        // 2. Prepare paged KV tables for every stream's `[pos0 .. pos0 + ntok)` & sync BOTH parities.
        for s in &spans {
            let copies = {
                let mut pg = self.paged.borrow_mut();
                pg.as_mut().unwrap().prepare_verify(s.seq, s.pos0, s.ntok)
            };
            for (kind, src, dst) in copies { self.paged_page_copy(&e, kind, src, dst); }
            self.paged_write_dirty(&e, s.seq, 0);
            self.paged_write_dirty(&e, s.seq, 1);
        }

        // 3. Embed all `total_ntok` tokens into contiguous arena slices `0..total_ntok`.
        for s in &spans {
            for b in 0..s.ntok {
                let base = ((s.slice0 + b) * d.stride) as u32;
                let ea = EmbedArgs {
                    emb_lo: self.tok_embd.off as u32, emb_hi: (self.tok_embd.off >> 32) as u32,
                    row_bytes: self.tok_embd.row_bytes, norm_off: self.tok_norm, out0: base, out1: base,
                    tok_index: (self.tok_base(s.seq) + s.pos0 + b) as u32, ty: self.tok_embd.ty, eps: self.eps,
                };
                self.go(&e, C_EMBED, "k_embed", &ea, (1, 1, 1), 256);
            }
        }

        // 4. Shared forward pass through prelude, 3 loop passes (+ --loop-cd contrast), and tail.
        self.done.set(0);
        let mut va = VecAlloc { next: 1, n: N_VEC };
        let mut cur_blocks: Vec<usize> = Vec::new();
        let mut cur = 0usize;

        let tap_on = self.dspark_enabled();
        for ip in 0..LOOP_START {
            if tap_on && ip == 5 { self.dspark_copy_tap(&cb, &d.buf, Arena::vec(cur), d.stride as u32, total_ntok, 0); }
            cur = self.layer_verify_multi(&e, &spans, None, total_ntok, seq_map, d, ip, ip, cur, &mut cur_blocks, None, &mut va, &[], true);
        }
        let prelude = cur;
        let prelude_blocks = cur_blocks.clone();
        let mut bank = (0usize, 0usize);
        let mut saved_nvec = 0usize;
        for pass in 0..N_PASS {
            if pass > 0 { cur = prelude; cur_blocks = prelude_blocks.clone(); }
            let msg = if pass > 0 { Some(bank) } else { None };
            let pinned: Vec<usize> = { let mut p = vec![prelude]; if pass > 0 { p.push(bank.0); p.push(bank.1); } p };
            for ip in LOOP_START..LOOP_END {
                if tap_on && pass == 1 && ip == 11 { self.dspark_copy_tap(&cb, &d.buf, Arena::vec(cur), d.stride as u32, total_ntok, 1); }
                if tap_on && pass == 2 && ip == 17 { self.dspark_copy_tap(&cb, &d.buf, Arena::vec(cur), d.stride as u32, total_ntok, 2); }
                cur = self.layer_verify_multi(&e, &spans, None, total_ntok, seq_map, d, slot_of(pass, ip), ip, cur, &mut cur_blocks, msg, &mut va, &pinned, true);
            }
            bank = (*cur_blocks.get(prelude_blocks.len() + 1).unwrap_or(&0), cur);
            if cd && pass == cd_pass {
                if dual_tail {
                    // Save Pass-`cd_pass` hidden states [cur_blocks.., cur] into `ar.msg[0..4]` of
                    // free slices `total_ntok..2*total_ntok` (completely disjoint from `Arena::vec(0..16)`
                    // and untouched by Pass 1/2!).
                    let nvec = cur_blocks.len() + 1;
                    assert!(nvec <= 4, "dual_tail expected <= 4 state vectors, got {nvec}");
                    saved_nvec = nvec;
                    for b in 0..total_ntok {
                        let s_src = (b * d.stride) as u32;
                        let s_dst = ((total_ntok + b) * d.stride) as u32;
                        for (vi, &v) in cur_blocks.iter().enumerate() {
                            self.copy_f32(&e, &d.buf, s_src + Arena::vec(v), &d.buf, s_dst + self.ar.msg[vi], E as u32);
                        }
                        self.copy_f32(&e, &d.buf, s_src + Arena::vec(cur), &d.buf, s_dst + self.ar.msg[cur_blocks.len()], E as u32);
                    }
                } else {
                    // One token, nothing else in the block to read: the packed tail is exact and cheap
                    self.contrast_logits_verify_multi(&e, &spans, total_ntok, seq_map, d, cur, &cur_blocks, prelude);
                }
            }
        }
        if dual_tail {
            // Align saved Pass-`cd_pass` state vectors from `ar.msg[0..4]` into Pass 2's exact
            // arena vector slots `[cur_blocks.., cur]` so layers 18..23 batch both rows 1x!
            assert_eq!(saved_nvec, cur_blocks.len() + 1);
            for b in 0..total_ntok {
                let s_dst = ((total_ntok + b) * d.stride) as u32;
                for (vi, &v) in cur_blocks.iter().enumerate() {
                    self.copy_f32(&e, &d.buf, s_dst + self.ar.msg[vi], &d.buf, s_dst + Arena::vec(v), E as u32);
                }
                self.copy_f32(&e, &d.buf, s_dst + self.ar.msg[cur_blocks.len()], &d.buf, s_dst + Arena::vec(cur), E as u32);
            }
            for sp in &spans { self.cs_bak(&e, sp.seq, 0); }
            let early_spans: Vec<VerifySpan> = spans.iter()
                .map(|sp| VerifySpan { slice0: sp.slice0 + total_ntok, ..*sp })
                .collect();
            for ip in LOOP_END..N_PHYS {
                cur = self.layer_verify_multi(&e, &spans, Some(&early_spans), total_ntok, seq_map, d, ip, ip, cur, &mut cur_blocks, None, &mut va, &[], true);
            }
        } else {
            for ip in LOOP_END..N_PHYS {
                cur = self.layer_verify_multi(&e, &spans, None, total_ntok, seq_map, d, ip, ip, cur, &mut cur_blocks, None, &mut va, &[], true);
            }
        }

        // 5. Output mix + lm_head (`--loop-cd` Soft-APC or legacy) + greedy argmax into compact token slots.
        let cd_mode = self.loop_cd_mode();
        if cd {
            if dual_tail {
                self.output_mix_batch(&e, cur, &cur_blocks, self.ar.fout, d, total_ntok * 2);
                if tap_on { self.dspark_copy_tap(&cb, &d.buf, self.ar.fout, d.stride as u32, total_ntok, 3); }
                for b in 0..total_ntok {
                    let src = ((total_ntok + b) * d.stride) as u32 + self.ar.fout;
                    let dst = (b * d.stride) as u32 + self.ar.fout2;
                    self.copy_f32(&e, &d.buf, src, &d.buf, dst, E as u32);
                }
            } else {
                self.output_mix_batch(&e, cur, &cur_blocks, self.ar.fout, d, total_ntok);
                if tap_on { self.dspark_copy_tap(&cb, &d.buf, self.ar.fout, d.stride as u32, total_ntok, 3); }
            }
            if cd_mode == LoopCdMode::Legacy {
                self.mv_loopcd_batch(&e, self.ar.fout, self.ar.fout2, alpha, d, total_ntok);
            } else {
                self.mv_lmhead_batch_chunk(&e, self.ar.fout, d, 0, total_ntok);
                self.apply_vhead_softapc(
                    &e, total_ntok, self.ar.fout2, d.stride as u32,
                    d.logits_off, d.logits_stride as u32,
                    d.logits_off + d.amax_rel, d.logits_stride as u32,
                    alpha,
                );
            }
        } else {
            self.output_logits_batch(&e, cur, &cur_blocks, d, total_ntok);
            if tap_on { self.dspark_copy_tap(&cb, &d.buf, self.ar.fout, d.stride as u32, total_ntok, 3); }
        }
        self.apply_qualia_logits(&e, d.logits_off, d.logits_stride as u32, total_ntok);
        let nparts = 128u32;
        let co = self.compact_tok_off() as u32;
        let mut am = ArgmaxBatchArgs {
            logits_off: d.logits_off, n: self.n_vocab as u32, part_off: d.logits_off + d.amax_rel, nparts,
            tstride: d.logits_stride as u32, ntok: total_ntok as u32, compact_off: u32::MAX, pad: 0, out_idx: [0; 64],
        };
        for b in 0..total_ntok { am.out_idx[b] = co + b as u32; }
        self.go(&e, C_ARGMAX, "k_argmax_b1", &am, (nparts as usize, total_ntok, 1), 1024);
        self.go(&e, C_ARGMAX, "k_argmax_b2", &am, (total_ntok, 1, 1), 32);
        if let Some(ks) = row_topk {
            let mut tk = TopkLogitsBArgs {
                logits_off: d.logits_off,
                n: self.n_vocab as u32,
                topk_off: d.logits_off + d.amax_rel,
                tstride: d.logits_stride as u32,
                ntok: total_ntok as u32,
                pad0: 0,
                pad1: 0,
                pad2: 0,
                top_k: [1; 64],
            };
            for b in 0..total_ntok { tk.top_k[b] = ks[b].clamp(1, 128); }
            self.go(&e, C_ARGMAX, "k_topk_logits_b", &tk, (total_ntok, 1, 1), 256);
        }
        // `--logits-dump`: per-row summaries after the argmax, read by `logit_stats_rows`
        if crate::logit_dump::enabled() {
            self.encode_logit_stats(&e, &d.buf, total_ntok, d.logits_stride as u32, d.logits_off, false);
        }

        self.wstream_end();
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        let flat = self.read_compact_tokens(total_ntok);
        let ams = spans.iter().map(|s| flat[s.slice0..s.slice0 + s.ntok].to_vec()).collect();
        let topk_out = row_topk.map(|ks| {
            let mut rows = Vec::with_capacity(total_ntok);
            for b in 0..total_ntok {
                let k = ks[b].clamp(1, 128) as usize;
                let off = d.logits_off as usize + b * d.logits_stride + d.amax_rel as usize;
                let raw = d.buf.read_range::<f32>(off * 4, 256);
                let mut row = Vec::with_capacity(k);
                for j in 0..k {
                    row.push((raw[j], raw[128 + j].to_bits()));
                }
                rows.push(row);
            }
            rows
        });
        (ams, topk_out)
    }

    /// Wide tiled-GEMM multi-stream verification (`9..=SPEC_MAX_VERIFY_WIDE` tokens across up to
    /// `MAX_BATCH` streams) built on `encode_prefill_packed_wide_verify` + `SpecScratch` rollback.
    fn verify_batch_multi_wide(
        &self,
        blocks: &[(usize, usize, &[u32])],
        spans: &[VerifySpan],
        qsegs: &[PackedSeg],
        total_ntok: usize,
        row_topk: Option<&[u32]>,
        need_logits: bool,
    ) -> (Vec<Vec<u32>>, Option<Vec<Vec<(f32, u32)>>>) {
        assert!(self.loop_kv.is_per_loop(), "wide multi-stream verify requires per-loop KV");
        let hist_stride = self.ensure_spec_hist_cap(total_ntok);
        if self.ba.get().cap < total_ntok {
            self.gpu.sync();
            self.ensure_batch(total_ntok);
        }
        for &(seq, pos0, tokens) in blocks {
            self.set_tokens_on(seq, pos0, tokens);
            if self.sparse_on() {
                let done_pages = pos0 / crate::paged::KV_BLK;
                if done_pages > 0 {
                    self.summarize_full_pages(seq, done_pages, pos0);
                }
            }
        }
        let cb = self.gpu.cmd();
        {
            let e = Enc::new(&cb);
            self.bind(&e);
            // 1. Snapshot all 48 slots' 3-tap CS for every participating stream into `spec.cs_pre`.
            {
                let n = (N_SLOT * NCH * 3) as u32;
                let sp = self.spec.borrow();
                let cs_pre = &sp.as_ref().unwrap().cs_pre;
                for s in spans {
                    let off = self.cs_off(s.seq, 0);
                    e.buf(cs_pre, s.seq * (n as usize) * 4, 8);
                    self.go(&e, C_LOOPCD, "k_loopcd_cs", &CsBakArgs { off, n, dir: 0, pad: 0 }, ((n as usize).div_ceil(256), 1, 1), 256);
                }
                e.unbind(8);
            }
            // 2. Prepare paged KV tables for every stream's `[pos0 .. pos0 + ntok)` & sync BOTH parities.
            for s in spans {
                let copies = {
                    let mut pg = self.paged.borrow_mut();
                    pg.as_mut().unwrap().prepare_verify(s.seq, s.pos0, s.ntok)
                };
                for (kind, src, dst) in copies { self.paged_page_copy(&e, kind, src, dst); }
                self.paged_write_dirty(&e, s.seq, 0);
                self.paged_write_dirty(&e, s.seq, 1);
            }
            e.end();
        }
        // 3. Run ONE unified tiled-GEMM forward pass + hist capture + batched LM head + GPU argmax/top-K!
        self.encode_prefill_packed_wide_verify(&cb, qsegs, hist_stride, need_logits, row_topk);
        cb.commit();
        cb.waitUntilCompleted();
        let flat = self.read_compact_tokens(total_ntok);
        let ams = spans.iter().map(|s| flat[s.slice0..s.slice0 + s.ntok].to_vec()).collect();
        let topk_out = row_topk.map(|ks| {
            let (topk_off, n_rows) = self.wide_topk_view.get().expect("wide_topk_view missing");
            assert_eq!(n_rows, total_ntok);
            // ONE single compact PCIe D2H copy (<= 160 KiB for 160 rows!) instead of 160 MiB!
            let raw = self.act.borrow().read_range::<f32>(topk_off * 4, total_ntok * 256);
            let mut rows = Vec::with_capacity(total_ntok);
            for b in 0..total_ntok {
                let k = ks[b].clamp(1, 128) as usize;
                let base = b * 256;
                let mut row = Vec::with_capacity(k);
                for j in 0..k {
                    row.push((raw[base + j], raw[base + 128 + j].to_bits()));
                }
                rows.push(row);
            }
            rows
        });
        (ams, topk_out)
    }

    /// Commit the accepted prefix `[pos .. pos + acc)` (`1 <= acc <= ntok`) of a `verify_batch_on`
    /// call: releases any rejected pages, retires dead SWA pages, and restores all 48 slots' 3-tap
    /// conv state to exact position `pos + acc` when `acc < ntok`.
    pub fn commit_verify_on(&self, seq: usize, pos: usize, acc: usize, ntok: usize) {
        self.commit_verify_multi(&[(seq, pos, 0, acc, ntok)]);
    }

    /// Restore all 48 slots' 3-tap conv state of `seq` to the state after `acc` tokens of the verify
    /// block that starts at slice `slice0`, from `spec.cs_pre` + the real tail's `spec.hist`.
    fn spec_cs_restore(&self, e: &Enc, seq: usize, acc: usize, slice0: usize) {
        let sp = self.spec.borrow();
        let s = sp.as_ref().expect("spec scratch");
        e.buf(&s.hist, 0, 9);
        e.buf(&s.cs_pre, seq * N_SLOT * NCH * 3 * 4, 8);
        let a = SpecCsRestoreArgs {
            cs_base: self.cs_off(seq, 0),
            acc: acc as u32,
            n_total: (N_SLOT * NCH) as u32,
            slice0: slice0 as u32,
            hist_stride: s.last_hist_stride as u32,
            pad0: 0, pad1: 0, pad2: 0,
        };
        self.go(e, C_LOOPCD, "k_spec_cs_restore", &a, ((N_SLOT * NCH).div_ceil(256), 1, 1), 256);
        e.unbind(8);
        e.unbind(9);
    }

    /// Commit accepted prefixes for all streams verified in `verify_batch_multi`:
    /// each tuple is `(seq, pos0, slice0, acc, ntok)`.
    pub fn commit_verify_multi(&self, commits: &[(usize, usize, usize, usize, usize)]) {
        if commits.is_empty() { return; }
        {
            let mut pg = self.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            for &(seq, pos, _slice0, acc, ntok) in commits {
                p.commit_verify(seq, pos, acc, ntok);
            }
        }
        if self.has_think_only_qualia() {
            for &(seq, pos, _slice0, acc, _ntok) in commits {
                if pos + acc > 0 {
                    let st = self.sync_think_state(seq, pos + acc - 1);
                    unsafe { *(self.qualia_think_state.contents().as_ptr() as *mut u32).add(seq) = st as u32; }
                }
            }
        }
        let any_rollback = commits.iter().any(|&(_, _, _, acc, ntok)| acc < ntok);
        let any_kivi_seal = self.any_kivi() && commits.iter().any(|&(_, pos, _, acc, _)| {
            (pos + acc) / crate::paged::KV_BLK > pos / crate::paged::KV_BLK
        });
        if any_rollback || any_kivi_seal {
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind(&e);
            for &(seq, pos, slice0, acc, ntok) in commits {
                if acc < ntok {
                    self.paged_write_dirty(&e, seq, 0);
                    self.paged_write_dirty(&e, seq, 1);
                    self.spec_cs_restore(&e, seq, acc, slice0);
                }
                if self.any_kivi() && (pos + acc) / crate::paged::KV_BLK > pos / crate::paged::KV_BLK {
                    self.kivi_seal_tail_on(&e, seq, pos / crate::paged::KV_BLK, (pos + acc) % crate::paged::KV_BLK, 0);
                }
            }
            e.end();
            cb.commit();
            // Same FIFO HIP stream: no host sync needed before `dspark_inject_taps_slice` / next GPU step!
        }
        if self.dspark_enabled() {
            for &(seq, pos, slice0, acc, ntok) in commits {
                if let Some(ds) = self.dspark.borrow().as_ref() {
                    ds.observe_accept(seq, ntok.saturating_sub(1), acc.saturating_sub(1));
                }
                self.dspark_inject_taps_slice(seq, pos, slice0, acc);
            }
        }
        if self.sparse_on() {
            for &(seq, pos, _slice0, acc, _ntok) in commits {
                let done_pages = (pos + acc) / crate::paged::KV_BLK;
                self.summarize_full_pages(seq, done_pages, pos + acc);
            }
        }
    }

    /// Zero-VRAM shared-prefix loop-skipping self-speculation round (`--spec-loop`).
    ///
    /// Drafts `k_draft` tokens (`1..=7`) from `tok0` at `pos0` using one of:
    /// - `SpecLoopMode::L2t`: `Prelude (6L) -> Pass 2 KV slots (12L, no-msg) -> Tail (6L)` (no loopcd;
    ///   reuses exact Prelude `slots 0..6` in verify)
    /// - `SpecLoopMode::L02`: `Prelude (6L) -> Loop 0 (12L) -> Loop 2 (12L) -> Tail (6L)` (no Loop 1, no loopcd;
    ///   reuses exact Prelude + Loop 0 `slots 0..18` in verify)
    /// - `SpecLoopMode::L0` : `Prelude (6L) -> Loop 0 (12L) -> Tail (6L)` (no Loop 1/2, no loopcd;
    ///   reuses exact Prelude + Loop 0 `slots 0..18` in verify)
    ///
    /// Restores every non-kept slot's conv state (`slots_keep..48`, including Tail `18..24` and
    /// Pass 2 `36..48`) back to `pos0` from `spec.cs_pre`, then verifies ALL `T = k_draft + 1`
    /// tokens starting directly at Pass 0 (`L2t`) or Pass 1 (`L02`/`L0`) + Real Tail + optional
    /// Contrast Tail / fused LoopCD LM head!
    ///
    /// Returns `(drafts, draft_dists, target_argmaxes)`. Full target logits for verify slot `b`
    /// remain readable via `self.batch_logits(b)`. Caller MUST follow with
    /// `self.commit_spec_loop_on(seq, pos0, acc, drafts.len() + 1, mode)`.
    pub fn spec_loop_round_on(
        &self,
        seq: usize,
        pos0: usize,
        tok0: u32,
        k_draft: usize,
        mode: crate::specdec::SpecLoopMode,
        mut draft_sampler: Option<&mut crate::sampler::Sampler>,
    ) -> (Vec<u32>, Option<Vec<crate::specdec::DraftDist>>, Vec<u32>) {
        use crate::specdec::{DraftDist, SpecLoopMode};
        assert!(mode != SpecLoopMode::Off && k_draft >= 1 && k_draft < crate::specdec::SPEC_MAX_VERIFY);
        assert!(self.paged_decode(), "spec_loop_round_on requires paged KV");
        assert!(seq < self.streams && pos0 + k_draft + 1 < self.max_ctx);
        assert!(!self.tier_on() && !fuse_mix());

        let ntok = k_draft + 1;
        self.ensure_spec_loop_scratch();
        self.batch_arena(ntok);

        let bd = self.batched.borrow();
        let d = bd.as_ref().unwrap();
        let is_l2t = mode == SpecLoopMode::L2t;
        let slots_keep = if is_l2t { LOOP_START } else { LOOP_END }; // 6 for L2t, 18 for L02/L0
        let cs_l0_stride = (slots_keep * NCH * 3) as u32;
        // Restore EVERY non-kept slot (`slots_keep..48`), crucially including Tail `slots 18..24`
        // (`slot_of(0, 18..24) == 18..24`) and Pass 2 `slots 36..48` touched during drafting!
        let cs_restore_off = (slots_keep * NCH * 3) as u32;
        let cs_restore_n = ((N_SLOT - slots_keep) * NCH * 3) as u32;
        let alpha = self.loop_cd.get();
        let cd_pass = self.loop_cd_pass.get().min(N_PASS - 1);
        let cd = alpha != 0.0;

        let greedy = draft_sampler.is_none();
        let ar = self.ar;
        let mut drafts = Vec::with_capacity(k_draft);
        let mut draft_dists = if greedy { None } else { Some(Vec::with_capacity(k_draft)) };

        // Write tok0 at pos0. In greedy mode, setup + all K drafts + bonus + full verify run in ONE
        // single GPU command buffer (zero intermediate CPU-GPU syncs!): each draft step's k_argmax2
        // writes `toks[pos0 + b + 1]` directly on GPU for the next step's k_embed!
        self.set_tokens_on(seq, pos0, &[tok0]);
        let think_qualia = self.has_think_only_qualia();
        if think_qualia {
            self.sync_qualia_think_on(seq, pos0);
        }

        let mut cb_fused = if greedy { Some(self.gpu.cmd()) } else { None };
        let mut cx_fused = cb_fused.as_ref().map(|cb| Cx { e: Enc::new(cb), cb: None });

        // Under KIVI, pin `tail_pos0` to `pos0 & !31` for the whole draft+verify round so cross-page
        // draft blocks keep all `<= 8` tokens inside the 40-row `tail_buf` until `commit_spec_loop_on` seals!
        let prev_kivi_tp0 = self.kivi_tail_pos0_override.replace(
            self.any_kivi().then_some(pos0 & !(crate::paged::KV_BLK - 1))
        );

        // 0. Snapshot all 48 slots' CS at pos0 and prepare paged KV tables for [pos0 .. pos0 + ntok).
        {
            let copies = {
                let mut pg = self.paged.borrow_mut();
                pg.as_mut().unwrap().prepare_verify(seq, pos0, ntok)
            };
            let run_setup = |e: &Enc| {
                self.bind(e);
                let n = (N_SLOT * NCH * 3) as u32;
                let off = self.cs_off(seq, 0);
                {
                    let sp = self.spec.borrow();
                    e.buf(&sp.as_ref().unwrap().cs_pre, seq * N_SLOT * NCH * 3 * 4, 8);
                }
                self.go(e, C_LOOPCD, "k_loopcd_cs", &CsBakArgs { off, n, dir: 0, pad: 0 }, ((n as usize).div_ceil(256), 1, 1), 256);
                e.unbind(8);
                for &(kind, src, dst) in &copies { self.paged_page_copy(e, kind, src, dst); }
                self.paged_write_dirty(e, seq, 0);
                self.paged_write_dirty(e, seq, 1);
            };
            if let Some(cx) = cx_fused.as_mut() {
                run_setup(&cx.e);
            } else {
                let cb = self.gpu.cmd();
                let e = Enc::new(&cb);
                run_setup(&e);
                e.end();
                cb.commit();
                cb.waitUntilCompleted();
            }
        }

        // Deterministic VecAlloc indices captured on b = 0 (identical for all b).
        let mut saved_prelude = 0usize;
        let mut saved_prelude_blocks: Vec<usize> = Vec::new();
        let mut saved_bank0 = (0usize, 0usize);
        let mut saved_cur0 = 0usize;
        let mut saved_blocks0: Vec<usize> = Vec::new();
        let mut cur_tok = tok0;

        // 1. Draft `k_draft` tokens autoregressively, saving exact kept prefix states into `d.buf`.
        for b in 0..k_draft {
            let pos = pos0 + b;
            let cb_step = if !greedy {
                self.set_tokens_on(seq, pos, &[cur_tok]);
                Some(self.gpu.cmd())
            } else {
                None
            };
            let mut cx_step = cb_step.as_ref().map(|cb| Cx { e: Enc::new(cb), cb: None });
            let cx: &mut Cx = if let Some(c) = cx_fused.as_mut() { c } else { cx_step.as_mut().unwrap() };
            self.bind(&cx.e);
            self.encode_qualia_think_gpu(&cx.e, &[(seq, pos)]);

            let ea = EmbedArgs {
                emb_lo: self.tok_embd.off as u32, emb_hi: (self.tok_embd.off >> 32) as u32,
                row_bytes: self.tok_embd.row_bytes, norm_off: self.tok_norm,
                out0: Arena::vec(0), out1: Arena::vec(0),
                tok_index: (self.tok_base(seq) + pos) as u32, ty: self.tok_embd.ty, eps: self.eps,
            };
            self.go(&cx.e, C_EMBED, "k_embed", &ea, (1, 1, 1), 256);

            self.done.set(0);
            let mut va = VecAlloc { next: 1, n: N_VEC };
            let mut blocks: Vec<usize> = Vec::new();
            let mut cur = 0usize;
            for ip in 0..LOOP_START {
                cur = self.layer(cx, seq, pos, ip, ip, cur, &mut blocks, None, &mut va, &[]);
            }
            let prelude = cur;
            let prelude_blocks = blocks.clone();
            let (bank0, cur0, blocks0) = if !is_l2t {
                let pinned0 = [prelude];
                for ip in LOOP_START..LOOP_END {
                    cur = self.layer(cx, seq, pos, slot_of(0, ip), ip, cur, &mut blocks, None, &mut va, &pinned0);
                }
                let bk = (*blocks.get(prelude_blocks.len() + 1).unwrap_or(&0), cur);
                (bk, cur, blocks.clone())
            } else {
                ((0, 0), prelude, prelude_blocks.clone())
            };

            if b == 0 {
                saved_prelude = prelude;
                saved_prelude_blocks = prelude_blocks.clone();
                saved_bank0 = bank0;
                saved_cur0 = cur0;
                saved_blocks0 = blocks0.clone();
            }

            // Save exact kept CS snapshot (`slots 0..6` for L2t, `0..18` for L02/L0) and arena vectors (`0..N_VEC`)!
            {
                let sp = self.spec.borrow();
                let cs_l0 = sp.as_ref().unwrap().cs_l0.as_ref().unwrap();
                let act = self.act.borrow();
                self.copy_f32(&cx.e, &self.cs, self.cs_off(seq, 0), cs_l0, (b as u32) * cs_l0_stride, cs_l0_stride);
                self.copy_f32(&cx.e, &act, 0, &d.buf, (b * d.stride) as u32, (N_VEC * E) as u32);
                drop(act);
                self.bind(&cx.e);
            }

            // Produce draft token (NO loop-cd!)
            match mode {
                SpecLoopMode::L2t => {
                    let pinned2 = [prelude];
                    for ip in LOOP_START..LOOP_END {
                        cur = self.layer(cx, seq, pos, slot_of(2, ip), ip, cur, &mut blocks, None, &mut va, &pinned2);
                    }
                    for ip in LOOP_END..N_PHYS {
                        cur = self.layer(cx, seq, pos, ip, ip, cur, &mut blocks, None, &mut va, &[]);
                    }
                    self.output_logits(&cx.e, cur, &blocks, ar.logits);
                }
                SpecLoopMode::L02 => {
                    cur = prelude;
                    blocks = prelude_blocks;
                    let pinned2 = [prelude, bank0.0, bank0.1];
                    for ip in LOOP_START..LOOP_END {
                        cur = self.layer(cx, seq, pos, slot_of(2, ip), ip, cur, &mut blocks, Some(bank0), &mut va, &pinned2);
                    }
                    for ip in LOOP_END..N_PHYS {
                        cur = self.layer(cx, seq, pos, ip, ip, cur, &mut blocks, None, &mut va, &[]);
                    }
                    self.output_logits(&cx.e, cur, &blocks, ar.logits);
                }
                SpecLoopMode::L0 => {
                    for ip in LOOP_END..N_PHYS {
                        cur = self.layer(cx, seq, pos, ip, ip, cur, &mut blocks, None, &mut va, &[]);
                    }
                    self.output_logits(&cx.e, cur, &blocks, ar.logits);
                }
                SpecLoopMode::Off => unreachable!(),
            }

            if greedy {
                let nparts = 128u32;
                let am = ArgmaxArgs {
                    logits_off: ar.logits, n: self.n_vocab as u32, part_off: ar.amax, nparts,
                    out_index: (self.tok_base(seq) + pos + 1) as u32, pad: [0; 3],
                };
                self.go(&cx.e, C_ARGMAX, "k_argmax1", &am, (nparts as usize, 1, 1), 1024);
                self.go(&cx.e, C_ARGMAX, "k_argmax2", &am, (1, 1, 1), 32);
            } else {
                cx_step.take().unwrap().e.end();
                let cb = cb_step.unwrap();
                cb.commit();
                cb.waitUntilCompleted();
                let smp = draft_sampler.as_deref_mut().unwrap();
                let lg = self.logits();
                let probs = smp.probs(lg);
                let u = smp.next_u01() as f32;
                let mut acc = 0.0f32;
                let mut chosen = probs.first().map_or(0, |&(id, _)| id);
                for &(id, p) in &probs {
                    acc += p;
                    if u <= acc { chosen = id; break; }
                }
                draft_dists.as_mut().unwrap().push(DraftDist { probs });
                drafts.push(chosen);
                cur_tok = chosen;
            }
        }

        // 2. Bonus token kept-prefix, restore all non-kept slots (`slots_keep..48`) CS back to pos0,
        //    then batched verify ALL `ntok` tokens starting at Pass 0 (L2t) or Pass 1 (L02/L0)!
        let bonus_pos = pos0 + k_draft;
        let mut cb_ver = if !greedy {
            self.set_tokens_on(seq, bonus_pos, &[cur_tok]);
            Some(self.gpu.cmd())
        } else {
            None
        };
        let mut cx_ver = cb_ver.as_ref().map(|cb| Cx { e: Enc::new(cb), cb: None });
        {
            let cx: &mut Cx = if let Some(c) = cx_fused.as_mut() { c } else { cx_ver.as_mut().unwrap() };
            self.bind(&cx.e);
            self.encode_qualia_think_gpu(&cx.e, &[(seq, bonus_pos)]);

            // 2a. Bonus token kept-prefix
            let ea = EmbedArgs {
                emb_lo: self.tok_embd.off as u32, emb_hi: (self.tok_embd.off >> 32) as u32,
                row_bytes: self.tok_embd.row_bytes, norm_off: self.tok_norm,
                out0: Arena::vec(0), out1: Arena::vec(0),
                tok_index: (self.tok_base(seq) + bonus_pos) as u32, ty: self.tok_embd.ty, eps: self.eps,
            };
            self.go(&cx.e, C_EMBED, "k_embed", &ea, (1, 1, 1), 256);
            self.done.set(0);
            let mut va = VecAlloc { next: 1, n: N_VEC };
            let mut blocks: Vec<usize> = Vec::new();
            let mut cur = 0usize;
            for ip in 0..LOOP_START {
                cur = self.layer(cx, seq, bonus_pos, ip, ip, cur, &mut blocks, None, &mut va, &[]);
            }
            let prelude = cur;
            if !is_l2t {
                let pinned0 = [prelude];
                for ip in LOOP_START..LOOP_END {
                    cur = self.layer(cx, seq, bonus_pos, slot_of(0, ip), ip, cur, &mut blocks, None, &mut va, &pinned0);
                }
            }
            {
                let sp = self.spec.borrow();
                let cs_l0 = sp.as_ref().unwrap().cs_l0.as_ref().unwrap();
                let act = self.act.borrow();
                self.copy_f32(&cx.e, &self.cs, self.cs_off(seq, 0), cs_l0, (k_draft as u32) * cs_l0_stride, cs_l0_stride);
                self.copy_f32(&cx.e, &act, 0, &d.buf, (k_draft * d.stride) as u32, (N_VEC * E) as u32);
                drop(act);
                self.bind(&cx.e);
            }

            // 2b. Restore every non-kept slot (`slots_keep..48`, including Tail `18..24` and Pass 2 `36..48`)
            //     CS back to exact `pos0` state from `spec.cs_pre`.
            {
                let sp = self.spec.borrow();
                let cs_pre = &sp.as_ref().unwrap().cs_pre;
                let seq_pre_off = (seq * N_SLOT * NCH * 3) as u32;
                self.copy_f32(&cx.e, cs_pre, seq_pre_off + cs_restore_off, &self.cs, self.cs_off(seq, slots_keep), cs_restore_n);
            }
        }
        // When thinking-gated `.qualia` biases are active, finalize the draft+bonus CB first so
        // `toks[pos0..pos0+ntok]` are materialized and `prepare_qualia_think_span` builds the exact
        // per-token thinking bitset for the batched verify pass without racing `k_think_upd`.
        let mut drafts_read = false;
        if think_qualia {
            if let Some(cx) = cx_fused.take() {
                cx.e.end();
                let cb = cb_fused.take().unwrap();
                cb.commit();
                cb.waitUntilCompleted();
                let raw = self.toks.read_range::<i32>((self.tok_base(seq) + pos0 + 1) * 4, k_draft);
                for &t in &raw { drafts.push(t as u32); }
                drafts_read = true;
            } else if let Some(cx) = cx_ver.take() {
                cx.e.end();
                let cb = cb_ver.take().unwrap();
                cb.commit();
                cb.waitUntilCompleted();
            }
            self.prepare_qualia_think_span(seq, pos0, ntok);
            let cb = self.gpu.cmd();
            cx_ver = Some(Cx { e: Enc::new(&cb), cb: None });
            cb_ver = Some(cb);
        }
        {
            let cx: &mut Cx = if let Some(c) = cx_fused.as_mut() { c } else { cx_ver.as_mut().unwrap() };

            // 2c. Batched verify ALL `ntok` tokens starting at Pass 0 (L2t) or Pass 1 (L02/L0)!
            // Invalidate Step 1 / Step 2a ballots (written by drafted/bonus future tokens `pos0+1..pos0+k_draft`)
            // so Pass 0/1/2 verify layers never read future-token ballots before writing `pos0`'s own.
            self.bump_ballot_gen();
            let e = &cx.e;
            self.bind_batch(e, d);
            self.done.set(slots_keep);
            let seq_map = 0u64;

            // If cd is enabled and Pass 0 already ran during kept-prefix (`L02`/`L0`, `cd_pass == 0`),
            // run exact batched Contrast Tail now (against the cleanly restored Tail CS[18..24] at pos0).
            if !is_l2t && cd && cd_pass == 0 {
                self.contrast_logits_verify(e, seq, pos0, ntok, seq_map, d, saved_cur0, &saved_blocks0, saved_prelude);
            }

            let mut v_va = VecAlloc { next: 1, n: N_VEC };
            let mut bank = saved_bank0;
            let mut cur = saved_prelude;
            let mut blocks = saved_prelude_blocks.clone();
            let start_pass = if is_l2t { 0 } else { 1 };
            for pass in start_pass..N_PASS {
                cur = saved_prelude;
                blocks = saved_prelude_blocks.clone();
                let msg = if pass > 0 { Some(bank) } else { None };
                let pinned: Vec<usize> = { let mut p = vec![saved_prelude]; if pass > 0 { p.push(bank.0); p.push(bank.1); } p };
                for ip in LOOP_START..LOOP_END {
                    cur = self.layer_verify_batch(e, seq, pos0, ntok, seq_map, d, slot_of(pass, ip), ip, cur, &mut blocks, msg, &mut v_va, &pinned, true);
                }
                bank = (*blocks.get(saved_prelude_blocks.len() + 1).unwrap_or(&0), cur);
                if cd && pass == cd_pass {
                    self.contrast_logits_verify(e, seq, pos0, ntok, seq_map, d, cur, &blocks, saved_prelude);
                }
            }
            for ip in LOOP_END..N_PHYS {
                cur = self.layer_verify_batch(e, seq, pos0, ntok, seq_map, d, ip, ip, cur, &mut blocks, None, &mut v_va, &[], true);
            }

            if cd && self.loop_cd_mode() == LoopCdMode::Legacy {
                self.output_mix_batch(e, cur, &blocks, self.ar.fout, d, ntok);
                self.mv_loopcd_batch(e, self.ar.fout, self.ar.fout2, alpha, d, ntok);
            } else {
                self.output_logits_batch(e, cur, &blocks, d, ntok);
                if cd {
                    self.apply_vhead_softapc(
                        e, ntok, self.ar.fout2, d.stride as u32,
                        d.logits_off, d.logits_stride as u32,
                        d.logits_off + d.amax_rel, d.logits_stride as u32,
                        alpha,
                    );
                }
            }

            let nparts = 128u32;
            let co = self.compact_tok_off() as u32;
            let mut am = ArgmaxBatchArgs {
                logits_off: d.logits_off, n: self.n_vocab as u32, part_off: d.logits_off + d.amax_rel, nparts,
                tstride: d.logits_stride as u32, ntok: ntok as u32, compact_off: u32::MAX, pad: 0, out_idx: [0; 64],
            };
            for b in 0..ntok { am.out_idx[b] = co + b as u32; }
            self.go(e, C_ARGMAX, "k_argmax_b1", &am, (nparts as usize, ntok, 1), 1024);
            self.go(e, C_ARGMAX, "k_argmax_b2", &am, (ntok, 1, 1), 32);
        }
        if let Some(cx) = cx_fused.take() {
            cx.e.end();
            let cb = cb_fused.take().unwrap();
            cb.commit();
            cb.waitUntilCompleted();
            if !drafts_read {
                let raw = self.toks.read_range::<i32>((self.tok_base(seq) + pos0 + 1) * 4, k_draft);
                for &t in &raw { drafts.push(t as u32); }
            }
        } else {
            cx_ver.take().unwrap().e.end();
            let cb = cb_ver.take().unwrap();
            cb.commit();
            cb.waitUntilCompleted();
        }
        self.kivi_tail_pos0_override.set(prev_kivi_tp0);
        let target_am = self.read_compact_tokens(ntok);
        (drafts, draft_dists, target_am)
    }

    /// Commit the accepted prefix `[pos .. pos + acc)` (`1 <= acc <= ntok`) of a `spec_loop_round_on`
    /// call: rolls back rejected KV pages and restores exact 48-slot CS (verified slots via
    /// `k_spec_cs_restore`, kept prefix `slots 0..6` for `L2t` or `0..18` for `L02`/`L0` from `spec.cs_l0[acc - 1]`).
    pub fn commit_spec_loop_on(&self, seq: usize, pos: usize, acc: usize, ntok: usize, mode: crate::specdec::SpecLoopMode) {
        {
            let mut pg = self.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            p.commit_verify(seq, pos, acc, ntok);
        }
        if self.has_think_only_qualia() {
            self.sync_qualia_think_on(seq, pos + acc);
        }
        let kivi_seal = self.any_kivi() && (pos + acc) / crate::paged::KV_BLK > pos / crate::paged::KV_BLK;
        if acc < ntok || kivi_seal {
            let cb = self.gpu.cmd();
            let e = Enc::new(&cb);
            self.bind(&e);
            if acc < ntok {
                self.paged_write_dirty(&e, seq, 0);
                self.paged_write_dirty(&e, seq, 1);
                let a = {
                    let sp = self.spec.borrow();
                    let s = sp.as_ref().unwrap();
                    e.buf(&s.cs_pre, seq * N_SLOT * NCH * 3 * 4, 8);
                    e.buf(&s.hist, 0, 9);
                    SpecCsRestoreArgs {
                        cs_base: self.cs_off(seq, 0),
                        acc: acc as u32,
                        n_total: (N_SLOT * NCH) as u32,
                        slice0: 0,
                        hist_stride: crate::specdec::SPEC_MAX_VERIFY as u32,
                        pad0: 0, pad1: 0, pad2: 0,
                    }
                };
                self.go(&e, C_LOOPCD, "k_spec_cs_restore", &a, ((N_SLOT * NCH).div_ceil(256), 1, 1), 256);
                e.unbind(8);
                e.unbind(9);
                // Overwrite kept prefix CS (`slots 0..6` for L2t, `0..18` for L02/L0) from exact snapshot `acc - 1`
                let slots_keep = if mode == crate::specdec::SpecLoopMode::L2t { LOOP_START } else { LOOP_END };
                let cs_l0_stride = (slots_keep * NCH * 3) as u32;
                {
                    let sp = self.spec.borrow();
                    let cs_l0 = sp.as_ref().unwrap().cs_l0.as_ref().unwrap();
                    self.copy_f32(&e, cs_l0, ((acc - 1) as u32) * cs_l0_stride, &self.cs, self.cs_off(seq, 0), cs_l0_stride);
                }
            }
            if kivi_seal {
                self.kivi_seal_tail_on(&e, seq, pos / crate::paged::KV_BLK, (pos + acc) % crate::paged::KV_BLK, 0);
            }
            e.end();
            cb.commit();
            cb.waitUntilCompleted();
        }
        if self.sparse_on() {
            let done_pages = (pos + acc) / crate::paged::KV_BLK;
            self.summarize_full_pages(seq, done_pages, pos + acc);
        }
    }

    /// `--loop-cd` contrast tail during `verify_batch_on` / `spec_loop_round_on` (does not record into `spec.hist`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn contrast_logits_verify(&self, e: &Enc, seq: usize, pos: usize, ntok: usize, seq_map: u64, d: &BatchDec, cur: usize, blocks: &[usize], prelude: usize) {
        let span = [VerifySpan { seq, pos0: pos, slice0: 0, ntok }];
        self.contrast_logits_verify_multi(e, &span, ntok, seq_map, d, cur, blocks, prelude);
    }

    /// `--loop-cd` contrast tail across multiple packed speculative verify streams.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn contrast_logits_verify_multi(
        &self, e: &Enc, spans: &[VerifySpan], total_ntok: usize, seq_map: u64,
        d: &BatchDec, cur: usize, blocks: &[usize], prelude: usize,
    ) {
        for sp in spans { self.cs_bak(e, sp.seq, 0); }
        let (mut early, pinned) = (cur, [prelude, cur]);
        let mut st = blocks.to_vec();
        let mut va = VecAlloc { next: 1, n: N_VEC };
        {
            let _cd_guard = self.enter_cd_tail();
            for ip in LOOP_END..N_PHYS {
                early = self.layer_verify_multi(e, spans, None, total_ntok, seq_map, d, ip, ip, early, &mut st, None, &mut va, &pinned, false);
            }
        }
        self.output_mix_batch(e, early, &st, self.ar.fout2, d, total_ntok);
        for sp in spans { self.cs_bak(e, sp.seq, 1); }
    }

    /// Single-stream wrapper around `layer_verify_multi` (used by `--spec-loop`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn layer_verify_batch(
        &self, e: &Enc, seq: usize, pos0: usize, ntok: usize, seq_map: u64, d: &BatchDec,
        slot: usize, ip: usize, cur: usize, blocks: &mut Vec<usize>,
        msg: Option<(usize, usize)>, va: &mut VecAlloc, pinned: &[usize], save_hist: bool,
    ) -> usize {
        let span = [VerifySpan { seq, pos0, slice0: 0, ntok }];
        self.layer_verify_multi(e, &span, None, ntok, seq_map, d, slot, ip, cur, blocks, msg, va, pinned, save_hist)
    }

    /// Whether Zero-Shadow Dual-Row Loop-CD Tail can batch `ntok` real + `ntok` early rows (`<= 16`)
    /// through layers `18..23` in one pass (disabled under `strict_parity()`, `INK_DUAL_TAIL=0`, or
    /// when a `.qualia` bias/gate/lowrank distinguishes real vs contrast tail layers).
    pub(super) fn dual_tail_enabled(&self, ntok: usize) -> bool {
        static ALLOW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if ntok == 0 || ntok > MVB_MAX_NT || strict_parity() {
            return false;
        }
        // `ntok > 4` (`2 * ntok = 10..=16`) relies on the chunked `t0 += NT` loop in the IQ4_XS/IQ4_NL
        // verify MoE kernels (and host `cpu_moe_batch`).
        if ntok > MVB_NT {
            let cpu_moe = self.cpu_moe.borrow();
            let tail_ok = (LOOP_END..N_PHYS).all(|ip| {
                let l = &self.layers[ip];
                let on_cpu = cpu_moe.as_ref().is_some_and(|c| c.sides(l.gu.off, l.dn.off) == crate::cpu_moe::MoeSide::Both);
                on_cpu || (l.gu.ty == T_IQ4_XS && l.dn.ty == T_IQ4_NL)
            });
            if !tail_ok {
                return false;
            }
        }
        if !*ALLOW.get_or_init(|| std::env::var_os("INK_DUAL_TAIL").map_or(true, |v| v != "0")) {
            return false;
        }
        let has_tail_qualia_asym = self.qualia_bias_edits.borrow().iter().any(|be| {
            (be.layer as usize) >= LOOP_END
                && ((be.flags & (crate::qualia::BIAS_FLAG_NO_CD_TAIL | crate::qualia::BIAS_FLAG_THINK_ONLY)) != 0
                    || be.gate_id != crate::qualia::NO_GATE)
        }) || self.qualia_lowranks_src.borrow().iter().any(|lr| (lr.layer as usize) >= LOOP_END);
        !has_tail_qualia_asym
    }

    /// The page set one span reads (docs/shared-kv.md §4.1): the Quest selection when every page of
    /// the span's context exists and the selector is ready, otherwise the pages that exist in
    /// `lo ..= hi` when the stream's context does not cover it (a stream that forgot pages). `None`
    /// is the identity list (the contiguous instantiation). `select` carries `(tau, last query's arena
    /// slice, parity)` for fused `k_e8_score_select_b` (no slot-2 rebind); `None` means this read
    /// may not select.
    #[allow(clippy::too_many_arguments)]
    fn span_read(&self, e: &Enc, d: &BatchDec, seq: usize, kind: usize, lo: usize, hi: usize, list_slot: usize,
                 slot_i: u32, q_off: u32, qclip_w: u32, select: Option<(f32, usize, usize)>) -> Option<(u32, u32)> {
        if let Some((tau, query, parity)) = select {
            if self.sparse_can_select(seq, hi + 1) {
                let req = QuestSelectReq {
                    seq,
                    list_slot,
                    total_pages: hi + 1,
                    cand_end: None,
                    q_off: (query * d.stride) as u32 + q_off,
                    q_len: 1,
                    sink_off: (query * d.stride) as u32 + self.ar.sink,
                    tau,
                    parity,
                    emit_pf: false,
                };
                let (sel_off, n_sel) = self.sparse_select_batch_gpu(e, slot_i as usize, qclip_w, &[req])[0];
                return Some((sel_off, n_sel as u32));
            }
        }
        if self.maps_range(seq, kind, lo, hi) {
            return None;
        }
        self.page_set_list(seq, kind, lo, hi, list_slot)
    }

    /// Packed multi-span sequential 4-tap K/V conv + paged KV write + causal paged attention.
    #[allow(clippy::too_many_arguments)]
    fn run_verify_kv_attn(
        &self, e: &Enc, spans: &[VerifySpan], early: bool, d: &BatchDec, slot: usize, ip: usize, save_hist: bool,
    ) {
        let l = &self.layers[ip];
        let ar = self.ar;
        let pass = crate::qualia::slot_to_pass(slot);
        let late_reader = !self.kv_writes[slot] && self.loop_kv.owner(pass, ip) < pass;
        let kind = if l.swa { 0 } else { 1 };
        let use_kivi = self.slot_kivi(l.swa);
        let kivi_bits = self.kivi_bits(l.swa);
        let n_slots_k = if l.swa { self.kv_n_swa as u32 } else { self.kv_n_full as u32 };
        let kivi_cfg = if use_kivi { 2u32 | (kivi_bits << 2) | (n_slots_k << 4) } else { 0u32 };
        let slot_i = self.slot_kind[slot].1 as u32;
        let base = AttnArgs {
            cs_off: (slot * NCH * 3) as u32,
            kdyn_off: if l.swa { -1 } else { ar.kdyn as i32 },
            vdyn_off: if l.swa { -1 } else { ar.vdyn as i32 },
            q_off: ar.q, k_off: ar.k, v_off: ar.v, r_off: ar.rel, sink_off: ar.sink, part_off: ar.part,
            kconv_w: l.k_conv, vconv_w: l.v_conv, qclip_w: l.q_clip, relclip_w: l.rel_clip, relbias_w: l.rel_bias,
            ctr: 0, gate_off: ar.gate, out_off: ar.attn_g, istr: HD as u32, noown: 1, ..Default::default()
        };
        let (n_pages, pt_wrap, pt_base, pt_stride) = {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("paged decode without a pool");
            let n = if l.swa { p.swa.n_pages } else { p.full.n_pages };
            let (b, s) = p.pt_stripe(kind);
            let tbl = if l.swa { &p.seqs[spans[0].seq].swa } else { &p.seqs[spans[0].seq].full };
            (n as u32, tbl.wrap, b, s)
        };
        let local_row_bytes = if use_kivi { HD as u32 } else { (HD * self.kvb) as u32 };
        let mut vkpm = VerifyKvPrepMultiArgs {
            n_spans: spans.len() as u32, tstride: d.stride as u32,
            n_pages, slot: slot_i, pt_wrap, pt_base, pt_stride,
            k_off: ar.k, v_off: ar.v, kconv_w: l.k_conv, vconv_w: l.v_conv,
            kdyn_off: if l.swa { -1 } else { ar.kdyn as i32 },
            vdyn_off: if l.swa { -1 } else { ar.vdyn as i32 },
            kivi_cfg, save_hist: save_hist as u32, hist_slot: slot as u32,
            is_local: late_reader as u32, row_bytes: local_row_bytes,
            ..Default::default()
        };
        for (i, &sp) in spans.iter().enumerate() {
            vkpm.seq[i] = sp.seq as u32;
            vkpm.pos0[i] = sp.pos0 as u32;
            vkpm.ntok[i] = sp.ntok as u32;
            vkpm.slice0[i] = sp.slice0 as u32;
            vkpm.cs_off[i] = self.cs_off(sp.seq, slot);
        }
        {
            let pg = self.paged.borrow();
            let p = pg.as_ref().unwrap();
            e.buf(if l.swa { &p.swa.buf } else { &p.full.buf }, 0, 3);
            if late_reader { e.buf(&self.verify_loopkv_scratch, 0, 6); }
            e.buf(&p.tables[0], 0, 8);
            let spec_b = self.spec.borrow();
            if save_hist {
                e.buf(&spec_b.as_ref().unwrap().hist, 0, 9);
            } else {
                e.buf(&d.buf, 0, 9);
            }
        }
        self.go(e, C_ATTN, "k_verify_kvprep_multi", &vkpm, (NKV, 2, spans.len()), 128);
        if late_reader { e.buf(&self.toks, 0, 6); }
        e.unbind(8);
        e.unbind(9);

        // Each span's read is a page set, chosen on the host (docs/shared-kv.md §4.1).
        let stride = self.list_stride();
        let slice_base = spans.iter().map(|s| s.slice0).min().unwrap_or(0);
        let proto_only_bit = if self.sparse.borrow().as_ref().is_some_and(|st| st.proto_only) { 2u32 } else { 0u32 };
        if !strict_parity() && self.loop_kv.is_per_loop() && (spans.len() > 1 || spans[0].ntok >= 2) {
            let mut any_listed = false;
            // Rebase `slice0` into `0..8` when running `dual_early` spans (`slice0 >= ntok`)
            // so `vam.first_pos[8]` and `vam.tau[8]` stay strictly in-bounds for `T = 5..=8`.
            let mut vam = VerifyAttnMultiArgs {
                a: base, n_pages, slot: slot_i, pt_wrap, n_spans: spans.len() as u32,
                tstride: d.stride as u32, pt_base, pt_stride, kivi_cfg,
                sel_stride: stride as u32, ..Default::default()
            };
            let mut max_nsplit = 1usize;
            let mut max_ntok = 1usize;
            let mut sparse_reqs: Vec<QuestSelectReq> = Vec::new();
            let mut sparse_idx: Vec<usize> = Vec::new();
            for (i, &sp) in spans.iter().enumerate() {
                let rel_s0 = sp.slice0 - slice_base;
                vam.seq[i] = sp.seq as u32;
                vam.pos0[i] = sp.pos0 as u32;
                vam.ntok[i] = sp.ntok as u32;
                vam.slice0[i] = rel_s0 as u32;
                max_ntok = max_ntok.max(sp.ntok);
                for b in 0..sp.ntok {
                    let pos = sp.pos0 + b;
                    let swa_floor = if l.swa { self.swa_min_kpos(sp.seq).min(pos) } else { 0 };
                    let fp = if l.swa { (pos + 1).saturating_sub(self.swa_win).max(swa_floor) } else { 0 };
                    let sb = rel_s0 + b;
                    vam.first_pos[sb] = fp as u32;
                    vam.tau[sb] = if l.swa { 1.0 } else { 1.0 + self.log_alpha * (((pos + 1) as f32 / self.log_floor).max(1.0)).ln() };
                }
                let hi = (sp.pos0 + sp.ntok - 1) / crate::paged::KV_BLK;
                if !l.swa && !late_reader && self.sparse_can_select(sp.seq, hi + 1) {
                    sparse_reqs.push(QuestSelectReq {
                        seq: sp.seq,
                        list_slot: self.span_set_slot(i, early),
                        total_pages: hi + 1,
                        cand_end: None,
                        q_off: (sp.slice0 * d.stride) as u32 + ar.q,
                        q_len: 1,
                        // Defer ProtoMem to per-verify-token `eval_proto_batch_gpu` below so
                        // tokens `qb = 1..ntok-1` never fold token 0's `(q_0, tau_0, sink_0)`.
                        sink_off: u32::MAX,
                        tau: vam.tau[rel_s0],
                        parity: sp.pos0 & 1,
                        emit_pf: false,
                    });
                    sparse_idx.push(i);
                }
            }
            let mut sparse_sets: [Option<(u32, u32)>; crate::specdec::SPEC_MAX_VERIFY] = [None; crate::specdec::SPEC_MAX_VERIFY];
            if !sparse_reqs.is_empty() {
                let sel_res = self.sparse_select_batch_gpu_ex(e, slot_i as usize, l.q_clip, &sparse_reqs);
                let mut proto_toks: Vec<E8BatchReq> = Vec::new();
                for (i, (sel_off, n_sel, n_cand, k_pick)) in sparse_idx.into_iter().zip(sel_res) {
                    sparse_sets[i] = Some((sel_off, n_sel as u32));
                    let sp = spans[i];
                    let rel_s0 = sp.slice0 - slice_base;
                    let tcut_slot = self.span_set_slot(i, early) as u32;
                    for b in 0..sp.ntok {
                        let sb = rel_s0 + b;
                        proto_toks.push(E8BatchReq {
                            q_off: ((sp.slice0 + b) * d.stride) as u32 + ar.q,
                            tau: vam.tau[sb],
                            n_cand: n_cand as u32,
                            top_k: k_pick as u32,
                            seq: sp.seq as u32,
                            list_slot: tcut_slot,
                            sink_off: ((sp.slice0 + b) * d.stride) as u32 + ar.sink,
                            cand_c0: self.span_set_slot(sb, early) as u32,
                            proto_flags: proto_only_bit | 4u32 | (1u32 << 16),
                            ..Default::default()
                        });
                    }
                }
                self.eval_proto_batch_gpu(e, slot_i as usize, l.q_clip, &proto_toks);
                let (slo, shi) = self.stein_tok_ptr(self.span_set_slot(0, early));
                vam.stein_lo = slo;
                vam.stein_hi = shi;
            }
            for (i, &sp) in spans.iter().enumerate() {
                let rel_s0 = sp.slice0 - slice_base;
                let lo = vam.first_pos[rel_s0] as usize / crate::paged::KV_BLK;
                let hi = (sp.pos0 + sp.ntok - 1) / crate::paged::KV_BLK;
                // A late reader uses the local chunk rows on the diagonal; a listed read would
                // bypass that scratch, so keep the contiguous instantiation for these layers.
                let set = if late_reader { None } else if let Some(s) = sparse_sets[i] {
                    Some(s)
                } else if self.maps_range(sp.seq, kind, lo, hi) {
                    None
                } else {
                    self.page_set_list(sp.seq, kind, lo, hi, self.span_set_slot(i, early))
                };
                let (fpu, nkeys_u) = match set {
                    Some((sel_off, n_set)) => {
                        vam.n_sel[i] = n_set | (sel_off & crate::sparse::SEL_PER_GROUP_BIT);
                        any_listed = true;
                        (0usize, n_set as usize * crate::paged::KV_BLK)
                    }
                    None => {
                        let fpu = vam.first_pos[rel_s0] as usize;
                        (fpu, (sp.pos0 + sp.ntok) - fpu)
                    }
                };
                let (kps, nsplit) = if nkeys_u <= 128 {
                    (nkeys_u.max(1), 1usize)
                } else {
                    let target_splits = if spans.len() >= 2 { 4 } else if nkeys_u > 4096 { 16 } else { verify_splits() };
                    let k = KPS_CHUNK * nkeys_u.div_ceil(KPS_CHUNK * target_splits).max(nkeys_u.div_ceil(KPS_CHUNK * BATCH_MAX_SPLIT));
                    (k, nkeys_u.div_ceil(k))
                };
                vam.first_pos_u[i] = fpu as u32;
                vam.nkeys_u[i] = nkeys_u as u32;
                vam.kps[i] = kps as u32;
                vam.nsplit[i] = nsplit as u32;
                max_nsplit = max_nsplit.max(nsplit);
            }
            if slice_base > 0 { e.buf(&d.buf, slice_base * d.stride * 4, 2); }
            {
                let pg = self.paged.borrow();
                let p = pg.as_ref().unwrap();
                e.buf(if l.swa { &p.swa.buf } else { &p.full.buf }, 0, 3);
                e.buf(&p.tables[0], 0, 8);
                if any_listed {
                    // span `i`'s list is at `span_set_slot(i, early)`; the kernel takes `i * sel_stride`
                    e.buf(self.page_sets.as_ref().unwrap(), self.span_set_slot(0, early) * stride * 4, 9);
                } else {
                    e.buf(&d.buf, 0, 9);
                }
            }
            let gqa_k = if use_kivi { "k_attn_verify_kivi_gqa_multi" }
                        else { "k_attn_verify_gqa_multi" };
            self.go(e, C_ATTN, gqa_k, &vam, (max_nsplit, NKV, spans.len()), max_ntok * 32);
            e.unbind(8);
            e.unbind(9);
            if max_nsplit > 1 {
                self.go(e, C_ATTN, "k_attn_verify_combine_multi", &vam, (NH, max_ntok, spans.len()), 32);
            }
            if slice_base > 0 { e.buf(&d.buf, 0, 2); }
        } else {
            // Batch all Path-B sparse spans into ONE `sparse_select_batch_gpu_ex` + ONE per-token
            // `eval_proto_batch_gpu` launch (avoids per-span `ballot_gen` double-bumps and gives
            // every verify token `b` its own `(q_b, tau_b, sink_b)` SteinTok).
            let mut sparse_reqs: Vec<QuestSelectReq> = Vec::new();
            let mut sparse_idx: Vec<usize> = Vec::new();
            for (i, &sp) in spans.iter().enumerate() {
                let hi = (sp.pos0 + sp.ntok - 1) / crate::paged::KV_BLK;
                if !l.swa && !late_reader && self.sparse_can_select(sp.seq, hi + 1) {
                    let tau0 = 1.0 + self.log_alpha * (((sp.pos0 + 1) as f32 / self.log_floor).max(1.0)).ln();
                    sparse_reqs.push(QuestSelectReq {
                        seq: sp.seq,
                        list_slot: self.span_set_slot(i, early),
                        total_pages: hi + 1,
                        cand_end: None,
                        q_off: (sp.slice0 * d.stride) as u32 + ar.q,
                        q_len: 1,
                        sink_off: u32::MAX,
                        tau: tau0,
                        parity: sp.pos0 & 1,
                        emit_pf: false,
                    });
                    sparse_idx.push(i);
                }
            }
            let mut sparse_sets: [Option<(u32, u32)>; crate::specdec::SPEC_MAX_VERIFY] = [None; crate::specdec::SPEC_MAX_VERIFY];
            if !sparse_reqs.is_empty() {
                let sel_res = self.sparse_select_batch_gpu_ex(e, slot_i as usize, l.q_clip, &sparse_reqs);
                let mut proto_toks: Vec<E8BatchReq> = Vec::new();
                for (i, (sel_off, n_sel, n_cand, k_pick)) in sparse_idx.into_iter().zip(sel_res) {
                    sparse_sets[i] = Some((sel_off, n_sel as u32));
                    let sp = spans[i];
                    let rel_s0 = sp.slice0 - slice_base;
                    let tcut_slot = self.span_set_slot(i, early) as u32;
                    for b in 0..sp.ntok {
                        let pos = sp.pos0 + b;
                        let tau_b = 1.0 + self.log_alpha * (((pos + 1) as f32 / self.log_floor).max(1.0)).ln();
                        proto_toks.push(E8BatchReq {
                            q_off: ((sp.slice0 + b) * d.stride) as u32 + ar.q,
                            tau: tau_b,
                            n_cand: n_cand as u32,
                            top_k: k_pick as u32,
                            seq: sp.seq as u32,
                            list_slot: tcut_slot,
                            sink_off: ((sp.slice0 + b) * d.stride) as u32 + ar.sink,
                            cand_c0: self.span_set_slot(rel_s0 + b, early) as u32,
                            proto_flags: proto_only_bit | 4u32 | (1u32 << 16),
                            ..Default::default()
                        });
                    }
                }
                self.eval_proto_batch_gpu(e, slot_i as usize, l.q_clip, &proto_toks);
            }
            for (i, &sp) in spans.iter().enumerate() {
                let rel_s0 = sp.slice0 - slice_base;
                let (stein_base_lo, stein_base_hi, stein_list_stride) = if !l.swa { self.stein_tok_base_ptr() } else { (0, 0, 0) };
                let swa_floor = if l.swa { self.swa_min_kpos(sp.seq).min(sp.pos0) } else { 0 };
                let lo = if l.swa { (sp.pos0 + 1).saturating_sub(self.swa_win).max(swa_floor) / crate::paged::KV_BLK } else { 0 };
                let hi = (sp.pos0 + sp.ntok - 1) / crate::paged::KV_BLK;
                let set = if let Some(s) = sparse_sets[i] {
                    Some(s)
                } else {
                    self.span_read(e, d, sp.seq, kind, lo, hi, self.span_set_slot(i, early), slot_i, ar.q, l.q_clip, None)
                };
                let mut ba = PagedAttnBArgs {
                    pa: PagedAttnArgs {
                        a: base, n_pages, slot: slot_i, pt_wrap, pad: 0,
                        local_n: late_reader as u32, local_idx: 0,
                        local_row_bytes, hot_desc_lo: 0, hot_desc_hi: 0,
                        stein_lo: 0, stein_hi: 0,
                    },
                    ntok: sp.ntok as u32, tstride: d.stride as u32, cs_stride: CS_SEQ as u32, pt_base, pt_stride,
                    tok: [AttnTok::default(); 8], tok_ptr_lo: 0, tok_ptr_hi: 0,
                    stein_base_lo, stein_base_hi, stein_list_stride,
                    stein_pad: if sparse_sets[i].is_some() { (self.span_set_slot(rel_s0, early) + 1) as u32 } else { 0 },
                };
                let mut maxsplit = 1usize;
                for b in 0..sp.ntok {
                    let pos = sp.pos0 + b;
                    let swa_floor = if l.swa { self.swa_min_kpos(sp.seq).min(pos) } else { 0 };
                    let first_pos = if l.swa { (pos + 1).saturating_sub(self.swa_win).max(swa_floor) } else { 0 };
                    let (nkeys, kps, nsplit) = match set {
                        // the same keys-per-split geometry over the list: `pps` pages per split
                        Some((_, n_set)) => {
                            let pps = Self::split_kps(pos + 1 - first_pos).div_ceil(crate::paged::KV_BLK).max(1);
                            (n_set as usize * crate::paged::KV_BLK, pps * crate::paged::KV_BLK, (n_set as usize).div_ceil(pps))
                        }
                        None => {
                            let nkeys = if use_kivi {
                                (pos + 1) - (first_pos & !(crate::paged::KV_BLK - 1))
                            } else {
                                pos + 1 - first_pos
                            };
                            let kps = Self::split_kps(nkeys);
                            (nkeys, kps, nkeys.div_ceil(kps))
                        }
                    };
                    let tau = if l.swa { 1.0 } else { 1.0 + self.log_alpha * (((pos + 1) as f32 / self.log_floor).max(1.0)).ln() };
                    ba.tok[b] = AttnTok {
                        pos: pos as u32, nkeys: nkeys as u32, first_pos: first_pos as u32, kps: kps as u32,
                        nsplit: nsplit as u32, sp0: 0, tau, par: (((sp.seq as u32) + 1) << 8) | ((pos & 1) as u32),
                        sel_off: set.map_or(0, |(sel_off, _)| sel_off), slice: (sp.slice0 + b) as u32,
                    };
                    maxsplit = maxsplit.max(nsplit);
                }
                {
                    let pg = self.paged.borrow();
                    let p = pg.as_ref().unwrap();
                    e.buf(if l.swa { &p.swa.buf } else { &p.full.buf }, 0, 3);
                    if late_reader { e.buf(&self.verify_loopkv_scratch, 0, 6); }
                    e.buf(&p.tables[0], 0, 8);
                    e.buf(&p.tables[1], 0, 9);
                }
                if set.is_some() { e.buf(self.page_sets.as_ref().unwrap(), 0, 10); }
                if use_kivi {
                    let kb = KiviAttnBArgs {
                        ba, n_slots: n_slots_k, kivi_bits,
                        pad0: ((sp.pos0 & !(crate::paged::KV_BLK - 1)) + 1) as u32, pad1: 0,
                    };
                    let attn_k = match (late_reader, set.is_some()) {
                        (false, false) => "k_attn_paged_kivi_b",
                        (false, true)  => "k_attn_paged_kivi_listed_b",
                        (true,  false) => "k_loopkv_attn_kivi_b",
                        (true,  true)  => "k_loopkv_attn_kivi_listed_b",
                    };
                    self.go(e, C_ATTN, attn_k, &kb, (maxsplit, NKV, sp.ntok), 128);
                } else {
                    let attn_k = match (late_reader, set.is_some()) {
                        (false, false) => "k_attn_paged_b",
                        (false, true)  => "k_attn_paged_listed_b",
                        (true,  false) => "k_loopkv_attn_b",
                        (true,  true)  => "k_loopkv_attn_listed_b",
                    };
                    self.go(e, C_ATTN, attn_k, &ba, (maxsplit, NKV, sp.ntok), 128);
                }
                if late_reader { e.buf(&self.toks, 0, 6); }
                e.unbind(8);
                e.unbind(9);
                if set.is_some() { e.unbind(10); }
            }
        }
    }

    /// Packed multi-span sequential 4-tap post-conv (+ residual + optional MoE tiled down sum).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_verify_postconv(
        &self, e: &Enc, cls: u32, spans: &[VerifySpan], d: &BatchDec, slot: usize,
        in_off: u32, out_off: u32, convw_off: u32, res_off: i32,
        hist_ch_off: u32, cs_ch_off: u32, pad0: u32, save_hist: bool,
    ) {
        let ro_cd = self.ro_cd_tail.get();
        let mut pcm = VerifyPostConvMultiArgs {
            n_spans: spans.len() as u32, tstride: d.stride as u32,
            in_off, out_off, convw_off, res_off,
            save_hist: if ro_cd { 2 } else { save_hist as u32 },
            hist_slot: slot as u32, hist_ch_off,
            pad0, ..Default::default()
        };
        for (i, &sp) in spans.iter().enumerate() {
            pcm.ntok[i] = sp.ntok as u32;
            pcm.slice0[i] = sp.slice0 as u32;
            pcm.cs_off[i] = if ro_cd {
                ((sp.seq * (N_PHYS - LOOP_END) + (slot - LOOP_END)) * NCH * 3) as u32 + cs_ch_off
            } else {
                self.cs_off(sp.seq, slot) + cs_ch_off
            };
        }
        let spec_b = self.spec.borrow();
        if save_hist {
            e.buf(&spec_b.as_ref().unwrap().hist, 0, 8);
        } else {
            e.buf(&d.buf, 0, 8);
        }
        self.go(e, cls, "k_verify_postconv_multi", &pcm, (E / 32, spans.len(), 1), 32);
        e.unbind(8);
    }

    /// One layer of a packed multi-stream speculative verify pass (`sum(sp.ntok) == total_ntok <= 8`).
    /// When `dual_early` is `Some(early_spans)` (Zero-Shadow Dual-Row Loop-CD Tail for `total_ntok <= 4`),
    /// all heavy GEMVs (`QKV`, `WO`, `router`), depth mixes, and MoE experts run ONCE across `2 * ntok`
    /// slices (`real` in `0..ntok`, `early` in `ntok..2*ntok`); K/V attention & 4-tap convs run `early`
    /// first, restore the single slot's CS sub-range from `cs_bak`, then run `real` overwriting K/V in place.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn layer_verify_multi(
        &self, e: &Enc, spans: &[VerifySpan], dual_early: Option<&[VerifySpan]>, ntok: usize, seq_map: u64, d: &BatchDec,
        slot: usize, ip: usize, cur: usize, blocks: &mut Vec<usize>,
        msg: Option<(usize, usize)>, va: &mut VecAlloc, pinned: &[usize], save_hist: bool,
    ) -> usize {
        self.done.set(self.done.get() + 1);
        let l = &self.layers[ip];
        let ar = self.ar;
        let ntok_exec = if dual_early.is_some() { ntok * 2 } else { ntok };
        let ctl = msg.map(|_| &self.loops[ip - LOOP_START]);
        let norms: [i32; 3] = if l.swa { [l.attn_norm; 3] } else { [l.q_inp_norm, l.k_inp_norm, l.v_inp_norm] };
        let mut st = blocks.clone(); st.push(cur);
        let nq = if l.attn_res_query >= 0 { l.n_attn_q } else { 1 };

        // ---- attention inputs
        let xin: [u32; 3];
        if let Some(lw) = ctl {
            let (b0, b1) = msg.unwrap();
            let mut ja = self.mix_job(&st, l.attn_res_query, nq, &ar.inp[..nq as usize], &[]);
            if l.swa { ja.ncopy[0] = [ar.cat[0] as i32, ar.cat[1] as i32, ar.cat[2] as i32]; }
            else { for j in 0..3 { ja.ncopy[j][0] = ar.cat[j] as i32; } }
            let mut jm = self.mix_job(&[b0, b1], lw.msg_query as i32, 4, &ar.msg, &[]);
            for j in 0..4 { jm.ncopy[j][0] = (ar.cat[j] + E as u32) as i32; }
            self.mix_batch(e, C_MIXA, &[ja, jm], d, ntok_exec);
            let mut cj = Vec::new();
            for j in 0..3 {
                let u = if l.swa { ar.inp[0] } else { ar.inp[j] };
                cj.push(CtrlJob { u_off: u, m_off: ar.msg[j], d_off: lw.down[j], out_off: ar.ctrlg[j], gain_off: lw.gain[j],
                                  forget_off: lw.forget[j], res_out: ar.cin[j], ss_off: ar.ssp[j], norm_w: norms[j], ctr: 8 + j as u32 });
            }
            self.ctrl_dec_batch(e, ip, slot, &cj, d, ntok_exec);
            xin = ar.cin;
        } else {
            let nn: Vec<i32> = if l.swa { vec![l.attn_norm] } else { norms.to_vec() };
            self.mix_batch(e, C_MIXA, &[self.mix_job(&st, l.attn_res_query, nq, &ar.inp[..nq as usize], &nn)], d, ntok_exec);
            xin = if l.swa { [ar.inp[0]; 3] } else { [ar.inp[0], ar.inp[1], ar.inp[2]] };
        }
        if l.swa {
            self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::MixIn, xin[0], d.stride as u32, ntok_exec, 0);
        } else {
            for j in 0..3 {
                self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::MixIn, xin[j], d.stride as u32, ntok_exec, 0);
            }
        }
        // ---- fused QKV projections (parallel across all `ntok_exec` verify slices)
        let mut segs = vec![Self::seg(&l.wq, xin[0], ar.q), Self::seg(&l.wgate, xin[0], ar.gate), Self::seg(&l.wrel, xin[0], ar.rel),
                            Self::seg(&l.wsink, xin[0], ar.sink), Self::seg(&l.wk, xin[1], ar.k), Self::seg(&l.wv, xin[2], ar.v)];
        if let (Some(kp), Some(vp)) = (&l.kconvp, &l.vconvp) { segs.push(Self::seg(kp, xin[1], ar.kdyn)); segs.push(Self::seg(vp, xin[2], ar.vdyn)); }
        self.mv_batch(e, C_QKV, &segs, MvArgs::default(), d, ntok_exec, &[]);
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::AttnGatePre, ar.gate, d.stride as u32, ntok_exec, 0);

        // ---- packed multi-span sequential 4-tap K/V conv + paged KV write + causal paged attention
        if let Some(early_spans) = dual_early {
            {
                let _cd_guard = self.enter_cd_tail();
                self.run_verify_kv_attn(e, early_spans, true, d, slot, ip, false);
            }
            for sp in spans { self.cs_bak_slot_restore(e, sp.seq, slot, 0, (2 * NKV * HD * 3) as u32); }
        }
        self.run_verify_kv_attn(e, spans, false, d, slot, ip, save_hist);

        // ---- output projection (raw, parallel) + packed multi-span sequential 4-tap attn_post_conv (+ residual)
        let block_start = ip % BLOCK == 0;
        let mut live: Vec<usize> = blocks.clone(); live.push(cur); live.extend_from_slice(pinned);
        let mid = va.alloc(&live);
        let mut so = Self::seg(&l.wo, ar.attn_g, Arena::vec(mid));
        so.epi = 0; so.res_off = -1;
        self.mv_batch(e, C_WO, &[so], MvArgs::default(), d, ntok_exec, &[]);
        let attn_res = if block_start { -1 } else { Arena::vec(cur) as i32 };
        let attn_cs_off = (2 * NKV * HD * 3) as u32;
        if let Some(early_spans) = dual_early {
            self.run_verify_postconv(e, C_WO, early_spans, d, slot, Arena::vec(mid), Arena::vec(mid), l.attn_post_conv, attn_res, (2 * NKV * HD) as u32, attn_cs_off, 0, false);
            for sp in spans { self.cs_bak_slot_restore(e, sp.seq, slot, attn_cs_off, (E * 3) as u32); }
        }
        self.run_verify_postconv(e, C_WO, spans, d, slot, Arena::vec(mid), Arena::vec(mid), l.attn_post_conv, attn_res, (2 * NKV * HD) as u32, attn_cs_off, 0, save_hist);
        self.eval_qualia_res_probe(e, ip, slot, false, Arena::vec(mid), d.stride as u32, ntok_exec);
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::PostAttn, Arena::vec(mid), d.stride as u32, ntok_exec, 0);
        self.apply_qualia_lowrank(e, ip, slot, crate::qualia::BiasTarget::PostAttn, xin[0], Arena::vec(mid), d.stride as u32, ntok_exec);
        if block_start { blocks.push(cur); }

        // ---- FFN input + router + MoE experts (parallel across `ntok_exec`, skip fused post-conv via pad[2]=1)
        let mut st = blocks.clone(); st.push(mid);
        let x_off = if let Some(lw) = ctl {
            let mut jf = self.mix_job(&st, l.ffn_res_query as i32, 1, &[ar.fin], &[]);
            jf.ncopy[0][0] = ar.cat[3] as i32;
            self.mix_batch(e, C_MIXF, &[jf], d, ntok_exec);
            let job = CtrlJob { u_off: ar.fin, m_off: ar.msg[3], d_off: lw.down[3], out_off: ar.ctrlg[3], gain_off: lw.gain[3],
                                forget_off: lw.forget[3], res_out: ar.finc, ss_off: ar.ssp[3], norm_w: l.ffn_norm as i32, ctr: 11 };
            self.ctrl_dec_batch(e, ip, slot, &[job], d, ntok_exec);
            ar.finc
        } else {
            let jf = self.mix_job(&st, l.ffn_res_query as i32, 1, &[ar.fin], &[l.ffn_norm as i32]);
            self.mix_batch(e, C_MIXF, &[jf], d, ntok_exec);
            ar.fin
        };
        let sel = ar.sel_log + ((self.done.get() - 1) * 16) as u32;
        let split_router = self.qualia_needs_split_router(ip, slot);
        let rpost = MvArgs { post: (!split_router) as u32, ctr: 12, bias_off: l.exp_bias, sel_off: sel, wscale: self.wscale, ..Default::default() };
        self.mv_batch(e, C_ROUTER, &[Self::seg_pb(l.router, NEXP as u32, E as u32, x_off, ar.rlog)], rpost, d, ntok_exec, &[]);
        if split_router {
            self.eval_qualia_route_soft(e, ip, slot, ar.rlog, d.stride as u32, ntok_exec);
            self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::RouterLogit, ar.rlog, d.stride as u32, ntok_exec, 0);
            self.run_topk_strided(e, ar.rlog, l.exp_bias, sel, d.stride as u32, ntok_exec);
        }
        let mut live: Vec<usize> = blocks.clone(); live.push(mid); live.extend_from_slice(pinned);
        let out = va.alloc(&live);
        let dn_rw: u32 = if strict_parity() { 8 } else { 4 };
        let ws_acq = self.wstream_acquire(e, ip);
        let gu_addr = ws_acq.and_then(|(_, g, _)| g).unwrap_or(l.gu.off);
        let dn_addr = ws_acq.and_then(|(_, _, d)| d).unwrap_or(l.dn.off);
        let ma = MoeArgs {
            logits_off: ar.rlog, bias_off: l.exp_bias, sel_off: sel, x_off,
            norm_off: -1, ss_off: -1, ss_n: 0, eps: self.eps,
            gu_lo: gu_addr as u32, gu_hi: (gu_addr >> 32) as u32, gu_expert_bytes: l.gu.expert_bytes as u32, gu_row_bytes: l.gu.row_bytes,
            gu_type: l.gu.ty, act_off: ar.act, wscale: self.wscale, beta: self.situ_beta, lbeta: self.situ_lbeta,
            dn_lo: dn_addr as u32, dn_hi: (dn_addr >> 32) as u32, dn_expert_bytes: l.dn.expert_bytes as u32, dn_row_bytes: l.dn.row_bytes,
            dn_type: l.dn.ty, out_off: Arena::vec(out), res_off: Arena::vec(mid) as i32, cs_off: 0,
            convw_off: l.ffn_post_conv,
            pad: [dn_rw, strict_parity() as u32, 1], // pad[2]=1: skip fused post-conv, output raw y into Arena::vec(out)
        };
        let cpu_side = if ws_acq.is_some() {
            crate::cpu_moe::MoeSide::None
        } else {
            self.cpu_moe.borrow().as_ref()
                .map_or(crate::cpu_moe::MoeSide::None, |c| c.sides(l.gu.off, l.dn.off))
        };
        let dn_part_off = if cpu_side == crate::cpu_moe::MoeSide::Both {
            self.moe_cpu_batch(d, ntok_exec, x_off, sel, Arena::vec(out), l);
            0
        } else {
            let bma = MoeBArgs {
                a: ma, ntok: ntok_exec as u32, tstride: d.stride as u32, cs_stride: CS_SEQ as u32,
                as_off: d.as_off, tiles_off: d.tiles_off, ntiles_off: d.ntiles_off, pad: seq_map as u32,
            };
            let ta = TileArgs {
                ntok: ntok_exec as u32, tstride: d.stride as u32, sel_off: sel, as_off: d.as_off,
                tiles_off: d.tiles_off, ntiles_off: d.ntiles_off, pad: [0; 2],
            };
            self.go(e, C_TOPK, "k_moe_tiles_dec_b", &ta, (1, 1, 1), 128);
            let tile_grid_y = (ntok_exec * TOPK).min(NEXP);
            if !strict_parity() && l.gu.ty == T_IQ4_XS {
                let qa = MvQuantBArgs {
                    nslot: 1, ntok: ntok_exec as u32, tstride: d.stride as u32,
                    xq_off: d.xq_off, xd_off: d.xd_off, pad0: 0, pad1: 0, pad2: ntok_exec as u32,
                    in_off: [x_off, 0, 0, 0],
                    k: [E as u32, 0, 0, 0],
                };
                self.go(e, C_GU, "k_mv_quant_b", &qa, (E / 32, ntok_exec, 1), 32);
                let mut bma_gu = bma;
                bma_gu.a.norm_off = d.xq_off as i32;
                bma_gu.a.ss_off = d.xd_off as i32;
                let gu_k = if ntok_exec > MVB_NT { "k_moe_gu_verify_b8" } else { "k_moe_gu_verify_b" };
                self.go(e, C_GU, gu_k, &bma_gu, (FF / 8, tile_grid_y, 1), 128);
            } else {
                let gu_k = if ntok_exec > MVB_NT { "k_moe_gu_b8" } else { "k_moe_gu_b" };
                self.go(e, C_GU, gu_k, &bma, (FF / 4, tile_grid_y, 1), 128);
            }
            let use_tiled_dn = !strict_parity() && l.dn.ty == T_IQ4_NL;
            if use_tiled_dn {
                let mqa = MoeQuantActArgs {
                    ntok: ntok_exec as u32, tstride: d.stride as u32, act_off: ar.act,
                    xq_off: d.xq_off, xd_off: d.xd_off, pad: [0; 3],
                };
                self.go(e, C_DOWN, "k_moe_quant_act_b", &mqa, (FF / 32, TOPK, ntok_exec), 32);
                let mut bma_dn = bma;
                bma_dn.a.out_off = d.dn_part_off;
                bma_dn.a.norm_off = d.xq_off as i32;
                bma_dn.a.ss_off = d.xd_off as i32;
                let dn_k = if ntok_exec > MVB_NT { "k_moe_down_verify_b8" } else { "k_moe_down_verify_b" };
                self.go(e, C_DOWN, dn_k, &bma_dn, (E / 16, tile_grid_y, 1), 128);
                d.dn_part_off
            } else {
                self.go(e, C_DOWN, "k_moe_down_b", &bma, ((E as u32 / dn_rw / 4) as usize, ntok_exec, 1), 128);
                0
            }
        };
        if let Some((slot_idx, _, _)) = ws_acq {
            self.wstream_release(e, ip, slot_idx, !self.in_cd_tail.get());
        }
        let ffn_cs_off = ((2 * NKV * HD + E) * 3) as u32;
        if let Some(early_spans) = dual_early {
            self.run_verify_postconv(e, C_DOWN, early_spans, d, slot, Arena::vec(out), Arena::vec(out), l.ffn_post_conv, Arena::vec(mid) as i32, (2 * NKV * HD + E) as u32, ffn_cs_off, dn_part_off, false);
            for sp in spans { self.cs_bak_slot_restore(e, sp.seq, slot, ffn_cs_off, (E * 3) as u32); }
        }
        self.run_verify_postconv(e, C_DOWN, spans, d, slot, Arena::vec(out), Arena::vec(out), l.ffn_post_conv, Arena::vec(mid) as i32, (2 * NKV * HD + E) as u32, ffn_cs_off, dn_part_off, save_hist);
        self.eval_qualia_res_probe(e, ip, slot, true, Arena::vec(out), d.stride as u32, ntok_exec);
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::PostFfn, Arena::vec(out), d.stride as u32, ntok_exec, 0);
        self.apply_qualia_lowrank(e, ip, slot, crate::qualia::BiasTarget::PostFfn, x_off, Arena::vec(out), d.stride as u32, ntok_exec);
        self.last_out.set(out);
        self.last_mid.set(mid);
        out
    }

}

/// Target split count of the single-span verify attention: 16 (`kps` 32 at ~300 keys) halves the serial
/// 8-key LDS stage chain per block while keeping all 60 SIMD32 slots busy; 32 splits measured identical
/// (saturated) and 8 (the decode path's `SPLITS`) is 0.3..0.9 ms/round slower at T=2..8. `INK_VSPLITS`
/// is the dev knob for the sweep.
fn verify_splits() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("INK_VSPLITS").ok().and_then(|v| v.parse().ok()).filter(|&v| v > 0).unwrap_or(16))
}
