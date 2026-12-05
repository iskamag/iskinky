//! Batched multi-stream decode (MVB_NT<=4), .qualia weight/bias/thinking gating, and DSpark hooks.

use super::*;

/// Options for one batched decode dispatch (`Engine::encode_step_batch_opts`).
#[derive(Clone, Copy, Default)]
pub struct BatchStepCfg<'a> {
    pub logits: bool,
    pub sampling: Option<&'a [BatchSample]>,
    /// write `fout` (the LM-head input) for every stream, without running the lm_head
    pub hidden: bool,
    /// per-item latent input; replaces the token embedding at `(seq, pos)` verbatim
    pub inject: Option<&'a [Vec<f32>]>,
    /// `--logits-dump`: reduce every stream's logits to a `2k+3`-float summary in this dispatch
    pub stats: bool,
}

impl Engine {
    // ======================================================================== batched decode (phase 3b)
    //
    // One token per stream, one token per dispatch: the decode kernels grow a token axis (`tstride`
    // floats between the arena slices, `cs_stride` between the conv-state regions) instead of running
    // the step once per stream. Each twin keeps a token's terms and their order, so a batched step is
    // bit-identical to `streams` single-stream steps; the weights are fetched once for every token
    // (the gate+up twin also unions the selected experts).
    //
    // Supported configuration: paged K/V, no disk tier, no prune, no persona/LoRA, no CPU experts,
    // no fused mix. Prefill stays per stream (`Session::prefill`).

    /// Allocate (or enlarge) the batched decode arena. Nothing may be in flight on the GPU.
    pub(super) fn batch_arena(&self, ntok: usize) {
        let mut b = self.batched.borrow_mut();
        if b.as_ref().is_some_and(|d| d.ntok >= ntok) { return; }
        let stride = (self.ar.total as usize).div_ceil(64) * 64;
        let base = stride * ntok;
        let as_off = base as u32;
        let tiles_off = as_off + (ntok * TOPK) as u32;
        let ntiles_off = tiles_off + (ntok * TOPK * 3) as u32;
        // 3 slots of pre-quantized Q8_0 activations (aligned to 64 floats); also sized for
        // `k_moe_quant_act_b` across up to `ntok` slices (up to 16 under Dual-Row Tail at B=8).
        const XQ_MAX: usize = 4096;
        const Q8_SLOTS: usize = 3;
        let xq_off = ((ntiles_off as usize + 4).div_ceil(64) * 64) as u32;
        let xq_floats = ((Q8_SLOTS * MVB_MAX_NT * XQ_MAX) / 4).max((ntok * TOPK * FF) / 4);
        let xd_off = xq_off + xq_floats as u32;
        let xd_floats = (Q8_SLOTS * MVB_MAX_NT * (XQ_MAX / 32)).max(ntok * TOPK * (FF / 32));
        // Expert-grouped verify down-projection partials: [ntok.max(MVB_MAX_NT)][TOPK][E] floats
        let dn_part_off = ((xd_off as usize + xd_floats).div_ceil(64) * 64) as u32;
        let dn_part_floats = ntok.max(MVB_MAX_NT) * TOPK * E;
        let total = dn_part_off as usize + dn_part_floats;
        let buf = self.gpu.buffer(total * 4);
        *b = Some(BatchDec { buf, stride, ntok, as_off, tiles_off, ntiles_off, xq_off, xd_off, dn_part_off });
    }

    /// bytes the batched decode arena holds
    pub fn batch_bytes(&self) -> usize { self.batched.borrow().as_ref().map_or(0, |d| d.buf.length()) }

    pub(super) fn bind_batch(&self, e: &Enc, d: &BatchDec) {
        e.buf(&self.w, 0, 0);
        e.buf(&self.pb, 0, 1);
        e.buf(&d.buf, 0, 2);
        e.buf(&self.kv_swa.borrow(), 0, 3);
        e.buf(&self.cs, 0, 4);
        e.buf(&self.toks, 0, 6);
        e.buf(&self.ctr, 0, 7);
    }

    /// Pack per-token stream slot IDs into one u64 (`seq + 1` in byte `b`; 0 falls back to `b`).
    pub(super) fn pack_seq_map(items: &[(usize, usize)]) -> u64 {
        let mut map = 0u64;
        for (b, &(seq, _)) in items.iter().enumerate() {
            assert!(b < MVB_MAX_NT && seq < 255, "seq_map supports up to {MVB_MAX_NT} tokens and seq < 255");
            map |= ((seq as u64) + 1) << (b * 8);
        }
        map
    }

    /// one batched decode step: `poss[s]` is stream `s`'s position (its input token is in `toks`)
    pub fn step_batch(&self, poss: &[usize], logits: bool, argmax: bool) -> CmdBuf {
        let cb = self.gpu.cmd();
        self.encode_step_batch(&cb, poss, logits, argmax);
        cb.commit();
        cb
    }

    pub fn encode_step_batch(&self, cb: &CmdBuf, poss: &[usize], logits: bool, argmax: bool) {
        let items: Vec<(usize, usize)> = poss.iter().enumerate().map(|(s, &p)| (s, p)).collect();
        let greedy = vec![BatchSample::greedy(); poss.len()];
        self.encode_step_batch_seqs(cb, &items, logits, if argmax { Some(greedy.as_slice()) } else { None });
    }

    /// Fast single-stream decode step on `seq` (`encode_step_on` — uses the lean single-token
    /// `k_mv`/`k_moe_gu`/`k_moe_down`/`k_attn_paged*_d` kernels with zero `k_moe_tiles_dec_b`
    /// overhead) with GPU argmax or GPU top-k/top-p sampling writing directly into
    /// `TOKS[tok_base(seq) + pos + 1]`. Safe for 2-step GPU pipelining.
    pub fn step_single_sampled(&self, seq: usize, pos: usize, sample: BatchSample) -> CmdBuf {
        self.step_single_sampled_opts(seq, pos, sample, false)
    }

    /// `step_single_sampled`, plus with `stats` the `--logits-dump` summary of the step's logits
    /// (`logit_stats_row(0)` once the step's command buffer completed: read it before any later
    /// step reuses the scratch).
    pub fn step_single_sampled_opts(&self, seq: usize, pos: usize, sample: BatchSample, stats: bool) -> CmdBuf {
        if self.sparse_on() && pos > 0 && pos % crate::paged::KV_BLK == 0 {
            self.summarize_full_pages(seq, pos / crate::paged::KV_BLK, pos);
        }
        let cb = self.gpu.cmd();
        let mut cx = Cx { e: Enc::new(&cb), cb: None };
        self.encode_step_cx(&mut cx, seq, pos, true, sample.is_greedy());
        if !sample.is_greedy() {
            self.encode_batch_sample(
                &cx.e,
                &[(seq, pos)],
                &[sample],
                0,
                self.ar.logits,
                self.ar.amax,
                None,
            );
        }
        if stats { self.encode_logit_stats(&cx.e, &self.act.borrow(), 1, 0, self.ar.logits, false); }
        cx.e.end();
        cb.commit();
        cb
    }

    /// Batched decode step over an arbitrary active subset of streams `items[b] = (seq, pos)` with
    /// optional per-stream GPU sampling (greedy argmax or GPU top-k/top-p; never pulls full logits
    /// to host). Emitted tokens are written to `TOKS[tok_base(seq) + pos + 1]` and to the compact
    /// trailing slice `read_compact_tokens(items.len())`.
    /// Batched greedy step that also writes every stream's `fout` (`batch_hidden_slot` after the
    /// wait). Used by text-mode swarm agents: sampled token + hidden in one dispatch.
    pub fn step_batch_argmax_hidden(&self, items: &[(usize, usize)]) -> CmdBuf {
        let greedy = vec![BatchSample::greedy(); items.len()];
        let cb = self.gpu.cmd();
        let mut cfg = BatchStepCfg { logits: false, sampling: Some(&greedy), hidden: true, inject: None, stats: false };
        self.encode_step_batch_opts(&cb, items, &mut cfg);
        cb.commit();
        cb
    }

    pub fn step_batch_seqs(&self, items: &[(usize, usize)], logits: bool, sampling: Option<&[BatchSample]>) -> CmdBuf {
        let cb = self.gpu.cmd();
        self.encode_step_batch_seqs(&cb, items, logits, sampling);
        cb.commit();
        cb
    }

    /// `step_batch_seqs` + `--logits-dump`: the per-stream summary of each step is reduced on the
    /// device in the same command buffer and read back by `logit_dump_batch` (no n_vocab D2H).
    pub fn step_batch_seqs_dumped(&self, items: &[(usize, usize)], sampling: &[BatchSample]) -> CmdBuf {
        let cb = self.gpu.cmd();
        self.encode_step_batch_seqs_dumped(&cb, items, sampling);
        cb.commit();
        cb
    }

    pub fn encode_step_batch_seqs_dumped(&self, cb: &CmdBuf, items: &[(usize, usize)], sampling: &[BatchSample]) {
        let mut cfg = BatchStepCfg { logits: true, sampling: Some(sampling), hidden: false, inject: None, stats: true };
        self.encode_step_batch_opts(cb, items, &mut cfg);
    }

    pub fn encode_step_batch_seqs(&self, cb: &CmdBuf, items: &[(usize, usize)], logits: bool, sampling: Option<&[BatchSample]>) {
        let mut cfg = BatchStepCfg { logits, sampling, hidden: false, inject: None, stats: false };
        self.encode_step_batch_opts(cb, items, &mut cfg);
    }

    /// Batched latent step: one decode forward per active stream, the token embedding at `(seq, pos)`
    /// replaced verbatim by `vecs[b]`, and the LM-head input (`fout`) computed without running the
    /// lm_head unless `logits` is set. No token is emitted and no argmax is written.
    ///
    /// `vecs.len() == items.len()`. Synchronous: the staging upload must not race an in-flight step
    /// reading the same buffer, so callers wait for each returned command buffer.
    pub fn step_batch_latent(&self, items: &[(usize, usize)], vecs: &[Vec<f32>], logits: bool) -> CmdBuf {
        assert_eq!(items.len(), vecs.len(), "one latent vector per batch item");
        let cb = self.gpu.cmd();
        let mut cfg = BatchStepCfg { logits, sampling: None, hidden: !logits, inject: Some(vecs), stats: false };
        self.encode_step_batch_opts(&cb, items, &mut cfg);
        cb.commit();
        cb
    }

    fn encode_step_batch_opts(&self, cb: &CmdBuf, items: &[(usize, usize)], cfg: &mut BatchStepCfg<'_>) {
        let (logits, sampling) = (cfg.logits, cfg.sampling);
        assert!(self.paged_decode(), "the batched decode path is the paged path (INK_PAGED_KV=1)");
        assert!(items.len() >= 1 && items.len() <= self.streams,
            "a batched step decodes 1..=streams sequences");
        assert!(items.len() <= MVB_MAX_NT, "at most {MVB_MAX_NT} streams per batched dispatch");
        assert!(!(cfg.hidden && cfg.logits), "hidden-only and logits are exclusive");
        assert!(!self.tier_on(), "the disk tier is single-stream: batched decode cannot use it");
        assert!(!fuse_mix(), "INK_FUSE_MIX is not part of the batched path");
        if let Some(samps) = sampling {
            assert_eq!(samps.len(), items.len(), "sampling slice length must match batch items");
        }
        for (i, &(seq, pos)) in items.iter().enumerate() {
            assert!(seq < self.streams, "stream {seq} of {}", self.streams);
            assert!(pos < self.max_ctx, "stream {seq} pos {pos} >= max_ctx {}", self.max_ctx);
            for &(other, _) in &items[..i] {
                assert_ne!(seq, other, "duplicate stream {seq} in batched decode step");
            }
        }
        let alpha = self.loop_cd.get();
        let cd_pass = self.loop_cd_pass.get().min(N_PASS - 1);
        let cd = logits && alpha != 0.0;
        let dual_tail = cd && self.dual_tail_enabled(items.len());
        self.batch_arena(if dual_tail { items.len() * 2 } else { items.len() });
        let bd = self.batched.borrow();
        let d = bd.as_ref().unwrap();
        let ntok = items.len();
        let seq_map = Self::pack_seq_map(items);
        let e = Enc::new(cb);
        self.bind_batch(&e, d);
        self.encode_qualia_think_gpu(&e, items);
        // page mappings (+ COW if needed) first: both decode parities end up holding what this step reads
        if self.sparse_on() {
            for &(seq, pos) in items {
                if pos > 0 && pos % crate::paged::KV_BLK == 0 {
                    self.summarize_full_pages(seq, pos / crate::paged::KV_BLK, pos);
                }
            }
        }
        for &(seq, pos) in items { self.paged_step_prepare(&e, seq, pos); }
        for (b, &(seq, pos)) in items.iter().enumerate() {
            let base = (b * d.stride) as u32;
            let ea = EmbedArgs { emb_lo: self.tok_embd.off as u32, emb_hi: (self.tok_embd.off >> 32) as u32, row_bytes: self.tok_embd.row_bytes,
                                 norm_off: self.tok_norm, out0: base, out1: base,
                                 tok_index: (self.tok_base(seq) + pos) as u32, ty: self.tok_embd.ty, eps: self.eps };
            self.go(&e, C_EMBED, "k_embed", &ea, (1, 1, 1), 256);
        }
        if let Some(vecs) = cfg.inject { self.batch_inject(&e, d, ntok, vecs); }

        self.done.set(0);
        let mut va = VecAlloc { next: 1, n: N_VEC };
        let mut blocks: Vec<usize> = Vec::new();
        let mut cur = 0usize;
        let tap_on = self.dspark_enabled();
        for ip in 0..LOOP_START {
            if tap_on && ip == 5 { self.dspark_copy_tap(cb, &d.buf, Arena::vec(cur), d.stride as u32, ntok, 0); }
            cur = self.layer_batch(&e, items, seq_map, d, ip, ip, cur, &mut blocks, None, &mut va, &[]);
        }
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        let mut bank = (0usize, 0usize);
        let mut saved_early_nvec = 0usize;
        for pass in 0..N_PASS {
            if pass > 0 { cur = prelude; blocks = prelude_blocks.clone(); }
            let msg = if pass > 0 { Some(bank) } else { None };
            let pinned: Vec<usize> = { let mut p = vec![prelude]; if pass > 0 { p.push(bank.0); p.push(bank.1); } p };
            // INK_LOOP_KV `l02`: a reader that runs after its owner overwrites the owner's row; keep
            // one per-stream backup group and put the owner's rows back after the pass
            let owner_pass = self.loop_kv.owner(pass);
            let bak_slots: Vec<usize> = if !self.kv_writes[slot_of(pass, LOOP_START)] && owner_pass < pass {
                (LOOP_START..LOOP_END).map(|ip| slot_of(owner_pass, ip)).collect()
            } else { Vec::new() };
            if !bak_slots.is_empty() {
                for (b, &(seq, pos)) in items.iter().enumerate() { self.loop_kv_row_bak(&e, seq, pos, 0, &bak_slots, b); }
            }
            for ip in LOOP_START..LOOP_END {
                if tap_on && pass == 1 && ip == 11 { self.dspark_copy_tap(cb, &d.buf, Arena::vec(cur), d.stride as u32, ntok, 1); }
                if tap_on && pass == 2 && ip == 17 { self.dspark_copy_tap(cb, &d.buf, Arena::vec(cur), d.stride as u32, ntok, 2); }
                cur = self.layer_batch(&e, items, seq_map, d, slot_of(pass, ip), ip, cur, &mut blocks, msg, &mut va, &pinned);
            }
            if !bak_slots.is_empty() {
                for (b, &(seq, pos)) in items.iter().enumerate() { self.loop_kv_row_bak(&e, seq, pos, 1, &bak_slots, b); }
            }
            bank = (*blocks.get(prelude_blocks.len() + 1).unwrap_or(&0), cur);
            if cd && pass == cd_pass {
                if dual_tail {
                    let nvec = blocks.len() + 1;
                    assert!(nvec <= 4, "dual_tail expected <= 4 state vectors, got {nvec}");
                    saved_early_nvec = nvec;
                    for b in 0..ntok {
                        let s_src = (b * d.stride) as u32;
                        let s_dst = ((ntok + b) * d.stride) as u32;
                        for (vi, &v) in blocks.iter().enumerate() {
                            self.copy_f32(&e, &d.buf, s_src + Arena::vec(v), &d.buf, s_dst + self.ar.msg[vi], E as u32);
                        }
                        self.copy_f32(&e, &d.buf, s_src + Arena::vec(cur), &d.buf, s_dst + self.ar.msg[blocks.len()], E as u32);
                    }
                } else {
                    self.contrast_logits_batch(&e, items, seq_map, d, cur, &blocks, prelude);
                }
            }
        }
        if dual_tail {
            assert_eq!(saved_early_nvec, blocks.len() + 1);
            for b in 0..ntok {
                let s_dst = ((ntok + b) * d.stride) as u32;
                for (vi, &v) in blocks.iter().enumerate() {
                    self.copy_f32(&e, &d.buf, s_dst + self.ar.msg[vi], &d.buf, s_dst + Arena::vec(v), E as u32);
                }
                self.copy_f32(&e, &d.buf, s_dst + self.ar.msg[blocks.len()], &d.buf, s_dst + Arena::vec(cur), E as u32);
            }
            for &(seq, _) in items { self.cs_bak(&e, seq, 0); }
            let real_spans: Vec<super::verify::VerifySpan> = items.iter().enumerate()
                .map(|(b, &(seq, pos))| super::verify::VerifySpan { seq, pos0: pos, slice0: b, ntok: 1 })
                .collect();
            let early_spans: Vec<super::verify::VerifySpan> = items.iter().enumerate()
                .map(|(b, &(seq, pos))| super::verify::VerifySpan { seq, pos0: pos, slice0: ntok + b, ntok: 1 })
                .collect();
            for ip in LOOP_END..N_PHYS {
                cur = self.layer_verify_multi(&e, &real_spans, Some(&early_spans), ntok, 0, d, ip, ip, cur, &mut blocks, None, &mut va, &[], false);
            }
        } else {
            for ip in LOOP_END..N_PHYS { cur = self.layer_batch(&e, items, seq_map, d, ip, ip, cur, &mut blocks, None, &mut va, &[]); }
        }

        if cfg.hidden {
            self.output_mix_batch(&e, cur, &blocks, self.ar.fout, d, ntok);
        }
        if logits {
            if cd {
                if dual_tail {
                    self.output_mix_batch(&e, cur, &blocks, self.ar.fout, d, ntok * 2);
                    for b in 0..ntok {
                        let src = ((ntok + b) * d.stride) as u32 + self.ar.fout;
                        let dst = (b * d.stride) as u32 + self.ar.fout2;
                        self.copy_f32(&e, &d.buf, src, &d.buf, dst, E as u32);
                    }
                } else {
                    self.output_mix_batch(&e, cur, &blocks, self.ar.fout, d, ntok);
                }
                self.mv_loopcd_batch(&e, self.ar.fout, self.ar.fout2, self.ar.logits, alpha, d, ntok);
            } else {
                self.output_logits_batch(&e, cur, &blocks, self.ar.logits, d, ntok);
            }
            if tap_on {
                self.dspark_copy_tap(cb, &d.buf, self.ar.fout, d.stride as u32, ntok, 3);
            }
            self.apply_qualia_logits(&e, self.ar.logits, d.stride as u32, ntok);
        }
        if let Some(samps) = sampling {
            if logits {
                self.encode_batch_sample(&e, items, samps, d.stride as u32, self.ar.logits, self.ar.amax, Some(self.compact_tok_off() as u32));
            }
        }
        // after the sampler: the chosen token is the stats row's `chosen` entry
        cfg.stats &= logits && sampling.is_some();
        if cfg.stats { self.encode_logit_stats(&e, &d.buf, ntok, d.stride as u32, self.ar.logits, true); }
        e.end();
    }

    /// Encode batched GPU argmax (if all streams are greedy) or GPU top-k/top-p sampling over `items`.
    pub(super) fn encode_batch_sample(
        &self,
        e: &Enc,
        items: &[(usize, usize)],
        samps: &[BatchSample],
        tstride: u32,
        logits_off: u32,
        scratch_off: u32,
        compact_off: Option<u32>,
    ) {
        let ntok = items.len();
        let all_greedy = samps.iter().all(|s| s.is_greedy());
        let co = compact_off.unwrap_or(u32::MAX);
        if all_greedy {
            let nparts = 128u32;
            let mut am = ArgmaxBatchArgs {
                logits_off, n: self.n_vocab as u32, part_off: scratch_off, nparts,
                tstride, ntok: ntok as u32, compact_off: co, pad: 0, out_idx: [0; 8],
            };
            for (b, &(seq, pos)) in items.iter().enumerate() {
                am.out_idx[b] = (self.tok_base(seq) + pos + 1) as u32;
            }
            self.go(e, C_ARGMAX, "k_argmax_b1", &am, (nparts as usize, ntok, 1), 1024);
            self.go(e, C_ARGMAX, "k_argmax_b2", &am, (ntok, 1, 1), 32);
        } else {
            let mut tk = TopkLogitsBArgs {
                logits_off, n: self.n_vocab as u32, topk_off: scratch_off, tstride,
                ntok: ntok as u32, pad0: 0, pad1: 0, pad2: 0, top_k: [1; 8],
            };
            let mut sa = SampleBatchArgs {
                topk_off: scratch_off, tstride, ntok: ntok as u32, compact_off: co,
                softcap: self.softcap, pad0: 0, pad1: 0, pad2: 0, s: [SampleStream::default(); 8],
            };
            for (b, (&(seq, pos), &sp)) in items.iter().zip(samps).enumerate() {
                let k = if sp.is_greedy() { 1 } else { sp.top_k.clamp(1, 128) } as u32;
                tk.top_k[b] = k;
                sa.s[b] = SampleStream {
                    temp: if sp.is_greedy() { 0.0 } else { sp.temp },
                    top_p: sp.top_p,
                    top_k: k,
                    out_idx: (self.tok_base(seq) + pos + 1) as u32,
                    rng_idx: seq as u32,
                    pad: 0,
                };
            }
            self.go(e, C_ARGMAX, "k_topk_logits_b", &tk, (ntok, 1, 1), 256);
            e.buf(&self.rng, 0, 8);
            self.go(e, C_ARGMAX, "k_sample_topk_b", &sa, (ntok, 1, 1), 128);
            e.unbind(8);
        }
    }

    /// Reduce per-stream logits (softcap, lse, entropy, top-k) into rows `0..ntok` of the stats
    /// scratch, in this command buffer right after sampling. `logit_stats_row` / `logit_dump_batch`
    /// read it back as `2k+3` floats per stream instead of n_vocab. `arena` holds the logits at
    /// `logits_off + b * tstride` (the batched arena or the single-stream arena); slot 6 (TOKS) is
    /// already bound by `bind` / `bind_batch`.
    pub(super) fn encode_logit_stats(&self, e: &Enc, arena: &Buf, ntok: usize, tstride: u32,
                                     logits_off: u32, with_chosen: bool) {
        self.ensure_logit_stats(ntok);
        let a = LogitStatsArgs {
            logits_off, n: self.n_vocab as u32, tstride, out_off: 0,
            ntok: ntok as u32, k: crate::logit_dump::top_k() as u32,
            chosen_off: if with_chosen { self.compact_tok_off() as u32 } else { u32::MAX },
            cap_bits: self.softcap.to_bits(), pad: [0; 2],
        };
        let s = self.logit_stats.borrow();
        e.buf(arena, 0, 2);
        e.buf(s.as_ref().expect("logit stats scratch"), 0, 8);
        self.go(e, C_ARGMAX, "k_logit_stats", &a, (ntok, 1, 1), 256);
        e.unbind(8);
    }

    fn ensure_logit_stats(&self, ntok: usize) {
        let row = crate::logit_dump::row_floats(crate::logit_dump::top_k());
        let need = ntok * row * 4;
        let mut s = self.logit_stats.borrow_mut();
        match *s {
            Some(ref b) if b.length() >= need => {}
            _ => *s = Some(self.gpu.buffer(need.max(MVB_MAX_NT * row * 4))),
        }
    }

    /// Row `b` of the last `k_logit_stats` dispatch (`encode_logit_stats`), read after its wait.
    pub fn logit_stats_row(&self, b: usize) -> Option<Vec<f32>> {
        let nf = crate::logit_dump::row_floats(crate::logit_dump::top_k());
        let s = self.logit_stats.borrow();
        let buf = s.as_ref()?;
        Some(buf.read_range::<f32>(b * nf * 4, nf))
    }

    /// Write the `--logits-dump` line of one stats row: `pos` is the prefill position the row's
    /// logits score, `tok` the token the sampler picked from them, `seq` the engine stream slot.
    pub fn logit_dump_row(&self, b: usize, pos: usize, seq: usize, tok: u32) {
        if let Some(f) = self.logit_stats_row(b).and_then(|r| crate::logit_dump::read_row(&r, pos, seq, tok)) {
            crate::logit_dump::write(&f);
        }
    }

    /// Write one dump line per stream of the step just run by `step_batch_seqs_dumped`.
    pub fn logit_dump_batch(&self, items: &[(usize, usize)]) {
        let toks = self.read_compact_tokens(items.len());
        for (b, &(seq, pos)) in items.iter().enumerate() {
            self.logit_dump_row(b, pos, seq, toks[b]);
        }
    }

    /// One stream's logits of the last batched step (test/dev read; a decode loop reads `token_at`).
    pub fn batch_logits(&self, seq: usize) -> Vec<f32> { self.batch_logits_at(seq, self.ar.logits) }
    /// One stream's vector at arena offset `off` of the last batched step.
    pub fn batch_logits_at(&self, seq: usize, off: u32) -> Vec<f32> {
        let bd = self.batched.borrow();
        let d = bd.as_ref().expect("batch_logits before the first batched step");
        assert!(seq < d.ntok, "stream {seq} of {}", d.ntok);
        d.buf.read_range::<f32>((seq * d.stride + off as usize) * 4, self.n_vocab)
    }

    /// The LM-head input (`fout`) of batch slot `b` of the last batched step, `E` floats.
    pub fn batch_hidden_slot(&self, b: usize) -> Vec<f32> {
        let bd = self.batched.borrow();
        let d = bd.as_ref().expect("batch_hidden_slot before the first batched step");
        assert!(b < d.ntok, "batch slot {b} of {}", d.ntok);
        d.buf.read_range::<f32>((b * d.stride + self.ar.fout as usize) * 4, E)
    }

    /// Upload `vecs` once and copy each into its stream's vec-0 slice of the batch arena,
    /// replacing the token embedding that `k_embed` just wrote. One H2D per step, no per-stream sync.
    fn batch_inject(&self, e: &Enc, d: &BatchDec, ntok: usize, vecs: &[Vec<f32>]) {
        assert_eq!(vecs.len(), ntok, "one latent vector per batch item");
        let mut flat: Vec<f32> = Vec::with_capacity(vecs.len() * E);
        for v in vecs { assert_eq!(v.len(), E, "latent vector dim {} != {E}", v.len()); flat.extend_from_slice(v); }
        let need = flat.len() * 4;
        let mut slot = self.latent_buf.borrow_mut();
        if slot.as_ref().map_or(true, |b| b.length() < need) {
            *slot = Some(self.gpu.buffer(need.max(MVB_MAX_NT * E * 4)));
        }
        let buf = slot.as_ref().unwrap();
        buf.write_range(0, &flat);
        for b in 0..vecs.len() {
            self.copy_f32(e, buf, (b * E) as u32, &d.buf, (b * d.stride) as u32, E as u32);
        }
    }

    /// state of the batched arena: (streams, bytes) or (0, 0) before the first batched step
    pub fn batch_info(&self) -> (usize, usize) {
        self.batched.borrow().as_ref().map_or((0, 0), |d| (d.ntok, d.buf.length()))
    }

    /// Final output mix + RMSNorm for every stream, into `dst` (per-slice offset).
    pub(super) fn output_mix_batch(&self, e: &Enc, cur: usize, blocks: &[usize], dst: u32, d: &BatchDec, ntok: usize) {
        let mut st = blocks.to_vec(); st.push(cur);
        let j = self.mix_job(&st, self.output_res_query as i32, 1, &[dst], &[self.output_norm as i32]);
        self.mix_batch(e, C_OMIX, &[j], d, ntok);
    }

    /// Batched fused --loop-cd lm_head: one pass over output.weight for all streams' (last, early) pairs.
    pub(super) fn mv_loopcd_batch(&self, e: &Enc, in_last: u32, in_early: u32, dst: u32, alpha: f32, d: &BatchDec, ntok: usize) {
        assert!(self.output.ty != T_Q8_0 || self.output.k as usize <= LM_XQ_MAX,
            "output.weight K={} exceeds LM_XQ_MAX={LM_XQ_MAX}", self.output.k);
        let mut seg = Self::seg(&self.output, in_last, dst);
        let strict = strict_parity();
        if !strict && self.output.ty == T_Q8_0 && (self.output.k as usize) <= 4096 && self.output.k % 32 == 0 {
            // Linearity of lm_head: W @ ((1+alpha)*fout - alpha*fout2) == (1+alpha)*(W@fout) - alpha*(W@fout2).
            // Blend in fp32 inside k_mv_quant_b (pad0=1, pad1=alpha.to_bits()) and run single-pass k_mv_q8_b!
            let qa = MvQuantBArgs {
                nslot: 1, ntok: ntok as u32, tstride: d.stride as u32,
                xq_off: d.xq_off, xd_off: d.xd_off, pad0: 1, pad1: alpha.to_bits(), pad2: 0,
                in_off: [in_last, in_early, 0, 0],
                k: [self.output.k, self.output.k, 0, 0],
            };
            self.go(e, C_LMHEAD, "k_mv_quant_b", &qa, ((self.output.k / 32) as usize, ntok, 1), 32);
            seg.nrows = self.n_vocab as u32;
            seg.tg_start = 0;
            seg.pad[0] = 0;
            let tg = seg.nrows.div_ceil(8);
            let mut a = MvArgs { nseg: 1, eps: self.eps, ..MvArgs::default() };
            a.seg[0] = seg;
            let q = MvQ8BArgs {
                b: MvBArgs { a, ntok: ntok as u32, tstride: d.stride as u32, cs_stride: CS_SEQ as u32, pad: 0 },
                xq_off: d.xq_off, xd_off: d.xd_off, pad0: 0, pad1: 0,
            };
            let kname = if ntok > MVB_NT { "k_mv_q8_b8" } else { "k_mv_q8_b" };
            self.go(e, C_LMHEAD, kname, &q, (tg as usize, 1, 1), 128);
            return;
        }
        let nr: u32 = if strict { 8 } else { 4 };
        seg.pad[0] = if strict { 0 } else { nr };
        let tg = seg.nrows.div_ceil(4 * nr);
        for c0 in (0..ntok).step_by(MVB_NT) {
            let cn = (ntok - c0).min(MVB_NT);
            let off = (c0 * d.stride) as u32;
            let mut s = seg;
            s.in_off += off;
            s.out_off += off;
            let a = LoopCdMvArgs {
                seg: s, early_off: in_early + off, n_vocab: self.n_vocab as u32, ntok: cn as u32,
                tstride: d.stride as u32, alpha, pad: [0; 3],
            };
            self.go(e, C_LMHEAD, "k_mv_loopcd_b", &a, (tg as usize, 1, 1), 128);
        }
    }

    /// The head of a batched step: the output mix and lm_head for every stream, into `dst`.
    pub(super) fn output_logits_batch(&self, e: &Enc, cur: usize, blocks: &[usize], dst: u32, d: &BatchDec, ntok: usize) {
        let ar = self.ar;
        self.output_mix_batch(e, cur, blocks, ar.fout, d, ntok);
        self.mv_batch(e, C_LMHEAD, &[Self::seg(&self.output, ar.fout, dst)], MvArgs::default(), d, ntok, 0);
    }

    /// `--loop-cd` in a batched step: the contrast pass's post-tail hidden vector of every stream into `ar.fout2`.
    ///
    /// Same structure and the same traps as the single-stream `contrast_logits`: the tail runs on each
    /// stream's snapshot (its slice holds it) before the real tail, which overwrites the K/V rows the
    /// contrast tail writes at the current position, and every stream's tail conv state is saved and put
    /// back because the 3-tap ring is not idempotent.
    pub(super) fn contrast_logits_batch(&self, e: &Enc, items: &[(usize, usize)], seq_map: u64, d: &BatchDec, cur: usize, blocks: &[usize], prelude: usize) {
        let ntok = items.len();
        for (b, &(seq, _)) in items.iter().enumerate() { self.cs_bak_tok(e, seq, b, 0); }
        let (mut early, pinned) = (cur, [prelude]);
        let mut st = blocks.to_vec();
        let mut va = VecAlloc { next: 1, n: N_VEC };
        self.in_cd_tail.set(true);
        for ip in LOOP_END..N_PHYS { early = self.layer_batch(e, items, seq_map, d, ip, ip, early, &mut st, None, &mut va, &pinned); }
        self.in_cd_tail.set(false);
        self.output_mix_batch(e, early, &st, self.ar.fout2, d, ntok);
        for (b, &(seq, _)) in items.iter().enumerate() { self.cs_bak_tok(e, seq, b, 1); }
    }

    /// `k_mv_b` over every stream: same segment list, one weight fetch per row for all tokens
    pub(super) fn mv_batch(&self, e: &Enc, cls: u32, segs: &[Seg], post: MvArgs, d: &BatchDec, ntok: usize, seq_map: u64) {
        if self.skip.get() & (1 << cls) != 0 { return; }
        let strict = strict_parity();
        // Zero-LDS Q8_0 fast path: pre-quantize each unique (in_off, K) once into BatchDec scratch
        // and stream Q8_0 rows at NR=1 row/wave (4 rows/WG, 0 LDS) for full CU occupancy.
        if !strict && post.post == 0 && !segs.is_empty()
            && segs.iter().all(|s| s.wtype == T_Q8_0 && s.epi <= 1 && (s.k as usize) <= 4096 && s.k % 32 == 0)
        {
            let mut slots: [(u32, u32); 3] = [(0, 0); 3];
            let mut nslot = 0usize;
            let mut qidx = [0u32; 12];
            let mut ok = true;
            for (i, s) in segs.iter().enumerate() {
                if let Some(pos) = slots[..nslot].iter().position(|&(o, k)| o == s.in_off && k == s.k) {
                    qidx[i] = pos as u32;
                } else if nslot < 3 {
                    slots[nslot] = (s.in_off, s.k);
                    qidx[i] = nslot as u32;
                    nslot += 1;
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                let mut a_base = MvArgs { nseg: segs.len() as u32, eps: self.eps, ..post };
                let mut tg = 0u32;
                for (i, s) in segs.iter().enumerate() {
                    a_base.seg[i] = *s;
                    a_base.seg[i].tg_start = tg;
                    a_base.seg[i].pad[0] = qidx[i];
                    tg += s.nrows.div_ceil(8);
                }
                for c0 in (0..ntok).step_by(MVB_MAX_NT) {
                    let cn = (ntok - c0).min(MVB_MAX_NT);
                    let off = (c0 * d.stride) as u32;
                    let mut qa = MvQuantBArgs {
                        nslot: nslot as u32, ntok: cn as u32, tstride: d.stride as u32,
                        xq_off: d.xq_off, xd_off: d.xd_off, pad0: 0, pad1: 0, pad2: 0,
                        in_off: [0; 4], k: [0; 4],
                    };
                    let mut max_nb = 0u32;
                    for s in 0..nslot {
                        qa.in_off[s] = slots[s].0 + off;
                        qa.k[s] = slots[s].1;
                        max_nb = max_nb.max(slots[s].1 / 32);
                    }
                    self.go(e, cls, "k_mv_quant_b", &qa, (max_nb as usize, cn, nslot), 32);
                    let mut ac = a_base;
                    if c0 > 0 {
                        for i in 0..segs.len() {
                            ac.seg[i].in_off += off;
                            ac.seg[i].out_off += off;
                            if ac.seg[i].res_off >= 0 { ac.seg[i].res_off += off as i32; }
                        }
                    }
                    let (sm_lo, sm_hi) = if c0 == 0 {
                        (seq_map as u32, (seq_map >> 32) as u32)
                    } else {
                        (0u32, 0u32)
                    };
                    let q = MvQ8BArgs {
                        b: MvBArgs { a: ac, ntok: cn as u32, tstride: d.stride as u32, cs_stride: CS_SEQ as u32, pad: sm_lo },
                        xq_off: d.xq_off, xd_off: d.xd_off, pad0: sm_hi, pad1: 0,
                    };
                    let kname = if cn > MVB_NT { "k_mv_q8_b8" } else { "k_mv_q8_b" };
                    self.go(e, cls, kname, &q, (tg as usize, 1, 1), 128);
                }
                return;
            }
        }
        // Zero-LDS F16 fast path (router + loop controller down): 4 rows/WG x 4 waves split-K
        // (4x less FP32 activation L2 traffic & f32->f16 conversion, 64..192 waves across 60 CUs,
        // and 4-way parallel topk_sg in the last workgroup).
        if !strict && !segs.is_empty()
            && segs.iter().all(|s| s.wtype == T_F16 && s.epi == 0 && s.k % 8 == 0)
        {
            let mut a_base = MvArgs { nseg: segs.len() as u32, eps: self.eps, ..post };
            let mut tg = 0u32;
            for (i, s) in segs.iter().enumerate() {
                a_base.seg[i] = *s;
                a_base.seg[i].tg_start = tg;
                tg += s.nrows.div_ceil(4);
            }
            for c0 in (0..ntok).step_by(MVB_MAX_NT) {
                let cn = (ntok - c0).min(MVB_MAX_NT);
                let mut ac = a_base;
                if c0 > 0 {
                    let off = (c0 * d.stride) as u32;
                    for i in 0..segs.len() {
                        ac.seg[i].in_off += off;
                        ac.seg[i].out_off += off;
                    }
                    if ac.post == 1 { ac.sel_off += off; }
                }
                let b = MvBArgs { a: ac, ntok: cn as u32, tstride: d.stride as u32, cs_stride: CS_SEQ as u32, pad: 0 };
                let kname = if cn > MVB_NT { "k_mv_f16_b8" } else { "k_mv_f16_b" };
                self.go(e, cls, kname, &b, (tg as usize, 1, 1), 128);
            }
            return;
        }
        let mut a = MvArgs { nseg: segs.len() as u32, eps: self.eps, ..post };
        let mut tg = 0u32;
        for (i, s) in segs.iter().enumerate() {
            a.seg[i] = *s;
            a.seg[i].tg_start = tg;
            // Rows per wave only changes how rows map to waves, never a row's sum. The batch already
            // multiplies the work in flight by `ntok`, so the single path's 8-rows/wave case for long
            // segments is 4 here (8 with INK_STRICT_PARITY, which fixes the gate's geometry).
            let nr: u32 = if strict { 8 }
                else if s.wtype == T_Q8_0 || s.wtype == T_F16 || s.nrows >= 16384 { 4 }
                else { 2 };
            a.seg[i].pad[0] = if strict { 0 } else { nr };
            tg += s.nrows.div_ceil(4 * nr);
        }
        for c0 in (0..ntok).step_by(MVB_NT) {
            let cn = (ntok - c0).min(MVB_NT);
            let mut ac = a;
            if c0 > 0 {
                let off = (c0 * d.stride) as u32;
                for i in 0..segs.len() {
                    ac.seg[i].in_off += off;
                    ac.seg[i].out_off += off;
                    if ac.seg[i].res_off >= 0 { ac.seg[i].res_off += off as i32; }
                }
                if ac.post == 1 { ac.sel_off += off; }
            }
            let chunk_sm = if c0 < 8 { (seq_map >> (c0 * 8)) as u32 } else { 0u32 };
            let b = MvBArgs { a: ac, ntok: cn as u32, tstride: d.stride as u32, cs_stride: CS_SEQ as u32, pad: chunk_sm };
            self.go(e, cls, "k_mv_b", &b, (tg as usize, 1, 1), 128);
        }
    }

    /// `k_mix` over every stream: one block per (job, token), so the Gram/reduction order is the
    /// decode kernel's own (the prefill `k_mix_b_*` reduces over one wave and is not bit-equal to it)
    pub(super) fn mix_batch(&self, e: &Enc, cls: u32, jobs: &[MixJob], d: &BatchDec, ntok: usize) {
        if self.skip.get() & (1 << cls) != 0 { return; }
        let js: Vec<MixJob> = jobs.iter().map(|j| MixJob { ntok: ntok as u32, tstride: d.stride as u32, ..*j }).collect();
        e.pso(&self.gpu.pso("k_mix"));
        e.bytes_slice(&js, 5);
        e.dispatch((js.len(), ntok, 1), 768);
        e.barrier();
    }

    /// the loop controllers of one layer over every stream: `k_mv_b` on the fp16 controller rows, then
    /// `k_ctrl_apply_f16_b` for the gain/forget apply and the fused RMSNorm
    pub(super) fn ctrl_dec_batch(&self, e: &Enc, ip: usize, slot: usize, jobs: &[CtrlJob], d: &BatchDec, ntok: usize) {
        let ar = self.ar;
        let ctrls: Vec<usize> = jobs.iter().map(|j| ar.ctrlg.iter().position(|&o| o == j.out_off).unwrap()).collect();
        for (j, &c) in jobs.iter().zip(&ctrls) {
            self.apply_qualia_ctrl_scale(e, ip, slot, c, j.m_off, ar.cat[c] + E as u32, d.stride as u32, ntok);
        }
        let segs: Vec<Seg> = jobs.iter().zip(&ctrls).map(|(j, &c)| {
            Self::seg_pb(j.d_off, 64, (2 * E) as u32, ar.cat[c], j.out_off)
        }).collect();
        self.mv_batch(e, C_CTRLD, &segs, MvArgs::default(), d, ntok, 0);
        for (j, &c) in jobs.iter().zip(&ctrls) {
            self.apply_qualia_ctrl_bias(e, ip, slot, c, j.out_off, d.stride as u32, ntok, 0);
            self.eval_qualia_ctrl_probe(e, ip, slot, c, j.out_off, d.stride as u32, ntok);
        }
        let mut a = CtrlArgs { n_c: jobs.len() as u32, tstride: d.stride as u32, ..Default::default() };
        for (i, j) in jobs.iter().enumerate() { a.job[i] = *j; }
        self.go(e, C_CTRLA, "k_ctrl_apply_f16_b", &a, (E / 32, jobs.len(), ntok), 256);
    }

    /// One attention dispatch over a packed reader group: the contiguous instantiation, or the listed
    /// one reading the group's page sets from slot 10 (`sel_off` pages in per token). The layer's pool
    /// and both parity tables are bound by the caller (slots 3, 8, 9).
    #[allow(clippy::too_many_arguments)]
    fn attn_batch_group(&self, e: &Enc, d: &BatchDec, group: &[AttnTok], listed: bool, base: AttnArgs,
                        n_pages: u32, slot_i: u32, pt_wrap: u32, pt_base: u32, pt_stride: u32, use_kv4: bool) {
        let Some(maxsplit) = group.iter().map(|t| t.nsplit as usize).max() else { return };
        let mut ba = PagedAttnBArgs { pa: PagedAttnArgs { a: base, n_pages, slot: slot_i, pt_wrap, pad: 0, local_n: 0, local_idx: 0, local_row_bytes: 0 },
                                       ntok: group.len() as u32, tstride: d.stride as u32, cs_stride: CS_SEQ as u32,
                                       pt_base, pt_stride, tok: [AttnTok::default(); 8] };
        ba.tok[..group.len()].copy_from_slice(group);
        let kname = match (use_kv4, listed) {
            (false, false) => "k_attn_paged_b",
            (false, true) => "k_attn_paged_listed_b",
            (true, false) => "k_attn_paged_kv4_b",
            (true, true) => "k_attn_paged_kv4_listed_b",
        };
        if listed {
            // a listed read addresses `nkeys / KV_BLK` pages of the list; both builders emit whole pages
            assert!(group.iter().all(|t| t.nkeys as usize % crate::paged::KV_BLK == 0),
                "a listed read must be a whole number of pages");
            e.buf(self.page_sets.as_ref().expect("listed read without page sets"), 0, 10);
        }
        self.go(e, C_ATTN, kname, &ba, (maxsplit, NKV, group.len()), 128);
        if listed { e.unbind(10); }
    }

    /// One layer of a batched decode step: the single-token layer with a token axis. The arena offsets
    /// are the single-token `Arena` offsets, relative to each stream's slice.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn layer_batch(&self, e: &Enc, items: &[(usize, usize)], seq_map: u64, d: &BatchDec, slot: usize, ip: usize, cur: usize, blocks: &mut Vec<usize>,
                   msg: Option<(usize, usize)>, va: &mut VecAlloc, pinned: &[usize]) -> usize {
        let ntok = items.len();
        self.done.set(self.done.get() + 1);
        let l = &self.layers[ip];
        let ar = self.ar;
        let ctl = msg.map(|_| &self.loops[ip - LOOP_START]);
        let cs_slot = (slot * NCH * 3) as u32;
        let norms: [i32; 3] = if l.swa { [l.attn_norm; 3] } else { [l.q_inp_norm, l.k_inp_norm, l.v_inp_norm] };
        let mut st = blocks.clone(); st.push(cur);
        let nq = if l.attn_res_query >= 0 { l.n_attn_q } else { 1 };

        // ---- attention inputs: depth mix (+ loop control) -> normalized q/k/v inputs
        let xin: [u32; 3];
        if let Some(lw) = ctl {
            let (b0, b1) = msg.unwrap();
            let mut ja = self.mix_job(&st, l.attn_res_query, nq, &ar.inp[..nq as usize], &[]);
            if l.swa { ja.ncopy[0] = [ar.cat[0] as i32, ar.cat[1] as i32, ar.cat[2] as i32]; }
            else { for j in 0..3 { ja.ncopy[j][0] = ar.cat[j] as i32; } }
            let mut jm = self.mix_job(&[b0, b1], lw.msg_query as i32, 4, &ar.msg, &[]);
            for j in 0..4 { jm.ncopy[j][0] = (ar.cat[j] + E as u32) as i32; }
            self.mix_batch(e, C_MIXA, &[ja, jm], d, ntok);
            let mut cj = Vec::new();
            for j in 0..3 {
                let u = if l.swa { ar.inp[0] } else { ar.inp[j] };
                cj.push(CtrlJob { u_off: u, m_off: ar.msg[j], d_off: lw.down[j], out_off: ar.ctrlg[j], gain_off: lw.gain[j],
                                  forget_off: lw.forget[j], res_out: ar.cin[j], ss_off: ar.ssp[j], norm_w: norms[j], ctr: 8 + j as u32 });
            }
            self.ctrl_dec_batch(e, ip, slot, &cj, d, ntok);
            xin = ar.cin;
        } else {
            let nn: Vec<i32> = if l.swa { vec![l.attn_norm] } else { norms.to_vec() };
            self.mix_batch(e, C_MIXA, &[self.mix_job(&st, l.attn_res_query, nq, &ar.inp[..nq as usize], &nn)], d, ntok);
            xin = if l.swa { [ar.inp[0]; 3] } else { [ar.inp[0], ar.inp[1], ar.inp[2]] };
        }
        if l.swa {
            self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::MixIn, xin[0], d.stride as u32, ntok, 0);
        } else {
            for j in 0..3 {
                self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::MixIn, xin[j], d.stride as u32, ntok, 0);
            }
        }
        // ---- fused projections (one dispatch over every stream)
        let mut segs = vec![Self::seg(&l.wq, xin[0], ar.q), Self::seg(&l.wgate, xin[0], ar.gate), Self::seg(&l.wrel, xin[0], ar.rel),
                            Self::seg(&l.wsink, xin[0], ar.sink), Self::seg(&l.wk, xin[1], ar.k), Self::seg(&l.wv, xin[2], ar.v)];
        if let (Some(kp), Some(vp)) = (&l.kconvp, &l.vconvp) { segs.push(Self::seg(kp, xin[1], ar.kdyn)); segs.push(Self::seg(vp, xin[2], ar.vdyn)); }
        self.mv_batch(e, C_QKV, &segs, MvArgs::default(), d, ntok, seq_map);
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::AttnGatePre, ar.gate, d.stride as u32, ntok, 0);

        // ---- paged decode attention, one dispatch per page-set kind over the tokens that read it.
        // The host chooses each reader's set (docs/shared-kv.md §4.1): the identity list when the
        // stream maps its whole range (the contiguous instantiation, no list built), otherwise the
        // mapped pages, and the Quest selection under `--sparse-topk`. A batch may put one stream in
        // each dispatch; the arena slice a token reads travels in `AttnTok.slice`, so a dispatch
        // packs only its own readers.
        let kind = if l.swa { 0 } else { 1 };
        let (n_pages, pt_wrap, pt_base, pt_stride) = {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("paged decode without a pool");
            let n = if l.swa { p.swa.n_pages } else { p.full.n_pages };
            let (b, s) = p.pt_stripe(kind);
            (n as u32, if l.swa { p.seqs[0].swa.wrap } else { p.seqs[0].full.wrap }, b, s)
        };
        let base = AttnArgs {
            cs_off: cs_slot, kdyn_off: if l.swa { -1 } else { ar.kdyn as i32 }, vdyn_off: if l.swa { -1 } else { ar.vdyn as i32 },
            q_off: ar.q, k_off: ar.k, v_off: ar.v, r_off: ar.rel, sink_off: ar.sink, part_off: ar.part,
            kconv_w: l.k_conv, vconv_w: l.v_conv, qclip_w: l.q_clip, relclip_w: l.rel_clip, relbias_w: l.rel_bias,
            ctr: 0, gate_off: ar.gate, out_off: ar.attn_g, istr: HD as u32, ..Default::default()
        };
        let slot_i = self.slot_kind[slot].1 as u32;
        let use_kv4 = !l.swa && self.kv4;
        let mut cont: Vec<AttnTok> = Vec::with_capacity(ntok);
        let mut listed: Vec<AttnTok> = Vec::with_capacity(ntok);
        for (b, &(seq, pos)) in items.iter().enumerate() {
            let tau = if l.swa { 1.0 } else { 1.0 + self.log_alpha * (((pos + 1) as f32 / self.log_floor).max(1.0)).ln() };
            let swa_floor = if l.swa { self.swa_min_kpos(seq).min(pos) } else { 0 };
            let first_pos = if l.swa { (pos + 1).saturating_sub(EXT).max(swa_floor) } else { 0 };
            let nkeys = pos + 1 - first_pos;
            let kps = Self::split_kps(nkeys);
            let mut t = AttnTok { pos: pos as u32, nkeys: nkeys as u32, first_pos: first_pos as u32, kps: kps as u32,
                                  nsplit: nkeys.div_ceil(kps) as u32, sp0: 0, tau, par: (((seq as u32) + 1) << 8) | ((pos & 1) as u32),
                                  sel_off: 0, slice: b as u32 };
            let total_pages = pos / crate::paged::KV_BLK + 1;
            // a Quest selection is only taken over a range the table maps whole: its sinks and recent
            // pages are emitted by logical index, not filtered through the table
            let mapped = self.maps_range(seq, kind, first_pos / crate::paged::KV_BLK, pos / crate::paged::KV_BLK);
            let set = if !l.swa && mapped && self.sparse_on() && self.sparse_can_select(seq, total_pages) {
                // the Quest selection scores with this token's query, so bind its arena slice
                let list_slot = self.page_set_slot(seq, 1, true);
                e.buf(&d.buf, b * d.stride * 4, 2);
                let (sel_off, n_sel) = self.sparse_select_gpu(e, seq, list_slot, slot_i as usize, total_pages, ar.q, l.q_clip, tau, pos & 1);
                e.buf(&d.buf, 0, 2);
                let (pps, nsp) = crate::sparse::sparse_split_pages(n_sel, MAX_SPLIT);
                t.first_pos = 0;
                t.nkeys = (n_sel * crate::paged::KV_BLK) as u32;
                t.kps = (pps * crate::paged::KV_BLK) as u32;
                t.nsplit = nsp as u32;
                Some(sel_off)
            } else if mapped {
                None
            } else {
                // the pages that exist: the stream's context does not cover the whole range
                let slot_ps = self.page_set_slot(seq, kind, true);
                let set = self.page_set_list(seq, kind, first_pos / crate::paged::KV_BLK, pos / crate::paged::KV_BLK, slot_ps);
                if let Some((_, n_set)) = set {
                    // the same keys-per-split geometry over the list: `pps` pages per split
                    let pps = kps.div_ceil(crate::paged::KV_BLK).max(1);
                    t.nkeys = (n_set as usize * crate::paged::KV_BLK) as u32;
                    t.kps = (pps * crate::paged::KV_BLK) as u32;
                    t.nsplit = (n_set as usize).div_ceil(pps) as u32;
                }
                set.map(|(sel_off, _)| sel_off)
            };
            match set {
                Some(sel_off) => { t.sel_off = sel_off; listed.push(t); }
                None => cont.push(t),
            }
        }
        {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("paged decode without a pool");
            e.buf(if l.swa { &p.swa.buf } else { &p.full.buf }, 0, 3);
            e.buf(&p.tables[0], 0, 8);
            e.buf(&p.tables[1], 0, 9);
        }
        self.attn_batch_group(e, d, &cont, false, base, n_pages, slot_i, pt_wrap, pt_base, pt_stride, use_kv4);
        self.attn_batch_group(e, d, &listed, true, base, n_pages, slot_i, pt_wrap, pt_base, pt_stride, use_kv4);
        e.unbind(8);
        e.unbind(9);

        // ---- output projection + post-conv (+ residual unless this layer starts a new block)
        let block_start = ip % BLOCK == 0;
        let mut live: Vec<usize> = blocks.clone(); live.push(cur); live.extend_from_slice(pinned);
        let mid = va.alloc(&live);
        let mut so = Self::seg(&l.wo, ar.attn_g, Arena::vec(mid));
        so.epi = 1; so.res_off = if block_start { -1 } else { Arena::vec(cur) as i32 };
        so.cs_off = cs_slot + (2 * NKV * HD * 3) as u32; so.convw_off = l.attn_post_conv;
        self.mv_batch(e, C_WO, &[so], MvArgs::default(), d, ntok, seq_map);
        self.eval_qualia_res_probe(e, ip, slot, false, Arena::vec(mid), d.stride as u32, ntok);
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::PostAttn, Arena::vec(mid), d.stride as u32, ntok, 0);
        self.apply_qualia_lowrank(e, ip, slot, crate::qualia::BiasTarget::PostAttn, xin[0], Arena::vec(mid), d.stride as u32, ntok);
        if block_start { blocks.push(cur); }

        // ---- FFN input: depth mix (+ control) -> normalized
        let mut st = blocks.clone(); st.push(mid);
        let x_off = if let Some(lw) = ctl {
            let mut jf = self.mix_job(&st, l.ffn_res_query as i32, 1, &[ar.fin], &[]);
            jf.ncopy[0][0] = ar.cat[3] as i32;
            self.mix_batch(e, C_MIXF, &[jf], d, ntok);
            let job = CtrlJob { u_off: ar.fin, m_off: ar.msg[3], d_off: lw.down[3], out_off: ar.ctrlg[3], gain_off: lw.gain[3],
                                forget_off: lw.forget[3], res_out: ar.finc, ss_off: ar.ssp[3], norm_w: l.ffn_norm as i32, ctr: 11 };
            self.ctrl_dec_batch(e, ip, slot, &[job], d, ntok);
            ar.finc
        } else {
            let jf = self.mix_job(&st, l.ffn_res_query as i32, 1, &[ar.fin], &[l.ffn_norm as i32]);
            self.mix_batch(e, C_MIXF, &[jf], d, ntok);
            ar.fin
        };
        // ---- router with fused per-token top-k (split only when RouterLogit bias or RouteSoft gate active)
        let sel = ar.sel_log + ((self.done.get() - 1) * 16) as u32;
        let split_router = self.qualia_needs_split_router(ip, slot);
        let rpost = MvArgs { post: (!split_router) as u32, ctr: 12, bias_off: l.exp_bias, sel_off: sel, wscale: self.wscale, ..Default::default() };
        self.mv_batch(e, C_ROUTER, &[Self::seg_pb(l.router, NEXP as u32, E as u32, x_off, ar.rlog)], rpost, d, ntok, seq_map);
        if split_router {
            self.eval_qualia_route_soft(e, ip, slot, ar.rlog, d.stride as u32, ntok);
            self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::RouterLogit, ar.rlog, d.stride as u32, ntok, 0);
            self.run_topk_strided(e, ar.rlog, l.exp_bias, sel, d.stride as u32, ntok);
        }
        let mut live: Vec<usize> = blocks.clone(); live.push(mid); live.extend_from_slice(pinned);
        let out = va.alloc(&live);
        let dn_rw: u32 = if strict_parity() { 8 } else { 4 };
        let ma = MoeArgs {
            logits_off: ar.rlog, bias_off: l.exp_bias, sel_off: sel, x_off,
            norm_off: -1, ss_off: -1, ss_n: 0, eps: self.eps,
            gu_lo: l.gu.off as u32, gu_hi: (l.gu.off >> 32) as u32, gu_expert_bytes: l.gu.expert_bytes as u32, gu_row_bytes: l.gu.row_bytes,
            gu_type: l.gu.ty, act_off: ar.act, wscale: self.wscale, beta: self.situ_beta, lbeta: self.situ_lbeta,
            dn_lo: l.dn.off as u32, dn_hi: (l.dn.off >> 32) as u32, dn_expert_bytes: l.dn.expert_bytes as u32, dn_row_bytes: l.dn.row_bytes,
            dn_type: l.dn.ty, out_off: Arena::vec(out), res_off: Arena::vec(mid) as i32, cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32,
            convw_off: l.ffn_post_conv,
            pad: [dn_rw, strict_parity() as u32, 0],
        };
        let cpu_side = self.cpu_moe.borrow().as_ref()
            .map_or(crate::cpu_moe::MoeSide::None, |c| c.sides(l.gu.off, l.dn.off));
        if cpu_side == crate::cpu_moe::MoeSide::Both {
            self.moe_cpu_batch(d, ntok, x_off, sel, Arena::vec(out), l);
            let spans: Vec<super::verify::VerifySpan> = items.iter().enumerate()
                .map(|(b, &(seq, pos))| super::verify::VerifySpan { seq, pos0: pos, slice0: b, ntok: 1 })
                .collect();
            let ffn_cs_off = ((2 * NKV * HD + E) * 3) as u32;
            self.run_verify_postconv(e, C_DOWN, &spans, d, slot, Arena::vec(out), Arena::vec(out), l.ffn_post_conv, Arena::vec(mid) as i32, (2 * NKV * HD + E) as u32, ffn_cs_off, 0, false);
        } else {
        // ---- experts: one tile list of the step's (token, slot) assignments. For non-strict B>=2
        // decode, use the tiled int8-activation + expert-grouped verify kernels (k_moe_gu_verify_b,
        // k_moe_down_verify_b + k_verify_postconv_multi), which union expert weights across streams
        // on BOTH gate+up and down projections and use sdot4.
        static ALLOW_TILED_MOE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let tiled_moe = !strict_parity()
            && ntok >= 2
            && *ALLOW_TILED_MOE.get_or_init(|| std::env::var_os("INK_BATCH_TILED_MOE").map_or(true, |v| v != "0"));
        let bma = MoeBArgs { a: ma, ntok: ntok as u32, tstride: d.stride as u32, cs_stride: CS_SEQ as u32,
                             as_off: d.as_off, tiles_off: d.tiles_off, ntiles_off: d.ntiles_off, pad: seq_map as u32 };
        let ta = TileArgs { ntok: ntok as u32, tstride: d.stride as u32, sel_off: sel, as_off: d.as_off, tiles_off: d.tiles_off,
                            ntiles_off: d.ntiles_off, pad: [0; 2] };
        self.go(e, C_TOPK, "k_moe_tiles_dec_b", &ta, (1, 1, 1), 128);
        if tiled_moe && l.gu.ty == T_IQ4_XS {
            let qa = MvQuantBArgs {
                nslot: 1, ntok: ntok as u32, tstride: d.stride as u32,
                xq_off: d.xq_off, xd_off: d.xd_off, pad0: 0, pad1: 0, pad2: 0,
                in_off: [x_off, 0, 0, 0],
                k: [E as u32, 0, 0, 0],
            };
            self.go(e, C_GU, "k_mv_quant_b", &qa, (E / 32, ntok, 1), 32);
            let mut bma_gu = bma;
            bma_gu.a.norm_off = d.xq_off as i32;
            bma_gu.a.ss_off = d.xd_off as i32;
            let gu_k = if ntok > MVB_NT { "k_moe_gu_verify_b8" } else { "k_moe_gu_verify_b" };
            self.go(e, C_GU, gu_k, &bma_gu, (FF / 8, ntok * TOPK, 1), 128);
        } else {
            let gu_k = if ntok > MVB_NT { "k_moe_gu_b8" } else { "k_moe_gu_b" };
            self.go(e, C_GU, gu_k, &bma, (FF / 4, ntok * TOPK, 1), 128);
        }
        if tiled_moe && l.dn.ty == T_IQ4_NL {
            let mqa = MoeQuantActArgs {
                ntok: ntok as u32, tstride: d.stride as u32, act_off: ar.act,
                xq_off: d.xq_off, xd_off: d.xd_off, pad: [0; 3],
            };
            self.go(e, C_DOWN, "k_moe_quant_act_b", &mqa, (FF / 32, TOPK, ntok), 32);
            let mut bma_dn = bma;
            bma_dn.a.out_off = d.dn_part_off;
            bma_dn.a.norm_off = d.xq_off as i32;
            bma_dn.a.ss_off = d.xd_off as i32;
            let dn_k = if ntok > MVB_NT { "k_moe_down_verify_b8" } else { "k_moe_down_verify_b" };
            self.go(e, C_DOWN, dn_k, &bma_dn, (E / 16, ntok * TOPK, 1), 128);
            let spans: Vec<super::verify::VerifySpan> = items.iter().enumerate()
                .map(|(b, &(seq, pos))| super::verify::VerifySpan { seq, pos0: pos, slice0: b, ntok: 1 })
                .collect();
            let ffn_cs_off = ((2 * NKV * HD + E) * 3) as u32;
            self.run_verify_postconv(e, C_DOWN, &spans, d, slot, Arena::vec(out), Arena::vec(out), l.ffn_post_conv, Arena::vec(mid) as i32, (2 * NKV * HD + E) as u32, ffn_cs_off, d.dn_part_off, false);
        } else {
            for c0 in (0..ntok).step_by(MVB_NT) {
                let cn = (ntok - c0).min(MVB_NT);
                if c0 > 0 { e.buf(&d.buf, c0 * d.stride * 4, 2); }
                let bma_c = MoeBArgs {
                    ntok: cn as u32,
                    pad: (seq_map >> (c0 * 8)) as u32,
                    ..bma
                };
                self.go(e, C_DOWN, "k_moe_down_b", &bma_c, ((E as u32 / dn_rw / 4) as usize, cn, 1), 128);
            }
            if ntok > MVB_NT { e.buf(&d.buf, 0, 2); }
        }
        }
        self.eval_qualia_res_probe(e, ip, slot, true, Arena::vec(out), d.stride as u32, ntok);
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::PostFfn, Arena::vec(out), d.stride as u32, ntok, 0);
        self.apply_qualia_lowrank(e, ip, slot, crate::qualia::BiasTarget::PostFfn, x_off, Arena::vec(out), d.stride as u32, ntok);
        self.last_out.set(out);
        self.last_mid.set(mid);
        out
    }

    // ======================================================================== lossless speculative verification (batched-decode GEMVs)

    /// Patch one weight row (targets 0..=11 in `self.w`/`self.whost`, targets 12..=15 in `self.pb`).
    fn patch_qualia_row<F>(&self, layer: u8, target: crate::qualia::TernaryTarget, expert: u16, index: u16, patch: F)
    where
        F: FnOnce(&mut [u8], u32) -> Result<(), String>,
    {
        use crate::qualia::TernaryTarget;
        assert!((layer as usize) < N_PHYS, ".qualia layer {layer} >= {N_PHYS}");
        let l = &self.layers[layer as usize];
        match target {
            TernaryTarget::CtrlDown | TernaryTarget::CtrlGain | TernaryTarget::CtrlForget | TernaryTarget::MsgQuery => {
                assert!(
                    (LOOP_START..LOOP_END).contains(&(layer as usize)),
                    ".qualia {:?} requires loop layer {LOOP_START}..{LOOP_END}, got L{layer}",
                    target
                );
                let lw = &self.loops[layer as usize - LOOP_START];
                let ctrl = expert as usize;
                assert!(ctrl < 4, ".qualia {:?} ctrl index {ctrl} >= 4", target);
                let (base_off, nrows, rb, ty) = match target {
                    TernaryTarget::CtrlDown => (lw.down[ctrl] as usize, 64usize, 2 * E * 2, T_F16),
                    TernaryTarget::CtrlGain => (lw.gain[ctrl] as usize, E, 64 * 2, T_F16),
                    TernaryTarget::CtrlForget => (lw.forget[ctrl] as usize, E, 64 * 2, T_F16),
                    TernaryTarget::MsgQuery => (lw.msg_query as usize, 4usize, E * 4, 0u32),
                    _ => unreachable!(),
                };
                let row_idx = index as usize;
                assert!(row_idx < nrows, ".qualia {:?} row {row_idx} >= {nrows}", target);
                let byte_off = base_off + row_idx * rb;
                let mut row = self.pb.read_range::<u8>(byte_off, rb);
                patch(&mut row, ty).unwrap_or_else(|e| panic!(".qualia patch L{layer} {target:?}: {e}"));
                self.pb.write_range(byte_off, &row);
            }
            _ => {
                let (qw, is_expert, row_idx): (&QW, bool, usize) = match target {
                    TernaryTarget::MoeUp => (&l.gu, true, FF + index as usize),
                    TernaryTarget::MoeGate => (&l.gu, true, index as usize),
                    TernaryTarget::MoeDown => (&l.dn, true, index as usize),
                    TernaryTarget::AttnQ => (&l.wq, false, index as usize),
                    TernaryTarget::AttnO => (&l.wo, false, index as usize),
                    TernaryTarget::AttnGate => (&l.wgate, false, index as usize),
                    TernaryTarget::AttnK => (&l.wk, false, index as usize),
                    TernaryTarget::AttnV => (&l.wv, false, index as usize),
                    TernaryTarget::AttnSink => (&l.wsink, false, index as usize),
                    TernaryTarget::AttnRel => (&l.wrel, false, index as usize),
                    TernaryTarget::KConvProj => (l.kconvp.as_ref().unwrap_or_else(|| panic!("L{layer} has no kconvp")), false, index as usize),
                    TernaryTarget::VConvProj => (l.vconvp.as_ref().unwrap_or_else(|| panic!("L{layer} has no vconvp")), false, index as usize),
                    _ => unreachable!(),
                };
                assert!(row_idx < qw.rows as usize, ".qualia row {row_idx} >= {} for {target:?}", qw.rows);
                let dev_base = self.w.dev_ptr() as u64;
                let dev_end = dev_base + self.w.length() as u64;
                let host_base = self.whost.dev_ptr() as u64;
                let (buf, base_off) = if is_expert {
                    assert!((expert as usize) < NEXP, ".qualia expert {expert} >= {NEXP}");
                    let exp_off = (expert as usize) * (qw.expert_bytes as usize);
                    if qw.off >= dev_base && qw.off < dev_end {
                        (&self.w, (qw.off - dev_base) as usize + exp_off)
                    } else {
                        (&self.whost, (qw.off - host_base) as usize + exp_off)
                    }
                } else {
                    (&self.w, qw.off as usize)
                };
                let rb = qw.row_bytes as usize;
                let byte_off = base_off + row_idx * rb;
                let mut row = buf.read_range::<u8>(byte_off, rb);
                patch(&mut row, qw.ty).unwrap_or_else(|e| panic!(".qualia patch L{layer} {target:?}: {e}"));
                buf.write_range(byte_off, &row);
            }
        }
    }

    /// Apply one `PbEdit` directly onto `self.pb` (keeping transposed SoA conv twins in sync).
    fn apply_pb_edit(&self, p: crate::qualia::PbEdit) {
        use crate::qualia::{PbKind, PbOp};
        let max_elems = p.kind.elem_count(p.layer);
        assert!(
            max_elems > 0 && (p.idx as usize) < max_elems,
            ".qualia PB {:?} layer={} idx={} out of bounds (valid len={max_elems})",
            p.kind, p.layer, p.idx
        );
        let pb_len = self.pb.length();
        let patch_f32 = |byte_off: usize| {
            assert!(byte_off + 4 <= pb_len, ".qualia PB f32 offset {byte_off} out of bounds ({pb_len})");
            let mut v = self.pb.read_range::<f32>(byte_off, 1)[0];
            v = match p.op { PbOp::Add => v + p.value, PbOp::Scale => v * p.value };
            self.pb.write_range(byte_off, &v.to_le_bytes());
        };
        let patch_f16 = |byte_off: usize| {
            assert!(byte_off + 2 <= pb_len, ".qualia PB f16 offset {byte_off} out of bounds ({pb_len})");
            let raw = self.pb.read_range::<u8>(byte_off, 2);
            let mut v = crate::kvrec::f16_to_f32(u16::from_le_bytes([raw[0], raw[1]]));
            v = match p.op { PbOp::Add => v + p.value, PbOp::Scale => v * p.value };
            self.pb.write_range(byte_off, &crate::kvrec::f32_to_f16_bits(v).to_le_bytes());
        };
        let idx = p.idx as usize;
        if p.kind == PbKind::OutputResQuery {
            patch_f32(self.output_res_query as usize + idx * 4);
            return;
        }
        assert!((p.layer as usize) < N_PHYS, ".qualia PB layer {} >= {N_PHYS}", p.layer);
        let l = &self.layers[p.layer as usize];
        match p.kind {
            PbKind::ExpBias => patch_f32(l.exp_bias as usize + idx * 4),
            PbKind::AttnNorm => { assert!(l.attn_norm >= 0); patch_f32(l.attn_norm as usize + idx * 4); }
            PbKind::QInpNorm => { assert!(l.q_inp_norm >= 0); patch_f32(l.q_inp_norm as usize + idx * 4); }
            PbKind::KInpNorm => { assert!(l.k_inp_norm >= 0); patch_f32(l.k_inp_norm as usize + idx * 4); }
            PbKind::VInpNorm => { assert!(l.v_inp_norm >= 0); patch_f32(l.v_inp_norm as usize + idx * 4); }
            PbKind::FfnNorm => patch_f32(l.ffn_norm as usize + idx * 4),
            PbKind::AttnResQuery => { assert!(l.attn_res_query >= 0); patch_f32(l.attn_res_query as usize + idx * 4); }
            PbKind::FfnResQuery => patch_f32(l.ffn_res_query as usize + idx * 4),
            PbKind::OutputResQuery => unreachable!(),
            PbKind::QClip => patch_f32(l.q_clip as usize + idx * 4),
            PbKind::RelClip => patch_f32(l.rel_clip as usize + idx * 4),
            PbKind::RelBiasTable => patch_f32(l.rel_bias as usize + idx * 4),
            PbKind::KConv => {
                patch_f32(l.k_conv as usize + idx * 4);
                let dim = NKV * HD;
                patch_f32(l.k_conv_t as usize + ((idx % 4) * dim + (idx / 4)) * 4);
            }
            PbKind::VConv => {
                patch_f32(l.v_conv as usize + idx * 4);
                let dim = NKV * HD;
                patch_f32(l.v_conv_t as usize + ((idx % 4) * dim + (idx / 4)) * 4);
            }
            PbKind::AttnPostConv => {
                patch_f32(l.attn_post_conv as usize + idx * 4);
                patch_f32(l.attn_post_conv_t as usize + ((idx % 4) * E + (idx / 4)) * 4);
            }
            PbKind::FfnPostConv => {
                patch_f32(l.ffn_post_conv as usize + idx * 4);
                patch_f32(l.ffn_post_conv_t as usize + ((idx % 4) * E + (idx / 4)) * 4);
            }
            PbKind::CtrlDown | PbKind::CtrlGain | PbKind::CtrlForget | PbKind::MsgQuery => {
                assert!((LOOP_START..LOOP_END).contains(&(p.layer as usize)), ".qualia PB {:?} requires loop layer", p.kind);
                let lw = &self.loops[p.layer as usize - LOOP_START];
                match p.kind {
                    PbKind::CtrlDown => {
                        let per = 64 * 2 * E;
                        patch_f16(lw.down[idx / per] as usize + (idx % per) * 2);
                    }
                    PbKind::CtrlGain => {
                        let per = E * 64;
                        patch_f16(lw.gain[idx / per] as usize + (idx % per) * 2);
                    }
                    PbKind::CtrlForget => {
                        let per = E * 64;
                        patch_f16(lw.forget[idx / per] as usize + (idx % per) * 2);
                    }
                    PbKind::MsgQuery => patch_f32(lw.msg_query as usize + idx * 4),
                    _ => unreachable!(),
                }
            }
        }
    }

    /// Apply a `.qualia` (`QUALIA02`) cartridge in-place on resident weights/PB and build GPU steering tables.
    /// Non-destructive (never mutates the GGUF on disk); unloaded path has 0 overhead and fingerprint 0.
    pub fn apply_qualia(&self, path: &str) {
        use crate::qualia::{
            patch_quant_row, patch_quant_row_gain, QualiaBiases, QualiaFile, QualiaGates,
            QualiaLogits, QualiaLowRanks, TernaryOp,
        };
        let t0 = std::time::Instant::now();
        let qf = QualiaFile::load(path).unwrap_or_else(|e| panic!("load .qualia {path}: {e}"));

        let mut n_flip = 0usize;
        let mut n_zero = 0usize;
        for &ed in &qf.ternary {
            if ed.op == TernaryOp::Keep { continue; }
            self.patch_qualia_row(ed.layer, ed.target, ed.expert, ed.index, |row, ty| {
                patch_quant_row(row, ty, ed.op)
            });
            match ed.op {
                TernaryOp::Flip => n_flip += 1,
                TernaryOp::Zero => n_zero += 1,
                TernaryOp::Keep => {}
            }
        }
        let mut n_gain = 0usize;
        for &g in &qf.gains {
            if g.scale_f16 == 0x3C00 { continue; }
            self.patch_qualia_row(g.layer, g.target, g.expert, g.index, |row, ty| {
                patch_quant_row_gain(row, ty, g.scale_f16)
            });
            n_gain += 1;
        }
        for &p in &qf.pbs {
            self.apply_pb_edit(p);
        }

        let raw_bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read .qualia {path}: {e}"));
        let mut qh = self.qualia_fp.get();
        if qh == 0 { qh = 0xcbf2_9ce4_8422_2325u64; }
        for &b in &raw_bytes {
            qh ^= b as u64;
            qh = qh.wrapping_mul(0x0000_0100_0000_01b3);
        }
        if qh == 0 { qh = 1; }
        self.qualia_fp.set(qh);

        let gate_base = self.qualia_gates_src.borrow().len() as u16;
        self.qualia_ternary.borrow_mut().extend(qf.ternary.iter().copied());
        self.qualia_gains.borrow_mut().extend(qf.gains.iter().copied());
        self.qualia_gates_src.borrow_mut().extend(qf.gates.iter().cloned());
        self.qualia_ctrlscales.borrow_mut().extend(qf.ctrlscales.iter().copied());
        for lg in &qf.logits {
            assert!(
                (lg.tok as usize) < self.n_vocab,
                ".qualia LogitBias tok={} out of vocab range ({})",
                lg.tok, self.n_vocab
            );
        }
        self.qualia_logits_src.borrow_mut().extend(qf.logits.iter().copied());
        for bi in &qf.biases {
            let mut b = bi.clone();
            if b.gate_id != crate::qualia::NO_GATE { b.gate_id += gate_base; }
            self.qualia_bias_edits.borrow_mut().push(b);
        }
        for lr in &qf.lowranks {
            let mut l = lr.clone();
            if l.gate_id != crate::qualia::NO_GATE { l.gate_id += gate_base; }
            self.qualia_lowranks_src.borrow_mut().push(l);
        }

        *self.qualia_biases.borrow_mut() = QualiaBiases::build(&self.gpu, &self.qualia_bias_edits.borrow(), E);
        *self.qualia_gates.borrow_mut() = QualiaGates::build(&self.gpu, &self.qualia_gates_src.borrow());
        *self.qualia_lowranks.borrow_mut() = QualiaLowRanks::build(&self.gpu, &self.qualia_lowranks_src.borrow());
        *self.qualia_logits.borrow_mut() = QualiaLogits::build(&self.gpu, &self.qualia_logits_src.borrow());
        self.gpu.sync();
        let name = std::path::Path::new(path).file_name().and_then(|s| s.to_str()).unwrap_or(path);
        eprintln!(
            "[qualia] loaded {name} (v2): {} ternary ({n_flip} flip, {n_zero} zero), {n_gain} gain, {} bias, {} pb, {} gate, {} ctrlscale, {} lowrank, {} logit in {:.1}ms{}",
            n_flip + n_zero,
            qf.biases.len(), qf.pbs.len(), qf.gates.len(), qf.ctrlscales.len(), qf.lowranks.len(), qf.logits.len(),
            t0.elapsed().as_secs_f64() * 1e3,
            if qf.meta.is_empty() { String::new() } else { format!(" | {}", qf.meta) },
        );
    }

    pub(crate) fn qualia_edits_for_cpu(&self) -> crate::qualia::QualiaFile {
        crate::qualia::QualiaFile {
            ternary: self.qualia_ternary.borrow().clone(),
            gains: self.qualia_gains.borrow().clone(),
            biases: self.qualia_bias_edits.borrow().clone(),
            pbs: Vec::new(), // PB edits are already resident in `self.pb` copied by `CpuModel::from_engine`
            gates: self.qualia_gates_src.borrow().clone(),
            ctrlscales: self.qualia_ctrlscales.borrow().clone(),
            lowranks: self.qualia_lowranks_src.borrow().clone(),
            logits: self.qualia_logits_src.borrow().clone(),
            meta: String::new(),
        }
    }

    /// Synchronize stream `seq`'s `<|content_thinking|>` state across `0..n_toks` (used after
    /// attaching a cached prefix whose tokens `0..n_toks` were just populated into `self.toks`).
    pub fn sync_qualia_think_on(&self, seq: usize, n_toks: usize) {
        let in_think = if n_toks == 0 { false } else { self.sync_think_state(seq, n_toks - 1) };
        unsafe { *(self.qualia_think_state.contents().as_ptr() as *mut u32).add(seq) = in_think as u32; }
    }

    #[inline]
    pub(super) fn advance_think_tok(&self, cur: bool, tok: u32) -> bool {
        if self.tok_think_open == Some(tok) {
            true
        } else if self.tok_think_close.contains(&tok) {
            false
        } else {
            cur
        }
    }

    /// `<|content_thinking|>` state after each token of `toks`, starting from `start`.
    /// This is the exact state `BIAS_FLAG_THINK_ONLY` gates on (`advance_think_tok`), exposed so a
    /// probe capture can label its own rows instead of re-deriving the marker table.
    pub fn think_labels(&self, toks: &[u32], start: bool) -> Vec<bool> {
        let mut cur = start;
        toks.iter().map(|&t| { cur = self.advance_think_tok(cur, t); cur }).collect()
    }

    #[inline]
    pub(super) fn has_think_only_qualia(&self) -> bool {
        self.qualia_biases.borrow().as_ref().is_some_and(|b| b.has_think_only)
    }

    /// Advance stream `seq`'s `<|content_thinking|>` cursor up through token index `pos` (inclusive)
    /// and return whether `pos` is inside `<|content_thinking|>`.
    pub(super) fn sync_think_state(&self, seq: usize, pos: usize) -> bool {
        let mut st = self.stream_think.borrow_mut();
        let (mut next_p, mut in_think) = st[seq];
        if pos < next_p {
            next_p = 0;
            in_think = false;
        }
        let base = self.tok_base(seq);
        let ptr = self.toks.contents().as_ptr() as *const i32;
        while next_p <= pos {
            let tok = unsafe { *ptr.add(base + next_p) } as u32;
            in_think = self.advance_think_tok(in_think, tok);
            next_p += 1;
        }
        st[seq] = (next_p, in_think);
        in_think
    }

    pub(super) fn set_think_bits_from_vec(&self, bits: &[bool]) {
        let n = bits.len();
        let n_true = bits.iter().filter(|&&b| b).count();
        if n_true == 0 {
            self.qualia_think_mode.set(0);
            self.qualia_think_mask.set(0);
        } else if n_true == n {
            self.qualia_think_mode.set(1);
            self.qualia_think_mask.set(u64::MAX);
        } else if n <= 64 {
            let mut m = 0u64;
            for (i, &b) in bits.iter().enumerate() {
                if b { m |= 1u64 << i; }
            }
            self.qualia_think_mode.set(2);
            self.qualia_think_mask.set(m);
        } else {
            let n_words = n.div_ceil(32);
            let need_bytes = (n_words * 4).max(1024);
            {
                let mut buf = self.qualia_think_bits.borrow_mut();
                if buf.length() < need_bytes {
                    *buf = self.gpu.buffer_host(need_bytes);
                }
                let p = buf.contents().as_ptr() as *mut u32;
                unsafe { std::ptr::write_bytes(p, 0, n_words); }
                for (i, &b) in bits.iter().enumerate() {
                    if b {
                        unsafe { *p.add(i >> 5) |= 1u32 << (i & 31); }
                    }
                }
            }
            self.qualia_think_mode.set(3);
            self.qualia_think_mask.set(0);
        }
    }

    /// GPU-stream-ordered `<|content_thinking|>` update for pipelined single/batched decode.
    /// Safe under 2-step greedy/sampled pipelining because `k_think_upd` reads `TOKS` on the GPU
    /// stream after any preceding `k_argmax2` / `k_sample` write completes in stream order.
    pub(super) fn encode_qualia_think_gpu(&self, e: &Enc, items: &[(usize, usize)]) {
        if !self.has_think_only_qualia() {
            self.qualia_think_mode.set(0);
            return;
        }
        let Some(tok_open) = self.tok_think_open else {
            self.qualia_think_mode.set(0);
            return;
        };
        assert!(items.len() <= 16, "k_think_upd supports up to 16 streams");
        let mut a = ThinkUpdArgs {
            ntok: items.len() as u32,
            tok_open,
            n_close: self.tok_think_close.len().min(12) as u32,
            pad: 0,
            tok_idx: [0; 16],
            seq_id: [0; 16],
            close_toks: [0; 12],
        };
        for (b, &(seq, pos)) in items.iter().enumerate() {
            a.tok_idx[b] = (self.tok_base(seq) + pos) as u32;
            a.seq_id[b] = seq as u32;
            // Invalidate host cursor since GPU will advance `qualia_think_state[seq]` asynchronously.
            self.stream_think.borrow_mut()[seq] = (0, false);
        }
        for (c, &ct) in self.tok_think_close.iter().take(12).enumerate() {
            a.close_toks[c] = ct;
        }
        e.buf(&self.qualia_think_state, 0, 8);
        {
            let tb = self.qualia_think_bits.borrow();
            e.buf(&tb, 0, 9);
        }
        self.go(e, C_LOOPCD, "k_think_upd", &a, (1, 1, 1), 32);
        e.unbind(9);
        e.unbind(8);
        self.qualia_think_mode.set(3);
        self.qualia_think_mask.set(0);
    }

    pub(super) fn prepare_qualia_think_span(&self, seq: usize, p0: usize, n: usize) {
        if !self.has_think_only_qualia() {
            self.qualia_think_mode.set(0);
            return;
        }
        let mut cur = if p0 == 0 { false } else { self.sync_think_state(seq, p0 - 1) };
        let base = self.tok_base(seq);
        let ptr = self.toks.contents().as_ptr() as *const i32;
        let mut bits = Vec::with_capacity(n);
        for i in 0..n {
            let tok = unsafe { *ptr.add(base + p0 + i) } as u32;
            cur = self.advance_think_tok(cur, tok);
            bits.push(cur);
        }
        self.stream_think.borrow_mut()[seq] = (p0 + n, cur);
        unsafe { *(self.qualia_think_state.contents().as_ptr() as *mut u32).add(seq) = cur as u32; }
        self.set_think_bits_from_vec(&bits);
    }

    pub(super) fn prepare_qualia_think_packed(&self, segs: &[PackedSeg]) {
        if !self.has_think_only_qualia() {
            self.qualia_think_mode.set(0);
            return;
        }
        let total: usize = segs.iter().map(|s| s.len).sum();
        let mut bits = Vec::with_capacity(total);
        let ptr = self.toks.contents().as_ptr() as *const i32;
        for s in segs {
            let mut cur = if s.p0 == 0 { false } else { self.sync_think_state(s.seq, s.p0 - 1) };
            let base = self.tok_base(s.seq);
            for i in 0..s.len {
                let tok = unsafe { *ptr.add(base + s.p0 + i) } as u32;
                cur = self.advance_think_tok(cur, tok);
                bits.push(cur);
            }
            self.stream_think.borrow_mut()[s.seq] = (s.p0 + s.len, cur);
            unsafe { *(self.qualia_think_state.contents().as_ptr() as *mut u32).add(s.seq) = cur as u32; }
        }
        self.set_think_bits_from_vec(&bits);
    }

    /// True when router matvec must run with `post=0` so `RouterLogit` bias, `RouteSoft` gate,
    /// `probe`, or `routes --scores` can inspect/edit `rlog` before top-k selection.
    #[inline]
    pub(super) fn qualia_needs_split_router(&self, ip: usize, slot: usize) -> bool {
        let exec = crate::qualia::exec_of(ip, crate::qualia::slot_to_pass(slot));
        let has_rb = self.qualia_biases.borrow().as_ref().is_some_and(|b| b.has_router_at(exec));
        let has_rs = self.qualia_gates.borrow().as_ref().is_some_and(|g| g.has_route_soft_at(exec));
        let has_rl = self.route_logits_buf.borrow().is_some();
        let has_pr = self.probe.borrow().as_ref().is_some_and(|p| p.wants("rlog", exec));
        has_rb || has_rs || has_rl || has_pr
    }

    #[inline]
    pub(super) fn run_topk_strided(&self, e: &Enc, logits_off: u32, bias_off: u32, sel_off: u32, tstride: u32, ntok: usize) {
        let a = TopkStridedArgs { logits_off, bias_off, sel_off, tstride, ntok: ntok as u32, wscale: self.wscale, pad: [0; 2] };
        self.go(e, C_TOPK, "k_topk_strided", &a, (ntok, 1, 1), 32);
    }

    #[inline]
    pub(super) fn eval_qualia_route_soft(&self, e: &Enc, ip: usize, slot: usize, rlog_off: u32, tstride: u32, ntok: usize) {
        let qg = self.qualia_gates.borrow();
        let Some(ref g) = *qg else { return; };
        let exec = crate::qualia::exec_of(ip, crate::qualia::slot_to_pass(slot));
        if !g.has_route_soft_at(exec) { return; }
        let cap = g.ensure_cap(&self.gpu, ntok);
        e.buf(&g.param_buf, 0, 8);
        {
            let vb = g.vals_buf.borrow();
            e.buf(&vb, 0, 9);
        }
        for ent in &g.entries {
            if ent.kind == crate::qualia::GateKind::RouteSoft && ent.exec as usize == exec {
                let a = RouteSoftArgs {
                    rlog_off,
                    param_off: ent.param_off,
                    gate_off: (ent.id as usize * cap) as u32,
                    tstride,
                    ntok: ntok as u32,
                    n_exp: ent.n,
                    pad: [0; 2],
                };
                self.go(e, C_LOOPCD, "k_route_soft_mask", &a, (ntok, 1, 1), 32);
            }
        }
        e.unbind(9);
        e.unbind(8);
    }

    #[inline]
    pub(super) fn eval_qualia_ctrl_probe(&self, e: &Enc, ip: usize, slot: usize, ctrl_idx: usize, g_off: u32, tstride: u32, ntok: usize) {
        let qg = self.qualia_gates.borrow();
        let Some(ref g) = *qg else { return; };
        let exec = crate::qualia::exec_of(ip, crate::qualia::slot_to_pass(slot));
        if !g.has_ctrl_probe_at(exec) { return; }
        let cap = g.ensure_cap(&self.gpu, ntok);
        let mut bound = false;
        for ent in &g.entries {
            if ent.kind == crate::qualia::GateKind::CtrlProbe && ent.exec as usize == exec && (ent.flags & 3) as usize == ctrl_idx {
                if !bound {
                    e.buf(&g.param_buf, 0, 8);
                    let vb = g.vals_buf.borrow();
                    e.buf(&vb, 0, 9);
                    bound = true;
                }
                let a = ProbeGateArgs {
                    in_off: g_off,
                    param_off: ent.param_off,
                    gate_off: (ent.id as usize * cap) as u32,
                    tstride,
                    ntok: ntok as u32,
                    dim: ent.n,
                    theta: ent.theta,
                    gamma: ent.gamma,
                };
                self.go(e, C_LOOPCD, "k_probe_gate_f32", &a, (ntok, 1, 1), 256);
            }
        }
        if bound { e.unbind(9); e.unbind(8); }
    }

    #[inline]
    pub(super) fn eval_qualia_res_probe(&self, e: &Enc, ip: usize, slot: usize, is_ffn: bool, res_off: u32, tstride: u32, ntok: usize) {
        let qg = self.qualia_gates.borrow();
        let Some(ref g) = *qg else { return; };
        let exec = crate::qualia::exec_of(ip, crate::qualia::slot_to_pass(slot));
        if !g.has_res_probe_at(exec) { return; }
        let cap = g.ensure_cap(&self.gpu, ntok);
        let want_flag = is_ffn as u16;
        let mut bound = false;
        for ent in &g.entries {
            if ent.kind == crate::qualia::GateKind::ResProbe && ent.exec as usize == exec && (ent.flags & 1) == want_flag {
                if !bound {
                    e.buf(&g.param_buf, 0, 8);
                    let vb = g.vals_buf.borrow();
                    e.buf(&vb, 0, 9);
                    bound = true;
                }
                let a = ProbeGateArgs {
                    in_off: res_off,
                    param_off: ent.param_off,
                    gate_off: (ent.id as usize * cap) as u32,
                    tstride,
                    ntok: ntok as u32,
                    dim: ent.n,
                    theta: ent.theta,
                    gamma: ent.gamma,
                };
                self.go(e, C_LOOPCD, "k_probe_gate_f32", &a, (ntok, 1, 1), 256);
            }
        }
        if bound { e.unbind(9); e.unbind(8); }
    }

    #[inline]
    pub(super) fn apply_qualia_ctrl_scale(
        &self, e: &Enc, ip: usize, slot: usize, ctrl_idx: usize, msg_off: u32, cat_m_off: u32, tstride: u32, ntok: usize,
    ) {
        let cs = self.qualia_ctrlscales.borrow();
        if cs.is_empty() { return; }
        let pass = crate::qualia::slot_to_pass(slot);
        let pbit = 1u8 << pass.min(7);
        let mut kappa = 1.0f32;
        for c in cs.iter() {
            if c.layer as usize == ip && c.ctrl as usize == ctrl_idx && (c.pass_mask == 0xFF || (c.pass_mask & pbit) != 0) {
                kappa *= c.kappa;
            }
        }
        if kappa == 1.0 { return; }
        let a = ScaleF32Args { out_off: msg_off, tstride, ntok: ntok as u32, dim: E as u32, scale: kappa, pad: [0; 3] };
        self.go(e, C_LOOPCD, "k_scale_f32", &a, (E.div_ceil(256), ntok, 1), 256);
        if cat_m_off != msg_off {
            let b = ScaleF32Args { out_off: cat_m_off, ..a };
            self.go(e, C_LOOPCD, "k_scale_f32", &b, (E.div_ceil(256), ntok, 1), 256);
        }
    }

    #[inline]
    pub(super) fn apply_qualia_ctrl_bias(
        &self, e: &Enc, ip: usize, slot: usize, ctrl_idx: usize, out_off: u32, tstride: u32, ntok: usize, tok_off: usize,
    ) {
        let qb = self.qualia_biases.borrow();
        let Some(ref b) = *qb else { return; };
        let pass = crate::qualia::slot_to_pass(slot);
        let exec = crate::qualia::exec_of(ip, pass);
        if !b.has_ctrl_at(exec) { return; }
        self.apply_qualia_bias_inner(e, b, ip, pass, crate::qualia::BiasTarget::CtrlLatent, Some(ctrl_idx), out_off, tstride, ntok, tok_off);
    }

    #[inline]
    pub(super) fn apply_qualia_bias(
        &self,
        e: &Enc,
        ip: usize,
        slot: usize,
        target: crate::qualia::BiasTarget,
        out_off: u32,
        tstride: u32,
        ntok: usize,
        tok_off: usize,
    ) {
        let qb = self.qualia_biases.borrow();
        let Some(ref b) = *qb else { return; };
        let pass = crate::qualia::slot_to_pass(slot);
        self.apply_qualia_bias_inner(e, b, ip, pass, target, None, out_off, tstride, ntok, tok_off);
    }

    fn apply_qualia_bias_inner(
        &self,
        e: &Enc,
        b: &crate::qualia::QualiaBiases,
        ip: usize,
        pass: usize,
        target: crate::qualia::BiasTarget,
        ctrl_filter: Option<usize>,
        out_off: u32,
        tstride: u32,
        ntok: usize,
        tok_off: usize,
    ) {
        let in_cd = self.in_cd_tail.get();
        let tmode = self.qualia_think_mode.get();
        let tmask = self.qualia_think_mask.get();
        let mut bound8 = false;
        let mut bound9 = false;
        let mut bound10 = false;
        for ent in b.matching(ip, pass, target) {
            if in_cd && (ent.flags & crate::qualia::BIAS_FLAG_NO_CD_TAIL) != 0 {
                continue;
            }
            if let Some(c) = ctrl_filter {
                if ((ent.flags >> crate::qualia::BIAS_CTRL_SHIFT) & 3) as usize != c {
                    continue;
                }
            }
            let (mask_lo, mask_hi, kmode) = if (ent.flags & crate::qualia::BIAS_FLAG_THINK_ONLY) != 0 {
                match tmode {
                    0 => continue,
                    1 => (0u32, 0u32, 0u32),
                    2 => (tmask as u32, (tmask >> 32) as u32, 1u32),
                    _ => (0u32, 0u32, 2u32),
                }
            } else {
                (0u32, 0u32, 0u32)
            };
            if !bound8 {
                e.buf(&b.buf, 0, 8);
                bound8 = true;
            }
            if !bound9 {
                let tb = self.qualia_think_bits.borrow();
                e.buf(&tb, 0, 9);
                bound9 = true;
            }
            if ent.gate_id == crate::qualia::NO_GATE {
                let a = AddBiasArgs {
                    out_off,
                    bias_off: ent.float_off,
                    tstride,
                    ntok: ntok as u32,
                    dim: ent.dim,
                    mask_lo,
                    mask_hi,
                    mode_off: kmode | ((tok_off as u32) << 2),
                };
                self.go(e, C_LOOPCD, "k_add_bias_f32", &a, ((ent.dim as usize).div_ceil(256), ntok, 1), 256);
            } else {
                let qg = self.qualia_gates.borrow();
                let g = qg.as_ref().expect("bias references gate without QualiaGates");
                let cap = g.ensure_cap(&self.gpu, ntok);
                if !bound10 {
                    let vb = g.vals_buf.borrow();
                    e.buf(&vb, 0, 10);
                    bound10 = true;
                }
                let a = GatedBiasArgs {
                    out_off,
                    bias_off: ent.float_off,
                    gate_off: (ent.gate_id as usize * cap) as u32,
                    tstride,
                    ntok: ntok as u32,
                    dim: ent.dim,
                    mask_lo,
                    mask_hi,
                    mode_off: kmode | ((tok_off as u32) << 2),
                    pad: 0,
                };
                self.go(e, C_LOOPCD, "k_gated_bias_f32", &a, ((ent.dim as usize).div_ceil(256), ntok, 1), 256);
            }
        }
        if bound10 { e.unbind(10); }
        if bound9 { e.unbind(9); }
        if bound8 { e.unbind(8); }
    }

    #[inline]
    pub(super) fn apply_qualia_lowrank(
        &self, e: &Enc, ip: usize, slot: usize, target: crate::qualia::BiasTarget,
        x_off: u32, out_off: u32, tstride: u32, ntok: usize,
    ) {
        let ql = self.qualia_lowranks.borrow();
        let Some(ref lr) = *ql else { return; };
        let pass = crate::qualia::slot_to_pass(slot);
        let mut bound8 = false;
        let mut bound9 = false;
        for ent in lr.matching(ip, pass, target) {
            if !bound8 {
                e.buf(&lr.buf, 0, 8);
                bound8 = true;
            }
            let (has_gate, gate_off) = if ent.gate_id != crate::qualia::NO_GATE {
                let qg = self.qualia_gates.borrow();
                let g = qg.as_ref().expect("lowrank references gate without QualiaGates");
                let cap = g.ensure_cap(&self.gpu, ntok);
                let vb = g.vals_buf.borrow();
                e.buf(&vb, 0, 9);
                bound9 = true;
                (1u32, (ent.gate_id as usize * cap) as u32)
            } else {
                // Always bind slot 9 so hipModuleLaunchKernel passes all 10 declared args.
                e.buf(&lr.buf, 0, 9);
                bound9 = true;
                (0u32, 0u32)
            };
            let a = LowRankArgs {
                x_off,
                a_off: ent.a_off,
                b_off: ent.b_off,
                out_off,
                tstride,
                ntok: ntok as u32,
                dim: E as u32,
                r: ent.r as u32,
                gate_off,
                has_gate,
                pad: [0; 2],
            };
            self.go(e, C_LOOPCD, "k_lowrank_add_f32", &a, (ntok, 1, 1), 256);
        }
        if bound9 { e.unbind(9); }
        if bound8 { e.unbind(8); }
    }

    #[inline]
    pub(super) fn apply_qualia_logits(&self, e: &Enc, logits_off: u32, tstride: u32, ntok: usize) {
        let ql = self.qualia_logits.borrow();
        let Some(ref lg) = *ql else { return; };
        e.buf(&lg.buf, 0, 8);
        let a = LogitBiasArgs { logits_off, tstride, ntok: ntok as u32, n_pairs: lg.count };
        self.go(e, C_LOOPCD, "k_add_logit_bias_f32", &a, ((lg.count as usize).div_ceil(256), ntok, 1), 256);
        e.unbind(8);
    }

    /// Dev-only activation probe copy of `rows` rows of `dim` floats from the activation arena, packed
    /// into the staging buffer (`None` in production = 0 overhead). `row_stride` is the arena stride
    /// between rows: `E`/`NEXP`/... for a prefill chunk, 0 for a single-token decode step.
    #[inline]
    pub(super) fn record_probe_rows(&self, e: &Enc, tap: &str, exec: usize, src_off: u32, row_stride: u32,
                                    dim: usize, rows: usize) {
        let mut pb = self.probe.borrow_mut();
        let Some(ref mut p) = *pb else { return; };
        if !p.wants(tap, exec) { return; }
        let dst = p.cursor;
        assert!(dst + rows * dim <= p.stage_floats(),
                "probe stage overflow: {tap} needs {} > {} floats (raise INK_PROBE_STAGE_MB or lower the chunk)",
                dst + rows * dim, p.stage_floats());
        p.cursor += rows * dim;
        p.step_records.push((tap.to_string(), exec, dst, dim, rows));
        if std::env::var_os("INK_PROBE_DEBUG").is_some() {
            eprintln!("[probe] record {tap} exec {exec} off {dst} dim {dim} rows {rows} cursor {}", p.cursor);
        }
        let act = self.act.borrow();
        e.buf(&p.stage, 0, 2);
        e.buf(&act, 0, 8);
        let a = CopyRowsF32Args { src_off, src_stride: row_stride, dst_off: dst as u32, dim: dim as u32,
                                  rows: rows as u32, pad: 0 };
        self.go(e, C_LOOPCD, "k_copy_rows_f32", &a, (dim.div_ceil(256), rows, 1), 256);
        e.unbind(8);
        e.buf(&act, 0, 2); // restore slot 2 to `self.act`!
    }

    /// Dev-only activation probe copy during single-stream decode (`None` in production = 0 overhead).
    #[inline]
    pub(super) fn record_probe_tap(&self, e: &Enc, tap: &str, exec: usize, src_off: u32, dim: usize) {
        self.record_probe_rows(e, tap, exec, src_off, 0, dim, 1);
    }

    /// Enable dev-only 48-exec router logit capture for `routes --scores`.
    pub fn enable_route_logits(&self) {
        if self.route_logits_buf.borrow().is_none() {
            *self.route_logits_buf.borrow_mut() = Some(self.gpu.buffer(crate::qualia::N_EXEC * NEXP * 4));
        }
    }

    #[inline]
    pub(super) fn record_route_logits(&self, e: &Enc, exec: usize, rlog_off: u32) {
        let rb = self.route_logits_buf.borrow();
        let Some(ref dst) = *rb else { return; };
        let act = self.act.borrow();
        self.copy_f32(e, &act, rlog_off, dst, (exec * NEXP) as u32, NEXP as u32);
        e.buf(&act, 0, 2); // restore slot 2 to `self.act`!
    }

    /// Read captured router logits `[48][128]` f32 after a single-stream decode step (`enable_route_logits`).
    pub fn route_logits(&self) -> Vec<[f32; NEXP]> {
        let rb = self.route_logits_buf.borrow();
        let dst = rb.as_ref().expect("route_logits called before enable_route_logits");
        let raw = dst.read_range::<f32>(0, crate::qualia::N_EXEC * NEXP);
        raw.chunks_exact(NEXP).map(|c| {
            let mut arr = [0.0f32; NEXP];
            arr.copy_from_slice(c);
            arr
        }).collect()
    }

    /// Read the per-layer expert bias `[128]` f32 for physical layer `ip` from `self.pb`.
    pub fn layer_exp_bias(&self, ip: usize) -> [f32; NEXP] {
        let raw = self.pb.read_range::<f32>(self.layers[ip].exp_bias as usize, NEXP);
        let mut arr = [0.0f32; NEXP];
        arr.copy_from_slice(&raw);
        arr
    }

    /// Attach an Inkling-2-Mini native DSpark block-8 drafter GGUF (`--dspark <path>`).
    pub fn attach_dspark(&self, path: &str, max_draft: usize) {
        let cap = self.chunk.max(crate::specdec::SPEC_MAX_VERIFY);
        let ds = crate::dspark::DsparkEngine::load(path, &self.gpu, self.max_ctx, self.n_vocab, max_draft, self.streams);
        let taps = crate::dspark::DsparkTapBuf::new(&self.gpu, cap);
        *self.dspark.borrow_mut() = Some(ds);
        *self.dspark_taps.borrow_mut() = Some(taps);
    }

    #[inline]
    pub fn dspark_enabled(&self) -> bool {
        self.dspark.borrow().is_some()
    }

    pub fn dspark_reset(&self, seq: Option<usize>) {
        if let Some(ds) = self.dspark.borrow().as_ref() {
            ds.reset(seq);
        }
    }

    pub fn dspark_is_synced(&self, seq: usize, pos: usize) -> bool {
        self.dspark.borrow().as_ref().is_some_and(|ds| ds.is_synced(seq, pos))
    }

    pub fn dspark_max_draft(&self) -> usize {
        self.dspark.borrow().as_ref().map_or(0, |ds| ds.max_draft)
    }

    pub fn dspark_acc_ema(&self, seq: usize) -> f32 {
        self.dspark.borrow().as_ref().map_or(0.65, |ds| ds.acc_ema(seq))
    }

    pub fn dspark_note_plain_step(&self, seq: usize) {
        if let Some(ds) = self.dspark.borrow().as_ref() {
            ds.note_plain_step(seq);
        }
    }

    pub fn dspark_try_reattach(&self, seq: usize, prefix_keys: &[u32], exact: bool) -> bool {
        self.dspark.borrow().as_ref().is_some_and(|ds| ds.try_reattach(&self.gpu, seq, prefix_keys, exact))
    }

    /// Inject `n_tok` committed target tokens (`p0 .. p0 + n_tok`) from the most recent target
    /// prefill/verify/step pass into DSpark's 3-layer draft KV cache and update `f_rnn`.
    pub fn dspark_inject_taps(&self, seq: usize, p0: usize, n_tok: usize) {
        self.dspark_inject_taps_slice(seq, p0, 0, n_tok);
    }

    pub fn dspark_inject_taps_slice(&self, seq: usize, p0: usize, tap_row0: usize, n_tok: usize) {
        let base = (self.tok_base(seq) + p0) * 4;
        let keys: Vec<u32> = self.toks.read_range::<u32>(base, n_tok);
        self.dspark_inject_taps_slice_keys(seq, p0, tap_row0, n_tok, &keys);
    }

    pub fn dspark_inject_taps_keys(&self, seq: usize, p0: usize, n_tok: usize, keys: &[u32]) {
        self.dspark_inject_taps_slice_keys(seq, p0, 0, n_tok, keys);
    }

    pub fn dspark_inject_taps_slice_keys(&self, seq: usize, p0: usize, tap_row0: usize, n_tok: usize, keys: &[u32]) {
        let ds_b = self.dspark.borrow();
        let taps_b = self.dspark_taps.borrow();
        if let (Some(ds), Some(taps)) = (ds_b.as_ref(), taps_b.as_ref()) {
            ds.inject_taps_slice(&self.gpu, taps, tap_row0, seq, p0, n_tok, keys);
        }
    }

    /// Draft up to `n_draft` tokens starting at `pos0` from `anchor_tok`.
    pub fn dspark_draft_block(
        &self,
        seq: usize,
        pos0: usize,
        anchor_tok: u32,
        n_draft: usize,
        temp: f32,
        rng_seed: u64,
    ) -> (Vec<u32>, Option<Vec<crate::specdec::DraftDist>>) {
        let ds_b = self.dspark.borrow();
        let Some(ds) = ds_b.as_ref() else { return (Vec::new(), None) };
        ds.draft_block(self, seq, pos0, anchor_tok, n_draft, temp, rng_seed)
    }

    /// Batched multi-stream DSpark drafting (`sum(1 + k_i) <= 8` in ONE 3-layer + LM-head pass!).
    pub fn dspark_draft_block_multi(
        &self,
        reqs: &[(usize, usize, u32, usize, f32, u64)],
    ) -> Vec<(Vec<u32>, Option<Vec<crate::specdec::DraftDist>>)> {
        let ds_b = self.dspark.borrow();
        let Some(ds) = ds_b.as_ref() else {
            return (0..reqs.len()).map(|_| (Vec::new(), None)).collect();
        };
        ds.draft_block_multi(self, reqs)
    }

    /// Copy `ntok` target feature rows (`[ntok, E]` f32, strided by `src_stride` floats) into tap slot `tap_idx` (0..4).
    pub(super) fn dspark_copy_tap(&self, cb: &CmdBuf, src: &Buf, src_off: u32, src_stride: u32, ntok: usize, tap_idx: usize) {
        let taps_b = self.dspark_taps.borrow();
        let Some(taps) = taps_b.as_ref() else { return };
        if ntok == 0 || ntok > taps.cap { return; }
        let de = Enc::new(cb);
        de.pso(&self.gpu.pso("k_dspark_copy_taps"));
        de.buf(src, 0, 0);
        de.buf(&taps.buf, 0, 1);
        de.bytes(&crate::dspark::DsCopyTapsArgs {
            ntok: ntok as u32,
            src_off,
            src_stride,
            dst_off: taps.tap_off_floats(tap_idx),
        }, 2);
        de.dispatch((ntok, E.div_ceil(256), 1), 256);
    }

    pub(super) fn ensure_spec_scratch(&self) {
        if self.spec.borrow().is_some() { return; }
        let cs_pre = self.gpu.buffer(self.streams * N_SLOT * NCH * 3 * 4);
        let hist = self.gpu.buffer(N_SLOT * crate::specdec::SPEC_MAX_VERIFY * NCH * 4);
        *self.spec.borrow_mut() = Some(SpecScratch { cs_pre, hist, cs_l0: None });
    }

    pub(super) fn ensure_spec_loop_scratch(&self) {
        self.ensure_spec_scratch();
        let mut sp = self.spec.borrow_mut();
        let s = sp.as_mut().unwrap();
        if s.cs_l0.is_none() {
            // 18 slots (Prelude 0..6 + Loop 0 6..18) × NCH × 3 floats × SPEC_MAX_VERIFY snapshots
            let slots_l0 = LOOP_END; // 18
            s.cs_l0 = Some(self.gpu.buffer(crate::specdec::SPEC_MAX_VERIFY * slots_l0 * NCH * 3 * 4));
        }
    }

    pub(super) fn copy_f32(&self, e: &Enc, src: &Buf, src_off: u32, dst: &Buf, dst_off: u32, n: u32) {
        if n == 0 { return; }
        e.buf(dst, 0, 2);
        e.buf(src, 0, 8);
        self.go(e, C_LOOPCD, "k_copy_f32", &CopyF32Args { src_off, dst_off, n, pad: 0 }, ((n as usize).div_ceil(256), 1, 1), 256);
        e.unbind(8);
    }

    /// Snapshot (`dir = 0`) or restore (`dir = 1`) all 48 slots' 3-tap conv state of `seq` into `spec.cs_pre`.
    pub fn cs_snapshot_all(&self, seq: usize) {
        self.ensure_spec_scratch();
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        let n = (N_SLOT * NCH * 3) as u32;
        let off = self.cs_off(seq, 0);
        { let sp = self.spec.borrow(); e.buf(&sp.as_ref().unwrap().cs_pre, seq * N_SLOT * NCH * 3 * 4, 8); }
        self.go(&e, C_LOOPCD, "k_loopcd_cs", &CsBakArgs { off, n, dir: 0, pad: 0 }, ((n as usize).div_ceil(256), 1, 1), 256);
        e.unbind(8);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
    }

    pub fn cs_restore_all(&self, seq: usize) {
        let cb = self.gpu.cmd();
        let e = Enc::new(&cb);
        self.bind(&e);
        let n = (N_SLOT * NCH * 3) as u32;
        let off = self.cs_off(seq, 0);
        { let sp = self.spec.borrow(); e.buf(&sp.as_ref().unwrap().cs_pre, seq * N_SLOT * NCH * 3 * 4, 8); }
        self.go(&e, C_LOOPCD, "k_loopcd_cs", &CsBakArgs { off, n, dir: 1, pad: 0 }, ((n as usize).div_ceil(256), 1, 1), 256);
        e.unbind(8);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
    }

}
