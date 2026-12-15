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

    /// Allocate (or enlarge) the batched decode arena with default `logits_cap = ntok`.
    pub(super) fn batch_arena(&self, ntok: usize) {
        self.batch_arena_ex(ntok, ntok);
    }

    /// Allocate (or enlarge) the compact batched decode arena (`ntok` lean per-stream slices
    /// without per-token logits/logits2 bloat, plus `logits_cap` shared logits staging rows).
    /// Nothing may be in flight on the GPU.
    pub(super) fn batch_arena_ex(&self, ntok: usize, logits_cap: usize) {
        let logits_cap = logits_cap.max(1);
        let mut b = self.batched.borrow_mut();
        if b.as_ref().is_some_and(|d| d.ntok >= ntok && d.logits_cap >= logits_cap) { return; }
        let ntok = b.as_ref().map_or(ntok, |d| d.ntok.max(ntok));
        let logits_cap = b.as_ref().map_or(logits_cap, |d| d.logits_cap.max(logits_cap));
        let stride = self.ar.batch_stride as usize;
        let base = stride * ntok;
        let as_off = base as u32;
        let tiles_off = as_off + (ntok * TOPK) as u32;
        let ntiles_off = tiles_off + (NEXP * 3) as u32;
        // 3 slots of pre-quantized Q8_0 activations (up to 32 tokens for `k_mv_q8_b32`), also sized
        // for 1-slot `k_mv_quant_b` over all `ntok` slices (`k_moe_gu_verify_b8`) and
        // `k_moe_quant_act_b` over `ntok * TOPK` SiTU rows (`k_moe_down_verify_b8`).
        const XQ_MAX: usize = 4096;
        const Q8_SLOTS: usize = 3;
        let xq_tok_cap = ntok.min(32).max(MVB_MAX_NT);
        let xq_off = ((ntiles_off as usize + 4).div_ceil(64) * 64) as u32;
        let xq_floats = ((Q8_SLOTS * xq_tok_cap * XQ_MAX) / 4)
            .max((ntok * XQ_MAX) / 4)
            .max((ntok * TOPK * FF) / 4);
        let xd_off = xq_off + xq_floats as u32;
        let xd_floats = (Q8_SLOTS * xq_tok_cap * (XQ_MAX / 32))
            .max(ntok * (XQ_MAX / 32))
            .max(ntok * TOPK * (FF / 32));
        // Expert-grouped verify down-projection partials: [ntok.max(MVB_MAX_NT)][TOPK][E] floats
        let dn_part_off = ((xd_off as usize + xd_floats).div_ceil(64) * 64) as u32;
        let dn_part_floats = ntok.max(MVB_MAX_NT) * TOPK * E;
        // Compact logits region: `[logits_cap][logits_stride]` where each row holds
        // `[logits: vocab_pad | amax: 512 | fout_tmp: E | fout2_tmp: E]`.
        let logits_off = ((dn_part_off as usize + dn_part_floats).div_ceil(64) * 64) as u32;
        let vocab_pad = (self.ar.vocab_pad as usize).div_ceil(64) * 64;
        let amax_rel = vocab_pad as u32;
        let fout_tmp_rel = amax_rel + 512;
        let fout2_tmp_rel = fout_tmp_rel + E as u32;
        let logits_stride = (fout2_tmp_rel as usize + E).div_ceil(64) * 64;
        let total = logits_off as usize + logits_cap * logits_stride;
        let buf = self.gpu.buffer(total * 4);
        let seq_map_ring = self.gpu.buffer_host(256 * MAX_BATCH * 4);
        let attn_tok_ring = self.gpu.buffer_host(16384 * std::mem::size_of::<AttnTok>());
        *b = Some(BatchDec {
            buf, stride, ntok, as_off, tiles_off, ntiles_off, xq_off, xd_off, dn_part_off,
            logits_off, logits_stride, logits_cap, amax_rel, fout_tmp_rel, fout2_tmp_rel,
            seq_map_ring, seq_map_cur: Cell::new(0),
            attn_tok_ring, attn_tok_cur: Cell::new(0),
        });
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

    /// Pack up to 4 stream slot IDs into one u32 (`seq + 1` in byte `b`; 0 falls back to `b`).
    pub(super) fn pack_seq_map4(seqs: &[usize]) -> u32 {
        let mut map = 0u32;
        for (b, &seq) in seqs.iter().take(4).enumerate() {
            assert!(seq < 255, "seq_map supports seq < 255");
            map |= ((seq as u32) + 1) << (b * 8);
        }
        map
    }

    /// Pack up to 8 stream slot IDs into one u64 (`seq + 1` in byte `b`; 0 falls back to `b`).
    pub(super) fn pack_seq_map8(seqs: &[usize]) -> u64 {
        let mut map = 0u64;
        for (b, &seq) in seqs.iter().take(8).enumerate() {
            assert!(seq < 255, "seq_map supports seq < 255");
            map |= ((seq as u64) + 1) << (b * 8);
        }
        map
    }

    /// one batched decode step: `poss[s]` is stream `s`'s position (its input token is in `toks`)
    pub fn step_batch(&self, poss: &[usize], logits: bool, argmax: bool) -> CmdBuf {
        let items: Vec<(usize, usize)> = poss.iter().enumerate().map(|(s, &p)| (s, p)).collect();
        let greedy = vec![BatchSample::greedy(); poss.len()];
        self.step_batch_seqs(&items, logits, if argmax { Some(greedy.as_slice()) } else { None })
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
        if self.lazy_loop_cd_on(true) {
            return self.step_lazy_sampled_on(seq, pos, sample, stats);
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
        if self.lazy_loop_cd_on(logits) {
            return self.step_batch_lazy(items, sampling, false);
        }
        let cb = self.gpu.cmd();
        self.encode_step_batch_seqs(&cb, items, logits, sampling);
        cb.commit();
        cb
    }

    /// `step_batch_seqs` + `--logits-dump`: the per-stream summary of each step is reduced on the
    /// device in the same command buffer and read back by `logit_dump_batch` (no n_vocab D2H).
    pub fn step_batch_seqs_dumped(&self, items: &[(usize, usize)], sampling: &[BatchSample]) -> CmdBuf {
        if self.lazy_loop_cd_on(true) {
            return self.step_batch_lazy(items, Some(sampling), true);
        }
        let cb = self.gpu.cmd();
        self.encode_step_batch_seqs_dumped(&cb, items, sampling);
        cb.commit();
        cb
    }

    /// Two-CB Compacted Lazy Read-Only Soft-APC LoopCD over `items` (covers BOTH `BatchDec`
    /// `B = 1..15` and tiled-GEMM Gigadecode `B = 16..64`).
    /// - CB #1 runs the 48 real layers + 1× `lm_head` + `k_vhead_check_b` (+ immediate emission of
    ///   all `K_head <= 1` streams).
    /// - CB #2 compacts to ONLY the `M` streams with `K_head > 1` (~36% of streams!), runs the
    ///   6-layer Read-Only Contrast Coda on `cs_bak` (zero KV/CS writes), dots ONLY `V_head` rows
    ///   of `output.weight` via `k_mv_vhead_b` (`flags |= 8` `dst_b` remap), and finishes sampling.
    fn step_batch_lazy(&self, items: &[(usize, usize)], sampling: Option<&[BatchSample]>, stats: bool) -> CmdBuf {
        assert!(self.paged_decode(), "the batched decode path is the paged path (INK_PAGED_KV=1)");
        assert!(items.len() >= 1 && items.len() <= self.streams,
            "a batched step decodes 1..=streams sequences");
        assert!(items.len() <= MAX_BATCH, "at most {MAX_BATCH} streams per batched dispatch");
        assert!(!self.tier_on(), "the disk tier is single-stream: batched decode cannot use it");
        assert!(!fuse_mix(), "INK_FUSE_MIX is not part of the batched path");
        if let Some(samps) = sampling {
            assert_eq!(samps.len(), items.len(), "sampling slice length must match batch items");
        }
        for (i, &(seq, pos)) in items.iter().enumerate() {
            self.assert_stream(seq);
            assert!(pos < self.max_ctx, "stream {seq} pos {pos} >= max_ctx {}", self.max_ctx);
            for &(other, _) in &items[..i] {
                assert_ne!(seq, other, "duplicate stream {seq} in batched decode step");
            }
        }
        let ntok = items.len();
        self.wide_logits_view.set(None);
        let gemm_min = std::env::var("INK_GEMM_DECODE_MIN")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(16);
        let use_gemm_decode = ntok >= gemm_min
            && ntok <= self.chunk
            && !strict_parity()
            && !env_flag("INK_NO_GEMM_DECODE")
            && !stats
            && self.loop_kv.is_per_loop();
        // Pure decode at `B >= 16` (`use_gemm_decode`): `P(skip) = 0.65^B < 0.1%`, so Single-CB
        // `cd_batched` (`layer_b_packed` tiled GEMM + 60-CU `apply_vhead_softapc`) avoids both
        // `cb1.waitUntilCompleted()` and `BatchDec` fallback! Override with `INK_LOOPCD_LAZY_MAX_B`.
        let lazy_max_b: usize = std::env::var("INK_LOOPCD_LAZY_MAX_B")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(15);
        if (use_gemm_decode && ntok > lazy_max_b) || (!use_gemm_decode && ntok > 32) {
            let cb = self.gpu.cmd();
            let mut cfg = BatchStepCfg { logits: true, sampling, hidden: false, inject: None, stats };
            self.encode_step_batch_opts(&cb, items, &mut cfg);
            cb.commit();
            return cb;
        }

        let alpha = self.loop_cd.get();
        let cd_pass = self.loop_cd_pass.get().min(N_PASS - 1);
        let has_qlog = self.has_qualia_logits();
        let capture_multi = sampling.is_none();
        let all_greedy = sampling.map_or(true, |s| s.iter().all(|sp| sp.is_greedy()));
        let top_ks: Vec<u32> = match sampling {
            Some(s) => s.iter().map(|sp| if sp.is_greedy() { 64 } else { sp.top_k.clamp(1, 128).max(64) as u32 }).collect(),
            None => vec![64; ntok],
        };
        let max_k_tk = top_ks.iter().copied().max().unwrap_or(64);
        let out_idxs: Vec<u32> = items.iter().map(|&(seq, pos)| (self.tok_base(seq) + pos + 1) as u32).collect();
        let compact_off = Some(self.compact_tok_off() as u32);
        let tap_on = self.dspark_enabled();

        // ---- CB #1: real 48-layer forward + Pass-2 lm_head + V_head cardinality check
        let (cb1, p1_opt, snap_nvec) = if use_gemm_decode {
            if self.ba.get().cap < ntok {
                self.gpu.sync();
                self.ensure_batch(ntok);
            }
            if capture_multi {
                self.batch_arena_ex(ntok, ntok);
            }
            let segs: Vec<PackedSeg> = items.iter().enumerate().map(|(b, &(seq, pos))| PackedSeg {
                seq,
                p0: pos,
                len: 1,
                want_logits: true,
                sample: sampling.map_or_else(BatchSample::greedy, |s| s[b]),
                swa_min_kpos: self.swa_min_kpos(seq),
            }).collect();
            let cb1 = self.gpu.cmd();
            let p1 = self.encode_prefill_packed_lazy_p1(&cb1, &segs, sampling.is_some(), sampling.is_some());
            cb1.commit();
            cb1.waitUntilCompleted();
            let nv = p1.snap_nvec;
            (cb1, Some(p1), nv)
        } else {
            self.batch_arena_ex(ntok, ntok);
            let bd = self.batched.borrow();
            let d = bd.as_ref().unwrap();
            let seqs: Vec<usize> = items.iter().map(|&(s, _)| s).collect();
            let cb1 = self.gpu.cmd();
            let e = Enc::new(&cb1);
            self.bind_batch(&e, d);
            self.encode_qualia_think_gpu(&e, items);
            if self.sparse_on() {
                for &(seq, pos) in items {
                    if pos > 0 && pos % crate::paged::KV_BLK == 0 {
                        self.summarize_full_pages(seq, pos / crate::paged::KV_BLK, pos);
                    }
                }
            }
            for &(seq, pos) in items { self.paged_step_prepare(&e, seq, pos); }
            let shared_plan = self.prepare_shared_read_plan(items);
            for (b, &(seq, pos)) in items.iter().enumerate() {
                let base = (b * d.stride) as u32;
                let ea = EmbedArgs {
                    emb_lo: self.tok_embd.off as u32, emb_hi: (self.tok_embd.off >> 32) as u32,
                    row_bytes: self.tok_embd.row_bytes, norm_off: self.tok_norm, out0: base, out1: base,
                    tok_index: (self.tok_base(seq) + pos) as u32, ty: self.tok_embd.ty, eps: self.eps,
                };
                self.go(&e, C_EMBED, "k_embed", &ea, (1, 1, 1), 256);
            }
            self.done.set(0);
            self.wstream_begin(ntok);
            let mut va = VecAlloc { next: 1, n: N_VEC };
            let mut blocks: Vec<usize> = Vec::new();
            let mut cur = 0usize;
            for ip in 0..LOOP_START {
                if tap_on && ip == 5 { self.dspark_copy_tap(&cb1, &d.buf, Arena::vec(cur), d.stride as u32, ntok, 0); }
                cur = self.layer_batch(&e, items, &seqs, d, ip, ip, cur, &mut blocks, None, &mut va, &[], shared_plan.as_ref());
            }
            let prelude = cur;
            let prelude_blocks = blocks.clone();
            let mut bank = (0usize, 0usize);
            let mut snap_nvec = 0usize;
            for pass in 0..N_PASS {
                if pass > 0 { cur = prelude; blocks = prelude_blocks.clone(); }
                let msg = if pass > 0 { Some(bank) } else { None };
                let pinned: Vec<usize> = { let mut p = vec![prelude]; if pass > 0 { p.push(bank.0); p.push(bank.1); } p };
                let bak_slots = self.loop_kv_late_bak_slots(pass);
                if !bak_slots.is_empty() {
                    for (b, &(seq, pos)) in items.iter().enumerate() { self.loop_kv_row_bak(&e, seq, pos, 0, &bak_slots, b); }
                }
                for ip in LOOP_START..LOOP_END {
                    if tap_on && pass == 1 && ip == 11 { self.dspark_copy_tap(&cb1, &d.buf, Arena::vec(cur), d.stride as u32, ntok, 1); }
                    if tap_on && pass == 2 && ip == 17 { self.dspark_copy_tap(&cb1, &d.buf, Arena::vec(cur), d.stride as u32, ntok, 2); }
                    cur = self.layer_batch(&e, items, &seqs, d, slot_of(pass, ip), ip, cur, &mut blocks, msg, &mut va, &pinned, shared_plan.as_ref());
                }
                if !bak_slots.is_empty() {
                    for (b, &(seq, pos)) in items.iter().enumerate() { self.loop_kv_row_bak(&e, seq, pos, 1, &bak_slots, b); }
                }
                bank = (*blocks.get(prelude_blocks.len() + 1).unwrap_or(&0), cur);
                if pass == cd_pass {
                    let nvec = blocks.len() + 1;
                    assert!(nvec <= 4, "lazy LoopCD expected <= 4 state vectors, got {nvec}");
                    snap_nvec = nvec;
                    for (vi, &v) in blocks.iter().chain(std::iter::once(&cur)).enumerate() {
                        for b in 0..ntok {
                            self.copy_f32(&e, &d.buf, (b * d.stride) as u32 + Arena::vec(v),
                                          &self.cd_snap_buf, ((vi * ntok + b) * E) as u32, E as u32);
                        }
                    }
                    e.buf(&d.buf, 0, 2);
                }
            }
            for &(seq, _) in items { self.cs_bak(&e, seq, 0); }
            for ip in LOOP_END..N_PHYS {
                cur = self.layer_batch(&e, items, &seqs, d, ip, ip, cur, &mut blocks, None, &mut va, &[], shared_plan.as_ref());
            }
            if self.any_kivi() {
                for &(seq, pos) in items {
                    if (pos + 1) % crate::paged::KV_BLK == 0 {
                        self.kivi_seal_tail_on(&e, seq, pos / crate::paged::KV_BLK, 0, pos & 1);
                    }
                }
            }
            self.output_mix_batch(&e, cur, &blocks, self.ar.fout, d, ntok);
            if tap_on {
                self.dspark_copy_tap(&cb1, &d.buf, self.ar.fout, d.stride as u32, ntok, 3);
            }
            self.mv_lmhead_batch_chunk(&e, self.ar.fout, d, 0, ntok);
            let greedy_cb1 = sampling.is_some() && all_greedy && !has_qlog;
            let need_full_topk = sampling.is_some() && !all_greedy && !has_qlog;
            self.vhead_check_batch(
                &e, ntok, &top_ks,
                d.logits_off, d.logits_stride as u32,
                d.logits_off + d.amax_rel, d.logits_stride as u32,
                need_full_topk,
                greedy_cb1.then_some((out_idxs.as_slice(), compact_off)),
            );
            if let Some(samps) = sampling {
                if !all_greedy && !has_qlog {
                    self.encode_batch_sample_lazy_p1(
                        &e, items, samps, d.logits_stride as u32, d.logits_off + d.amax_rel, compact_off,
                    );
                }
            }
            self.wstream_end();
            e.end();
            drop(bd);
            cb1.commit();
            cb1.waitUntilCompleted();
            (cb1, None, snap_nvec)
        };

        let counts = self.read_vhead_counts(ntok);
        let active: Vec<usize> = (0..ntok).filter(|&b| counts[b] > 1).collect();
        self.lazy_cd_skips.set(self.lazy_cd_skips.get() + (ntok - active.len()) as u64);
        self.lazy_cd_runs.set(self.lazy_cd_runs.get() + active.len() as u64);

        let want_stats = stats && sampling.is_some();
        if active.is_empty() {
            if !has_qlog && !(use_gemm_decode && capture_multi) && !want_stats {
                return cb1;
            }
            let cb2 = self.gpu.cmd();
            let e2 = Enc::new(&cb2);
            if let Some(ref p1) = p1_opt {
                self.bind(&e2);
                if has_qlog {
                    self.apply_qualia_logits(&e2, p1.logits_off, p1.row_stride as u32, ntok);
                    if let Some(samps) = sampling {
                        self.encode_batch_sample(&e2, items, samps, p1.row_stride as u32, p1.logits_off, p1.logits_off + p1.amax_rel, compact_off);
                    }
                }
                if capture_multi {
                    let bd = self.batched.borrow();
                    let d = bd.as_ref().unwrap();
                    e2.buf(&d.buf, 0, 3);
                    for wi in 0..ntok {
                        let a = DevCopyArgs { src: p1.logits_off + (wi * p1.row_stride) as u32, dst: d.logits_off + (wi * d.logits_stride) as u32, n: self.n_vocab as u32, pad: 0 };
                        self.go(&e2, C_OMIX, "k_devcopy", &a, (self.n_vocab.div_ceil(1024), 1, 1), 1024);
                        let h = DevCopyArgs { src: p1.fout_src_off + (wi * E) as u32, dst: (wi * d.stride + self.ar.fout as usize) as u32, n: E as u32, pad: 0 };
                        self.go(&e2, C_OMIX, "k_devcopy", &h, (E.div_ceil(1024), 1, 1), 1024);
                    }
                    e2.buf(&self.kv_swa.borrow(), 0, 3);
                }
                if want_stats {
                    self.encode_logit_stats(&e2, &self.act.borrow(), ntok, p1.row_stride as u32, p1.logits_off, true);
                }
            } else {
                let bd = self.batched.borrow();
                let d = bd.as_ref().unwrap();
                self.bind_batch(&e2, d);
                if has_qlog {
                    self.apply_qualia_logits(&e2, d.logits_off, d.logits_stride as u32, ntok);
                    if let Some(samps) = sampling {
                        self.encode_batch_sample(&e2, items, samps, d.logits_stride as u32, d.logits_off, d.logits_off + d.amax_rel, compact_off);
                    }
                }
                if want_stats {
                    self.encode_logit_stats(&e2, &d.buf, ntok, d.logits_stride as u32, d.logits_off, true);
                }
            }
            e2.end();
            cb2.commit();
            return cb2;
        }

        // ---- CB #2: Compacted Read-Only Contrast Coda over ONLY the `M = active.len()` uncertain streams
        let m = active.len();
        let active_items: Vec<(usize, usize)> = active.iter().map(|&b| items[b]).collect();
        let active_seqs: Vec<usize> = active_items.iter().map(|&(seq, _)| seq).collect();
        if use_gemm_decode {
            self.batch_arena_ex(m, if capture_multi { ntok } else { 1 });
        }
        if self.has_think_only_qualia() {
            let st_ptr = self.qualia_think_state.contents().as_ptr() as *const u32;
            let bits: Vec<bool> = active_items.iter().map(|&(seq, _)| unsafe { *st_ptr.add(seq) != 0 }).collect();
            self.set_think_bits_from_vec(&bits);
        }
        self.compact_qualia_gates(&active);
        let shared_plan2 = self.prepare_shared_read_plan(&active_items);
        let bd = self.batched.borrow();
        let d = bd.as_ref().unwrap();
        let cb2 = self.gpu.cmd();
        let e2 = Enc::new(&cb2);
        self.bind_batch(&e2, d);
        for vi in 0..snap_nvec {
            for (j, &orig_b) in active.iter().enumerate() {
                self.copy_f32(&e2, &self.cd_snap_buf, ((vi * ntok + orig_b) * E) as u32,
                              &d.buf, (j * d.stride) as u32 + Arena::vec(vi + 1), E as u32);
            }
        }
        let mut st: Vec<usize> = (1..snap_nvec).collect();
        let mut early = snap_nvec;
        let mut va2 = VecAlloc { next: snap_nvec + 1, n: N_VEC };
        self.done.set(N_SLOT);
        e2.buf(&self.cs_bak, 0, 4);
        self.wstream_begin_tail(m);
        {
            let _ro_guard = self.enter_ro_cd_tail();
            for ip in LOOP_END..N_PHYS {
                early = self.layer_batch(&e2, &active_items, &active_seqs, d, ip, ip, early, &mut st, None, &mut va2, &[], shared_plan2.as_ref());
            }
        }
        e2.buf(&self.cs, 0, 4);
        self.wstream_end();
        self.output_mix_batch(&e2, early, &st, self.ar.fout2, d, m);

        let mut vflags = 1u32;
        if sampling.is_some() && !has_qlog {
            if all_greedy { vflags |= 4; } else { vflags |= 2; }
        }
        let active_out_idxs: Vec<u32> = active.iter().map(|&b| out_idxs[b]).collect();

        if let Some(ref p1) = p1_opt {
            // Gigadecode: copy compacted `M * E` fout2 from `d.buf` -> `self.act[b.sk]` (dead after CB #1).
            let sk_off = self.ba.get().sk;
            let act_b = self.act.borrow();
            for j in 0..m {
                self.copy_f32(&e2, &d.buf, (j * d.stride) as u32 + self.ar.fout2,
                              &act_b, sk_off + (j * E) as u32, E as u32);
            }
            // `copy_f32` left `&act_b` bound on slot 2!
            self.apply_vhead_softapc_ex(
                &e2, m, max_k_tk, sk_off, E as u32,
                p1.logits_off, p1.row_stride as u32,
                p1.logits_off + p1.amax_rel, p1.row_stride as u32,
                alpha, vflags, Some(&active),
                (vflags & 4 != 0).then_some(active_out_idxs.as_slice()),
                compact_off,
            );
            if has_qlog {
                self.apply_qualia_logits(&e2, p1.logits_off, p1.row_stride as u32, ntok);
                if let Some(samps) = sampling {
                    self.encode_batch_sample(&e2, items, samps, p1.row_stride as u32, p1.logits_off, p1.logits_off + p1.amax_rel, compact_off);
                }
            } else if let Some(samps) = sampling {
                if !all_greedy {
                    self.encode_batch_sample_lazy_p2(&e2, items, samps, &active, p1.row_stride as u32, p1.logits_off + p1.amax_rel, compact_off);
                }
            }
            if capture_multi {
                e2.buf(&d.buf, 0, 3);
                for wi in 0..ntok {
                    let a = DevCopyArgs { src: p1.logits_off + (wi * p1.row_stride) as u32, dst: d.logits_off + (wi * d.logits_stride) as u32, n: self.n_vocab as u32, pad: 0 };
                    self.go(&e2, C_OMIX, "k_devcopy", &a, (self.n_vocab.div_ceil(1024), 1, 1), 1024);
                    let h = DevCopyArgs { src: p1.fout_src_off + (wi * E) as u32, dst: (wi * d.stride + self.ar.fout as usize) as u32, n: E as u32, pad: 0 };
                    self.go(&e2, C_OMIX, "k_devcopy", &h, (E.div_ceil(1024), 1, 1), 1024);
                }
                e2.buf(&self.kv_swa.borrow(), 0, 3);
            }
            if want_stats {
                self.encode_logit_stats(&e2, &act_b, ntok, p1.row_stride as u32, p1.logits_off, true);
            }
        } else {
            self.apply_vhead_softapc_ex(
                &e2, m, max_k_tk, self.ar.fout2, d.stride as u32,
                d.logits_off, d.logits_stride as u32,
                d.logits_off + d.amax_rel, d.logits_stride as u32,
                alpha, vflags, Some(&active),
                (vflags & 4 != 0).then_some(active_out_idxs.as_slice()),
                compact_off,
            );
            if has_qlog {
                self.apply_qualia_logits(&e2, d.logits_off, d.logits_stride as u32, ntok);
                if let Some(samps) = sampling {
                    self.encode_batch_sample(&e2, items, samps, d.logits_stride as u32, d.logits_off, d.logits_off + d.amax_rel, compact_off);
                }
            } else if let Some(samps) = sampling {
                if !all_greedy {
                    self.encode_batch_sample_lazy_p2(&e2, items, samps, &active, d.logits_stride as u32, d.logits_off + d.amax_rel, compact_off);
                }
            }
            if want_stats {
                self.encode_logit_stats(&e2, &d.buf, ntok, d.logits_stride as u32, d.logits_off, true);
            }
        }
        e2.end();
        cb2.commit();
        cb2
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
        assert!(items.len() <= MAX_BATCH, "at most {MAX_BATCH} streams per batched dispatch");
        assert!(!(cfg.hidden && cfg.logits), "hidden-only and logits are exclusive");
        assert!(!self.tier_on(), "the disk tier is single-stream: batched decode cannot use it");
        assert!(!fuse_mix(), "INK_FUSE_MIX is not part of the batched path");
        if let Some(samps) = sampling {
            assert_eq!(samps.len(), items.len(), "sampling slice length must match batch items");
        }
        for (i, &(seq, pos)) in items.iter().enumerate() {
            self.assert_stream(seq);
            assert!(pos < self.max_ctx, "stream {seq} pos {pos} >= max_ctx {}", self.max_ctx);
            for &(other, _) in &items[..i] {
                assert_ne!(seq, other, "duplicate stream {seq} in batched decode step");
            }
        }
        let alpha = self.loop_cd.get();
        let cd_pass = self.loop_cd_pass.get().min(N_PASS - 1);
        let cd = logits && alpha != 0.0;
        let cd_mode = self.loop_cd_mode();
        let dual_tail = cd && self.dual_tail_enabled(items.len());
        let ntok = items.len();
        self.wide_logits_view.set(None);

        // Unified Tiled-GEMM Gigadecode fast path (`B >= 16`, configurable via `INK_GEMM_DECODE_MIN`,
        // opt-out via `INK_NO_GEMM_DECODE=1`): routes wide-B decode through `encode_prefill_packed_ex`
        // so QKV/WO/LM-head use 64-col `k_gemm_qx`, Router/CtrlDown use high-occupancy `k_gemm_f16_sm16`,
        // MoE uses LDS-tiled `k_moe_gemm_q9` + `k_moe_down_q` + async SDMA `WeightStream`, and attention
        // uses fast adaptive split-K decode attention + Quest + VRAM hot-cache!
        let gemm_min = std::env::var("INK_GEMM_DECODE_MIN")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(16);
        let use_gemm_decode = ntok >= gemm_min
            && ntok <= self.chunk
            && !strict_parity()
            && !env_flag("INK_NO_GEMM_DECODE")
            && cfg.inject.is_none()
            && !cfg.hidden
            && !cfg.stats
            && self.loop_kv.is_per_loop();
        if use_gemm_decode {
            if self.ba.get().cap < ntok {
                self.gpu.sync();
                self.ensure_batch(ntok);
            }
            let capture_multi = logits && sampling.is_none();
            if capture_multi {
                self.batch_arena_ex(ntok, ntok);
            }
            let segs: Vec<PackedSeg> = items.iter().enumerate().map(|(b, &(seq, pos))| PackedSeg {
                seq,
                p0: pos,
                len: 1,
                want_logits: logits,
                sample: sampling.map_or_else(BatchSample::greedy, |s| s[b]),
                swa_min_kpos: self.swa_min_kpos(seq),
            }).collect();
            self.encode_prefill_packed_ex(cb, &segs, capture_multi, sampling.is_some(), sampling.is_some());
            return;
        }

        let want_logits_cap = if !logits {
            1
        } else if sampling.is_none() || cfg.stats {
            ntok
        } else {
            ntok.min(32)
        };
        self.batch_arena_ex(if dual_tail { ntok * 2 } else { ntok }, want_logits_cap);
        let bd = self.batched.borrow();
        let d = bd.as_ref().unwrap();
        let seqs: Vec<usize> = items.iter().map(|&(s, _)| s).collect();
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
        let shared_plan = self.prepare_shared_read_plan(items);
        for (b, &(seq, pos)) in items.iter().enumerate() {
            let base = (b * d.stride) as u32;
            let ea = EmbedArgs { emb_lo: self.tok_embd.off as u32, emb_hi: (self.tok_embd.off >> 32) as u32, row_bytes: self.tok_embd.row_bytes,
                                 norm_off: self.tok_norm, out0: base, out1: base,
                                 tok_index: (self.tok_base(seq) + pos) as u32, ty: self.tok_embd.ty, eps: self.eps };
            self.go(&e, C_EMBED, "k_embed", &ea, (1, 1, 1), 256);
        }
        if let Some(vecs) = cfg.inject { self.batch_inject(&e, d, ntok, vecs); }

        self.done.set(0);
        self.wstream_begin(ntok);
        let mut va = VecAlloc { next: 1, n: N_VEC };
        let mut blocks: Vec<usize> = Vec::new();
        let mut cur = 0usize;
        let tap_on = self.dspark_enabled();
        for ip in 0..LOOP_START {
            if tap_on && ip == 5 { self.dspark_copy_tap(cb, &d.buf, Arena::vec(cur), d.stride as u32, ntok, 0); }
            cur = self.layer_batch(&e, items, &seqs, d, ip, ip, cur, &mut blocks, None, &mut va, &[], shared_plan.as_ref());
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
            let bak_slots = self.loop_kv_late_bak_slots(pass);
            if !bak_slots.is_empty() {
                for (b, &(seq, pos)) in items.iter().enumerate() { self.loop_kv_row_bak(&e, seq, pos, 0, &bak_slots, b); }
            }
            for ip in LOOP_START..LOOP_END {
                if tap_on && pass == 1 && ip == 11 { self.dspark_copy_tap(cb, &d.buf, Arena::vec(cur), d.stride as u32, ntok, 1); }
                if tap_on && pass == 2 && ip == 17 { self.dspark_copy_tap(cb, &d.buf, Arena::vec(cur), d.stride as u32, ntok, 2); }
                cur = self.layer_batch(&e, items, &seqs, d, slot_of(pass, ip), ip, cur, &mut blocks, msg, &mut va, &pinned, shared_plan.as_ref());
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
                    self.contrast_logits_batch(&e, items, &seqs, d, cur, &blocks, prelude, shared_plan.as_ref());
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
            for ip in LOOP_END..N_PHYS { cur = self.layer_batch(&e, items, &seqs, d, ip, ip, cur, &mut blocks, None, &mut va, &[], shared_plan.as_ref()); }
        }
        if self.any_kivi() {
            for &(seq, pos) in items {
                if (pos + 1) % crate::paged::KV_BLK == 0 {
                    self.kivi_seal_tail_on(&e, seq, pos / crate::paged::KV_BLK, 0, pos & 1);
                }
            }
        }

        if cfg.hidden {
            self.output_mix_batch(&e, cur, &blocks, self.ar.fout, d, ntok);
        }
        if logits {
            if cd && dual_tail {
                self.output_mix_batch(&e, cur, &blocks, self.ar.fout, d, ntok * 2);
                for b in 0..ntok {
                    let src = ((ntok + b) * d.stride) as u32 + self.ar.fout;
                    let dst = (b * d.stride) as u32 + self.ar.fout2;
                    self.copy_f32(&e, &d.buf, src, &d.buf, dst, E as u32);
                }
            } else {
                self.output_mix_batch(&e, cur, &blocks, self.ar.fout, d, ntok);
            }
            if tap_on {
                self.dspark_copy_tap(cb, &d.buf, self.ar.fout, d.stride as u32, ntok, 3);
            }
            let chunk_cap = d.logits_cap;
            for c0 in (0..ntok).step_by(chunk_cap) {
                let cn = (ntok - c0).min(chunk_cap);
                if cd && cd_mode == LoopCdMode::Legacy {
                    self.mv_loopcd_batch_chunk(&e, self.ar.fout, self.ar.fout2, alpha, d, c0, cn);
                } else {
                    self.mv_lmhead_batch_chunk(&e, self.ar.fout, d, c0, cn);
                    if cd {
                        let e0 = (c0 * d.stride) as u32 + self.ar.fout2;
                        self.apply_vhead_softapc(
                            &e, cn, e0, d.stride as u32,
                            d.logits_off, d.logits_stride as u32,
                            d.logits_off + d.amax_rel, d.logits_stride as u32,
                            alpha,
                        );
                    }
                }
                self.apply_qualia_logits(&e, d.logits_off, d.logits_stride as u32, cn);
                if let Some(samps) = sampling {
                    self.encode_batch_sample(
                        &e,
                        &items[c0..c0 + cn],
                        &samps[c0..c0 + cn],
                        d.logits_stride as u32,
                        d.logits_off,
                        d.logits_off + d.amax_rel,
                        Some((self.compact_tok_off() + c0) as u32),
                    );
                }
            }
        }
        // after the sampler: the chosen token is the stats row's `chosen` entry
        cfg.stats &= logits && sampling.is_some();
        if cfg.stats { self.encode_logit_stats(&e, &d.buf, ntok, d.logits_stride as u32, d.logits_off, true); }
        self.wstream_end();
        e.end();
    }

    /// Lazy Soft-APC CB #1 sampler: runs `k_sample_topk_b` (`pad0 = 1`) over already-extracted
    /// `topk` rows, emitting tokens for `K_head <= 1` streams while leaving `K_head > 1` streams'
    /// RNG state untouched until CB #2 finishes Soft-APC contrast.
    pub(super) fn encode_batch_sample_lazy_p1(
        &self,
        e: &Enc,
        items: &[(usize, usize)],
        samps: &[BatchSample],
        tstride: u32,
        scratch_off: u32,
        compact_off: Option<u32>,
    ) {
        let ntok = items.len();
        assert!(ntok <= MAX_BATCH);
        for c0 in (0..ntok).step_by(32) {
            let cn = (ntok - c0).min(32);
            let off = (c0 as u32) * tstride;
            let co_c = compact_off.map_or(u32::MAX, |c| c + c0 as u32);
            let mut sa = SampleBatchArgs {
                topk_off: scratch_off + off, tstride, ntok: cn as u32, compact_off: co_c,
                softcap: self.softcap, pad0: 1, pad1: 0, pad2: 0, s: [SampleStream::default(); 32],
            };
            for (b, (&(seq, pos), &sp)) in items[c0..c0 + cn].iter().zip(&samps[c0..c0 + cn]).enumerate() {
                let k = if sp.is_greedy() { 1 } else { sp.top_k.clamp(1, 128) } as u32;
                sa.s[b] = SampleStream {
                    temp: if sp.is_greedy() { 0.0 } else { sp.temp },
                    top_p: sp.top_p,
                    top_k: k,
                    out_idx: (self.tok_base(seq) + pos + 1) as u32,
                    rng_idx: seq as u32,
                    pad: 0,
                };
            }
            e.buf(&self.rng, 0, 8);
            self.go(e, C_ARGMAX, "k_sample_topk_b", &sa, (cn, 1, 1), 128);
            e.unbind(8);
        }
    }

    /// Lazy Soft-APC CB #2 sampler: runs `k_sample_topk_b` (`pad0 = 0`, `st.pad = db + 1`) over
    /// ONLY the `active` compacted streams whose `topk` rows were already re-sorted by `k_mv_vhead_b`.
    pub(super) fn encode_batch_sample_lazy_p2(
        &self,
        e: &Enc,
        items: &[(usize, usize)],
        samps: &[BatchSample],
        active: &[usize],
        tstride: u32,
        scratch_off: u32,
        compact_off: Option<u32>,
    ) {
        let m = active.len();
        assert!(m <= MAX_BATCH);
        let co = compact_off.unwrap_or(u32::MAX);
        for c0 in (0..m).step_by(32) {
            let cn = (m - c0).min(32);
            let mut sa = SampleBatchArgs {
                topk_off: scratch_off, tstride, ntok: cn as u32, compact_off: co,
                softcap: self.softcap, pad0: 0, pad1: 0, pad2: 0, s: [SampleStream::default(); 32],
            };
            for (b, &db) in active[c0..c0 + cn].iter().enumerate() {
                let (seq, pos) = items[db];
                let sp = samps[db];
                let k = if sp.is_greedy() { 1 } else { sp.top_k.clamp(1, 128) } as u32;
                sa.s[b] = SampleStream {
                    temp: if sp.is_greedy() { 0.0 } else { sp.temp },
                    top_p: sp.top_p,
                    top_k: k,
                    out_idx: (self.tok_base(seq) + pos + 1) as u32,
                    rng_idx: seq as u32,
                    pad: (db + 1) as u32,
                };
            }
            e.buf(&self.rng, 0, 8);
            self.go(e, C_ARGMAX, "k_sample_topk_b", &sa, (cn, 1, 1), 128);
            e.unbind(8);
        }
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
        self.wide_logits_view.set(None);
        assert!(ntok <= MAX_BATCH, "encode_batch_sample supports up to {MAX_BATCH} items");
        let all_greedy = samps.iter().all(|s| s.is_greedy());
        let co = compact_off.unwrap_or(u32::MAX);
        if all_greedy {
            let nparts = 128u32;
            let mut am = ArgmaxBatchArgs {
                logits_off, n: self.n_vocab as u32, part_off: scratch_off, nparts,
                tstride, ntok: ntok as u32, compact_off: co, pad: 0, out_idx: [0; 64],
            };
            for (b, &(seq, pos)) in items.iter().enumerate() {
                am.out_idx[b] = (self.tok_base(seq) + pos + 1) as u32;
            }
            self.go(e, C_ARGMAX, "k_argmax_b1", &am, (nparts as usize, ntok, 1), 1024);
            self.go(e, C_ARGMAX, "k_argmax_b2", &am, (ntok, 1, 1), 32);
        } else {
            for c0 in (0..ntok).step_by(32) {
                let cn = (ntok - c0).min(32);
                let off = (c0 as u32) * tstride;
                let co_c = compact_off.map_or(u32::MAX, |c| c + c0 as u32);
                let mut tk = TopkLogitsBArgs {
                    logits_off: logits_off + off, n: self.n_vocab as u32, topk_off: scratch_off + off, tstride,
                    ntok: cn as u32, pad0: 0, pad1: 0, pad2: 0, top_k: [1; 64],
                };
                let mut sa = SampleBatchArgs {
                    topk_off: scratch_off + off, tstride, ntok: cn as u32, compact_off: co_c,
                    softcap: self.softcap, pad0: 0, pad1: 0, pad2: 0, s: [SampleStream::default(); 32],
                };
                for (b, (&(seq, pos), &sp)) in items[c0..c0 + cn].iter().zip(&samps[c0..c0 + cn]).enumerate() {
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
                self.go(e, C_ARGMAX, "k_topk_logits_b", &tk, (cn, 1, 1), 256);
                e.buf(&self.rng, 0, 8);
                self.go(e, C_ARGMAX, "k_sample_topk_b", &sa, (cn, 1, 1), 128);
                e.unbind(8);
            }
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

    /// One stream's logits of the last batched step or wide verify round (test/dev/stochastic read).
    pub fn batch_logits(&self, seq: usize) -> Vec<f32> {
        if let Some((off, stride, ntok)) = self.wide_logits_view.get() {
            assert!(seq < ntok, "wide verify logits slot {seq} of {ntok}");
            return self.act.borrow().read_range::<f32>((off + seq * stride) * 4, self.n_vocab);
        }
        let bd = self.batched.borrow();
        let d = bd.as_ref().expect("batch_logits before the first batched step");
        assert!(seq < d.logits_cap, "stream {seq} of {}", d.logits_cap);
        d.buf.read_range::<f32>((d.logits_off as usize + seq * d.logits_stride) * 4, self.n_vocab)
    }
    /// One stream's vector at arena offset `off` of the last batched step.
    pub fn batch_logits_at(&self, seq: usize, off: u32) -> Vec<f32> {
        if off == self.ar.logits { return self.batch_logits(seq); }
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

    /// Select the fastest Q8_0 batched GEMV kernel for `cn <= 32` tokens.
    #[inline]
    fn mv_q8_kernel_name(cn: usize) -> &'static str {
        if cn > 16 { "k_mv_q8_b32" }
        else if cn > MVB_MAX_NT { "k_mv_q8_b16" }
        else if cn > MVB_NT { "k_mv_q8_b8" }
        else { "k_mv_q8_b" }
    }

    /// Batched lm_head for chunk `c0 .. c0 + cn` (`cn <= d.logits_cap`), writing into
    /// `d.logits_off + (0..cn) * d.logits_stride`.
    pub(super) fn mv_lmhead_batch_chunk(&self, e: &Enc, in_off: u32, d: &BatchDec, c0: usize, cn: usize) {
        if self.skip.get() & (1 << C_LMHEAD) != 0 { return; }
        let strict = strict_parity();
        if !strict && self.output.ty == T_Q8_0 && (self.output.k as usize) <= 4096 && self.output.k % 32 == 0 {
            let mut seg = Self::seg(&self.output, in_off, d.logits_off);
            seg.nrows = self.n_vocab as u32;
            seg.tg_start = 0;
            seg.pad[0] = 0;
            let tg = seg.nrows.div_ceil(8);
            for sub0 in (0..cn).step_by(32) {
                let subn = (cn - sub0).min(32);
                let in_base = ((c0 + sub0) * d.stride) as u32;
                let out_base = d.logits_off + (sub0 * d.logits_stride) as u32;
                let qa = MvQuantBArgs {
                    nslot: 1, ntok: subn as u32, tstride: d.stride as u32,
                    xq_off: d.xq_off, xd_off: d.xd_off, pad0: 0, pad1: 0, pad2: subn as u32,
                    in_off: [in_off + in_base, 0, 0, 0],
                    k: [self.output.k, 0, 0, 0],
                };
                self.go(e, C_LMHEAD, "k_mv_quant_b", &qa, ((self.output.k / 32) as usize, subn, 1), 32);
                let mut a = MvArgs { nseg: 1, eps: self.eps, ..MvArgs::default() };
                a.seg[0] = seg;
                a.seg[0].out_off = out_base;
                let q = MvQ8BArgs {
                    b: MvBArgs { a, ntok: subn as u32, tstride: d.logits_stride as u32, cs_stride: CS_SEQ as u32, pad: 0 },
                    xq_off: d.xq_off, xd_off: d.xd_off, pad0: 0, pad1: subn as u32,
                };
                self.go(e, C_LMHEAD, Self::mv_q8_kernel_name(subn), &q, (tg as usize, 1, 1), 128);
            }
            return;
        }
        // Strict parity or non-Q8_0 (Q6_K) fallback: stage fout into each logits row's `fout_tmp`
        // so `k_mv_b` reads and writes using the uniform `d.logits_stride`!
        for t in 0..cn {
            self.copy_f32(e, &d.buf, ((c0 + t) * d.stride) as u32 + in_off,
                          &d.buf, d.logits_off + (t * d.logits_stride) as u32 + d.fout_tmp_rel, E as u32);
        }
        let seg = Self::seg(&self.output, d.logits_off + d.fout_tmp_rel, d.logits_off);
        let nr: u32 = if strict { 8 } else { 4 };
        let mut a = MvArgs { nseg: 1, eps: self.eps, ..MvArgs::default() };
        a.seg[0] = seg;
        a.seg[0].tg_start = 0;
        a.seg[0].pad[0] = if strict { 0 } else { nr };
        let tg = seg.nrows.div_ceil(4 * nr);
        for sub0 in (0..cn).step_by(MVB_NT) {
            let subn = (cn - sub0).min(MVB_NT);
            let mut ac = a;
            let off = (sub0 * d.logits_stride) as u32;
            ac.seg[0].in_off += off;
            ac.seg[0].out_off += off;
            let b = MvBArgs { a: ac, ntok: subn as u32, tstride: d.logits_stride as u32, cs_stride: CS_SEQ as u32, pad: 0 };
            self.go(e, C_LMHEAD, "k_mv_b", &b, (tg as usize, 1, 1), 128);
        }
    }

    /// Batched fused --loop-cd lm_head for chunk `c0 .. c0 + cn` (`cn <= d.logits_cap`), writing into
    /// `d.logits_off + (0..cn) * d.logits_stride`.
    pub(super) fn mv_loopcd_batch_chunk(&self, e: &Enc, in_last: u32, in_early: u32, alpha: f32, d: &BatchDec, c0: usize, cn: usize) {
        assert!(self.output.ty != T_Q8_0 || self.output.k as usize <= LM_XQ_MAX,
            "output.weight K={} exceeds LM_XQ_MAX={LM_XQ_MAX}", self.output.k);
        if self.skip.get() & (1 << C_LMHEAD) != 0 { return; }
        let strict = strict_parity();
        if !strict && self.output.ty == T_Q8_0 && (self.output.k as usize) <= 4096 && self.output.k % 32 == 0 {
            // Linearity of lm_head: W @ ((1+alpha)*fout - alpha*fout2) == (1+alpha)*(W@fout) - alpha*(W@fout2).
            // Blend in fp32 inside k_mv_quant_b (pad0=1, pad1=alpha.to_bits()) and run single-pass k_mv_q8_b*!
            let mut seg = Self::seg(&self.output, in_last, d.logits_off);
            seg.nrows = self.n_vocab as u32;
            seg.tg_start = 0;
            seg.pad[0] = 0;
            let tg = seg.nrows.div_ceil(8);
            for sub0 in (0..cn).step_by(32) {
                let subn = (cn - sub0).min(32);
                let in_base = ((c0 + sub0) * d.stride) as u32;
                let out_base = d.logits_off + (sub0 * d.logits_stride) as u32;
                let qa = MvQuantBArgs {
                    nslot: 1, ntok: subn as u32, tstride: d.stride as u32,
                    xq_off: d.xq_off, xd_off: d.xd_off, pad0: 1, pad1: alpha.to_bits(), pad2: subn as u32,
                    in_off: [in_last + in_base, in_early + in_base, 0, 0],
                    k: [self.output.k, self.output.k, 0, 0],
                };
                self.go(e, C_LMHEAD, "k_mv_quant_b", &qa, ((self.output.k / 32) as usize, subn, 1), 32);
                let mut a = MvArgs { nseg: 1, eps: self.eps, ..MvArgs::default() };
                a.seg[0] = seg;
                a.seg[0].out_off = out_base;
                let q = MvQ8BArgs {
                    b: MvBArgs { a, ntok: subn as u32, tstride: d.logits_stride as u32, cs_stride: CS_SEQ as u32, pad: 0 },
                    xq_off: d.xq_off, xd_off: d.xd_off, pad0: 0, pad1: subn as u32,
                };
                self.go(e, C_LMHEAD, Self::mv_q8_kernel_name(subn), &q, (tg as usize, 1, 1), 128);
            }
            return;
        }
        for t in 0..cn {
            let src_base = ((c0 + t) * d.stride) as u32;
            let dst_base = d.logits_off + (t * d.logits_stride) as u32;
            self.copy_f32(e, &d.buf, src_base + in_last, &d.buf, dst_base + d.fout_tmp_rel, E as u32);
            self.copy_f32(e, &d.buf, src_base + in_early, &d.buf, dst_base + d.fout2_tmp_rel, E as u32);
        }
        let mut seg = Self::seg(&self.output, d.logits_off + d.fout_tmp_rel, d.logits_off);
        let nr: u32 = if strict { 8 } else { 4 };
        seg.pad[0] = if strict { 0 } else { nr };
        let tg = seg.nrows.div_ceil(4 * nr);
        for sub0 in (0..cn).step_by(MVB_NT) {
            let subn = (cn - sub0).min(MVB_NT);
            let off = (sub0 * d.logits_stride) as u32;
            let mut s = seg;
            s.in_off += off;
            s.out_off += off;
            let a = LoopCdMvArgs {
                seg: s, early_off: d.logits_off + d.fout2_tmp_rel + off, n_vocab: self.n_vocab as u32, ntok: subn as u32,
                tstride: d.logits_stride as u32, alpha, pad: [0; 3],
            };
            self.go(e, C_LMHEAD, "k_mv_loopcd_b", &a, (tg as usize, 1, 1), 128);
        }
    }

    /// Batched fused --loop-cd lm_head (writes `0..ntok` into `d.logits_off`).
    pub(super) fn mv_loopcd_batch(&self, e: &Enc, in_last: u32, in_early: u32, alpha: f32, d: &BatchDec, ntok: usize) {
        assert!(ntok <= d.logits_cap, "mv_loopcd_batch ntok {ntok} > logits_cap {}", d.logits_cap);
        self.mv_loopcd_batch_chunk(e, in_last, in_early, alpha, d, 0, ntok);
    }

    /// The head of a batched step: the output mix and lm_head for every stream, into `d.logits_off`.
    pub(super) fn output_logits_batch(&self, e: &Enc, cur: usize, blocks: &[usize], d: &BatchDec, ntok: usize) {
        assert!(ntok <= d.logits_cap, "output_logits_batch ntok {ntok} > logits_cap {}", d.logits_cap);
        self.output_mix_batch(e, cur, blocks, self.ar.fout, d, ntok);
        self.mv_lmhead_batch_chunk(e, self.ar.fout, d, 0, ntok);
    }

    /// `--loop-cd` in a batched step: the contrast pass's post-tail hidden vector of every stream into `ar.fout2`.
    ///
    /// Same structure and the same traps as the single-stream `contrast_logits`: the tail runs on each
    /// stream's snapshot (its slice holds it) before the real tail, which overwrites the K/V rows the
    /// contrast tail writes at the current position, and every stream's tail conv state is saved and put
    /// back because the 3-tap ring is not idempotent.
    pub(super) fn contrast_logits_batch(&self, e: &Enc, items: &[(usize, usize)], seqs: &[usize], d: &BatchDec, cur: usize, blocks: &[usize], prelude: usize, shared_plan: Option<&SharedReadPlan>) {
        let ntok = items.len();
        self.wide_logits_view.set(None);
        for (b, &(seq, _)) in items.iter().enumerate() { self.cs_bak_tok(e, seq, b, 0); }
        let (mut early, pinned) = (cur, [prelude]);
        let mut st = blocks.to_vec();
        let mut va = VecAlloc { next: 1, n: N_VEC };
        {
            let _cd_guard = self.enter_cd_tail();
            for ip in LOOP_END..N_PHYS { early = self.layer_batch(e, items, seqs, d, ip, ip, early, &mut st, None, &mut va, &pinned, shared_plan); }
        }
        self.output_mix_batch(e, early, &st, self.ar.fout2, d, ntok);
        for (b, &(seq, _)) in items.iter().enumerate() { self.cs_bak_tok(e, seq, b, 1); }
    }

    /// `k_mv_b` / `k_mv_q8_b*` / `k_mv_f16_b*` over every stream: same segment list, one weight fetch per row for up to 32 tokens.
    pub(super) fn mv_batch(&self, e: &Enc, cls: u32, segs: &[Seg], post: MvArgs, d: &BatchDec, ntok: usize, seqs: &[usize]) {
        if self.skip.get() & (1 << cls) != 0 { return; }
        let strict = strict_parity();
        let cs_stride = self.active_cs_stride();
        // Zero-LDS Q8_0 fast path: pre-quantize each unique (in_off, K) once into BatchDec scratch
        // and stream Q8_0 rows across up to 32 tokens per weight fetch (`k_mv_q8_b32`).
        if !strict && post.post == 0 && !segs.is_empty()
            && segs.iter().all(|s| s.wtype == T_Q8_0 && (s.epi <= 1 || s.epi == 3) && (s.k as usize) <= 4096 && s.k % 32 == 0)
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
                let needs_seq = !seqs.is_empty() && segs.iter().any(|s| s.epi == 1 || s.epi == 3);
                for c0 in (0..ntok).step_by(32) {
                    let cn = (ntok - c0).min(32);
                    let off = (c0 * d.stride) as u32;
                    let mut qa = MvQuantBArgs {
                        nslot: nslot as u32, ntok: cn as u32, tstride: d.stride as u32,
                        xq_off: d.xq_off, xd_off: d.xd_off, pad0: 0, pad1: 0, pad2: cn as u32,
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
                    let (sm_lo, sm_hi, pad1) = if needs_seq {
                        let sub = &seqs[c0..c0 + cn];
                        if cn <= MVB_MAX_NT {
                            let sm = Self::pack_seq_map8(sub);
                            (sm as u32, (sm >> 32) as u32, cn as u32)
                        } else {
                            let slot_i = d.seq_map_cur.get() & 255;
                            d.seq_map_cur.set(slot_i + 1);
                            let byte_off = slot_i * MAX_BATCH * 4;
                            let mut tmp = [0u32; 32];
                            for (i, &s) in sub.iter().enumerate() { tmp[i] = s as u32; }
                            d.seq_map_ring.write_range(byte_off, &tmp[..cn]);
                            let ptr = (d.seq_map_ring.dev_ptr() as u64) + (byte_off as u64);
                            (ptr as u32, (ptr >> 32) as u32, (cn as u32) | 0x8000_0000)
                        }
                    } else {
                        (0u32, 0u32, cn as u32)
                    };
                    let q = MvQ8BArgs {
                        b: MvBArgs { a: ac, ntok: cn as u32, tstride: d.stride as u32, cs_stride, pad: sm_lo },
                        xq_off: d.xq_off, xd_off: d.xd_off, pad0: sm_hi, pad1,
                    };
                    self.go(e, cls, Self::mv_q8_kernel_name(cn), &q, (tg as usize, 1, 1), 128);
                }
                return;
            }
        }
        // Zero-LDS F16 fast path (router + loop controller down): 4 rows/WG for NT<=8, 2 rows/WG
        // for NT=16 (`k_mv_f16_b16`, 0 spills!).
        if !strict && !segs.is_empty()
            && segs.iter().all(|s| s.wtype == T_F16 && s.epi == 0 && s.k % 8 == 0)
        {
            for c0 in (0..ntok).step_by(16) {
                let cn = (ntok - c0).min(16);
                let nr_wg = if cn > MVB_MAX_NT { 2u32 } else { 4u32 };
                let mut ac = MvArgs { nseg: segs.len() as u32, eps: self.eps, ..post };
                let mut tg = 0u32;
                let off = (c0 * d.stride) as u32;
                for (i, s) in segs.iter().enumerate() {
                    ac.seg[i] = *s;
                    ac.seg[i].tg_start = tg;
                    if c0 > 0 {
                        ac.seg[i].in_off += off;
                        ac.seg[i].out_off += off;
                    }
                    tg += s.nrows.div_ceil(nr_wg);
                }
                if c0 > 0 && ac.post == 1 { ac.sel_off += off; }
                let b = MvBArgs { a: ac, ntok: cn as u32, tstride: d.stride as u32, cs_stride, pad: 0 };
                let kname = if cn > MVB_MAX_NT { "k_mv_f16_b16" } else if cn > MVB_NT { "k_mv_f16_b8" } else { "k_mv_f16_b" };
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
            let chunk_sm = if c0 < seqs.len() { Self::pack_seq_map4(&seqs[c0..(c0 + cn).min(seqs.len())]) } else { 0u32 };
            let b = MvBArgs { a: ac, ntok: cn as u32, tstride: d.stride as u32, cs_stride, pad: chunk_sm };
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
        self.mv_batch(e, C_CTRLD, &segs, MvArgs::default(), d, ntok, &[]);
        for (j, &c) in jobs.iter().zip(&ctrls) {
            self.apply_qualia_ctrl_bias(e, ip, slot, c, j.out_off, d.stride as u32, ntok, 0);
            self.eval_qualia_ctrl_probe(e, ip, slot, c, j.out_off, d.stride as u32, ntok);
        }
        let mut a = CtrlArgs { n_c: jobs.len() as u32, tstride: d.stride as u32, ..Default::default() };
        for (i, j) in jobs.iter().enumerate() { a.job[i] = *j; }
        self.go(e, C_CTRLA, "k_ctrl_apply_f16_b", &a, (E / 32, jobs.len(), ntok), 256);
    }

    /// Build & upload the step's shared-PID read plan once before the layer loop: all 8 full-attention
    /// layers share the exact same physical page table, so the descriptor list and per-stream private
    /// page lists are uploaded once per decode step and reused across every full-attention layer.
    pub(super) fn prepare_shared_read_plan(&self, items: &[(usize, usize)]) -> Option<SharedReadPlan> {
        if strict_parity() || items.len() < 2 || env_flag("INK_NO_SHARED_BATCH") {
            return None;
        }
        let plan = {
            let pg = self.paged.borrow();
            let p = pg.as_ref()?;
            let mut eligible: Vec<(usize, usize, usize, &[u32])> = Vec::with_capacity(items.len());
            for (b, &(seq, pos)) in items.iter().enumerate() {
                let total_pages = pos / crate::paged::KV_BLK + 1;
                let is_sparse = self.sparse_on() && self.sparse_can_select(seq, total_pages);
                if !is_sparse {
                    eligible.push((b, seq, pos, &p.seqs[seq].full.entries));
                }
            }
            if eligible.len() > MVB_MAX_NT { return None; }
            let plan = build_shared_read_plan(&eligible)?;
            // Avoid 3-kernel launch overhead on short shared prefixes where coalescing doesn't pay
            // for the extra shared + combine dispatches (~4K shared tokens on KIVI, ~1K on fp16/KV8).
            let min_pages = if env_flag("INK_FORCE_SHARED_BATCH") { 2 } else if self.full_fmt.is_kivi() { 128 } else { 32 };
            if plan.descs.len() < min_pages { return None; }
            plan
        };
        // Upload `SharedPageDesc` array to `shared_read_buf`.
        let need_bytes = (plan.descs.len() * std::mem::size_of::<SharedPageDesc>()).max(64);
        {
            let mut sbuf = self.shared_read_buf.borrow_mut();
            if sbuf.as_ref().map_or(true, |b| b.length() < need_bytes) {
                *sbuf = Some(self.gpu.buffer_host(need_bytes.next_power_of_two()));
            }
            sbuf.as_ref().unwrap().write_range(0, &plan.descs);
        }
        // Write each participating stream's private logical pages into its decode full-attention list slot.
        let stride = self.list_stride();
        let ps_buf = self.page_sets.as_ref().expect("shared read grouping without page_sets");
        for (&(_, seq, _), priv_list) in plan.members.iter().zip(&plan.priv_pages) {
            let list_slot = self.page_set_slot(seq, 1, true);
            ps_buf.write_range(list_slot * stride * 4, priv_list);
        }
        Some(plan)
    }

    /// Dispatch multi-query shared-PID attention over `plan.descs`, followed by each stream's private
    /// pages (+ own tail row write / conv update) and one batched combine.
    #[allow(clippy::too_many_arguments)]
    fn attn_batch_shared_group(
        &self, e: &Enc, d: &BatchDec, plan: &SharedReadPlan, base: AttnArgs,
        n_pages: u32, slot_i: u32, pt_wrap: u32, pt_base: u32, pt_stride: u32,
    ) {
        let use_kivi = self.slot_kivi(false);
        let kivi_cfg = if use_kivi { 2u32 | (self.kivi_bits(false) << 2) } else { 0u32 };
        let ntok_s = plan.members.len();
        let stride = self.list_stride();
        let mut sa = SharedAttnBArgs {
            a: base,
            n_pages,
            slot: slot_i,
            ntok: ntok_s as u32,
            tstride: d.stride as u32,
            n_desc: plan.descs.len() as u32,
            pps: plan.pps as u32,
            kivi_cfg,
            pad: 0,
            slice: [0; 8],
            pos: [0; 8],
            total_nsplit: [0; 8],
            tau: [0.0; 8],
        };
        let mut priv_toks: Vec<AttnTok> = Vec::with_capacity(ntok_s);
        let max_priv_sp = (BATCH_MAX_SPLIT - plan.shared_splits).min(16).max(1);
        for (qb, (&(b, seq, pos), priv_list)) in plan.members.iter().zip(&plan.priv_pages).enumerate() {
            let tau = 1.0 + self.log_alpha * (((pos + 1) as f32 / self.log_floor).max(1.0)).ln();
            let n_priv = priv_list.len();
            let pps_p = n_priv.div_ceil(max_priv_sp).max(1);
            let priv_splits = n_priv.div_ceil(pps_p);
            let total_nsplit = plan.shared_splits + priv_splits;
            sa.slice[qb] = b as u32;
            sa.pos[qb] = pos as u32;
            sa.total_nsplit[qb] = total_nsplit as u32;
            sa.tau[qb] = tau;
            let sel_off = (self.page_set_slot(seq, 1, true) * stride) as u32;
            priv_toks.push(AttnTok {
                pos: pos as u32,
                nkeys: (n_priv * crate::paged::KV_BLK) as u32,
                first_pos: 0,
                kps: (pps_p * crate::paged::KV_BLK) as u32,
                nsplit: total_nsplit as u32,
                sp0: plan.shared_splits as u32,
                tau,
                par: (((seq as u32) + 1) << 8) | ((pos & 1) as u32),
                sel_off,
                slice: b as u32,
            });
        }
        // 1. Multi-query shared-PID splits [0 .. plan.shared_splits): 1x KV read + dequant per pid.
        {
            let sbuf = self.shared_read_buf.borrow();
            e.buf(sbuf.as_ref().unwrap(), 0, 8);
            let kname = if use_kivi { "k_attn_paged_kivi_shared_b" }
                        else { "k_attn_paged_shared_b" };
            self.go(e, C_ATTN, kname, &sa, (plan.shared_splits, NKV, 1), ntok_s * 32);
        }
        // Restore parity page tables on slots 8 & 9 for private splits.
        {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("paged decode without a pool");
            e.buf(&p.tables[0], 0, 8);
            e.buf(&p.tables[1], 0, 9);
        }
        // 2. Private pages + tail row write [plan.shared_splits .. total_nsplit), skipping inline combine.
        self.attn_batch_group(e, d, &priv_toks, true, true, base, n_pages, slot_i, pt_wrap, pt_base, pt_stride, false);
        // 3. Atomic-free batched split-K combine across shared + private splits.
        self.go(e, C_COMB, "k_attn_shared_combine_b", &sa, (NH, ntok_s, 1), 32);
    }

    /// One attention dispatch over a packed reader group: the contiguous instantiation, or the listed
    /// one reading the group's page sets from slot 10 (`sel_off` pages in per token). The layer's pool
    /// and both parity tables are bound by the caller (slots 3, 8, 9).
    #[allow(clippy::too_many_arguments)]
    fn attn_batch_group(&self, e: &Enc, d: &BatchDec, group: &[AttnTok], listed: bool, defer_combine: bool, base: AttnArgs,
                        n_pages: u32, slot_i: u32, pt_wrap: u32, pt_base: u32, pt_stride: u32, swa: bool) {
        let Some(maxsplit) = group.iter().map(|t| (t.nsplit - t.sp0) as usize).max() else { return };
        let use_kivi = self.slot_kivi(swa);
        let mut a = base;
        if defer_combine { a.pad = 1; }
        let (hot_desc_lo, hot_desc_hi) = if !swa && listed && !self.in_cd_tail.get() { self.hot_cache_desc_ptr() } else { (0, 0) };
        let (tok_ptr_lo, tok_ptr_hi) = if group.len() > 8 {
            let ring_cap = d.attn_tok_ring.length() / std::mem::size_of::<AttnTok>();
            assert!(group.len() <= ring_cap, "attn_batch_group len {} > ring cap {ring_cap}", group.len());
            let mut cur = d.attn_tok_cur.get();
            if cur + group.len() > ring_cap { cur = 0; }
            d.attn_tok_cur.set(cur + group.len());
            let byte_off = cur * std::mem::size_of::<AttnTok>();
            d.attn_tok_ring.write_range(byte_off, group);
            let p = (d.attn_tok_ring.dev_ptr() as u64) + (byte_off as u64);
            (p as u32, (p >> 32) as u32)
        } else {
            (0, 0)
        };
        let (stein_base_lo, stein_base_hi, stein_list_stride) = if !swa && listed { self.stein_tok_base_ptr() } else { (0, 0, 0) };
        let mut ba = PagedAttnBArgs { pa: PagedAttnArgs { a, n_pages, slot: slot_i, pt_wrap, pad: 0, local_n: 0, local_idx: 0, local_row_bytes: 0, hot_desc_lo, hot_desc_hi, stein_lo: 0, stein_hi: 0 },
                                       ntok: group.len() as u32, tstride: d.stride as u32, cs_stride: self.active_cs_stride(),
                                       pt_base, pt_stride, tok: [AttnTok::default(); 8], tok_ptr_lo, tok_ptr_hi,
                                       stein_base_lo, stein_base_hi, stein_list_stride, stein_pad: 0 };
        if group.len() <= 8 {
            ba.tok[..group.len()].copy_from_slice(group);
        }
        if listed {
            // a listed read addresses `nkeys / KV_BLK` pages of the list; both builders emit whole pages
            assert!(group.iter().all(|t| t.nkeys as usize % crate::paged::KV_BLK == 0),
                "a listed read must be a whole number of pages");
            e.buf(self.page_sets.as_ref().expect("listed read without page sets"), 0, 10);
        }
        if use_kivi {
            let n_slots = if swa { self.kv_n_swa as u32 } else { self.kv_n_full as u32 };
            let kb = KiviAttnBArgs { ba, n_slots, kivi_bits: self.kivi_bits(swa), pad0: 0, pad1: 0 };
            let kname = if listed { "k_attn_paged_kivi_listed_b" } else { "k_attn_paged_kivi_b" };
            self.go(e, C_ATTN, kname, &kb, (maxsplit, NKV, group.len()), 128);
        } else {
            let kname = if listed { "k_attn_paged_listed_b" } else { "k_attn_paged_b" };
            self.go(e, C_ATTN, kname, &ba, (maxsplit, NKV, group.len()), 128);
        }
        if listed { e.unbind(10); }
    }

    /// One layer of a batched decode step: the single-token layer with a token axis. The arena offsets
    /// are the single-token `Arena` offsets, relative to each stream's slice.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn layer_batch(&self, e: &Enc, items: &[(usize, usize)], seqs: &[usize], d: &BatchDec, slot: usize, ip: usize, cur: usize, blocks: &mut Vec<usize>,
                   msg: Option<(usize, usize)>, va: &mut VecAlloc, pinned: &[usize], shared_plan: Option<&SharedReadPlan>) -> usize {
        let ntok = items.len();
        self.wide_logits_view.set(None);
        self.done.set(self.done.get() + 1);
        let l = &self.layers[ip];
        let ar = self.ar;
        let ctl = msg.map(|_| &self.loops[ip - LOOP_START]);
        let ro_cd = self.ro_cd_tail.get();
        let cs_slot = if ro_cd { ((slot - LOOP_END) * NCH * 3) as u32 } else { (slot * NCH * 3) as u32 };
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
        self.mv_batch(e, C_QKV, &segs, MvArgs::default(), d, ntok, seqs);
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
            ctr: 0, gate_off: ar.gate, out_off: ar.attn_g, noown: if ro_cd { 2 } else { 0 }, istr: HD as u32, ..Default::default()
        };
        let slot_i = self.slot_kind[slot].1 as u32;
        let use_kivi = self.slot_kivi(l.swa);
        let active_shared = if !l.swa { shared_plan } else { None };
        let shared_mask = active_shared.map_or(0u64, |sp| sp.member_mask);
        let mut cont: Vec<AttnTok> = Vec::with_capacity(ntok);
        let mut listed: Vec<AttnTok> = Vec::with_capacity(ntok);
        let mut hot_reqs: Vec<HotReq> = Vec::new();
        let mut sparse_reqs: Vec<QuestSelectReq> = Vec::new();
        let mut sparse_meta: Vec<(usize, usize, usize)> = Vec::new(); // (listed_idx, seq, pos)
        for (b, &(seq, pos)) in items.iter().enumerate() {
            if (shared_mask >> b) & 1 != 0 { continue; }
            let tau = if l.swa { 1.0 } else { 1.0 + self.log_alpha * (((pos + 1) as f32 / self.log_floor).max(1.0)).ln() };
            let swa_floor = if l.swa { self.swa_min_kpos(seq).min(pos) } else { 0 };
            let first_pos = if l.swa { (pos + 1).saturating_sub(self.swa_win).max(swa_floor) } else { 0 };
            let nkeys = pos + 1 - first_pos;
            // Adaptive split-K at wide B (non-strict): when B>=8, B x NKV already fills 60 CUs,
            // so trimming redundant splits cuts Q/R/sink reloads & split-K partial DRAM traffic 4-8x!
            let no_adapt = strict_parity() || env_flag("INK_NO_ADAPTIVE_SPLIT");
            let kps_for = |nk: usize| -> usize {
                if no_adapt || ntok < 8 {
                    Self::split_kps(nk)
                } else {
                    let sp = (32 / ntok).clamp(1, SPLITS);
                    KPS_CHUNK * nk.div_ceil(KPS_CHUNK * sp).max(nk.div_ceil(KPS_CHUNK * BATCH_MAX_SPLIT))
                }
            };
            let kps = kps_for(nkeys);
            let mut t = AttnTok { pos: pos as u32, nkeys: nkeys as u32, first_pos: first_pos as u32, kps: kps as u32,
                                  nsplit: nkeys.div_ceil(kps) as u32, sp0: 0, tau, par: (((seq as u32) + 1) << 8) | ((pos & 1) as u32),
                                  sel_off: 0, slice: b as u32 };
            let total_pages = pos / crate::paged::KV_BLK + 1;
            let mapped = self.maps_range(seq, kind, first_pos / crate::paged::KV_BLK, pos / crate::paged::KV_BLK);
            // Quest selection composes hole-free with `forget`: collect all sparse streams for this
            // layer and dispatch ONE fused batched `k_e8_score_select_b` launch below.
            if !l.swa && self.sparse_on() && self.sparse_can_select(seq, total_pages) {
                let list_slot = self.page_set_slot(seq, 1, true);
                sparse_reqs.push(QuestSelectReq {
                    seq,
                    list_slot,
                    total_pages,
                    cand_end: None,
                    q_off: (b * d.stride) as u32 + ar.q,
                    q_len: 1,
                    sink_off: (b * d.stride) as u32 + ar.sink,
                    tau,
                    parity: pos & 1,
                    emit_pf: !self.in_cd_tail.get(),
                });
                sparse_meta.push((listed.len(), seq, pos));
                listed.push(t);
            } else if mapped {
                if use_kivi {
                    let nkeys_span = (pos + 1) - (first_pos & !(crate::paged::KV_BLK - 1));
                    let kps_k = kps_for(nkeys_span);
                    t.nkeys = nkeys_span as u32;
                    t.kps = kps_k as u32;
                    t.nsplit = nkeys_span.div_ceil(kps_k) as u32;
                }
                cont.push(t);
            } else {
                // the pages that exist: the stream's context does not cover the whole range
                let slot_ps = self.page_set_slot(seq, kind, true);
                let set = self.page_set_list(seq, kind, first_pos / crate::paged::KV_BLK, pos / crate::paged::KV_BLK, slot_ps);
                if let Some((sel_off, n_set)) = set {
                    // the same keys-per-split geometry over the list: `pps` pages per split
                    let pps = kps.div_ceil(crate::paged::KV_BLK).max(1);
                    t.nkeys = (n_set as usize * crate::paged::KV_BLK) as u32;
                    t.kps = (pps * crate::paged::KV_BLK) as u32;
                    t.nsplit = (n_set as usize).div_ceil(pps) as u32;
                    t.sel_off = sel_off;
                    listed.push(t);
                } else {
                    if use_kivi {
                        let nkeys_span = (pos + 1) - (first_pos & !(crate::paged::KV_BLK - 1));
                        let kps_k = kps_for(nkeys_span);
                        t.nkeys = nkeys_span as u32;
                        t.kps = kps_k as u32;
                        t.nsplit = nkeys_span.div_ceil(kps_k) as u32;
                    }
                    cont.push(t);
                }
            }
        }
        if !sparse_reqs.is_empty() {
            let sel_res = self.sparse_select_batch_gpu(e, slot_i as usize, l.q_clip, &sparse_reqs);
            let list_stride = self.list_stride();
            let sparse_max_sp = if strict_parity() || env_flag("INK_NO_ADAPTIVE_SPLIT") || sparse_reqs.len() < 8 {
                BATCH_MAX_SPLIT
            } else {
                (64 / sparse_reqs.len()).clamp(1, BATCH_MAX_SPLIT)
            };
            for ((listed_idx, seq, pos), (sel_off, n_sel)) in sparse_meta.into_iter().zip(sel_res) {
                hot_reqs.push(HotReq {
                    seq,
                    sel_off,
                    n_sel,
                    sealed_lim: pos / crate::paged::KV_BLK,
                    pf_off: (self.pf_list_slot(seq) * list_stride) as u32,
                    par: pos & 1,
                });
                let (pps, nsp) = crate::sparse::sparse_split_pages(n_sel, sparse_max_sp);
                let t = &mut listed[listed_idx];
                t.first_pos = 0;
                t.nkeys = (n_sel * crate::paged::KV_BLK) as u32;
                t.kps = (pps * crate::paged::KV_BLK) as u32;
                t.nsplit = nsp as u32;
                t.sel_off = sel_off;
            }
        }
        {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("paged decode without a pool");
            e.buf(if l.swa { &p.swa.buf } else { &p.full.buf }, 0, 3);
            e.buf(&p.tables[0], 0, 8);
            e.buf(&p.tables[1], 0, 9);
        }
        if let Some(sp) = active_shared {
            self.attn_batch_shared_group(e, d, sp, base, n_pages, slot_i, pt_wrap, pt_base, pt_stride);
        }
        if !l.swa && !hot_reqs.is_empty() && !self.in_cd_tail.get() {
            self.hot_cache_sync_and_prefetch(slot_i as usize, &hot_reqs);
        }
        self.attn_batch_group(e, d, &cont, false, false, base, n_pages, slot_i, pt_wrap, pt_base, pt_stride, l.swa);
        self.attn_batch_group(e, d, &listed, true, false, base, n_pages, slot_i, pt_wrap, pt_base, pt_stride, l.swa);
        e.unbind(8);
        e.unbind(9);

        // ---- output projection + post-conv (+ residual unless this layer starts a new block)
        let block_start = ip % BLOCK == 0;
        let mut live: Vec<usize> = blocks.clone(); live.push(cur); live.extend_from_slice(pinned);
        let mid = va.alloc(&live);
        let mut so = Self::seg(&l.wo, ar.attn_g, Arena::vec(mid));
        so.epi = if ro_cd { 3 } else { 1 }; so.res_off = if block_start { -1 } else { Arena::vec(cur) as i32 };
        so.cs_off = cs_slot + (2 * NKV * HD * 3) as u32; so.convw_off = l.attn_post_conv;
        self.mv_batch(e, C_WO, &[so], MvArgs::default(), d, ntok, seqs);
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
        self.mv_batch(e, C_ROUTER, &[Self::seg_pb(l.router, NEXP as u32, E as u32, x_off, ar.rlog)], rpost, d, ntok, seqs);
        if split_router {
            self.eval_qualia_route_soft(e, ip, slot, ar.rlog, d.stride as u32, ntok);
            self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::RouterLogit, ar.rlog, d.stride as u32, ntok, 0);
            self.run_topk_strided(e, ar.rlog, l.exp_bias, sel, d.stride as u32, ntok);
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
            dn_type: l.dn.ty, out_off: Arena::vec(out), res_off: Arena::vec(mid) as i32, cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32,
            convw_off: l.ffn_post_conv,
            pad: [dn_rw, strict_parity() as u32, if ro_cd { 2 } else { 0 }],
        };
        let cpu_side = if ws_acq.is_some() {
            crate::cpu_moe::MoeSide::None
        } else {
            self.cpu_moe.borrow().as_ref()
                .map_or(crate::cpu_moe::MoeSide::None, |c| c.sides(l.gu.off, l.dn.off))
        };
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
        let bma = MoeBArgs { a: ma, ntok: ntok as u32, tstride: d.stride as u32, cs_stride: self.active_cs_stride(),
                             as_off: d.as_off, tiles_off: d.tiles_off, ntiles_off: d.ntiles_off, pad: 0 };
        let ta = TileArgs { ntok: ntok as u32, tstride: d.stride as u32, sel_off: sel, as_off: d.as_off, tiles_off: d.tiles_off,
                            ntiles_off: d.ntiles_off, pad: [0; 2] };
        self.go(e, C_TOPK, "k_moe_tiles_dec_b", &ta, (1, 1, 1), 128);
        let tile_grid_y = (ntok * TOPK).min(NEXP);
        if tiled_moe && l.gu.ty == T_IQ4_XS {
            let qa = MvQuantBArgs {
                nslot: 1, ntok: ntok as u32, tstride: d.stride as u32,
                xq_off: d.xq_off, xd_off: d.xd_off, pad0: 0, pad1: 0, pad2: ntok as u32,
                in_off: [x_off, 0, 0, 0],
                k: [E as u32, 0, 0, 0],
            };
            self.go(e, C_GU, "k_mv_quant_b", &qa, (E / 32, ntok, 1), 32);
            let mut bma_gu = bma;
            bma_gu.a.norm_off = d.xq_off as i32;
            bma_gu.a.ss_off = d.xd_off as i32;
            let gu_k = if ntok > MVB_NT { "k_moe_gu_verify_b8" } else { "k_moe_gu_verify_b" };
            self.go(e, C_GU, gu_k, &bma_gu, (FF / 8, tile_grid_y, 1), 128);
        } else {
            let gu_k = if ntok > MVB_NT { "k_moe_gu_b8" } else { "k_moe_gu_b" };
            self.go(e, C_GU, gu_k, &bma, (FF / 4, tile_grid_y, 1), 128);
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
            self.go(e, C_DOWN, dn_k, &bma_dn, (E / 16, tile_grid_y, 1), 128);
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
                    pad: Self::pack_seq_map4(&seqs[c0..c0 + cn]),
                    ..bma
                };
                self.go(e, C_DOWN, "k_moe_down_b", &bma_c, ((E as u32 / dn_rw / 4) as usize, cn, 1), 128);
            }
            if ntok > MVB_NT { e.buf(&d.buf, 0, 2); }
        }
        }
        if let Some((slot_idx, _, _)) = ws_acq {
            self.wstream_release(e, ip, slot_idx, !self.in_cd_tail.get() || ro_cd);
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
        if let Some(ws) = self.weight_stream.as_ref() { ws.invalidate(); }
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

    /// Snapshot `.qualia` `QualiaGates::vals_buf` (`(n_gates, cap, vals)`) after CB #1 completes.
    /// Returns `None` if no GPU `vals_buf` gates (`RouteSoft`/`CtrlProbe`/`ResProbe`) are loaded.
    pub(super) fn read_qualia_gates(&self) -> Option<(usize, usize, Vec<f32>)> {
        let qg_ref = self.qualia_gates.borrow();
        let qg = qg_ref.as_ref()?;
        if qg.route_soft_mask == 0 && qg.ctrl_probe_mask == 0 && qg.res_probe_mask == 0 {
            return None;
        }
        let ng = qg.entries.len();
        let cap = qg.vals_cap_tok.get();
        let vals = qg.vals_buf.borrow().read_range::<f32>(0, ng * cap);
        Some((ng, cap, vals))
    }

    /// Write compacted `.qualia` gate rows from a CB #1 snapshot `saved` (`src_idxs[j]` -> `j`).
    pub(super) fn write_qualia_gates_compacted(&self, saved: &(usize, usize, Vec<f32>), src_idxs: &[usize]) {
        let qg_ref = self.qualia_gates.borrow();
        let Some(qg) = qg_ref.as_ref() else { return };
        let &(ng, cap, ref vals) = saved;
        let mut out = vals.clone();
        for g in 0..ng {
            let base = g * cap;
            for (j, &orig_idx) in src_idxs.iter().enumerate() {
                if j < cap && orig_idx < cap {
                    out[base + j] = vals[base + orig_idx];
                }
            }
        }
        qg.vals_buf.borrow().write_range(0, &out);
    }

    /// Compact `.qualia` `QualiaGates::vals_buf` from original token indices `src_idxs[j]` -> `j`
    /// after CB #1 completes so compacted Lazy LoopCD CB #2 (`L18..L23`) reads each active stream's
    /// own gate value (e.g. `gigainkling_v2` `ex23`/`ex35` and `gigainkling_v2_swarm` `ex11` -> `L23`).
    pub(super) fn compact_qualia_gates(&self, src_idxs: &[usize]) {
        if src_idxs.iter().enumerate().all(|(j, &b)| j == b) {
            return;
        }
        if let Some(saved) = self.read_qualia_gates() {
            self.write_qualia_gates_compacted(&saved, src_idxs);
        }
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
        assert!(items.len() <= MAX_BATCH, "k_think_upd supports up to {MAX_BATCH} streams");
        let mut a = ThinkUpdArgs {
            ntok: items.len() as u32,
            tok_open,
            n_close: self.tok_think_close.len().min(12) as u32,
            pad: 0,
            tok_idx: [0; 64],
            seq_id: [0; 64],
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

    /// True when the active probe collector asks for `(tap, exec)` (`false` in production).
    #[inline]
    pub(super) fn probe_wants(&self, tap: &str, exec: usize) -> bool {
        self.probe.borrow().as_ref().is_some_and(|p| p.wants(tap, exec))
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
        let (src_off, rows) = if p.last_only && rows > 1 {
            (src_off + (rows - 1) as u32 * row_stride, 1usize)
        } else {
            (src_off, rows)
        };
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
        let cap = self.chunk.max(crate::specdec::SPEC_MAX_VERIFY_WIDE).max(MAX_BATCH);
        let ds = crate::dspark::DsparkEngine::load_ex(path, &self.gpu, self.max_ctx, self.n_vocab, max_draft, self.streams, self.kv_host);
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
        let hist_cap = crate::specdec::SPEC_MAX_VERIFY;
        let cs_pre = self.gpu.buffer(self.streams * N_SLOT * NCH * 3 * 4);
        let hist = self.gpu.buffer(N_SLOT * hist_cap * NCH * 4);
        *self.spec.borrow_mut() = Some(SpecScratch { cs_pre, hist, hist_cap, last_hist_stride: hist_cap, cs_l0: None });
    }

    /// Ensure `SpecScratch::hist` holds at least `cap` verify token slices across all 48 slots.
    pub(super) fn ensure_spec_hist_cap(&self, cap: usize) -> usize {
        self.ensure_spec_scratch();
        let mut sp = self.spec.borrow_mut();
        let s = sp.as_mut().unwrap();
        if cap > s.hist_cap {
            let new_cap = cap.max(crate::specdec::SPEC_MAX_VERIFY).next_power_of_two().min(crate::specdec::SPEC_MAX_VERIFY_WIDE);
            let new_cap = new_cap.max(cap);
            self.gpu.sync();
            // Free the old slab BEFORE allocating the larger one to avoid transient 2x peak VRAM.
            s.hist = self.gpu.buffer(16);
            s.hist = self.gpu.buffer(N_SLOT * new_cap * NCH * 4);
            s.hist_cap = new_cap;
        }
        s.last_hist_stride = s.hist_cap;
        s.hist_cap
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

/// Minimum shared complete full-attention pages required before switching a batch group onto the
/// multi-query shared-PID coalesced attention path.
const MIN_SHARED_BATCH_PAGES: usize = 2;

/// Host-side plan for multi-query shared-PID batched decode attention.
pub(super) struct SharedReadPlan {
    /// Participating batch members `(slice_idx, seq, pos)` (only streams sharing >= 1 page).
    pub(super) members: Vec<(usize, usize, usize)>,
    /// Physical pages shared by >= 2 participating streams, sorted by `(min_lp, pid, occ)`.
    pub(super) descs: Vec<SharedPageDesc>,
    pub(super) shared_splits: usize,
    pub(super) pps: usize,
    /// Per-member ascending private logical pages, always ending with `pos / KV_BLK`.
    pub(super) priv_pages: Vec<Vec<u32>>,
    /// Bitmask of batch slices `0..items.len()` handled by this plan.
    pub(super) member_mask: u64,
}

/// Partition eligible batch streams' complete full-attention pages into shared physical pages
/// (`>= 2` streams read the same `(pid, occurrence_rank)`) and per-stream private pages (+ tail).
/// Every mapped logical page `0..=pos/KV_BLK` of every participating stream appears in either
/// `descs` or `priv_pages[qb]` exactly once.
pub(super) fn build_shared_read_plan(eligible: &[(usize, usize, usize, &[u32])]) -> Option<SharedReadPlan> {
    use std::collections::HashMap;
    if eligible.len() < 2 { return None; }

    // Map `(pid, occ_rank)` -> list of `(elig_idx, logical_page)`.
    let mut occ_map: HashMap<(u32, u32), Vec<(usize, u32)>> = HashMap::new();
    for (ei, &(_, _, pos, entries)) in eligible.iter().enumerate() {
        let complete = (pos / crate::paged::KV_BLK).min(entries.len());
        let mut seen_in_stream: HashMap<u32, u32> = HashMap::new();
        for lp in 0..complete {
            let pid = entries[lp];
            if pid == crate::paged::INVALID { continue; }
            let rank = seen_in_stream.entry(pid).or_insert(0);
            let r = *rank;
            *rank += 1;
            occ_map.entry((pid, r)).or_default().push((ei, lp as u32));
        }
    }

    let mut shared_entries: Vec<(u32, u32, u32, Vec<(usize, u32)>)> = occ_map
        .into_iter()
        .filter(|(_, readers)| readers.len() >= 2)
        .map(|((pid, rank), readers)| {
            let min_lp = readers.iter().map(|&(_, lp)| lp).min().unwrap_or(0);
            (min_lp, pid, rank, readers)
        })
        .collect();
    if shared_entries.len() < MIN_SHARED_BATCH_PAGES {
        return None;
    }
    shared_entries.sort_unstable_by_key(|&(min_lp, pid, rank, _)| (min_lp, pid, rank));

    // Only include streams that actually attend at least one shared page.
    let mut active_flag = vec![false; eligible.len()];
    for (_, _, _, readers) in &shared_entries {
        for &(ei, _) in readers { active_flag[ei] = true; }
    }
    let mut members: Vec<(usize, usize, usize)> = Vec::new();
    let mut ei_to_qb: Vec<Option<usize>> = vec![None; eligible.len()];
    let mut member_mask = 0u64;
    for (ei, &(b, seq, pos, _)) in eligible.iter().enumerate() {
        if active_flag[ei] {
            let qb = members.len();
            assert!(qb < MVB_MAX_NT, "shared read group exceeds MVB_MAX_NT");
            ei_to_qb[ei] = Some(qb);
            members.push((b, seq, pos));
            member_mask |= 1u64 << b;
        }
    }
    if members.len() < 2 { return None; }

    let mut descs = Vec::with_capacity(shared_entries.len());
    let mut covered: Vec<std::collections::HashSet<u32>> = vec![Default::default(); members.len()];
    for (_, pid, _, readers) in &shared_entries {
        let mut mask = 0u32;
        let mut lpage = [u32::MAX; 8];
        for &(ei, lp) in readers {
            let qb = ei_to_qb[ei].unwrap();
            mask |= 1u32 << qb;
            lpage[qb] = lp;
            covered[qb].insert(lp);
        }
        descs.push(SharedPageDesc { pid: *pid, mask, lpage });
    }

    let mut priv_pages: Vec<Vec<u32>> = Vec::with_capacity(members.len());
    for (ei, &(_, _, pos, entries)) in eligible.iter().enumerate() {
        let Some(qb) = ei_to_qb[ei] else { continue };
        let tail_lp = (pos / crate::paged::KV_BLK) as u32;
        let complete = (pos / crate::paged::KV_BLK).min(entries.len());
        let mut pp = Vec::new();
        for lp in 0..complete {
            let pid = entries[lp];
            if pid == crate::paged::INVALID { continue; }
            let lp32 = lp as u32;
            if !covered[qb].contains(&lp32) {
                pp.push(lp32);
            }
        }
        pp.push(tail_lp);
        priv_pages.push(pp);
    }

    let max_shared_sp = (BATCH_MAX_SPLIT * 3 / 4).min(48);
    let pps = descs.len().div_ceil(max_shared_sp).max(1);
    let shared_splits = descs.len().div_ceil(pps);
    Some(SharedReadPlan { members, descs, shared_splits, pps, priv_pages, member_mask })
}

#[cfg(test)]
mod shared_read_tests {
    use super::*;
    use crate::paged::{INVALID, KV_BLK};

    #[test]
    fn no_shared_pages_returns_none() {
        let t0 = [10, 11, 12, 13];
        let t1 = [20, 21, 22, 23];
        assert!(build_shared_read_plan(&[(0, 0, 3 * KV_BLK + 5, &t0), (1, 1, 3 * KV_BLK + 2, &t1)]).is_none());
    }

    #[test]
    fn shared_prefix_and_unrelated_stream_partition_cleanly() {
        // Streams 0 and 1 share pids 1, 2, 3 at same or shifted NoPE offsets; stream 2 is unrelated.
        let t0 = [1, 2, 3, 10];
        let t1 = [99, 1, 2, 3, 20];
        let t2 = [50, 51, 52];
        let plan = build_shared_read_plan(&[
            (0, 0, 3 * KV_BLK + 4, &t0),
            (1, 1, 4 * KV_BLK + 7, &t1),
            (2, 2, 2 * KV_BLK + 1, &t2),
        ]).expect("streams 0 & 1 share 3 pages");
        assert_eq!(plan.member_mask, 0b011, "unrelated stream 2 stays out of shared group");
        assert_eq!(plan.members.len(), 2);
        assert_eq!(plan.descs.len(), 3);
        // Every shared pid maps to lp=0,1,2 in stream 0 and lp=1,2,3 in stream 1!
        for (i, d) in plan.descs.iter().enumerate() {
            assert_eq!(d.pid, (i + 1) as u32);
            assert_eq!(d.mask, 0b11);
            assert_eq!(d.lpage[0], i as u32);
            assert_eq!(d.lpage[1], (i + 1) as u32);
        }
        // Stream 0 private = [tail 3]; stream 1 private = [lp 0 (pid 99), tail 4].
        assert_eq!(plan.priv_pages[0], vec![3]);
        assert_eq!(plan.priv_pages[1], vec![0, 4]);
    }

    #[test]
    fn forget_gaps_and_duplicate_gain_mounts_are_exact_partitions() {
        // Both streams mount pid 7 twice (gain=2) and stream 0 forgot logical page 1.
        let t0 = [7, INVALID, 7, 30];
        let t1 = [7, 8, 7, 40];
        let plan = build_shared_read_plan(&[
            (0, 0, 3 * KV_BLK + 1, &t0),
            (1, 1, 3 * KV_BLK + 9, &t1),
        ]).expect("two shared occurrences of pid 7");
        assert_eq!(plan.descs.len(), 2);
        assert_eq!(plan.descs[0].pid, 7);
        assert_eq!(plan.descs[0].lpage[0], 0);
        assert_eq!(plan.descs[0].lpage[1], 0);
        assert_eq!(plan.descs[1].pid, 7);
        assert_eq!(plan.descs[1].lpage[0], 2);
        assert_eq!(plan.descs[1].lpage[1], 2);
        // Forgotten lp 1 never appears in priv_pages[0]; lp 1 (pid 8) stays in priv_pages[1].
        assert_eq!(plan.priv_pages[0], vec![3]);
        assert_eq!(plan.priv_pages[1], vec![1, 3]);
    }
}
