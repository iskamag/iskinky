//! Batched multi-stream decode (MVB_NT<=4), .qualia weight/bias/thinking gating, and DSpark hooks.

use super::*;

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
        // 3 slots of pre-quantized Q8_0 activations (aligned to 64 floats)
        const XQ_MAX: usize = 4096;
        const Q8_SLOTS: usize = 3;
        let xq_off = ((ntiles_off as usize + 4).div_ceil(64) * 64) as u32;
        let xq_floats = (Q8_SLOTS * MVB_MAX_NT * XQ_MAX) / 4;
        let xd_off = xq_off + xq_floats as u32;
        let xd_floats = Q8_SLOTS * MVB_MAX_NT * (XQ_MAX / 32);
        // Expert-grouped verify down-projection partials: [MVB_MAX_NT][TOPK][E] floats (~576 KiB)
        let dn_part_off = ((xd_off as usize + xd_floats).div_ceil(64) * 64) as u32;
        let dn_part_floats = MVB_MAX_NT * TOPK * E;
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

    /// Pack per-token stream slot IDs into one u32 (`seq + 1` in byte `b`; 0 falls back to `b`).
    pub(super) fn pack_seq_map(items: &[(usize, usize)]) -> u32 {
        let mut map = 0u32;
        for (b, &(seq, _)) in items.iter().enumerate() {
            assert!(b < MVB_NT && seq < 255, "seq_map supports up to {MVB_NT} tokens and seq < 255");
            map |= ((seq as u32) + 1) << (b * 8);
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
        cx.e.end();
        cb.commit();
        cb
    }

    /// Batched decode step over an arbitrary active subset of streams `items[b] = (seq, pos)` with
    /// optional per-stream GPU sampling (greedy argmax or GPU top-k/top-p; never pulls full logits
    /// to host). Emitted tokens are written to `TOKS[tok_base(seq) + pos + 1]` and to the compact
    /// trailing slice `read_compact_tokens(items.len())`.
    pub fn step_batch_seqs(&self, items: &[(usize, usize)], logits: bool, sampling: Option<&[BatchSample]>) -> CmdBuf {
        let cb = self.gpu.cmd();
        self.encode_step_batch_seqs(&cb, items, logits, sampling);
        cb.commit();
        cb
    }

    pub fn encode_step_batch_seqs(&self, cb: &CmdBuf, items: &[(usize, usize)], logits: bool, sampling: Option<&[BatchSample]>) {
        assert!(self.paged_decode(), "the batched decode path is the paged path (INK_PAGED_KV=1)");
        assert!(items.len() >= 1 && items.len() <= self.streams,
            "a batched step decodes 1..=streams sequences");
        assert!(items.len() <= MVB_NT, "at most {MVB_NT} streams per batched dispatch");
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
        self.batch_arena(items.len());
        let bd = self.batched.borrow();
        let d = bd.as_ref().unwrap();
        let ntok = items.len();
        let seq_map = Self::pack_seq_map(items);
        let e = Enc::new(cb);
        self.bind_batch(&e, d);
        self.encode_qualia_think_gpu(&e, items);
        // page mappings (+ COW if needed) first: both decode parities end up holding what this step reads
        for &(seq, pos) in items { self.paged_step_prepare(&e, seq, pos); }
        for (b, &(seq, pos)) in items.iter().enumerate() {
            let base = (b * d.stride) as u32;
            let ea = EmbedArgs { emb_lo: self.tok_embd.off as u32, emb_hi: (self.tok_embd.off >> 32) as u32, row_bytes: self.tok_embd.row_bytes,
                                 norm_off: self.tok_norm, out0: base, out1: base,
                                 tok_index: (self.tok_base(seq) + pos) as u32, ty: self.tok_embd.ty, eps: self.eps };
            self.go(&e, C_EMBED, "k_embed", &ea, (1, 1, 1), 256);
        }

        self.done.set(0);
        let mut va = VecAlloc { next: 1, n: N_VEC };
        let mut blocks: Vec<usize> = Vec::new();
        let mut cur = 0usize;
        // --loop-cd: contrast the logits of pass `cd_pass` against the final pass's (0 = off)
        let alpha = self.loop_cd.get();
        let cd_pass = self.loop_cd_pass.get().min(N_PASS - 1);
        let cd = logits && alpha != 0.0;
        for ip in 0..LOOP_START { cur = self.layer_batch(&e, items, seq_map, d, ip, ip, cur, &mut blocks, None, &mut va, &[]); }
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        let mut bank = (0usize, 0usize);
        for pass in 0..N_PASS {
            if pass > 0 { cur = prelude; blocks = prelude_blocks.clone(); }
            let msg = if pass > 0 { Some(bank) } else { None };
            let pinned: Vec<usize> = { let mut p = vec![prelude]; if pass > 0 { p.push(bank.0); p.push(bank.1); } p };
            for ip in LOOP_START..LOOP_END {
                cur = self.layer_batch(&e, items, seq_map, d, slot_of(pass, ip), ip, cur, &mut blocks, msg, &mut va, &pinned);
            }
            bank = (*blocks.get(prelude_blocks.len() + 1).unwrap_or(&0), cur);
            // the snapshot's arena vectors are handed back to the allocator by the next pass, so the
            // contrast tail has to run here, exactly as in the single-stream step
            if cd && pass == cd_pass { self.contrast_logits_batch(&e, items, seq_map, d, cur, &blocks, prelude); }
        }
        for ip in LOOP_END..N_PHYS { cur = self.layer_batch(&e, items, seq_map, d, ip, ip, cur, &mut blocks, None, &mut va, &[]); }

        if logits {
            if cd {
                self.output_mix_batch(&e, cur, &blocks, self.ar.fout, d, ntok);
                self.mv_loopcd_batch(&e, self.ar.fout, self.ar.fout2, self.ar.logits, alpha, d, ntok);
            } else {
                self.output_logits_batch(&e, cur, &blocks, self.ar.logits, d, ntok);
            }
        }
        if let Some(samps) = sampling {
            if logits {
                self.encode_batch_sample(&e, items, samps, d.stride as u32, self.ar.logits, self.ar.amax, Some(self.compact_tok_off() as u32));
            }
        }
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

    /// One stream's logits of the last batched step (test/dev read; a decode loop reads `token_at`).
    pub fn batch_logits(&self, seq: usize) -> Vec<f32> { self.batch_logits_at(seq, self.ar.logits) }
    /// One stream's vector at arena offset `off` of the last batched step.
    pub fn batch_logits_at(&self, seq: usize, off: u32) -> Vec<f32> {
        let bd = self.batched.borrow();
        let d = bd.as_ref().expect("batch_logits before the first batched step");
        assert!(seq < d.ntok, "stream {seq} of {}", d.ntok);
        d.buf.read_range::<f32>((seq * d.stride + off as usize) * 4, self.n_vocab)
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
    pub(super) fn contrast_logits_batch(&self, e: &Enc, items: &[(usize, usize)], seq_map: u32, d: &BatchDec, cur: usize, blocks: &[usize], prelude: usize) {
        let ntok = items.len();
        for (b, &(seq, _)) in items.iter().enumerate() { self.cs_bak_tok(e, seq, b, 0); }
        let (mut early, pinned) = (cur, [prelude]);
        let mut st = blocks.to_vec();
        let mut va = VecAlloc { next: 1, n: N_VEC };
        for ip in LOOP_END..N_PHYS { early = self.layer_batch(e, items, seq_map, d, ip, ip, early, &mut st, None, &mut va, &pinned); }
        self.output_mix_batch(e, early, &st, self.ar.fout2, d, ntok);
        for (b, &(seq, _)) in items.iter().enumerate() { self.cs_bak_tok(e, seq, b, 1); }
    }

    /// `k_mv_b` over every stream: same segment list, one weight fetch per row for all tokens
    pub(super) fn mv_batch(&self, e: &Enc, cls: u32, segs: &[Seg], post: MvArgs, d: &BatchDec, ntok: usize, seq_map: u32) {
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
                let mut qa = MvQuantBArgs {
                    nslot: nslot as u32, ntok: ntok as u32, tstride: d.stride as u32,
                    xq_off: d.xq_off, xd_off: d.xd_off, pad0: 0, pad1: 0, pad2: 0,
                    in_off: [0; 4], k: [0; 4],
                };
                let mut max_nb = 0u32;
                for s in 0..nslot {
                    qa.in_off[s] = slots[s].0;
                    qa.k[s] = slots[s].1;
                    max_nb = max_nb.max(slots[s].1 / 32);
                }
                self.go(e, cls, "k_mv_quant_b", &qa, (max_nb as usize, ntok, nslot), 32);
                let mut a = MvArgs { nseg: segs.len() as u32, eps: self.eps, ..post };
                let mut tg = 0u32;
                for (i, s) in segs.iter().enumerate() {
                    a.seg[i] = *s;
                    a.seg[i].tg_start = tg;
                    a.seg[i].pad[0] = qidx[i];
                    tg += s.nrows.div_ceil(8);
                }
                let q = MvQ8BArgs {
                    b: MvBArgs { a, ntok: ntok as u32, tstride: d.stride as u32, cs_stride: CS_SEQ as u32, pad: seq_map },
                    xq_off: d.xq_off, xd_off: d.xd_off, pad0: 0, pad1: 0,
                };
                let kname = if ntok > MVB_NT { "k_mv_q8_b8" } else { "k_mv_q8_b" };
                self.go(e, cls, kname, &q, (tg as usize, 1, 1), 128);
                return;
            }
        }
        // Zero-LDS F16 fast path (router + loop controller down): 4 rows/WG x 4 waves split-K
        // (4x less FP32 activation L2 traffic & f32->f16 conversion, 64..192 waves across 60 CUs,
        // and 4-way parallel topk_sg in the last workgroup).
        if !strict && !segs.is_empty()
            && segs.iter().all(|s| s.wtype == T_F16 && s.epi == 0 && s.k % 8 == 0)
        {
            let mut a = MvArgs { nseg: segs.len() as u32, eps: self.eps, ..post };
            let mut tg = 0u32;
            for (i, s) in segs.iter().enumerate() {
                a.seg[i] = *s;
                a.seg[i].tg_start = tg;
                tg += s.nrows.div_ceil(4);
            }
            let b = MvBArgs { a, ntok: ntok as u32, tstride: d.stride as u32, cs_stride: CS_SEQ as u32, pad: seq_map };
            let kname = if ntok > MVB_NT { "k_mv_f16_b8" } else { "k_mv_f16_b" };
            self.go(e, cls, kname, &b, (tg as usize, 1, 1), 128);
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
                }
                if ac.post == 1 { ac.sel_off += off; }
            }
            let b = MvBArgs { a: ac, ntok: cn as u32, tstride: d.stride as u32, cs_stride: CS_SEQ as u32, pad: seq_map };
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
    pub(super) fn ctrl_dec_batch(&self, e: &Enc, jobs: &[CtrlJob], d: &BatchDec, ntok: usize) {
        let ar = self.ar;
        let segs: Vec<Seg> = jobs.iter().map(|j| {
            let c = ar.ctrlg.iter().position(|&o| o == j.out_off).unwrap();
            Self::seg_pb(j.d_off, 64, (2 * E) as u32, ar.cat[c], j.out_off)
        }).collect();
        self.mv_batch(e, C_CTRLD, &segs, MvArgs::default(), d, ntok, 0);
        let mut a = CtrlArgs { n_c: jobs.len() as u32, tstride: d.stride as u32, ..Default::default() };
        for (i, j) in jobs.iter().enumerate() { a.job[i] = *j; }
        self.go(e, C_CTRLA, "k_ctrl_apply_f16_b", &a, (E / 32, jobs.len(), ntok), 256);
    }

    /// One layer of a batched decode step: the single-token layer with a token axis. The arena offsets
    /// are the single-token `Arena` offsets, relative to each stream's slice.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn layer_batch(&self, e: &Enc, items: &[(usize, usize)], seq_map: u32, d: &BatchDec, slot: usize, ip: usize, cur: usize, blocks: &mut Vec<usize>,
                   msg: Option<(usize, usize)>, va: &mut VecAlloc, pinned: &[usize]) -> usize {
        let ntok = items.len();
        self.done.set(self.done.get() + 1);
        let l = &self.layers[ip];
        if let Some(c) = self.cpu_moe.borrow().as_ref() {
            assert!(c.sides(l.gu.off, l.dn.off) == crate::cpu_moe::MoeSide::None,
                "layer {ip} has its expert FFN on the host; the batched decode path has no host tier");
        }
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
            self.ctrl_dec_batch(e, &cj, d, ntok);
            xin = ar.cin;
        } else {
            let nn: Vec<i32> = if l.swa { vec![l.attn_norm] } else { norms.to_vec() };
            self.mix_batch(e, C_MIXA, &[self.mix_job(&st, l.attn_res_query, nq, &ar.inp[..nq as usize], &nn)], d, ntok);
            xin = if l.swa { [ar.inp[0]; 3] } else { [ar.inp[0], ar.inp[1], ar.inp[2]] };
        }
        // ---- fused projections (one dispatch over every stream)
        let mut segs = vec![Self::seg(&l.wq, xin[0], ar.q), Self::seg(&l.wgate, xin[0], ar.gate), Self::seg(&l.wrel, xin[0], ar.rel),
                            Self::seg(&l.wsink, xin[0], ar.sink), Self::seg(&l.wk, xin[1], ar.k), Self::seg(&l.wv, xin[2], ar.v)];
        if let (Some(kp), Some(vp)) = (&l.kconvp, &l.vconvp) { segs.push(Self::seg(kp, xin[1], ar.kdyn)); segs.push(Self::seg(vp, xin[2], ar.vdyn)); }
        self.mv_batch(e, C_QKV, &segs, MvArgs::default(), d, ntok, seq_map);

        // ---- paged decode attention, one dispatch over (widest split count, kv groups, streams)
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
        let mut ba = PagedAttnBArgs { pa: PagedAttnArgs { a: base, n_pages, slot: self.slot_kind[slot].1 as u32, pt_wrap, pad: 0 },
                                       ntok: ntok as u32, tstride: d.stride as u32, cs_stride: CS_SEQ as u32, pt_base, pt_stride,
                                       tok: [AttnTok::default(); 8] };
        let mut maxsplit = 1usize;
        for (b, &(seq, pos)) in items.iter().enumerate() {
            let swa_floor = if l.swa { self.swa_min_kpos(seq).min(pos) } else { 0 };
            let first_pos = if l.swa { (pos + 1).saturating_sub(EXT).max(swa_floor) } else { 0 };
            let nkeys = pos + 1 - first_pos;
            let kps = Self::split_kps(nkeys);
            let nsplit = nkeys.div_ceil(kps);
            let tau = if l.swa { 1.0 } else { 1.0 + self.log_alpha * (((pos + 1) as f32 / self.log_floor).max(1.0)).ln() };
            ba.tok[b] = AttnTok { pos: pos as u32, nkeys: nkeys as u32, first_pos: first_pos as u32, kps: kps as u32,
                                  nsplit: nsplit as u32, sp0: 0, tau, par: (((seq as u32) + 1) << 8) | ((pos & 1) as u32) };
            maxsplit = maxsplit.max(nsplit);
        }
        {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("paged decode without a pool");
            e.buf(if l.swa { &p.swa.buf } else { &p.full.buf }, 0, 3);
            e.buf(&p.tables[0], 0, 8);
            e.buf(&p.tables[1], 0, 9);
        }
        let attn_k = if !l.swa && self.kv4 { "k_attn_paged_kv4_b" } else { "k_attn_paged_b" };
        self.go(e, C_ATTN, attn_k, &ba, (maxsplit, NKV, ntok), 128);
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
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::PostAttn, Arena::vec(mid), d.stride as u32, ntok, 0);
        if block_start { blocks.push(cur); }

        // ---- FFN input: depth mix (+ control) -> normalized
        let mut st = blocks.clone(); st.push(mid);
        let x_off = if let Some(lw) = ctl {
            let mut jf = self.mix_job(&st, l.ffn_res_query as i32, 1, &[ar.fin], &[]);
            jf.ncopy[0][0] = ar.cat[3] as i32;
            self.mix_batch(e, C_MIXF, &[jf], d, ntok);
            let job = CtrlJob { u_off: ar.fin, m_off: ar.msg[3], d_off: lw.down[3], out_off: ar.ctrlg[3], gain_off: lw.gain[3],
                                forget_off: lw.forget[3], res_out: ar.finc, ss_off: ar.ssp[3], norm_w: l.ffn_norm as i32, ctr: 11 };
            self.ctrl_dec_batch(e, &[job], d, ntok);
            ar.finc
        } else {
            let jf = self.mix_job(&st, l.ffn_res_query as i32, 1, &[ar.fin], &[l.ffn_norm as i32]);
            self.mix_batch(e, C_MIXF, &[jf], d, ntok);
            ar.fin
        };
        // ---- router with fused per-token top-k
        let sel = ar.sel_log + ((self.done.get() - 1) * 16) as u32;
        let rpost = MvArgs { post: 1, ctr: 12, bias_off: l.exp_bias, sel_off: sel, wscale: self.wscale, ..Default::default() };
        self.mv_batch(e, C_ROUTER, &[Self::seg_pb(l.router, NEXP as u32, E as u32, x_off, ar.rlog)], rpost, d, ntok, seq_map);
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
        // ---- experts: one tile list of the step's (token, slot) assignments, one gate+up per selected
        // expert (its rows fetched once for every token routed to it), then the down projection per token
        let bma = MoeBArgs { a: ma, ntok: ntok as u32, tstride: d.stride as u32, cs_stride: CS_SEQ as u32,
                             as_off: d.as_off, tiles_off: d.tiles_off, ntiles_off: d.ntiles_off, pad: seq_map };
        let ta = TileArgs { ntok: ntok as u32, tstride: d.stride as u32, sel_off: sel, as_off: d.as_off, tiles_off: d.tiles_off,
                            ntiles_off: d.ntiles_off, pad: [0; 2] };
        self.go(e, C_TOPK, "k_moe_tiles_dec_b", &ta, (1, 1, 1), 128);
        self.go(e, C_GU, "k_moe_gu_b", &bma, (FF / 4, ntok * TOPK, 1), 128);
        self.go(e, C_DOWN, "k_moe_down_b", &bma, ((E as u32 / dn_rw / 4) as usize, ntok, 1), 128);
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::PostFfn, Arena::vec(out), d.stride as u32, ntok, 0);
        self.last_out.set(out);
        self.last_mid.set(mid);
        out
    }

    // ======================================================================== lossless speculative verification (batched-decode GEMVs)

    /// Lazily allocate GPU scratch buffers for speculative verification & 48-slot CS rollback.
    /// Apply a `.qualia` ternary weight-edit + static residual-bias cartridge in-place on resident weights.
    /// Non-destructive (never mutates the GGUF on disk); ternary edits run at 0.00 ms runtime overhead.
    pub fn apply_qualia(&self, path: &str) {
        use crate::qualia::{patch_quant_row, QualiaBiases, QualiaFile, TernaryOp, TernaryTarget};
        let t0 = std::time::Instant::now();
        let qf = QualiaFile::load(path).unwrap_or_else(|e| panic!("load .qualia {path}: {e}"));
        let dev_base = self.w.dev_ptr() as u64;
        let dev_end = dev_base + self.w.length() as u64;
        let host_base = self.whost.dev_ptr() as u64;

        let mut n_flip = 0usize;
        let mut n_zero = 0usize;
        for ed in &qf.ternary {
            if ed.op == TernaryOp::Keep { continue; }
            assert!((ed.layer as usize) < N_PHYS, ".qualia layer {} >= {N_PHYS}", ed.layer);
            let l = &self.layers[ed.layer as usize];
            let (qw, is_expert, row_idx): (&QW, bool, usize) = match ed.target {
                TernaryTarget::MoeUp => (&l.gu, true, FF + ed.index as usize),
                TernaryTarget::MoeGate => (&l.gu, true, ed.index as usize),
                TernaryTarget::MoeDown => (&l.dn, true, ed.index as usize),
                TernaryTarget::AttnQ => (&l.wq, false, ed.index as usize),
                TernaryTarget::AttnO => (&l.wo, false, ed.index as usize),
                TernaryTarget::AttnGate => (&l.wgate, false, ed.index as usize),
            };
            assert!(row_idx < qw.rows as usize, ".qualia row {row_idx} >= {} for {:?}", qw.rows, ed.target);
            let (buf, base_off) = if is_expert {
                assert!((ed.expert as usize) < NEXP, ".qualia expert {} >= {NEXP}", ed.expert);
                let exp_off = (ed.expert as usize) * (qw.expert_bytes as usize);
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
            patch_quant_row(&mut row, qw.ty, ed.op)
                .unwrap_or_else(|e| panic!(".qualia patch L{} {:?}: {e}", ed.layer, ed.target));
            buf.write_range(byte_off, &row);
            match ed.op {
                TernaryOp::Flip => n_flip += 1,
                TernaryOp::Zero => n_zero += 1,
                TernaryOp::Keep => {}
            }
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
        self.qualia_ternary.borrow_mut().extend(qf.ternary.iter().copied());
        self.qualia_bias_edits.borrow_mut().extend(qf.biases.iter().cloned());
        let all_biases = self.qualia_bias_edits.borrow();
        let biases = QualiaBiases::build(&self.gpu, &all_biases, E);
        let n_biases = qf.biases.len();
        *self.qualia_biases.borrow_mut() = biases;
        self.gpu.sync();
        let name = std::path::Path::new(path).file_name().and_then(|s| s.to_str()).unwrap_or(path);
        eprintln!(
            "[qualia] loaded {name}: {} ternary ({n_flip} flip, {n_zero} zero), {n_biases} bias(es) in {:.1}ms{}",
            n_flip + n_zero,
            t0.elapsed().as_secs_f64() * 1e3,
            if qf.meta.is_empty() { String::new() } else { format!(" | {}", qf.meta) },
        );
    }

    pub(crate) fn qualia_edits_for_cpu(&self) -> (Vec<crate::qualia::TernaryEdit>, Vec<crate::qualia::BiasEdit>) {
        (self.qualia_ternary.borrow().clone(), self.qualia_bias_edits.borrow().clone())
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
        let pass = if slot < N_PHYS { 0 } else { 1 + (slot - N_PHYS) / (LOOP_END - LOOP_START) };
        let tmode = self.qualia_think_mode.get();
        let tmask = self.qualia_think_mask.get();
        let mut bound8 = false;
        let mut bound9 = false;
        for (bias_off, flags) in b.matching(ip, pass, target) {
            let (mask_lo, mask_hi, kmode) = if (flags & crate::qualia::BIAS_FLAG_THINK_ONLY) != 0 {
                match tmode {
                    0 => continue, // zero thinking tokens -> 0 us overhead!
                    1 => (0u32, 0u32, 0u32), // all tokens in thinking -> unconditional
                    2 => (tmask as u32, (tmask >> 32) as u32, 1u32), // inline 64-bit mask
                    _ => (0u32, 0u32, 2u32), // bitset in slot 9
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
            let a = AddBiasArgs {
                out_off,
                bias_off,
                tstride,
                ntok: ntok as u32,
                dim: E as u32,
                mask_lo,
                mask_hi,
                mode_off: kmode | ((tok_off as u32) << 2),
            };
            self.go(e, C_LOOPCD, "k_add_bias_f32", &a, (E.div_ceil(256), ntok, 1), 256);
        }
        if bound9 { e.unbind(9); }
        if bound8 { e.unbind(8); }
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
