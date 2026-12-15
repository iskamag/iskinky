//! Single-stream decode step, loop-cd contrast tail, GEMV/mix/controller/CPU-MoE dispatch.

use super::*;

impl Engine {
    pub(super) fn bind(&self, e: &Enc) {
        e.buf(&self.w, 0, 0);
        e.buf(&self.pb, 0, 1);
        e.buf(&self.act.borrow(), 0, 2); e.buf(&self.kv_swa.borrow(), 0, 3); e.buf(&self.cs, 0, 4); e.buf(&self.toks, 0, 6);
        e.buf(&self.ctr, 0, 7);
    }

    pub(crate) fn seg(w: &QW, in_off: u32, out_off: u32) -> Seg {
        debug_assert!(matches!(w.ty, T_Q4_K | T_Q6_K | T_Q8_0));
        debug_assert!(w.ty != T_Q8_0 || w.k as usize <= XQ_MAX, "Q8_0 segment K={} over XQ_MAX", w.k);
        Seg { w_lo: w.off as u32, w_hi: (w.off >> 32) as u32, row_bytes: w.row_bytes, wtype: w.ty, nrows: w.rows, k: w.k,
              in_off, in2_off: -1, norm_off: -1, ss_off: -1, ss_n: 0, out_off, ..Default::default() }
    }
    pub(crate) fn seg_pb(off: u32, rows: u32, k: u32, in_off: u32, out_off: u32) -> Seg {
        Seg { w_lo: off, w_hi: 0, row_bytes: k * 2, wtype: T_F16, nrows: rows, k, in_off, in2_off: -1, norm_off: -1, ss_off: -1, ss_n: 0, out_off, ..Default::default() }
    }
    /// Buffer holding `token_embd.weight` (`whost` when host-tiered, `w` when on device).
    #[inline]
    pub(crate) fn tok_embd_buf(&self) -> &Buf {
        if self.tok_embd_host { &self.whost } else { &self.w }
    }

    #[inline]
    pub(super) fn go<T>(&self, e: &Enc, cls: u32, pso: &str, args: &T, grid: (usize, usize, usize), tg: usize) {
        if self.skip.get() & (1 << cls) != 0 { return; }
        let host_emb = cls == C_EMBED && self.tok_embd_host;
        if host_emb { e.buf(&self.whost, 0, 0); }
        e.pso(&self.gpu.pso(pso));
        e.bytes(args, 5);
        e.dispatch(grid, tg);
        if host_emb { e.buf(&self.w, 0, 0); }
        e.barrier();
    }
    pub(super) fn mv(&self, e: &Enc, cls: u32, segs: &[Seg]) { self.mv_post(e, cls, segs, MvArgs::default()); }
    pub(super) fn mv_post(&self, e: &Enc, cls: u32, segs: &[Seg], post: MvArgs) { self.mv_post_mix(e, cls, segs, post, None); }
    /// `mix`: run the layer's FFN mix on block 0 of this launch (`k_mv_mix`, 768 threads) instead of a `k_mix`
    /// dispatch of its own; the mix job sits in `__b3` (`MvArgs.pad != 0`). Same numerics, one launch fewer.
    /// Opt-in (`INK_FUSE_MIX`): the two dispatches are already serialised, so this only saves the launch gap.
    pub(super) fn mv_post_mix(&self, e: &Enc, cls: u32, segs: &[Seg], post: MvArgs, mix: Option<&MixJob>) {
        let mut a = MvArgs { nseg: segs.len() as u32, eps: self.eps, ..post };
        let mut tg = 0u32;
        let strict = strict_parity();
        // k_mix_impl needs 24 waves, so a fused launch is 768 threads throughout; hip_dec.hip maps the matvec
        // with 4 waves per workgroup (the rest idle), keeping block 0's post-mix share at 1/grid
        if mix.is_some() { a.pad = 1; }
        for (i, s) in segs.iter().enumerate() {
            a.seg[i] = *s;
            a.seg[i].tg_start = tg;
            // rows per wave (hip_dec.hip): a Q8_0 segment stages its activation vector as int8 once per
            // workgroup, so it wants more rows per wave than the Q4_K segments; a short segment wants enough
            // workgroups to fill the card. All measured on the IQ4_XS file (4 wins over 2 and 8).
            let nr: u32 = if strict { 8 }
                else if s.wtype == T_Q8_0 || s.wtype == T_F16 { 4 }
                else if s.nrows >= 16384 { 8 }
                else { 2 };
            a.seg[i].pad[0] = if strict { 0 } else { nr };      // 0 = the kernel's default (8)
            tg += s.nrows.div_ceil(4 * nr);
        }
        if let Some(j) = mix { e.bytes_slice(std::slice::from_ref(j), 3); }
        self.go(e, cls, if mix.is_some() { "k_mv_mix" } else { "k_mv" }, &a, (tg as usize, 1, 1), if mix.is_some() { 768 } else { 128 });
    }
    pub(super) fn mix(&self, e: &Enc, cls: u32, jobs: &[MixJob]) { self.mix_t(e, cls, jobs, 1); }
    pub(super) fn mix_t(&self, e: &Enc, cls: u32, jobs: &[MixJob], t: usize) {
        if self.skip.get() & (1 << cls) != 0 { return; }
        // `k_mix` (decode) only writes fp32 outputs; fp16 prefill jobs (`hout` / `hcopy` / `nof32`)
        // must always run through `k_mix_b_*`, even for single-token chunks (`t == 1`).
        let need_fp16 = jobs.iter().any(|j| {
            j.nof32 != 0
                || j.hout.iter().any(|&h| h >= 0)
                || j.hcopy.iter().flatten().any(|&h| h >= 0)
        });
        if t > 1 || need_fp16 {
            // independent jobs run concurrently (no barrier between them)
            for j in jobs {
                let j = MixJob { ntok: t as u32, ..*j };
                let name = if j.q_off < 0 { "k_mix_b_id".to_string() } else { format!("k_mix_b_{}_{}", j.n_s, j.n_q) };
                e.pso(&self.gpu.pso(&name));
                e.bytes(&j, 5);
                if t <= 64 { e.dispatch((t, 1, 1), 32); } else { e.dispatch((t.div_ceil(4), 1, 1), 128); }
            }
            e.barrier();
            return;
        }
        e.pso(&self.gpu.pso("k_mix"));
        e.bytes_slice(jobs, 5);
        e.dispatch((jobs.len(), t, 1), 768);
        e.barrier();
    }
    pub(super) fn mix_job(&self, states: &[usize], q_off: i32, n_q: u32, outs: &[u32], norms: &[i32]) -> MixJob {
        let offs: Vec<u32> = states.iter().map(|&s| Arena::vec(s)).collect();
        self.mix_job_off(&offs, q_off, n_q, outs, norms, 0)
    }
    pub(crate) fn mix_job_off(&self, states: &[u32], q_off: i32, n_q: u32, outs: &[u32], norms: &[i32], tstride: u32) -> MixJob {
        let mut j = MixJob { n_s: states.len() as u32, n_q, q_off, eps: self.eps, tstride, ..Default::default() };
        // k_mix_b's generated grid (hip/gen.py EXTRA_INSTS) is sized to this bound for inkling2_loop
        assert!(states.len() <= 5, "depth-mix sources {} exceed the k_mix_b grid", states.len());
        for (i, &s) in states.iter().enumerate() { j.s_off[i] = s; }
        for i in 0..4 { j.norm_off[i] = -1; j.ncopy[i] = [-1; 3]; j.hcopy[i] = [-1; 3]; j.hout[i] = -1; }
        j.hstride = (2 * E) as u32;
        for (i, &o) in outs.iter().enumerate() { j.out_off[i] = o; }
        for (i, &n) in norms.iter().enumerate() { j.norm_off[i] = n; }
        j
    }
    /// loop controllers, then RMSNorm of each controlled vector (norm weight w, written to out)
    /// decode loop controllers: g = D.cat[j] (fp16 matvec on the mix kernel's normalized copies), then gain/forget apply
    /// with the RMSNorm fused into the last threadgroup of each controller
    /// `mix`: fuse this layer's FFN mix into the controller matvec (see `mv_post_mix`)
    pub(super) fn ctrl_dec(&self, e: &Enc, ip: usize, slot: usize, jobs: &[CtrlJob], mix: Option<&MixJob>) {
        let ar = self.ar;
        let ctrls: Vec<usize> = jobs.iter().map(|j| ar.ctrlg.iter().position(|&o| o == j.out_off).unwrap()).collect();
        for (j, &c) in jobs.iter().zip(&ctrls) {
            self.apply_qualia_ctrl_scale(e, ip, slot, c, j.m_off, ar.cat[c] + E as u32, 0, 1);
        }
        let segs: Vec<Seg> = jobs.iter().zip(&ctrls).map(|(j, &c)| {
            Self::seg_pb(j.d_off, 64, (2 * E) as u32, ar.cat[c], j.out_off)
        }).collect();
        self.mv_post_mix(e, C_CTRLD, &segs, MvArgs::default(), mix);
        let exec = crate::qualia::exec_of(ip, crate::qualia::slot_to_pass(slot));
        let in_cd = self.in_cd_tail.get();
        for (j, &c) in jobs.iter().zip(&ctrls) {
            self.apply_qualia_ctrl_bias(e, ip, slot, c, j.out_off, 0, 1, 0);
            self.eval_qualia_ctrl_probe(e, ip, slot, c, j.out_off, 0, 1);
            if !in_cd {
                if c == 3 { self.record_probe_tap(e, "ctrl_g", exec, j.out_off, 64); }
                let cname = ["ctrl_g0", "ctrl_g1", "ctrl_g2", "ctrl_g3"][c];
                self.record_probe_tap(e, cname, exec, j.out_off, 64);
            }
        }
        let mut a = CtrlArgs { n_c: jobs.len() as u32, ..Default::default() };
        for (i, j) in jobs.iter().enumerate() { a.job[i] = *j; }
        self.go(e, C_CTRLA, "k_ctrl_apply_f16", &a, (E / 32, jobs.len(), 1), 256);
    }

    /// Encode one full decode step for token at `pos` (input token read from toks[pos]).
    /// If `logits` is set, also computes lm_head and writes argmax to toks[pos+1].
    pub fn encode_step(&self, cb: &CmdBuf, pos: usize, logits: bool, argmax: bool) { self.encode_step_on(0, cb, pos, logits, argmax) }
    pub fn encode_step_on(&self, seq: usize, cb: &CmdBuf, pos: usize, logits: bool, argmax: bool) {
        assert!(!self.tier_on(), "with the disk tier a step spans several command buffers: use step()");
        assert!(pos < self.kv_capacity(), "K/V capacity: call reserve() first");
        let mut cx = Cx { e: Enc::new(cb), cb: None };
        self.encode_step_cx(&mut cx, seq, pos, logits, argmax);
        cx.e.end();
    }

    /// Single-token draft step skipping Loop 1 (`Prelude -> Loop 0 -> Loop 2 -> Tail`, no loopcd).
    /// Feeds Loop 0's `bank0` directly into Pass 2's KV/CS slots (`slot_of(2, ip)`).
    pub fn step_loop0_to_loop2_on(&self, seq: usize, pos: usize) -> u32 {
        assert!(self.loop_kv.pass0_owns_all(),
                "step_loop0_to_loop2_on needs pass 0 to own its rows (INK_LOOP_KV=l02 or per_loop)");
        assert!(self.paged_decode(), "step_loop0_to_loop2_on requires paged KV");
        let cb = self.gpu.cmd();
        let mut cx = Cx { e: Enc::new(&cb), cb: None };
        let e = &cx.e;
        self.bind(e);
        let _ws_guard = self.wstream_begin(1);
        self.encode_qualia_think_gpu(e, &[(seq, pos)]);
        self.paged_step_prepare(e, seq, pos);
        let ar = self.ar;
        let ea = EmbedArgs { emb_lo: self.tok_embd.off as u32, emb_hi: (self.tok_embd.off >> 32) as u32, row_bytes: self.tok_embd.row_bytes,
                             norm_off: self.tok_norm, out0: Arena::vec(0), out1: Arena::vec(0),
                             tok_index: (self.tok_base(seq) + pos) as u32, ty: self.tok_embd.ty, eps: self.eps };
        self.go(e, C_EMBED, "k_embed", &ea, (1, 1, 1), 256);

        self.done.set(0);
        let mut va = VecAlloc { next: 1, n: N_VEC };
        let mut blocks: Vec<usize> = Vec::new();
        let mut cur = 0usize;
        for ip in 0..LOOP_START { cur = self.layer(&mut cx, seq, pos, ip, ip, cur, &mut blocks, None, &mut va, &[]); }
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        // Loop 0 (slots 6..18)
        let pinned0 = [prelude];
        for ip in LOOP_START..LOOP_END {
            cur = self.layer(&mut cx, seq, pos, slot_of(0, ip), ip, cur, &mut blocks, None, &mut va, &pinned0);
        }
        let bank0 = (*blocks.get(prelude_blocks.len() + 1).unwrap_or(&0), cur);
        // Loop 2 directly (skip Loop 1; reuse Pass 2's real KV history in slots 30..42)
        cur = prelude;
        blocks = prelude_blocks;
        let pinned2 = [prelude, bank0.0, bank0.1];
        for ip in LOOP_START..LOOP_END {
            cur = self.layer(&mut cx, seq, pos, slot_of(2, ip), ip, cur, &mut blocks, Some(bank0), &mut va, &pinned2);
        }
        for ip in LOOP_END..N_PHYS { cur = self.layer(&mut cx, seq, pos, ip, ip, cur, &mut blocks, None, &mut va, &[]); }
        if self.any_kivi() && self.kivi_tail_pos0_override.get().is_none() && (pos + 1) % crate::paged::KV_BLK == 0 {
            self.kivi_seal_tail_on(&cx.e, seq, pos / crate::paged::KV_BLK, 0, pos & 1);
        }
        let e = &cx.e;
        self.output_logits(e, cur, &blocks, ar.logits);
        let nparts = 128u32;
        let am = ArgmaxArgs { logits_off: ar.logits, n: self.n_vocab as u32, part_off: ar.amax, nparts,
                              out_index: (self.tok_base(seq) + pos + 1) as u32, pad: [0; 3] };
        self.go(e, C_ARGMAX, "k_argmax1", &am, (nparts as usize, 1, 1), 1024);
        self.go(e, C_ARGMAX, "k_argmax2", &am, (1, 1, 1), 32);
        cx.e.end();
        cb.commit();
        cb.waitUntilCompleted();
        self.token_at_on(seq, pos + 1)
    }

    /// Single-pass `l2t` probe (`Prelude -> 1 loop pass using Pass 2's KV slots 30..42 -> Tail`, 24L total).
    /// When `self_msg` is true, passes `Some((prelude_blocks[0], prelude))` through the loop controllers;
    /// when false, runs with `msg = None` directly into Pass 2's KV/CS slots.
    pub fn step_l2t_on(&self, seq: usize, pos: usize, self_msg: bool) -> u32 {
        assert!(self.paged_decode(), "step_l2t_on requires paged KV");
        let cb = self.gpu.cmd();
        let mut cx = Cx { e: Enc::new(&cb), cb: None };
        let e = &cx.e;
        self.bind(e);
        let _ws_guard = self.wstream_begin(1);
        self.encode_qualia_think_gpu(e, &[(seq, pos)]);
        self.paged_step_prepare(e, seq, pos);
        let ar = self.ar;
        let ea = EmbedArgs { emb_lo: self.tok_embd.off as u32, emb_hi: (self.tok_embd.off >> 32) as u32, row_bytes: self.tok_embd.row_bytes,
                             norm_off: self.tok_norm, out0: Arena::vec(0), out1: Arena::vec(0),
                             tok_index: (self.tok_base(seq) + pos) as u32, ty: self.tok_embd.ty, eps: self.eps };
        self.go(e, C_EMBED, "k_embed", &ea, (1, 1, 1), 256);

        self.done.set(0);
        let mut va = VecAlloc { next: 1, n: N_VEC };
        let mut blocks: Vec<usize> = Vec::new();
        let mut cur = 0usize;
        for ip in 0..LOOP_START { cur = self.layer(&mut cx, seq, pos, ip, ip, cur, &mut blocks, None, &mut va, &[]); }
        let prelude = cur;
        let b0 = *blocks.first().unwrap_or(&0);
        let msg = if self_msg { Some((b0, prelude)) } else { None };
        let pinned: Vec<usize> = if self_msg { vec![prelude, b0] } else { vec![prelude] };
        for ip in LOOP_START..LOOP_END {
            cur = self.layer(&mut cx, seq, pos, slot_of(2, ip), ip, cur, &mut blocks, msg, &mut va, &pinned);
        }
        for ip in LOOP_END..N_PHYS { cur = self.layer(&mut cx, seq, pos, ip, ip, cur, &mut blocks, None, &mut va, &[]); }
        if self.any_kivi() && self.kivi_tail_pos0_override.get().is_none() && (pos + 1) % crate::paged::KV_BLK == 0 {
            self.kivi_seal_tail_on(&cx.e, seq, pos / crate::paged::KV_BLK, 0, pos & 1);
        }
        let e = &cx.e;
        self.output_logits(e, cur, &blocks, ar.logits);
        let nparts = 128u32;
        let am = ArgmaxArgs { logits_off: ar.logits, n: self.n_vocab as u32, part_off: ar.amax, nparts,
                              out_index: (self.tok_base(seq) + pos + 1) as u32, pad: [0; 3] };
        self.go(e, C_ARGMAX, "k_argmax1", &am, (nparts as usize, 1, 1), 1024);
        self.go(e, C_ARGMAX, "k_argmax2", &am, (1, 1, 1), 32);
        cx.e.end();
        cb.commit();
        cb.waitUntilCompleted();
        self.token_at_on(seq, pos + 1)
    }
    pub(super) fn encode_step_cx(&self, cx: &mut Cx, seq: usize, pos: usize, logits: bool, argmax: bool) {
        assert!(!self.paged_mode || self.paged_decode(),
            "INK_PAGED_KV decodes from the page pool: run the prompt through Session::prefill first");
        let e = &cx.e;
        self.bind(e);
        let _ws_guard = self.wstream_begin(1);
        self.encode_qualia_think_gpu(e, &[(seq, pos)]);
        // paged: allocate this step's page and refresh its page tables before any layer reads them
        if self.paged_decode() { self.paged_step_prepare(e, seq, pos); }
        let ar = self.ar;
        // embedding -> vec 0 (x0)
        let ea = EmbedArgs { emb_lo: self.tok_embd.off as u32, emb_hi: (self.tok_embd.off >> 32) as u32, row_bytes: self.tok_embd.row_bytes,
                             norm_off: self.tok_norm, out0: Arena::vec(0), out1: Arena::vec(0),
                             tok_index: (self.tok_base(seq) + pos) as u32, ty: self.tok_embd.ty, eps: self.eps };
        self.go(e, C_EMBED, "k_embed", &ea, (1, 1, 1), 256);

        self.done.set(0);
        let mut va = VecAlloc { next: 1, n: N_VEC };
        let mut blocks: Vec<usize> = Vec::new();
        let mut cur = 0usize;
        // --loop-cd: contrast the logits of pass `cd_pass` against the final pass's (0 = off)
        let alpha = self.loop_cd.get();
        let cd_pass = self.loop_cd_pass.get().min(N_PASS - 1);
        let cd = logits && alpha != 0.0;
        for ip in 0..LOOP_START { cur = self.layer(cx, seq, pos, ip, ip, cur, &mut blocks, None, &mut va, &[]); }
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        let mut bank = (0usize, 0usize);
        for pass in 0..N_PASS {
            if pass > 0 { cur = prelude; blocks = prelude_blocks.clone(); }
            let msg = if pass > 0 { Some(bank) } else { None };
            let pinned: Vec<usize> = { let mut p = vec![prelude]; if pass > 0 { p.push(bank.0); p.push(bank.1); } p };
            // INK_LOOP_KV: a reader that runs after its owner overwrites the owner's row at this
            // position. Keep that write (the reader needs its own diagonal), then put the owner's row
            // back so the history the next tokens read is the owner's (docs/loop-kv.md).
            let bak_slots = self.loop_kv_late_bak_slots(pass);
            if !bak_slots.is_empty() { self.loop_kv_row_bak(&cx.e, seq, pos, 0, &bak_slots, 0); }
            for ip in LOOP_START..LOOP_END {
                cur = self.layer(cx, seq, pos, slot_of(pass, ip), ip, cur, &mut blocks, msg, &mut va, &pinned);
            }
            if !bak_slots.is_empty() { self.loop_kv_row_bak(&cx.e, seq, pos, 1, &bak_slots, 0); }
            bank = (*blocks.get(prelude_blocks.len() + 1).unwrap_or(&0), cur);
            // the contrast snapshot (the pass's hidden state and block list) has to be consumed here: the
            // next pass resets `blocks` and hands these arena vectors to the allocator again
            if cd && pass == cd_pass {
                self.contrast_logits(cx, seq, pos, cur, &blocks, prelude);
            }
        }
        for ip in LOOP_END..N_PHYS { cur = self.layer(cx, seq, pos, ip, ip, cur, &mut blocks, None, &mut va, &[]); }
        if self.any_kivi() && self.kivi_tail_pos0_override.get().is_none() && (pos + 1) % crate::paged::KV_BLK == 0 {
            self.kivi_seal_tail_on(&cx.e, seq, pos / crate::paged::KV_BLK, 0, pos & 1);
        }

        let e = &cx.e;
        if logits {
            self.output_logits(e, cur, &blocks, ar.logits);
            self.record_probe_tap(e, "head_in", 47, ar.fout, E);
            if cd {
                self.apply_vhead_softapc(e, 1, ar.fout2, 0, ar.logits, 0, ar.amax, 0, alpha);
            }
            self.apply_qualia_logits(e, ar.logits, 0, 1);
        } else if self.probe_wants("head_in", 47) {
            self.output_mix(e, cur, &blocks, ar.fout);
            self.record_probe_tap(e, "head_in", 47, ar.fout, E);
        }
        if logits && argmax {
            let nparts = 128u32;
            let am = ArgmaxArgs { logits_off: ar.logits, n: self.n_vocab as u32, part_off: ar.amax, nparts,
                                  out_index: (self.tok_base(seq) + pos + 1) as u32, pad: [0; 3] };
            self.go(e, C_ARGMAX, "k_argmax1", &am, (nparts as usize, 1, 1), 1024);
            self.go(e, C_ARGMAX, "k_argmax2", &am, (1, 1, 1), 32);
        }
    }

    /// Final output mix + RMSNorm on a hidden state, into `dst` (2304 floats).
    pub(super) fn output_mix(&self, e: &Enc, cur: usize, blocks: &[usize], dst: u32) {
        let mut st = blocks.to_vec();
        st.push(cur);
        let j = self.mix_job(&st, self.output_res_query as i32, 1, &[dst], &[self.output_norm as i32]);
        self.mix(e, C_OMIX, &[j]);
    }

    /// The head of the model: the final output mix and lm_head on a hidden state, into `dst`.
    pub(super) fn output_logits(&self, e: &Enc, cur: usize, blocks: &[usize], dst: u32) {
        let ar = self.ar;
        self.output_mix(e, cur, blocks, ar.fout);
        self.mv(e, C_LMHEAD, &[Self::seg(&self.output, ar.fout, dst)]);
    }

    /// 60-CU parallel `V_head` extraction (`k_vhead_max_b` + `k_vhead_collect_b` + `k_vhead_finalize_b`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn vhead_extract_fast_batch(
        &self, e: &Enc, ntok: usize,
        logits_off: u32, l_stride: u32,
        topk_off: u32, tk_stride: u32,
        greedy_out: Option<(&[u32], Option<u32>)>,
    ) {
        assert!(ntok >= 1 && ntok <= MAX_BATCH);
        assert!(
            matches!(self.output.ty, T_Q8_0 | T_Q6_K | T_Q4_K),
            "k_mv_vhead_b unsupported output.weight type {}",
            self.output.ty,
        );
        assert!(ntok == 1 || tk_stride >= 512, "vhead_extract_fast_batch requires >=512 floats/row scratch");
        let mut ve = VHeadExtArgs {
            logits_off,
            n_vocab: self.n_vocab as u32,
            topk_off,
            l_stride,
            tk_stride,
            ntok: ntok as u32,
            compact_off: greedy_out.and_then(|(_, co)| co).unwrap_or(u32::MAX),
            write_tok_on_skip: greedy_out.is_some() as u32,
            apc_thr: self.loop_cd_apc_thr(),
            softcap: self.softcap,
            pad0: 0,
            pad1: 0,
            out_idx: [0; 64],
        };
        if let Some((oi, _)) = greedy_out {
            assert_eq!(oi.len(), ntok);
            for (b, &idx) in oi.iter().enumerate() { ve.out_idx[b] = idx; }
        }
        self.go(e, C_LOOPCD, "k_vhead_max_b", &ve, (64, ntok, 1), 256);
        self.go(e, C_LOOPCD, "k_vhead_collect_b", &ve, (64, ntok, 1), 256);
        e.buf(&self.vhead_cnt_buf, 0, 8);
        self.go(e, C_LOOPCD, "k_vhead_finalize_b", &ve, (ntok, 1, 1), 128);
        e.unbind(8);
    }

    /// 60-CU adaptive parallel exact Top-K (`k_topk_max_b` + `k_topk_hist_b` + `k_topk_collect_b` +
    /// `k_topk_finalize_b`): replaces single-WG 6-pass `k_topk_logits_b` across `B = 1..64` and wide
    /// verify (`T <= 160`) with a 2-pass speculative fast path + exact-bin / 4-pass radix fallbacks.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn topk_fast_batch(
        &self, e: &Enc, cls: u32, ntok: usize, top_ks: &[u32],
        logits_off: u32, l_stride: u32,
        topk_off: u32, tk_stride: u32,
        compute_vhead: bool,
        greedy_out: Option<(&[u32], Option<u32>)>,
    ) {
        assert!(ntok >= 1 && ntok <= MAX_BATCH && top_ks.len() == ntok);
        let n_parts: usize = if ntok <= 1 { 64 }
            else if ntok <= 4 { 32 }
            else if ntok <= 8 { 16 }
            else if ntok <= 16 { 8 }
            else if ntok <= 32 { 4 }
            else { 2 };
        let flags = (compute_vhead as u32) | ((greedy_out.is_some() as u32) << 1);
        let mut ta = TopkFastArgs {
            logits_off,
            n_vocab: self.n_vocab as u32,
            topk_off,
            l_stride,
            tk_stride,
            ntok: ntok as u32,
            n_parts: n_parts as u32,
            compact_off: greedy_out.and_then(|(_, co)| co).unwrap_or(u32::MAX),
            flags,
            pad0: 0,
            apc_thr: self.loop_cd_apc_thr(),
            softcap: self.softcap,
            top_k: [1; 64],
            out_idx: [0; 64],
        };
        for (b, &k) in top_ks.iter().enumerate() {
            ta.top_k[b] = k.clamp(1, 128);
        }
        if let Some((oi, _)) = greedy_out {
            assert_eq!(oi.len(), ntok);
            for (b, &idx) in oi.iter().enumerate() { ta.out_idx[b] = idx; }
        }
        e.buf(&self.vhead_topk_buf, 0, 8);
        self.go(e, cls, "k_topk_max_b", &ta, (n_parts, ntok, 1), 256);
        self.go(e, cls, "k_topk_hist_b", &ta, (n_parts, ntok, 1), 256);
        self.go(e, cls, "k_topk_collect_b", &ta, (n_parts, ntok, 1), 256);
        e.buf(&self.vhead_cnt_buf, 0, 9);
        self.go(e, cls, "k_topk_finalize_b", &ta, (ntok, 1, 1), 256);
        e.unbind(9);
        e.unbind(8);
    }

    /// Extract `V_head` and count `|V_head|` per stream. When `need_full_topk` is false (all greedy
    /// or `has_qlog`), uses 60-CU parallel `vhead_extract_fast_batch`; when `need_full_topk` is true
    /// (`T > 0` sampling), uses 60-CU parallel `topk_fast_batch` to retain exact top-`K` + `V_head`.
    /// Writes `K_head` to pinned `vhead_cnt_buf[0..ntok]` and `((uint*)tk)[256]`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn vhead_check_batch(
        &self, e: &Enc, ntok: usize, top_ks: &[u32],
        logits_off: u32, l_stride: u32,
        topk_off: u32, tk_stride: u32,
        need_full_topk: bool,
        greedy_out: Option<(&[u32], Option<u32>)>,
    ) {
        assert!(ntok >= 1 && ntok <= MAX_BATCH && top_ks.len() == ntok);
        assert!(ntok == 1 || tk_stride >= 512, "vhead_check_batch requires >=512 floats/row scratch");
        if !need_full_topk {
            self.vhead_extract_fast_batch(e, ntok, logits_off, l_stride, topk_off, tk_stride, greedy_out);
            return;
        }
        let max_k = top_ks.iter().copied().max().unwrap_or(64).clamp(64, 128);
        let ks = [max_k; MAX_BATCH];
        self.topk_fast_batch(
            e, C_LOOPCD, ntok, &ks[..ntok], logits_off, l_stride, topk_off, tk_stride,
            true, greedy_out,
        );
    }

    /// Apply post-softcap LSE-conserving Soft-APC over `V_head` (`<= 64` rows of `output.weight`)
    /// on pre-extracted `topk` rows via `k_mv_vhead_b`.
    /// `flags`: bit 0 = scatter `logits[id]`, bit 1 = re-sort `topk[0..top_k]`,
    ///          bit 2 = write greedy argmax to `TOKS[out_idx[b]]` & `compact_off + db`,
    ///          bit 3 = remap via `dst_b` (compacted lazy CB #2).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_vhead_softapc_ex(
        &self, e: &Enc, ntok: usize, top_k: u32,
        early0_off: u32, h_stride: u32,
        logits_off: u32, l_stride: u32,
        topk_off: u32, tk_stride: u32,
        alpha: f32, flags: u32,
        dst_b: Option<&[usize]>,
        out_idx: Option<&[u32]>,
        compact_off: Option<u32>,
    ) {
        assert!(ntok >= 1 && ntok <= MAX_BATCH);
        assert!(
            matches!(self.output.ty, T_Q8_0 | T_Q6_K | T_Q4_K),
            "k_mv_vhead_b unsupported output.weight type {}",
            self.output.ty,
        );
        let mut va = VHeadCdArgs {
            w_lo: self.output.off as u32,
            w_hi: (self.output.off >> 32) as u32,
            row_bytes: self.output.row_bytes,
            wtype: self.output.ty,
            k_dim: self.output.k,
            n_vocab: self.n_vocab as u32,
            ntok: ntok as u32,
            top_k: top_k.clamp(64, 128),
            early0_off,
            h_stride,
            logits_off,
            l_stride,
            topk_off,
            tk_stride,
            flags: flags | if dst_b.is_some() { 8 } else { 0 },
            compact_off: compact_off.unwrap_or(u32::MAX),
            alpha,
            apc_thr: self.loop_cd_apc_thr(),
            softcap: self.softcap,
            pad0: 0,
            dst_b: [0; 64],
            out_idx: [0; 64],
        };
        if let Some(db) = dst_b {
            assert_eq!(db.len(), ntok);
            for (b, &idx) in db.iter().enumerate() { va.dst_b[b] = idx as u8; }
        }
        if let Some(oi) = out_idx {
            assert_eq!(oi.len(), ntok);
            for (b, &idx) in oi.iter().enumerate() { va.out_idx[b] = idx; }
        }
        self.go(e, C_LOOPCD, "k_mv_vhead_b", &va, (ntok, 1, 1), 256);
    }

    /// Eager Soft-APC: extract `V_head` via 60-CU parallel scan and apply post-softcap
    /// LSE-conserving Soft-APC over `V_head` (`<= 64` rows of `output.weight`) in-place on `logits`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_vhead_softapc(
        &self, e: &Enc, ntok: usize,
        early0_off: u32, h_stride: u32,
        logits_off: u32, l_stride: u32,
        topk_off: u32, tk_stride: u32,
        alpha: f32,
    ) {
        assert!(ntok >= 1 && ntok <= MAX_BATCH);
        assert!(
            matches!(self.output.ty, T_Q8_0 | T_Q6_K | T_Q4_K),
            "k_mv_vhead_b unsupported output.weight type {}",
            self.output.ty,
        );
        self.vhead_extract_fast_batch(e, ntok, logits_off, l_stride, topk_off, tk_stride, None);
        self.apply_vhead_softapc_ex(
            e, ntok, 64, early0_off, h_stride, logits_off, l_stride,
            topk_off, tk_stride, alpha, 1, None, None, None,
        );
    }

    /// Single-stream Lazy Read-Only Soft-APC LoopCD decode step (`step_on` / `sparse_step_on`).
    pub(super) fn step_lazy_on(&self, seq: usize, pos: usize, argmax: bool) -> CmdBuf {
        self.step_lazy_single_impl(seq, pos, None, argmax, false)
    }

    /// Single-stream sampled Lazy Read-Only Soft-APC LoopCD decode step (`step_single_sampled_opts`).
    pub(super) fn step_lazy_sampled_on(&self, seq: usize, pos: usize, sample: BatchSample, stats: bool) -> CmdBuf {
        self.step_lazy_single_impl(seq, pos, Some(sample), sample.is_greedy(), stats)
    }

    /// Single-stream Lazy Read-Only Soft-APC LoopCD (2-CB fast path: skips CB #2 completely when
    /// `K_head <= 1`, running 0 contrast kernels on ~65% of tokens; uses 60-CU parallel top-K for `T > 0`).
    fn step_lazy_single_impl(&self, seq: usize, pos: usize, sample: Option<BatchSample>, argmax: bool, stats: bool) -> CmdBuf {
        assert!(!self.paged_mode || self.paged_decode(),
            "INK_PAGED_KV decodes from the page pool: run the prompt through Session::prefill first");
        assert!(pos < self.kv_capacity(), "K/V capacity: call reserve() first");
        let ar = self.ar;
        let alpha = self.loop_cd.get();
        let cd_pass = self.loop_cd_pass.get().min(N_PASS - 1);
        let has_qlog = self.has_qualia_logits();
        let want_tok = sample.is_some() || argmax;
        let is_greedy = match sample { Some(sp) => sp.is_greedy(), None => argmax };
        let out_idx = (self.tok_base(seq) + pos + 1) as u32;
        let k_tk: u32 = match sample {
            Some(sp) if !sp.is_greedy() => sp.top_k.clamp(1, 128).max(64) as u32,
            _ => 64,
        };

        // ---- CB #1: real 48-layer forward + Pass-2 lm_head + V_head cardinality check
        let cb1 = self.gpu.cmd();
        let mut cx = Cx { e: Enc::new(&cb1), cb: None };
        self.bind(&cx.e);
        let _lazy_p1_guard = self.enter_lazy_cd_p1(true);
        let _ws_guard = self.wstream_begin(1);
        self.encode_qualia_think_gpu(&cx.e, &[(seq, pos)]);
        self.paged_step_prepare(&cx.e, seq, pos);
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
            cur = self.layer(&mut cx, seq, pos, ip, ip, cur, &mut blocks, None, &mut va, &[]);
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
            if !bak_slots.is_empty() { self.loop_kv_row_bak(&cx.e, seq, pos, 0, &bak_slots, 0); }
            for ip in LOOP_START..LOOP_END {
                cur = self.layer(&mut cx, seq, pos, slot_of(pass, ip), ip, cur, &mut blocks, msg, &mut va, &pinned);
            }
            if !bak_slots.is_empty() { self.loop_kv_row_bak(&cx.e, seq, pos, 1, &bak_slots, 0); }
            bank = (*blocks.get(prelude_blocks.len() + 1).unwrap_or(&0), cur);
            if pass == cd_pass {
                let nvec = blocks.len() + 1;
                assert!(nvec <= 4, "lazy LoopCD expected <= 4 state vectors, got {nvec}");
                snap_nvec = nvec;
                let act_b = self.act.borrow();
                for (vi, &v) in blocks.iter().chain(std::iter::once(&cur)).enumerate() {
                    self.copy_f32(&cx.e, &act_b, Arena::vec(v), &self.cd_snap_buf, ((seq * 4 + vi) * E) as u32, E as u32);
                }
                cx.e.buf(&act_b, 0, 2);
            }
        }
        // Save pre-real-tail conv state of tail slots 18..24 so CB #2 reads identical history.
        self.cs_bak(&cx.e, seq, 0);
        for ip in LOOP_END..N_PHYS {
            cur = self.layer(&mut cx, seq, pos, ip, ip, cur, &mut blocks, None, &mut va, &[]);
        }
        // Sealing with shift_rem=0 preserves tail_buf[0..31] intact, so CB #2 reads exact unsealed kv8 rows.
        if self.any_kivi() && self.kivi_tail_pos0_override.get().is_none() && (pos + 1) % crate::paged::KV_BLK == 0 {
            self.kivi_seal_tail_on(&cx.e, seq, pos / crate::paged::KV_BLK, 0, pos & 1);
        }

        self.output_logits(&cx.e, cur, &blocks, ar.logits);
        self.record_probe_tap(&cx.e, "head_in", 47, ar.fout, E);
        let greedy_cb1 = want_tok && is_greedy && !has_qlog;
        let need_full_topk = want_tok && !is_greedy && !has_qlog;
        self.vhead_check_batch(
            &cx.e, 1, &[k_tk], ar.logits, 0, ar.amax, 0, need_full_topk,
            greedy_cb1.then_some((&[out_idx][..], None)),
        );
        if want_tok && !is_greedy && !has_qlog {
            let sp = sample.unwrap();
            let mut sa = SampleBatchArgs {
                topk_off: ar.amax, tstride: 0, ntok: 1, compact_off: u32::MAX,
                softcap: self.softcap, pad0: 1, pad1: 0, pad2: 0, s: [SampleStream::default(); 32],
            };
            sa.s[0] = SampleStream {
                temp: sp.temp, top_p: sp.top_p, top_k: sp.top_k.clamp(1, 128) as u32,
                out_idx, rng_idx: seq as u32, pad: 0,
            };
            cx.e.buf(&self.rng, 0, 8);
            self.go(&cx.e, C_ARGMAX, "k_sample_topk_b", &sa, (1, 1, 1), 128);
            cx.e.unbind(8);
        }
        drop(_ws_guard);
        drop(_lazy_p1_guard);
        cx.e.end();
        cb1.commit();
        cb1.waitUntilCompleted();

        let kh = self.read_vhead_counts(1)[0];
        if kh <= 1 {
            self.lazy_cd_skips.set(self.lazy_cd_skips.get() + 1);
            if !has_qlog && !stats {
                return cb1;
            }
            let cb2 = self.gpu.cmd();
            let e2 = Enc::new(&cb2);
            self.bind(&e2);
            if has_qlog {
                self.apply_qualia_logits(&e2, ar.logits, 0, 1);
                if want_tok {
                    if is_greedy {
                        let nparts = 128u32;
                        let am = ArgmaxArgs { logits_off: ar.logits, n: self.n_vocab as u32, part_off: ar.amax, nparts, out_index: out_idx, pad: [0; 3] };
                        self.go(&e2, C_ARGMAX, "k_argmax1", &am, (nparts as usize, 1, 1), 1024);
                        self.go(&e2, C_ARGMAX, "k_argmax2", &am, (1, 1, 1), 32);
                    } else {
                        self.encode_batch_sample(&e2, &[(seq, pos)], &[sample.unwrap()], 0, ar.logits, ar.amax, None);
                    }
                }
            }
            if stats { self.encode_logit_stats(&e2, &self.act.borrow(), 1, 0, ar.logits, false); }
            e2.end();
            cb2.commit();
            return cb2;
        }

        // ---- CB #2: Read-Only Contrast Coda (layers 18..24 on cs_bak, zero KV/CS writes) + k_mv_vhead_b
        self.lazy_cd_runs.set(self.lazy_cd_runs.get() + 1);
        let cb2 = self.gpu.cmd();
        let mut cx2 = Cx { e: Enc::new(&cb2), cb: None };
        self.bind(&cx2.e);
        {
            let act_b = self.act.borrow();
            for vi in 0..snap_nvec {
                self.copy_f32(&cx2.e, &self.cd_snap_buf, ((seq * 4 + vi) * E) as u32, &act_b, Arena::vec(vi + 1), E as u32);
            }
        }
        let mut st: Vec<usize> = (1..snap_nvec).collect();
        let mut early = snap_nvec;
        let mut va2 = VecAlloc { next: snap_nvec + 1, n: N_VEC };
        self.done.set(N_SLOT);
        cx2.e.buf(&self.cs_bak, 0, 4);
        {
            let _ws_guard = self.wstream_begin_tail(1);
            let _ro_guard = self.enter_ro_cd_tail();
            for ip in LOOP_END..N_PHYS {
                early = self.layer(&mut cx2, seq, pos, ip, ip, early, &mut st, None, &mut va2, &[]);
            }
        }
        cx2.e.buf(&self.cs, 0, 4);
        self.output_mix(&cx2.e, early, &st, ar.fout2);
        let mut vflags = 1u32;
        if want_tok && !has_qlog {
            if is_greedy { vflags |= 4; } else { vflags |= 2; }
        }
        self.apply_vhead_softapc_ex(
            &cx2.e, 1, k_tk, ar.fout2, 0, ar.logits, 0, ar.amax, 0,
            alpha, vflags, None,
            (vflags & 4 != 0).then_some(&[out_idx][..]),
            None,
        );
        if has_qlog {
            self.apply_qualia_logits(&cx2.e, ar.logits, 0, 1);
            if want_tok {
                if is_greedy {
                    let nparts = 128u32;
                    let am = ArgmaxArgs { logits_off: ar.logits, n: self.n_vocab as u32, part_off: ar.amax, nparts, out_index: out_idx, pad: [0; 3] };
                    self.go(&cx2.e, C_ARGMAX, "k_argmax1", &am, (nparts as usize, 1, 1), 1024);
                    self.go(&cx2.e, C_ARGMAX, "k_argmax2", &am, (1, 1, 1), 32);
                } else {
                    self.encode_batch_sample(&cx2.e, &[(seq, pos)], &[sample.unwrap()], 0, ar.logits, ar.amax, None);
                }
            }
        } else if want_tok && !is_greedy {
            let sp = sample.unwrap();
            let mut sa = SampleBatchArgs {
                topk_off: ar.amax, tstride: 0, ntok: 1, compact_off: u32::MAX,
                softcap: self.softcap, pad0: 0, pad1: 0, pad2: 0, s: [SampleStream::default(); 32],
            };
            sa.s[0] = SampleStream {
                temp: sp.temp, top_p: sp.top_p, top_k: sp.top_k.clamp(1, 128) as u32,
                out_idx, rng_idx: seq as u32, pad: 0,
            };
            cx2.e.buf(&self.rng, 0, 8);
            self.go(&cx2.e, C_ARGMAX, "k_sample_topk_b", &sa, (1, 1, 1), 128);
            cx2.e.unbind(8);
        }
        if stats { self.encode_logit_stats(&cx2.e, &self.act.borrow(), 1, 0, ar.logits, false); }
        cx2.e.end();
        cb2.commit();
        cb2
    }

    /// `--loop-cd`: the contrast pass's post-tail hidden vector into `ar.fout2` (consumed by
    /// `k_mv_vhead_b` over `|V_head| <= 64` rows of `output.weight`).
    ///
    /// The tail writes this position's K/V and advances the per-slot conv state, so it runs *before* the
    /// real tail (which overwrites the K/V at this position with the correct values) and the conv state of
    /// those slots is saved first, then put back: the real tail then sees exactly the inputs it would have
    /// seen without --loop-cd (the ring shift is not idempotent, so without the restore the real tail would
    /// read a history that had been advanced twice). Both `--kv-disk` tiers work: dense `step_on` plans
    /// cold reads for the contrast tail in execution order, and paged `pg_step_on` replays the cold rounds
    /// for the full-attention tail layer.
    pub(super) fn contrast_logits(&self, cx: &mut Cx, seq: usize, pos: usize, cur: usize, blocks: &[usize], prelude: usize) {
        self.cs_bak(&cx.e, seq, 0);
        // `prelude` is pinned: passes after this one still feed it to their layers, and the scheduler is
        // the same round-robin pool the step's own layers draw their temporaries from
        let (mut early, pinned) = (cur, [prelude]);
        let mut st = blocks.to_vec();
        let mut va = VecAlloc { next: 1, n: N_VEC };
        {
            let _cd_guard = self.enter_cd_tail();
            for ip in LOOP_END..N_PHYS { early = self.layer(cx, seq, pos, ip, ip, early, &mut st, None, &mut va, &pinned); }
        }
        self.output_mix(&cx.e, early, &st, self.ar.fout2);
        self.cs_bak(&cx.e, seq, 1);
    }

    /// --loop-cd at the prefill's last position: the gathered snapshot through the tail, into `ar.fout2`.
    /// Unlike the decode path this runs *after* the real tail, because the tail slots' keys for the earlier
    /// tokens of the chunk exist only then -- so both the K/V row at this position and the conv state are
    /// already written and have to be saved and put back around the contrast.
    pub(super) fn prefill_contrast(&self, cx: &mut Cx, seq: usize, pos: usize, dv: &[usize]) {
        assert!(!self.tier_on(), "prefill needs the whole cache in memory: call tier_leave() first");
        let (blocks, cur) = dv.split_at(dv.len() - 1);
        self.cs_bak(&cx.e, seq, 0);
        self.kv_row_bak(&cx.e, seq, pos, 0);
        let (mut early, mut st) = (cur[0], blocks.to_vec());
        let mut va = VecAlloc { next: 1, n: N_VEC };
        // the prefill does not use the upload counter (`done`); the decode path derives arena offsets from
        // it, so start it at zero and hand it back untouched
        let saved_tmode = self.qualia_think_mode.get();
        let saved_tmask = self.qualia_think_mask.get();
        // Sync thinking-gated `.qualia` biases for the exact contrasted token at `pos`
        // (sets mode to 0 or 1 without touching `qualia_think_bits`, safe inside an active prefill CB).
        self.prepare_qualia_think_span(seq, pos, 1);
        let saved = self.done.replace(0);
        // If a KIVI prompt ends right on a 32-token page boundary, that page is already sealed in the
        // page pool (including on disk-paste + bounded replay where `full` `tail_buf` is unused);
        // read the sealed page for `0..pos-1` and only `kc`/`vc` for `pos` itself.
        let prev_kivi_tp0 = self.kivi_tail_pos0_override.replace(
            (self.any_kivi() && (pos + 1) % crate::paged::KV_BLK == 0).then_some(pos + 1)
        );
        self.in_cd_tail.set(true);
        for ip in LOOP_END..N_PHYS { early = self.layer(cx, seq, pos, ip, ip, early, &mut st, None, &mut va, dv); }
        self.in_cd_tail.set(false);
        self.kivi_tail_pos0_override.set(prev_kivi_tp0);
        self.done.set(saved);
        self.qualia_think_mode.set(saved_tmode);
        self.qualia_think_mask.set(saved_tmask);
        self.output_mix(&cx.e, early, &st, self.ar.fout2);
        self.kv_row_bak(&cx.e, seq, pos, 1);
        self.cs_bak(&cx.e, seq, 1);
    }

    /// --loop-cd: the six tail slots' conv state of one stream, out to `cs_bak` (dir 0) or back (dir 1).
    /// `tok` selects the backup set: a batched step saves every stream's tail.
    pub(super) fn cs_bak_tok(&self, e: &Enc, seq: usize, tok: usize, dir: u32) {
        let slot = (NCH * 3) as u32;                                  // conv-state floats per K/V slot
        let (off, n) = (self.cs_off(seq, LOOP_END), ((N_PHYS - LOOP_END) as u32) * slot);
        e.buf(&self.cs_bak, tok * n as usize * 4, 8);
        self.go(e, C_LOOPCD, "k_loopcd_cs", &CsBakArgs { off, n, dir, pad: 0 }, ((n as usize).div_ceil(256), 1, 1), 256);
        e.unbind(8);
    }
    pub(super) fn cs_bak(&self, e: &Enc, seq: usize, dir: u32) { self.cs_bak_tok(e, seq, seq, dir) }

    /// Batched tail conv-state save/restore for up to 64 `(seq, bak_slot)` pairs per dispatch (`k_loopcd_cs_b`).
    pub(super) fn cs_bak_batch(&self, e: &Enc, seq_baks: &[(usize, usize)], dir: u32) {
        if seq_baks.is_empty() { return; }
        let slot = (NCH * 3) as u32;
        let n = ((N_PHYS - LOOP_END) as u32) * slot;
        e.buf(&self.cs_bak, 0, 8);
        for chunk in seq_baks.chunks(MAX_BATCH) {
            let mut a = CsBakBArgs { n, dir, ntok: chunk.len() as u32, ..Default::default() };
            for (b, &(seq, bak_tok)) in chunk.iter().enumerate() {
                a.cs_off[b] = self.cs_off(seq, LOOP_END);
                a.bak_off[b] = (bak_tok as u32) * n;
            }
            self.go(e, C_LOOPCD, "k_loopcd_cs_b", &a, ((n as usize).div_ceil(256), chunk.len(), 1), 256);
        }
        e.unbind(8);
    }

    /// Batched single-token embedding for `(out_off, tok_idx)` pairs in ONE `k_embed_b` dispatch per 64 tokens.
    pub(super) fn embed_batch(&self, e: &Enc, out_toks: &[(u32, u32)]) {
        if out_toks.is_empty() { return; }
        let base = EmbedArgs {
            emb_lo: self.tok_embd.off as u32, emb_hi: (self.tok_embd.off >> 32) as u32,
            row_bytes: self.tok_embd.row_bytes, norm_off: self.tok_norm,
            out0: 0, out1: 0, tok_index: 0, ty: self.tok_embd.ty, eps: self.eps,
        };
        for chunk in out_toks.chunks(MAX_BATCH) {
            let mut a = EmbedBArgs { base, ntok: chunk.len() as u32, ..Default::default() };
            for (b, &(out_off, tok_idx)) in chunk.iter().enumerate() {
                a.out_off[b] = out_off;
                a.tok_idx[b] = tok_idx;
            }
            self.go(e, C_EMBED, "k_embed_b", &a, (chunk.len(), 1, 1), 256);
        }
    }

    /// Batched multi-vector row gather/scatter (`k_gather_rows_f32`): replaces up to 256 serial `copy_f32`
    /// barriers with ONE parallel dispatch. Leaves `dst` bound on slot 2 (matching `copy_f32`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gather_rows_f32(
        &self, e: &Enc, cat: u32, src: &Buf, dst: &Buf, dim: usize,
        src_vecs: &[u32], dst_vecs: &[u32], rows: &[(u32, u32)],
    ) {
        assert_eq!(src_vecs.len(), dst_vecs.len());
        assert!(!src_vecs.is_empty() && src_vecs.len() <= 4);
        e.buf(dst, 0, 2);
        if rows.is_empty() || dim == 0 { return; }
        e.buf(src, 0, 8);
        for chunk in rows.chunks(MAX_BATCH) {
            let mut a = GatherRowsF32Args {
                dim: dim as u32, ntok: chunk.len() as u32, nvec: src_vecs.len() as u32, ..Default::default()
            };
            for (v, (&sv, &dv)) in src_vecs.iter().zip(dst_vecs).enumerate() {
                a.src_vec_off[v] = sv;
                a.dst_vec_off[v] = dv;
            }
            for (b, &(sr, dr)) in chunk.iter().enumerate() {
                a.src_row_off[b] = sr;
                a.dst_row_off[b] = dr;
            }
            self.go(e, cat, "k_gather_rows_f32", &a, (dim.div_ceil(256), chunk.len(), src_vecs.len()), 256);
        }
        e.unbind(8);
    }

    /// Restore a sub-range `[sub_off .. sub_off + sub_len)` (in floats) of one tail slot's
    /// (`LOOP_END..N_PHYS`) conv state from `cs_bak` (used by Dual-Row Loop-CD Tail).
    pub(super) fn cs_bak_slot_restore(&self, e: &Enc, seq: usize, slot: usize, sub_off: u32, sub_len: u32) {
        let slot_local = slot - LOOP_END;
        let off = self.cs_off(seq, slot) + sub_off;
        let bak_byte_off = ((seq * (N_PHYS - LOOP_END) + slot_local) * NCH * 3 + sub_off as usize) * 4;
        e.buf(&self.cs_bak, bak_byte_off, 8);
        self.go(e, C_LOOPCD, "k_loopcd_cs", &CsBakArgs { off, n: sub_len, dir: 1, pad: 0 }, ((sub_len as usize).div_ceil(256), 1, 1), 256);
        e.unbind(8);
    }

    /// --loop-cd on the prefill path: the tail slots' K/V row at `pos`, out to `kv_bak` (dir 0) or back
    /// (dir 1). One table entry per (slot, K or V); the sliding-window slots and the full-attention slots
    /// live in different buffers, so they are two dispatches with an entry each per slot.
    pub(super) fn kv_row_bak(&self, e: &Enc, seq: usize, pos: usize, dir: u32) {
        if self.paged_decode() { return self.kv_row_bak_paged(e, seq, pos, dir); }
        let nu = (HD * self.kvb / 4) as u32;                          // uints per kv row (128 halves / 4)
        for (swa, half) in [(true, 0usize), (false, 12 * NKV * nu as usize)] {
            let mut a = KvBakArgs { dir, nu, ..Default::default() };
            let mut owner = None;
            for slot in LOOP_END..N_PHYS {
                if self.slot_kind[slot].0 != swa { continue; }
                let (kb, vb, cap) = self.kv_slot(slot);
                let idx = if swa { pos % cap as usize } else { pos };
                // the engine's K/V offsets are in cache elements (kvb bytes each); the copy kernel works in
                // uints, and HD * kvb is a multiple of four for both cache element sizes
                let row = ((idx * HD) * self.kvb / 4) as u32;         // uint offset of group 0's row
                a.stride = (cap as usize * HD * self.kvb / 4) as u32;
                for base in [kb, vb] {
                    let n = a.n as usize;
                    a.src[n] = base * self.kvb as u32 / 4 + row;
                    a.dst[n] = (half + n * NKV * nu as usize) as u32;
                    a.n += 1;
                }
                owner = Some(swa);
            }
            let Some(swa) = owner else { continue };
            assert!(a.n as usize <= 12);
            let buf = if swa { self.kv_swa.borrow() } else { self.kv_full.borrow() };
            e.buf(&buf, 0, 3);
            e.buf(&self.kv_bak, 0, 8);
            self.go(e, C_LOOPCD, "k_loopcd_kv", &a, (NKV, a.n as usize, 1), 64);
            e.unbind(8);
            drop(buf);
        }
    }

    /// `kv_row_bak` on pages: the same row, addressed through the stream's page table (one dispatch per
    /// kind, since a kind's slots share a pool and a table). Byte copies, so a kv8 row moves whole.
    pub(super) fn kv_row_bak_paged(&self, e: &Enc, seq: usize, pos: usize, dir: u32) {
        let pg = self.paged.borrow();
        let p = pg.as_ref().expect("paged pool");
        assert!(seq < p.seqs.len(), "stream {seq} of {}", p.seqs.len());
        for (kind, swa) in [(0usize, true), (1, false)] {
            let (class, table) = if swa { (&p.swa, &p.seqs[seq].swa) } else { (&p.full, &p.seqs[seq].full) };
            let use_kivi = self.slot_kivi(swa);
            let base_off = (kind * 12 * NKV * HD * self.kvb) as u32;
            let row = if use_kivi { HD as u32 } else { (HD * self.kvb) as u32 };
            let mut a = KvBakPagedArgs {
                dir, n_pages: class.n_pages as u32, pt_wrap: table.wrap, pos: pos as u32,
                pad: if use_kivi { [class.n_slots as u32, seq as u32, self.kivi_bits(swa)] } else { [0; 3] },
                ..Default::default()
            };
            for slot in LOOP_END..N_PHYS {
                if self.slot_kind[slot].0 != swa { continue; }
                for _ in 0..2 {                                    // K and V
                    let n = a.n as usize;
                    a.slot[n] = self.slot_kind[slot].1 as u32;
                    a.dst[n] = base_off + n as u32 * NKV as u32 * row;
                    a.n += 1;
                }
            }
            if a.n == 0 { continue; }
            e.buf(&class.buf, 0, 3);
            e.buf(&self.kv_bak, 0, 8);
            e.buf(&p.tables[pos & 1], table.off * 4, 9);      // this stream's stripe of the table
            let kname = if use_kivi { "k_loopcd_kivi_tail" } else { "k_loopcd_kv_paged" };
            self.go(e, C_LOOPCD, kname, &a, (NKV, a.n as usize, 1), 128);
            e.unbind(8);
            e.unbind(9);
        }
        e.buf(&self.kv_swa.borrow(), 0, 3);
    }

    /// INK_LOOP_KV decode: save (dir 0) or put back (dir 1) the owner's K/V row at `pos` for the loop
    /// slots a later reader pass overwrites. The reader keeps the row write on (so the kernel computes
    /// its own diagonal); restoring the owner's row keeps the history the next tokens read
    /// (docs/loop-kv.md).
    pub(super) fn loop_kv_row_bak(&self, e: &Enc, seq: usize, pos: usize, dir: u32, slots: &[usize], bak_group: usize) {
        if self.paged_decode() { return self.loop_kv_row_bak_paged(e, seq, pos, dir, slots, bak_group); }
        let nu = (HD * self.kvb / 4) as u32;
        for (kind, swa) in [(0usize, true), (1usize, false)] {
            let mut a = KvBakArgs { dir, nu, ..Default::default() };
            for &slot in slots {
                if self.slot_kind[slot].0 != swa { continue; }
                let (kb, vb, cap) = self.kv_slot(slot);
                let idx = if swa { pos % cap as usize } else { pos };
                let row = ((idx * HD) * self.kvb / 4) as u32;
                a.stride = (cap as usize * HD * self.kvb / 4) as u32;
                for base in [kb, vb] {
                    let n = a.n as usize;
                    a.src[n] = base * self.kvb as u32 / 4 + row;
                    a.dst[n] = (((bak_group * 2 + kind) * 24 + n) * NKV * nu as usize) as u32;
                    a.n += 1;
                }
            }
            if a.n == 0 { continue; }
            assert!(a.n as usize <= 24);
            let buf = if swa { self.kv_swa.borrow() } else { self.kv_full.borrow() };
            e.buf(&buf, 0, 3);
            e.buf(&self.loop_kv_bak, 0, 8);
            self.go(e, C_LOOPCD, "k_loopcd_kv", &a, (NKV, a.n as usize, 1), 64);
            e.unbind(8);
            drop(buf);
        }
    }

    pub(super) fn loop_kv_row_bak_paged(&self, e: &Enc, seq: usize, pos: usize, dir: u32, slots: &[usize], bak_group: usize) {
        let pg = self.paged.borrow();
        let p = pg.as_ref().expect("paged pool");
        let slot_stride = (HD * self.kvb).max(if self.any_kivi() { HD } else { 0 });
        let kind_stride = (24 * NKV * slot_stride) as u32;
        for (kind, swa) in [(0usize, true), (1usize, false)] {
            let (class, table) = if swa { (&p.swa, &p.seqs[seq].swa) } else { (&p.full, &p.seqs[seq].full) };
            let use_kivi = self.slot_kivi(swa);
            let row = if use_kivi { HD as u32 } else { (HD * self.kvb) as u32 };
            let base_off = (bak_group * 2 + kind) as u32 * kind_stride;
            let mut a = KvBakPagedArgs {
                dir, n_pages: class.n_pages as u32, pt_wrap: table.wrap, pos: pos as u32,
                pad: if use_kivi { [class.n_slots as u32, seq as u32, self.kivi_bits(swa)] } else { [0; 3] },
                ..Default::default()
            };
            for &slot in slots {
                if self.slot_kind[slot].0 != swa { continue; }
                for _ in 0..2 {                                    // K and V
                    let n = a.n as usize;
                    a.slot[n] = self.slot_kind[slot].1 as u32;
                    a.dst[n] = base_off + n as u32 * NKV as u32 * row;
                    a.n += 1;
                }
            }
            if a.n == 0 { continue; }
            assert!(a.n as usize <= 24);
            e.buf(&class.buf, 0, 3);
            e.buf(&self.loop_kv_bak, 0, 8);
            e.buf(&p.tables[pos & 1], table.off * 4, 9);      // this stream's stripe of the table
            let kname = if use_kivi { "k_loopcd_kivi_tail" } else { "k_loopcd_kv_paged" };
            self.go(e, C_LOOPCD, kname, &a, (NKV, a.n as usize, 1), 128);
            e.unbind(8);
            e.unbind(9);
        }
        e.buf(&self.kv_swa.borrow(), 0, 3);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn layer(&self, cx: &mut Cx, seq: usize, pos: usize, slot: usize, ip: usize, cur: usize, blocks: &mut Vec<usize>,
             msg: Option<(usize, usize)>, va: &mut VecAlloc, pinned: &[usize]) -> usize {
        if self.done.get() >= self.stop.get() { return cur; }
        self.done.set(self.done.get() + 1);
        let e = &cx.e;
        let l = &self.layers[ip];
        let ar = self.ar;
        let ctl = msg.map(|_| &self.loops[ip - LOOP_START]);
        let ro_cd = self.ro_cd_tail.get();
        let cs_slot = if ro_cd {
            ((seq * (N_PHYS - LOOP_END) + (slot - LOOP_END)) * NCH * 3) as u32
        } else {
            self.cs_off(seq, slot)
        };

        // ---- attention inputs: depth mix (+ loop control) -> normalized q/k/v inputs
        let norms: [i32; 3] = if l.swa { [l.attn_norm; 3] } else { [l.q_inp_norm, l.k_inp_norm, l.v_inp_norm] };
        let mut st = blocks.clone(); st.push(cur);
        let nq = if l.attn_res_query >= 0 { l.n_attn_q } else { 1 };
        let xin: [u32; 3];
        if let Some(lw) = ctl {
            let (b0, b1) = msg.unwrap();
            // raw mixed inputs u_j -> inp[j]; RMSNorm'd copies -> cat[j][0:E]; messages m_j -> msg[j], normalized -> cat[j][E:2E]
            let mut ja = self.mix_job(&st, l.attn_res_query, nq, &ar.inp[..nq as usize], &[]);
            if l.swa { ja.ncopy[0] = [ar.cat[0] as i32, ar.cat[1] as i32, ar.cat[2] as i32]; }
            else { for j in 0..3 { ja.ncopy[j][0] = ar.cat[j] as i32; } }
            let mut jm = self.mix_job(&[b0, b1], lw.msg_query as i32, 4, &ar.msg, &[]);
            for j in 0..4 { jm.ncopy[j][0] = (ar.cat[j] + E as u32) as i32; }
            self.mix(e, C_MIXA, &[ja, jm]);
            let mut cj = Vec::new();
            for j in 0..3 {
                let u = if l.swa { ar.inp[0] } else { ar.inp[j] };
                cj.push(CtrlJob { u_off: u, m_off: ar.msg[j], d_off: lw.down[j], out_off: ar.ctrlg[j], gain_off: lw.gain[j],
                                  forget_off: lw.forget[j], res_out: ar.cin[j], ss_off: ar.ssp[j], norm_w: norms[j], ctr: 8 + j as u32 });
            }
            self.ctrl_dec(e, ip, slot, &cj, None);
            xin = ar.cin;
        } else {
            let nn: Vec<i32> = if l.swa { vec![l.attn_norm] } else { norms.to_vec() };
            self.mix(e, C_MIXA, &[self.mix_job(&st, l.attn_res_query, nq, &ar.inp[..nq as usize], &nn)]);
            xin = if l.swa { [ar.inp[0]; 3] } else { [ar.inp[0], ar.inp[1], ar.inp[2]] };
        }
        let exec = crate::qualia::exec_of(ip, crate::qualia::slot_to_pass(slot));
        let in_cd = self.in_cd_tail.get();
        if !in_cd { self.record_probe_tap(e, "mix_in", exec, xin[0], E); }
        if l.swa {
            self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::MixIn, xin[0], 0, 1, 0);
        } else {
            for j in 0..3 {
                self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::MixIn, xin[j], 0, 1, 0);
            }
        }
        // ---- fused projections (one dispatch)
        let mut segs = vec![Self::seg(&l.wq, xin[0], ar.q), Self::seg(&l.wgate, xin[0], ar.gate), Self::seg(&l.wrel, xin[0], ar.rel),
                            Self::seg(&l.wsink, xin[0], ar.sink), Self::seg(&l.wk, xin[1], ar.k), Self::seg(&l.wv, xin[2], ar.v)];
        if let (Some(kp), Some(vp)) = (&l.kconvp, &l.vconvp) { segs.push(Self::seg(kp, xin[1], ar.kdyn)); segs.push(Self::seg(vp, xin[2], ar.vdyn)); }
        self.mv(e, C_QKV, &segs);
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::AttnGatePre, ar.gate, 0, 1, 0);
        if !in_cd {
            self.record_probe_tap(e, "q", exec, ar.q, NH * HD);
            self.record_probe_tap(e, "k", exec, ar.k, NKV * HD);
            self.record_probe_tap(e, "v", exec, ar.v, NKV * HD);
            self.record_probe_tap(e, "gate", exec, ar.gate, NH * HD);
            self.record_probe_tap(e, "sink", exec, ar.sink, NH);
        }
        // ---- attention (split-K) with the split combine + output gate fused into the last split per kv group
        let (kb, vb, kcap) = self.kv_slot(slot);
        let tau = if l.swa { 1.0 } else { 1.0 + self.log_alpha * (((pos + 1) as f32 / self.log_floor).max(1.0)).ln() };
        let base = AttnArgs {
            pos: pos as u32, cap: kcap, k_base: kb, v_base: vb, cs_off: cs_slot,
            q_off: ar.q, k_off: ar.k, v_off: ar.v, r_off: ar.rel, sink_off: ar.sink,
            kdyn_off: if l.swa { -1 } else { ar.kdyn as i32 }, vdyn_off: if l.swa { -1 } else { ar.vdyn as i32 }, part_off: ar.part,
            kconv_w: l.k_conv, vconv_w: l.v_conv, qclip_w: l.q_clip, relclip_w: l.rel_clip, relbias_w: l.rel_bias, tau,
            ctr: 0, gate_off: ar.gate, out_off: ar.attn_g, noown: if ro_cd { 2 } else { 0 }, gstr: kcap * HD as u32, istr: HD as u32, ..Default::default()
        };
        let nsplit;
        if self.dense_tier_on() {
            // disk tier: the keys older than the hot ring come from the file (staged in chunks, each its own dispatch writing
            // its share of the split partials); the hot ring is one more dispatch and also stores this token's K/V
            let t = self.tier.as_ref().unwrap();
            let exec = self.done.get() - 1;
            let x = t.execs.borrow()[exec];
            let chunks: Vec<(usize, Chunk)> = t.plan.borrow().iter().cloned().enumerate().filter(|(_, c)| c.exec == exec).collect();
            for (k, c) in chunks {
                self.tier_load(cx, k);
                let e = &cx.e;
                let off = ((t.half.get() * (t.stg.borrow().length() / 2) + c.off) / self.kvb) as u32;  // in cache elements
                let a = AttnArgs { nkeys: (c.c1 - c.c0) as u32, first_pos: c.c0 as u32, ring: 0, idx0: c.c0 as u32, k_base: off, v_base: off + (NKV * HD) as u32,
                                   gstr: HD as u32, istr: (2 * NKV * HD) as u32, kps: c.kps as u32, nsplit: x.nsplit as u32, sp0: c.sp0 as u32, noown: 1, pad: 1, ..base };
                e.buf(&t.stg.borrow(), 0, 3);
                self.go(e, C_ATTN, "k_attn", &a, (c.ns, NKV, 1), 128);
            }
            let e = &cx.e;
            let a = AttnArgs { nkeys: (pos + 1 - x.b) as u32, first_pos: x.b as u32, ring: 1, kps: x.kps as u32, nsplit: x.nsplit as u32, sp0: x.sp0 as u32, pad: 1, ..base };
            self.bind_kv(e, l.swa);
            self.go(e, C_ATTN, "k_attn", &a, (x.ns, NKV, 1), 128);
            let total = x.nsplit;
            nsplit = total;
        } else {
            let swa_win = self.swa_win_probe[slot] as usize;
            let swa_floor = if l.swa && self.paged_decode() { self.swa_min_kpos(seq).min(pos) } else { 0 };
            let first_pos = if l.swa { (pos + 1).saturating_sub(swa_win).max(swa_floor) } else { 0 };
            let nkeys = pos + 1 - first_pos;
            let kps = Self::split_kps(nkeys);
            let mut nsplit_local = nkeys.div_ceil(kps);
            if self.paged_decode() {
                // same split-K geometry over the page table; only the K/V row address differs from k_attn_d
                let parity = pos & 1;
                let tiered = !l.swa && self.pg_tier_on();
                let use_kivi = self.slot_kivi(l.swa);
                let kivi_bits = self.kivi_bits(l.swa);
                let tail_pos0 = self.kivi_tail_pos0(pos);
                let n_slots_k = if l.swa { self.kv_n_swa as u32 } else { self.kv_n_full as u32 };
                let slot_i = self.slot_kind[slot].1;
                let total_pages = pos / crate::paged::KV_BLK + 1;
                let sparse_ready = !l.swa && self.sparse_can_select(seq, total_pages);
                let sparse_active = sparse_ready && (!tiered || (seq == 0 && cx.cb.is_some()));
                let (stage_pages, res_page) = if tiered {
                    let d = self.pgd();
                    let d = d.as_ref().unwrap();
                    (2 * d.per_half, d.res_page.get())
                } else { (0, 0) };

                if sparse_active {
                    // Paged sparse full-attention: score candidate pages on GPU via Quest summaries,
                    // pick top-K + sink + recent. Resident mode runs 100% on GPU via `sparse_select_gpu`
                    // (ZERO CPU sync, works on any stream and inside pipelined `step_single_sampled`!).
                    // `--kv-disk` mode falls back to `sparse_score_and_select` to stage only selected cold pages.
                    let kname = if use_kivi { "k_attn_paged_kivi_sparse_d" } else { "k_attn_paged_sparse_d" };
                    if tiered {
                        let list_slot = self.page_set_slot(seq, 1, true);
                        let sel = self.sparse_score_and_select(cx, seq, list_slot, slot_i, total_pages, ar.q, ar.sink, l.q_clip, tau, parity);
                        let (stein_lo, stein_hi) = self.stein_tok_ptr(list_slot);
                        let sel_base = (list_slot * self.list_stride()) as u32;
                        let (cold_sel, hot_sel) = crate::sparse::partition_disk_pages(&sel, res_page);
                        assert!(!hot_sel.is_empty(), "current position page must be resident");
                        if let Some(st) = self.sparse.borrow().as_ref() {
                            st.disk_pages_read.set(st.disk_pages_read.get() + cold_sel.len() as u64);
                            st.disk_pages_skipped.set(st.disk_pages_skipped.get() + res_page.saturating_sub(cold_sel.len()) as u64);
                        }
                        let per_half = { self.pgd().as_ref().unwrap().per_half };
                        let (pps_c, nsp_c) = if cold_sel.is_empty() { (1, 0) } else {
                            let (p, _) = crate::sparse::sparse_split_pages(cold_sel.len(), MAX_SPLIT / 2);
                            let p = p.min(per_half).max(1);
                            (p, cold_sel.len().div_ceil(p))
                        };
                        let (pps_h, nsp_h) = crate::sparse::sparse_split_pages(hot_sel.len(), MAX_SPLIT - nsp_c);
                        let tot_sp = nsp_c + nsp_h;
                        nsplit_local = tot_sp;
                        let rounds = crate::sparse::sparse_disk_rounds(cold_sel.len(), pps_c, per_half);
                        for r in rounds {
                            self.pg_sparse_round(cx, r, &cold_sel, slot_i, parity);
                            let e = &cx.e;
                            let d = self.pgd();
                            let db = d.as_ref().unwrap();
                            let sa = SparseAttnArgs {
                                pa: PagedAttnArgs {
                                    a: AttnArgs { nkeys: ((r.sel1 - r.sel0) * crate::paged::KV_BLK) as u32, first_pos: 0, ring: 0,
                                                  kps: (pps_c * crate::paged::KV_BLK) as u32, nsplit: tot_sp as u32, sp0: r.split0 as u32,
                                                  noown: 1, pad: 1, ..base },
                                    n_pages: stage_pages as u32, slot: 0, pt_wrap: 0, pad: (slot_i + 1) as u32, local_n: 0, local_idx: 0, local_row_bytes: 0, hot_desc_lo: 0, hot_desc_hi: 0, stein_lo, stein_hi,
                                },
                                n_sel: (r.sel1 - r.sel0) as u32, pps: pps_c as u32, sel_off: sel_base + r.sel0 as u32, pad0: 0,
                            };
                            e.buf(&db.stg.borrow(), 0, 3);
                            e.buf(&db.tabs[parity], 0, 8);
                            e.buf(self.page_sets.as_ref().unwrap(), 0, 9);
                            drop(d);
                            if use_kivi {
                                let ksa = KiviSparseAttnArgs { sa, n_slots: 1, seq: 0, tail_pos0, kivi_bits };
                                self.go(e, C_ATTN, kname, &ksa, (r.split1 - r.split0, NKV, 1), 128);
                            } else {
                                self.go(e, C_ATTN, kname, &sa, (r.split1 - r.split0, NKV, 1), 128);
                            }
                            e.unbind(9);
                        }
                        let e = &cx.e;
                        let (n_pages, wrap) = {
                            let pg = self.paged.borrow();
                            let p = pg.as_ref().unwrap();
                            (p.full.n_pages as u32, p.seqs[seq].full.wrap)
                        };
                        let sa = SparseAttnArgs {
                            pa: PagedAttnArgs {
                                a: AttnArgs { nkeys: (hot_sel.len() * crate::paged::KV_BLK) as u32, first_pos: 0, ring: 0,
                                              kps: (pps_h * crate::paged::KV_BLK) as u32, nsplit: tot_sp as u32, sp0: nsp_c as u32,
                                              pad: 1, ..base },
                                n_pages, slot: slot_i as u32, pt_wrap: wrap, pad: 0,
                                local_n: 0, local_idx: 0, local_row_bytes: 0, hot_desc_lo: 0, hot_desc_hi: 0, stein_lo, stein_hi,
                            },
                            n_sel: hot_sel.len() as u32, pps: pps_h as u32, sel_off: sel_base + cold_sel.len() as u32, pad0: 0,
                        };
                        self.bind_paged(e, seq, false, parity);
                        e.buf(self.page_sets.as_ref().unwrap(), 0, 9);
                        if use_kivi {
                            let ksa = KiviSparseAttnArgs { sa, n_slots: n_slots_k, seq: seq as u32, tail_pos0, kivi_bits };
                            self.go(e, C_ATTN, kname, &ksa, (nsp_h, NKV, 1), 128);
                        } else {
                            self.go(e, C_ATTN, kname, &sa, (nsp_h, NKV, 1), 128);
                        }
                        e.unbind(8);
                        e.unbind(9);
                    } else {
                        // Resident / Host-RAM sparse full-attention: zero-sync GPU Quest scoring + top-K selection
                        // + optional VRAM hot-page cache & async dual-topK prefetch (`--kv-host --sparse-topk`).
                        // During contrast tails (`in_cd_tail`), keep hot-cache/prefetch state untouched.
                        let list_slot = self.page_set_slot(seq, 1, true);
                        let in_cd = self.in_cd_tail.get();
                        let (sel_off, n_sel) = if in_cd {
                            let req = QuestSelectReq {
                                seq, list_slot, total_pages, cand_end: None,
                                q_off: ar.q, q_len: 1, sink_off: ar.sink, tau, parity, emit_pf: false,
                            };
                            self.sparse_select_batch_gpu(&cx.e, slot_i, l.q_clip, &[req])[0]
                        } else {
                            self.sparse_select_gpu(&cx.e, seq, list_slot, slot_i, total_pages, ar.q, ar.sink, l.q_clip, tau, parity)
                        };
                        let (stein_lo, stein_hi) = self.stein_tok_ptr(list_slot);
                        let (hot_desc_lo, hot_desc_hi) = if in_cd {
                            (0u32, 0u32)
                        } else {
                            let hot_req = HotReq {
                                seq,
                                sel_off,
                                n_sel,
                                sealed_lim: pos / crate::paged::KV_BLK,
                                pf_off: (self.pf_list_slot(seq) * self.list_stride()) as u32,
                                par: parity,
                            };
                            self.hot_cache_sync_and_prefetch(slot_i, &[hot_req]);
                            self.hot_cache_desc_ptr()
                        };
                        let (pps, nsp) = crate::sparse::sparse_split_pages(n_sel, MAX_SPLIT);
                        nsplit_local = nsp;
                        let e = &cx.e;
                        self.bind_paged(e, seq, false, parity);
                        e.buf(self.page_sets.as_ref().unwrap(), 0, 9);
                        let (n_pages, wrap) = {
                            let pg = self.paged.borrow();
                            let p = pg.as_ref().unwrap();
                            (p.full.n_pages as u32, p.seqs[seq].full.wrap)
                        };
                        let sa = SparseAttnArgs {
                            pa: PagedAttnArgs {
                                a: AttnArgs { nkeys: (n_sel * crate::paged::KV_BLK) as u32, first_pos: 0, ring: 0,
                                              kps: (pps * crate::paged::KV_BLK) as u32, nsplit: nsp as u32, pad: 0, ..base },
                                n_pages, slot: slot_i as u32, pt_wrap: wrap, pad: 0, local_n: 0, local_idx: 0, local_row_bytes: 0,
                                hot_desc_lo, hot_desc_hi, stein_lo, stein_hi,
                            },
                            n_sel: n_sel as u32, pps: pps as u32, sel_off, pad0: 0,
                        };
                        if use_kivi {
                            let ksa = KiviSparseAttnArgs { sa, n_slots: n_slots_k, seq: seq as u32, tail_pos0, kivi_bits };
                            self.go(e, C_ATTN, kname, &ksa, (nsp, NKV, 1), 128);
                        } else {
                            self.go(e, C_ATTN, kname, &sa, (nsp, NKV, 1), 128);
                        }
                        e.unbind(8);
                        e.unbind(9);
                    }
                } else if tiered {
                    // the cold splits read the file: each staging round is its own dispatch over the same
                    // split-K geometry, and the resident pages finish the remaining splits
                    let kname = if use_kivi { "k_attn_paged_kivi_d" } else { "k_attn_paged_d" };
                    let (b, rkps) = { let d = self.pgd(); d.as_ref().unwrap().boundary.get() };
                    let sp0 = b / rkps;
                    let rounds: Vec<crate::pgdisk::Round> = self.pgd().as_ref().unwrap().rounds.borrow().clone();
                    for r in rounds {
                        self.pg_round(cx, r, slot_i, parity);
                        let e = &cx.e;
                        let d = self.pgd();
                        let db = d.as_ref().unwrap();
                        let pa = PagedAttnArgs { a: AttnArgs { nkeys: ((r.split1 - r.split0) * rkps) as u32, first_pos: (r.split0 * rkps) as u32,
                                                               ring: 0, kps: rkps as u32, nsplit: nsplit_local as u32, sp0: r.split0 as u32,
                                                               noown: 1, pad: 1, ..base },
                                                 n_pages: stage_pages as u32, slot: 0, pt_wrap: 0, pad: (slot_i + 1) as u32, local_n: 0, local_idx: 0, local_row_bytes: 0, hot_desc_lo: 0, hot_desc_hi: 0, stein_lo: 0, stein_hi: 0};
                        e.buf(&db.stg.borrow(), 0, 3);
                        e.buf(&db.tabs[parity], 0, 8);
                        drop(d);
                        if use_kivi {
                            let ka = KiviAttnArgs { pa, n_slots: 1, seq: 0, tail_pos0, kivi_bits };
                            self.go(e, C_ATTN, kname, &ka, (r.split1 - r.split0, NKV, 1), 128);
                        } else {
                            self.go(e, C_ATTN, kname, &pa, (r.split1 - r.split0, NKV, 1), 128);
                        }
                    }
                    let e = &cx.e;
                    let (n_pages, wrap) = {
                        let pg = self.paged.borrow();
                        let p = pg.as_ref().unwrap();
                        (p.full.n_pages as u32, p.seqs[seq].full.wrap)
                    };
                    let pa = PagedAttnArgs { a: AttnArgs { nkeys: (pos + 1 - b) as u32, first_pos: b as u32, ring: 0,
                                                           kps: rkps as u32, nsplit: nsplit_local as u32, sp0: sp0 as u32, pad: 1, ..base },
                                             n_pages, slot: slot_i as u32, pt_wrap: wrap, pad: 0, local_n: 0, local_idx: 0, local_row_bytes: 0, hot_desc_lo: 0, hot_desc_hi: 0, stein_lo: 0, stein_hi: 0};
                    self.bind_paged(e, seq, false, parity);
                    if use_kivi {
                        let ka = KiviAttnArgs { pa, n_slots: n_slots_k, seq: seq as u32, tail_pos0, kivi_bits };
                        self.go(e, C_ATTN, kname, &ka, (nsplit_local - sp0, NKV, 1), 128);
                    } else {
                        self.go(e, C_ATTN, kname, &pa, (nsplit_local - sp0, NKV, 1), 128);
                    }
                    e.unbind(8);
                    if !in_cd && self.kv_writes[slot] {
                        self.fakequant_paged(e, seq, l.swa, slot, parity, pos, 1);
                    }
                } else {
                    let (n_pages, wrap) = {
                        let pg = self.paged.borrow();
                        let p = pg.as_ref().unwrap();
                        if l.swa { (p.swa.n_pages as u32, p.seqs[seq].swa.wrap) } else { (p.full.n_pages as u32, p.seqs[seq].full.wrap) }
                    };
                    // a range the stream's page table does not map whole is read as its mapped page
                    // set (slot 9): the decode kernel's LISTED instantiation, the one --sparse-topk drives
                    let kind = if l.swa { 0 } else { 1 };
                    let slot_ps = self.page_set_slot(seq, kind, true);
                    let set = self.page_set(seq, kind, first_pos / crate::paged::KV_BLK, pos / crate::paged::KV_BLK, slot_ps, false);
                    self.bind_paged(e, seq, l.swa, parity);
                    if let Some((sel_off, n_sel)) = set {
                        // the same keys-per-split geometry over the list: `pps` pages per split
                        let pps = kps.div_ceil(crate::paged::KV_BLK).max(1);
                        nsplit_local = (n_sel as usize).div_ceil(pps);
                        let sa = SparseAttnArgs {
                            // `first_pos` keeps the window floor: a list starts on a page boundary and its first
                            // page may hold keys older than the window, which the kernel's lower bound drops
                            pa: PagedAttnArgs { a: AttnArgs { nkeys: n_sel * crate::paged::KV_BLK as u32, first_pos: first_pos as u32, ring: 0,
                                                              kps: (pps * crate::paged::KV_BLK) as u32, nsplit: nsplit_local as u32, pad: 0, ..base },
                                                n_pages, slot: slot_i as u32, pt_wrap: wrap, pad: 0, local_n: 0, local_idx: 0, local_row_bytes: 0, hot_desc_lo: 0, hot_desc_hi: 0, stein_lo: 0, stein_hi: 0},
                            n_sel, pps: pps as u32, sel_off, pad0: 0,
                        };
                        e.buf(self.page_sets.as_ref().unwrap(), 0, 9);
                        if use_kivi {
                            let ksa = KiviSparseAttnArgs { sa, n_slots: n_slots_k, seq: seq as u32, tail_pos0, kivi_bits };
                            self.go(e, C_ATTN, "k_attn_paged_kivi_sparse_d", &ksa, (nsplit_local, NKV, 1), 128);
                        } else {
                            self.go(e, C_ATTN, "k_attn_paged_sparse_d", &sa, (nsplit_local, NKV, 1), 128);
                        }
                        e.unbind(9);
                    } else if use_kivi {
                        // KIVI page-aligned split-K: align span start to `first_pos & !31` so every outer
                        // 32-key iteration is one exact physical page; true `first_pos` drops masked prefix rows.
                        let nkeys_span = (pos + 1) - (first_pos & !(crate::paged::KV_BLK - 1));
                        let kps_k = Self::split_kps(nkeys_span);
                        nsplit_local = nkeys_span.div_ceil(kps_k);
                        let pa = PagedAttnArgs {
                            a: AttnArgs {
                                nkeys: nkeys_span as u32, first_pos: first_pos as u32, ring: 0,
                                kps: kps_k as u32, nsplit: nsplit_local as u32, pad: 0, ..base
                            },
                            n_pages, slot: slot_i as u32, pt_wrap: wrap, pad: 0,
                            local_n: 0, local_idx: 0, local_row_bytes: 0, hot_desc_lo: 0, hot_desc_hi: 0, stein_lo: 0, stein_hi: 0,
                        };
                        let ka = KiviAttnArgs { pa, n_slots: n_slots_k, seq: seq as u32, tail_pos0, kivi_bits };
                        self.go(e, C_ATTN, "k_attn_paged_kivi_d", &ka, (nsplit_local, NKV, 1), 128);
                    } else {
                        let pa = PagedAttnArgs { a: AttnArgs { nkeys: nkeys as u32, first_pos: (pos + 1 - nkeys) as u32, ring: 0,
                                                               kps: kps as u32, nsplit: nsplit_local as u32, pad: 0, ..base },
                                                 n_pages, slot: slot_i as u32, pt_wrap: wrap, pad: 0, local_n: 0, local_idx: 0, local_row_bytes: 0, hot_desc_lo: 0, hot_desc_hi: 0, stein_lo: 0, stein_hi: 0};
                        self.go(e, C_ATTN, "k_attn_paged_d", &pa, (nsplit_local, NKV, 1), 128);
                    }
                    e.unbind(8);
                    if !in_cd && self.kv_writes[slot] {
                        self.fakequant_paged(e, seq, l.swa, slot, parity, pos, 1);
                    }
                }
            } else {
                // ---- attention (split-K) with the split combine + output gate fused into the last split per kv group
                self.bind_kv(e, l.swa);
                let aa = AttnArgs { nkeys: nkeys as u32, first_pos: (pos + 1 - nkeys) as u32, ring: l.swa as u32, kps: kps as u32, nsplit: nsplit_local as u32,
                                    pad: 0, ..base };
                // k_attn_d is src/hip_attn.hip's copy of the generated kernel with the value pass's eight
                // loads issued up front (bit-identical; the tier and prune paths above keep k_attn)
                self.go(e, C_ATTN, "k_attn_d", &aa, (nsplit_local, NKV, 1), 128);
            }
            nsplit = nsplit_local;
        }
        let e = &cx.e;
        let need_combine = self.dense_tier_on() || (!l.swa && self.pg_tier_on());
        if need_combine {
            let ca = CombineArgs { part_off: ar.part, nsplit: nsplit as u32, gate_off: ar.gate, out_off: ar.attn_g };
            self.go(e, C_COMB, "k_attn_combine", &ca, (NH, 1, 1), 128);
        }
        // ---- output projection + post-conv (+ residual unless this layer starts a new block)
        if !in_cd { self.record_probe_tap(e, "attn_z", exec, ar.attn_g, NH * HD); }
        let block_start = ip % BLOCK == 0;
        let mut live: Vec<usize> = blocks.clone(); live.push(cur); live.extend_from_slice(pinned);
        let mid = va.alloc(&live);
        let mut so = Self::seg(&l.wo, ar.attn_g, Arena::vec(mid));
        so.epi = if ro_cd { 3 } else { 1 }; so.res_off = if block_start { -1 } else { Arena::vec(cur) as i32 };
        so.cs_off = cs_slot + (2 * NKV * HD * 3) as u32; so.convw_off = l.attn_post_conv;
        self.mv(e, C_WO, &[so]);
        self.eval_qualia_res_probe(e, ip, slot, false, Arena::vec(mid), 0, 1);
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::PostAttn, Arena::vec(mid), 0, 1, 0);
        self.apply_qualia_lowrank(e, ip, slot, crate::qualia::BiasTarget::PostAttn, xin[0], Arena::vec(mid), 0, 1);
        if !in_cd { self.record_probe_tap(e, "res_post_attn", exec, Arena::vec(mid), E); }
        if block_start { blocks.push(cur); }
        // ---- FFN input: depth mix (+ control) -> normalized
        let mut st = blocks.clone(); st.push(mid);
        // INK_FUSE_MIX: the mix runs on block 0 of the matvec that consumes it (ctrl_dec's controller, or the
        // router) instead of a dispatch of its own; default is the two-dispatch path
        let fuse = fuse_mix() && !self.probe_wants("ffn_in", exec);
        let (x_off, mixf) = if let Some(lw) = ctl {
            let mut jf = self.mix_job(&st, l.ffn_res_query as i32, 1, &[ar.fin], &[]);
            jf.ncopy[0][0] = ar.cat[3] as i32;
            let job = CtrlJob { u_off: ar.fin, m_off: ar.msg[3], d_off: lw.down[3], out_off: ar.ctrlg[3], gain_off: lw.gain[3],
                                forget_off: lw.forget[3], res_out: ar.finc, ss_off: ar.ssp[3], norm_w: l.ffn_norm as i32, ctr: 11 };
            if fuse {
                self.ctrl_dec(e, ip, slot, &[job], Some(&jf));
            } else {
                self.mix(e, C_MIXF, &[jf]);
                self.ctrl_dec(e, ip, slot, &[job], None);
            }
            (ar.finc, None)
        } else {
            let jf = self.mix_job(&st, l.ffn_res_query as i32, 1, &[ar.fin], &[l.ffn_norm as i32]);
            if fuse { (ar.fin, Some(jf)) } else { self.mix(e, C_MIXF, &[jf]); (ar.fin, None) }
        };
        if !in_cd { self.record_probe_tap(e, "ffn_in", exec, x_off, E); }
        // ---- router with fused top-k (split only when RouterLogit/RouteSoft/probe/scores active)
        let sel = ar.sel_log + ((self.done.get() - 1) * 16) as u32;
        let split_router = self.qualia_needs_split_router(ip, slot);
        let rpost = MvArgs { post: (!split_router) as u32, ctr: 12, bias_off: l.exp_bias, sel_off: sel, wscale: self.wscale, ..Default::default() };
        self.mv_post_mix(e, C_ROUTER, &[Self::seg_pb(l.router, NEXP as u32, E as u32, x_off, ar.rlog)], rpost, mixf.as_ref());
        if split_router {
            self.eval_qualia_route_soft(e, ip, slot, ar.rlog, 0, 1);
            self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::RouterLogit, ar.rlog, 0, 1, 0);
            if !in_cd {
                self.record_route_logits(e, exec, ar.rlog);
                self.record_probe_tap(e, "rlog", exec, ar.rlog, NEXP);
            }
            self.run_topk_strided(e, ar.rlog, l.exp_bias, sel, 0, 1);
        }
        if !in_cd { self.record_probe_tap(e, "sel", exec, sel, 2 * TOPK); }
        let mut live: Vec<usize> = blocks.clone(); live.push(mid); live.extend_from_slice(pinned);
        let out = va.alloc(&live);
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
            convw_off: l.ffn_post_conv, pad: [0; 3],
        };
        // ---- experts
        // ---- host-tiered experts: the weights are in pinned host RAM already, so compute the whole branch
        // there (src/cpu_moe.rs) and leave the GPU only the short-conv epilogue. 9 KiB down + 9 KiB up
        // instead of ~46 MiB of expert weights per layer.
        let cpu_side = if ws_acq.is_some() {
            crate::cpu_moe::MoeSide::None
        } else {
            self.cpu_moe.borrow().as_ref().map_or(crate::cpu_moe::MoeSide::None, |c| c.sides(l.gu.off, l.dn.off))
        };
        if cpu_side == crate::cpu_moe::MoeSide::Both {
            self.moe_cpu(e, &ma, l);
        } else {
            // hip_dec.hip: 2 expert columns (4 rows) per wave, 4 waves per block
            self.go(e, C_GU, "k_moe_gu", &ma, (FF / 4, TOPK, 1), 128);
            // hip_dec.hip: rows per wave in MoeArgs.pad0 (4 default / 8 strict); 4 waves per block.
            // pad1 = 1 asks k_moe_down for the exact fp32-activation IQ4_NL dot; the default stages the
            // TOPK experts' SiTU activations as int8 (sdot4), which is 2x the GB/s in hip/gemmtest
            // (449 vs 224, 799 vs 398 GMAC/s) for a ~3e-3 activation error the greedy gates do not see.
            // INK_STRICT_PARITY=1 keeps the exact dot, like the rest of that geometry.
            let dn_rw: u32 = if strict_parity() { 8 } else { 4 };
            let dn_exact: u32 = strict_parity() as u32;
            let ma = MoeArgs { pad: [dn_rw, dn_exact, if ro_cd { 2 } else { 0 }], ..ma };
            self.go(e, C_DOWN, "k_moe_down", &ma, ((E as u32 / dn_rw / 4) as usize, 1, 1), 128);
        }
        if let Some((slot_idx, _, _)) = ws_acq {
            self.wstream_release(e, ip, slot_idx);
        }
        self.eval_qualia_res_probe(e, ip, slot, true, Arena::vec(out), 0, 1);
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::PostFfn, Arena::vec(out), 0, 1, 0);
        self.apply_qualia_lowrank(e, ip, slot, crate::qualia::BiasTarget::PostFfn, x_off, Arena::vec(out), 0, 1);
        if !in_cd { self.record_probe_tap(e, "res_post_ffn", exec, Arena::vec(out), E); }
        self.last_out.set(out); self.last_mid.set(mid);
        out
    }

    /// The expert FFN of one decode step on the CPU (see `cpu_moe`): the branch itself runs on the host
    /// and the GPU only does the short-conv epilogue and the residual (`k_postconv_b` + `k_state_upd`,
    /// the pair the batched path already uses), so the conv state never leaves the device. This issues no
    /// GPU expert dispatch of its own: the geometry of `k_moe_gu`/`k_moe_down` lives in `layer` alone.
    pub(super) fn moe_cpu(&self, e: &Enc, ma: &MoeArgs, l: &Layer) {
        let ar = self.ar;
        let gu_row = l.gu.row_bytes as usize;
        let dn_row = l.dn.row_bytes as usize;
        let gu_ty = crate::cpu_moe::GuTy::from_gguf(l.gu.ty).expect("cpu_moe: unsupported gate_up quant type");
        let dn_ty = crate::cpu_moe::DnTy::from_gguf(l.dn.ty).expect("cpu_moe: unsupported down quant type");
        let stream = self.gpu.stream();
        let act = self.act.borrow();
        let arena = act.dev_ptr();
        let yd = unsafe { (arena as *mut u8).add(ar.act as usize * 4) };
        {
            let mut cm_ref = self.cpu_moe.borrow_mut();
            let cm = cm_ref.as_mut().unwrap();
            // the host addresses (for an adopted half-tiered layer that is our own copy of the tensor)
            let (gp, dp) = cm.expert_ptrs(l.gu.off, l.dn.off).unwrap();
            let y = cm.layer(stream, arena, ma.x_off, ma.sel_off, gp, gu_row, gu_ty, dp, dn_row, dn_ty, ma.beta, ma.lbeta);
            unsafe { crate::cpu_moe::upload(stream, yd, y.as_ptr(), y.len() * 4) };
        }
        let cv = ConvBArgs { y_off: ar.act, ldy: E as u32, res_off: ma.res_off as u32, out_off: ma.out_off, cs_off: ma.cs_off, convw_off: ma.convw_off, has_res: 1, pad: 0 };
        self.go(e, C_DOWN, "k_postconv_b", &cv, (E / 256, 1, 1), 256);
        if !self.ro_cd_tail.get() {
            let su = StateArgs { x_off: ar.act, ldx: E as u32, cs_off: ma.cs_off, nch: E as u32, t: 1, pad: [0; 3] };
            self.go(e, C_DOWN, "k_state_upd", &su, (E / 256, 1, 1), 256);
        }
    }

    /// Host-tiered CPU expert FFN for batched decode (`B=1..4`) and packed multi-stream speculative
    /// verify (`T=1..8`, including Dual-Row Loop-CD Tail): computes each slice `t` on the CPU where
    /// the host-tiered weights already live and uploads raw expert output `y` into
    /// `d.buf[t * d.stride + out_off]`. Caller runs `run_verify_postconv(..., pad0=0)` on GPU for
    /// the 4-tap short-conv + residual epilogue.
    pub(super) fn moe_cpu_batch(&self, d: &BatchDec, ntok: usize, x_off: u32, sel_off: u32, out_off: u32, l: &Layer) {
        let gu_row = l.gu.row_bytes as usize;
        let dn_row = l.dn.row_bytes as usize;
        let gu_ty = crate::cpu_moe::GuTy::from_gguf(l.gu.ty).expect("cpu_moe: unsupported gate_up quant type");
        let dn_ty = crate::cpu_moe::DnTy::from_gguf(l.dn.ty).expect("cpu_moe: unsupported down quant type");
        let stream = self.gpu.stream();
        let arena = d.buf.dev_ptr();
        let mut cm_ref = self.cpu_moe.borrow_mut();
        let cm = cm_ref.as_mut().unwrap();
        let (gp, dp) = cm.expert_ptrs(l.gu.off, l.dn.off).unwrap();
        for t in 0..ntok {
            let base = (t * d.stride) as u32;
            let y = cm.layer(
                stream, arena, base + x_off, base + sel_off,
                gp, gu_row, gu_ty, dp, dn_row, dn_ty, self.situ_beta, self.situ_lbeta,
            );
            let yd = unsafe { (arena as *mut u8).add((base + out_off) as usize * 4) };
            unsafe { crate::cpu_moe::upload(stream, yd, y.as_ptr(), y.len() * 4) };
        }
    }

}
