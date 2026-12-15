//! Chunked single-stream and packed multi-sequence paged prefill.

use super::*;

/// Offsets into the packed META buffer (`encode_prefill_packed_core` builds it; the per-layer
/// dispatch and the INK_LOOP_KV backup read from it).
type PackedMetaOffs = (
    usize, // META slot
    u32, u32, u32, u32, u32, // tok_seg, seg_seq, seg_t0, seg_len, seg_p0
    u32, u32, usize, // qtiles, per-tile SWA key floor, n_qtiles (the first tile size)
    u32, u32, usize, // the same for the second tile size
    bool, usize, // any_swa_wrap, n_segs
    [u32; 8], // per-tile page-set list offset / key count, [kind][tile size]
    [[u32; 2]; 2], [u32; 2], [(u32, usize); 2], // kivi tail_pos0, kivi local rows, seal descriptors
    [u32; 2], // per-tile fused-fold word, [tile size]
);

/// Offsets into `packed_meta` for single-stream sparse prefill's 1-launch `k_attn_b_*_packed`.
type SingleSparseMeta = (usize, usize, u32, u32, u32, u32, u32, u32, bool, bool);

/// Layout returned by Gigadecode Lazy Soft-APC CB #1 (`encode_prefill_packed_lazy_p1`) so CB #2
/// can scatter contrasted logits/topk back into `self.act`.
pub(super) struct LazyPackedP1 {
    pub logits_off: u32,
    pub row_stride: usize,
    pub amax_rel: u32,
    pub fout_src_off: u32,
    pub snap_nvec: usize,
    pub want_tok_idxs: Vec<usize>,
}

#[derive(Clone, Copy)]
pub(super) struct PfSparseSub {
    seq: usize,
    list_slot: usize,
    q_tok_idx: usize,
    q_len: u32,
    q_pos: usize,
    done_pages: usize,
    total_pages: usize,
    cand_end: Option<usize>,
    emit_pf: bool,
}

impl Engine {
    /// Opt-in fast approximate prefill (`--prefill-fast`): outside the trailing 512-token exact
    /// window, use MoE top-6 and a 256-token SWA window (~1.18x prefill, KLD 0.004..0.009).
    pub fn set_prefill_fast(&self, on: bool) { self.pf_fast.set(on); }
    pub fn prefill_fast(&self) -> bool { self.pf_fast.get() }
    #[inline] pub fn pf_topk_now(&self) -> usize { if self.pf_cheat.get() { 6 } else { TOPK } }
    #[inline] pub fn pf_swa_now(&self) -> usize { if self.pf_cheat.get() { self.swa_win.min(256) } else { self.swa_win } }
    #[inline] pub fn pf_tail_tokens(&self) -> usize { 512 }

    // ======================================================================== batched prefill
    pub(super) fn gemm(&self, e: &Enc, cls: u32, segs: &[GSeg], t: usize) {
        if self.skip.get() & (1 << cls) != 0 { return; }
        // dense segments go to the int8 consumer (k_gemm_qx) by default, or to the fdot2 fp16 consumer
        // (k_gemm_p) with INK_PF_F16=1, and to the legacy 64-row FMA consumer (k_gemm) with
        // INK_PF_LEGACY=1; the expert GEMMs pick their own kernel in `layer_b`
        if self.pf_f16 || self.pf_legacy { self.gemm_f16(e, cls, segs, t); }
        else { self.gemm_i8(e, cls, segs, t); }
    }

    /// Fused multi-input int8 dense GEMM: deduplicates unique `(in_off, K)` input slabs across all
    /// segments in `segs`, quantizes each unique input once into consecutive aligned slices of `self.xq`
    /// (`k_quant8`), and launches ONE fused `k_gemm_qx` (64x64 live-col) or `k_gemm_qx32` (32x32 live-col)
    /// dispatch. Eliminates 5-way QKV fragmentation on loop layers and fills all 60 CUs on narrow `wo`.
    pub(super) fn gemm_i8(&self, e: &Enc, cls: u32, segs: &[GSeg], t: usize) {
        let int8 = |s: &GSeg| s.in2 == 0 && s.k % 32 == 0
            && matches!(s.wtype, T_Q4_K | T_Q6_K | T_Q8_0 | T_IQ4_NL | T_IQ4_XS);
        if !segs.iter().all(int8) { return self.gemm_f16(e, cls, segs, t); }
        for chunk in segs.chunks(10) {
            self.gemm_i8_group(e, cls, chunk, t);
        }
    }

    pub(super) fn gemm_i8_group(&self, e: &Enc, cls: u32, segs: &[GSeg], t: usize) {
        // Deduplicate (in_off, k) inputs so multi-input QKV (xin[0], xin[1], xin[2]) runs in 1 GEMM!
        let mut uniq: [(u32, u32, usize, usize); 10] = [(0, 0, 0, 0); 10];
        let mut n_uniq = 0usize;
        let mut seg_u = [0usize; 10];
        let mut q_total = 0usize;
        let mut s_floats = 0usize;
        for (si, sg) in segs.iter().enumerate() {
            let mut found = None;
            for u in 0..n_uniq {
                if uniq[u].0 == sg.in_off && uniq[u].1 == sg.k {
                    found = Some(u);
                    break;
                }
            }
            let u = if let Some(u) = found {
                u
            } else {
                let u = n_uniq;
                let k = sg.k as usize;
                let qb = (t * k).div_ceil(64) * 64;
                let sf = (t * (k / 32)).div_ceil(16) * 16;
                uniq[u] = (sg.in_off, sg.k, q_total, s_floats);
                q_total += qb;
                s_floats += sf;
                n_uniq += 1;
                u
            };
            seg_u[si] = u;
        }
        let s_total = s_floats * 4;
        self.ensure_xq(q_total + s_total);
        let xq = self.xq.borrow();
        let Some(xq) = xq.as_ref() else { return self.gemm_f16(e, cls, segs, t) };
        e.pso(&self.gpu.pso("k_quant8"));
        e.buf(&self.w, 0, 0);
        e.buf(&self.pb, 0, 1);
        e.buf(&self.act.borrow(), 0, 2);
        e.buf(xq, 0, 3);
        e.buf(xq, q_total, 4);
        for u in 0..n_uniq {
            let (in_off, ku, q_off, s_off) = uniq[u];
            let k = ku as usize;
            let qa = QuantArgs {
                src_off: in_off, src_stride: ku, rows: t as u32, k: ku,
                dst_off: q_off as u32, dst_stride: ku, s_off: s_off as u32, s_stride: (k / 32) as u32,
            };
            e.bytes(&qa, 5);
            e.dispatch(((t * (k / 32)).div_ceil(256), 1, 1), 256);
        }
        e.barrier();
        let tiles_64: u32 = segs.iter().map(|s| s.nrows.div_ceil(64)).sum();
        let use_qx32 = t <= 96 && (tiles_64 as usize) * t.div_ceil(64) < 90;
        let row_tile = if use_qx32 { 32u32 } else { 64u32 };
        let col_tile = if use_qx32 { 32usize } else { 64usize };
        let mut a = QxArgs { nseg: segs.len() as u32, t: t as u32, q_off: 0, s_off: 0, ..Default::default() };
        let mut tiles = 0u32;
        for (i, sg) in segs.iter().enumerate() {
            let (_, _, q_off, s_off) = uniq[seg_u[i]];
            a.seg[i] = QxSeg {
                w_lo: sg.w_lo, w_hi: sg.w_hi, row_bytes: sg.row_bytes, wtype: sg.wtype, nrows: sg.nrows,
                k: sg.k, tile_start: tiles, out_off: sg.out_off, ldo: sg.ldo, wsrc: sg.wsrc,
                q_off: q_off as u32, s_off: s_off as u32,
            };
            tiles += sg.nrows.div_ceil(row_tile);
        }
        e.pso(&self.gpu.pso(if use_qx32 { "k_gemm_qx32" } else { "k_gemm_qx" }));
        e.buf(&self.w, 0, 0);
        e.buf(&self.pb, 0, 1);
        e.buf(&self.act.borrow(), 0, 2);
        e.buf(xq, 0, 3);
        e.buf(xq, q_total, 4);
        e.bytes(&a, 5);
        e.dispatch((tiles as usize, t.div_ceil(col_tile), 1), 128);
        e.barrier();
        self.rebind_base(e);
    }

    /// Run the shared target LM head (`self.output`) for DSpark using `k_quant8` + `k_gemm_qx`,
    /// reading `self.output` ONCE across up to 64 draft hidden rows instead of `k_dspark_mm`'s 8-row tiles.
    pub fn dspark_lm_head_qx(
        &self,
        e: &Enc,
        x_buf: &Buf,
        x_off_floats: u32,
        out_buf: &Buf,
        out_off_floats: u32,
        out_stride: u32,
        n_vocab: usize,
        ntok: usize,
    ) {
        assert!(ntok >= 1 && ntok <= MAX_BATCH, "dspark_lm_head_qx ntok={ntok}");
        let k = E;
        let qbytes = (ntok * k).div_ceil(64) * 64;
        let sbytes = ntok * (k / 32) * 4;
        self.ensure_xq(qbytes + sbytes);
        let xq = self.xq.borrow();
        let xq = xq.as_ref().expect("dspark_lm_head_qx xq");
        let qa = QuantArgs {
            src_off: x_off_floats, src_stride: k as u32, rows: ntok as u32, k: k as u32,
            dst_off: 0, dst_stride: k as u32, s_off: 0, s_stride: (k / 32) as u32,
        };
        e.pso(&self.gpu.pso("k_quant8"));
        e.buf(&self.w, 0, 0);
        e.buf(&self.pb, 0, 1);
        e.buf(x_buf, 0, 2);
        e.buf(xq, 0, 3);
        e.buf(xq, qbytes, 4);
        e.bytes(&qa, 5);
        e.dispatch(((ntok * (k / 32)).div_ceil(256), 1, 1), 256);
        e.barrier();
        let nrows = (n_vocab as u32).min(self.output.rows);
        let tiles = nrows.div_ceil(64);
        let mut a = QxArgs { nseg: 1, t: ntok as u32, q_off: 0, s_off: 0, ..Default::default() };
        a.seg[0] = QxSeg {
            w_lo: self.output.off as u32,
            w_hi: (self.output.off >> 32) as u32,
            row_bytes: self.output.row_bytes,
            wtype: self.output.ty,
            nrows,
            k: k as u32,
            tile_start: 0,
            out_off: out_off_floats,
            ldo: out_stride,
            wsrc: 0,
            q_off: 0,
            s_off: 0,
        };
        e.pso(&self.gpu.pso("k_gemm_qx"));
        e.buf(&self.w, 0, 0);
        e.buf(&self.pb, 0, 1);
        e.buf(out_buf, 0, 2);
        e.buf(xq, 0, 3);
        e.buf(xq, qbytes, 4);
        e.bytes(&a, 5);
        e.dispatch((tiles as usize, ntok.div_ceil(64), 1), 128);
        e.barrier();
    }

    /// Run `k_gemm_qx` (`64x64` int8 tiled GEMM) directly on DSpark's own pre-quantized `(xq_buf, xd_buf)`
    /// against any quantized weight buffer (`w_buf`, `w_off`). Zero extra `Engine::xq` allocations and
    /// reads DSpark's 3-layer weights 8x fewer times than `k_dspark_mm`'s 8-token tiles at wide batch!
    #[allow(clippy::too_many_arguments)]
    pub fn dspark_gemm_qx_prequant(
        &self,
        e: &Enc,
        w_buf: &Buf,
        w_off: u64,
        row_bytes: u32,
        wtype: u32,
        nrows: usize,
        k: usize,
        xq_buf: &Buf,
        xd_buf: &Buf,
        out_buf: &Buf,
        out_off_floats: u32,
        out_stride: u32,
        ntok: usize,
    ) {
        assert!(ntok >= 1 && k % 128 == 0, "dspark_gemm_qx_prequant ntok={ntok} k={k}");
        let tiles_64 = (nrows as u32).div_ceil(64);
        let use_qx32 = ntok <= 96 && (tiles_64 as usize) * ntok.div_ceil(64) < 90;
        let tiles = if use_qx32 { (nrows as u32).div_ceil(32) } else { tiles_64 };
        let col_tile = if use_qx32 { 32usize } else { 64usize };
        let mut a = QxArgs { nseg: 1, t: ntok as u32, q_off: 0, s_off: 0, ..Default::default() };
        a.seg[0] = QxSeg {
            w_lo: w_off as u32,
            w_hi: (w_off >> 32) as u32,
            row_bytes,
            wtype,
            nrows: nrows as u32,
            k: k as u32,
            tile_start: 0,
            out_off: out_off_floats,
            ldo: out_stride,
            wsrc: 0,
            q_off: 0,
            s_off: 0,
        };
        e.pso(&self.gpu.pso(if use_qx32 { "k_gemm_qx32" } else { "k_gemm_qx" }));
        e.buf(w_buf, 0, 0);
        e.buf(&self.pb, 0, 1);
        e.buf(out_buf, 0, 2);
        e.buf(xq_buf, 0, 3);
        e.buf(xd_buf, 0, 4);
        e.bytes(&a, 5);
        e.dispatch((tiles as usize, ntok.div_ceil(col_tile), 1), 128);
        e.barrier();
    }

    /// Convert a dispatch's f32 GEMM input into the fp16 scratch (slot 3) and return its offset in halves,
    /// or None when the dispatch cannot be staged (several input slabs, a split input, K not a multiple of 64).
    pub(super) fn stage_x(&self, e: &Enc, src_off: u32, k: u32, rows: u32, stride: u32, dst_half: u32) -> Option<u32> {
        if k % 64 != 0 || rows == 0 { return None; }
        self.ensure_gemm_scratch(self.xh_cap());
        let xg = self.xg.borrow();
        let xg = xg.as_ref()?;
        let fa = F2HArgs { src_off, dst_off: dst_half, k, rows, src_stride: stride, dst_stride: k };
        e.pso(&self.gpu.pso("k_f32_to_f16"));
        e.buf(&self.w, 0, 0);
        e.buf(&self.pb, 0, 1);
        e.buf(&self.act.borrow(), 0, 2);
        e.buf(xg, 0, 3);
        e.bytes(&fa, 5);
        e.dispatch((((k as usize) / 4).div_ceil(256).max(1), rows as usize, 1), 256);
        e.barrier();
        Some(dst_half + 1)          // 1-based, so a default-initialised pad means "not staged"
    }
    pub(super) fn xh_cap(&self) -> usize { (self.chunk * E + self.chunk * TOPK * FF) * 2 }
    pub(super) fn xh_dn_off(&self) -> u32 { (self.chunk * E) as u32 }

    pub(super) fn gemm_f16(&self, e: &Enc, cls: u32, segs: &[GSeg], t: usize) {
        if !self.pf_legacy && !segs.is_empty()
            && segs.iter().all(|s| s.wtype == T_F16 && s.k >= 512 && s.k % 8 == 0 && (s.in2 == 0 || (s.k / 2) % 8 == 0))
        {
            let tiles_p: u32 = segs.iter().map(|s| s.nrows.div_ceil(128)).sum();
            if (tiles_p as usize) * t.div_ceil(32) < 48 {
                if (self.in_packed.get() || env_flag("INK_FORCE_F16_SM")) && t <= 128 {
                    let nt = if t <= 8 { 8usize } else { 16usize };
                    let kname = if t <= 8 { "k_gemm_f16_sm8" } else { "k_gemm_f16_sm16" };
                    let mut a = GemmArgs { nseg: segs.len() as u32, t: t as u32, ..Default::default() };
                    let mut tiles = 0u32;
                    for (i, sg) in segs.iter().enumerate() {
                        a.seg[i] = *sg;
                        a.seg[i].tile_start = tiles;
                        tiles += sg.nrows.div_ceil(2);
                    }
                    self.go(e, cls, kname, &a, (tiles as usize, t.div_ceil(nt), 1), 128);
                    return;
                }
                if segs.iter().all(|s| s.k % 64 == 0 && (s.in2 == 0 || (s.k / 2) % 64 == 0)) {
                    let (kname, rowmul, wg) = if t <= 128 { ("k_gemm_p_sm8", 8u32, 64usize) } else { ("k_gemm_p_sm32", 32u32, 128usize) };
                    let mut a = GemmArgs { nseg: segs.len() as u32, t: t as u32, ..Default::default() };
                    let mut tiles = 0u32;
                    for (i, sg) in segs.iter().enumerate() {
                        a.seg[i] = *sg;
                        a.seg[i].tile_start = tiles;
                        tiles += sg.nrows.div_ceil(rowmul);
                    }
                    self.go(e, cls, kname, &a, (tiles as usize, t.div_ceil(16), 1), wg);
                    return;
                }
            }
        }
        let mut a = GemmArgs { nseg: segs.len() as u32, t: t as u32, ..Default::default() };
        let mut tiles = 0u32;
        // rows per block: 64 for legacy FMA, 128 for the fdot2 consumer (k_gemm_p).
        let rowmul = if self.pf_legacy { 64 } else { 128 };
        for (i, sg) in segs.iter().enumerate() { a.seg[i] = *sg; a.seg[i].tile_start = tiles; tiles += sg.nrows.div_ceil(rowmul); }
        let k = if self.pf_legacy { "k_gemm" } else { "k_gemm_p" };
        let mut xh = None;
        if !self.pf_legacy {
            let one = segs.iter().all(|s| s.in_off == segs[0].in_off && s.k == segs[0].k && s.in2 == 0);
            if one { xh = self.stage_x(e, segs[0].in_off, segs[0].k, t as u32, segs[0].k, 0); }
        }
        a.pad[0] = xh.unwrap_or(0);
        self.go(e, cls, k, &a, (tiles as usize, t.div_ceil(32), 1), 128);
        if xh.is_some() { self.rebind_base(e); }
    }

    /// Pre-quantize `rows x k` f32 activations once into `self.xq` (int8 at slot 3, per-32 scales at slot 4)
    /// for int8 MoE GEMMs (`k_moe_gemm_q9`/`q10`, `k_moe_down_q`/`q10`), eliminating redundant per-block quantization.
    pub(super) fn stage_xq(&self, e: &Enc, cls: u32, src_off: u32, rows: usize, k: usize) -> bool {
        if self.skip.get() & (1 << cls) != 0 || rows == 0 || k % 32 != 0 { return false; }
        let qbytes = (rows * k).div_ceil(64) * 64;
        let sbytes = rows * (k / 32) * 4;
        self.ensure_xq(qbytes + sbytes);
        let xq = self.xq.borrow();
        let Some(xq) = xq.as_ref() else { return false };
        let qa = QuantArgs {
            src_off, src_stride: k as u32, rows: rows as u32, k: k as u32,
            dst_off: 0, dst_stride: k as u32, s_off: 0, s_stride: (k / 32) as u32,
        };
        e.pso(&self.gpu.pso("k_quant8"));
        e.buf(&self.w, 0, 0);
        e.buf(&self.pb, 0, 1);
        e.buf(&self.act.borrow(), 0, 2);
        e.buf(xq, 0, 3);
        e.buf(xq, qbytes, 4);
        e.bytes(&qa, 5);
        e.dispatch(((rows * (k / 32)).div_ceil(256), 1, 1), 256);
        e.barrier();
        true
    }

    /// Hand the buffer slots the fp16 activation staging borrows back to their layer bindings: buffer
    /// bindings live on the command buffer and survive a dispatch, so a kernel that reads slot 3 (K/V) or
    /// slot 4 (conv state) after a GEMM would otherwise read the staging scratch, which is an illegal
    /// access on the first prefill.
    pub(super) fn rebind_base(&self, e: &Enc) {
        e.buf(&self.pb, 0, 1);
        e.buf(&self.act.borrow(), 0, 2);
        e.buf(&self.kv_swa.borrow(), 0, 3);
        e.buf(&self.cs, 0, 4);
    }

    pub(super) fn ensure_gemm_scratch(&self, xbytes: usize) {
        let mut xg = self.xg.borrow_mut();
        if xg.as_ref().map_or(true, |b| b.length() < xbytes) {
            if xg.is_some() { self.gpu.sync(); }
            *xg = Some(self.gpu.buffer(xbytes.max(1 << 20)));
        }
    }
    pub(super) fn ensure_xq(&self, bytes: usize) {
        let mut xq = self.xq.borrow_mut();
        // Pre-allocate to max chunk MoE staging capacity on first use so an async prefill command
        // buffer never reallocates (and defensively sync before dropping any previous buffer).
        let max_need = ((self.chunk * TOPK * FF).div_ceil(64) * 64 + self.chunk * TOPK * (FF / 32) * 4)
            .max(bytes)
            .max(1 << 20);
        if xq.as_ref().map_or(true, |b| b.length() < bytes) {
            if xq.is_some() { self.gpu.sync(); }
            *xq = Some(self.gpu.buffer(max_need));
        }
    }
    /// batched loop controllers as GEMMs: g = D.[u^;m^] (split-input GEMM over the mix kernel's normalized copies),
    /// gain/forget pre-activations = G.g, F.g (K=64 GEMM), then a fused apply + RMSNorm per token
    /// jobs: (controller index c, u_off, m_off, out_off, norm weight)
    pub(super) fn ctrl_b(&self, e: &Enc, ip: usize, slot: usize, lw: &LoopW, jobs: &[(usize, u32, u32, u32, u32)], t: usize, hout: &[(u32, bool)]) {
        let b = self.ba.get();
        for &(c, _, m, _, _) in jobs {
            self.apply_qualia_ctrl_scale(e, ip, slot, c, m, b.cat_m[c], E as u32, t);
        }
        let pb = |off: u32, rows: u32, k: u32, in_off: u32, in2: u32, out: u32| GSeg {
            w_lo: off, w_hi: 0, row_bytes: k * 2, wtype: T_F16, nrows: rows, k, in_off, out_off: out, ldo: rows, wsrc: 1, in2, ..Default::default() };
        let down: Vec<GSeg> = jobs.iter().map(|&(c, _, _, _, _)| pb(lw.down[c], 64, (2 * E) as u32, b.cat_u[c], b.cat_m[c], b.ctrlg[c])).collect();
        self.gemm(e, C_CTRLD, &down, t);
        for &(c, _, _, _, _) in jobs {
            self.apply_qualia_ctrl_bias(e, ip, slot, c, b.ctrlg[c], 64, t, 0);
            self.eval_qualia_ctrl_probe(e, ip, slot, c, b.ctrlg[c], 64, t);
        }
        let mut gf = Vec::new();
        for &(c, _, _, _, _) in jobs {
            gf.push(pb(lw.gain[c], E as u32, 64, b.ctrlg[c], 0, b.gain_o[c]));
            gf.push(pb(lw.forget[c], E as u32, 64, b.ctrlg[c], 0, b.forget_o[c]));
        }
        self.gemm(e, C_CTRLA, &gf, t);
        let mut a = CtrlBArgs { n: jobs.len() as u32, ..Default::default() };
        for (i, &(c, u, m, out, nw)) in jobs.iter().enumerate() {
            let (h, nof) = hout.get(i).map(|&(h, n)| (h as i32, n as u32)).unwrap_or((-1, 0));
            a.job[i] = CtrlBJob { u_off: u, m_off: m, g_off: b.gain_o[c], f_off: b.forget_o[c], out_off: out, norm_w: nw, h_off: h, nof32: nof };
        }
        self.go(e, C_CTRLN, "k_ctrl_apply_b", &a, (t, jobs.len(), 1), 256);
    }

    pub(super) fn gseg(w: &QW, in_off: u32, out_off: u32) -> GSeg {
        GSeg { w_lo: w.off as u32, w_hi: (w.off >> 32) as u32, row_bytes: w.row_bytes, wtype: w.ty, nrows: w.rows, k: w.k,
               in_off, out_off, ldo: w.rows, ..Default::default() }
    }

    /// Encode prefill of `t` tokens (toks[p0..p0+t]) as one batch. Optionally computes logits/argmax for the last token.
    pub fn encode_prefill(&self, cb: &CmdBuf, p0: usize, t: usize, logits: bool, argmax: bool) {
        self.encode_prefill_on(0, cb, p0, t, logits, argmax)
    }
    pub fn encode_prefill_on(&self, seq: usize, cb: &CmdBuf, p0: usize, t: usize, logits: bool, argmax: bool) {
        self.encode_prefill_ex(seq, cb, p0, t, logits, argmax, PrefillOpts::default())
    }
    /// Extended paged prefill supporting `PrefillOpts` (SWA bounded replay & SCR repair without
    /// overwriting exact full-attention K/V or reading unpopulated SWA keys below `swa_min_kpos`).
    pub fn encode_prefill_ex(&self, seq: usize, cb: &CmdBuf, p0: usize, t: usize, logits: bool, argmax: bool, opts: PrefillOpts) {
        assert!(t >= 1 && t <= self.chunk && p0 + t <= self.kv_capacity(), "K/V capacity: call reserve() first");
        assert!(t <= self.ba.get().cap, "batch arena: call ensure_batch() first");
        assert!(self.paged_mode || (!opts.skip_full_kv_write && !opts.skip_swa_kv_write && opts.swa_min_kpos == 0),
                "PrefillOpts (SWA bounded replay / SCR) requires INK_PAGED_KV=1");
        self.prepare_qualia_think_span(seq, p0, t);
        // paged prefill: the chunk's attention reads its whole window plus itself, so both must be in
        // the pool. When the free list runs low, drain the queued chunks and retire everything older
        // than this chunk's window; those pages are read by neither this chunk nor the completed ones.
        if self.paged_mode {
            let (need, free) = {
                let pg = self.paged.borrow();
                let p = pg.as_ref().expect("INK_PAGED_KV prefill without a page pool");
                (p.prefill_need(seq, 0, p0, t), p.free_pages(0))
            };
            if need > free {
                self.gpu.sync();
                let mut pg = self.paged.borrow_mut();
                let p = pg.as_mut().expect("INK_PAGED_KV prefill without a page pool");
                let (lo, _) = crate::paged::prefill_range_win(0, p0, t, opts.swa_min_kpos, self.swa_win);
                p.retire_before(seq, 0, lo);
                // other streams may hold prefill-wide SWA tables; their pages below the current
                // window floor can never be read again, so drop them before failing the pool check
                for s in 0..p.seqs.len() {
                    let npos = p.seqs[s].n_pos;
                    if npos == 0 { continue; }
                    let mut lo = (npos + 1).saturating_sub(self.swa_win) / crate::paged::KV_BLK;
                    if p.seqs[s].swa_min_kpos > 0 { lo = lo.max(p.seqs[s].swa_min_kpos / crate::paged::KV_BLK); }
                    p.retire_before(s, 0, lo);
                }
                assert!(p.prefill_need(seq, 0, p0, t) <= p.free_pages(0),
                    "sliding-window page pool too small for a {t}-token prefill chunk");
            }
        }
        let done_pages = p0 / crate::paged::KV_BLK;
        if self.paged_mode && self.sparse_on() && done_pages > 0 {
            self.summarize_full_pages(seq, done_pages, p0);
        }
        let pf_sparse_min: usize = std::env::var("INK_SPARSE_PREFILL_MIN_TOK").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        // Every full-attention sub-block scores against the pages older than its own last token, not
        // against the chunk's start: a token's read set must not depend on where the prompt was
        // chunked, or a mounted span (which skips the replayed chunks) cannot reproduce a prefill.
        let pf_sparse = self.paged_mode && t >= pf_sparse_min && self.sparse_prefill_wanted();
        if pf_sparse && p0 > 0 && (self.slot_kivi(false) || opts.skip_full_kv_write) {
            // Ensure any prior pipelined chunk finished reading `cand_keys_buf` / `mapped_pages_buf`.
            self.gpu.sync();
        }
        let mut e = Enc::new(cb);
        self.bind(&e);
        // paged prefill: map this chunk's pages (+ COW if writing into a shared page) and put the
        // entries the prefill kernels read (parity 0) on the device
        if self.paged_mode {
            let (copies_full, copies_swa) = {
                let mut pg = self.paged.borrow_mut();
                let p = pg.as_mut().expect("INK_PAGED_KV prefill without a page pool");
                let cf = if opts.skip_full_kv_write {
                    Vec::new()
                } else {
                    p.prepare_prefill_cow(seq, 1, p0, t)
                };
                let cs = if opts.skip_swa_kv_write {
                    Vec::new()
                } else {
                    p.prepare_prefill_cow(seq, 0, p0, t)
                };
                p.seqs[seq].n_pos = p.seqs[seq].n_pos.max(p0 + t);
                p.seqs[seq].swa_min_kpos = opts.swa_min_kpos;
                (cf, cs)
            };
            for (src, dst) in copies_full { self.paged_page_copy(&e, 1, src, dst); }
            for (src, dst) in copies_swa { self.paged_page_copy(&e, 0, src, dst); }
            self.paged_write_dirty(&e, seq, 0);
            // --loop-cd's contrast tail runs the decode path at the chunk's last position, and a decode
            // step reads the table of parity `pos & 1`: both parities must be mapped before it runs
            if self.loop_cd.get() != 0.0 { self.paged_write_dirty(&e, seq, 1); }
        }
        // --loop-cd: the same contrast for the last position of the chunk, i.e. for the token a prefill
        // hands to the generation loop (the one a user looks at first)
        let alpha = self.loop_cd.get();
        let cd_pass = self.loop_cd_pass.get().min(N_PASS - 1);
        let cd = logits && alpha != 0.0;
        let mut snap: Option<Vec<usize>> = None;
        let b = self.ba.get();
        let ea = EmbedArgs { emb_lo: self.tok_embd.off as u32, emb_hi: (self.tok_embd.off >> 32) as u32, row_bytes: self.tok_embd.row_bytes,
                             norm_off: self.tok_norm, out0: b.vec(0), out1: b.vec(0),
                             tok_index: (self.tok_base(seq) + p0) as u32, ty: self.tok_embd.ty, eps: self.eps };
        self.go(&e, C_EMBED, "k_embed", &ea, (t, 1, 1), 256);
        self.apply_embd_overrides(&e, b.vec(0), &[(seq, p0, t, 0)]);
        // The chunk's page set per kind, built once for all of its layers: the tile reads the same
        // list in every layer of a kind, and the table does not change again until the next chunk.
        let page_sets: [Option<(u32, u32)>; 2] = if self.paged_mode {
            [self.prefill_page_set(seq, 0, p0, t, opts.swa_min_kpos, self.page_set_slot(seq, 0, false)),
             if pf_sparse {
                 None
             } else {
                 self.prefill_page_set(seq, 1, p0, t, opts.swa_min_kpos, self.page_set_slot(seq, 1, false))
             }]
        } else { [None, None] };
        // Build the single-stream sparse prefill tile metadata ONCE per chunk so all 8 full layers
        // launch ONE batched `(n_tiles, NKV, 1)` `k_attn_b_*_packed16` instead of 64 tiny launches.
        let pf_sparse_meta: Option<SingleSparseMeta> = if self.paged_mode && pf_sparse {
            let (sink_pages, recent_pages) = self.sparse_window();
            let slot_cap = self.pf_sparse_slot_cap();
            let mut sb_len = 8usize;
            while t.div_ceil(sb_len) > slot_cap && sb_len < t { sb_len *= 2; }
            let n_sb = t.div_ceil(sb_len);
            let list_stride = self.list_stride();
            let fold = self.sparse_prefill_fold();
            let mut sb_sel: Vec<(u32, u32)> = Vec::with_capacity(n_sb);
            let mut sb_fold: Vec<u32> = Vec::with_capacity(n_sb);
            for sb in 0..n_sb {
                let sb0 = sb * sb_len;
                let sb1 = (sb0 + sb_len).min(t);
                let sb_last_pos = p0 + sb1 - 1;
                let sb_total_pages = sb_last_pos / crate::paged::KV_BLK + 1;
                let cand_end = sb_total_pages.saturating_sub(recent_pages).max(sink_pages).min(sb_total_pages);
                let list_slot = self.pf_sparse_list_slot(sb);
                let sel_off = ((list_slot * list_stride) as u32) | crate::sparse::SEL_PER_GROUP_BIT;
                let n_sel = self.sparse_selected_count_prefill(seq, cand_end, sb_total_pages);
                sb_sel.push((sel_off, (n_sel * crate::paged::KV_BLK) as u32));
                sb_fold.push(if fold { self.sparse_prefill_fold_word(seq, Some(cand_end), sb_total_pages) } else { u32::MAX });
            }
            let seq_npos = self.paged.borrow().as_ref().expect("paged pool").seqs[seq].n_pos;
            let tail_pos0 = if opts.skip_full_kv_write {
                (seq_npos & !(crate::paged::KV_BLK - 1)) as u32
            } else {
                ((p0 + t) & !(crate::paged::KV_BLK - 1)) as u32
            };
            let use_qt16 = sb_len >= 16 && t >= 16;
            let aqt = if use_qt16 { 16usize } else { 8usize };
            let n_tiles = t.div_ceil(aqt);
            let mut meta: Vec<u32> = Vec::with_capacity(n_tiles * 10);
            let qtiles_off = 0u32;
            for ti in 0..n_tiles {
                let q = ti * aqt;
                let nq = aqt.min(t - q);
                meta.extend_from_slice(&[seq as u32, q as u32, (p0 + q) as u32, nq as u32]);
            }
            let sel_off0 = meta.len() as u32;
            for ti in 0..n_tiles { meta.push(sb_sel[((ti * aqt) / sb_len).min(n_sb - 1)].0); }
            let nkeys0 = meta.len() as u32;
            for ti in 0..n_tiles { meta.push(sb_sel[((ti * aqt) / sb_len).min(n_sb - 1)].1); }
            let fold0 = meta.len() as u32;
            for ti in 0..n_tiles { meta.push(sb_fold[((ti * aqt) / sb_len).min(n_sb - 1)]); }
            let tail0 = meta.len() as u32;
            for _ in 0..n_tiles { meta.push(tail_pos0); }
            let loc0 = meta.len() as u32;
            for _ in 0..n_tiles { meta.extend_from_slice(&[0u32, p0 as u32]); }
            let meta_slot = self.alloc_packed_meta(&meta);
            Some((meta_slot, n_tiles, qtiles_off, sel_off0, nkeys0, fold0, tail0, loc0, use_qt16, logits))
        } else { None };
        let tap_on = self.dspark_enabled();
        self.wstream_begin(t);
        let mut va = VecAlloc { next: 1, n: B_NVEC };
        let mut blocks: Vec<usize> = Vec::new();
        let mut cur = 0usize;
        for ip in 0..LOOP_START {
            if tap_on && ip == 5 { self.dspark_copy_tap(cb, &self.act.borrow(), b.vec(cur), E as u32, t, 0); }
            cur = self.layer_b(&e, seq, p0, t, ip, ip, cur, &mut blocks, None, &mut va, &[], opts, page_sets, pf_sparse_meta);
        }
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        let mut bank = (0usize, 0usize);
        for pass in 0..N_PASS {
            if pass > 0 { cur = prelude; blocks = prelude_blocks.clone(); }
            let msg = if pass > 0 { Some(bank) } else { None };
            let pinned: Vec<usize> = { let mut p = vec![prelude]; if pass > 0 { p.push(bank.0); p.push(bank.1); } p };
            for ip in LOOP_START..LOOP_END {
                if tap_on && pass == 1 && ip == 11 { self.dspark_copy_tap(cb, &self.act.borrow(), b.vec(cur), E as u32, t, 1); }
                if tap_on && pass == 2 && ip == 17 { self.dspark_copy_tap(cb, &self.act.borrow(), b.vec(cur), E as u32, t, 2); }
                cur = self.layer_b(&e, seq, p0, t, slot_of(pass, ip), ip, cur, &mut blocks, msg, &mut va, &pinned, opts, page_sets, pf_sparse_meta);
            }
            bank = (blocks[prelude_blocks.len() + 1], cur);
            // --loop-cd: gather this pass's last row out of the per-token vectors into decode vectors. The
            // contrast tail cannot run here: the tail slots' keys for the earlier tokens of the chunk only
            // exist once the real tail has run, so it runs at the end of the chunk on this snapshot.
            if cd && pass == cd_pass {
                let last = ((t - 1) * E) as u32;
                let mut va2 = VecAlloc { next: 1, n: N_VEC };
                let mut dv: Vec<usize> = Vec::new();
                for &v in blocks.iter().chain(std::iter::once(&cur)) {
                    let d = va2.alloc(&dv);
                    dv.push(d);
                    let a = RowCopyArgs { dst: Arena::vec(d), src: b.vec(v) + last, n: E as u32, pad: 0 };
                    self.go(&e, C_LOOPCD, "k_loopcd_row", &a, (E.div_ceil(1024), 1, 1), 1024);
                }
                snap = Some(dv);
            }
        }
        for ip in LOOP_END..N_PHYS { cur = self.layer_b(&e, seq, p0, t, ip, ip, cur, &mut blocks, None, &mut va, &[], opts, page_sets, pf_sparse_meta); }
        let want_head = self.probe_wants("head_in", 47);
        if tap_on || want_head {
            let mut st_all: Vec<u32> = blocks.iter().map(|&v| b.vec(v)).collect();
            st_all.push(b.vec(cur));
            let j_all = self.mix_job_off(&st_all, self.output_res_query as i32, 1, &[b.inp[0]], &[self.output_norm as i32], E as u32);
            self.mix_t(&e, C_OMIX, &[j_all], t);
            if tap_on {
                self.dspark_copy_tap(cb, &self.act.borrow(), b.inp[0], E as u32, t, 3);
            }
            if want_head {
                self.record_probe_rows(&e, "head_in", 47, b.inp[0], E as u32, E, t);
            }
        }
        if let Some(dv) = snap {
            let mut cx = Cx { e, cb: None };
            self.prefill_contrast(&mut cx, seq, p0 + t - 1, &dv);
            e = cx.e;
            self.bind(&e);
        }
        if logits {
            let ar = self.ar;
            let last = ((t - 1) * E) as u32;
            let mut st: Vec<u32> = blocks.iter().map(|&v| b.vec(v) + last).collect();
            st.push(b.vec(cur) + last);
            let j = self.mix_job_off(&st, self.output_res_query as i32, 1, &[ar.fout], &[self.output_norm as i32], 0);
            self.mix(&e, C_OMIX, &[j]);
            let cd_mode = self.loop_cd_mode();
            if cd && cd_mode == LoopCdMode::Legacy {
                self.mv_loopcd(&e, ar.fout, ar.fout2, ar.logits, alpha);
            } else {
                self.mv(&e, C_LMHEAD, &[Self::seg(&self.output, ar.fout, ar.logits)]);
                if cd {
                    self.apply_vhead_softapc(&e, 1, ar.fout2, 0, ar.logits, 0, ar.amax, 0, alpha);
                }
            }
            self.apply_qualia_logits(&e, ar.logits, 0, 1);
            if argmax {
                let nparts = 128u32;
                let am = ArgmaxArgs { logits_off: ar.logits, n: self.n_vocab as u32, part_off: ar.amax, nparts,
                                      out_index: (self.tok_base(seq) + p0 + t) as u32, pad: [0; 3] };
                self.go(&e, C_ARGMAX, "k_argmax1", &am, (nparts as usize, 1, 1), 1024);
                self.go(&e, C_ARGMAX, "k_argmax2", &am, (1, 1, 1), 32);
            }
        }
        self.wstream_end();
        e.end();
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn layer_b(&self, e: &Enc, seq: usize, p0: usize, t: usize, slot: usize, ip: usize, cur: usize, blocks: &mut Vec<usize>,
               msg: Option<(usize, usize)>, va: &mut VecAlloc, pinned: &[usize], opts: PrefillOpts,
               page_sets: [Option<(u32, u32)>; 2], pf_sparse_meta: Option<SingleSparseMeta>) -> usize {
        let l = &self.layers[ip];
        let b = self.ba.get();
        let vo = |i: usize| b.vec(i);
        let ctl = msg.map(|_| &self.loops[ip - LOOP_START]);
        let cs_slot = self.cs_off(seq, slot);
        let tt = t as u32;
        let es = E as u32;
        let exec = crate::qualia::exec_of(ip, crate::qualia::slot_to_pass(slot));
        let topk = self.pf_topk_now();
        let swin = self.pf_swa_now().min(self.swa_win_probe[slot] as usize);
        // ---- attention inputs
        let norms: [i32; 3] = if l.swa { [l.attn_norm; 3] } else { [l.q_inp_norm, l.k_inp_norm, l.v_inp_norm] };
        let mut st: Vec<u32> = blocks.iter().map(|&v| vo(v)).collect(); st.push(vo(cur));
        let nq = if l.attn_res_query >= 0 { l.n_attn_q } else { 1 };
        let xin: [u32; 3];
        if let Some(lw) = ctl {
            let (b0, b1) = msg.unwrap();
            let mut ja = self.mix_job_off(&st, l.attn_res_query, nq, &b.inp[..nq as usize], &[], es);
            let mut jm = self.mix_job_off(&[vo(b0), vo(b1)], lw.msg_query as i32, 4, &b.msg, &[], es);
            if l.swa { ja.ncopy[0] = [b.cat_u[0] as i32, b.cat_u[1] as i32, b.cat_u[2] as i32]; }
            else { for j in 0..3 { ja.ncopy[j][0] = b.cat_u[j] as i32; } }
            for j in 0..4 { jm.ncopy[j][0] = b.cat_m[j] as i32; }
            self.mix_t(e, C_MIXA, &[ja, jm], t);
            let jobs: Vec<(usize, u32, u32, u32, u32)> = (0..3).map(|j| (j, if l.swa { b.inp[0] } else { b.inp[j] }, b.msg[j], b.cin[j], norms[j] as u32)).collect();
            self.ctrl_b(e, ip, slot, lw, &jobs, t, &[]);
            for (c, name) in ["ctrl_g0", "ctrl_g1", "ctrl_g2"].iter().enumerate() {
                self.record_probe_rows(e, name, exec, b.ctrlg[c], 64, 64, t);
            }
            xin = b.cin;
        } else {
            let nn: Vec<i32> = if l.swa { vec![l.attn_norm] } else { norms.to_vec() };
            let ja = self.mix_job_off(&st, l.attn_res_query, nq, &b.inp[..nq as usize], &nn, es);
            self.mix_t(e, C_MIXA, &[ja], t);
            xin = if l.swa { [b.inp[0]; 3] } else { [b.inp[0], b.inp[1], b.inp[2]] };
        }
        if l.swa {
            self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::MixIn, xin[0], es, t, 0);
        } else {
            for j in 0..3 {
                self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::MixIn, xin[j], es, t, 0);
            }
        }
        self.record_probe_rows(e, "mix_in", exec, xin[0], es, E, t);
        // ---- projections (one batched GEMM over all segments)
        let mut segs = vec![Self::gseg(&l.wq, xin[0], b.q), Self::gseg(&l.wgate, xin[0], b.gate), Self::gseg(&l.wrel, xin[0], b.rel),
                            Self::gseg(&l.wsink, xin[0], b.sink), Self::gseg(&l.wk, xin[1], b.k), Self::gseg(&l.wv, xin[2], b.v)];
        if let (Some(kp), Some(vp)) = (&l.kconvp, &l.vconvp) { segs.push(Self::gseg(kp, xin[1], b.kdyn)); segs.push(Self::gseg(vp, xin[2], b.vdyn)); }
        self.gemm(e, C_QKV, &segs, t);
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::AttnGatePre, b.gate, (NH * HD) as u32, t, 0);
        self.record_probe_rows(e, "q", exec, b.q, (NH * HD) as u32, NH * HD, t);
        self.record_probe_rows(e, "rel", exec, b.rel, (NH * NREL) as u32, NH * NREL, t);
        self.record_probe_rows(e, "k", exec, b.k, (NKV * HD) as u32, NKV * HD, t);
        self.record_probe_rows(e, "v", exec, b.v, (NKV * HD) as u32, NKV * HD, t);
        self.record_probe_rows(e, "gate", exec, b.gate, (NH * HD) as u32, NH * HD, t);
        self.record_probe_rows(e, "sink", exec, b.sink, NH as u32, NH, t);
        // ---- K/V conv + cache write, Q/R prep
        // Paged mode writes every layer's K/V rows through its page table (both kinds). The dense path
        // keeps the sliding-window scratch: window history in the arena, the chunk's own keys after it,
        // and the final window copied into the ring.
        let (kb, vb, kcap) = self.kv_slot(slot);
        let scap = (EXT + b.cap + 2 * KGUARD) as u32;
        // A K/V reader pass (docs/loop-kv.md) writes its own chunk rows into the arena scratch and
        // attends to the owner's rows for older positions (`at_stage_t` switches at `p0_2`). It never
        // writes the owner's cache: no page write, no ring write-back.
        let reader = !self.kv_writes[slot];
        // dense sliding-window prefill attention addresses its linear scratch, not a ring, so a dense
        // reader keeps the history+chunk scratch (the owner's chunk cannot clobber the window: the
        // ring has one chunk of slack, `Engine::swa_ring`). Paged and dense full-attention readers use
        // the local-chunk switch in `at_stage_t` instead.
        let loc = reader && (self.paged_mode || !l.swa);
        let lcap = self.chunk as u32;
        let (lk, lv) = (b.sk * (4 / self.kvb) as u32, b.sv * (4 / self.kvb) as u32);
        // K/V prep destination: a reader always computes its own chunk into the arena scratch.
        let (pk, pv, cap, kpos0) = if loc {
            (lk, lv, lcap, p0 as i32)
        } else if self.paged_mode {
            (0, 0, 0, 0)
        } else if l.swa {
            (lk, lv, scap, p0 as i32 - (EXT + KGUARD) as i32)
        } else {
            (kb, vb, kcap, 0)
        };
        // attention source for positions < p0: a reader reads the owner's cache (pages or ring), a
        // dense non-reader reads its scratch (which already holds history + chunk)
        let (akb, avb, acap, akpos0) = if loc {
            if self.paged_mode { (0, 0, 0, 0) } else { (kb, vb, kcap, 0) }
        } else if self.paged_mode {
            (0, 0, 0, 0)
        } else if l.swa {
            (lk, lv, scap, p0 as i32 - (EXT + KGUARD) as i32)
        } else {
            (kb, vb, kcap, 0)
        };
        let kcopy = |n: usize, pos0: usize, to_ring: u32| {
            let a = KvCopyArgs { n: n as u32, pos0: pos0 as u32, ring_k: kb, ring_v: vb, cap: kcap, sk_off: b.sk, sv_off: b.sv, scap, kpos0, to_ring, pad: [0; 2] };
            e.buf(&self.kv_swa.borrow(), 0, 3);
            self.go(e, C_KVPREP, "k_kvcopy", &a, (n, NKV, 1), 32);
            e.buf(&self.act.borrow(), 0, 3);
        };
        if self.paged_mode {
            self.bind_paged(e, seq, l.swa, 0);
            if loc { e.buf(&self.act.borrow(), 0, 3); }
        } else if l.swa {
            if p0 > 0 { kcopy(p0.min(EXT), p0 - p0.min(EXT), 0); }
            e.buf(&self.act.borrow(), 0, 3);
        } else if loc {
            e.buf(&self.act.borrow(), 0, 3);
        } else {
            self.bind_kv(e, false);
        }
        let ka = KvPrepArgs {
            t: tt, p0: p0 as u32, ring: 0, cap, k_base: pk, v_base: pv, cs_off: cs_slot, q_off: b.q,
            k_off: b.k, v_off: b.v, r_off: b.rel, kdyn_off: if l.swa { -1 } else { b.kdyn as i32 }, vdyn_off: if l.swa { -1 } else { b.vdyn as i32 },
            qp_off: b.qp, rp_off: b.rp, qhalf: 0, kconv_w: l.k_conv, vconv_w: l.v_conv, qclip_w: l.q_clip, relclip_w: l.rel_clip,
            log_alpha: self.log_alpha, log_floor: self.log_floor, is_full: (!l.swa) as u32, kpos0,
        };
        if self.paged_mode {
            let (n_pages, slot_i) = self.paged_geometry(l.swa, slot);
            let (wrap, n_slots) = {
                let pg = self.paged.borrow();
                let p = pg.as_ref().expect("paged prefill without a pool");
                if l.swa { (p.seqs[seq].swa.wrap, p.swa.n_slots as u32) } else { (p.seqs[seq].full.wrap, p.full.n_slots as u32) }
            };
            let mut flags = if (!l.swa && opts.skip_full_kv_write) || (l.swa && opts.skip_swa_kv_write) { 1 } else { 0 };
            if loc { flags |= 2; }
            let pa = PagedPrepArgs { a: ka, n_pages, slot: slot_i, pt_wrap: wrap, flags };
            if self.slot_kivi(l.swa) {
                let kivi_bits = self.kivi_bits(l.swa);
                self.ensure_kivi_chunk_tmp(t);
                {
                    let tmp = self.kivi_chunk_tmp.borrow();
                    e.buf(tmp.as_ref().unwrap(), 0, 6);
                }
                let kp = KiviPrepArgs { pa, n_slots, seq: seq as u32, kivi_bits, pad0: 0 };
                self.go(e, C_KVPREP, "k_kvprep_kivi_b", &kp, (t, NKV, 1), 128);
                if !loc && flags == 0 {
                    let pg0 = p0 / crate::paged::KV_BLK;
                    let pg1 = (p0 + t) / crate::paged::KV_BLK;
                    if pg1 > pg0 {
                        let sp = KiviSealPrefillArgs {
                            p0: p0 as u32, t: tt, pg0: pg0 as u32, n_seal: (pg1 - pg0) as u32,
                            n_pages, n_slots, slot: slot_i, seq: seq as u32,
                            pt_wrap: wrap, kivi_bits,
                            pad0: if l.swa { opts.swa_min_kpos as u32 } else { 0 },
                            pad1: 0,
                        };
                        self.go(e, C_KVPREP, "k_kivi_seal_prefill", &sp, (pg1 - pg0, NKV, 2), 128);
                    }
                    let last_pg = (p0 + t - 1) / crate::paged::KV_BLK;
                    if (p0 % crate::paged::KV_BLK) != 0 && last_pg > pg0 {
                        let tail_p0 = last_pg * crate::paged::KV_BLK;
                        let n_rows = (p0 + t) - tail_p0;
                        let ta = KiviTmpToTailArgs {
                            t0_tmp: (tail_p0 - p0) as u32, n_rows: n_rows as u32, total_t: tt,
                            n_pages, n_slots, slot: slot_i, seq: seq as u32, kivi_bits,
                        };
                        self.go(e, C_KVPREP, "k_kivi_tmp_to_tail", &ta, (n_rows, NKV, 2), 128);
                    }
                }
                e.buf(&self.toks, 0, 6);
            } else {
                self.go(e, C_KVPREP, "k_kvprep_paged_b", &pa, (t, NKV, 1), 128);
                if !loc && flags == 0 {
                    self.fakequant_paged(e, seq, l.swa, slot, 0, p0, t);
                }
            }
        } else {
            self.go(e, C_KVPREP, "k_kvprep_b", &ka, (t, NKV, 1), 128);
        }
        if !self.paged_mode && l.swa && !reader { kcopy(t.min(EXT), p0 + t - t.min(EXT), 1); }
        let su = StateArgs { x_off: b.k, ldx: (NKV * HD) as u32, cs_off: cs_slot, nch: (NKV * HD) as u32, t: tt, pad: [0; 3] };
        self.go(e, C_KVPREP, "k_state_upd", &su, (NKV * HD / 256, 1, 1), 256);
        let su = StateArgs { x_off: b.v, ldx: (NKV * HD) as u32, cs_off: cs_slot + (NKV * HD * 3) as u32, nch: (NKV * HD) as u32, t: tt, pad: [0; 3] };
        self.go(e, C_KVPREP, "k_state_upd", &su, (NKV * HD / 256, 1, 1), 256);
        // This chunk's newly complete full pages get exact descriptors for this slot before the
        // sparse selection below reads them (otherwise its candidate set depends on the chunking).
        if self.paged_mode && !l.swa && pf_sparse_meta.is_some() && !reader && !opts.skip_full_kv_write {
            let pg0 = p0 / crate::paged::KV_BLK;
            let pg1 = (p0 + t) / crate::paged::KV_BLK;
            if pg1 > pg0 {
                let (_, slot_i) = self.paged_geometry(false, slot);
                let pt_off = {
                    let pg = self.paged.borrow();
                    let p = pg.as_ref().expect("paged prefill without a pool");
                    p.seqs[seq].full.off * 4
                };
                self.summarize_prefill_slot(e, seq, slot_i as usize, pg0, pg1, pt_off);
            }
        }
        // ---- attention (causal, query-tiled)
        let aa = AttnBArgs { t: tt, p0: p0 as u32, ring: 0, cap: acap, k_base: akb, v_base: avb, k2: lk, v2: lv,
                             cap2: if loc { lcap } else { 0 }, p0_2: p0 as u32,
                             window: if l.swa { swin as u32 } else { 0 }, qp_off: b.qp, rp_off: b.rp, sink_off: b.sink, gate_off: b.gate,
                             out_off: b.attn_g, relbias_w: l.rel_bias, ghalf: 0, kpos0: akpos0, pad: 0 };
        // the reader's prep wrote the chunk rows into buffer 3; attention reads the owner's cache
        if self.paged_mode { self.bind_paged(e, seq, l.swa, 0); }
        else if l.swa && !loc { /* slot 3 still holds the arena scratch */ }
        else { self.bind_kv(e, l.swa); }
        if self.paged_mode {
            let (n_pages, slot_i) = self.paged_geometry(l.swa, slot);
            let (wrap, n_slots, seq_npos) = {
                let pg = self.paged.borrow();
                let p = pg.as_ref().expect("paged prefill without a pool");
                let np = p.seqs[seq].n_pos;
                if l.swa { (p.seqs[seq].swa.wrap, p.swa.n_slots as u32, np) } else { (p.seqs[seq].full.wrap, p.full.n_slots as u32, np) }
            };
            let min_kpos = if l.swa { opts.swa_min_kpos as u32 } else { 0 };
            let mut pa = PagedBAttnArgs { a: aa, n_pages, slot: slot_i, pt_wrap: wrap, min_kpos, ..Default::default() };
            let kind = if l.swa { 0 } else { 1 };
            if let (false, Some((meta_slot, n_tiles, qtiles_off, sel_off0, nkeys0, fold0, tail0, loc0, use_qt16, want_logits))) = (l.swa, pf_sparse_meta) {
                // Sparse Quest full-attention prefill: score the pages older than each 8-token
                // sub-block using its mean-Q (exact last token on the final logits sub-block),
                // keeping the newest `recent` pages dense, then dispatch ALL tiles in ONE launch.
                let fold = self.sparse_prefill_fold();
                let done_pages = p0 / crate::paged::KV_BLK;
                let (sink_pages, recent_pages) = self.sparse_window();
                let slot_cap = self.pf_sparse_slot_cap();
                let mut sb_len = 8usize;
                while t.div_ceil(sb_len) > slot_cap && sb_len < t { sb_len *= 2; }
                let n_sb = t.div_ceil(sb_len);
                let mut pf_reqs: Vec<QuestSelectReq> = Vec::with_capacity(n_sb);
                for sb in 0..n_sb {
                    let sb0 = sb * sb_len;
                    let sb1 = (sb0 + sb_len).min(t);
                    let sb_last_pos = p0 + sb1 - 1;
                    let sb_total_pages = sb_last_pos / crate::paged::KV_BLK + 1;
                    let cand_end = sb_total_pages.saturating_sub(recent_pages).max(sink_pages).min(sb_total_pages);
                    let tau = 1.0 + self.log_alpha * (((sb_last_pos + 1) as f32 / self.log_floor).max(1.0)).ln();
                    let tail_exact = want_logits && sb + 1 == n_sb;
                    pf_reqs.push(QuestSelectReq {
                        seq,
                        list_slot: self.pf_sparse_list_slot(sb),
                        total_pages: sb_total_pages,
                        cand_end: Some(cand_end),
                        q_off: b.q + ((if tail_exact { sb1 - 1 } else { sb0 }) * NH * HD) as u32,
                        q_len: if tail_exact { 1 } else { (sb1 - sb0) as u32 },
                        sink_off: u32::MAX,
                        tau,
                        parity: 0,
                        emit_pf: sb + 1 == n_sb,
                    });
                }
                let sel_res = self.sparse_select_batch_gpu(e, slot_i as usize, l.q_clip, &pf_reqs);
                let list_stride = self.list_stride();
                let pf_hot: Vec<HotReq> = sel_res.iter().enumerate().map(|(sb, &(sel_off, n_sel))| HotReq {
                    seq,
                    sel_off,
                    n_sel,
                    sealed_lim: done_pages,
                    pf_off: if sb + 1 == n_sb { (self.pf_list_slot(seq) * list_stride) as u32 } else { u32::MAX },
                    par: 0,
                }).collect();
                let (pt_base, pt_stride) = {
                    let pg = self.paged.borrow();
                    let p = pg.as_ref().expect("paged prefill without a pool");
                    e.buf(&p.full.buf, 0, 3);
                    e.buf(&p.tables[0], 0, 8);
                    p.pt_stripe(1)
                };
                {
                    let pm = self.packed_meta.borrow();
                    e.buf(pm[meta_slot].as_ref().unwrap(), 0, 9);
                }
                e.unbind(10);
                e.unbind(11);
                if !pf_hot.is_empty() {
                    self.hot_cache_sync_and_prefetch(slot_i as usize, &pf_hot);
                }
                let hot_desc = self.hot_cache_desc_ptr();
                e.buf(self.page_sets.as_ref().unwrap(), 0, 7);
                let mut pf = if fold { self.proto_fold_ptrs().unwrap_or_default() } else { ProtoFoldArgs::default() };
                pf.seq_or_fold0 = fold0;
                let mut aa_pk = aa;
                aa_pk.p0 = 0;
                let pba = PackedBAttnArgs {
                    a: aa_pk, n_pages, slot: slot_i, pt_wrap: wrap, pad0: 0, pt_base, pt_stride, qtiles_off,
                    sel_off0, nkeys0, pad: [hot_desc.0, hot_desc.1, 0], pf,
                };
                let atg = if use_qt16 { 256usize } else { 128usize };
                if self.slot_kivi(false) {
                    let pkba = PackedKiviBAttnArgs {
                        pa: pba, n_slots, kivi_bits: self.kivi_bits(false),
                        tail_pos0_off: tail0, pad0: if aa_pk.cap2 != 0 { loc0 } else { 0 },
                    };
                    let kname = if use_qt16 { "k_attn_b_kivi_packed16" } else { "k_attn_b_kivi_packed" };
                    self.go(e, C_ATTN, kname, &pkba, (n_tiles, NKV, 1), atg);
                } else {
                    let kname = if use_qt16 { "k_attn_b_packed16" } else { "k_attn_b_packed" };
                    self.go(e, C_ATTN, kname, &pba, (n_tiles, NKV, 1), atg);
                }
                self.listed_prefills.set(self.listed_prefills.get() + 1);
                e.unbind(9);
                e.unbind(8);
                e.buf(&self.ctr, 0, 7);
            } else {
                // a range the stream does not map whole (or the forced full-attention differential) reads
                // its page set (slot 7); the set itself was built once for the chunk
                if let Some((sel_off, nkeys)) = page_sets[kind] {
                    pa.sel_off = sel_off; pa.nkeys = nkeys;
                    e.buf(self.page_sets.as_ref().unwrap(), 0, 7);
                }
                // Page-aligned `kc0` in `k_attn_b_tile_t` keeps QT=16 bit-exact to QT=8 past `swin` too!
                let use_qt16 = t > 16;
                let (aqt, atg) = if use_qt16 { (16usize, 256usize) } else { (8usize, 128usize) };
                if self.slot_kivi(l.swa) {
                    let kname = if use_qt16 { "k_attn_b_kivi_16" } else { "k_attn_b_kivi" };
                    let skip_write = (!l.swa && opts.skip_full_kv_write) || (l.swa && opts.skip_swa_kv_write);
                    let tail_pos0 = if skip_write {
                        (seq_npos & !(crate::paged::KV_BLK - 1)) as u32
                    } else {
                        ((p0 + t) & !(crate::paged::KV_BLK - 1)) as u32
                    };
                    let kba = KiviBAttnArgs { pa, n_slots, seq: seq as u32, tail_pos0, kivi_bits: self.kivi_bits(l.swa) };
                    self.go(e, C_ATTN, kname, &kba, (t.div_ceil(aqt), NKV, 1), atg);
                } else {
                    let kname = if use_qt16 { "k_attn_b_paged16" } else { "k_attn_b_paged" };
                    self.go(e, C_ATTN, kname, &pa, (t.div_ceil(aqt), NKV, 1), atg);
                }
                if pa.nkeys != 0 { self.listed_prefills.set(self.listed_prefills.get() + 1); }
                e.unbind(8);
                // slot 7 is bind()'s counter; the listed launch borrows it and hands it back
                e.buf(&self.ctr, 0, 7);
            }
        }
        else if t > 16 && (!l.swa || p0 + t <= swin) { self.go(e, C_ATTN, "k_attn_b_16", &aa, (t.div_ceil(16), NKV, 1), 256); }
        else { self.go(e, C_ATTN, "k_attn_b", &aa, (t.div_ceil(8), NKV, 1), 128); }
        // ---- output projection + post-conv (+ residual)
        self.record_probe_rows(e, "attn_z", exec, b.attn_g, (NH * HD) as u32, NH * HD, t);
        self.gemm(e, C_WO, &[Self::gseg(&l.wo, b.attn_g, b.wo_y)], t);
        let block_start = ip % BLOCK == 0;
        let mut live: Vec<usize> = blocks.clone(); live.push(cur); live.extend_from_slice(pinned);
        let mid = va.alloc(&live);
        let cv = ConvBArgs { y_off: b.wo_y, ldy: es, res_off: vo(cur), out_off: vo(mid), cs_off: cs_slot + (2 * NKV * HD * 3) as u32,
                             convw_off: l.attn_post_conv, has_res: (!block_start) as u32, pad: 0 };
        self.go(e, C_WOPOST, "k_postconv_b", &cv, (E / 256, t, 1), 256);
        let su = StateArgs { x_off: b.wo_y, ldx: es, cs_off: cs_slot + (2 * NKV * HD * 3) as u32, nch: es, t: tt, pad: [0; 3] };
        self.go(e, C_WOPOST, "k_state_upd", &su, (E / 256, 1, 1), 256);
        self.eval_qualia_res_probe(e, ip, slot, false, vo(mid), es, t);
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::PostAttn, vo(mid), es, t, 0);
        self.apply_qualia_lowrank(e, ip, slot, crate::qualia::BiasTarget::PostAttn, xin[0], vo(mid), es, t);
        self.record_probe_rows(e, "res_post_attn", exec, vo(mid), es, E, t);
        if block_start { blocks.push(cur); }
        // ---- FFN input
        let mut st: Vec<u32> = blocks.iter().map(|&v| vo(v)).collect(); st.push(vo(mid));
        let x = if let Some(lw) = ctl {
            let mut jf = self.mix_job_off(&st, l.ffn_res_query as i32, 1, &[b.fin], &[], es);
            jf.ncopy[0][0] = b.cat_u[3] as i32;
            self.mix_t(e, C_MIXF, &[jf], t);
            self.ctrl_b(e, ip, slot, lw, &[(3, b.fin, b.msg[3], b.finc, l.ffn_norm)], t, &[]);
            self.record_probe_rows(e, "ctrl_g", exec, b.ctrlg[3], 64, 64, t);
            self.record_probe_rows(e, "ctrl_g3", exec, b.ctrlg[3], 64, 64, t);
            b.finc
        } else {
            let jf = self.mix_job_off(&st, l.ffn_res_query as i32, 1, &[b.fin], &[l.ffn_norm as i32], es);
            self.mix_t(e, C_MIXF, &[jf], t);
            b.fin
        };
        self.record_probe_rows(e, "ffn_in", exec, x, es, E, t);
        // ---- router + top-k + expert grouping
        let rs = GSeg { w_lo: l.router, w_hi: 0, row_bytes: es * 2, wtype: T_F16, nrows: NEXP as u32, k: es, in_off: x, out_off: b.rlog,
                        ldo: NEXP as u32, wsrc: 1, ..Default::default() };
        self.gemm(e, C_ROUTER, &[rs], t);
        self.eval_qualia_route_soft(e, ip, slot, b.rlog, NEXP as u32, t);
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::RouterLogit, b.rlog, NEXP as u32, t, 0);
        self.record_probe_rows(e, "rlog", exec, b.rlog, NEXP as u32, NEXP, t);
        let ta = TopkBArgs { logits_off: b.rlog, bias_off: l.exp_bias, sel_off: b.sel, t: tt, wscale: self.wscale, topk: topk as u32, pad: [0; 2] };
        self.go(e, C_TOPK, "k_topk_b", &ta, (t, 1, 1), 32);
        self.record_probe_rows(e, "sel", exec, b.sel, (2 * TOPK) as u32, 2 * TOPK, t);
        let tile = 32usize;
        // gate+up / down: int8 consumer only for dq8_block-supported weight types (IQ4_XS/IQ4_NL/Q8_0);
        // Q4_K/Q5_0 models cleanly use the fp16 fdot2 consumers (k_moe_gemm_p / k_moe_down_p).
        let q8_gu = matches!(l.gu.ty, T_IQ4_XS | T_IQ4_NL | T_Q8_0);
        let q8_dn = matches!(l.dn.ty, T_IQ4_XS | T_IQ4_NL | T_Q8_0);
        let sm_moe = !self.pf_legacy && !self.pf_f16 && !strict_parity() && !env_flag("INK_NO_SM_MOE");
        let sm_gu_ok = sm_moe && l.gu.ty == T_IQ4_XS && E % 256 == 0 && FF % 64 == 0;
        let sm_dn_ok = sm_moe && l.dn.ty == T_IQ4_NL && FF % 128 == 0;
        let mg = if self.pf_legacy { "k_moe_gemm" }
                 else if self.pf_f16 || !q8_gu { "k_moe_gemm_p" } else { gu_kernel(t) };
        let use_dn_q10 = !(self.pf_legacy || self.pf_f16) && q8_dn && mg == "k_moe_gemm_q10";
        if use_dn_q10 {
            // Both gate+up (k_moe_gemm_q10) and down (k_moe_down_q10) consume 64-wide tiles: one route pass!
            let ra = RouteArgs { sel_off: b.sel, t: tt, perm_off: b.perm, inv_off: b.inv, tiles_off: b.tiles_gu, ntiles_off: b.ntiles_gu, tile: 64, topk: topk as u32 };
            self.go(e, C_ROUTER, "k_moe_route", &ra, (1, 1, 1), 1024);
        } else {
            let ra = RouteArgs { sel_off: b.sel, t: tt, perm_off: b.perm, inv_off: b.inv, tiles_off: b.tiles, ntiles_off: b.ntiles, tile: tile as u32, topk: topk as u32 };
            self.go(e, C_ROUTER, "k_moe_route", &ra, (1, 1, 1), 1024);
            if mg == "k_moe_gemm_q10" {
                let ra = RouteArgs { tiles_off: b.tiles_gu, ntiles_off: b.ntiles_gu, tile: 64, ..ra };
                self.go(e, C_ROUTER, "k_moe_route", &ra, (1, 1, 1), 1024);
            }
        }
        let max_tiles = (t * topk).div_ceil(tile) + NEXP;
        let (gtiles, gntiles) = if mg == "k_moe_gemm_q10" { (b.tiles_gu, b.ntiles_gu) } else { (b.tiles, b.ntiles) };
        let ws_acq = self.wstream_acquire(e, ip);
        let gu_addr = ws_acq.and_then(|(_, g, _)| g).unwrap_or(l.gu.off);
        let dn_addr = ws_acq.and_then(|(_, _, d)| d).unwrap_or(l.dn.off);
        let mut gu = MoeGemmArgs {
            w_lo: gu_addr as u32, w_hi: (gu_addr >> 32) as u32, expert_bytes: l.gu.expert_bytes as u32, row_bytes: l.gu.row_bytes,
            wtype: l.gu.ty, nrows: (2 * FF) as u32, k: es, x_off: x, gather: 1, perm_off: b.perm, tiles_off: gtiles, ntiles_off: gntiles,
            out_off: b.act, ldo: FF as u32, situ: 1, pad: 0, beta: self.situ_beta, lbeta: self.situ_lbeta, pad2: [0.0; 2],
        };
        let mg_dn = if self.pf_legacy { "k_moe_gemm" }
                    else if self.pf_f16 { "k_moe_gemm_p" } else if !q8_dn { "k_moe_down_p" }
                    else if use_dn_q10 { "k_moe_down_q10" } else { "k_moe_down_q" };
        // rows per block again: 32 gate rows (legacy) or 64 (fdot2) for gate+up, 64 / 128 / 256 for down
        let (gux, dnx, dtg) = if self.pf_legacy { (FF / 32, E / 64, 128) }
                              else if self.pf_f16 { (FF / 64, E / 128, 128) }
                              else if use_dn_q10 { (FF / 64, E / 128, 256) }
                              else { (FF / 64, E / 256, 256) };
        let stage_moe = !self.pf_legacy;
        let gu_xq = stage_moe && matches!(mg, "k_moe_gemm_q9" | "k_moe_gemm_q10")
            && self.stage_xq(e, C_GU, gu.x_off, t, E);
        let gu_xh = stage_moe && mg == "k_moe_gemm_p";
        let gu_kname = if sm_gu_ok && gu_xq && mg == "k_moe_gemm_q9" { "k_moe_gu_hyb" } else { mg };
        gu.pad = if gu_xh { self.stage_x(e, gu.x_off, es, tt, es, 0).unwrap_or(0) }
                 else if gu_xq { 1 } else { 0 };
        let (gx, gy, gtg) = if self.pf_legacy { (gux, max_tiles, 128) } else { gu_geom_t(mg, t, topk) };
        self.go(e, C_GU, gu_kname, &gu, (gx, gy, 1), gtg);
        if gu_xq || (gu_xh && gu.pad != 0) { self.rebind_base(e); }
        let (dtiles, dntiles, dny) = if use_dn_q10 { (b.tiles_gu, b.ntiles_gu, gu_tiles_t("k_moe_gemm_q10", t, topk)) }
                                     else { (b.tiles, b.ntiles, max_tiles) };
        let mut dn = MoeGemmArgs {
            w_lo: dn_addr as u32, w_hi: (dn_addr >> 32) as u32, expert_bytes: l.dn.expert_bytes as u32, row_bytes: l.dn.row_bytes,
            wtype: l.dn.ty, nrows: es, k: FF as u32, x_off: b.act, gather: 0, perm_off: b.perm, tiles_off: dtiles, ntiles_off: dntiles,
            out_off: b.yd, ldo: es, situ: 0, pad: 0, beta: 0.0, lbeta: 0.0, pad2: [0.0; 2],
        };
        let dn_xq = stage_moe && matches!(mg_dn, "k_moe_down_q" | "k_moe_down_q10")
            && self.stage_xq(e, C_DOWN, b.act, t * topk, FF);
        let stage_dn = stage_moe && matches!(mg_dn, "k_moe_gemm_p" | "k_moe_down_p");
        let dn_kname = if sm_dn_ok && dn_xq && mg_dn == "k_moe_down_q" { "k_moe_dn_hyb" } else { mg_dn };
        if stage_dn { dn.pad = self.stage_x(e, b.act, FF as u32, (t * topk) as u32, FF as u32, self.xh_dn_off()).unwrap_or(0); }
        else if dn_xq { dn.pad = 1; }
        self.go(e, C_DOWN, dn_kname, &dn, (dnx, dny, 1), dtg);
        if (stage_dn && dn.pad != 0) || dn_xq { self.rebind_base(e); }
        if let Some((slot_idx, _, _)) = ws_acq {
            self.wstream_release(e, ip, slot_idx, !self.in_cd_tail.get());
        }
        let ca = MoeCombArgs { yd_off: b.yd, inv_off: b.inv, sel_off: b.sel, out_off: b.ffn_y, topk: topk as u32 };
        self.go(e, C_DOWN, "k_moe_comb_b", &ca, (E / 256, t, 1), 256);
        self.record_probe_rows(e, "ffn_y", exec, b.ffn_y, es, E, t);
        let mut live: Vec<usize> = blocks.clone(); live.push(mid); live.extend_from_slice(pinned);
        let out = va.alloc(&live);
        let cv = ConvBArgs { y_off: b.ffn_y, ldy: es, res_off: vo(mid), out_off: vo(out), cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32,
                             convw_off: l.ffn_post_conv, has_res: 1, pad: 0 };
        self.go(e, C_FFNPOST, "k_postconv_b", &cv, (E / 256, t, 1), 256);
        let su = StateArgs { x_off: b.ffn_y, ldx: es, cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32, nch: es, t: tt, pad: [0; 3] };
        self.go(e, C_FFNPOST, "k_state_upd", &su, (E / 256, 1, 1), 256);
        self.eval_qualia_res_probe(e, ip, slot, true, vo(out), es, t);
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::PostFfn, vo(out), es, t, 0);
        self.apply_qualia_lowrank(e, ip, slot, crate::qualia::BiasTarget::PostFfn, x, vo(out), es, t);
        self.record_probe_rows(e, "res_post_ffn", exec, vo(out), es, E, t);
        out
    }

    // ======================================================================== packed multi-sequence prefill (phase 3c)

    /// Differential knob: hand every paged prefill's full-attention layers their identity page list
    /// (the `INK_PF_LISTED` env). Full attention only: see `prefill_page_set`.
    pub fn set_prefill_listed(&self, on: bool) { self.pf_listed.set(on); }

    /// The page set a paged prefill chunk reads for `seq` in `kind`: `None` when the stream maps every
    /// page of the chunk's read range (the identity list, read by the contiguous instantiation),
    /// otherwise `(sel_off, nkeys)` of the ascending list of mapped pages, written into
    /// `page_sets[slot]` for the tile's slot 7.
    ///
    /// `INK_PF_LISTED=1` hands the identity list to the listed instantiation too, which makes it a
    /// differential of the contiguous one (bit-identical). That is full attention only: its list is
    /// `0..hi` and grows at the end, so a later chunk's write leaves an earlier chunk's `nkeys` prefix
    /// intact while its launch is in flight. A sliding-window list also moves at the front, so forcing
    /// one would race the chunk pipeline; the SWA tile is covered by the harness instead.
    ///
    /// The read range: a full-attention layer reads `[0, p0 + t)` (`prefill_range_from` returns the
    /// range a chunk *writes*, which starts at `p0 / KV_BLK`; `lo` is overridden), an SWA layer the
    /// window from its first query, floor included.
    fn prefill_page_set(&self, seq: usize, kind: usize, p0: usize, t: usize, min_kpos: usize, slot: usize) -> Option<(u32, u32)> {
        let (lo, hi) = crate::paged::prefill_range_win(kind, p0, t, min_kpos, self.swa_win);
        let lo = if kind == 0 { lo } else { 0 };
        let force = self.pf_listed.get() && kind == 1;
        // a tile's `sel` is a u32 page offset into the bound buffer; `nkeys` bounds its key loop
        let (sel_off, n_pages) = self.page_set(seq, kind, lo, hi, slot, force)?;
        Some((sel_off, n_pages * crate::paged::KV_BLK as u32))
    }

    /// Advance the 4-slot pinned host metadata ring and ensure the active slot fits `n_u32` words.
    /// Upload `meta` into the next slot of the 4-slot VRAM `packed_meta` ring via async H2D copy
    /// from pinned host staging (zero host sync, zero PCIe reads in all 336 packed kernels/step!).
    pub(super) fn alloc_packed_meta(&self, meta: &[u32]) -> usize {
        let slot = (self.packed_meta_slot.get() + 1) & 3;
        self.packed_meta_slot.set(slot);
        let bytes = (meta.len() * 4).max(4096);
        let mut dev_ring = self.packed_meta.borrow_mut();
        let mut host_ring = self.packed_meta_host.borrow_mut();
        if dev_ring[slot].as_ref().map_or(true, |b| b.length() < bytes) {
            let cap = bytes.next_power_of_two();
            dev_ring[slot] = Some(self.gpu.buffer(cap));
            host_ring[slot] = Some(self.gpu.buffer_host(cap));
        }
        let host = host_ring[slot].as_ref().unwrap();
        let dev = dev_ring[slot].as_ref().unwrap();
        host.write_range(0, meta);
        self.gpu.memcpy_h2d_async_main(dev.dev_ptr(), host.dev_ptr(), meta.len() * 4);
        slot
    }

    /// Packed multi-sequence paged prefill & unified Sarathi mixed prefill+decode: runs one batch
    /// of up to `self.chunk` total tokens across independent prefilling (`len > 1`) and decoding
    /// (`len == 1`) sequences in a single forward pass (shared tiled dense & MoE GEMMs, streamed outer
    /// weights, `k_attn_b_*_packed` for prefill tiles, `k_attn_paged_*_b` + Quest + VRAM hot-cache
    /// True when `prefill_packed*` (including mixed Sarathi prefill+decode up to `B=64`) should
    /// run Two-CB Compacted Lazy Read-Only Soft-APC LoopCD. Pure multi-stream prefill (`all len > 1`,
    /// no decode tokens) stays on Single-CB `encode_prefill_packed_core` + 60-CU `apply_vhead_softapc`
    /// to avoid per-segment CB sync bubbles.
    #[inline]
    fn can_lazy_prefill_packed(&self, segs: &[PackedSeg]) -> bool {
        let want_count = segs.iter().filter(|s| s.want_logits).count();
        want_count >= 1
            && want_count <= MAX_BATCH
            && self.lazy_loop_cd_on(true)
            && !strict_parity()
            && segs.iter().any(|s| s.want_logits && s.len == 1)
    }

    /// Two-CB Compacted Lazy Read-Only Soft-APC LoopCD for mixed prefill+decode (`prefill_packed*` /
    /// Sarathi `step_unified`, up to `B=64` decode + prefill chunks in one pass).
    /// - CB #1 runs all tokens through the 48 real layers + 1× batched LM-head + `k_vhead_check_b`
    ///   (emitting `K_head <= 1` streams immediately).
    /// - CB #2 compacts ONLY the `K_head > 1` `len == 1` decode tokens into ONE `BatchDec`
    ///   Read-Only Contrast Coda on exact pre-real-tail `cs_bak` (plus `prefill_contrast` only for
    ///   any `len > 1` / `skip_full` prefill segment whose last token has `K_head > 1`), then runs
    ///   ONE `k_mv_vhead_b` + CB #2 sampling.
    fn prefill_packed_lazy(
        &self,
        segs: &[PackedSeg],
        skip_full: Option<&[bool]>,
        do_sample: bool,
        write_compact: bool,
        mirror_single_ar_logits: bool,
    ) -> (CmdBuf, LazyPackedP1) {
        let total_t: usize = segs.iter().map(|s| s.len).sum();
        if self.ba.get().cap < total_t {
            self.gpu.sync();
            self.ensure_batch(total_t);
        }
        let seg_skip_full = |si: usize| skip_full.map_or(false, |sf| sf[si]);
        let mut want_segs: Vec<(usize, PackedSeg, bool)> = Vec::new(); // (wi, seg, is_ro_dec)
        let mut want_items: Vec<(usize, usize)> = Vec::new();
        let mut want_samps: Vec<BatchSample> = Vec::new();
        for (si, &s) in segs.iter().enumerate() {
            if !s.want_logits { continue; }
            let wi = want_segs.len();
            let is_ro_dec = s.len == 1 && !seg_skip_full(si);
            want_segs.push((wi, s, is_ro_dec));
            want_items.push((s.seq, s.p0 + s.len - 1));
            want_samps.push(s.sample);
        }
        let want_count = want_segs.len();
        let alpha = self.loop_cd.get();
        let has_qlog = self.has_qualia_logits();
        let all_greedy = want_samps.iter().all(|s| s.is_greedy());
        let max_k_tk: u32 = want_samps.iter()
            .map(|sp| if sp.is_greedy() { 64 } else { sp.top_k.clamp(1, 128).max(64) as u32 })
            .max()
            .unwrap_or(64);
        let out_idxs: Vec<u32> = want_items.iter()
            .map(|&(seq, pos)| (self.tok_base(seq) + pos + 1) as u32)
            .collect();
        let compact_opt = if write_compact { Some(self.compact_tok_off() as u32) } else { None };

        // ---- CB #1: mixed prefill + decode real forward + batched LM-head + V_head check
        let cb1 = self.gpu.cmd();
        let p1 = self.encode_prefill_packed_core(&cb1, segs, false, do_sample, write_compact, None, skip_full, true)
            .expect("lazy_cd_p1 metadata");
        cb1.commit();
        cb1.waitUntilCompleted();

        let counts = self.read_vhead_counts(want_count);
        let active: Vec<usize> = (0..want_count).filter(|&wi| counts[wi] > 1).collect();
        self.lazy_cd_skips.set(self.lazy_cd_skips.get() + (want_count - active.len()) as u64);
        self.lazy_cd_runs.set(self.lazy_cd_runs.get() + active.len() as u64);
        let need_mirror = mirror_single_ar_logits && want_count == 1;

        if active.is_empty() {
            if !has_qlog && !need_mirror {
                return (cb1, p1);
            }
            let cb2 = self.gpu.cmd();
            let e2 = Enc::new(&cb2);
            self.bind(&e2);
            if has_qlog {
                self.apply_qualia_logits(&e2, p1.logits_off, p1.row_stride as u32, want_count);
                if do_sample {
                    self.encode_batch_sample(
                        &e2, &want_items, &want_samps,
                        p1.row_stride as u32, p1.logits_off, p1.logits_off + p1.amax_rel, compact_opt,
                    );
                }
            }
            if need_mirror {
                let act_b = self.act.borrow();
                self.copy_f32(&e2, &act_b, p1.logits_off, &act_b, self.ar.logits, self.n_vocab as u32);
                self.copy_f32(&e2, &act_b, p1.fout_src_off, &act_b, self.ar.fout, E as u32);
            }
            e2.end();
            cb2.commit();
            return (cb2, p1);
        }

        // ---- CB #2: partition active tokens into compacted Read-Only decode vs prefill contrast
        let mut active_dec: Vec<usize> = Vec::new();
        let mut active_pf: Vec<usize> = Vec::new();
        for &wi in &active {
            if want_segs[wi].2 { active_dec.push(wi); } else { active_pf.push(wi); }
        }
        let saved_qgates = self.read_qualia_gates();
        let sk_off = self.ba.get().sk;

        // 1. Compacted Read-Only Contrast Coda for active `len == 1` decode tokens (up to B=64!)
        if !active_dec.is_empty() {
            let md = active_dec.len();
            let dec_items: Vec<(usize, usize)> = active_dec.iter().map(|&wi| want_items[wi]).collect();
            let dec_seqs: Vec<usize> = dec_items.iter().map(|&(seq, _)| seq).collect();
            let dec_tok_idxs: Vec<usize> = active_dec.iter().map(|&wi| p1.want_tok_idxs[wi]).collect();
            self.batch_arena_ex(md, 1);
            if self.has_think_only_qualia() {
                let st_ptr = self.qualia_think_state.contents().as_ptr() as *const u32;
                let bits: Vec<bool> = dec_items.iter().map(|&(seq, _)| unsafe { *st_ptr.add(seq) != 0 }).collect();
                self.set_think_bits_from_vec(&bits);
            }
            if let Some(ref sg) = saved_qgates {
                self.write_qualia_gates_compacted(sg, &dec_tok_idxs);
            }
            let shared_plan2 = self.prepare_shared_read_plan(&dec_items);
            let bd = self.batched.borrow();
            let d = bd.as_ref().unwrap();
            let cb_d = self.gpu.cmd();
            let e_d = Enc::new(&cb_d);
            self.bind_batch(&e_d, d);
            for vi in 0..p1.snap_nvec {
                for (j, &wi) in active_dec.iter().enumerate() {
                    self.copy_f32(&e_d, &self.cd_snap_buf, ((vi * want_count + wi) * E) as u32,
                                  &d.buf, (j * d.stride) as u32 + Arena::vec(vi + 1), E as u32);
                }
            }
            let mut st: Vec<usize> = (1..p1.snap_nvec).collect();
            let mut early = p1.snap_nvec;
            let mut va2 = VecAlloc { next: p1.snap_nvec + 1, n: N_VEC };
            self.done.set(N_SLOT);
            e_d.buf(&self.cs_bak, 0, 4);
            self.wstream_begin_tail(md);
            {
                let _ro_guard = self.enter_ro_cd_tail();
                for ip in LOOP_END..N_PHYS {
                    early = self.layer_batch(&e_d, &dec_items, &dec_seqs, d, ip, ip, early, &mut st, None, &mut va2, &[], shared_plan2.as_ref());
                }
            }
            e_d.buf(&self.cs, 0, 4);
            self.wstream_end();
            self.output_mix_batch(&e_d, early, &st, self.ar.fout2, d, md);
            {
                let act_b = self.act.borrow();
                for j in 0..md {
                    self.copy_f32(&e_d, &d.buf, (j * d.stride) as u32 + self.ar.fout2,
                                  &act_b, sk_off + (j * E) as u32, E as u32);
                }
            }
            // Fast path (99% of Sarathi mixed steps): no active prefill tail -> finish in this single CB #2!
            if active_pf.is_empty() {
                let mut vflags = 1u32;
                if do_sample && !has_qlog {
                    if all_greedy { vflags |= 4; } else { vflags |= 2; }
                }
                let active_out_idxs: Vec<u32> = active_dec.iter().map(|&wi| out_idxs[wi]).collect();
                self.apply_vhead_softapc_ex(
                    &e_d, md, max_k_tk, sk_off, E as u32,
                    p1.logits_off, p1.row_stride as u32,
                    p1.logits_off + p1.amax_rel, p1.row_stride as u32,
                    alpha, vflags, Some(&active_dec),
                    (vflags & 4 != 0).then_some(active_out_idxs.as_slice()),
                    compact_opt,
                );
                if has_qlog {
                    self.apply_qualia_logits(&e_d, p1.logits_off, p1.row_stride as u32, want_count);
                    if do_sample {
                        self.encode_batch_sample(
                            &e_d, &want_items, &want_samps,
                            p1.row_stride as u32, p1.logits_off, p1.logits_off + p1.amax_rel, compact_opt,
                        );
                    }
                } else if do_sample && !all_greedy {
                    self.encode_batch_sample_lazy_p2(
                        &e_d, &want_items, &want_samps, &active_dec,
                        p1.row_stride as u32, p1.logits_off + p1.amax_rel, compact_opt,
                    );
                }
                if need_mirror {
                    let act_b = self.act.borrow();
                    self.copy_f32(&e_d, &act_b, p1.logits_off, &act_b, self.ar.logits, self.n_vocab as u32);
                    self.copy_f32(&e_d, &act_b, p1.fout_src_off, &act_b, self.ar.fout, E as u32);
                }
                e_d.end();
                cb_d.commit();
                return (cb_d, p1);
            }
            e_d.end();
            cb_d.commit();
            if saved_qgates.is_some() {
                // Ensure `active_dec` finished reading `vals_buf` before rewriting for `active_pf`.
                cb_d.waitUntilCompleted();
            }
        }

        // 2. Active `len > 1` / `skip_full` prefill segments (0 or 1 on chunk boundaries) + unified Soft-APC
        let mut active_ordered: Vec<usize> = active_dec;
        let md = active_ordered.len();
        for (k, &wi) in active_pf.iter().enumerate() {
            if let Some(ref sg) = saved_qgates {
                self.write_qualia_gates_compacted(sg, &[p1.want_tok_idxs[wi]]);
            }
            let cb_p = self.gpu.cmd();
            let mut cx = Cx { e: Enc::new(&cb_p), cb: None };
            self.bind(&cx.e);
            let mut dv = Vec::with_capacity(p1.snap_nvec);
            {
                let act_b = self.act.borrow();
                for vi in 0..p1.snap_nvec {
                    let v_slot = vi + 1;
                    dv.push(v_slot);
                    self.copy_f32(&cx.e, &self.cd_snap_buf, ((vi * want_count + wi) * E) as u32,
                                  &act_b, Arena::vec(v_slot), E as u32);
                }
            }
            let (_, seg, _) = want_segs[wi];
            self.prefill_contrast(&mut cx, seg.seq, seg.p0 + seg.len - 1, &dv);
            self.bind(&cx.e);
            {
                let act_b = self.act.borrow();
                self.copy_f32(&cx.e, &act_b, self.ar.fout2, &act_b, sk_off + ((md + k) * E) as u32, E as u32);
            }
            cx.e.end();
            cb_p.commit();
            if saved_qgates.is_some() && k + 1 < active_pf.len() {
                cb_p.waitUntilCompleted();
            }
            active_ordered.push(wi);
        }

        let m_tot = active_ordered.len();
        let cb_fin = self.gpu.cmd();
        let e_fin = Enc::new(&cb_fin);
        self.bind(&e_fin);
        let mut vflags = 1u32;
        if do_sample && !has_qlog {
            if all_greedy { vflags |= 4; } else { vflags |= 2; }
        }
        let active_out_idxs: Vec<u32> = active_ordered.iter().map(|&wi| out_idxs[wi]).collect();
        self.apply_vhead_softapc_ex(
            &e_fin, m_tot, max_k_tk, sk_off, E as u32,
            p1.logits_off, p1.row_stride as u32,
            p1.logits_off + p1.amax_rel, p1.row_stride as u32,
            alpha, vflags, Some(&active_ordered),
            (vflags & 4 != 0).then_some(active_out_idxs.as_slice()),
            compact_opt,
        );
        if has_qlog {
            self.apply_qualia_logits(&e_fin, p1.logits_off, p1.row_stride as u32, want_count);
            if do_sample {
                self.encode_batch_sample(
                    &e_fin, &want_items, &want_samps,
                    p1.row_stride as u32, p1.logits_off, p1.logits_off + p1.amax_rel, compact_opt,
                );
            }
        } else if do_sample && !all_greedy {
            self.encode_batch_sample_lazy_p2(
                &e_fin, &want_items, &want_samps, &active_ordered,
                p1.row_stride as u32, p1.logits_off + p1.amax_rel, compact_opt,
            );
        }
        if need_mirror {
            let act_b = self.act.borrow();
            self.copy_f32(&e_fin, &act_b, p1.logits_off, &act_b, self.ar.logits, self.n_vocab as u32);
            self.copy_f32(&e_fin, &act_b, p1.fout_src_off, &act_b, self.ar.fout, E as u32);
        }
        e_fin.end();
        cb_fin.commit();
        (cb_fin, p1)
    }

    /// for decode tokens, and one batched `k_gemm_qx` LM head + GPU sampling).
    pub fn prefill_packed(&self, segs: &[PackedSeg]) -> CmdBuf {
        if self.can_lazy_prefill_packed(segs) {
            return self.prefill_packed_lazy(segs, None, true, false, true).0;
        }
        let cb = self.gpu.cmd();
        self.encode_prefill_packed(&cb, segs);
        cb.commit();
        cb
    }

    /// Like `prefill_packed`, with per-segment `skip_full` flags (for packed Sarathi SWA replay
    /// over already-mounted NoPE full-attention pages).
    pub fn prefill_packed_ex(&self, segs: &[PackedSeg], skip_full: &[bool]) -> CmdBuf {
        assert_eq!(segs.len(), skip_full.len());
        if self.can_lazy_prefill_packed(segs) {
            return self.prefill_packed_lazy(segs, Some(skip_full), true, false, true).0;
        }
        let cb = self.gpu.cmd();
        self.encode_prefill_packed_core(&cb, segs, false, true, false, None, Some(skip_full), false);
        cb.commit();
        cb
    }

    pub fn prefill_packed_with_select_logits_ex(
        &self, segs: &[PackedSeg], capture: &[bool], skip_full: &[bool],
    ) -> Vec<Option<Vec<f32>>> {
        assert_eq!(segs.len(), skip_full.len());
        self.prefill_packed_with_select_logits_opt(segs, capture, Some(skip_full))
    }

    fn prefill_packed_with_select_logits_opt(
        &self, segs: &[PackedSeg], capture: &[bool], skip_full: Option<&[bool]>,
    ) -> Vec<Option<Vec<f32>>> {
        assert_eq!(segs.len(), capture.len());
        let mut out = vec![None; segs.len()];
        let want_count = segs.iter().filter(|s| s.want_logits).count();
        let any_cap = segs.iter().zip(capture).any(|(s, &c)| s.want_logits && c);
        if self.can_lazy_prefill_packed(segs) {
            let (cb, p1) = self.prefill_packed_lazy(segs, skip_full, true, want_count > 0, false);
            cb.waitUntilCompleted();
            if any_cap {
                let act = self.act.borrow();
                let mut wi = 0usize;
                for (i, s) in segs.iter().enumerate() {
                    if s.want_logits {
                        if capture[i] {
                            out[i] = Some(act.read_range::<f32>((p1.logits_off as usize + wi * p1.row_stride) * 4, self.n_vocab));
                        }
                        wi += 1;
                    }
                }
            }
            return out;
        }
        if !any_cap {
            let cb = self.gpu.cmd();
            self.encode_prefill_packed_core(&cb, segs, false, true, want_count > 0, None, skip_full, false);
            cb.commit();
            cb.waitUntilCompleted();
            return out;
        }
        let cd = self.loop_cd.get() != 0.0;
        if want_count <= 1 {
            let cb = self.gpu.cmd();
            self.encode_prefill_packed_core(&cb, segs, false, true, want_count > 0, None, skip_full, false);
            cb.commit();
            cb.waitUntilCompleted();
            for (i, s) in segs.iter().enumerate() {
                if s.want_logits && capture[i] { out[i] = Some(self.logits().to_vec()); }
            }
            return out;
        }
        if cd || want_count > MAX_BATCH {
            let all = self.prefill_packed_with_logits_opt(segs, skip_full);
            for (i, lg) in all.into_iter().enumerate() {
                if capture[i] { out[i] = lg; }
            }
            return out;
        }
        let total_t: usize = segs.iter().map(|s| s.len).sum();
        self.ensure_batch(total_t);
        self.ensure_batch_logits(total_t, want_count);
        let cb = self.gpu.cmd();
        self.encode_prefill_packed_core(&cb, segs, false, true, true, None, skip_full, false);
        cb.commit();
        cb.waitUntilCompleted();
        let b = self.ba.get();
        let align64 = |n: usize| n.div_ceil(64) * 64;
        let row_stride = align64(self.ar.vocab_pad as usize) + 512;
        let fout_floats = align64(total_t * E) + if want_count < total_t { align64(want_count * E) } else { 0 };
        let logits_off = b.phase_base as usize + fout_floats;
        let act = self.act.borrow();
        let mut wi = 0usize;
        for (i, s) in segs.iter().enumerate() {
            if s.want_logits {
                if capture[i] {
                    out[i] = Some(act.read_range::<f32>((logits_off + wi * row_stride) * 4, self.n_vocab));
                }
                wi += 1;
            }
        }
        out
    }

    /// Like `prefill_packed`, synchronous, returning the raw logits vector for each segment that
    /// asked for `want_logits` (tests / verification).
    pub fn prefill_packed_with_logits(&self, segs: &[PackedSeg]) -> Vec<Option<Vec<f32>>> {
        self.prefill_packed_with_logits_opt(segs, None)
    }

    pub fn prefill_packed_with_logits_ex(&self, segs: &[PackedSeg], skip_full: &[bool]) -> Vec<Option<Vec<f32>>> {
        assert_eq!(segs.len(), skip_full.len());
        self.prefill_packed_with_logits_opt(segs, Some(skip_full))
    }

    fn prefill_packed_with_logits_opt(&self, segs: &[PackedSeg], skip_full: Option<&[bool]>) -> Vec<Option<Vec<f32>>> {
        let mut out = vec![None; segs.len()];
        let want_count = segs.iter().filter(|s| s.want_logits).count();
        if self.can_lazy_prefill_packed(segs) {
            let (cb, p1) = self.prefill_packed_lazy(segs, skip_full, true, false, false);
            cb.waitUntilCompleted();
            let act = self.act.borrow();
            let mut wi = 0usize;
            for (i, s) in segs.iter().enumerate() {
                if s.want_logits {
                    out[i] = Some(act.read_range::<f32>((p1.logits_off as usize + wi * p1.row_stride) * 4, self.n_vocab));
                    wi += 1;
                }
            }
            return out;
        }
        if want_count <= 1 {
            let cb = self.gpu.cmd();
            self.encode_prefill_packed_core(&cb, segs, false, true, false, None, skip_full, false);
            cb.commit();
            cb.waitUntilCompleted();
            for (i, s) in segs.iter().enumerate() {
                if s.want_logits { out[i] = Some(self.logits().to_vec()); }
            }
            return out;
        }
        // Multiple segments wanting logits: capture each into a BatchDec slice during the pass.
        self.batch_arena(want_count.min(MVB_NT).max(want_count));
        let cb = self.gpu.cmd();
        self.encode_prefill_packed_core(&cb, segs, true, true, false, None, skip_full, false);
        cb.commit();
        cb.waitUntilCompleted();
        let mut wi = 0usize;
        for (i, s) in segs.iter().enumerate() {
            if s.want_logits {
                out[i] = Some(self.batch_logits(wi));
                wi += 1;
            }
        }
        out
    }

    pub fn encode_prefill_packed(&self, cb: &CmdBuf, segs: &[PackedSeg]) {
        self.encode_prefill_packed_ex(cb, segs, false, true, false);
    }

    /// Like `prefill_packed_with_logits`, but returns each `want_logits` segment's LM-head input
    /// (`fout`) instead. Used to seed a latent rollout from a batched agent prefill.
    pub fn prefill_packed_hidden(&self, segs: &[PackedSeg]) -> Vec<Option<Vec<f32>>> {
        let want_count = segs.iter().filter(|s| s.want_logits).count();
        assert!(want_count >= 1, "prefill_packed_hidden needs at least one want_logits segment");
        let mut out = vec![None; segs.len()];
        if want_count == 1 {
            self.prefill_packed(segs).waitUntilCompleted();
            for (i, s) in segs.iter().enumerate() {
                if s.want_logits { out[i] = Some(self.hidden_at(s.seq)); }
            }
            return out;
        }
        self.batch_arena(want_count);
        let cb = self.gpu.cmd();
        self.encode_prefill_packed_ex(&cb, segs, true, true, false);
        cb.commit();
        cb.waitUntilCompleted();
        let mut wi = 0usize;
        for (i, s) in segs.iter().enumerate() {
            if s.want_logits { out[i] = Some(self.batch_hidden_slot(wi)); wi += 1; }
        }
        out
    }

    /// Like `prefill_packed_hidden`, plus each `want_logits` segment's full logits (the soft latent
    /// step needs the prompt's next-token distribution to seed step 0).
    pub fn prefill_packed_hidden_logits(&self, segs: &[PackedSeg]) -> Vec<Option<(Vec<f32>, Vec<f32>)>> {
        let want_count = segs.iter().filter(|s| s.want_logits).count();
        assert!(want_count >= 1, "prefill_packed_hidden_logits needs a want_logits segment");
        let mut out = vec![None; segs.len()];
        if want_count == 1 {
            self.prefill_packed(segs).waitUntilCompleted();
            for (i, s) in segs.iter().enumerate() {
                if s.want_logits { out[i] = Some((self.hidden_at(s.seq), self.logits().to_vec())); }
            }
            return out;
        }
        self.batch_arena(want_count);
        let cb = self.gpu.cmd();
        self.encode_prefill_packed_ex(&cb, segs, true, true, false);
        cb.commit();
        cb.waitUntilCompleted();
        let mut wi = 0usize;
        for (i, s) in segs.iter().enumerate() {
            if s.want_logits {
                out[i] = Some((self.batch_hidden_slot(wi), self.batch_logits(wi)));
                wi += 1;
            }
        }
        out
    }

    pub(super) fn encode_prefill_packed_ex(
        &self,
        cb: &CmdBuf,
        segs: &[PackedSeg],
        capture_multi_logits: bool,
        do_sample: bool,
        write_compact: bool,
    ) {
        self.encode_prefill_packed_core(cb, segs, capture_multi_logits, do_sample, write_compact, None, None, false);
    }

    pub(super) fn encode_prefill_packed_lazy_p1(
        &self,
        cb: &CmdBuf,
        segs: &[PackedSeg],
        do_sample: bool,
        write_compact: bool,
    ) -> LazyPackedP1 {
        self.encode_prefill_packed_core(cb, segs, false, do_sample, write_compact, None, None, true)
            .expect("lazy_cd_p1 metadata")
    }

    pub(super) fn encode_prefill_packed_wide_verify(
        &self,
        cb: &CmdBuf,
        segs: &[PackedSeg],
        hist_stride: usize,
        need_logits: bool,
        wide_topk: Option<&[u32]>,
    ) {
        self.encode_prefill_packed_core(cb, segs, false, true, true, Some((hist_stride, need_logits, wide_topk)), None, false);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_prefill_packed_core(
        &self,
        cb: &CmdBuf,
        segs: &[PackedSeg],
        capture_multi_logits: bool,
        do_sample: bool,
        write_compact: bool,
        wide_verify: Option<(usize, bool, Option<&[u32]>)>,
        skip_full: Option<&[bool]>,
        lazy_cd_p1: bool,
    ) -> Option<LazyPackedP1> {
        assert!(self.paged_mode, "packed prefill requires paged KV");
        assert!(!segs.is_empty(), "packed prefill needs at least one segment");
        if let Some(sf) = skip_full {
            assert_eq!(sf.len(), segs.len(), "skip_full length mismatch");
        }
        let seg_skip_full = |si: usize| skip_full.map_or(false, |sf| sf[si]);
        let total_t: usize = segs.iter().map(|s| s.len).sum();
        assert!(total_t >= 1 && total_t <= self.chunk, "packed prefill total {total_t} exceeds chunk {}", self.chunk);
        assert!(total_t <= self.ba.get().cap, "batch arena: call ensure_batch() first");
        for (i, s) in segs.iter().enumerate() {
            assert!(s.len >= 1, "empty packed prefill segment");
            assert!(s.seq < self.streams, "stream {} of {}", s.seq, self.streams);
            assert!(s.p0 + s.len <= self.max_ctx, "stream {} exceeds max_ctx {}", s.seq, self.max_ctx);
            for other in &segs[..i] {
                assert_ne!(s.seq, other.seq, "duplicate stream {} in packed prefill", s.seq);
            }
        }

        let is_wide_verify = wide_verify.is_some();
        let hist_stride_opt = wide_verify.map(|(hs, _, _)| hs);
        let wide_need_logits = wide_verify.map_or(false, |(_, nl, _)| nl);
        let wide_topk = wide_verify.and_then(|(_, _, tk)| tk);
        let use_topk = wide_topk.is_some();
        self.wide_logits_view.set(None);
        self.wide_topk_view.set(None);

        let alpha = self.loop_cd.get();
        let cd_pass = self.loop_cd_pass.get().min(N_PASS - 1);
        let want_count = segs.iter().filter(|s| s.want_logits).count();
        let cd = (want_count > 0 || is_wide_verify) && alpha != 0.0;
        let split_dec = self.loop_kv.is_per_loop();
        let all_dec = segs.iter().enumerate().all(|(si, s)| s.len == 1 && !seg_skip_full(si));
        // Batched tiled-GEMM `--loop-cd` contrast tail: runs the 6-layer contrast tail once across
        // all `all_dec` or `wide_verify` tokens into `fout2` (`b.sk`), blends `(1+a)*fout - a*fout2`
        // before ONE tiled `k_gemm_qx` LM-head pass (saves 40x serial contrast tails & 2x LM-head reads!).
        let cd_batched = cd && split_dec && (is_wide_verify || (!strict_parity() && want_count >= 2 && all_dec && want_count == total_t));
        if is_wide_verify {
            let logits_rows = if wide_need_logits && !use_topk { total_t } else { total_t.min(MAX_BATCH) };
            let topk_floats = if use_topk { total_t * 256 } else { 0 };
            self.ensure_batch_logits_cap_ex(total_t, total_t, logits_rows, topk_floats);
        } else if (want_count >= 2 && !strict_parity() && (!cd || cd_batched)) || (lazy_cd_p1 && want_count >= 1) {
            self.ensure_batch_logits(total_t, want_count);
        }
        if is_wide_verify || !all_dec || !self.has_think_only_qualia() {
            self.prepare_qualia_think_packed(segs);
        }

        // Summarize any newly completed full-attention pages before Quest scoring runs (ALL segments:
        // decode, chunked prefill, KV-native writes, and packed SWA replay!).
        if !is_wide_verify && self.sparse_on() {
            for (si, s) in segs.iter().enumerate() {
                let done_pages = if seg_skip_full(si) {
                    let pg = self.paged.borrow();
                    pg.as_ref().map_or(s.p0, |p| p.seqs[s.seq].n_pos) / crate::paged::KV_BLK
                } else {
                    s.p0 / crate::paged::KV_BLK
                };
                if done_pages > 0 {
                    self.summarize_full_pages(s.seq, done_pages, s.p0.max(done_pages * crate::paged::KV_BLK));
                }
            }
        }

        // Check SWA page headroom for all segments together; if tight, sync and retire stale SWA
        // pages older than each segment's read window before mapping.
        if !is_wide_verify {
            let (need, free) = {
                let pg = self.paged.borrow();
                let p = pg.as_ref().expect("packed prefill without a page pool");
                let n: usize = segs.iter().map(|s| {
                    let pn = p.prefill_need(s.seq, 0, s.p0, s.len);
                    // A `len == 1` decode step using `prepare_cow` retires `page - swa_keep` in-place.
                    if s.len == 1 && pn == 1 && s.p0 == p.seqs[s.seq].n_pos {
                        let page = s.p0 / crate::paged::KV_BLK;
                        if page >= p.swa_keep && p.seqs[s.seq].swa.entry(page - p.swa_keep) != crate::paged::INVALID {
                            return 0;
                        }
                    }
                    pn
                }).sum();
                (n, p.free_pages(0))
            };
            if need > free {
                self.gpu.sync();
                let mut pg = self.paged.borrow_mut();
                let p = pg.as_mut().expect("packed prefill without a page pool");
                for s in segs {
                    let (mut lo, _) = crate::paged::prefill_range_win(0, s.p0, s.len, 0, self.swa_win);
                    if s.swa_min_kpos > 0 { lo = lo.max(s.swa_min_kpos / crate::paged::KV_BLK); }
                    p.retire_before(s.seq, 0, lo);
                }
                for seq in 0..p.seqs.len() {
                    let npos = p.seqs[seq].n_pos;
                    if npos == 0 { continue; }
                    let mut lo = (npos + 1).saturating_sub(self.swa_win) / crate::paged::KV_BLK;
                    if p.seqs[seq].swa_min_kpos > 0 { lo = lo.max(p.seqs[seq].swa_min_kpos / crate::paged::KV_BLK); }
                    p.retire_before(seq, 0, lo);
                }
                let need2: usize = segs.iter().map(|s| {
                    let pn = p.prefill_need(s.seq, 0, s.p0, s.len);
                    if s.len == 1 && pn == 1 && s.p0 == p.seqs[s.seq].n_pos {
                        let page = s.p0 / crate::paged::KV_BLK;
                        if page >= p.swa_keep && p.seqs[s.seq].swa.entry(page - p.swa_keep) != crate::paged::INVALID {
                            return 0;
                        }
                    }
                    pn
                }).sum();
                assert!(need2 <= p.free_pages(0),
                    "sliding-window page pool too small for packed prefill ({need2} pages needed, {} free)", p.free_pages(0));
            }
        }

        // Build flat uint32 metadata for the packed kernels + decode segment list (`len == 1 && !skip_full`).
        let mut seg_t0: Vec<usize> = Vec::with_capacity(segs.len());
        let mut dec_segs: Vec<(usize, usize, usize, usize)> = Vec::new(); // (si, tok_idx, seq, pos)
        let mut meta: Vec<u32> = Vec::new();
        let tok_seg_off = meta.len() as u32;
        let mut cur_t = 0usize;
        for (si, s) in segs.iter().enumerate() {
            seg_t0.push(cur_t);
            if split_dec && s.len == 1 && !seg_skip_full(si) {
                dec_segs.push((si, cur_t, s.seq, s.p0));
            }
            for _ in 0..s.len { meta.push(si as u32); }
            cur_t += s.len;
        }
        let seg_seq_off = meta.len() as u32;
        for s in segs { meta.push(s.seq as u32); }
        let seg_t0_off = meta.len() as u32;
        for &t0 in &seg_t0 { meta.push(t0 as u32); }
        let seg_len_off = meta.len() as u32;
        for s in segs { meta.push(s.len as u32); }
        let seg_p0_off = meta.len() as u32;
        for (si, s) in segs.iter().enumerate() {
            meta.push((s.p0 as u32) | if seg_skip_full(si) { 0x8000_0000 } else { 0 });
        }
        let is_pf_seg = |si: usize, s: &PackedSeg| -> bool { !split_dec || s.len > 1 || seg_skip_full(si) };
        let any_klo = segs.iter().enumerate().any(|(si, s)| is_pf_seg(si, s) && s.swa_min_kpos > 0);
        // Page-aligned `kc0` in `k_attn_b_tile_t` keeps QT=16 bit-exact to QT=8 even past `swin`!
        let any_swa_wrap = false;
        let build_qtiles = |meta: &mut Vec<u32>, aqt: usize| -> (u32, u32, usize) {
            let off = meta.len() as u32;
            let mut n = 0usize;
            let mut klo: Vec<u32> = Vec::new();
            for (si, s) in segs.iter().enumerate() {
                if !is_pf_seg(si, s) { continue; }
                let mut q = 0usize;
                while q < s.len {
                    let nq = aqt.min(s.len - q);
                    meta.push(s.seq as u32);
                    meta.push((seg_t0[si] + q) as u32);
                    meta.push((s.p0 + q) as u32);
                    meta.push(nq as u32);
                    if any_klo { klo.push(s.swa_min_kpos as u32); }
                    n += 1;
                    q += aqt;
                }
            }
            let klo_off = if any_klo {
                let ko = meta.len() as u32;
                meta.extend_from_slice(&klo);
                ko
            } else { 0u32 };
            (off, klo_off, n)
        };
        let use_big_qt = !is_wide_verify && total_t > 16;
        let need_qt8 = use_big_qt && (any_swa_wrap || self.sparse_prefill_wanted());
        let (qtiles_off, qtile_klo_off, n_qtiles) = build_qtiles(&mut meta, if use_big_qt { 16 } else { 8 });
        let (qtiles8_off, qtile8_klo_off, n_qtiles8) = if need_qt8 {
            build_qtiles(&mut meta, 8)
        } else {
            (qtiles_off, qtile_klo_off, n_qtiles)
        };
        let tile_qts = [if use_big_qt { 16 } else { 8 }, if need_qt8 { 8 } else if use_big_qt { 16 } else { 8 }];
        let mut set_offs = [0u32; 8];
        for kind in 0..2 {
            for (qi, &qt) in tile_qts.iter().enumerate() {
                let n_tiles: usize = segs.iter().enumerate().filter(|&(si, s)| is_pf_seg(si, s)).map(|(_, s)| s.len.div_ceil(qt)).sum();
                set_offs[kind * 4 + qi * 2] = meta.len() as u32;
                meta.extend(std::iter::repeat(0u32).take(n_tiles));
                set_offs[kind * 4 + qi * 2 + 1] = meta.len() as u32;
                meta.extend(std::iter::repeat(0u32).take(n_tiles));
            }
        }
        // Per-tile fold word of the fused per-row ProtoMem fold (`u32::MAX`: the tile folds nothing);
        // only a sparse Quest sub-block's tiles get one. Same order as the page-set arrays.
        let fold_row = self.sparse_prefill_fold();
        let mut fold_offs = [0u32; 2];
        for (qi, &qt) in tile_qts.iter().enumerate() {
            let n_tiles: usize = segs.iter().enumerate().filter(|&(si, s)| is_pf_seg(si, s)).map(|(_, s)| s.len.div_ceil(qt)).sum();
            fold_offs[qi] = meta.len() as u32;
            meta.extend(std::iter::repeat(u32::MAX).take(n_tiles));
        }
        let mut kivi_tail_offs = [[0u32; 2]; 2];
        let mut kivi_loc_offs = [0u32; 2];
        if self.any_kivi() && (n_qtiles > 0 || n_qtiles8 > 0) {
            let seq_npos: Vec<usize> = {
                let pg = self.paged.borrow();
                let p = pg.as_ref().expect("packed prefill without a pool");
                segs.iter().map(|s| p.seqs[s.seq].n_pos).collect()
            };
            for (qi, &qt) in tile_qts.iter().enumerate() {
                for kind in 0..2usize {
                    kivi_tail_offs[kind][qi] = meta.len() as u32;
                    for (si, s) in segs.iter().enumerate() {
                        if !is_pf_seg(si, s) { continue; }
                        // Wide verify leaves all verify tokens unsealed in `tail_buf[pos - (p0 & ~31)]`
                        // until `commit_verify_multi` seals completed pages after acceptance/rollback.
                        // `skip_full` SWA replay reads mounted sealed Full pages (`seq_npos & ~31`).
                        let tp0 = if is_wide_verify {
                            (s.p0 & !(crate::paged::KV_BLK - 1)) as u32
                        } else if kind == 1 && seg_skip_full(si) {
                            (seq_npos[si] & !(crate::paged::KV_BLK - 1)) as u32
                        } else {
                            ((s.p0 + s.len) & !(crate::paged::KV_BLK - 1)) as u32
                        };
                        for _ in 0..s.len.div_ceil(qt) { meta.push(tp0); }
                    }
                }
                kivi_loc_offs[qi] = meta.len() as u32;
                for (si, s) in segs.iter().enumerate() {
                    if !is_pf_seg(si, s) { continue; }
                    for _ in 0..s.len.div_ceil(qt) {
                        meta.push(seg_t0[si] as u32);
                        meta.push(s.p0 as u32);
                    }
                }
            }
        }

        let mut e = Enc::new(cb);
        self.bind(&e);
        if !is_wide_verify && all_dec && self.has_think_only_qualia() {
            let items: Vec<(usize, usize)> = segs.iter().map(|s| (s.seq, s.p0)).collect();
            self.encode_qualia_think_gpu(&e, &items);
        }
        // Map pages (+ COW if needed) and flush parity 0 (plus parity 1 for decode / --loop-cd).
        // Wide verify already ran `prepare_verify` + COW + both-parity flush before calling us.
        if !is_wide_verify {
            for (si, s) in segs.iter().enumerate() {
                let sf = seg_skip_full(si);
                let mut used_step_cow = false;
                let (cf, cs) = {
                    let mut pg = self.paged.borrow_mut();
                    let p = pg.as_mut().expect("packed prefill without a page pool");
                    let page = (s.p0 / crate::paged::KV_BLK) as i64;
                    let can_step_cow = !sf
                        && s.len == 1
                        && s.p0 == p.seqs[s.seq].n_pos
                        && page <= p.seqs[s.seq].last_page[0] + 1
                        && page <= p.seqs[s.seq].last_page[1] + 1;
                    if can_step_cow {
                        used_step_cow = true;
                        let copies = p.prepare_cow(s.seq, s.p0);
                        p.seqs[s.seq].swa_min_kpos = s.swa_min_kpos;
                        (copies[1].into_iter().collect(), copies[0].into_iter().collect())
                    } else {
                        let cf = if sf { Vec::new() } else { p.prepare_prefill_cow(s.seq, 1, s.p0, s.len) };
                        let cs = p.prepare_prefill_cow(s.seq, 0, s.p0, s.len);
                        p.seqs[s.seq].n_pos = p.seqs[s.seq].n_pos.max(s.p0 + s.len);
                        p.seqs[s.seq].swa_min_kpos = s.swa_min_kpos;
                        (cf, cs)
                    }
                };
                for (src, dst) in cf { self.paged_page_copy(&e, 1, src, dst); }
                for (src, dst) in cs { self.paged_page_copy(&e, 0, src, dst); }
                self.paged_write_dirty(&e, s.seq, 0);
                if alpha != 0.0 || used_step_cow || s.len == 1 {
                    self.paged_write_dirty(&e, s.seq, 1);
                }
            }
        }
        // KIVI packed page-seal descriptors per kind: `[seq, pid, t0_tmp, valid_off]` per completed page.
        // Wide verify defers KIVI page sealing to `commit_verify_multi`.
        let mut kivi_seal_desc = [(0u32, 0usize); 2];
        let mut kivi_defer_tails: Vec<(usize, usize, usize, bool)> = Vec::new();
        if self.any_kivi() && !is_wide_verify {
            for (si, s) in segs.iter().enumerate() {
                let first_pg = s.p0 / crate::paged::KV_BLK;
                let last_pg = (s.p0 + s.len - 1) / crate::paged::KV_BLK;
                if (s.p0 % crate::paged::KV_BLK) != 0 && last_pg > first_pg {
                    let tail_p0 = last_pg * crate::paged::KV_BLK;
                    kivi_defer_tails.push((s.seq, seg_t0[si] + (tail_p0 - s.p0), (s.p0 + s.len) - tail_p0, seg_skip_full(si)));
                }
            }
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("packed prefill without a pool");
            for kind in 0..2usize {
                if !self.kind_kivi(kind) { continue; }
                let desc_off = meta.len() as u32;
                let mut n_desc = 0usize;
                for (si, s) in segs.iter().enumerate() {
                    if kind == 1 && seg_skip_full(si) { continue; }
                    let pg0 = s.p0 / crate::paged::KV_BLK;
                    let pg1 = (s.p0 + s.len) / crate::paged::KV_BLK;
                    let tbl = if kind == 0 { &p.seqs[s.seq].swa } else { &p.seqs[s.seq].full };
                    for lp in pg0..pg1 {
                        let pid = tbl.entry(lp);
                        let valid_off = if lp == pg0 { s.p0 % crate::paged::KV_BLK } else { 0 };
                        let t0_tmp = seg_t0[si] + (lp * crate::paged::KV_BLK + valid_off - s.p0);
                        meta.push(s.seq as u32);
                        meta.push(pid);
                        meta.push(t0_tmp as u32);
                        meta.push(valid_off as u32);
                        n_desc += 1;
                    }
                }
                kivi_seal_desc[kind] = (desc_off, n_desc);
            }
        }
        // Build page sets ONLY for prefill segments (`is_pf_seg`); decode tokens use their own
        // decode page-set slots (`decode=true`) + GPU Quest selection inside `layer_b_packed`.
        // With `--sparse-topk`, ALL `is_pf_seg` full-attention spans (wide verify, normal chunked
        // prefill, Sarathi unified prefill, KV-native writes, AND packed SWA replay) use GPU Quest
        // (`pf_sparse_subs`) + VRAM hot-cache via dedicated hole-free `pf_sparse_list_slot` slots.
        // The candidate ceiling is the sub-block's own last token (never the chunk start), so a
        // token's read set does not depend on how the prompt was chunked.
        let mut pf_qual: Vec<Option<(Option<usize>, bool)>> = vec![None; segs.len()]; // (cand_end, is_wide_anchor)
        let pf_sparse_min: usize = std::env::var("INK_SPARSE_PREFILL_MIN_TOK").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        if self.sparse_prefill_wanted() {
            for (si, s) in segs.iter().enumerate() {
                if !is_pf_seg(si, s) { continue; }
                let last_pos = s.p0 + s.len - 1;
                let total_pages = last_pos / crate::paged::KV_BLK + 1;
                if is_wide_verify {
                    let prev_tp0 = self.kivi_tail_pos0_override.replace(Some(s.p0 & !(crate::paged::KV_BLK - 1)));
                    let can_sp = self.sparse_can_select(s.seq, total_pages);
                    self.kivi_tail_pos0_override.set(prev_tp0);
                    if can_sp {
                        pf_qual[si] = Some((None, true));
                    }
                } else if s.len >= pf_sparse_min {
                    pf_qual[si] = Some((None, false));
                }
            }
        }
        // Complete full-attention pages this chunk writes per segment: `layer_b_packed` builds their
        // descriptors per slot before the sparse selection reads them (wide verify seals later).
        let sum_pages: Vec<(usize, usize, usize)> = if self.sparse_on() && !is_wide_verify {
            segs.iter().enumerate()
                .filter(|&(si, s)| is_pf_seg(si, s) && !seg_skip_full(si))
                .filter_map(|(_, s)| {
                    let pg0 = s.p0 / crate::paged::KV_BLK;
                    let pg1 = (s.p0 + s.len) / crate::paged::KV_BLK;
                    (pg1 > pg0).then_some((s.seq, pg0, pg1))
                })
                .collect()
        } else { Vec::new() };
        // Pick sub-block length (power-of-two multiple of 64 >= max tile qt) so total sub-blocks
        // across all qualifying segments never exceeds `pf_sparse_slot_cap()`.
        let pf_slot_cap = self.pf_sparse_slot_cap();
        let mut sb_len = 8usize;
        loop {
            let total_sbs: usize = pf_qual.iter().enumerate().filter_map(|(si, q)| {
                q.map(|(_, is_single)| if is_single { 1 } else { segs[si].len.div_ceil(sb_len) })
            }).sum();
            if total_sbs <= pf_slot_cap || sb_len >= self.chunk {
                break;
            }
            sb_len *= 2;
        }
        let mut pf_sparse_subs: Vec<PfSparseSub> = Vec::new();
        let list_stride = self.list_stride();
        let n_full_layers = self.kv_n_full;
        let mut tile_base = [0usize; 2];
        for (si, s) in segs.iter().enumerate() {
            if !is_pf_seg(si, s) { continue; }
            for kind in 0..2 {
                if kind == 1 {
                    if let Some((_, is_single)) = pf_qual[si] {
                        if is_single {
                            let last_pos = s.p0 + s.len - 1;
                            let total_pages = last_pos / crate::paged::KV_BLK + 1;
                            let list_slot = self.pf_sparse_list_slot(pf_sparse_subs.len());
                            let sel_off = ((list_slot * list_stride) as u32) | crate::sparse::SEL_PER_GROUP_BIT;
                            let n_sel = self.sparse_selected_count(s.seq, total_pages);
                            pf_sparse_subs.push(PfSparseSub {
                                seq: s.seq,
                                list_slot,
                                q_tok_idx: seg_t0[si],
                                q_len: 1,
                                q_pos: s.p0,
                                done_pages: s.p0 / crate::paged::KV_BLK,
                                total_pages,
                                cand_end: None,
                                emit_pf: true,
                            });
                            let nk = (n_sel * crate::paged::KV_BLK) as u32;
                            let fw = if fold_row { self.sparse_prefill_fold_word(s.seq, None, total_pages) } else { u32::MAX };
                            for (qi, &qt) in tile_qts.iter().enumerate() {
                                let nt = s.len.div_ceil(qt);
                                for q in 0..nt {
                                    let tile = tile_base[qi] + q;
                                    meta[set_offs[4 + qi * 2] as usize + tile] = sel_off;
                                    meta[set_offs[4 + qi * 2 + 1] as usize + tile] = nk;
                                    meta[fold_offs[qi] as usize + tile] = fw;
                                }
                            }
                        } else {
                            let done_pages = s.p0 / crate::paged::KV_BLK;
                            let (sink_pages, recent_pages) = self.sparse_window();
                            let n_sb = s.len.div_ceil(sb_len);
                            let mut sb_sel: Vec<(u32, u32)> = Vec::with_capacity(n_sb);
                            let mut sb_fold: Vec<u32> = Vec::with_capacity(n_sb);
                            for sb in 0..n_sb {
                                let sb0 = sb * sb_len;
                                let sb1 = (sb0 + sb_len).min(s.len);
                                let sb_last_pos = s.p0 + sb1 - 1;
                                let sb_total_pages = sb_last_pos / crate::paged::KV_BLK + 1;
                                let cand_end = sb_total_pages.saturating_sub(recent_pages).max(sink_pages).min(sb_total_pages);
                                let list_slot = self.pf_sparse_list_slot(pf_sparse_subs.len());
                                let sel_off = ((list_slot * list_stride) as u32) | crate::sparse::SEL_PER_GROUP_BIT;
                                let n_sel = self.sparse_selected_count_prefill(s.seq, cand_end, sb_total_pages);
                                let tail_exact = s.want_logits && sb + 1 == n_sb;
                                pf_sparse_subs.push(PfSparseSub {
                                    seq: s.seq,
                                    list_slot,
                                    q_tok_idx: seg_t0[si] + if tail_exact { sb1 - 1 } else { sb0 },
                                    q_len: if tail_exact { 1 } else { (sb1 - sb0) as u32 },
                                    q_pos: sb_last_pos,
                                    done_pages,
                                    total_pages: sb_total_pages,
                                    cand_end: Some(cand_end),
                                    emit_pf: sb + 1 == n_sb,
                                });
                                sb_sel.push((sel_off, (n_sel * crate::paged::KV_BLK) as u32));
                                sb_fold.push(if fold_row { self.sparse_prefill_fold_word(s.seq, Some(cand_end), sb_total_pages) } else { u32::MAX });
                            }
                            for (qi, &qt) in tile_qts.iter().enumerate() {
                                let nt = s.len.div_ceil(qt);
                                for q in 0..nt {
                                    let tile = tile_base[qi] + q;
                                    let sub = ((q * qt) / sb_len).min(n_sb - 1);
                                    let (sel, nk) = sb_sel[sub];
                                    meta[set_offs[4 + qi * 2] as usize + tile] = sel;
                                    meta[set_offs[4 + qi * 2 + 1] as usize + tile] = nk;
                                    meta[fold_offs[qi] as usize + tile] = sb_fold[sub];
                                }
                            }
                            self.listed_prefills.set(self.listed_prefills.get() + n_full_layers);
                        }
                        continue;
                    }
                }
                let slot = self.page_set_slot(si, kind, false);
                let set = self.prefill_page_set(s.seq, kind, s.p0, s.len, s.swa_min_kpos, slot);
                let (sel, nk) = set.unwrap_or((0, 0));
                if nk != 0 {
                    let n_layers = self.layers.iter().filter(|l| l.swa == (kind == 0)).count();
                    self.listed_prefills.set(self.listed_prefills.get() + n_layers);
                }
                for (qi, &qt) in tile_qts.iter().enumerate() {
                    let nt = s.len.div_ceil(qt);
                    for q in 0..nt {
                        let tile = tile_base[qi] + q;
                        meta[set_offs[kind * 4 + qi * 2] as usize + tile] = sel;
                        meta[set_offs[kind * 4 + qi * 2 + 1] as usize + tile] = nk;
                    }
                }
            }
            for (qi, &qt) in tile_qts.iter().enumerate() {
                tile_base[qi] += s.len.div_ceil(qt);
            }
        }
        let meta_slot = self.alloc_packed_meta(&meta);

        // Embed each segment straight into its packed slice of b.vec(0).
        let b = self.ba.get();
        let mut ovr_spans: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(segs.len());
        for (si, s) in segs.iter().enumerate() {
            let out = b.vec(0) + (seg_t0[si] * E) as u32;
            let ea = EmbedArgs {
                emb_lo: self.tok_embd.off as u32, emb_hi: (self.tok_embd.off >> 32) as u32,
                row_bytes: self.tok_embd.row_bytes, norm_off: self.tok_norm, out0: out, out1: out,
                tok_index: (self.tok_base(s.seq) + s.p0) as u32, ty: self.tok_embd.ty, eps: self.eps,
            };
            self.go(&e, C_EMBED, "k_embed", &ea, (s.len, 1, 1), 256);
            ovr_spans.push((s.seq, s.p0, s.len, seg_t0[si]));
        }
        self.apply_embd_overrides(&e, b.vec(0), &ovr_spans);

        let mut cd_snaps: Vec<(usize, usize, u32)> = Vec::new(); // (seg_idx, n_vecs, sk_off)
        let mut lazy_snap_nvec = 0usize;
        let mut lazy_out: Option<LazyPackedP1> = None;
        let mut va = VecAlloc { next: 1, n: B_NVEC };
        let mut blocks: Vec<usize> = Vec::new();
        let mut cur = 0usize;
        let meta_offs = (meta_slot, tok_seg_off, seg_seq_off, seg_t0_off, seg_len_off, seg_p0_off, qtiles_off, qtile_klo_off, n_qtiles, qtiles8_off, qtile8_klo_off, n_qtiles8, any_swa_wrap, segs.len(), set_offs, kivi_tail_offs, kivi_loc_offs, kivi_seal_desc, fold_offs);

        let tap_on = self.dspark_enabled();
        let prev_in_packed = self.in_packed.replace(is_wide_verify || !dec_segs.is_empty());
        self.wstream_begin(total_t);
        for ip in 0..LOOP_START {
            if tap_on && ip == 5 { self.dspark_copy_tap(cb, &self.act.borrow(), b.vec(cur), E as u32, total_t, 0); }
            cur = self.layer_b_packed(&e, total_t, segs, &dec_segs, &pf_sparse_subs, &sum_pages, hist_stride_opt, meta_offs, &kivi_defer_tails, ip, ip, cur, &mut blocks, None, &mut va, &[]);
        }
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        let mut bank = (0usize, 0usize);
        for pass in 0..N_PASS {
            if pass > 0 { cur = prelude; blocks = prelude_blocks.clone(); }
            let msg = if pass > 0 { Some(bank) } else { None };
            let pinned: Vec<usize> = { let mut p = vec![prelude]; if pass > 0 { p.push(bank.0); p.push(bank.1); } p };
            let bak_slots = self.loop_kv_late_bak_slots(pass);
            if !bak_slots.is_empty() { self.packed_loopkv_bak(&e, 0, total_t, &bak_slots, &meta_offs); }
            for ip in LOOP_START..LOOP_END {
                if tap_on && pass == 1 && ip == 11 { self.dspark_copy_tap(cb, &self.act.borrow(), b.vec(cur), E as u32, total_t, 1); }
                if tap_on && pass == 2 && ip == 17 { self.dspark_copy_tap(cb, &self.act.borrow(), b.vec(cur), E as u32, total_t, 2); }
                cur = self.layer_b_packed(&e, total_t, segs, &dec_segs, &pf_sparse_subs, &sum_pages, hist_stride_opt, meta_offs, &kivi_defer_tails, slot_of(pass, ip), ip, cur, &mut blocks, msg, &mut va, &pinned);
            }
            if !bak_slots.is_empty() { self.packed_loopkv_bak(&e, 1, total_t, &bak_slots, &meta_offs); }
            bank = (blocks[prelude_blocks.len() + 1], cur);
            if cd && pass == cd_pass {
                if lazy_cd_p1 {
                    let nvec = blocks.len() + 1;
                    assert!(nvec <= 4, "lazy_cd_p1 expected <= 4 state vectors, got {nvec}");
                    lazy_snap_nvec = nvec;
                    let act_b = self.act.borrow();
                    if all_dec && want_count == total_t {
                        for (vi, &v) in blocks.iter().chain(std::iter::once(&cur)).enumerate() {
                            self.copy_f32(&e, &act_b, b.vec(v), &self.cd_snap_buf, (vi * want_count * E) as u32, (total_t * E) as u32);
                        }
                    } else {
                        for (vi, &v) in blocks.iter().chain(std::iter::once(&cur)).enumerate() {
                            let mut wi = 0usize;
                            for (si, s) in segs.iter().enumerate() {
                                if !s.want_logits { continue; }
                                let last = ((seg_t0[si] + s.len - 1) * E) as u32;
                                self.copy_f32(&e, &act_b, b.vec(v) + last, &self.cd_snap_buf, ((vi * want_count + wi) * E) as u32, E as u32);
                                wi += 1;
                            }
                        }
                    }
                    e.buf(&act_b, 0, 2);
                } else if cd_batched {
                    assert!(b.sk + (total_t * E) as u32 <= b.phase_base, "cd_batched fout2 overflowed b.sk..phase_base");
                    for (bi, s) in segs.iter().enumerate() {
                        self.cs_bak_tok(&e, s.seq, bi, 0);
                    }
                    let mut early_cur = cur;
                    let mut early_blocks = blocks.clone();
                    let mut early_va = VecAlloc { next: va.next, n: B_NVEC };
                    let early_pinned = [prelude, bank.0, bank.1];
                    {
                        let _cd_guard = self.enter_cd_tail();
                        for ip in LOOP_END..N_PHYS {
                            early_cur = self.layer_b_packed(&e, total_t, segs, &dec_segs, &pf_sparse_subs, &sum_pages, hist_stride_opt, meta_offs, &kivi_defer_tails, ip, ip, early_cur, &mut early_blocks, None, &mut early_va, &early_pinned);
                        }
                    }
                    let mut st_e: Vec<u32> = early_blocks.iter().map(|&v| b.vec(v)).collect();
                    st_e.push(b.vec(early_cur));
                    let j_e = self.mix_job_off(&st_e, self.output_res_query as i32, 1, &[b.sk], &[self.output_norm as i32], E as u32);
                    self.mix_t(&e, C_OMIX, &[j_e], total_t);
                    for (bi, s) in segs.iter().enumerate() {
                        self.cs_bak_tok(&e, s.seq, bi, 1);
                    }
                } else {
                    let nvec = blocks.len() + 1;
                    let mut sk_off = b.sk;
                    for (si, s) in segs.iter().enumerate() {
                        if !s.want_logits { continue; }
                        let last = ((seg_t0[si] + s.len - 1) * E) as u32;
                        let base = sk_off;
                        for &v in blocks.iter().chain(std::iter::once(&cur)) {
                            assert!(sk_off + E as u32 <= b.sv,
                                "packed --loop-cd snapshot overflowed b.sk ({} > {})", sk_off + E as u32, b.sv);
                            let a = RowCopyArgs { dst: sk_off, src: b.vec(v) + last, n: E as u32, pad: 0 };
                            self.go(&e, C_LOOPCD, "k_loopcd_row", &a, (E.div_ceil(1024), 1, 1), 1024);
                            sk_off += E as u32;
                        }
                        cd_snaps.push((si, nvec, base));
                    }
                }
            }
        }
        if lazy_cd_p1 {
            for (si, s) in segs.iter().enumerate() {
                if s.want_logits && s.len == 1 && !seg_skip_full(si) {
                    self.cs_bak(&e, s.seq, 0);
                }
            }
        }
        for ip in LOOP_END..N_PHYS {
            cur = self.layer_b_packed(&e, total_t, segs, &dec_segs, &pf_sparse_subs, &sum_pages, hist_stride_opt, meta_offs, &kivi_defer_tails, ip, ip, cur, &mut blocks, None, &mut va, &[]);
        }
        if tap_on {
            let mut st_all: Vec<u32> = blocks.iter().map(|&v| b.vec(v)).collect();
            st_all.push(b.vec(cur));
            let j_all = self.mix_job_off(&st_all, self.output_res_query as i32, 1, &[b.inp[0]], &[self.output_norm as i32], E as u32);
            self.mix_t(&e, C_OMIX, &[j_all], total_t);
            self.dspark_copy_tap(cb, &self.act.borrow(), b.inp[0], E as u32, total_t, 3);
        }

        // Wide speculative verify LM head + GPU argmax over ALL `total_t` tokens (`9..=160`):
        // runs chunked `k_gemm_qx` + `k_argmax_b1/b2` writing greedy argmaxes to `compact_tok[0..total_t]`,
        // keeping full logits resident in `self.act` (exposed via `wide_logits_view`) when `wide_need_logits`.
        if is_wide_verify {
            let align64 = |n: usize| n.div_ceil(64) * 64;
            let fout_all_off = b.phase_base;
            let mut st_all: Vec<u32> = blocks.iter().map(|&v| b.vec(v)).collect();
            st_all.push(b.vec(cur));
            let j_all = self.mix_job_off(&st_all, self.output_res_query as i32, 1, &[fout_all_off], &[self.output_norm as i32], E as u32);
            self.mix_t(&e, C_OMIX, &[j_all], total_t);
            let cd_mode = self.loop_cd_mode();
            if cd_batched && cd_mode == LoopCdMode::Legacy {
                let n = (total_t * E) as u32;
                let ba = BlendF32Args { dst_off: fout_all_off, src_off: b.sk, n, pad: 0, a: 1.0 + alpha, b: -alpha, pad2: [0.0; 2] };
                self.go(&e, C_LOOPCD, "k_blend_f32", &ba, ((n as usize).div_ceil(256), 1, 1), 256);
            }
            let fout_floats = align64(total_t * E);
            let topk_base_off = b.phase_base + fout_floats as u32;
            let topk_floats = if use_topk { align64(total_t * 256) } else { 0 };
            let logits_off = topk_base_off + topk_floats as u32;
            let vocab_pad = align64(self.ar.vocab_pad as usize);
            let row_stride = vocab_pad + 512;
            let amax_rel = vocab_pad as u32;
            let co = self.compact_tok_off() as u32;
            let nparts = 128u32;
            for c0 in (0..total_t).step_by(MAX_BATCH) {
                let cn = (total_t - c0).min(MAX_BATCH);
                let chunk_logits_off = logits_off + if wide_need_logits && !use_topk { (c0 * row_stride) as u32 } else { 0 };
                let mut lm_seg = Self::gseg(&self.output, fout_all_off + (c0 * E) as u32, chunk_logits_off);
                lm_seg.ldo = row_stride as u32;
                self.gemm(&e, C_LMHEAD, &[lm_seg], cn);
                if cd_batched && cd_mode != LoopCdMode::Legacy {
                    self.apply_vhead_softapc(
                        &e, cn, b.sk + (c0 * E) as u32, E as u32,
                        chunk_logits_off, row_stride as u32,
                        chunk_logits_off + amax_rel, row_stride as u32,
                        alpha,
                    );
                }
                self.apply_qualia_logits(&e, chunk_logits_off, row_stride as u32, cn);
                let mut am = ArgmaxBatchArgs {
                    logits_off: chunk_logits_off,
                    n: self.n_vocab as u32,
                    part_off: chunk_logits_off + amax_rel,
                    nparts,
                    tstride: row_stride as u32,
                    ntok: cn as u32,
                    compact_off: u32::MAX,
                    pad: 0,
                    out_idx: [0; 64],
                };
                for j in 0..cn {
                    am.out_idx[j] = co + (c0 + j) as u32;
                }
                self.go(&e, C_ARGMAX, "k_argmax_b1", &am, (nparts as usize, cn, 1), 1024);
                self.go(&e, C_ARGMAX, "k_argmax_b2", &am, (cn, 1, 1), 32);
                if let Some(ks) = wide_topk {
                    let mut tk = TopkLogitsBArgs {
                        logits_off: chunk_logits_off,
                        n: self.n_vocab as u32,
                        topk_off: topk_base_off + (c0 * 256) as u32,
                        tstride: row_stride as u32,
                        ntok: cn as u32,
                        pad0: 1, // compact 256-float/row output into topk_base_off
                        pad1: 0,
                        pad2: 0,
                        top_k: [1; 64],
                    };
                    for j in 0..cn {
                        tk.top_k[j] = ks[c0 + j].clamp(1, 128);
                    }
                    self.go(&e, C_ARGMAX, "k_topk_logits_b", &tk, (cn, 1, 1), 256);
                }
            }
            if use_topk {
                self.wide_topk_view.set(Some((topk_base_off as usize, total_t)));
            } else if wide_need_logits {
                self.wide_logits_view.set(Some((logits_off as usize, row_stride, total_t)));
            }
        } else if (want_count >= 2 && !strict_parity() && (!cd || cd_batched)) || (lazy_cd_p1 && want_count >= 1) {
            let mut want_tok_idxs: Vec<usize> = Vec::with_capacity(want_count);
            let mut want_items: Vec<(usize, usize)> = Vec::with_capacity(want_count);
            let mut want_samps: Vec<BatchSample> = Vec::with_capacity(want_count);
            for (si, s) in segs.iter().enumerate() {
                if !s.want_logits { continue; }
                want_tok_idxs.push(seg_t0[si] + s.len - 1);
                want_items.push((s.seq, s.p0 + s.len - 1));
                want_samps.push(s.sample);
            }
            let align64 = |n: usize| n.div_ceil(64) * 64;
            let fout_all_off = b.phase_base;
            let mut st_all: Vec<u32> = blocks.iter().map(|&v| b.vec(v)).collect();
            st_all.push(b.vec(cur));
            let j_all = self.mix_job_off(&st_all, self.output_res_query as i32, 1, &[fout_all_off], &[self.output_norm as i32], E as u32);
            self.mix_t(&e, C_OMIX, &[j_all], total_t);
            let contiguous_prefix = want_tok_idxs.iter().enumerate().all(|(wi, &ti)| ti == wi);
            let fout_src_off = if contiguous_prefix {
                fout_all_off
            } else {
                let compact_off = fout_all_off + align64(total_t * E) as u32;
                for (wi, &ti) in want_tok_idxs.iter().enumerate() {
                    let a = RowCopyArgs {
                        dst: compact_off + (wi * E) as u32,
                        src: fout_all_off + (ti * E) as u32,
                        n: E as u32,
                        pad: 0,
                    };
                    self.go(&e, C_OMIX, "k_loopcd_row", &a, (E.div_ceil(1024), 1, 1), 1024);
                }
                compact_off
            };
            let cd_mode = self.loop_cd_mode();
            if cd_batched && !lazy_cd_p1 && cd_mode == LoopCdMode::Legacy {
                // Linearity of lm_head: W @ ((1+alpha)*fout - alpha*fout2) == (1+alpha)*(W@fout) - alpha*(W@fout2).
                let n = (want_count * E) as u32;
                let ba = BlendF32Args { dst_off: fout_src_off, src_off: b.sk, n, pad: 0, a: 1.0 + alpha, b: -alpha, pad2: [0.0; 2] };
                self.go(&e, C_LOOPCD, "k_blend_f32", &ba, ((n as usize).div_ceil(256), 1, 1), 256);
            }
            let fout_floats = align64(total_t * E) + if want_count < total_t { align64(want_count * E) } else { 0 };
            let logits_off = b.phase_base + fout_floats as u32;
            let vocab_pad = align64(self.ar.vocab_pad as usize);
            let row_stride = vocab_pad + 512;
            let amax_rel = vocab_pad as u32;
            if lazy_cd_p1 {
                assert!(want_count <= MAX_BATCH, "lazy_cd_p1 want_count {want_count} > {MAX_BATCH}");
                if want_count == 1 {
                    self.mv(&e, C_LMHEAD, &[Self::seg(&self.output, fout_src_off, logits_off)]);
                } else {
                    let mut lm_seg = Self::gseg(&self.output, fout_src_off, logits_off);
                    lm_seg.ldo = row_stride as u32;
                    self.gemm(&e, C_LMHEAD, &[lm_seg], want_count);
                }
                let has_qlog = self.has_qualia_logits();
                let all_greedy = want_samps.iter().all(|s| s.is_greedy());
                let top_ks: Vec<u32> = want_samps.iter()
                    .map(|sp| if sp.is_greedy() { 64 } else { sp.top_k.clamp(1, 128).max(64) as u32 })
                    .collect();
                let out_idxs: Vec<u32> = want_items.iter()
                    .map(|&(seq, pos)| (self.tok_base(seq) + pos + 1) as u32)
                    .collect();
                let compact_opt = if write_compact { Some(self.compact_tok_off() as u32) } else { None };
                let greedy_cb1 = do_sample && all_greedy && !has_qlog;
                let need_full_topk = do_sample && !all_greedy && !has_qlog;
                self.vhead_check_batch(
                    &e, want_count, &top_ks,
                    logits_off, row_stride as u32,
                    logits_off + amax_rel, row_stride as u32,
                    need_full_topk,
                    greedy_cb1.then_some((out_idxs.as_slice(), compact_opt)),
                );
                if do_sample && !all_greedy && !has_qlog {
                    self.encode_batch_sample_lazy_p1(
                        &e, &want_items, &want_samps,
                        row_stride as u32, logits_off + amax_rel, compact_opt,
                    );
                }
                lazy_out = Some(LazyPackedP1 {
                    logits_off, row_stride, amax_rel, fout_src_off, snap_nvec: lazy_snap_nvec, want_tok_idxs,
                });
            } else {
            for c0 in (0..want_count).step_by(MAX_BATCH) {
                let cn = (want_count - c0).min(MAX_BATCH);
                let mut lm_seg = Self::gseg(&self.output, fout_src_off + (c0 * E) as u32, logits_off);
                lm_seg.ldo = row_stride as u32;
                self.gemm(&e, C_LMHEAD, &[lm_seg], cn);
                if cd_batched && cd_mode != LoopCdMode::Legacy {
                    let e0 = b.sk + (c0 * E) as u32;
                    self.apply_vhead_softapc(
                        &e, cn, e0, E as u32,
                        logits_off, row_stride as u32,
                        logits_off + amax_rel, row_stride as u32,
                        alpha,
                    );
                }
                self.apply_qualia_logits(&e, logits_off, row_stride as u32, cn);
                if capture_multi_logits {
                    let bd = self.batched.borrow();
                    let d = bd.as_ref().unwrap();
                    e.buf(&d.buf, 0, 3);
                    for j in 0..cn {
                        let wi = c0 + j;
                        let a = DevCopyArgs {
                            src: logits_off + (j * row_stride) as u32,
                            dst: d.logits_off + (wi * d.logits_stride) as u32,
                            n: self.n_vocab as u32,
                            pad: 0,
                        };
                        self.go(&e, C_OMIX, "k_devcopy", &a, (self.n_vocab.div_ceil(1024), 1, 1), 1024);
                        let h = DevCopyArgs {
                            src: fout_src_off + (wi * E) as u32,
                            dst: (wi * d.stride + self.ar.fout as usize) as u32,
                            n: E as u32,
                            pad: 0,
                        };
                        self.go(&e, C_OMIX, "k_devcopy", &h, (E.div_ceil(1024), 1, 1), 1024);
                    }
                    e.buf(&self.kv_swa.borrow(), 0, 3);
                }
                if do_sample {
                    let compact_opt = if write_compact { Some((self.compact_tok_off() + c0) as u32) } else { None };
                    self.encode_batch_sample(
                        &e,
                        &want_items[c0..c0 + cn],
                        &want_samps[c0..c0 + cn],
                        row_stride as u32,
                        logits_off,
                        logits_off + amax_rel,
                        compact_opt,
                    );
                }
            }
            }
        } else if want_count > 0 {
            // Single want_logits segment (or --loop-cd contrast): preserves exact `ar.fout`/`ar.logits` path.
            let mut wi = 0usize;
            for (si, s) in segs.iter().enumerate() {
                if !s.want_logits { continue; }
                if cd {
                    if let Some(&(_, nvec, base)) = cd_snaps.iter().find(|x| x.0 == si) {
                        let mut va2 = VecAlloc { next: 1, n: N_VEC };
                        let mut dv = Vec::with_capacity(nvec);
                        for k in 0..nvec {
                            let d = va2.alloc(&dv);
                            dv.push(d);
                            let a = RowCopyArgs { dst: Arena::vec(d), src: base + (k * E) as u32, n: E as u32, pad: 0 };
                            self.go(&e, C_LOOPCD, "k_loopcd_row", &a, (E.div_ceil(1024), 1, 1), 1024);
                        }
                        let mut cx = Cx { e, cb: None };
                        self.prefill_contrast(&mut cx, s.seq, s.p0 + s.len - 1, &dv);
                        e = cx.e;
                        self.bind(&e);
                    }
                }
                let ar = self.ar;
                let last = ((seg_t0[si] + s.len - 1) * E) as u32;
                let mut st: Vec<u32> = blocks.iter().map(|&v| b.vec(v) + last).collect();
                st.push(b.vec(cur) + last);
                let j = self.mix_job_off(&st, self.output_res_query as i32, 1, &[ar.fout], &[self.output_norm as i32], 0);
                self.mix(&e, C_OMIX, &[j]);
                let cd_mode = self.loop_cd_mode();
                if cd && cd_mode == LoopCdMode::Legacy {
                    self.mv_loopcd(&e, ar.fout, ar.fout2, ar.logits, alpha);
                } else {
                    self.mv(&e, C_LMHEAD, &[Self::seg(&self.output, ar.fout, ar.logits)]);
                    if cd {
                        self.apply_vhead_softapc(&e, 1, ar.fout2, 0, ar.logits, 0, ar.amax, 0, alpha);
                    }
                }
                self.apply_qualia_logits(&e, ar.logits, 0, 1);
                if capture_multi_logits {
                    let bd = self.batched.borrow();
                    let d = bd.as_ref().unwrap();
                    e.buf(&d.buf, 0, 3);
                    let a = DevCopyArgs { src: ar.logits, dst: d.logits_off + (wi * d.logits_stride) as u32, n: self.n_vocab as u32, pad: 0 };
                    self.go(&e, C_OMIX, "k_devcopy", &a, (self.n_vocab.div_ceil(1024), 1, 1), 1024);
                    let h = DevCopyArgs { src: ar.fout, dst: (wi * d.stride + ar.fout as usize) as u32, n: E as u32, pad: 0 };
                    self.go(&e, C_OMIX, "k_devcopy", &h, (E.div_ceil(1024), 1, 1), 1024);
                    e.buf(&self.kv_swa.borrow(), 0, 3);
                }
                if do_sample {
                    let item = [(s.seq, s.p0 + s.len - 1)];
                    let samp = [s.sample];
                    let compact_opt = if write_compact { Some((self.compact_tok_off() + wi) as u32) } else { None };
                    self.encode_batch_sample(&e, &item, &samp, 0, ar.logits, ar.amax, compact_opt);
                }
                wi += 1;
            }
        }
        self.wstream_end();
        self.in_packed.set(prev_in_packed);
        e.end();
        lazy_out
    }

    /// Dispatch batched decode attention (`k_attn_paged[_kivi][_listed]_b`, `packed_mode = 1`)
    /// directly over `len == 1` decode tokens inside `BArena` (`self.act`), using `b.attn_part_off`
    /// for split-K partials and the pinned `packed_attn_tok_ring` for `group.len() > 8`.
    #[allow(clippy::too_many_arguments)]
    fn attn_packed_dec_group(
        &self, e: &Enc, group: &[AttnTok], listed: bool, base: AttnArgs, part_stride: usize,
        n_pages: u32, slot_i: u32, pt_wrap: u32, pt_base: u32, pt_stride: u32, swa: bool,
    ) {
        let Some(maxsplit) = group.iter().map(|t| (t.nsplit - t.sp0) as usize).max() else { return };
        let use_kivi = self.slot_kivi(swa);
        let (hot_desc_lo, hot_desc_hi) = if !swa && listed { self.hot_cache_desc_ptr() } else { (0, 0) };
        let (tok_ptr_lo, tok_ptr_hi) = if group.len() > 8 {
            let mut rref = self.packed_attn_tok_ring.borrow_mut();
            let ring = rref.get_or_insert_with(|| self.gpu.buffer_host(16384 * std::mem::size_of::<AttnTok>()));
            let ring_cap = ring.length() / std::mem::size_of::<AttnTok>();
            assert!(group.len() <= ring_cap, "attn_packed_dec_group len {} > ring cap {ring_cap}", group.len());
            let mut cur = self.packed_attn_tok_cur.get();
            if cur + group.len() > ring_cap { cur = 0; }
            self.packed_attn_tok_cur.set(cur + group.len());
            let byte_off = cur * std::mem::size_of::<AttnTok>();
            ring.write_range(byte_off, group);
            let p = (ring.dev_ptr() as u64) + (byte_off as u64);
            (p as u32, (p >> 32) as u32)
        } else {
            (0, 0)
        };
        let (stein_base_lo, stein_base_hi, stein_list_stride) = if !swa && listed { self.stein_tok_base_ptr() } else { (0, 0, 0) };
        let mut ba = PagedAttnBArgs {
            pa: PagedAttnArgs { a: base, n_pages, slot: slot_i, pt_wrap, pad: 0, local_n: 0, local_idx: 0, local_row_bytes: 0, hot_desc_lo, hot_desc_hi, stein_lo: 0, stein_hi: 0 },
            ntok: group.len() as u32,
            tstride: part_stride as u32,
            cs_stride: CS_SEQ as u32,
            pt_base, pt_stride,
            tok: [AttnTok::default(); 8],
            tok_ptr_lo, tok_ptr_hi,
            stein_base_lo, stein_base_hi, stein_list_stride, stein_pad: 0,
        };
        if group.len() <= 8 {
            ba.tok[..group.len()].copy_from_slice(group);
        }
        if listed {
            assert!(group.iter().all(|t| t.nkeys as usize % crate::paged::KV_BLK == 0),
                "packed listed decode read must be a whole number of pages");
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

    #[allow(clippy::too_many_arguments)]
    /// INK_LOOP_KV `l02` packed prefill: save (dir 0) or restore (dir 1) the owner's chunk rows that a
    /// late reader's prep overwrites. The kernel maps the flat packed token index to (seq, pos) through
    /// the same META the packed prep reads; each entry holds one slot's K or V rows for every token.
    fn packed_loopkv_bak(&self, e: &Enc, dir: u32, t: usize, slots: &[usize], meta_offs: &PackedMetaOffs) {
        let (meta_slot, tok_seg_off, seg_seq_off, seg_t0_off, _, seg_p0_off, ..) = *meta_offs;
        let slot_stride = HD * self.kvb;
        let need = 2 * 24 * t * NKV * slot_stride;
        if need > self.packed_kv_bak_bytes.get() {
            *self.packed_kv_bak.borrow_mut() = Some(self.gpu.buffer(need));
            self.packed_kv_bak_bytes.set(need);
        }
        let pg = self.paged.borrow();
        let p = pg.as_ref().expect("packed prefill without a pool");
        let meta = self.packed_meta.borrow();
        let mb = meta[meta_slot].as_ref().expect("packed prefill without META");
        for kind in 0..2usize {
            let swa = kind == 0;
            // KIVI packed prefill routes reader passes through local arena scratch (b.sk/b.sv),
            // leaving the owner's sealed KIVI pages and tail_buf completely untouched!
            if self.slot_kivi(swa) { continue; }
            let row_bytes = (HD * self.kvb) as u32;
            let (class, table) = if swa { (&p.swa, &p.seqs[0].swa) } else { (&p.full, &p.seqs[0].full) };
            let (pt_base, pt_stride) = p.pt_stripe(kind);
            let mut a = PackedKvBakArgs {
                dir, n_pages: class.n_pages as u32, pt_wrap: table.wrap, pt_base, pt_stride,
                tok_seg_off: tok_seg_off as u32, seg_seq_off: seg_seq_off as u32,
                seg_t0_off: seg_t0_off as u32, seg_p0_off: seg_p0_off as u32,
                row_bytes, ..Default::default()
            };
            for &slot in slots {
                if self.slot_kind[slot].0 != swa { continue; }
                for _ in 0..2 {
                    let n = a.n_entries as usize;
                    a.slot[n] = self.slot_kind[slot].1 as u32;
                    a.dst[n] = ((kind * 24 + n) * t * NKV * slot_stride) as u32;
                    a.n_entries += 1;
                }
            }
            if a.n_entries == 0 { continue; }
            assert!(a.n_entries as usize <= 24);
            e.buf(&class.buf, 0, 3);
            e.buf(&self.packed_kv_bak.borrow().as_ref().unwrap(), 0, 6);
            e.buf(&p.tables[0], 0, 8);
            e.buf(mb, 0, 9);
            self.go(e, C_LOOPCD, "k_loopkv_bak_packed", &a, (t, NKV, a.n_entries as usize), 128);
            e.buf(&self.toks, 0, 6);   // slot 6 is the token table for the prefill's other kernels
            e.unbind(8); e.unbind(9);
        }
        drop(meta);
        e.buf(&self.kv_swa.borrow(), 0, 3);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn layer_b_packed(
        &self,
        e: &Enc,
        t: usize,
        packed_segs: &[PackedSeg],
        dec_segs: &[(usize, usize, usize, usize)],
        pf_sparse_subs: &[PfSparseSub],
        sum_pages: &[(usize, usize, usize)],
        hist_stride_opt: Option<usize>,
        meta_offs: PackedMetaOffs,
        kivi_defer_tails: &[(usize, usize, usize, bool)],
        slot: usize,
        ip: usize,
        cur: usize,
        blocks: &mut Vec<usize>,
        msg: Option<(usize, usize)>,
        va: &mut VecAlloc,
        pinned: &[usize],
    ) -> usize {
        let save_hist = if !self.in_cd_tail.get() { hist_stride_opt } else { None };
        let (meta_slot, tok_seg_off, seg_seq_off, seg_t0_off, seg_len_off, seg_p0_off, qtiles_off, qtile_klo_off, n_qtiles, qtiles8_off, qtile8_klo_off, n_qtiles8, any_swa_wrap, n_segs, set_offs, kivi_tail_offs, kivi_loc_offs, kivi_seal_desc, fold_offs) = meta_offs;
        let l = &self.layers[ip];
        let b = self.ba.get();
        let vo = |i: usize| b.vec(i);
        let ctl = msg.map(|_| &self.loops[ip - LOOP_START]);
        let cs_slot = (slot * NCH * 3) as u32;
        let tt = t as u32;
        let es = E as u32;

        // ---- attention inputs (token-local across all T packed tokens)
        let norms: [i32; 3] = if l.swa { [l.attn_norm; 3] } else { [l.q_inp_norm, l.k_inp_norm, l.v_inp_norm] };
        let mut st: Vec<u32> = blocks.iter().map(|&v| vo(v)).collect();
        st.push(vo(cur));
        let nq = if l.attn_res_query >= 0 { l.n_attn_q } else { 1 };
        let xin: [u32; 3];
        if let Some(lw) = ctl {
            let (b0, b1) = msg.unwrap();
            let mut ja = self.mix_job_off(&st, l.attn_res_query, nq, &b.inp[..nq as usize], &[], es);
            let mut jm = self.mix_job_off(&[vo(b0), vo(b1)], lw.msg_query as i32, 4, &b.msg, &[], es);
            if l.swa { ja.ncopy[0] = [b.cat_u[0] as i32, b.cat_u[1] as i32, b.cat_u[2] as i32]; }
            else { for j in 0..3 { ja.ncopy[j][0] = b.cat_u[j] as i32; } }
            for j in 0..4 { jm.ncopy[j][0] = b.cat_m[j] as i32; }
            self.mix_t(e, C_MIXA, &[ja, jm], t);
            let jobs: Vec<(usize, u32, u32, u32, u32)> = (0..3).map(|j| (j, if l.swa { b.inp[0] } else { b.inp[j] }, b.msg[j], b.cin[j], norms[j] as u32)).collect();
            self.ctrl_b(e, ip, slot, lw, &jobs, t, &[]);
            xin = b.cin;
        } else {
            let nn: Vec<i32> = if l.swa { vec![l.attn_norm] } else { norms.to_vec() };
            let ja = self.mix_job_off(&st, l.attn_res_query, nq, &b.inp[..nq as usize], &nn, es);
            self.mix_t(e, C_MIXA, &[ja], t);
            xin = if l.swa { [b.inp[0]; 3] } else { [b.inp[0], b.inp[1], b.inp[2]] };
        }
        if l.swa {
            self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::MixIn, xin[0], es, t, 0);
        } else {
            for j in 0..3 {
                self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::MixIn, xin[j], es, t, 0);
            }
        }

        // ---- QKV projections (one batched GEMM across all T packed tokens)
        let mut segs = vec![
            Self::gseg(&l.wq, xin[0], b.q), Self::gseg(&l.wgate, xin[0], b.gate),
            Self::gseg(&l.wrel, xin[0], b.rel), Self::gseg(&l.wsink, xin[0], b.sink),
            Self::gseg(&l.wk, xin[1], b.k), Self::gseg(&l.wv, xin[2], b.v),
        ];
        if let (Some(kp), Some(vp)) = (&l.kconvp, &l.vconvp) {
            segs.push(Self::gseg(kp, xin[1], b.kdyn));
            segs.push(Self::gseg(vp, xin[2], b.vdyn));
        }
        self.gemm(e, C_QKV, &segs, t);
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::AttnGatePre, b.gate, (NH * HD) as u32, t, 0);

        // Wide speculative verify: capture raw K & V conv inputs for exact 48-slot CS rollback.
        if let Some(hs) = save_hist {
            let sp = self.spec.borrow();
            e.buf(&sp.as_ref().unwrap().hist, 0, 8);
            let kv_ch = (NKV * HD) as u32;
            let hk = VerifyHistSlabArgs {
                hist_slot: slot as u32, hist_stride: hs as u32, total_t: tt,
                src_off: b.k, ch_off: 0, n_ch: kv_ch, pad0: 0, pad1: 0,
            };
            self.go(e, C_KVPREP, "k_verify_hist_save_slab", &hk, ((NKV * HD).div_ceil(256), t, 1), 256);
            let hv = VerifyHistSlabArgs {
                hist_slot: slot as u32, hist_stride: hs as u32, total_t: tt,
                src_off: b.v, ch_off: kv_ch, n_ch: kv_ch, pad0: 0, pad1: 0,
            };
            self.go(e, C_KVPREP, "k_verify_hist_save_slab", &hv, ((NKV * HD).div_ceil(256), t, 1), 256);
            e.unbind(8);
        }

        // ---- Packed K/V prep + K/V state update + packed paged attention
        let kind = if l.swa { 0 } else { 1 };
        let (n_pages, slot_i) = self.paged_geometry(l.swa, slot);
        let (pt_wrap, pt_base, pt_stride, n_slots) = {
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("packed prefill without a pool");
            let (pb, ps) = p.pt_stripe(kind);
            let w = if l.swa { p.seqs[0].swa.wrap } else { p.seqs[0].full.wrap };
            let ns = if l.swa { p.swa.n_slots as u32 } else { p.full.n_slots as u32 };
            e.buf(if l.swa { &p.swa.buf } else { &p.full.buf }, 0, 3);
            e.buf(&p.tables[0], 0, 8);
            (w, pb, ps, ns)
        };
        {
            let pm = self.packed_meta.borrow();
            e.buf(pm[meta_slot].as_ref().unwrap(), 0, 9);
        }
        let use_kivi = self.slot_kivi(l.swa);
        let reader = !self.kv_writes[slot];
        // Pack K+V reader rows inside `b.sv` when they fit so `cd_snaps` stored in `b.sk`
        // (for `--loop-cd` + `INK_LOOP_KV=l02` packed prefill) are never overwritten.
        let sv_cap_tok = EXT + b.cap + 2 * KGUARD;
        let (lk, lv) = if 2 * t <= sv_cap_tok * self.kvb {
            let k0 = b.sv * (4 / self.kvb) as u32;
            (k0, k0 + (NKV * t * HD / self.kvb) as u32)
        } else {
            (b.sk * (4 / self.kvb) as u32, b.sv * (4 / self.kvb) as u32)
        };
        let ka = KvPrepArgs {
            t: tt, p0: 0, ring: 0, cap: 0, k_base: if use_kivi && reader { lk } else { 0 }, v_base: if use_kivi && reader { lv } else { 0 },
            cs_off: cs_slot, q_off: b.q, k_off: b.k, v_off: b.v, r_off: b.rel,
            kdyn_off: if l.swa { -1 } else { b.kdyn as i32 }, vdyn_off: if l.swa { -1 } else { b.vdyn as i32 },
            qp_off: b.qp, rp_off: b.rp, qhalf: 0,
            kconv_w: l.k_conv, vconv_w: l.v_conv, qclip_w: l.q_clip, relclip_w: l.rel_clip,
            log_alpha: self.log_alpha, log_floor: self.log_floor, is_full: (!l.swa) as u32, kpos0: 0,
        };
        let pka = PackedKvPrepArgs {
            a: ka, n_pages, slot: slot_i, pt_wrap, cs_stride: CS_SEQ as u32,
            pt_base, pt_stride, tok_seg_off, seg_seq_off, seg_t0_off, seg_p0_off,
            pad0: (if use_kivi && reader { 1 } else { 0 }) | (if use_kivi && hist_stride_opt.is_some() { 2 } else { 0 }), pad1: 0,
        };
        if use_kivi {
            let kivi_bits = self.kivi_bits(l.swa);
            self.ensure_kivi_chunk_tmp(t);
            {
                let tmp = self.kivi_chunk_tmp.borrow();
                e.buf(tmp.as_ref().unwrap(), 0, 6);
            }
            let pk = PackedKiviPrepArgs { pa: pka, n_slots, total_t: tt, kivi_bits, seg_len_off };
            self.go(e, C_KVPREP, "k_packed_kvprep_kivi_b", &pk, (t, NKV, 1), 128);
            let (desc_off, n_desc) = kivi_seal_desc[kind];
            let in_cd = self.in_cd_tail.get();
            if !reader && !in_cd && n_desc > 0 {
                let sp = KiviSealPackedArgs {
                    n_desc: n_desc as u32, desc_off, total_t: tt, n_pages,
                    n_slots, slot: slot_i, kivi_bits, pad0: 0,
                };
                self.go(e, C_KVPREP, "k_kivi_seal_packed", &sp, (n_desc, NKV, 2), 128);
            }
            if !reader && !in_cd {
                for &(dseq, t0_tmp, n_rows, sf) in kivi_defer_tails {
                    if kind == 1 && sf { continue; }
                    let ta = KiviTmpToTailArgs {
                        t0_tmp: t0_tmp as u32, n_rows: n_rows as u32, total_t: tt,
                        n_pages, n_slots, slot: slot_i, seq: dseq as u32, kivi_bits,
                    };
                    self.go(e, C_KVPREP, "k_kivi_tmp_to_tail", &ta, (n_rows, NKV, 2), 128);
                }
            }
            e.buf(&self.toks, 0, 6);
        } else {
            self.go(e, C_KVPREP, "k_packed_kvprep_b", &pka, (t, NKV, 1), 128);
        }
        // The chunk's newly complete full pages get exact descriptors for this slot before this
        // segment's sparse selection reads them (see `summarize_prefill_slot`).
        if !l.swa && !sum_pages.is_empty() && !reader && !self.in_cd_tail.get() {
            let (pt_base, pt_stride) = {
                let pg = self.paged.borrow();
                let p = pg.as_ref().expect("packed prefill without a pool");
                p.pt_stripe(1)
            };
            for &(sseq, pg0, pg1) in sum_pages {
                let pt_off = ((pt_base + sseq as u32 * pt_stride) as usize) * 4;
                self.summarize_prefill_slot(e, sseq, slot_i as usize, pg0, pg1, pt_off);
            }
            let pg = self.paged.borrow();
            let p = pg.as_ref().expect("packed prefill without a pool");
            e.buf(&p.tables[0], 0, 8);
            {
                let pm = self.packed_meta.borrow();
                e.buf(pm[meta_slot].as_ref().unwrap(), 0, 9);
            }
        }

        // Attention reads PT (slot 8) and META (slot 9) before we unbind 9 for state_upd.
        let topk = self.pf_topk_now();
        // ProtoMem fold of the full-attention listed tiles: fused per row in the tile (`at_proto_fold`),
        // or off (`INK_SPARSE_PREFILL_FOLD=0`); prefill never writes a `SteinTok`.
        let fold = !l.swa && !pf_sparse_subs.is_empty() && self.sparse_prefill_fold();
        let swin = self.pf_swa_now().min(self.swa_win_probe[slot] as usize);
        let aa = AttnBArgs {
            t: tt, p0: 0, ring: 0, cap: 0, k_base: 0, v_base: 0,
            window: if l.swa { swin as u32 } else { 0 },
            qp_off: b.qp, rp_off: b.rp, sink_off: b.sink, gate_off: b.gate,
            out_off: b.attn_g, relbias_w: l.rel_bias, ghalf: 0, kpos0: 0, pad: 0,
            k2: if use_kivi && reader { lk } else { 0 }, v2: if use_kivi && reader { lv } else { 0 },
            cap2: if use_kivi && reader { tt } else { 0 }, p0_2: 0,
        };
        let use_qt16 = hist_stride_opt.is_none() && t > 16 && (l.swa || pf_sparse_subs.is_empty()) && (!l.swa || !any_swa_wrap);
        let qi = if use_qt16 { 0usize } else { 1usize };
        let (q_off, klo_off, nq_grid) = if use_qt16 {
            (qtiles_off, qtile_klo_off, n_qtiles)
        } else {
            (qtiles8_off, qtile8_klo_off, n_qtiles8)
        };
        // With `--sparse-topk`, run batched Quest page selection + VRAM hot-cache sync for ALL
        // full-attention prefill/verify/SWA-replay sub-blocks before launching `k_attn_b_*_packed`!
        let mut pf_hot_desc = (0u32, 0u32);
        if nq_grid > 0 && !l.swa && !pf_sparse_subs.is_empty() {
            let list_stride = self.list_stride();
            let mut pf_reqs: Vec<QuestSelectReq> = Vec::with_capacity(pf_sparse_subs.len());
            let mut pf_hot: Vec<HotReq> = Vec::with_capacity(pf_sparse_subs.len());
            for sub in pf_sparse_subs {
                let tau = 1.0 + self.log_alpha * (((sub.q_pos + 1) as f32 / self.log_floor).max(1.0)).ln();
                pf_reqs.push(QuestSelectReq {
                    seq: sub.seq,
                    list_slot: sub.list_slot,
                    total_pages: sub.total_pages,
                    cand_end: sub.cand_end,
                    q_off: b.q + (sub.q_tok_idx * NH * HD) as u32,
                    q_len: sub.q_len,
                    sink_off: u32::MAX,
                    tau,
                    parity: 0,
                    emit_pf: sub.emit_pf,
                });
            }
            let sel_res = self.sparse_select_batch_gpu(e, slot_i as usize, l.q_clip, &pf_reqs);
            for (sub, (sel_off, n_sel)) in pf_sparse_subs.iter().zip(sel_res) {
                pf_hot.push(HotReq {
                    seq: sub.seq,
                    sel_off,
                    n_sel,
                    sealed_lim: sub.done_pages,
                    pf_off: if sub.emit_pf { (self.pf_list_slot(sub.seq) * list_stride) as u32 } else { u32::MAX },
                    par: 0,
                });
            }
            {
                let pg = self.paged.borrow();
                let p = pg.as_ref().expect("packed prefill without a pool");
                e.buf(&p.full.buf, 0, 3);
                e.buf(&p.tables[0], 0, 8);
            }
            {
                let pm = self.packed_meta.borrow();
                e.buf(pm[meta_slot].as_ref().unwrap(), 0, 9);
            }
            e.unbind(10);
            e.unbind(11);
            if !pf_hot.is_empty() {
                self.hot_cache_sync_and_prefetch(slot_i as usize, &pf_hot);
                pf_hot_desc = self.hot_cache_desc_ptr();
            }
        }
        // the tile's page set (list offset and key count per tile) lives in META after the tile tables
        let set = if l.swa { 0 } else { 4 };
        let set = &set_offs[set + if use_qt16 { 0 } else { 2 }..set + if use_qt16 { 0 } else { 2 } + 2];
        let mut pf = if fold { self.proto_fold_ptrs().unwrap_or_default() } else { ProtoFoldArgs::default() };
        pf.seq_or_fold0 = fold_offs[if use_qt16 { 0 } else { 1 }];
        let pba = PackedBAttnArgs {
            a: aa, n_pages, slot: slot_i, pt_wrap, pad0: if l.swa { klo_off } else { 0 }, pt_base, pt_stride, qtiles_off: q_off,
            sel_off0: set[0], nkeys0: set[1], pad: [pf_hot_desc.0, pf_hot_desc.1, 0],
            pf,
        };
        if let Some(ps) = self.page_sets.as_ref() { e.buf(ps, 0, 7); }
        let atg = if use_qt16 { 256usize } else { 128usize };
        if nq_grid > 0 {
            if use_kivi {
                let pkba = PackedKiviBAttnArgs {
                    pa: pba, n_slots, kivi_bits: self.kivi_bits(l.swa),
                    tail_pos0_off: kivi_tail_offs[kind][qi], pad0: if reader { kivi_loc_offs[qi] } else { 0 },
                };
                let akname = if use_qt16 { "k_attn_b_kivi_packed16" } else { "k_attn_b_kivi_packed" };
                self.go(e, C_ATTN, akname, &pkba, (nq_grid, NKV, 1), atg);
            } else {
                let akname = if use_qt16 { "k_attn_b_packed16" } else { "k_attn_b_packed" };
                self.go(e, C_ATTN, akname, &pba, (nq_grid, NKV, 1), atg);
            }
        }
        e.unbind(9);
        // slot 7 is bind()'s counter; the attention borrows it for the page set
        e.buf(&self.ctr, 0, 7);

        // Fast decode attention for all `len == 1` decode tokens (`dec_segs`): adaptive split-K,
        // batched Platonic E8 page selection (`k_e8_score_select_b`), and VRAM hot-page cache!
        if !dec_segs.is_empty() && !reader {
            let n_dec = dec_segs.len();
            let max_sp_cap = ((b.attn_part_floats as usize) / (n_dec * NH * (HD + 2))).clamp(1, BATCH_MAX_SPLIT);
            let no_adapt = strict_parity() || env_flag("INK_NO_ADAPTIVE_SPLIT");
            let kps_for = |nk: usize| -> usize {
                let sp = if no_adapt || n_dec < 8 {
                    SPLITS.min(max_sp_cap)
                } else {
                    (32 / n_dec).clamp(1, SPLITS.min(max_sp_cap))
                };
                KPS_CHUNK * nk.div_ceil(KPS_CHUNK * sp).max(nk.div_ceil(KPS_CHUNK * max_sp_cap))
            };
            let mut cont: Vec<AttnTok> = Vec::with_capacity(n_dec);
            let mut listed: Vec<AttnTok> = Vec::with_capacity(n_dec);
            let mut hot_reqs: Vec<HotReq> = Vec::new();
            let mut sparse_reqs: Vec<QuestSelectReq> = Vec::new();
            let mut sparse_meta: Vec<(usize, usize, usize)> = Vec::new();
            for &(si, t_idx, seq, pos) in dec_segs {
                let tau = if l.swa { 1.0 } else { 1.0 + self.log_alpha * (((pos + 1) as f32 / self.log_floor).max(1.0)).ln() };
                let swa_floor = if l.swa { packed_segs[si].swa_min_kpos.min(pos) } else { 0 };
                let first_pos = if l.swa { (pos + 1).saturating_sub(swin).max(swa_floor) } else { 0 };
                let nkeys = pos + 1 - first_pos;
                let kps = kps_for(nkeys);
                let mut tk = AttnTok {
                    pos: pos as u32,
                    nkeys: nkeys as u32,
                    first_pos: first_pos as u32,
                    kps: kps as u32,
                    nsplit: nkeys.div_ceil(kps) as u32,
                    sp0: 0,
                    tau,
                    par: (1u32 << 16) | (if self.in_cd_tail.get() || hist_stride_opt.is_some() { 1u32 << 17 } else { 0 }) | (((seq as u32) + 1) << 8),
                    sel_off: 0,
                    slice: t_idx as u32,
                };
                let total_pages = pos / crate::paged::KV_BLK + 1;
                let mapped = self.maps_range(seq, kind, first_pos / crate::paged::KV_BLK, pos / crate::paged::KV_BLK);
                if !l.swa && self.sparse_on() && self.sparse_can_select(seq, total_pages) {
                    let list_slot = self.page_set_slot(seq, 1, true);
                    sparse_reqs.push(QuestSelectReq {
                        seq,
                        list_slot,
                        total_pages,
                        cand_end: None,
                        q_off: b.q + (t_idx * NH * HD) as u32,
                        q_len: 1,
                        sink_off: b.sink + (t_idx * NH) as u32,
                        tau,
                        parity: pos & 1,
                        emit_pf: true,
                    });
                    sparse_meta.push((listed.len(), seq, pos));
                    listed.push(tk);
                } else if mapped {
                    if use_kivi {
                        let nkeys_span = (pos + 1) - (first_pos & !(crate::paged::KV_BLK - 1));
                        let kps_k = kps_for(nkeys_span);
                        tk.nkeys = nkeys_span as u32;
                        tk.kps = kps_k as u32;
                        tk.nsplit = nkeys_span.div_ceil(kps_k) as u32;
                    }
                    cont.push(tk);
                } else {
                    let slot_ps = self.page_set_slot(seq, kind, true);
                    let set = self.page_set_list(seq, kind, first_pos / crate::paged::KV_BLK, pos / crate::paged::KV_BLK, slot_ps);
                    if let Some((sel_off, n_set)) = set {
                        let pps = kps.div_ceil(crate::paged::KV_BLK).max(1);
                        let pps = pps.max((n_set as usize).div_ceil(max_sp_cap));
                        tk.nkeys = (n_set as usize * crate::paged::KV_BLK) as u32;
                        tk.kps = (pps * crate::paged::KV_BLK) as u32;
                        tk.nsplit = (n_set as usize).div_ceil(pps) as u32;
                        tk.sel_off = sel_off;
                        listed.push(tk);
                    } else {
                        if use_kivi {
                            let nkeys_span = (pos + 1) - (first_pos & !(crate::paged::KV_BLK - 1));
                            let kps_k = kps_for(nkeys_span);
                            tk.nkeys = nkeys_span as u32;
                            tk.kps = kps_k as u32;
                            tk.nsplit = nkeys_span.div_ceil(kps_k) as u32;
                        }
                        cont.push(tk);
                    }
                }
            }
            if !sparse_reqs.is_empty() {
                let sel_res = self.sparse_select_batch_gpu(e, slot_i as usize, l.q_clip, &sparse_reqs);
                let list_stride = self.list_stride();
                let sparse_max_sp = if no_adapt || sparse_reqs.len() < 8 {
                    max_sp_cap
                } else {
                    (64 / sparse_reqs.len()).clamp(1, max_sp_cap)
                };
                for ((listed_idx, seq, pos), (sel_off, n_sel)) in sparse_meta.into_iter().zip(sel_res) {
                    hot_reqs.push(HotReq {
                        seq,
                        sel_off,
                        n_sel,
                        sealed_lim: pos / crate::paged::KV_BLK,
                        pf_off: (self.pf_list_slot(seq) * list_stride) as u32,
                        par: 0,
                    });
                    let (pps, nsp) = crate::sparse::sparse_split_pages(n_sel, sparse_max_sp);
                    let tk = &mut listed[listed_idx];
                    tk.first_pos = 0;
                    tk.nkeys = (n_sel * crate::paged::KV_BLK) as u32;
                    tk.kps = (pps * crate::paged::KV_BLK) as u32;
                    tk.nsplit = nsp as u32;
                    tk.sel_off = sel_off;
                }
            }
            {
                let pg = self.paged.borrow();
                let p = pg.as_ref().expect("packed decode attention without a pool");
                e.buf(if l.swa { &p.swa.buf } else { &p.full.buf }, 0, 3);
                e.buf(&p.tables[0], 0, 8);
                e.buf(&p.tables[1], 0, 9);
            }
            if !l.swa && !hot_reqs.is_empty() {
                self.hot_cache_sync_and_prefetch(slot_i as usize, &hot_reqs);
            }
            let base = AttnArgs {
                cs_off: cs_slot, kdyn_off: -1, vdyn_off: -1,
                q_off: b.q, k_off: b.k, v_off: b.v, r_off: b.rel, sink_off: b.sink, part_off: b.attn_part_off,
                kconv_w: l.k_conv, vconv_w: l.v_conv, qclip_w: l.q_clip, relclip_w: l.rel_clip, relbias_w: l.rel_bias,
                ctr: 0, gate_off: b.gate, out_off: b.attn_g, noown: 1, istr: HD as u32, ..Default::default()
            };
            if let Some(ms) = cont.iter().map(|t| (t.nsplit - t.sp0) as usize).max() {
                let pstride = NH * ms * (HD + 2);
                assert!(cont.len() * pstride <= b.attn_part_floats as usize, "packed cont part scratch overflow");
                self.attn_packed_dec_group(e, &cont, false, base, pstride, n_pages, slot_i, pt_wrap, pt_base, pt_stride, l.swa);
            }
            if let Some(ms) = listed.iter().map(|t| (t.nsplit - t.sp0) as usize).max() {
                let pstride = NH * ms * (HD + 2);
                assert!(listed.len() * pstride <= b.attn_part_floats as usize, "packed listed part scratch overflow");
                self.attn_packed_dec_group(e, &listed, true, base, pstride, n_pages, slot_i, pt_wrap, pt_base, pt_stride, l.swa);
            }
            e.unbind(8);
            e.unbind(9);
        }

        // Update K/V conv state per segment (META at slot 8).
        {
            let pm = self.packed_meta.borrow();
            e.buf(pm[meta_slot].as_ref().unwrap(), 0, 8);
        }
        let su_k = PackedStateArgs {
            a: StateArgs { x_off: b.k, ldx: (NKV * HD) as u32, cs_off: cs_slot, nch: (NKV * HD) as u32, t: 0, pad: [0; 3] },
            cs_stride: CS_SEQ as u32, seg_seq_off, seg_t0_off, seg_len_off,
        };
        self.go(e, C_KVPREP, "k_packed_state_upd", &su_k, (NKV * HD / 256, n_segs, 1), 256);
        let su_v = PackedStateArgs {
            a: StateArgs { x_off: b.v, ldx: (NKV * HD) as u32, cs_off: cs_slot + (NKV * HD * 3) as u32, nch: (NKV * HD) as u32, t: 0, pad: [0; 3] },
            cs_stride: CS_SEQ as u32, seg_seq_off, seg_t0_off, seg_len_off,
        };
        self.go(e, C_KVPREP, "k_packed_state_upd", &su_v, (NKV * HD / 256, n_segs, 1), 256);
        e.unbind(8);
        e.buf(&self.kv_swa.borrow(), 0, 3);

        // ---- output projection + packed post-conv (+ residual) + packed state update
        self.gemm(e, C_WO, &[Self::gseg(&l.wo, b.attn_g, b.wo_y)], t);
        if let Some(hs) = save_hist {
            let sp = self.spec.borrow();
            e.buf(&sp.as_ref().unwrap().hist, 0, 8);
            let hwo = VerifyHistSlabArgs {
                hist_slot: slot as u32, hist_stride: hs as u32, total_t: tt,
                src_off: b.wo_y, ch_off: (2 * NKV * HD) as u32, n_ch: es, pad0: 0, pad1: 0,
            };
            self.go(e, C_WOPOST, "k_verify_hist_save_slab", &hwo, (E.div_ceil(256), t, 1), 256);
            e.unbind(8);
        }
        let block_start = ip % BLOCK == 0;
        let mut live: Vec<usize> = blocks.clone(); live.push(cur); live.extend_from_slice(pinned);
        let mid = va.alloc(&live);
        {
            let pm = self.packed_meta.borrow();
            e.buf(pm[meta_slot].as_ref().unwrap(), 0, 8);
        }
        let pc_wo = PackedPostConvArgs {
            a: ConvBArgs {
                y_off: b.wo_y, ldy: es, res_off: vo(cur), out_off: vo(mid),
                cs_off: cs_slot + (2 * NKV * HD * 3) as u32, convw_off: l.attn_post_conv,
                has_res: (!block_start) as u32, pad: 0,
            },
            cs_stride: CS_SEQ as u32, tok_seg_off, seg_seq_off, seg_t0_off,
        };
        self.go(e, C_WOPOST, "k_packed_postconv_b", &pc_wo, (E / 256, t, 1), 256);
        let su_wo = PackedStateArgs {
            a: StateArgs { x_off: b.wo_y, ldx: es, cs_off: cs_slot + (2 * NKV * HD * 3) as u32, nch: es, t: 0, pad: [0; 3] },
            cs_stride: CS_SEQ as u32, seg_seq_off, seg_t0_off, seg_len_off,
        };
        self.go(e, C_WOPOST, "k_packed_state_upd", &su_wo, (E / 256, n_segs, 1), 256);
        e.unbind(8);
        self.eval_qualia_res_probe(e, ip, slot, false, vo(mid), es, t);
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::PostAttn, vo(mid), es, t, 0);
        self.apply_qualia_lowrank(e, ip, slot, crate::qualia::BiasTarget::PostAttn, xin[0], vo(mid), es, t);
        if block_start { blocks.push(cur); }

        // ---- FFN input + router + MoE experts (100% token-local across all T packed tokens)
        let mut st: Vec<u32> = blocks.iter().map(|&v| vo(v)).collect();
        st.push(vo(mid));
        let x = if let Some(lw) = ctl {
            let mut jf = self.mix_job_off(&st, l.ffn_res_query as i32, 1, &[b.fin], &[], es);
            jf.ncopy[0][0] = b.cat_u[3] as i32;
            self.mix_t(e, C_MIXF, &[jf], t);
            self.ctrl_b(e, ip, slot, lw, &[(3, b.fin, b.msg[3], b.finc, l.ffn_norm)], t, &[]);
            b.finc
        } else {
            let jf = self.mix_job_off(&st, l.ffn_res_query as i32, 1, &[b.fin], &[l.ffn_norm as i32], es);
            self.mix_t(e, C_MIXF, &[jf], t);
            b.fin
        };
        let rs = GSeg {
            w_lo: l.router, w_hi: 0, row_bytes: es * 2, wtype: T_F16, nrows: NEXP as u32, k: es,
            in_off: x, out_off: b.rlog, ldo: NEXP as u32, wsrc: 1, ..Default::default()
        };
        self.gemm(e, C_ROUTER, &[rs], t);
        self.eval_qualia_route_soft(e, ip, slot, b.rlog, NEXP as u32, t);
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::RouterLogit, b.rlog, NEXP as u32, t, 0);
        let ta = TopkBArgs { logits_off: b.rlog, bias_off: l.exp_bias, sel_off: b.sel, t: tt, wscale: self.wscale, topk: topk as u32, pad: [0; 2] };
        self.go(e, C_TOPK, "k_topk_b", &ta, (t, 1, 1), 32);
        let tile = 32usize;
        let q8_gu = matches!(l.gu.ty, T_IQ4_XS | T_IQ4_NL | T_Q8_0);
        let q8_dn = matches!(l.dn.ty, T_IQ4_XS | T_IQ4_NL | T_Q8_0);
        let sm_moe = !self.pf_legacy && !self.pf_f16 && !strict_parity() && !env_flag("INK_NO_SM_MOE");
        let sm_gu_ok = sm_moe && l.gu.ty == T_IQ4_XS && E % 256 == 0 && FF % 64 == 0;
        let sm_dn_ok = sm_moe && l.dn.ty == T_IQ4_NL && FF % 128 == 0;
        let mg = if self.pf_legacy { "k_moe_gemm" }
                 else if self.pf_f16 || !q8_gu { "k_moe_gemm_p" } else { gu_kernel(t) };
        let use_dn_q10 = !(self.pf_legacy || self.pf_f16) && q8_dn && mg == "k_moe_gemm_q10";
        if use_dn_q10 {
            let ra64 = RouteArgs { sel_off: b.sel, t: tt, perm_off: b.perm, inv_off: b.inv, tiles_off: b.tiles_gu, ntiles_off: b.ntiles_gu, tile: 64, topk: topk as u32 };
            self.go(e, C_ROUTER, "k_moe_route", &ra64, (1, 1, 1), 1024);
        } else {
            let ra = RouteArgs { sel_off: b.sel, t: tt, perm_off: b.perm, inv_off: b.inv, tiles_off: b.tiles, ntiles_off: b.ntiles, tile: tile as u32, topk: topk as u32 };
            self.go(e, C_ROUTER, "k_moe_route", &ra, (1, 1, 1), 1024);
            if mg == "k_moe_gemm_q10" {
                let ra64 = RouteArgs { tiles_off: b.tiles_gu, ntiles_off: b.ntiles_gu, tile: 64, ..ra };
                self.go(e, C_ROUTER, "k_moe_route", &ra64, (1, 1, 1), 1024);
            }
        }
        let max_tiles = (t * topk).div_ceil(tile) + NEXP;
        let (gtiles, gntiles) = if mg == "k_moe_gemm_q10" { (b.tiles_gu, b.ntiles_gu) } else { (b.tiles, b.ntiles) };
        let ws_acq = self.wstream_acquire(e, ip);
        let gu_addr = ws_acq.and_then(|(_, g, _)| g).unwrap_or(l.gu.off);
        let dn_addr = ws_acq.and_then(|(_, _, d)| d).unwrap_or(l.dn.off);
        let mut gu = MoeGemmArgs {
            w_lo: gu_addr as u32, w_hi: (gu_addr >> 32) as u32, expert_bytes: l.gu.expert_bytes as u32, row_bytes: l.gu.row_bytes,
            wtype: l.gu.ty, nrows: (2 * FF) as u32, k: es, x_off: x, gather: 1, perm_off: b.perm, tiles_off: gtiles, ntiles_off: gntiles,
            out_off: b.act, ldo: FF as u32, situ: 1, pad: 0, beta: self.situ_beta, lbeta: self.situ_lbeta, pad2: [0.0; 2],
        };
        let mg_dn = if self.pf_legacy { "k_moe_gemm" }
                    else if self.pf_f16 { "k_moe_gemm_p" } else if !q8_dn { "k_moe_down_p" }
                    else if use_dn_q10 { "k_moe_down_q10" } else { "k_moe_down_q" };
        let (gux, dnx, dtg) = if self.pf_legacy { (FF / 32, E / 64, 128) }
                              else if self.pf_f16 { (FF / 64, E / 128, 128) }
                              else if use_dn_q10 { (FF / 64, E / 128, 256) }
                              else { (FF / 64, E / 256, 256) };
        let stage_moe = !self.pf_legacy;
        let gu_xq = stage_moe && matches!(mg, "k_moe_gemm_q9" | "k_moe_gemm_q10")
            && self.stage_xq(e, C_GU, gu.x_off, t, E);
        let gu_xh = stage_moe && mg == "k_moe_gemm_p";
        let gu_kname = if sm_gu_ok && gu_xq && mg == "k_moe_gemm_q9" { "k_moe_gu_hyb" } else { mg };
        gu.pad = if gu_xh { self.stage_x(e, gu.x_off, es, tt, es, 0).unwrap_or(0) }
                 else if gu_xq { 1 } else { 0 };
        let (gx, gy, gtg) = if self.pf_legacy { (gux, max_tiles, 128) } else { gu_geom_t(mg, t, topk) };
        self.go(e, C_GU, gu_kname, &gu, (gx, gy, 1), gtg);
        if gu_xq || (gu_xh && gu.pad != 0) { self.rebind_base(e); }
        let (dtiles, dntiles, dny) = if use_dn_q10 { (b.tiles_gu, b.ntiles_gu, gu_tiles_t("k_moe_gemm_q10", t, topk)) }
                                     else { (b.tiles, b.ntiles, max_tiles) };
        let mut dn = MoeGemmArgs {
            w_lo: dn_addr as u32, w_hi: (dn_addr >> 32) as u32, expert_bytes: l.dn.expert_bytes as u32, row_bytes: l.dn.row_bytes,
            wtype: l.dn.ty, nrows: es, k: FF as u32, x_off: b.act, gather: 0, perm_off: b.perm, tiles_off: dtiles, ntiles_off: dntiles,
            out_off: b.yd, ldo: es, situ: 0, pad: 0, beta: 0.0, lbeta: 0.0, pad2: [0.0; 2],
        };
        let dn_xq = stage_moe && matches!(mg_dn, "k_moe_down_q" | "k_moe_down_q10")
            && self.stage_xq(e, C_DOWN, b.act, t * topk, FF);
        let stage_dn = stage_moe && matches!(mg_dn, "k_moe_gemm_p" | "k_moe_down_p");
        let dn_kname = if sm_dn_ok && dn_xq && mg_dn == "k_moe_down_q" { "k_moe_dn_hyb" } else { mg_dn };
        if stage_dn { dn.pad = self.stage_x(e, b.act, FF as u32, (t * topk) as u32, FF as u32, self.xh_dn_off()).unwrap_or(0); }
        else if dn_xq { dn.pad = 1; }
        self.go(e, C_DOWN, dn_kname, &dn, (dnx, dny, 1), dtg);
        if (stage_dn && dn.pad != 0) || dn_xq { self.rebind_base(e); }
        if let Some((slot_idx, _, _)) = ws_acq {
            self.wstream_release(e, ip, slot_idx, !self.in_cd_tail.get());
        }
        let ca = MoeCombArgs { yd_off: b.yd, inv_off: b.inv, sel_off: b.sel, out_off: b.ffn_y, topk: topk as u32 };
        self.go(e, C_DOWN, "k_moe_comb_b", &ca, (E / 256, t, 1), 256);
        if let Some(hs) = save_hist {
            let sp = self.spec.borrow();
            e.buf(&sp.as_ref().unwrap().hist, 0, 8);
            let hffn = VerifyHistSlabArgs {
                hist_slot: slot as u32, hist_stride: hs as u32, total_t: tt,
                src_off: b.ffn_y, ch_off: (2 * NKV * HD + E) as u32, n_ch: es, pad0: 0, pad1: 0,
            };
            self.go(e, C_FFNPOST, "k_verify_hist_save_slab", &hffn, (E.div_ceil(256), t, 1), 256);
            e.unbind(8);
        }

        // ---- FFN packed post-conv + residual + packed state update
        let mut live: Vec<usize> = blocks.clone(); live.push(mid); live.extend_from_slice(pinned);
        let out = va.alloc(&live);
        {
            let pm = self.packed_meta.borrow();
            e.buf(pm[meta_slot].as_ref().unwrap(), 0, 8);
        }
        let pc_ffn = PackedPostConvArgs {
            a: ConvBArgs {
                y_off: b.ffn_y, ldy: es, res_off: vo(mid), out_off: vo(out),
                cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32, convw_off: l.ffn_post_conv,
                has_res: 1, pad: 0,
            },
            cs_stride: CS_SEQ as u32, tok_seg_off, seg_seq_off, seg_t0_off,
        };
        self.go(e, C_FFNPOST, "k_packed_postconv_b", &pc_ffn, (E / 256, t, 1), 256);
        let su_ffn = PackedStateArgs {
            a: StateArgs { x_off: b.ffn_y, ldx: es, cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32, nch: es, t: 0, pad: [0; 3] },
            cs_stride: CS_SEQ as u32, seg_seq_off, seg_t0_off, seg_len_off,
        };
        self.go(e, C_FFNPOST, "k_packed_state_upd", &su_ffn, (E / 256, n_segs, 1), 256);
        e.unbind(8);
        self.eval_qualia_res_probe(e, ip, slot, true, vo(out), es, t);
        self.apply_qualia_bias(e, ip, slot, crate::qualia::BiasTarget::PostFfn, vo(out), es, t, 0);
        self.apply_qualia_lowrank(e, ip, slot, crate::qualia::BiasTarget::PostFfn, x, vo(out), es, t);
        out
    }
}
