//! Standalone AVX2 full-token CPU decoder for `inkling2_loop` + zero-copy GGUF weights +
//! exact bidirectional GPU↔CPU paged KV/CS state handoff (`CpuStreamState`).
//!
//! Designed for heterogeneous CPU+GPU prefill/decode asymmetry:
//! - Reads all ~14 GiB of GGUF weights directly zero-copy from `Engine::g` (`mmap`'d host memory);
//!   only `Engine::pb` (~75.6 MiB of norms, conv weights, fp16 router/controllers, rel_bias) is copied.
//! - Uses a persistent 6-core AVX2+FMA+F16C spin-barrier threadpool (`CpuPool`) reusing the exact
//!   `Q8_0` / `IQ4_XS` / `IQ4_NL` / `Q4_K` / `Q5_0` SIMD dot kernels from `src/cpu_moe.rs`, plus
//!   fused single-pass `--loop-cd` `lm_head` (`row_q8_0_q8_2`).
//! - Stores per-stream KV cache in the EXACT same raw GPU paged page-block layout (`fp16`, `--kv8`,
//!   or `--kivi64`/`--kivi72`) and 48-slot `CS` layout, so `Engine::demote_stream_to_cpu` and
//!   `Engine::promote_stream_to_gpu` copy raw page bytes with zero layout transcoding!

use std::arch::x86_64::*;
use std::collections::HashMap;
use std::os::unix::io::AsRawFd;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use crate::cpu_moe::{
    precompute_abs_i8, quantize_q8_0, quantize_q8k, row_f16_f32, row_iq4nl_q8, row_iq4nl_q8_4,
    row_iq4xs_f32_2, row_q4k_q8k, row_q5_0_q8, row_q8_0_q8, row_q8_0_q8_2x2, row_q8_0_q8_4,
    sigm, situ_8_avx2, tanh_f32_avx2, DnTy, GuTy,
};
use crate::engine::{
    slot_of, Engine, LoopKvPlan, LoopW, BLOCK, E, EXT, FF, HD, LOOP_END, LOOP_START, NCH, NEXP, NH,
    NKV, NREL, N_PASS, N_PHYS, N_SLOT, TOPK,
};
use crate::gguf::{T_Q4_K, T_Q8_0};
use crate::kvrec::{f16_to_f32, f32_to_f16_bits, f32_to_row, row_to_f32};
use crate::paged::KV_BLK;

const QK: usize = 256;
const QK8: usize = 32;
const QK_CLIP: f32 = 22.627416610717773;
const REL_CLIP: f32 = 8.0;
const INV_SQRT_HD: f32 = 0.08838834764831845;
const CONV_SCL_SWA: f32 = 0.4472135954999579;
const CONV_SCL_FULL: f32 = 1.0 / 3.0;

// ----------------------------------------------------------------------------- zero-copy host model

#[derive(Clone, Copy)]
struct HostMat {
    ptr: usize,
    rows: usize,
    k: usize,
    row_bytes: usize,
    ty: u32,
}

#[derive(Clone, Copy)]
struct CpuLayer {
    swa: bool,
    wq: HostMat,
    wgate: HostMat,
    wk: HostMat,
    wv: HostMat,
    wo: HostMat,
    wrel: HostMat,
    wsink: HostMat,
    kconvp: Option<HostMat>,
    vconvp: Option<HostMat>,
    attn_norm: i32,
    q_inp_norm: i32,
    k_inp_norm: i32,
    v_inp_norm: i32,
    attn_res_query: i32,
    n_attn_q: usize,
    ffn_res_query: u32,
    ffn_norm: u32,
    q_clip: u32,
    rel_clip: u32,
    rel_bias: u32,
    k_conv: u32,
    v_conv: u32,
    attn_post_conv: u32,
    ffn_post_conv: u32,
    router: u32,
    exp_bias: u32,
    gu_ptr: usize,
    gu_row: usize,
    gu_ty: GuTy,
    dn_ptr: usize,
    dn_row: usize,
    dn_ty: DnTy,
}

struct CpuQualiaBias {
    layer: usize,
    pass_mask: u8,
    target: crate::qualia::BiasTarget,
    flags: u8,
    gate_id: u16,
    scaled: Vec<f32>,
}

/// Immutable host-side model descriptor (`Send + Sync`, zero HIP handles).
/// Keeps `pb` (~75.6 MiB) on host and borrows raw pointers to `Engine::g`'s `mmap`'d GGUF weights
/// (or a private COW `mmap` when `.qualia` weight edits are active).
///
/// SAFETY: `CpuModel` must not outlive the `Engine` (specifically its `Gguf` mmap) from which it
/// was built. `PagedBatchEngine` and tests hold `&Engine` for the lifetime of `Arc<CpuModel>`.
pub struct CpuModel {
    pb: Vec<u8>,
    cow_map: Option<(usize, usize)>,
    qualia_biases: Vec<CpuQualiaBias>,
    qualia_gates: Vec<crate::qualia::Gate>,
    qualia_ctrlscales: Vec<crate::qualia::CtrlScale>,
    qualia_lowranks: Vec<crate::qualia::LowRank>,
    qualia_logits: Vec<crate::qualia::LogitBias>,
    tok_think_open: Option<u32>,
    tok_think_close: Vec<u32>,
    tok_embd: HostMat,
    tok_norm: u32,
    output: HostMat,
    output_norm: u32,
    output_res_query: u32,
    layers: Vec<CpuLayer>,
    loops: Vec<LoopW>,
    slot_kind: Vec<(bool, usize)>,
    kv_writes: Vec<bool>,
    pub loop_kv: LoopKvPlan,
    pub n_swa: usize,
    pub n_full: usize,
    pub n_vocab: usize,
    pub kv8: bool,
    pub full_fmt: crate::kivi::KvFmt,
    pub swa_fmt: crate::kivi::KvFmt,
    pub swa_win: usize,
    pub swa_page_bytes: usize,
    pub full_page_bytes: usize,
    pub eps: f32,
    pub log_alpha: f32,
    pub log_floor: f32,
    pub situ_beta: f32,
    pub situ_lbeta: f32,
    pub wscale: f32,
    pub softcap: f32,
}

unsafe impl Send for CpuModel {}
unsafe impl Sync for CpuModel {}

impl Drop for CpuModel {
    fn drop(&mut self) {
        if let Some((ptr, len)) = self.cow_map {
            unsafe { libc::munmap(ptr as *mut libc::c_void, len); }
        }
    }
}

impl CpuModel {
    /// Build a zero-copy host model view from a loaded `Engine`.
    /// Currently supports `Q8_0` dense projections + `IQ4_XS`/`Q4_K` gate_up + `IQ4_NL`/`Q8_0`/`Q5_0` down
    /// (covers the target `IQ4_XS` GGUF completely). Preserves loaded `.qualia` ternary edits (via a
    /// `MAP_PRIVATE` COW mmap) and static/thinking-gated `.qualia` residual biases.
    pub fn from_engine(eng: &Engine) -> Option<Self> {
        if !(is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c"))
        {
            return None;
        }
        let qf = eng.qualia_edits_for_cpu();
        let is_gguf_target = |t: crate::qualia::TernaryTarget| !matches!(
            t,
            crate::qualia::TernaryTarget::CtrlDown
                | crate::qualia::TernaryTarget::CtrlGain
                | crate::qualia::TernaryTarget::CtrlForget
                | crate::qualia::TernaryTarget::MsgQuery
        );
        let has_gguf_edits = qf.ternary.iter().any(|e| e.op != crate::qualia::TernaryOp::Keep && is_gguf_target(e.target))
            || qf.gains.iter().any(|g| g.scale_f16 != 0x3C00 && is_gguf_target(g.target));
        let (map_base, cow_map) = if has_gguf_edits {
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    eng.g.map_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE,
                    eng.g.file.as_raw_fd(),
                    0,
                )
            };
            if ptr == libc::MAP_FAILED {
                return None;
            }
            let base = ptr as *mut u8;
            let resolve_row = |layer: u8, target: crate::qualia::TernaryTarget, expert: u16, index: u16| -> Option<(usize, usize, u32)> {
                let l = &eng.layers[layer as usize];
                let (tname, qw, is_expert, row_idx) = match target {
                    crate::qualia::TernaryTarget::MoeUp => (format!("blk.{layer}.ffn_gate_up_exps.weight"), &l.gu, true, FF + index as usize),
                    crate::qualia::TernaryTarget::MoeGate => (format!("blk.{layer}.ffn_gate_up_exps.weight"), &l.gu, true, index as usize),
                    crate::qualia::TernaryTarget::MoeDown => (format!("blk.{layer}.ffn_down_exps.weight"), &l.dn, true, index as usize),
                    crate::qualia::TernaryTarget::AttnQ => (format!("blk.{layer}.attn_q.weight"), &l.wq, false, index as usize),
                    crate::qualia::TernaryTarget::AttnO => (format!("blk.{layer}.attn_output.weight"), &l.wo, false, index as usize),
                    crate::qualia::TernaryTarget::AttnGate => (format!("blk.{layer}.attn_gate.weight"), &l.wgate, false, index as usize),
                    crate::qualia::TernaryTarget::AttnK => (format!("blk.{layer}.attn_k.weight"), &l.wk, false, index as usize),
                    crate::qualia::TernaryTarget::AttnV => (format!("blk.{layer}.attn_v.weight"), &l.wv, false, index as usize),
                    crate::qualia::TernaryTarget::AttnSink => (format!("blk.{layer}.attn_sink_proj.weight"), &l.wsink, false, index as usize),
                    crate::qualia::TernaryTarget::AttnRel => (format!("blk.{layer}.attn_rel.weight"), &l.wrel, false, index as usize),
                    crate::qualia::TernaryTarget::KConvProj => (format!("blk.{layer}.attn_k_conv_proj.weight"), l.kconvp.as_ref()?, false, index as usize),
                    crate::qualia::TernaryTarget::VConvProj => (format!("blk.{layer}.attn_v_conv_proj.weight"), l.vconvp.as_ref()?, false, index as usize),
                    _ => return None,
                };
                let t = eng.g.tensor(&tname);
                let exp_off = if is_expert { (expert as usize) * (qw.expert_bytes as usize) } else { 0 };
                let rb = qw.row_bytes as usize;
                Some((t.file_off as usize + exp_off + row_idx * rb, rb, qw.ty))
            };
            for ed in &qf.ternary {
                if ed.op == crate::qualia::TernaryOp::Keep || !is_gguf_target(ed.target) { continue; }
                let Some((off, rb, ty)) = resolve_row(ed.layer, ed.target, ed.expert, ed.index) else {
                    unsafe { libc::munmap(ptr, eng.g.map_len); }
                    return None;
                };
                let row = unsafe { std::slice::from_raw_parts_mut(base.add(off), rb) };
                if crate::qualia::patch_quant_row(row, ty, ed.op).is_err() {
                    unsafe { libc::munmap(ptr, eng.g.map_len); }
                    return None;
                }
            }
            for g in &qf.gains {
                if g.scale_f16 == 0x3C00 || !is_gguf_target(g.target) { continue; }
                let Some((off, rb, ty)) = resolve_row(g.layer, g.target, g.expert, g.index) else {
                    unsafe { libc::munmap(ptr, eng.g.map_len); }
                    return None;
                };
                let row = unsafe { std::slice::from_raw_parts_mut(base.add(off), rb) };
                if crate::qualia::patch_quant_row_gain(row, ty, g.scale_f16).is_err() {
                    unsafe { libc::munmap(ptr, eng.g.map_len); }
                    return None;
                }
            }
            (base as *const u8, Some((base as usize, eng.g.map_len)))
        } else if eng.g.map.is_null() {
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    eng.g.map_len,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    eng.g.file.as_raw_fd(),
                    0,
                )
            };
            if ptr == libc::MAP_FAILED {
                return None;
            }
            (ptr as *const u8, Some((ptr as usize, eng.g.map_len)))
        } else {
            (eng.g.map as *const u8, None)
        };
        let tensor_ptr = |name: &str| -> usize {
            let t = eng.g.tensor(name);
            unsafe { map_base.add(t.file_off as usize) as usize }
        };
        let hm_embd = |name: &str, qw: &crate::engine::QW| -> Option<HostMat> {
            if qw.ty != T_Q8_0 && qw.ty != T_Q4_K {
                return None;
            }
            Some(HostMat {
                ptr: tensor_ptr(name),
                rows: qw.rows as usize,
                k: qw.k as usize,
                row_bytes: qw.row_bytes as usize,
                ty: qw.ty,
            })
        };
        // Dense attention / output matvecs use `run_q8_rows` (Q8_0 only).
        let hm = |name: &str, qw: &crate::engine::QW| -> Option<HostMat> {
            if qw.ty != T_Q8_0 {
                return None;
            }
            Some(HostMat {
                ptr: tensor_ptr(name),
                rows: qw.rows as usize,
                k: qw.k as usize,
                row_bytes: qw.row_bytes as usize,
                ty: qw.ty,
            })
        };
        let tok_embd = hm_embd("token_embd.weight", &eng.tok_embd)?;
        let output = hm("output.weight", &eng.output)?;
        let mut layers = Vec::with_capacity(N_PHYS);
        for (i, l) in eng.layers.iter().enumerate() {
            let n = |s: &str| format!("blk.{i}.{s}");
            let gu_ty = GuTy::from_gguf(l.gu.ty)?;
            let dn_ty = DnTy::from_gguf(l.dn.ty)?;
            let gu_ptr = tensor_ptr(&n("ffn_gate_up_exps.weight"));
            let dn_ptr = tensor_ptr(&n("ffn_down_exps.weight"));
            let kconvp = match &l.kconvp {
                Some(w) => Some(hm(&n("attn_k_conv_proj.weight"), w)?),
                None => None,
            };
            let vconvp = match &l.vconvp {
                Some(w) => Some(hm(&n("attn_v_conv_proj.weight"), w)?),
                None => None,
            };
            layers.push(CpuLayer {
                swa: l.swa,
                wq: hm(&n("attn_q.weight"), &l.wq)?,
                wgate: hm(&n("attn_gate.weight"), &l.wgate)?,
                wk: hm(&n("attn_k.weight"), &l.wk)?,
                wv: hm(&n("attn_v.weight"), &l.wv)?,
                wo: hm(&n("attn_output.weight"), &l.wo)?,
                wrel: hm(&n("attn_rel.weight"), &l.wrel)?,
                wsink: hm(&n("attn_sink_proj.weight"), &l.wsink)?,
                kconvp,
                vconvp,
                attn_norm: l.attn_norm,
                q_inp_norm: l.q_inp_norm,
                k_inp_norm: l.k_inp_norm,
                v_inp_norm: l.v_inp_norm,
                attn_res_query: l.attn_res_query,
                n_attn_q: l.n_attn_q as usize,
                ffn_res_query: l.ffn_res_query,
                ffn_norm: l.ffn_norm,
                q_clip: l.q_clip,
                rel_clip: l.rel_clip,
                rel_bias: l.rel_bias,
                k_conv: l.k_conv,
                v_conv: l.v_conv,
                attn_post_conv: l.attn_post_conv,
                ffn_post_conv: l.ffn_post_conv,
                router: l.router,
                exp_bias: l.exp_bias,
                gu_ptr,
                gu_row: l.gu.row_bytes as usize,
                gu_ty,
                dn_ptr,
                dn_row: l.dn.row_bytes as usize,
                dn_ty,
            });
        }
        let qualia_biases: Vec<CpuQualiaBias> = qf.biases.iter().filter_map(|be| {
            if be.scale == 0.0 { return None; }
            let scaled = if be.target == crate::qualia::BiasTarget::AttnGatePre && be.data.len() == 24 {
                let mut exp = Vec::with_capacity(3072);
                for &h in &be.data {
                    let sv = h * be.scale;
                    for _ in 0..128 { exp.push(sv); }
                }
                exp
            } else {
                be.data.iter().map(|&v| v * be.scale).collect()
            };
            Some(CpuQualiaBias {
                layer: be.layer as usize,
                pass_mask: be.pass_mask,
                target: be.target,
                flags: be.flags,
                gate_id: be.gate_id,
                scaled,
            })
        }).collect();
        let pb = eng.pb_bytes();
        let (n_swa, n_full) = eng.paged_slots();
        let swa_page_bytes = eng.kind_page_bytes(0);
        let full_page_bytes = eng.kind_page_bytes(1);
        Some(CpuModel {
            pb,
            cow_map,
            qualia_biases,
            qualia_gates: qf.gates,
            qualia_ctrlscales: qf.ctrlscales,
            qualia_lowranks: qf.lowranks,
            qualia_logits: qf.logits,
            tok_think_open: eng.tok_think_open,
            tok_think_close: eng.tok_think_close.clone(),
            tok_embd,
            tok_norm: eng.tok_norm,
            output,
            output_norm: eng.output_norm,
            output_res_query: eng.output_res_query,
            layers,
            loops: eng.loops.iter().map(|w| LoopW {
                msg_query: w.msg_query,
                down: w.down,
                gain: w.gain,
                forget: w.forget,
            }).collect(),
            slot_kind: eng.slot_kind.clone(),
            kv_writes: eng.kv_writes.clone(),
            loop_kv: eng.loop_kv,
            n_swa,
            n_full,
            n_vocab: eng.n_vocab,
            kv8: eng.kv8,
            full_fmt: eng.full_fmt,
            swa_fmt: eng.swa_fmt,
            swa_win: eng.swa_win,
            swa_page_bytes,
            full_page_bytes,
            eps: eng.eps,
            log_alpha: eng.log_alpha,
            log_floor: eng.log_floor,
            situ_beta: eng.situ_beta,
            situ_lbeta: eng.situ_lbeta,
            wscale: eng.wscale,
            softcap: eng.softcap,
        })
    }

    #[inline]
    fn advance_think_tok(&self, cur: bool, tok: u32) -> bool {
        if self.tok_think_open == Some(tok) {
            true
        } else if self.tok_think_close.contains(&tok) {
            false
        } else {
            cur
        }
    }

    #[inline]
    fn apply_qualia_bias(
        &self, ip: usize, slot: usize, target: crate::qualia::BiasTarget, ctrl_filter: Option<usize>,
        in_think: bool, in_cd_tail: bool, gate_vals: &[f32], out: &mut [f32],
    ) {
        if self.qualia_biases.is_empty() { return; }
        let pass = crate::qualia::slot_to_pass(slot);
        let bit = 1u8 << pass.min(7);
        for b in &self.qualia_biases {
            if b.layer != ip || b.target != target || (b.pass_mask != 0xFF && (b.pass_mask & bit) == 0) {
                continue;
            }
            if in_cd_tail && (b.flags & crate::qualia::BIAS_FLAG_NO_CD_TAIL) != 0 {
                continue;
            }
            if (b.flags & crate::qualia::BIAS_FLAG_THINK_ONLY) != 0 && !in_think {
                continue;
            }
            if let Some(c) = ctrl_filter {
                if ((b.flags >> crate::qualia::BIAS_CTRL_SHIFT) & 3) as usize != c {
                    continue;
                }
            }
            let s = if b.gate_id == crate::qualia::NO_GATE { 1.0 } else { gate_vals[b.gate_id as usize] };
            if s == 0.0 { continue; }
            for (dst, &v) in out.iter_mut().zip(&b.scaled) {
                *dst += s * v;
            }
        }
    }

    #[inline]
    fn eval_qualia_route_soft(&self, ip: usize, slot: usize, rlog: &[f32], gate_vals: &mut [f32]) {
        if self.qualia_gates.is_empty() { return; }
        let exec = crate::qualia::exec_of(ip, crate::qualia::slot_to_pass(slot));
        for (i, g) in self.qualia_gates.iter().enumerate() {
            if g.kind == crate::qualia::GateKind::RouteSoft && g.exec as usize == exec {
                if let crate::qualia::GateParams::RouteSoft(ref exps) = g.params {
                    let mut mx = 0.0f32;
                    for &(e, theta, gamma) in exps {
                        mx = mx.max(sigm(gamma * (rlog[e as usize] - theta)));
                    }
                    gate_vals[i] = mx;
                }
            }
        }
    }

    #[inline]
    fn eval_qualia_probe(&self, ip: usize, slot: usize, kind: crate::qualia::GateKind, flag_match: u16, mask: u16, x: &[f32], gate_vals: &mut [f32]) {
        if self.qualia_gates.is_empty() { return; }
        let exec = crate::qualia::exec_of(ip, crate::qualia::slot_to_pass(slot));
        for (i, g) in self.qualia_gates.iter().enumerate() {
            if g.kind == kind && g.exec as usize == exec && (g.flags & mask) == flag_match {
                if let crate::qualia::GateParams::Probe { ref w, theta, gamma } = g.params {
                    let dotv: f32 = w.iter().zip(x).map(|(&a, &b)| a * b).sum();
                    gate_vals[i] = sigm(gamma * (dotv - theta));
                }
            }
        }
    }

    #[inline]
    fn ctrl_scale_kappa(&self, ip: usize, slot: usize, ctrl: usize) -> f32 {
        if self.qualia_ctrlscales.is_empty() { return 1.0; }
        let bit = 1u8 << crate::qualia::slot_to_pass(slot).min(7);
        let mut k = 1.0f32;
        for c in &self.qualia_ctrlscales {
            if c.layer as usize == ip && c.ctrl as usize == ctrl && (c.pass_mask == 0xFF || (c.pass_mask & bit) != 0) {
                k *= c.kappa;
            }
        }
        k
    }

    #[inline]
    fn apply_qualia_lowrank(&self, ip: usize, slot: usize, target: crate::qualia::BiasTarget, gate_vals: &[f32], x: &[f32], out: &mut [f32]) {
        if self.qualia_lowranks.is_empty() { return; }
        let bit = 1u8 << crate::qualia::slot_to_pass(slot).min(7);
        for lr in &self.qualia_lowranks {
            if lr.layer as usize != ip || lr.target != target || (lr.pass_mask != 0xFF && (lr.pass_mask & bit) == 0) {
                continue;
            }
            let s = if lr.gate_id == crate::qualia::NO_GATE { 1.0 } else { gate_vals[lr.gate_id as usize] };
            if s == 0.0 { continue; }
            for k in 0..lr.r as usize {
                let ak = &lr.a[k * E..(k + 1) * E];
                let bk = &lr.b[k * E..(k + 1) * E];
                let d: f32 = ak.iter().zip(x).map(|(&a, &xv)| a * xv).sum::<f32>() * s;
                for (dst, &bv) in out.iter_mut().zip(bk) {
                    *dst += bv * d;
                }
            }
        }
    }

    #[inline]
    fn pb_f32(&self, off: u32, len: usize) -> &[f32] {
        let ptr = unsafe { self.pb.as_ptr().add(off as usize) as *const f32 };
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }

    #[inline]
    fn pb_u16(&self, off: u32, len: usize) -> &[u16] {
        let ptr = unsafe { self.pb.as_ptr().add(off as usize) as *const u16 };
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

// ----------------------------------------------------------------------------- portable GPU↔CPU stream state

/// Host-side representation of one decoding sequence's complete state (48-slot CS + live paged KV).
/// Each page stores raw GPU page-block bytes `[n_slots_of_kind][page_bytes]` so GPU↔CPU demotion
/// and promotion are direct raw copies with zero layout conversion!
#[derive(Clone)]
pub struct CpuStreamState {
    pub n_pos: usize,
    pub swa_min_kpos: usize,
    pub next_tok: u32,
    pub in_think: bool,
    pub loop_kv: LoopKvPlan,
    pub kv8: bool,
    pub full_fmt: crate::kivi::KvFmt,
    pub swa_fmt: crate::kivi::KvFmt,
    pub swa_win: usize,
    pub n_swa: usize,
    pub n_full: usize,
    pub swa_page_bytes: usize,
    pub full_page_bytes: usize,
    /// 48-slot 3-tap conv state `[N_SLOT * NCH * 3]` floats (`3.66 MiB`)
    pub cs: Vec<f32>,
    /// Live SWA pages: logical page index -> `[n_swa * swa_page_bytes]` raw bytes
    pub swa_pages: HashMap<usize, Vec<u8>>,
    /// Live full-attention pages: logical page index -> `[n_full * full_page_bytes]` raw bytes
    pub full_pages: HashMap<usize, Vec<u8>>,
    /// Active unsealed KIVI SWA tail (`n_swa * KIVI_TAIL_SLOT_BYTES`), empty if SWA is not KIVI.
    pub swa_tail: Vec<u8>,
    /// Active unsealed KIVI full tail (`n_full * KIVI_TAIL_SLOT_BYTES`), empty if full is not KIVI.
    pub full_tail: Vec<u8>,
}

impl CpuStreamState {
    pub fn empty(m: &CpuModel, next_tok: u32) -> Self {
        Self {
            n_pos: 0,
            swa_min_kpos: 0,
            next_tok,
            in_think: false,
            loop_kv: m.loop_kv,
            kv8: m.kv8,
            full_fmt: m.full_fmt,
            swa_fmt: m.swa_fmt,
            swa_win: m.swa_win,
            n_swa: m.n_swa,
            n_full: m.n_full,
            swa_page_bytes: m.swa_page_bytes,
            full_page_bytes: m.full_page_bytes,
            cs: vec![0.0; N_SLOT * NCH * 3],
            swa_pages: HashMap::new(),
            full_pages: HashMap::new(),
            swa_tail: if m.swa_fmt.is_kivi() { vec![0u8; m.n_swa * crate::kivi::KIVI_TAIL_SLOT_BYTES] } else { Vec::new() },
            full_tail: if m.full_fmt.is_kivi() { vec![0u8; m.n_full * crate::kivi::KIVI_TAIL_SLOT_BYTES] } else { Vec::new() },
        }
    }

    /// Ensure pages for `pos` exist and retire SWA pages older than `SWA_PAGES`.
    fn ensure_pos_pages(&mut self, pos: usize) {
        let page = pos / KV_BLK;
        let swa_sz = self.n_swa * self.swa_page_bytes;
        let full_sz = self.n_full * self.full_page_bytes;
        self.swa_pages.entry(page).or_insert_with(|| vec![0u8; swa_sz]);
        self.full_pages.entry(page).or_insert_with(|| vec![0u8; full_sz]);
        let swa_keep = crate::paged::swa_keep_pages(self.swa_win);
        if page >= swa_keep {
            self.swa_pages.remove(&(page - swa_keep));
        }
    }
}

// ----------------------------------------------------------------------------- persistent AVX2 threadpool

#[derive(Clone, Copy)]
struct MatOut {
    mat: HostMat,
    out: usize,
}

#[derive(Clone, Copy)]
enum TaskKind {
    MatVecQ8 {
        mat: HostMat,
        ad: usize,
        aq: usize,
        au: usize,
        out: usize,
    },
    /// Up to 6 Q8_0 matrices sharing the SAME quantized input (e.g. SWA wq/wgate/wk/wv/wrel/wsink)
    /// dispatched under ONE single threadpool barrier!
    MatVecQ8Multi {
        items: [MatOut; 6],
        count: usize,
        total_rows: usize,
        ad: usize,
        aq: usize,
        au: usize,
    },
    LmHeadLoopCd {
        mat: HostMat,
        n_vocab: usize,
        ad0: usize,
        aq0: usize,
        au0: usize,
        ad1: usize,
        aq1: usize,
        au1: usize,
        alpha: f32,
        out: usize,
    },
    MoeGu {
        gu: usize,
        gu_row: usize,
        gu_ty: GuTy,
        sel: [i32; TOPK],
        xf: usize,
        xd: usize,
        xq: usize,
        xb: usize,
        act: usize,
        actd: usize,
        actq: usize,
        actu: usize,
        beta: f32,
        lbeta: f32,
    },
    MoeDn {
        dn: usize,
        dn_row: usize,
        dn_ty: DnTy,
        sel: [i32; TOPK],
        w: [f32; TOPK],
        actd: usize,
        actq: usize,
        actu: usize,
        out: usize,
    },
    AttnGroups {
        ctx: usize, // *const AttnCtx
    },
    /// Parallel FP16 matrix-vector multiply (router `128 x E`, controller `64 x 2E`).
    F16MatVec {
        w: usize,
        x: usize,
        rows: usize,
        k: usize,
        out: usize,
    },
    /// Parallel loop controller up-projection + AVX2 `tanh` gate:
    /// `out[ch] = u[ch] - tanh(forget[ch].g) * u[ch] + tanh(gain[ch].g) * msg[ch]`.
    CtrlUp {
        gain: usize,
        forget: usize,
        g: usize,
        u: usize,
        msg: usize,
        out: usize,
    },
}

struct AttnCtx {
    model: *const CpuModel,
    state: *mut CpuStreamState,
    layer_idx: usize,
    slot: usize,
    pos: usize,
    tau: f32,
    write_kv: bool,
    q: *const f32,
    k: *const f32,
    v: *const f32,
    rel: *const f32,
    sink: *const f32,
    gate: *const f32,
    kdyn: *const f32,
    vdyn: *const f32,
    out: *mut f32,
}

struct CpuPool {
    workers: usize,
    gen: AtomicU64,
    done: AtomicUsize,
    sleeping: AtomicUsize,
    quit: AtomicBool,
    mx: Mutex<()>,
    cv: Condvar,
    task: std::cell::UnsafeCell<Option<TaskKind>>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

unsafe impl Send for CpuPool {}
unsafe impl Sync for CpuPool {}

impl CpuPool {
    fn new(nthreads: usize) -> Box<Self> {
        let workers = nthreads.saturating_sub(1);
        let mut p = Box::new(Self {
            workers,
            gen: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            sleeping: AtomicUsize::new(0),
            quit: AtomicBool::new(false),
            mx: Mutex::new(()),
            cv: Condvar::new(),
            task: std::cell::UnsafeCell::new(None),
            handles: Vec::with_capacity(workers),
        });
        for id in 1..=workers {
            let ptr: &'static CpuPool = unsafe { &*(p.as_ref() as *const CpuPool) };
            p.handles.push(std::thread::spawn(move || ptr.worker(id)));
        }
        p
    }

    fn worker(&self, id: usize) {
        let mut seen = 0u64;
        loop {
            let mut got = false;
            for _ in 0..8000 {
                if self.quit.load(Ordering::Relaxed) {
                    return;
                }
                let cur = self.gen.load(Ordering::Acquire);
                if cur != seen {
                    seen = cur;
                    got = true;
                    break;
                }
                std::hint::spin_loop();
            }
            if !got {
                self.sleeping.fetch_add(1, Ordering::AcqRel);
                let mut g = self.mx.lock().unwrap();
                loop {
                    if self.quit.load(Ordering::Relaxed) {
                        self.sleeping.fetch_sub(1, Ordering::AcqRel);
                        return;
                    }
                    let cur = self.gen.load(Ordering::Acquire);
                    if cur != seen {
                        seen = cur;
                        break;
                    }
                    g = self.cv.wait(g).unwrap();
                }
                drop(g);
                self.sleeping.fetch_sub(1, Ordering::AcqRel);
            }
            let task = unsafe { (*self.task.get()).unwrap() };
            unsafe { run_task(id, self.workers + 1, task) };
            self.done.fetch_add(1, Ordering::AcqRel);
        }
    }

    fn run(&self, task: TaskKind) {
        if self.workers == 0 {
            unsafe { run_task(0, 1, task) };
            return;
        }
        unsafe { *self.task.get() = Some(task) };
        self.done.store(0, Ordering::Relaxed);
        self.gen.fetch_add(1, Ordering::Release);
        if self.sleeping.load(Ordering::Acquire) > 0 {
            let _g = self.mx.lock().unwrap();
            self.cv.notify_all();
        }
        unsafe { run_task(0, self.workers + 1, task) };
        while self.done.load(Ordering::Acquire) < self.workers {
            std::hint::spin_loop();
        }
    }
}

impl Drop for CpuPool {
    fn drop(&mut self) {
        self.quit.store(true, Ordering::Relaxed);
        let _g = self.mx.lock().unwrap();
        self.cv.notify_all();
        drop(_g);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn run_q8_rows(mat: HostMat, r0: usize, r1: usize, adp: *const f32, aqp: *const i8, aup: *const u8, op: *mut f32) {
    let nb = mat.k / QK8;
    let w = mat.ptr as *const u8;
    let mut r = r0;
    while r + 4 <= r1 {
        let (y0, y1, y2, y3) = row_q8_0_q8_4(
            w.add(r * mat.row_bytes),
            w.add((r + 1) * mat.row_bytes),
            w.add((r + 2) * mat.row_bytes),
            w.add((r + 3) * mat.row_bytes),
            nb, adp, aqp, aup,
        );
        *op.add(r) = y0;
        *op.add(r + 1) = y1;
        *op.add(r + 2) = y2;
        *op.add(r + 3) = y3;
        r += 4;
    }
    while r < r1 {
        *op.add(r) = row_q8_0_q8(w.add(r * mat.row_bytes), nb, adp, aqp);
        r += 1;
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn run_task(id: usize, nt: usize, task: TaskKind) {
    match task {
        TaskKind::MatVecQ8 { mat, ad, aq, au, out } => {
            let per = mat.rows.div_ceil(nt);
            let r0 = (id * per).min(mat.rows);
            let r1 = ((id + 1) * per).min(mat.rows);
            run_q8_rows(mat, r0, r1, ad as *const f32, aq as *const i8, au as *const u8, out as *mut f32);
        }
        TaskKind::MatVecQ8Multi { items, count, total_rows, ad, aq, au } => {
            let per = total_rows.div_ceil(nt);
            let mut g0 = (id * per).min(total_rows);
            let g1 = ((id + 1) * per).min(total_rows);
            let (adp, aqp, aup) = (ad as *const f32, aq as *const i8, au as *const u8);
            let mut off = 0usize;
            for idx in 0..count {
                let it = items[idx];
                let end = off + it.mat.rows;
                if g0 < end && g1 > off {
                    let r0 = g0.saturating_sub(off);
                    let r1 = (g1 - off).min(it.mat.rows);
                    run_q8_rows(it.mat, r0, r1, adp, aqp, aup, it.out as *mut f32);
                    g0 = end.min(g1);
                }
                off = end;
                if g0 >= g1 {
                    break;
                }
            }
        }
        TaskKind::LmHeadLoopCd { mat, n_vocab, ad0, aq0, au0, ad1, aq1, au1, alpha, out } => {
            let per = n_vocab.div_ceil(nt);
            let r0 = (id * per).min(n_vocab);
            let r1 = ((id + 1) * per).min(n_vocab);
            let nb = mat.k / QK8;
            let w = mat.ptr as *const u8;
            let op = out as *mut f32;
            if alpha == 0.0 {
                run_q8_rows(mat, r0, r1, ad0 as *const f32, aq0 as *const i8, au0 as *const u8, op);
            } else {
                let s = 1.0 + alpha;
                let (ad0p, aq0p, au0p) = (ad0 as *const f32, aq0 as *const i8, au0 as *const u8);
                let (ad1p, aq1p, au1p) = (ad1 as *const f32, aq1 as *const i8, au1 as *const u8);
                let mut r = r0;
                while r + 2 <= r1 {
                    let ((a0, b0), (a1, b1)) = row_q8_0_q8_2x2(
                        w.add(r * mat.row_bytes),
                        w.add((r + 1) * mat.row_bytes),
                        nb, ad0p, aq0p, au0p, ad1p, aq1p, au1p,
                    );
                    *op.add(r) = a0 * s - b0 * alpha;
                    *op.add(r + 1) = a1 * s - b1 * alpha;
                    r += 2;
                }
                while r < r1 {
                    let y0 = row_q8_0_q8(w.add(r * mat.row_bytes), nb, ad0p, aq0p);
                    let y1 = row_q8_0_q8(w.add(r * mat.row_bytes), nb, ad1p, aq1p);
                    *op.add(r) = y0 * s - y1 * alpha;
                    r += 1;
                }
            }
        }
        TaskKind::MoeGu { gu, gu_row, gu_ty, sel, xf, xd, xq, xb, act, actd, actq, actu, beta, lbeta } => {
            let nblk = TOPK * (FF / QK8);
            let per = nblk.div_ceil(nt);
            let b0 = (id * per).min(nblk);
            let b1 = ((id + 1) * per).min(nblk);
            let gu_p = gu as *const u8;
            let gu_exp = gu_row * 2 * FF;
            let nb = gu_row / gu_ty.block_bytes();
            let (xfp, xdp, xqp, xbp) = (xf as *const f32, xd as *const f32, xq as *const i8, xb as *const i16);
            let actp = act as *mut f32;
            let mut g_tmp = [0.0f32; QK8];
            let mut u_tmp = [0.0f32; QK8];
            for b in b0..b1 {
                let k = b / (FF / QK8);
                let e = sel[k] as usize;
                let i0 = (b % (FF / QK8)) * QK8;
                let base = gu_p.add(e * gu_exp);
                match gu_ty {
                    GuTy::Q4K => {
                        for l in 0..QK8 { g_tmp[l] = row_q4k_q8k(base.add((i0 + l) * gu_row), nb, xdp, xqp, xbp); }
                        for l in 0..QK8 { u_tmp[l] = row_q4k_q8k(base.add((FF + i0 + l) * gu_row), nb, xdp, xqp, xbp); }
                    }
                    GuTy::Iq4Xs => {
                        for l in 0..QK8 {
                            let (g, u) = row_iq4xs_f32_2(
                                base.add((i0 + l) * gu_row),
                                base.add((FF + i0 + l) * gu_row),
                                nb, xfp,
                            );
                            g_tmp[l] = g;
                            u_tmp[l] = u;
                        }
                    }
                }
                let dst = actp.add(k * FF + i0);
                let mut l = 0usize;
                while l < QK8 {
                    let gv = _mm256_loadu_ps(g_tmp.as_ptr().add(l));
                    let uv = _mm256_loadu_ps(u_tmp.as_ptr().add(l));
                    _mm256_storeu_ps(dst.add(l), situ_8_avx2(gv, uv, beta, lbeta));
                    l += 8;
                }
                let qdst = (actq as *mut i8).add(k * FF + i0);
                quantize_q8_0(dst, 1, (actd as *mut f32).add(k * (FF / QK8) + b % (FF / QK8)), qdst);
                precompute_abs_i8(qdst, (actu as *mut u8).add(k * FF + i0), QK8);
            }
        }
        TaskKind::MoeDn { dn, dn_row, dn_ty, sel, w, actd, actq, actu, out } => {
            let per = E.div_ceil(nt);
            let r0 = (id * per).min(E);
            let r1 = ((id + 1) * per).min(E);
            let dn_p = dn as *const u8;
            let dn_exp = dn_row * E;
            let nb = dn_row / dn_ty.block_bytes();
            let (adp, aqp, aup) = (actd as *const f32, actq as *const i8, actu as *const u8);
            let op = out as *mut f32;
            const TILE: usize = 256;
            let mut tile_acc = [0.0f32; TILE];
            let mut t0 = r0;
            while t0 < r1 {
                let len = (r1 - t0).min(TILE);
                for v in &mut tile_acc[..len] { *v = 0.0; }
                for k in 0..TOPK {
                    let e = sel[k] as usize;
                    let wk = w[k];
                    let ebase = dn_p.add(e * dn_exp);
                    let ad = adp.add(k * (FF / QK8));
                    let aq = aqp.add(k * FF);
                    let au = aup.add(k * FF);
                    let mut i = 0usize;
                    match dn_ty {
                        DnTy::Iq4Nl => {
                            while i + 4 <= len {
                                let r = t0 + i;
                                let (d0, d1, d2, d3) = row_iq4nl_q8_4(
                                    ebase.add(r * dn_row), ebase.add((r + 1) * dn_row),
                                    ebase.add((r + 2) * dn_row), ebase.add((r + 3) * dn_row),
                                    nb, ad, aq, au,
                                );
                                tile_acc[i] += wk * d0;
                                tile_acc[i + 1] += wk * d1;
                                tile_acc[i + 2] += wk * d2;
                                tile_acc[i + 3] += wk * d3;
                                i += 4;
                            }
                            while i < len {
                                tile_acc[i] += wk * row_iq4nl_q8(ebase.add((t0 + i) * dn_row), nb, ad, aq);
                                i += 1;
                            }
                        }
                        DnTy::Q8_0 => {
                            while i + 4 <= len {
                                let r = t0 + i;
                                let (d0, d1, d2, d3) = row_q8_0_q8_4(
                                    ebase.add(r * dn_row), ebase.add((r + 1) * dn_row),
                                    ebase.add((r + 2) * dn_row), ebase.add((r + 3) * dn_row),
                                    nb, ad, aq, au,
                                );
                                tile_acc[i] += wk * d0;
                                tile_acc[i + 1] += wk * d1;
                                tile_acc[i + 2] += wk * d2;
                                tile_acc[i + 3] += wk * d3;
                                i += 4;
                            }
                            while i < len {
                                tile_acc[i] += wk * row_q8_0_q8(ebase.add((t0 + i) * dn_row), nb, ad, aq);
                                i += 1;
                            }
                        }
                        DnTy::Q5_0 => {
                            while i < len {
                                tile_acc[i] += wk * row_q5_0_q8(ebase.add((t0 + i) * dn_row), nb, ad, aq);
                                i += 1;
                            }
                        }
                    }
                }
                std::ptr::copy_nonoverlapping(tile_acc.as_ptr(), op.add(t0), len);
                t0 += len;
            }
        }
        TaskKind::AttnGroups { ctx } => {
            let c = &*(ctx as *const AttnCtx);
            let mut g = id;
            while g < NKV {
                attn_group_avx2(c, g);
                g += nt;
            }
        }
        TaskKind::F16MatVec { w, x, rows, k, out } => {
            let per = rows.div_ceil(nt);
            let r0 = (id * per).min(rows);
            let r1 = ((id + 1) * per).min(rows);
            let wp = w as *const u16;
            let xp = x as *const f32;
            let op = out as *mut f32;
            for r in r0..r1 {
                *op.add(r) = row_f16_f32(wp.add(r * k), xp, k);
            }
        }
        TaskKind::CtrlUp { gain, forget, g, u, msg, out } => {
            let per = (E / 8).div_ceil(nt) * 8;
            let r0 = (id * per).min(E);
            let r1 = ((id + 1) * per).min(E);
            let gp = gain as *const u16;
            let fp = forget as *const u16;
            let gv = g as *const f32;
            let up = u as *const f32;
            let mp = msg as *const f32;
            let op = out as *mut f32;
            let mut ch = r0;
            let mut dgs = [0.0f32; 8];
            let mut dfs = [0.0f32; 8];
            while ch + 8 <= r1 {
                for j in 0..8 {
                    dgs[j] = row_f16_f32(gp.add((ch + j) * 64), gv, 64);
                    dfs[j] = row_f16_f32(fp.add((ch + j) * 64), gv, 64);
                }
                let tg = tanh_f32_avx2(_mm256_loadu_ps(dgs.as_ptr()));
                let tf = tanh_f32_avx2(_mm256_loadu_ps(dfs.as_ptr()));
                let uv = _mm256_loadu_ps(up.add(ch));
                let mv = _mm256_loadu_ps(mp.add(ch));
                let y = _mm256_fmadd_ps(tg, mv, _mm256_fnmadd_ps(tf, uv, uv));
                _mm256_storeu_ps(op.add(ch), y);
                ch += 8;
            }
            while ch < r1 {
                let dg = row_f16_f32(gp.add(ch * 64), gv, 64);
                let df = row_f16_f32(fp.add(ch * 64), gv, 64);
                let uv = *up.add(ch);
                *op.add(ch) = uv - df.tanh() * uv + dg.tanh() * *mp.add(ch);
                ch += 1;
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f32_avx2(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc);
        i += 8;
    }
    let mut s = crate::cpu_moe::hsum_f32(acc);
    while i < n {
        s += *a.add(i) * *b.add(i);
        i += 1;
    }
    s
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn axpy_f32_avx2(dst: *mut f32, scale: f32, src: *const f32, n: usize) {
    let vs = _mm256_set1_ps(scale);
    let mut i = 0usize;
    while i + 8 <= n {
        let d = _mm256_loadu_ps(dst.add(i));
        let s = _mm256_loadu_ps(src.add(i));
        _mm256_storeu_ps(dst.add(i), _mm256_fmadd_ps(vs, s, d));
        i += 8;
    }
    while i < n {
        *dst.add(i) += scale * *src.add(i);
        i += 1;
    }
}

/// `dst[i] = dst[i] * scale + src[i]` (online softmax rescale + accumulate).
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn scale_add_f32_avx2(dst: *mut f32, scale: f32, src: *const f32, n: usize) {
    let vs = _mm256_set1_ps(scale);
    let mut i = 0usize;
    while i + 8 <= n {
        let d = _mm256_loadu_ps(dst.add(i));
        let s = _mm256_loadu_ps(src.add(i));
        _mm256_storeu_ps(dst.add(i), _mm256_fmadd_ps(d, vs, s));
        i += 8;
    }
    while i < n {
        *dst.add(i) = *dst.add(i) * scale + *src.add(i);
        i += 1;
    }
}

/// Exact per-KV-group decode attention (matches `k_attn_paged_d_impl` and `k_attn_paged_kivi_core`).
/// Each KV group `g` writes disjoint bytes inside `state.cs`, `state.*_pages`, and `out`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn attn_group_avx2(c: &AttnCtx, g: usize) {
    let m = &*c.model;
    let st = &mut *c.state;
    let l = &m.layers[c.layer_idx];
    let (is_swa, slot_i) = m.slot_kind[c.slot];
    let fmt = if is_swa { m.swa_fmt } else { m.full_fmt };
    let use_kivi = fmt.is_kivi();
    let pos = c.pos;
    let tau = c.tau;

    // 1. Prepare 3 query heads + 3 relative-position query vectors
    let qclip = m.pb_f32(l.q_clip, NH * HD);
    let rclip = m.pb_f32(l.rel_clip, NH * NREL);
    let mut qs = [[0.0f32; HD]; 3];
    let mut rs = [[0.0f32; NREL]; 3];
    for h in 0..3 {
        let hh = g * 3 + h;
        let mut ssq = 0.0f32;
        for d in 0..HD {
            let v = *c.q.add(hh * HD + d) * qclip[hh * HD + d];
            qs[h][d] = v;
            ssq += v * v;
        }
        let f = (QK_CLIP / (ssq.sqrt() + 1e-6)).clamp(0.0, 1.0) * tau * INV_SQRT_HD;
        for d in 0..HD {
            qs[h][d] *= f;
        }
        let mut ssr = 0.0f32;
        for d in 0..NREL {
            let v = *c.rel.add(hh * NREL + d) * rclip[hh * NREL + d];
            rs[h][d] = v;
            ssr += v * v;
        }
        let rf = (REL_CLIP / (ssr.sqrt() + 1e-6)).clamp(0.0, 1.0) * tau;
        for d in 0..NREL {
            rs[h][d] *= rf;
        }
    }

    // 2. 4-tap K/V short-conv (+ dynamic conv for full layers) + norm + write KV into host page
    let kw = m.pb_f32(l.k_conv, NKV * HD * 4);
    let vw = m.pb_f32(l.v_conv, NKV * HD * 4);
    let cs_base = c.slot * NCH * 3;
    let scl = if is_swa { CONV_SCL_SWA } else { CONV_SCL_FULL };
    let mut kx = [0.0f32; HD];
    let mut vx = [0.0f32; HD];
    let mut ssk = 0.0f32;
    let mut ssv = 0.0f32;
    let kdyn = if is_swa { None } else { Some(std::slice::from_raw_parts(c.kdyn.add(g * 4), 4)) };
    let vdyn = if is_swa { None } else { Some(std::slice::from_raw_parts(c.vdyn.add(g * 4), 4)) };
    let cs_ptr = st.cs.as_mut_ptr();
    for d in 0..HD {
        let ch = g * HD + d;
        // K conv
        let khp = cs_ptr.add(cs_base + ch * 3);
        let (h0, h1, h2) = (*khp, *khp.add(1), *khp.add(2));
        let xk = *c.k.add(ch);
        let mut ak = kw[ch * 4] * h0 + kw[ch * 4 + 1] * h1 + kw[ch * 4 + 2] * h2 + kw[ch * 4 + 3] * xk;
        if let Some(t) = kdyn {
            ak += t[0] * xk + t[1] * h2 + t[2] * h1 + t[3] * h0;
        }
        *khp = h1;
        *khp.add(1) = h2;
        *khp.add(2) = xk;
        let k_val = (xk + ak) * scl;
        kx[d] = k_val;
        ssk += k_val * k_val;

        // V conv
        let vhp = cs_ptr.add(cs_base + (NKV * HD + ch) * 3);
        let (vh0, vh1, vh2) = (*vhp, *vhp.add(1), *vhp.add(2));
        let xv = *c.v.add(ch);
        let mut av = vw[ch * 4] * vh0 + vw[ch * 4 + 1] * vh1 + vw[ch * 4 + 2] * vh2 + vw[ch * 4 + 3] * xv;
        if let Some(t) = vdyn {
            av += t[0] * xv + t[1] * vh2 + t[2] * vh1 + t[3] * vh0;
        }
        *vhp = vh1;
        *vhp.add(1) = vh2;
        *vhp.add(2) = xv;
        let v_val = (xv + av) * scl;
        vx[d] = v_val;
        ssv += v_val * v_val;
    }
    let kf = (QK_CLIP / (ssk.sqrt() + 1e-6)).clamp(0.0, 1.0);
    let vf = 1.0 / (ssv / HD as f32 + 1e-6).sqrt();
    let mut k_now = [0.0f32; HD];
    let mut v_now = [0.0f32; HD];
    for d in 0..HD {
        k_now[d] = kx[d] * kf;
        v_now[d] = vx[d] * vf;
    }

    // Encode current (k_now, v_now) into exact storage precision for the diagonal (`k_cur`, `v_cur`),
    // and persist into the GPU-layout page only when `c.write_kv` is true (`INK_LOOP_KV` readers
    // and `--loop-cd` contrast tails use their own local diagonal without clobbering the owner's row).
    let cur_page = pos / KV_BLK;
    let cur_off = pos % KV_BLK;
    let mut k_cur = [0.0f32; HD];
    let mut v_cur = [0.0f32; HD];
    if use_kivi {
        let mut kq = [0u8; HD];
        let mut vq = [0u8; HD];
        f32_to_row(&k_now, 1, &mut kq);
        f32_to_row(&v_now, 1, &mut vq);
        if c.write_kv {
            let tail = if is_swa { &mut st.swa_tail } else { &mut st.full_tail };
            let k_off = (slot_i * 2 * NKV + g) * crate::kivi::KIVI_TAIL_HEAD_BYTES + cur_off * HD;
            let v_off = (slot_i * 2 * NKV + NKV + g) * crate::kivi::KIVI_TAIL_HEAD_BYTES + cur_off * HD;
            tail[k_off..k_off + HD].copy_from_slice(&kq);
            tail[v_off..v_off + HD].copy_from_slice(&vq);
        }
        row_to_f32(&kq, 1, &mut k_cur);
        row_to_f32(&vq, 1, &mut v_cur);
    } else if m.kv8 {
        let mut kq = [0u8; HD];
        let mut vq = [0u8; HD];
        f32_to_row(&k_now, 1, &mut kq);
        f32_to_row(&v_now, 1, &mut vq);
        if c.write_kv {
            let (pbuf, pb) = if is_swa {
                (st.swa_pages.get_mut(&cur_page).expect("missing cpu swa page"), st.swa_page_bytes)
            } else {
                (st.full_pages.get_mut(&cur_page).expect("missing cpu full page"), st.full_page_bytes)
            };
            let k_off = slot_i * pb + (g * KV_BLK + cur_off) * HD;
            let v_off = slot_i * pb + ((NKV + g) * KV_BLK + cur_off) * HD;
            pbuf[k_off..k_off + HD].copy_from_slice(&kq);
            pbuf[v_off..v_off + HD].copy_from_slice(&vq);
        }
        row_to_f32(&kq, 1, &mut k_cur);
        row_to_f32(&vq, 1, &mut v_cur);
    } else {
        let mut kh = [0u16; HD];
        let mut vh = [0u16; HD];
        for d in 0..HD {
            kh[d] = f32_to_f16_bits(k_now[d]);
            vh[d] = f32_to_f16_bits(v_now[d]);
        }
        if c.write_kv {
            let (pbuf, pb) = if is_swa {
                (st.swa_pages.get_mut(&cur_page).expect("missing cpu swa page"), st.swa_page_bytes)
            } else {
                (st.full_pages.get_mut(&cur_page).expect("missing cpu full page"), st.full_page_bytes)
            };
            let k_off = slot_i * pb + (g * KV_BLK + cur_off) * HD * 2;
            let v_off = slot_i * pb + ((NKV + g) * KV_BLK + cur_off) * HD * 2;
            std::ptr::copy_nonoverlapping(kh.as_ptr() as *const u8, pbuf.as_mut_ptr().add(k_off), HD * 2);
            std::ptr::copy_nonoverlapping(vh.as_ptr() as *const u8, pbuf.as_mut_ptr().add(v_off), HD * 2);
        }
        let mut i = 0usize;
        while i + 8 <= HD {
            let hk = _mm_loadu_si128(kh.as_ptr().add(i) as *const __m128i);
            let hv = _mm_loadu_si128(vh.as_ptr().add(i) as *const __m128i);
            _mm256_storeu_ps(k_cur.as_mut_ptr().add(i), _mm256_cvtph_ps(hk));
            _mm256_storeu_ps(v_cur.as_mut_ptr().add(i), _mm256_cvtph_ps(hv));
            i += 8;
        }
    }

    // 3. Attention over [first_pos ..= pos]
    let first_pos = if is_swa {
        (pos + 1).saturating_sub(m.swa_win).max(st.swa_min_kpos.min(pos))
    } else {
        0
    };
    let relb = m.pb_f32(l.rel_bias, EXT * NREL);
    let sink = [*c.sink.add(g * 3), *c.sink.add(g * 3 + 1), *c.sink.add(g * 3 + 2)];

    let mut mx = [0.0f32; 3]; // virtual sink logit is 0.0!
    let mut denom = [1.0f32; 3]; // exp(0 - 0) = 1.0
    let mut acc = [[0.0f32; HD]; 3];

    let mut k_tmp = [0.0f32; HD];
    let mut v_tmp = [0.0f32; HD];

    let p0 = first_pos / KV_BLK;
    let p1 = pos / KV_BLK;
    let pages_map = if is_swa { &st.swa_pages } else { &st.full_pages };
    let pb = if is_swa { st.swa_page_bytes } else { st.full_page_bytes };
    let kvb = if m.kv8 { 1usize } else { 2usize };

    for page in p0..=p1 {
        let Some(pbuf) = pages_map.get(&page) else { continue };
        let off_start = if page == p0 { first_pos % KV_BLK } else { 0 };
        let off_end = if page == p1 { (pos % KV_BLK) + 1 } else { KV_BLK };

        for off in off_start..off_end {
            let p = page * KV_BLK + off;
            let (k_ptr, v_ptr): (*const f32, *const f32) = if p == pos {
                (k_cur.as_ptr(), v_cur.as_ptr())
            } else {
                // Decode historical K and V row from owner's page
                if use_kivi {
                    if page == cur_page {
                        let tail = if is_swa { &st.swa_tail } else { &st.full_tail };
                        let k_off = (slot_i * 2 * NKV + g) * crate::kivi::KIVI_TAIL_HEAD_BYTES + off * HD;
                        let v_off = (slot_i * 2 * NKV + NKV + g) * crate::kivi::KIVI_TAIL_HEAD_BYTES + off * HD;
                        row_to_f32(&tail[k_off..k_off + HD], 1, &mut k_tmp);
                        row_to_f32(&tail[v_off..v_off + HD], 1, &mut v_tmp);
                    } else {
                        let hb = fmt.head_bytes();
                        let k_4b = fmt.k_is_4b(is_swa);
                        let v_4b = fmt.v_is_4b(is_swa);
                        let k_len = if k_4b { crate::kivi::KIVI4_HALF_BYTES } else { crate::kivi::KIVI3_HALF_BYTES };
                        let v_len = if v_4b { crate::kivi::KIVI4_HALF_BYTES } else { crate::kivi::KIVI3_HALF_BYTES };
                        let base = slot_i * pb + g * hb;
                        let v_sub = crate::kivi::half_sub_off(1, k_4b);
                        crate::kivi::unpack_row(&pbuf[base..base + k_len], k_4b, off, &mut k_tmp);
                        crate::kivi::unpack_row(&pbuf[base + v_sub..base + v_sub + v_len], v_4b, off, &mut v_tmp);
                    }
                } else if m.kv8 {
                    let k_off = slot_i * pb + (g * KV_BLK + off) * HD;
                    let v_off = slot_i * pb + ((NKV + g) * KV_BLK + off) * HD;
                    row_to_f32(&pbuf[k_off..k_off + HD], 1, &mut k_tmp);
                    row_to_f32(&pbuf[v_off..v_off + HD], 1, &mut v_tmp);
                } else {
                    let k_off = slot_i * pb + (g * KV_BLK + off) * HD * kvb;
                    let v_off = slot_i * pb + ((NKV + g) * KV_BLK + off) * HD * kvb;
                    let kp = pbuf.as_ptr().add(k_off) as *const u16;
                    let vp = pbuf.as_ptr().add(v_off) as *const u16;
                    let mut i = 0usize;
                    while i + 8 <= HD {
                        let hk = _mm_loadu_si128(kp.add(i) as *const __m128i);
                        let hv = _mm_loadu_si128(vp.add(i) as *const __m128i);
                        _mm256_storeu_ps(k_tmp.as_mut_ptr().add(i), _mm256_cvtph_ps(hk));
                        _mm256_storeu_ps(v_tmp.as_mut_ptr().add(i), _mm256_cvtph_ps(hv));
                        i += 8;
                    }
                }
                (k_tmp.as_ptr(), v_tmp.as_ptr())
            };

            let dist = pos - p;
            let rb = if dist < EXT { Some(&relb[dist * NREL..dist * NREL + NREL]) } else { None };
            for h in 0..3 {
                let mut score = dot_f32_avx2(qs[h].as_ptr(), k_ptr, HD);
                if let Some(rrow) = rb {
                    for d in 0..NREL {
                        score += rs[h][d] * rrow[d];
                    }
                }
                score -= sink[h];
                if score > mx[h] {
                    let scale = (mx[h] - score).exp();
                    denom[h] = denom[h] * scale + 1.0;
                    scale_add_f32_avx2(acc[h].as_mut_ptr(), scale, v_ptr, HD);
                    mx[h] = score;
                } else {
                    let w = (score - mx[h]).exp();
                    denom[h] += w;
                    axpy_f32_avx2(acc[h].as_mut_ptr(), w, v_ptr, HD);
                }
            }
        }
    }

    // 4. Finalize O / L * sigm(gate)
    for h in 0..3 {
        let hh = g * 3 + h;
        let inv_l = 1.0 / denom[h];
        let mut o_h = [0.0f32; HD];
        for d in 0..HD {
            o_h[d] = acc[h][d] * inv_l;
        }
        let out_h = c.out.add(hh * HD);
        let gate_h = c.gate.add(hh * HD);
        for d in 0..HD {
            *out_h.add(d) = o_h[d] * sigm(*gate_h.add(d));
        }
    }
}

// ----------------------------------------------------------------------------- full-token CPU decoder

pub struct CpuDecoder {
    model: Arc<CpuModel>,
    pool: Box<CpuPool>,
    nthreads: usize,
    // Reusable scratch (zero heap allocations during `step`)
    q8_d: Vec<f32>,
    q8_q: Vec<i8>,
    q8_u: Vec<u8>,
    q8_d2: Vec<f32>,
    q8_q2: Vec<i8>,
    q8_u2: Vec<u8>,
    q8k_d: Vec<f32>,
    q8k_q: Vec<i8>,
    q8k_b: Vec<i16>,
    q_buf: Vec<f32>,
    gate_buf: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    rel_buf: Vec<f32>,
    sink_buf: Vec<f32>,
    kdyn_buf: Vec<f32>,
    vdyn_buf: Vec<f32>,
    attn_g: Vec<f32>,
    wo_out: Vec<f32>,
    moe_act: Vec<f32>,
    moe_actd: Vec<f32>,
    moe_actq: Vec<i8>,
    moe_actu: Vec<u8>,
    moe_out: Vec<f32>,
    logits: Vec<f32>,
    gate_vals: Vec<f32>,
    in_cd_tail: bool,
    // Zero-allocation per-layer / per-step working buffers
    mix_out: Vec<f32>,
    mix_ncopy: Vec<f32>,
    ms_out: Vec<f32>,
    ms_ncopy: Vec<f32>,
    xin_bufs: [Vec<f32>; 3],
    ctrl_msg_scaled: Vec<f32>,
    mid_buf: Vec<f32>,
    x_ffn_buf: Vec<f32>,
    fout_buf: Vec<f32>,
    fout_early_buf: Vec<f32>,
    cd_cs_bak: Vec<f32>,
}

impl CpuDecoder {
    pub fn new(model: Arc<CpuModel>, nthreads: usize) -> Self {
        let nt = nthreads.clamp(1, 32);
        let n_vocab = model.n_vocab;
        let n_gates = model.qualia_gates.len();
        Self {
            model,
            pool: CpuPool::new(nt),
            nthreads: nt,
            q8_d: vec![0.0; (NH * HD).max(E) / QK8],
            q8_q: vec![0; (NH * HD).max(E)],
            q8_u: vec![0; (NH * HD).max(E)],
            q8_d2: vec![0.0; E / QK8],
            q8_q2: vec![0; E],
            q8_u2: vec![0; E],
            q8k_d: vec![0.0; E / QK],
            q8k_q: vec![0; E],
            q8k_b: vec![0; E / 16],
            q_buf: vec![0.0; NH * HD],
            gate_buf: vec![0.0; NH * HD],
            k_buf: vec![0.0; NKV * HD],
            v_buf: vec![0.0; NKV * HD],
            rel_buf: vec![0.0; NH * NREL],
            sink_buf: vec![0.0; NH],
            kdyn_buf: vec![0.0; NKV * 4],
            vdyn_buf: vec![0.0; NKV * 4],
            attn_g: vec![0.0; NH * HD],
            wo_out: vec![0.0; E],
            moe_act: vec![0.0; TOPK * FF],
            moe_actd: vec![0.0; TOPK * FF / QK8],
            moe_actq: vec![0; TOPK * FF],
            moe_actu: vec![0; TOPK * FF],
            moe_out: vec![0.0; E],
            logits: vec![0.0; n_vocab],
            gate_vals: vec![0.0; n_gates],
            in_cd_tail: false,
            mix_out: vec![0.0; 4 * E],
            mix_ncopy: vec![0.0; 4 * E],
            ms_out: vec![0.0; 4 * E],
            ms_ncopy: vec![0.0; 4 * E],
            xin_bufs: [vec![0.0; E], vec![0.0; E], vec![0.0; E]],
            ctrl_msg_scaled: vec![0.0; E],
            mid_buf: vec![0.0; E],
            x_ffn_buf: vec![0.0; E],
            fout_buf: vec![0.0; E],
            fout_early_buf: vec![0.0; E],
            cd_cs_bak: vec![0.0; (N_PHYS - LOOP_END) * NCH * 3],
        }
    }

    pub fn nthreads(&self) -> usize { self.nthreads }

    fn matvec_q8(&mut self, mat: HostMat, x: &[f32], out: &mut [f32]) {
        let nb = mat.k / QK8;
        unsafe {
            quantize_q8_0(x.as_ptr(), nb, self.q8_d.as_mut_ptr(), self.q8_q.as_mut_ptr());
            precompute_abs_i8(self.q8_q.as_ptr(), self.q8_u.as_mut_ptr(), mat.k);
        }
        self.pool.run(TaskKind::MatVecQ8 {
            mat,
            ad: self.q8_d.as_ptr() as usize,
            aq: self.q8_q.as_ptr() as usize,
            au: self.q8_u.as_ptr() as usize,
            out: out.as_mut_ptr() as usize,
        });
    }

    fn matvec_q8_multi(&mut self, x: &[f32], mats: &[(HostMat, *mut f32)]) {
        debug_assert!(!mats.is_empty() && mats.len() <= 6);
        let k = mats[0].0.k;
        unsafe {
            quantize_q8_0(x.as_ptr(), k / QK8, self.q8_d.as_mut_ptr(), self.q8_q.as_mut_ptr());
            precompute_abs_i8(self.q8_q.as_ptr(), self.q8_u.as_mut_ptr(), k);
        }
        let mut items = [MatOut { mat: mats[0].0, out: 0 }; 6];
        let mut total_rows = 0usize;
        for (i, &(mat, out)) in mats.iter().enumerate() {
            items[i] = MatOut { mat, out: out as usize };
            total_rows += mat.rows;
        }
        self.pool.run(TaskKind::MatVecQ8Multi {
            items,
            count: mats.len(),
            total_rows,
            ad: self.q8_d.as_ptr() as usize,
            aq: self.q8_q.as_ptr() as usize,
            au: self.q8_u.as_ptr() as usize,
        });
    }

    fn embed_into(&self, tok: u32, v: &mut [f32]) {
        let m = &self.model;
        let row = unsafe {
            std::slice::from_raw_parts(
                (m.tok_embd.ptr as *const u8).add(tok as usize * m.tok_embd.row_bytes),
                m.tok_embd.row_bytes,
            )
        };
        let mut ss = 0.0f32;
        if m.tok_embd.ty == T_Q4_K {
            // Exact transcription of `k_embed_impl` Q4_K path (144 B per 256 values).
            for b in 0..E / QK {
                let blk = &row[b * 144..b * 144 + 144];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let sc = &blk[4..16];
                let qs = &blk[16..144];
                let scale_min = |sub: usize| -> (f32, f32) {
                    if sub < 4 {
                        ((sc[sub] & 63) as f32, (sc[sub + 4] & 63) as f32)
                    } else {
                        let s = ((sc[sub + 4] & 0xF) | ((sc[sub - 4] >> 6) << 4)) as f32;
                        let mn = ((sc[sub + 4] >> 4) | ((sc[sub] >> 6) << 4)) as f32;
                        (s, mn)
                    }
                };
                for pair in 0..4usize {
                    let (s0, m0) = scale_min(pair * 2);
                    let (s1, m1) = scale_min(pair * 2 + 1);
                    let d0 = d * s0;
                    let dm0 = dmin * m0;
                    let d1 = d * s1;
                    let dm1 = dmin * m1;
                    let base = b * QK + pair * 64;
                    for l in 0..32usize {
                        let q = qs[pair * 32 + l];
                        let x0 = d0 * (q & 0xF) as f32 - dm0;
                        let x1 = d1 * (q >> 4) as f32 - dm1;
                        v[base + l] = x0;
                        v[base + 32 + l] = x1;
                        ss += x0 * x0 + x1 * x1;
                    }
                }
            }
        } else {
            for b in 0..E / QK8 {
                let blk = &row[b * 34..b * 34 + 34];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for j in 0..QK8 {
                    let x = d * (blk[2 + j] as i8 as f32);
                    v[b * QK8 + j] = x;
                    ss += x * x;
                }
            }
        }
        let r = 1.0 / (ss / E as f32 + m.eps).sqrt();
        let w = m.pb_f32(m.tok_norm, E);
        for i in 0..E {
            v[i] *= r * w[i];
        }
    }

    /// Exact transcription of `k_mix_impl` into caller-provided flat `[n_out * E]` scratch buffers.
    fn mix_into(
        m: &CpuModel,
        states: &[&[f32]],
        q_off: i32,
        n_q: usize,
        norm_offs: &[i32],
        outs: &mut [f32],
        mut ncopies: Option<&mut [f32]>,
    ) {
        let n_s = states.len();
        let n_out = if q_off < 0 { 1 } else { n_q };
        outs[..n_out * E].fill(0.0);

        if q_off < 0 {
            outs[..E].copy_from_slice(states[0]);
        } else {
            let qmat = m.pb_f32(q_off as u32, n_q * E);
            let mut rr = [0.0f32; 6];
            for i in 0..n_s {
                let ss = unsafe { dot_f32_avx2(states[i].as_ptr(), states[i].as_ptr(), E) };
                rr[i] = 1.0 / (ss / E as f32 + 1e-6).sqrt();
            }
            for q in 0..n_q {
                let qrow = &qmat[q * E..(q + 1) * E];
                let mut sc = [f32::NEG_INFINITY; 6];
                let mut mx = f32::NEG_INFINITY;
                for i in 0..n_s {
                    let d = unsafe { dot_f32_avx2(states[i].as_ptr(), qrow.as_ptr(), E) };
                    sc[i] = rr[i] * d * (1.0 / 48.0);
                    if sc[i] > mx {
                        mx = sc[i];
                    }
                }
                let mut den = 0.0f32;
                for i in 0..n_s {
                    sc[i] = (sc[i] - mx).exp();
                    den += sc[i];
                }
                let oq = &mut outs[q * E..(q + 1) * E];
                for i in 0..n_s {
                    let w = sc[i] / den * rr[i];
                    unsafe { axpy_f32_avx2(oq.as_mut_ptr(), w, states[i].as_ptr(), E) };
                }
            }
        }

        for q in 0..n_out {
            let oq = &mut outs[q * E..(q + 1) * E];
            let t = unsafe { dot_f32_avx2(oq.as_ptr(), oq.as_ptr(), E) };
            if let Some(ref mut nc) = ncopies {
                let rn = 1.0 / (t / E as f32 + 1e-6).sqrt();
                let nq = &mut nc[q * E..(q + 1) * E];
                for i in 0..E {
                    nq[i] = oq[i] * rn;
                }
            }
            if let Some(&no) = norm_offs.get(q) {
                if no >= 0 {
                    let r = 1.0 / (t / E as f32 + m.eps).sqrt();
                    let w = m.pb_f32(no as u32, E);
                    for i in 0..E {
                        oq[i] *= r * w[i];
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ctrl_apply_into(
        &mut self,
        ip: usize,
        slot: usize,
        in_think: bool,
        lw: &LoopW,
        c: usize,
        u: &[f32],
        msg: &[f32],
        u_norm: &[f32],
        m_norm: &[f32],
        norm_w: i32,
        out: &mut [f32],
    ) {
        let m = Arc::clone(&self.model);
        let kappa = m.ctrl_scale_kappa(ip, slot, c);
        let msg_ptr = if kappa != 1.0 {
            for i in 0..E {
                self.ctrl_msg_scaled[i] = msg[i] * kappa;
            }
            self.ctrl_msg_scaled.as_ptr()
        } else {
            msg.as_ptr()
        };
        let mut cat = [0.0f32; 2 * E];
        cat[..E].copy_from_slice(u_norm);
        if kappa != 1.0 {
            for i in 0..E { cat[E + i] = m_norm[i] * kappa; }
        } else {
            cat[E..].copy_from_slice(m_norm);
        }
        let down = m.pb_u16(lw.down[c], 64 * 2 * E);
        let mut g = [0.0f32; 64];
        self.pool.run(TaskKind::F16MatVec {
            w: down.as_ptr() as usize,
            x: cat.as_ptr() as usize,
            rows: 64,
            k: 2 * E,
            out: g.as_mut_ptr() as usize,
        });
        m.apply_qualia_bias(ip, slot, crate::qualia::BiasTarget::CtrlLatent, Some(c), in_think, self.in_cd_tail, &self.gate_vals, &mut g);
        m.eval_qualia_probe(ip, slot, crate::qualia::GateKind::CtrlProbe, c as u16, 3, &g, &mut self.gate_vals);
        let gain = m.pb_u16(lw.gain[c], E * 64);
        let forget = m.pb_u16(lw.forget[c], E * 64);
        self.pool.run(TaskKind::CtrlUp {
            gain: gain.as_ptr() as usize,
            forget: forget.as_ptr() as usize,
            g: g.as_ptr() as usize,
            u: u.as_ptr() as usize,
            msg: msg_ptr as usize,
            out: out.as_mut_ptr() as usize,
        });
        if norm_w >= 0 {
            let ss = unsafe { dot_f32_avx2(out.as_ptr(), out.as_ptr(), E) };
            let r = 1.0 / (ss / E as f32 + 1e-6).sqrt();
            let w = m.pb_f32(norm_w as u32, E);
            for i in 0..E {
                out[i] *= r * w[i];
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        &mut self,
        state: &mut CpuStreamState,
        pos: usize,
        slot: usize,
        ip: usize,
        cur: &[f32],
        blocks: &mut Vec<Vec<f32>>,
        msg: Option<(&[f32], &[f32])>,
        out: &mut [f32],
    ) {
        let m = Arc::clone(&self.model);
        let l = m.layers[ip];
        let ctl = msg.map(|_| m.loops[ip - LOOP_START]);
        let norms = if l.swa { [l.attn_norm; 3] } else { [l.q_inp_norm, l.k_inp_norm, l.v_inp_norm] };

        let mut st_arr: [&[f32]; 8] = [&[]; 8];
        let n_blk = blocks.len();
        for (i, b) in blocks.iter().enumerate() {
            st_arr[i] = b.as_slice();
        }
        st_arr[n_blk] = cur;
        let st_refs = &st_arr[..=n_blk];

        // ---- attention inputs (+ optional loop control)
        let mut mix_out = std::mem::take(&mut self.mix_out);
        let mut mix_ncopy = std::mem::take(&mut self.mix_ncopy);
        let mut ms_out = std::mem::take(&mut self.ms_out);
        let mut ms_ncopy = std::mem::take(&mut self.ms_ncopy);
        let [mut xin0, mut xin1, mut xin2] = [
            std::mem::take(&mut self.xin_bufs[0]),
            std::mem::take(&mut self.xin_bufs[1]),
            std::mem::take(&mut self.xin_bufs[2]),
        ];

        if let Some(lw) = ctl {
            let (b0, b1) = msg.unwrap();
            Self::mix_into(&m, st_refs, l.attn_res_query, l.n_attn_q, &[], &mut mix_out, Some(&mut mix_ncopy));
            Self::mix_into(&m, &[b0, b1], lw.msg_query as i32, 4, &[], &mut ms_out, Some(&mut ms_ncopy));
            let u0 = &mix_out[0..E];
            let u1 = if l.swa { u0 } else { &mix_out[E..2 * E] };
            let u2 = if l.swa { u0 } else { &mix_out[2 * E..3 * E] };
            let un0 = &mix_ncopy[0..E];
            let un1 = if l.swa { un0 } else { &mix_ncopy[E..2 * E] };
            let un2 = if l.swa { un0 } else { &mix_ncopy[2 * E..3 * E] };
            self.ctrl_apply_into(ip, slot, state.in_think, &lw, 0, u0, &ms_out[0..E], un0, &ms_ncopy[0..E], norms[0], &mut xin0);
            self.ctrl_apply_into(ip, slot, state.in_think, &lw, 1, u1, &ms_out[E..2 * E], un1, &ms_ncopy[E..2 * E], norms[1], &mut xin1);
            self.ctrl_apply_into(ip, slot, state.in_think, &lw, 2, u2, &ms_out[2 * E..3 * E], un2, &ms_ncopy[2 * E..3 * E], norms[2], &mut xin2);
        } else if l.swa {
            Self::mix_into(&m, st_refs, l.attn_res_query, l.n_attn_q, &[l.attn_norm], &mut mix_out, None);
            xin0.copy_from_slice(&mix_out[0..E]);
        } else {
            Self::mix_into(&m, st_refs, l.attn_res_query, l.n_attn_q, &norms, &mut mix_out, None);
            xin0.copy_from_slice(&mix_out[0..E]);
            xin1.copy_from_slice(&mix_out[E..2 * E]);
            xin2.copy_from_slice(&mix_out[2 * E..3 * E]);
        }
        m.apply_qualia_bias(ip, slot, crate::qualia::BiasTarget::MixIn, None, state.in_think, self.in_cd_tail, &self.gate_vals, &mut xin0);
        if !l.swa || ctl.is_some() {
            m.apply_qualia_bias(ip, slot, crate::qualia::BiasTarget::MixIn, None, state.in_think, self.in_cd_tail, &self.gate_vals, &mut xin1);
            m.apply_qualia_bias(ip, slot, crate::qualia::BiasTarget::MixIn, None, state.in_think, self.in_cd_tail, &self.gate_vals, &mut xin2);
        }

        // ---- QKV + gate + rel + sink (+ kdyn/vdyn for full layers)
        let mut q_buf = std::mem::take(&mut self.q_buf);
        let mut gate_buf = std::mem::take(&mut self.gate_buf);
        let mut rel_buf = std::mem::take(&mut self.rel_buf);
        let mut sink_buf = std::mem::take(&mut self.sink_buf);
        let mut k_buf = std::mem::take(&mut self.k_buf);
        let mut v_buf = std::mem::take(&mut self.v_buf);
        let mut kdyn_buf = std::mem::take(&mut self.kdyn_buf);
        let mut vdyn_buf = std::mem::take(&mut self.vdyn_buf);

        // Fused QKV + gate + rel + sink (+ kdyn/vdyn for full layers):
        // SWA layers without loop control share ONE input across all 6 projections (1 barrier instead of 6!).
        if l.swa && ctl.is_none() {
            self.matvec_q8_multi(&xin0, &[
                (l.wq, q_buf.as_mut_ptr()),
                (l.wgate, gate_buf.as_mut_ptr()),
                (l.wk, k_buf.as_mut_ptr()),
                (l.wv, v_buf.as_mut_ptr()),
                (l.wrel, rel_buf.as_mut_ptr()),
                (l.wsink, sink_buf.as_mut_ptr()),
            ]);
        } else {
            self.matvec_q8_multi(&xin0, &[
                (l.wq, q_buf.as_mut_ptr()),
                (l.wgate, gate_buf.as_mut_ptr()),
                (l.wrel, rel_buf.as_mut_ptr()),
                (l.wsink, sink_buf.as_mut_ptr()),
            ]);
            if let Some(kp) = l.kconvp {
                self.matvec_q8_multi(&xin1, &[
                    (l.wk, k_buf.as_mut_ptr()),
                    (kp, kdyn_buf.as_mut_ptr()),
                ]);
            } else {
                self.matvec_q8(l.wk, &xin1, &mut k_buf);
            }
            if let Some(vp) = l.vconvp {
                self.matvec_q8_multi(&xin2, &[
                    (l.wv, v_buf.as_mut_ptr()),
                    (vp, vdyn_buf.as_mut_ptr()),
                ]);
            } else {
                self.matvec_q8(l.wv, &xin2, &mut v_buf);
            }
        }
        m.apply_qualia_bias(ip, slot, crate::qualia::BiasTarget::AttnGatePre, None, state.in_think, self.in_cd_tail, &self.gate_vals, &mut gate_buf);

        // ---- Attention across NKV=8 groups in parallel
        let tau = if l.swa {
            1.0
        } else {
            1.0 + m.log_alpha * (((pos + 1) as f32 / m.log_floor).max(1.0)).ln()
        };
        let mut attn_g = std::mem::take(&mut self.attn_g);
        let ctx = AttnCtx {
            model: Arc::as_ptr(&m),
            state: state as *mut CpuStreamState,
            layer_idx: ip,
            slot,
            pos,
            tau,
            write_kv: m.kv_writes[slot] && !self.in_cd_tail,
            q: q_buf.as_ptr(),
            k: k_buf.as_ptr(),
            v: v_buf.as_ptr(),
            rel: rel_buf.as_ptr(),
            sink: sink_buf.as_ptr(),
            gate: gate_buf.as_ptr(),
            kdyn: kdyn_buf.as_ptr(),
            vdyn: vdyn_buf.as_ptr(),
            out: attn_g.as_mut_ptr(),
        };
        self.pool.run(TaskKind::AttnGroups { ctx: &ctx as *const AttnCtx as usize });

        self.q_buf = q_buf;
        self.gate_buf = gate_buf;
        self.rel_buf = rel_buf;
        self.sink_buf = sink_buf;
        self.k_buf = k_buf;
        self.v_buf = v_buf;
        self.kdyn_buf = kdyn_buf;
        self.vdyn_buf = vdyn_buf;

        // ---- WO + attn_post_conv (+ residual unless block_start)
        let mut wo_out = std::mem::take(&mut self.wo_out);
        self.matvec_q8(l.wo, &attn_g, &mut wo_out);
        self.attn_g = attn_g;

        let block_start = ip % BLOCK == 0;
        let mut mid = std::mem::take(&mut self.mid_buf);
        let apw = m.pb_f32(l.attn_post_conv, E * 4);
        let cs_off = slot * NCH * 3 + 2 * NKV * HD * 3;
        for r in 0..E {
            let y = wo_out[r];
            let ci = cs_off + r * 3;
            let (h0, h1, h2) = (state.cs[ci], state.cs[ci + 1], state.cs[ci + 2]);
            let conv = apw[r * 4] * h0 + apw[r * 4 + 1] * h1 + apw[r * 4 + 2] * h2 + apw[r * 4 + 3] * y;
            state.cs[ci] = h1;
            state.cs[ci + 1] = h2;
            state.cs[ci + 2] = y;
            let v = (y + conv) * CONV_SCL_SWA;
            mid[r] = if block_start { v } else { cur[r] + v };
        }
        self.wo_out = wo_out;
        m.eval_qualia_probe(ip, slot, crate::qualia::GateKind::ResProbe, 0, 1, &mid, &mut self.gate_vals);
        m.apply_qualia_bias(ip, slot, crate::qualia::BiasTarget::PostAttn, None, state.in_think, self.in_cd_tail, &self.gate_vals, &mut mid);
        m.apply_qualia_lowrank(ip, slot, crate::qualia::BiasTarget::PostAttn, &self.gate_vals, &xin0, &mut mid);
        self.xin_bufs = [xin0, xin1, xin2];
        if block_start {
            blocks.push(cur.to_vec());
        }

        // ---- FFN input mix (+ optional loop control)
        let mut st_f_arr: [&[f32]; 8] = [&[]; 8];
        let n_blk_f = blocks.len();
        for (i, b) in blocks.iter().enumerate() {
            st_f_arr[i] = b.as_slice();
        }
        st_f_arr[n_blk_f] = mid.as_slice();
        let st_f = &st_f_arr[..=n_blk_f];

        let mut x_ffn = std::mem::take(&mut self.x_ffn_buf);
        if let Some(lw) = ctl {
            Self::mix_into(&m, st_f, l.ffn_res_query as i32, 1, &[], &mut mix_out, Some(&mut mix_ncopy));
            self.ctrl_apply_into(
                ip, slot, state.in_think, &lw, 3,
                &mix_out[0..E], &ms_out[3 * E..4 * E],
                &mix_ncopy[0..E], &ms_ncopy[3 * E..4 * E],
                l.ffn_norm as i32,
                &mut x_ffn,
            );
        } else {
            Self::mix_into(&m, st_f, l.ffn_res_query as i32, 1, &[l.ffn_norm as i32], &mut x_ffn, None);
        }
        self.mix_out = mix_out;
        self.mix_ncopy = mix_ncopy;
        self.ms_out = ms_out;
        self.ms_ncopy = ms_ncopy;

        // ---- Router (FP16, parallelized across CpuPool) + Top-K (exact match to k_topk_impl)
        let router_w = m.pb_u16(l.router, NEXP * E);
        let bias = m.pb_f32(l.exp_bias, NEXP);
        let mut rlg = [0.0f32; NEXP];
        self.pool.run(TaskKind::F16MatVec {
            w: router_w.as_ptr() as usize,
            x: x_ffn.as_ptr() as usize,
            rows: NEXP,
            k: E,
            out: rlg.as_mut_ptr() as usize,
        });
        m.eval_qualia_route_soft(ip, slot, &rlg, &mut self.gate_vals);
        m.apply_qualia_bias(ip, slot, crate::qualia::BiasTarget::RouterLogit, None, state.in_think, self.in_cd_tail, &self.gate_vals, &mut rlg);
        let mut pr = [0.0f32; NEXP];
        let mut sc = [0.0f32; NEXP];
        for e in 0..NEXP {
            let p = sigm(rlg[e]);
            pr[e] = p;
            sc[e] = p + bias[e];
        }
        let mut sel = [0i32; TOPK];
        let mut w_exp = [0.0f32; TOPK];
        let mut wsum = 0.0f32;
        for k in 0..TOPK {
            let mut bi = 0usize;
            let mut bv = f32::NEG_INFINITY;
            for e in 0..NEXP {
                if sc[e] > bv {
                    bv = sc[e];
                    bi = e;
                }
            }
            sc[bi] = f32::NEG_INFINITY;
            sel[k] = bi as i32;
            w_exp[k] = pr[bi];
            wsum += pr[bi];
        }
        for k in 0..TOPK {
            w_exp[k] = w_exp[k] / (wsum + 1e-20) * m.wscale;
        }

        // ---- MoE gate+up (IQ4_XS fp32 matching GPU `k_moe_gu`, Q4_K via Q8_K) + SiTU + down
        if l.gu_ty != GuTy::Iq4Xs {
            unsafe {
                quantize_q8k(
                    x_ffn.as_ptr(),
                    E / QK,
                    self.q8k_d.as_mut_ptr(),
                    self.q8k_q.as_mut_ptr(),
                    self.q8k_b.as_mut_ptr(),
                );
            }
        }
        self.pool.run(TaskKind::MoeGu {
            gu: l.gu_ptr,
            gu_row: l.gu_row,
            gu_ty: l.gu_ty,
            sel,
            xf: x_ffn.as_ptr() as usize,
            xd: self.q8k_d.as_ptr() as usize,
            xq: self.q8k_q.as_ptr() as usize,
            xb: self.q8k_b.as_ptr() as usize,
            act: self.moe_act.as_mut_ptr() as usize,
            actd: self.moe_actd.as_mut_ptr() as usize,
            actq: self.moe_actq.as_mut_ptr() as usize,
            actu: self.moe_actu.as_mut_ptr() as usize,
            beta: m.situ_beta,
            lbeta: m.situ_lbeta,
        });
        self.pool.run(TaskKind::MoeDn {
            dn: l.dn_ptr,
            dn_row: l.dn_row,
            dn_ty: l.dn_ty,
            sel,
            w: w_exp,
            actd: self.moe_actd.as_ptr() as usize,
            actq: self.moe_actq.as_ptr() as usize,
            actu: self.moe_actu.as_ptr() as usize,
            out: self.moe_out.as_mut_ptr() as usize,
        });

        // ---- ffn_post_conv + residual `mid`
        let fpw = m.pb_f32(l.ffn_post_conv, E * 4);
        let fcs = slot * NCH * 3 + (2 * NKV * HD + E) * 3;
        for r in 0..E {
            let y = self.moe_out[r];
            let ci = fcs + r * 3;
            let (h0, h1, h2) = (state.cs[ci], state.cs[ci + 1], state.cs[ci + 2]);
            let conv = fpw[r * 4] * h0 + fpw[r * 4 + 1] * h1 + fpw[r * 4 + 2] * h2 + fpw[r * 4 + 3] * y;
            state.cs[ci] = h1;
            state.cs[ci + 1] = h2;
            state.cs[ci + 2] = y;
            out[r] = mid[r] + (y + conv) * CONV_SCL_SWA;
        }
        m.eval_qualia_probe(ip, slot, crate::qualia::GateKind::ResProbe, 1, 1, out, &mut self.gate_vals);
        m.apply_qualia_bias(ip, slot, crate::qualia::BiasTarget::PostFfn, None, state.in_think, self.in_cd_tail, &self.gate_vals, out);
        m.apply_qualia_lowrank(ip, slot, crate::qualia::BiasTarget::PostFfn, &self.gate_vals, &x_ffn, out);
        self.mid_buf = mid;
        self.x_ffn_buf = x_ffn;
    }

    fn output_mix_into(m: &CpuModel, cur: &[f32], blocks: &[Vec<f32>], out: &mut [f32]) {
        let mut st_arr: [&[f32]; 8] = [&[]; 8];
        let n_blk = blocks.len();
        for (i, b) in blocks.iter().enumerate() {
            st_arr[i] = b.as_slice();
        }
        st_arr[n_blk] = cur;
        Self::mix_into(m, &st_arr[..=n_blk], m.output_res_query as i32, 1, &[m.output_norm as i32], out, None);
    }

    /// Execute ONE complete decode step of `state` on the CPU (zero GPU usage!), advancing
    /// `state.n_pos += 1` and updating `state.cs`, `state.swa_pages`, `state.full_pages`.
    /// Returns `(greedy_argmax_token, &logits[..n_vocab])`.
    pub fn step(&mut self, state: &mut CpuStreamState, tok: u32, loop_cd: f32, loop_cd_pass: usize) -> (u32, &[f32]) {
        let pos = state.n_pos;
        state.ensure_pos_pages(pos);
        state.in_think = self.model.advance_think_tok(state.in_think, tok);
        self.gate_vals.fill(0.0);

        let mut cur = vec![0.0f32; E];
        let mut next = vec![0.0f32; E];
        self.embed_into(tok, &mut cur);
        let mut blocks: Vec<Vec<f32>> = Vec::with_capacity(8);
        for ip in 0..LOOP_START {
            self.run_layer(state, pos, ip, ip, &cur, &mut blocks, None, &mut next);
            std::mem::swap(&mut cur, &mut next);
        }
        let prelude = cur.clone();
        let prelude_blocks = blocks.clone();
        let mut bank: Option<(Vec<f32>, Vec<f32>)> = None;

        let cd = loop_cd != 0.0;
        let cd_pass = loop_cd_pass.min(N_PASS - 1);
        static CD_LEGACY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let cd_legacy = *CD_LEGACY.get_or_init(|| {
            std::env::var("INK_LOOPCD_MODE").ok().as_deref().map(str::trim) == Some("legacy")
        });
        let mut has_fout_early = false;
        let mut early_snap: Option<(Vec<f32>, Vec<Vec<f32>>)> = None;

        for pass in 0..N_PASS {
            if pass > 0 {
                cur.copy_from_slice(&prelude);
                blocks.clone_from(&prelude_blocks);
            }
            for ip in LOOP_START..LOOP_END {
                let msg = bank.as_ref().map(|(b0, b1)| (b0.as_slice(), b1.as_slice()));
                self.run_layer(state, pos, slot_of(pass, ip), ip, &cur, &mut blocks, msg, &mut next);
                std::mem::swap(&mut cur, &mut next);
            }
            let b0 = blocks.get(prelude_blocks.len() + 1).cloned().unwrap_or_else(|| vec![0.0; E]);
            bank = Some((b0, cur.clone()));

            if cd && pass == cd_pass {
                if cd_legacy {
                    // Legacy pre-softcap path: run contrast tail immediately before real tail.
                    let tail_cs_start = LOOP_END * NCH * 3;
                    let tail_cs_end = N_PHYS * NCH * 3;
                    self.cd_cs_bak.copy_from_slice(&state.cs[tail_cs_start..tail_cs_end]);
                    let mut early = cur.clone();
                    let mut early_next = vec![0.0f32; E];
                    let mut st_e = blocks.clone();
                    self.in_cd_tail = true;
                    for ip in LOOP_END..N_PHYS {
                        self.run_layer(state, pos, ip, ip, &early, &mut st_e, None, &mut early_next);
                        std::mem::swap(&mut early, &mut early_next);
                    }
                    self.in_cd_tail = false;
                    Self::output_mix_into(&self.model, &early, &st_e, &mut self.fout_early_buf);
                    has_fout_early = true;
                    state.cs[tail_cs_start..tail_cs_end].copy_from_slice(&self.cd_cs_bak);
                } else if cd_pass < N_PASS - 1 {
                    // Lazy Soft-APC: save only the pass snapshot (~36 KiB); skip contrast tail on |V_head| <= 1!
                    early_snap = Some((cur.clone(), blocks.clone()));
                }
            }
        }
        let tail_cs_start = LOOP_END * NCH * 3;
        let tail_cs_end = N_PHYS * NCH * 3;
        let mut pre_tail_gates: Option<Vec<f32>> = None;
        if early_snap.is_some() {
            self.cd_cs_bak.copy_from_slice(&state.cs[tail_cs_start..tail_cs_end]);
            if !self.gate_vals.is_empty() {
                pre_tail_gates = Some(self.gate_vals.clone());
            }
        }
        for ip in LOOP_END..N_PHYS {
            self.run_layer(state, pos, ip, ip, &cur, &mut blocks, None, &mut next);
            std::mem::swap(&mut cur, &mut next);
        }

        // Compute Pass-2 full-vocab logits BEFORE sealing KIVI tail so any lazy contrast Coda reads
        // the exact same unsealed kv8 tail rows as the real tail (matching GPU lazy KIVI deferral).
        Self::output_mix_into(&self.model, &cur, &blocks, &mut self.fout_buf);
        unsafe {
            quantize_q8_0(self.fout_buf.as_ptr(), E / QK8, self.q8_d.as_mut_ptr(), self.q8_q.as_mut_ptr());
            precompute_abs_i8(self.q8_q.as_ptr(), self.q8_u.as_mut_ptr(), E);
        }
        if has_fout_early {
            unsafe {
                quantize_q8_0(self.fout_early_buf.as_ptr(), E / QK8, self.q8_d2.as_mut_ptr(), self.q8_q2.as_mut_ptr());
                precompute_abs_i8(self.q8_q2.as_ptr(), self.q8_u2.as_mut_ptr(), E);
            }
        }
        self.pool.run(TaskKind::LmHeadLoopCd {
            mat: self.model.output,
            n_vocab: self.model.n_vocab,
            ad0: self.q8_d.as_ptr() as usize,
            aq0: self.q8_q.as_ptr() as usize,
            au0: self.q8_u.as_ptr() as usize,
            ad1: self.q8_d2.as_ptr() as usize,
            aq1: self.q8_q2.as_ptr() as usize,
            au1: self.q8_u2.as_ptr() as usize,
            alpha: if cd && cd_legacy { loop_cd } else { 0.0 },
            out: self.logits.as_mut_ptr() as usize,
        });

        // Lazy Soft-APC on CPU: check |V_head| on Pass-2 logits; skip the entire 6-layer CPU contrast
        // tail + W_u dot whenever |V_head| <= 1 (64-95% of tokens)!
        if let Some((mut early, mut st_e)) = early_snap {
            let cap = self.model.softcap;
            let sc = |x: f32| if cap > 0.0 { cap * (x / cap).tanh() } else { x };
            static APC_THR: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
            let apc_thr = *APC_THR.get_or_init(|| {
                let apc = std::env::var("INK_LOOPCD_APC").ok()
                    .and_then(|s| s.parse::<f32>().ok())
                    .unwrap_or(0.10)
                    .clamp(1e-4, 0.99);
                (1.0f32 / apc).ln()
            });
            let mut max_raw = f32::NEG_INFINITY;
            for &x in &self.logits {
                if x > max_raw { max_raw = x; }
            }
            let top1_c = sc(max_raw);
            let mut vhead: Vec<(f32, usize)> = Vec::with_capacity(64);
            for (i, &x) in self.logits.iter().enumerate() {
                if top1_c - sc(x) <= apc_thr {
                    vhead.push((x, i));
                }
            }
            vhead.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            vhead.truncate(64);
            if vhead.len() > 1 {
                // Swap real tail CS (and `.qualia` tail probes) out, run 6-layer contrast tail on
                // saved pre-step CS (`in_cd_tail = true` skips KV writes), then swap real state back.
                let mut real_cs = vec![0.0f32; tail_cs_end - tail_cs_start];
                real_cs.copy_from_slice(&state.cs[tail_cs_start..tail_cs_end]);
                state.cs[tail_cs_start..tail_cs_end].copy_from_slice(&self.cd_cs_bak);
                let real_gates = pre_tail_gates.as_ref().map(|pre| {
                    let saved = self.gate_vals.clone();
                    self.gate_vals.copy_from_slice(pre);
                    saved
                });
                let mut early_next = vec![0.0f32; E];
                self.in_cd_tail = true;
                for ip in LOOP_END..N_PHYS {
                    self.run_layer(state, pos, ip, ip, &early, &mut st_e, None, &mut early_next);
                    std::mem::swap(&mut early, &mut early_next);
                }
                self.in_cd_tail = false;
                state.cs[tail_cs_start..tail_cs_end].copy_from_slice(&real_cs);
                if let Some(saved) = real_gates {
                    self.gate_vals.copy_from_slice(&saved);
                }
                Self::output_mix_into(&self.model, &early, &st_e, &mut self.fout_early_buf);
                unsafe {
                    quantize_q8_0(
                        self.fout_early_buf.as_ptr(), E / QK8,
                        self.q8_d2.as_mut_ptr(), self.q8_q2.as_mut_ptr(),
                    );
                }
                let mat = self.model.output;
                let nb = mat.k / QK8;
                let w = mat.ptr as *const u8;
                let mut c2 = [0.0f32; 64];
                let mut scd = [0.0f32; 64];
                let k = vhead.len();
                let s1 = 1.0 + loop_cd;
                let mut mc = f32::NEG_INFINITY;
                for (j, &(raw2, id)) in vhead.iter().enumerate() {
                    // Match GPU `k_mv_vhead_b` Q8_0 activation quantization on V_head (`k <= 64`).
                    let r0 = unsafe {
                        row_q8_0_q8(
                            w.add(id * mat.row_bytes), nb,
                            self.q8_d2.as_ptr(), self.q8_q2.as_ptr(),
                        )
                    };
                    c2[j] = sc(raw2);
                    let v = s1 * c2[j] - loop_cd * sc(r0);
                    scd[j] = v;
                    if v > mc { mc = v; }
                }
                let me = c2[0];
                let (mut se, mut s_c) = (0.0f32, 0.0f32);
                for j in 0..k {
                    se += (c2[j] - me).exp();
                    s_c += (scd[j] - mc).exp();
                }
                let shift = (me + se.ln()) - (mc + s_c.ln());
                let mut max_st = f32::NEG_INFINITY;
                let mut max_delta = 0.0f32;
                for j in 0..k {
                    scd[j] += shift;
                    if scd[j] > max_st { max_st = scd[j]; }
                    let d = (scd[j] - c2[j]).abs();
                    if d > max_delta { max_delta = d; }
                }
                let extra = if cap > 0.0 && max_delta >= 1e-12 && max_st > (cap - 0.01) {
                    max_st - (cap - 0.01)
                } else {
                    0.0
                };
                for (j, &(_, id)) in vhead.iter().enumerate() {
                    let target_c = scd[j] - extra;
                    if (target_c - c2[j]).abs() >= 1e-12 {
                        let z_new = if cap > 0.0 {
                            cap * (target_c / cap).clamp(-0.99999, 0.99999).atanh()
                        } else {
                            target_c
                        };
                        self.logits[id] = z_new;
                    }
                }
            }
        }

        // Seal KIVI tail into the completed 32-token page at page boundaries (exact match to GPU `k_kivi_seal_tail`).
        if (pos + 1) % KV_BLK == 0 {
            let seal_pg = pos / KV_BLK;
            for is_swa in [true, false] {
                let fmt = if is_swa { self.model.swa_fmt } else { self.model.full_fmt };
                if !fmt.is_kivi() { continue; }
                let n_slots = if is_swa { state.n_swa } else { state.n_full };
                let pb = fmt.page_bytes();
                let hb = fmt.head_bytes();
                let k_4b = fmt.k_is_4b(is_swa);
                let v_4b = fmt.v_is_4b(is_swa);
                let half_len = [
                    if k_4b { crate::kivi::KIVI4_HALF_BYTES } else { crate::kivi::KIVI3_HALF_BYTES },
                    if v_4b { crate::kivi::KIVI4_HALF_BYTES } else { crate::kivi::KIVI3_HALF_BYTES },
                ];
                let half_sub = [0usize, crate::kivi::half_sub_off(1, k_4b)];
                let (tail, pbuf) = if is_swa {
                    (&state.swa_tail, state.swa_pages.get_mut(&seal_pg).expect("missing cpu swa page to seal"))
                } else {
                    (&state.full_tail, state.full_pages.get_mut(&seal_pg).expect("missing cpu full page to seal"))
                };
                let mut mat = [[0.0f32; HD]; KV_BLK];
                for s in 0..n_slots {
                    for which in 0..2usize {
                        let is_4b = if which == 0 { k_4b } else { v_4b };
                        for g in 0..NKV {
                            let tbase = (s * 2 * NKV + which * NKV + g) * crate::kivi::KIVI_TAIL_HEAD_BYTES;
                            for r in 0..KV_BLK {
                                row_to_f32(&tail[tbase + r * HD..tbase + (r + 1) * HD], 1, &mut mat[r]);
                            }
                            let hoff = s * pb + g * hb + half_sub[which];
                            crate::kivi::pack_half_block(&mat, is_4b, &mut pbuf[hoff..hoff + half_len[which]]);
                        }
                    }
                }
            }
        }
        for lg in &self.model.qualia_logits {
            if (lg.tok as usize) < self.logits.len() {
                self.logits[lg.tok as usize] += lg.delta;
            }
        }

        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in self.logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        state.n_pos = pos + 1;
        state.next_tok = best_i as u32;
        (best_i as u32, &self.logits)
    }
}
