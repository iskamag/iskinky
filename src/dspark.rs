//! Native GPU DSpark speculative drafter for `inkling2_loop` (`--dspark <path>`).
//!
//! Loads Inkling-2-Mini's 3-layer DSpark block-8 drafter GGUF (`general.architecture = dflash`,
//! e.g. `dspark-Inkling-2-Mini-Q8_0.gguf`, 368M params) and shares the target `Engine`'s already-
//! resident `token_embd.weight` and `output.weight` (zero duplicated embeddings or LM head!).
//!
//! VRAM hygiene on 16 GiB cards:
//! - `markov_w1.weight` (BF16 `[200058, 256]`, ~102 MB) is only a 1-row lookup per draft slot
//!   (`512 B/step`), so it stays in Host RAM (`0 MB` VRAM).
//! - Draft 3-layer KV cache uses symmetric per-head int8 (`132 B/head` -> `2112 B/tok/layer`),
//!   with ring size `1056` on SWA layers 0 & 2 (`4.4 MB` total) and linear `kv_cap` on full layer 1.

use std::cell::RefCell;

use crate::engine::{Engine, E};
use crate::gguf::{Gguf, Value, T_BF16, T_F32, T_Q8_0};
use crate::hip::{Buf, Enc, Gpu, Pso};
use crate::specdec::DraftDist;

pub const DS_LAYERS: usize = 3;
pub const DS_E: usize = 2304;
pub const DS_FF: usize = 9216;
pub const DS_NH: usize = 24;
pub const DS_NKV: usize = 8;
pub const DS_HD: usize = 128;
pub const DS_RANK: usize = 256;
pub const DS_MAX_BLOCK: usize = 8;
pub const DS_SWA_RING: usize = 1056;
pub const DS_SWA_WINDOW: usize = 1025;
pub const DS_KV_TOK_STRIDE: usize = 2 * DS_NKV * (DS_HD + 4); // 2112 B
const DS_ATTN_MAX_SPLITS: usize = 32;
const DS_ATTN_PART_STRIDE: usize = DS_HD + 2;
const DS_TOP_CAND_MAX: usize = 2048;

/// Target execution-order layer visits tapped for DSpark (`dflash.target_layers`).
pub const DS_TARGET_VISITS: [usize; 4] = [5, 23, 41, 48];

#[repr(C)] #[derive(Clone, Copy)]
pub(crate) struct DsCopyTapsArgs {
    pub ntok: u32, pub src_off: u32, pub src_stride: u32, pub dst_off: u32,
}

#[repr(C)] #[derive(Clone, Copy)]
struct DsCtxMixArgs {
    ntok: u32, out_off: u32, tap_cap: u32, eps: f32,
}

#[repr(C)] #[derive(Clone, Copy)]
struct DsBuildInpArgs {
    emb_lo: u32, emb_hi: u32, row_bytes: u32, ty: u32,
    anchor_tok: u32, n_blk: u32, eps: f32, pad: u32,
}

#[repr(C)] #[derive(Clone, Copy)]
struct DsRmsNormArgs {
    ntok: u32, in_off: u32, out_off: u32, has_res: u32,
    res_off: u32, eps: f32,
}

#[repr(C)] #[derive(Clone, Copy)]
struct DsQuantI8Args {
    ntok: u32, k: u32, in_off: u32, pad: u32,
}

#[repr(C)] #[derive(Clone, Copy)]
struct DsMmArgs {
    ntok: u32, n: u32, k: u32, out_off: u32,
    out_stride: u32, add_res: u32, res_off: u32, wtype: u32,
    w_lo: u32, w_hi: u32, row_bytes: u32, in_off: u32,
}

#[repr(C)] #[derive(Clone, Copy)]
struct DsQkRopeKvArgs {
    ntok: u32, n_heads: u32, pos0: u32, is_kv_write: u32,
    kv_cap: u32, is_swa: u32, kv_layer_off_bytes: u32, eps: f32,
    rope_theta: f32, pad0: u32, pad1: u32, pad2: u32,
}

#[repr(C)] #[derive(Clone, Copy)]
struct DsAttnArgs {
    n_blk: u32, ctx_lo: u32, ctx_len: u32, is_swa: u32,
    kv_layer_off_bytes: u32, scale: f32, n_splits: u32, pad1: u32,
}

#[repr(C)] #[derive(Clone, Copy)]
struct DsTopCandArgs {
    n_vocab: u32, max_out: u32, margin: f32, pad: u32,
}

#[repr(C)] #[derive(Clone, Copy)]
struct DsElemArgs {
    n: u32, pad0: u32, pad1: u32, pad2: u32,
}

#[repr(C)] #[derive(Clone, Copy)]
struct DsJointRnnArgs {
    hidden_off: u32, f_rnn_off: u32, zero_state: u32, prev_tok_idx: u32,
    n_vocab: u32, pad0: u32, pad1: u32, pad2: u32,
}

#[repr(C)] #[derive(Clone, Copy)]
struct DsGateUpArgs {
    ntok: u32, n: u32, k: u32, row_bytes: u32,
}

#[repr(C)] #[derive(Clone, Copy)]
struct DsMarkovLogitsArgs {
    n_vocab: u32, base_off: u32, softcap: f32, write_logits: u32,
}

#[repr(C)] #[derive(Clone, Copy)]
struct DsArgmaxArgs {
    n_vocab: u32, nparts: u32, out_idx: u32, pad1: u32,
}

struct DsWeight {
    buf: Buf,
    ty: u32,
    row_bytes: u32,
}

struct DsLayer {
    is_swa: bool,
    attn_norm: Buf,
    wq: DsWeight,
    wk: DsWeight,
    wv: DsWeight,
    wo: DsWeight,
    attn_q_norm: Buf,
    attn_k_norm: Buf,
    ctx_mix: Buf,
    ctx_norm: Buf,
    wk_ctx: DsWeight,
    wv_ctx: DsWeight,
    attn_k_ctx_norm: Buf,
    ffn_norm: Buf,
    ffn_gate: DsWeight,
    ffn_up: DsWeight,
    ffn_down: DsWeight,
}

/// Device-side buffer holding the 4 tapped target hidden states `[4, cap, 2304]` f32 for the
/// most recent target prefill chunk, verify block, or single decode step.
pub struct DsparkTapBuf {
    pub buf: Buf,
    pub cap: usize,
}

impl DsparkTapBuf {
    pub fn new(gpu: &Gpu, cap: usize) -> Self {
        Self { buf: gpu.buffer(4 * cap * DS_E * 4), cap }
    }
    pub fn tap_off_floats(&self, tap_idx: usize) -> u32 {
        (tap_idx * self.cap * DS_E) as u32
    }
}

struct DsSyncState {
    seq: Option<usize>,
    synced_pos: usize,
    f_rnn_pos: Option<usize>,
    /// Content-addressed keys / token IDs currently resident in DSpark's 3-layer draft KV (`0..synced_pos`).
    /// Preserved across single-stream `reset(Some(seq))` so multi-turn prefix-cache hits re-attach cleanly!
    synced_keys: Vec<u32>,
    /// Online self-calibration multiplier (`actual_accept / predicted_prob`) for adaptive K.
    cal_ema: f32,
    /// Per-slot draft probabilities of the most recent `draft_block` call (for `observe_accept`).
    last_probs: Vec<f32>,
}

struct DsPsos {
    ctx_mix: Pso,
    build_inp: Pso,
    rmsnorm: Pso,
    quant_i8: Pso,
    mm: Pso,
    gate_up_swiglu: Pso,
    qk_rope_kv: Pso,
    attn_p1: Pso,
    attn_p2: Pso,
    swiglu: Pso,
    joint_rnn: Pso,
    markov_logits: Pso,
    argmax2: Pso,
    top_cand: Pso,
}

/// GPU-resident DSpark 3-layer block drafter with Host-RAM `markov_w1` and symmetric int8 draft KV.
pub struct DsparkEngine {
    pub block_size: usize,
    pub n_vocab: usize,
    pub max_draft: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub softcap: f32,
    pub kv_cap: usize,
    pub vram_bytes: usize,

    layers: Vec<DsLayer>,
    tok_norm: Buf,
    mask_embd: Buf,
    output_norm: Buf,
    markov_ctx_mix: Buf,
    markov_ctx_norm: Buf,
    joint_proj: Buf,
    joint_proj_b: Buf,
    markov_w2: Buf,
    markov_w2_b: Buf,
    /// Pinned zero-copy Host-RAM BF16 embedding table `[n_vocab, 256]` (GPU-readable over PCIe, 0 VRAM).
    markov_w1_host: Buf,

    // Single shared draft KV cache ([layer 0 SWA, layer 1 Full, layer 2 SWA])
    kv: Buf,
    kv_layer_off: [u32; DS_LAYERS],

    // Scratch arenas (reused across inject & draft)
    inj_cap: usize,
    ctx_buf: Buf,      // [inj_cap, DS_E] f32
    f_rnn_buf: Buf,    // [DS_E] f32 (latest committed token's f_rnn)
    x_buf: Buf,        // [DS_MAX_BLOCK, DS_E] f32
    x_norm: Buf,       // [DS_MAX_BLOCK, DS_E] f32
    q_buf: Buf,        // [DS_MAX_BLOCK, DS_NH * DS_HD] f32
    k_buf: Buf,        // [inj_cap.max(DS_MAX_BLOCK), DS_NKV * DS_HD] f32
    v_buf: Buf,        // [inj_cap.max(DS_MAX_BLOCK), DS_NKV * DS_HD] f32
    attn_out: Buf,     // [DS_MAX_BLOCK, DS_NH * DS_HD] f32
    attn_part: Buf,    // [DS_ATTN_MAX_SPLITS, DS_MAX_BLOCK, DS_NH, DS_HD + 2] f32
    gate_buf: Buf,     // [DS_MAX_BLOCK, DS_FF] f32
    up_buf: Buf,       // [DS_MAX_BLOCK, DS_FF] f32
    xq_buf: Buf,       // [inj_cap.max(DS_MAX_BLOCK) * DS_FF] i8
    xd_buf: Buf,       // [inj_cap.max(DS_MAX_BLOCK) * (DS_FF / 32)] f32
    base_logits: Buf,  // [(DS_MAX_BLOCK - 1) * n_vocab] f32
    step_logits: Buf,  // [n_vocab] f32
    state_buf: [Buf; 2], // double-buffered [DS_RANK] f32
    markov_buf: Buf,   // [DS_RANK] f32
    amax_val: Buf,     // [128] f32
    amax_idx: Buf,     // [128] u32
    amax_z: Buf,       // [128] f32 (online-softmax partition sum per block)
    amax_out: Buf,     // [DS_MAX_BLOCK] u32 (slot 0 = anchor_tok, slots 1..=k_draft = drafts)
    amax_prob: Buf,    // [DS_MAX_BLOCK] f32 (slots 1..=k_draft = exact top-1 softmax prob)
    cand_idx: Buf,     // [DS_TOP_CAND_MAX] u32 (GPU top-candidate filter for stochastic draw)
    cand_val: Buf,     // [DS_TOP_CAND_MAX] f32
    cand_cnt: Buf,     // [1] u32
    adaptive: bool,    // confidence-gated adaptive K (default true; disable via INK_DSPARK_FIXED=1)

    psos: DsPsos,
    sync: RefCell<DsSyncState>,
}

fn load_buf(gpu: &Gpu, g: &Gguf, name: &str, expect_ty: u32, vram: &mut usize) -> Buf {
    let t = g.tensor(name);
    assert_eq!(t.ty, expect_ty, "dspark tensor {name}: expected type {expect_ty}, got {}", t.ty);
    let b = g.bytes(t);
    *vram += b.len();
    gpu.buffer_with(b)
}

fn load_weight(gpu: &Gpu, g: &Gguf, name: &str, vram: &mut usize) -> DsWeight {
    let t = g.tensor(name);
    assert!(matches!(t.ty, T_Q8_0 | T_BF16), "dspark weight {name}: unsupported type {}", t.ty);
    let b = g.bytes(t);
    *vram += b.len();
    DsWeight {
        buf: gpu.buffer_with(b),
        ty: t.ty,
        row_bytes: t.row_bytes() as u32,
    }
}

impl DsparkEngine {
    /// Load a DSpark GGUF (e.g. `dspark-Inkling-2-Mini-Q8_0.gguf`) onto `gpu`.
    /// `max_draft` is clamped to `1..=(block_size - 1)`.
    pub fn load(path: &str, gpu: &Gpu, max_ctx: usize, target_n_vocab: usize, max_draft: usize) -> Self {
        let t0 = std::time::Instant::now();
        let g = Gguf::open(path).unwrap_or_else(|e| panic!("open dspark GGUF {path}: {e}"));
        let arch = match g.kv.get("general.architecture") {
            Some(Value::S(s)) => s.as_str(),
            _ => "",
        };
        assert_eq!(arch, "dflash", "expected dflash/dspark GGUF, got arch={arch:?}");
        assert_eq!(g.u("dflash.block_count") as usize, DS_LAYERS, "expected 3 DSpark layers");
        assert_eq!(g.u("dflash.embedding_length") as usize, DS_E, "expected E={DS_E}");
        assert_eq!(g.u("dflash.feed_forward_length") as usize, DS_FF, "expected FF={DS_FF}");
        assert_eq!(g.u("dflash.attention.head_count") as usize, DS_NH, "expected NH={DS_NH}");
        assert_eq!(g.u("dflash.attention.head_count_kv") as usize, DS_NKV, "expected NKV={DS_NKV}");
        assert_eq!(g.u("dflash.attention.key_length") as usize, DS_HD, "expected HD={DS_HD}");

        let block_size = g.u("dflash.block_size") as usize;
        assert!(block_size >= 2 && block_size <= DS_MAX_BLOCK, "unsupported block_size {block_size}");
        let eps = g.f("dflash.attention.layer_norm_rms_epsilon") as f32;
        let rope_theta = g.f("dflash.rope.freq_base") as f32;
        let softcap = g.kv.get("dflash.final_logit_softcapping")
            .map(|_| g.f("dflash.final_logit_softcapping") as f32)
            .unwrap_or(30.0);

        let target_layers: Vec<usize> = match g.kv.get("dflash.target_layers") {
            Some(Value::AI(v)) => v.iter().map(|&x| x as usize).collect(),
            other => panic!("missing dflash.target_layers: {other:?}"),
        };
        assert_eq!(target_layers.as_slice(), &DS_TARGET_VISITS,
            "dspark target_layers {target_layers:?} != expected {DS_TARGET_VISITS:?}");

        let swa_pat: Vec<bool> = match g.kv.get("dflash.attention.sliding_window_pattern") {
            Some(Value::AB(v)) if v.len() == DS_LAYERS => v.clone(),
            _ => vec![true, false, true],
        };

        let w1_t = g.tensor("markov_w1.weight");
        assert_eq!(w1_t.ty, T_BF16, "markov_w1 must be BF16");
        assert_eq!(w1_t.ne[0] as usize, DS_RANK, "markov rank must be {DS_RANK}");
        let draft_vocab = w1_t.ne[1] as usize;
        let n_vocab = draft_vocab.min(target_n_vocab);
        let w1_bytes = g.bytes(w1_t);
        let markov_w1_host = gpu.buffer_host(w1_bytes.len());
        markov_w1_host.write_range(0, w1_bytes);

        let mut vram = 0usize;
        let mut layers = Vec::with_capacity(DS_LAYERS);
        for i in 0..DS_LAYERS {
            layers.push(DsLayer {
                is_swa: swa_pat[i],
                attn_norm: load_buf(gpu, &g, &format!("blk.{i}.attn_norm.weight"), T_F32, &mut vram),
                wq: load_weight(gpu, &g, &format!("blk.{i}.attn_q.weight"), &mut vram),
                wk: load_weight(gpu, &g, &format!("blk.{i}.attn_k.weight"), &mut vram),
                wv: load_weight(gpu, &g, &format!("blk.{i}.attn_v.weight"), &mut vram),
                wo: load_weight(gpu, &g, &format!("blk.{i}.attn_output.weight"), &mut vram),
                attn_q_norm: load_buf(gpu, &g, &format!("blk.{i}.attn_q_norm.weight"), T_F32, &mut vram),
                attn_k_norm: load_buf(gpu, &g, &format!("blk.{i}.attn_k_norm.weight"), T_F32, &mut vram),
                ctx_mix: load_buf(gpu, &g, &format!("blk.{i}.ctx_mix.weight"), T_F32, &mut vram),
                ctx_norm: load_buf(gpu, &g, &format!("blk.{i}.ctx_norm.weight"), T_F32, &mut vram),
                wk_ctx: load_weight(gpu, &g, &format!("blk.{i}.attn_k_ctx.weight"), &mut vram),
                wv_ctx: load_weight(gpu, &g, &format!("blk.{i}.attn_v_ctx.weight"), &mut vram),
                attn_k_ctx_norm: load_buf(gpu, &g, &format!("blk.{i}.attn_k_ctx_norm.weight"), T_F32, &mut vram),
                ffn_norm: load_buf(gpu, &g, &format!("blk.{i}.ffn_norm.weight"), T_F32, &mut vram),
                ffn_gate: load_weight(gpu, &g, &format!("blk.{i}.ffn_gate.weight"), &mut vram),
                ffn_up: load_weight(gpu, &g, &format!("blk.{i}.ffn_up.weight"), &mut vram),
                ffn_down: load_weight(gpu, &g, &format!("blk.{i}.ffn_down.weight"), &mut vram),
            });
        }

        let tok_norm = load_buf(gpu, &g, "token_embd_norm.weight", T_F32, &mut vram);
        let mask_embd = load_buf(gpu, &g, "mask_embd.weight", T_F32, &mut vram);
        let output_norm = load_buf(gpu, &g, "output_norm.weight", T_F32, &mut vram);
        let markov_ctx_mix = load_buf(gpu, &g, "markov_ctx_mix.weight", T_F32, &mut vram);
        let markov_ctx_norm = load_buf(gpu, &g, "markov_ctx_norm.weight", T_F32, &mut vram);
        let joint_proj = load_buf(gpu, &g, "joint_proj.weight", T_BF16, &mut vram);
        let joint_proj_b = load_buf(gpu, &g, "joint_proj.bias", T_F32, &mut vram);
        let markov_w2 = {
            // Quantize markov_w2 (BF16 [n_vocab, 256], ~102 MB) -> symmetric per-row int8
            // (256 i8 + 1 f32 scale = 260 B/row, ~52 MB): halves VRAM & HBM bandwidth with sdot4!
            let t = g.tensor("markov_w2.weight");
            assert_eq!(t.ty, T_BF16, "markov_w2 must be BF16");
            assert_eq!(t.ne[0] as usize, DS_RANK, "markov_w2 rank must be {DS_RANK}");
            let raw = g.bytes(t);
            let rows = (t.ne[1] as usize).min(n_vocab);
            let row_bytes = DS_RANK + 4;
            let mut q = vec![0u8; rows * row_bytes];
            for r in 0..rows {
                let src = &raw[r * DS_RANK * 2..(r + 1) * DS_RANK * 2];
                let mut fbuf = [0.0f32; DS_RANK];
                let mut mx = 0.0f32;
                for c in 0..DS_RANK {
                    let bits = u16::from_le_bytes([src[2 * c], src[2 * c + 1]]);
                    let v = f32::from_bits((bits as u32) << 16);
                    fbuf[c] = v;
                    mx = mx.max(v.abs());
                }
                let sc = if mx > 0.0 { mx / 127.0 } else { 0.0 };
                let inv = if mx > 0.0 { 127.0 / mx } else { 0.0 };
                let dst = &mut q[r * row_bytes..(r + 1) * row_bytes];
                for c in 0..DS_RANK {
                    dst[c] = (fbuf[c] * inv).round().clamp(-127.0, 127.0) as i8 as u8;
                }
                dst[DS_RANK..DS_RANK + 4].copy_from_slice(&sc.to_le_bytes());
            }
            vram += q.len();
            gpu.buffer_with(&q)
        };
        let markov_w2_b = load_buf(gpu, &g, "markov_w2.bias", T_F32, &mut vram);

        // Allocate compact symmetric int8 draft KV cache (SWA ring 1056 on layers 0 & 2, full on layer 1).
        let kv_cap = max_ctx.max(1024);
        let mut kv_layer_off = [0u32; DS_LAYERS];
        let mut kv_total = 0usize;
        for i in 0..DS_LAYERS {
            kv_layer_off[i] = kv_total as u32;
            let slots = if swa_pat[i] { DS_SWA_RING } else { kv_cap };
            kv_total += slots * DS_KV_TOK_STRIDE;
        }
        let kv = gpu.buffer(kv_total);
        vram += kv_total;

        // Scratch buffers (supports up to 256-token injection chunks and block_size <= 8 drafts).
        let inj_cap = 256usize;
        let max_t = inj_cap.max(DS_MAX_BLOCK);
        let mut alloc_s = |bytes: usize| -> Buf { vram += bytes; gpu.buffer(bytes) };
        let ctx_buf = alloc_s(inj_cap * DS_E * 4);
        let f_rnn_buf = alloc_s(DS_E * 4);
        let x_buf = alloc_s(DS_MAX_BLOCK * DS_E * 4);
        let x_norm = alloc_s(DS_MAX_BLOCK * DS_E * 4);
        let q_buf = alloc_s(DS_MAX_BLOCK * DS_NH * DS_HD * 4);
        let k_buf = alloc_s(max_t * DS_NKV * DS_HD * 4);
        let v_buf = alloc_s(max_t * DS_NKV * DS_HD * 4);
        let attn_out = alloc_s(DS_MAX_BLOCK * DS_NH * DS_HD * 4);
        let attn_part = alloc_s(DS_ATTN_MAX_SPLITS * DS_MAX_BLOCK * DS_NH * DS_ATTN_PART_STRIDE * 4);
        let gate_buf = alloc_s(DS_MAX_BLOCK * DS_FF * 4);
        let up_buf = alloc_s(DS_MAX_BLOCK * DS_FF * 4);
        let xq_buf = alloc_s(max_t * DS_FF);
        let xd_buf = alloc_s(max_t * (DS_FF / 32) * 4);
        let base_logits = alloc_s((DS_MAX_BLOCK - 1) * n_vocab * 4);
        let step_logits = alloc_s(n_vocab * 4);
        let state_buf = [alloc_s(DS_RANK * 4), alloc_s(DS_RANK * 4)];
        let markov_buf = alloc_s(DS_RANK * 4);
        let amax_val = alloc_s(128 * 4);
        let amax_idx = alloc_s(128 * 4);
        let amax_z = alloc_s(128 * 4);
        // Tiny host-read/written buffers stay in zero-copy pinned host memory so reading draft
        // tokens/probs/candidates after waitUntilCompleted avoids blocking hipMemcpy blit stalls!
        let amax_out = gpu.buffer_host(DS_MAX_BLOCK * 4);
        let amax_prob = gpu.buffer_host(DS_MAX_BLOCK * 4);
        let cand_idx = gpu.buffer_host(DS_TOP_CAND_MAX * 4);
        let cand_val = gpu.buffer_host(DS_TOP_CAND_MAX * 4);
        let cand_cnt = gpu.buffer_host(4);
        let adaptive = std::env::var("INK_DSPARK_FIXED").map_or(true, |v| v == "0");

        let psos = DsPsos {
            ctx_mix: gpu.pso("k_dspark_ctx_mix"),
            build_inp: gpu.pso("k_dspark_build_inp"),
            rmsnorm: gpu.pso("k_dspark_rmsnorm"),
            quant_i8: gpu.pso("k_dspark_quant_i8"),
            mm: gpu.pso("k_dspark_mm"),
            gate_up_swiglu: gpu.pso("k_dspark_gate_up_swiglu"),
            qk_rope_kv: gpu.pso("k_dspark_qk_rope_kv"),
            attn_p1: gpu.pso("k_dspark_attn_p1"),
            attn_p2: gpu.pso("k_dspark_attn_p2"),
            swiglu: gpu.pso("k_dspark_swiglu"),
            joint_rnn: gpu.pso("k_dspark_joint_rnn"),
            markov_logits: gpu.pso("k_dspark_markov_logits"),
            argmax2: gpu.pso("k_dspark_argmax2"),
            top_cand: gpu.pso("k_dspark_top_cand"),
        };

        let clamped_draft = max_draft.clamp(1, block_size - 1);
        eprintln!(
            "[dspark] loaded {} ({:.1} MiB VRAM + {:.1} MiB host markov_w1, kv_cap={}, max_draft={}, softcap={:.1}) in {:.2}s",
            std::path::Path::new(path).file_name().and_then(|s| s.to_str()).unwrap_or(path),
            vram as f64 / (1024.0 * 1024.0),
            w1_bytes.len() as f64 / (1024.0 * 1024.0),
            kv_cap, clamped_draft, softcap, t0.elapsed().as_secs_f64()
        );

        Self {
            block_size, n_vocab, max_draft: clamped_draft, eps, rope_theta, softcap, kv_cap, vram_bytes: vram,
            layers, tok_norm, mask_embd, output_norm, markov_ctx_mix, markov_ctx_norm,
            joint_proj, joint_proj_b, markov_w2, markov_w2_b, markov_w1_host,
            kv, kv_layer_off, inj_cap, ctx_buf, f_rnn_buf, x_buf, x_norm, q_buf, k_buf, v_buf,
            attn_out, attn_part, gate_buf, up_buf, xq_buf, xd_buf, base_logits, step_logits,
            state_buf, markov_buf, amax_val, amax_idx, amax_z, amax_out, amax_prob,
            cand_idx, cand_val, cand_cnt, adaptive,
            psos,
            sync: RefCell::new(DsSyncState {
                seq: None, synced_pos: 0, f_rnn_pos: None, synced_keys: Vec::new(), cal_ema: 0.90, last_probs: Vec::new(),
            }),
        }
    }

    /// Invalidate draft KV synchronization (full wipe on `None`, or detach `seq` while keeping the
    /// resident draft KV history for multi-turn prefix-cache re-attachment on `Some(seq)`).
    pub fn reset(&self, seq: Option<usize>) {
        let mut s = self.sync.borrow_mut();
        if seq.is_none() {
            s.seq = None;
            s.synced_pos = 0;
            s.f_rnn_pos = None;
            s.synced_keys.clear();
            s.last_probs.clear();
        } else if s.seq == seq {
            s.seq = None;
            s.last_probs.clear();
        }
    }

    /// Re-attach DSpark's resident draft KV cache to `seq` after a prefix-cache hit of `prefix_keys`
    /// if the resident KV still holds an exact match for `0..prefix_keys.len()` and the SWA ring
    /// (`DS_SWA_RING = 1056`, window `1025`) has not overwritten any needed window entries.
    ///
    /// When `exact == true` (no suffix prefill will run to refresh `f_rnn`), require an exact length
    /// match with `f_rnn_pos == Some(p0 - 1)` so we never lock DSpark to a sequence that cannot draft.
    pub fn try_reattach(&self, seq: usize, prefix_keys: &[u32], exact: bool) -> bool {
        let p0 = prefix_keys.len();
        if p0 == 0 || p0 >= self.kv_cap {
            return false;
        }
        let mut s = self.sync.borrow_mut();
        if s.seq.is_some() && s.seq != Some(seq) {
            return false;
        }
        if exact {
            if s.synced_keys.len() != p0 || s.f_rnn_pos != Some(p0 - 1) || s.synced_keys != prefix_keys {
                return false;
            }
            s.seq = Some(seq);
            s.synced_pos = p0;
            s.last_probs.clear();
            return true;
        }
        if s.synced_keys.len() < p0 {
            return false;
        }
        // SWA ring buffer holds 1056 slots for a 1025-token window (31 slots of slack). Before the
        // ring wraps (len <= 1056) any prefix truncation is intact; once wrapped, backing up by at
        // most 31 tokens guarantees every SWA entry in `[p0 - 1025 .. p0)` is still intact.
        let slack = DS_SWA_RING - DS_SWA_WINDOW;
        if s.synced_keys.len() > DS_SWA_RING && s.synced_keys.len() - p0 > slack {
            return false;
        }
        if s.synced_keys[..p0] != *prefix_keys {
            return false;
        }
        if p0 < s.synced_keys.len() {
            s.f_rnn_pos = None;
        }
        s.seq = Some(seq);
        s.synced_pos = p0;
        s.synced_keys.truncate(p0);
        s.last_probs.clear();
        true
    }

    /// Feed observed acceptance `(n_proposed, n_accepted)` back into the online probability
    /// calibration EMA so adaptive K self-tunes across prompts, quants, and `--loop-cd`.
    pub fn observe_accept(&self, n_proposed: usize, n_accepted: usize) {
        if !self.adaptive || n_proposed == 0 {
            return;
        }
        let mut s = self.sync.borrow_mut();
        if s.last_probs.is_empty() {
            return;
        }
        let tested = n_proposed.min(s.last_probs.len()).min(n_accepted + 1);
        for i in 0..tested {
            let obs = if i < n_accepted { 1.0f32 } else { 0.0f32 };
            let pred = s.last_probs[i].clamp(0.20, 0.99);
            let ratio = (obs / pred).clamp(0.0, 1.60);
            s.cal_ema = (0.94 * s.cal_ema + 0.06 * ratio).clamp(0.50, 1.35);
        }
        s.last_probs.clear();
    }

    pub fn is_synced(&self, seq: usize, pos: usize) -> bool {
        let s = self.sync.borrow();
        s.seq == Some(seq) && s.synced_pos == pos && pos > 0 && s.f_rnn_pos == Some(pos - 1) && pos + 1 < self.kv_cap
    }

    fn quant_and_mm(
        &self,
        e: &Enc,
        w: &DsWeight,
        x_buf: &Buf,
        in_off: usize,
        ntok: usize,
        n: usize,
        k: usize,
        out_buf: &Buf,
        out_off: usize,
        out_stride: usize,
        res_buf: Option<&Buf>,
    ) {
        if w.ty == T_Q8_0 {
            e.pso(&self.psos.quant_i8);
            e.buf(x_buf, 0, 0);
            e.buf(&self.xq_buf, 0, 1);
            e.buf(&self.xd_buf, 0, 2);
            e.bytes(&DsQuantI8Args { ntok: ntok as u32, k: k as u32, in_off: in_off as u32, pad: 0 }, 3);
            e.dispatch((ntok, k / 32, 1), 32);
        }
        e.pso(&self.psos.mm);
        e.buf(&w.buf, 0, 0);
        e.buf(x_buf, 0, 1);
        e.buf(&self.xq_buf, 0, 2);
        e.buf(&self.xd_buf, 0, 3);
        e.buf(out_buf, 0, 4);
        e.buf(res_buf.unwrap_or(out_buf), 0, 5);
        e.bytes(&DsMmArgs {
            ntok: ntok as u32,
            n: n as u32,
            k: k as u32,
            out_off: out_off as u32,
            out_stride: out_stride as u32,
            add_res: if res_buf.is_some() { 1 } else { 0 },
            res_off: 0,
            wtype: w.ty,
            w_lo: 0,
            w_hi: 0,
            row_bytes: w.row_bytes,
            in_off: in_off as u32,
        }, 6);
        e.dispatch((n.div_ceil(4), ntok.div_ceil(8), 1), 128);
    }

    /// Inject `n_tok` committed target tokens (`p0 .. p0 + n_tok`) from `taps` into DSpark's
    /// 3-layer draft KV cache and update `f_rnn` to position `p0 + n_tok - 1`.
    pub fn inject_taps(&self, gpu: &Gpu, taps: &DsparkTapBuf, seq: usize, p0: usize, n_tok: usize, keys: &[u32]) {
        if n_tok == 0 || p0 + n_tok > self.kv_cap {
            return;
        }
        {
            let mut s = self.sync.borrow_mut();
            if p0 == 0 {
                // Do not hijack DSpark mid-generation from another active sequence.
                if s.seq.is_some() && s.seq != Some(seq) {
                    return;
                }
                s.seq = Some(seq);
                s.synced_pos = 0;
                s.f_rnn_pos = None;
                s.synced_keys.clear();
            } else if s.seq != Some(seq) || s.synced_pos != p0 {
                // Discontiguous or different sequence: cannot extend this KV cache cleanly.
                return;
            }
        }
        assert!(n_tok <= taps.cap,
            "inject_taps n_tok={n_tok} exceeds tap_cap={}", taps.cap);

        let cb = gpu.cmd();
        let e = Enc::new(&cb);

        // 1. Compute `f_rnn` for the last committed token (row `n_tok - 1`) -> `f_rnn_buf`.
        {
            let last_byte_off = (n_tok - 1) * DS_E * 4;
            e.pso(&self.psos.ctx_mix);
            e.buf(&taps.buf, last_byte_off, 0);
            e.buf(&self.markov_ctx_mix, 0, 1);
            e.buf(&self.markov_ctx_norm, 0, 2);
            e.buf(&self.f_rnn_buf, 0, 3);
            e.bytes(&DsCtxMixArgs { ntok: 1, out_off: 0, tap_cap: taps.cap as u32, eps: self.eps }, 4);
            e.dispatch((1, 1, 1), 256);
        }

        // 2. For each slice up to `self.inj_cap` and each of the 3 draft layers:
        //    mix 4 taps -> norm -> wk_ctx / wv_ctx -> k_norm + RoPE + KV write.
        let mut sub0 = 0usize;
        while sub0 < n_tok {
            let sub_n = (n_tok - sub0).min(self.inj_cap);
            let tap_byte_off = sub0 * DS_E * 4;
            for il in 0..DS_LAYERS {
                let l = &self.layers[il];
                e.pso(&self.psos.ctx_mix);
                e.buf(&taps.buf, tap_byte_off, 0);
                e.buf(&l.ctx_mix, 0, 1);
                e.buf(&l.ctx_norm, 0, 2);
                e.buf(&self.ctx_buf, 0, 3);
                e.bytes(&DsCtxMixArgs { ntok: sub_n as u32, out_off: 0, tap_cap: taps.cap as u32, eps: self.eps }, 4);
                e.dispatch((sub_n, 1, 1), 256);

                // Quantize `ctx_buf` once, multiply both `wk_ctx` and `wv_ctx`!
                e.pso(&self.psos.quant_i8);
                e.buf(&self.ctx_buf, 0, 0);
                e.buf(&self.xq_buf, 0, 1);
                e.buf(&self.xd_buf, 0, 2);
                e.bytes(&DsQuantI8Args { ntok: sub_n as u32, k: DS_E as u32, in_off: 0, pad: 0 }, 3);
                e.dispatch((sub_n, DS_E / 32, 1), 32);

                for (w, dst) in [(&l.wk_ctx, &self.k_buf), (&l.wv_ctx, &self.v_buf)] {
                    e.pso(&self.psos.mm);
                    e.buf(&w.buf, 0, 0);
                    e.buf(&self.ctx_buf, 0, 1);
                    e.buf(&self.xq_buf, 0, 2);
                    e.buf(&self.xd_buf, 0, 3);
                    e.buf(dst, 0, 4);
                    e.buf(dst, 0, 5);
                    e.bytes(&DsMmArgs {
                        ntok: sub_n as u32, n: (DS_NKV * DS_HD) as u32, k: DS_E as u32,
                        out_off: 0, out_stride: (DS_NKV * DS_HD) as u32, add_res: 0, res_off: 0,
                        wtype: w.ty, w_lo: 0, w_hi: 0, row_bytes: w.row_bytes, in_off: 0,
                    }, 6);
                    e.dispatch(((DS_NKV * DS_HD).div_ceil(4), sub_n.div_ceil(8), 1), 128);
                }

                e.pso(&self.psos.qk_rope_kv);
                e.buf(&self.k_buf, 0, 0);
                e.buf(&l.attn_k_ctx_norm, 0, 1);
                e.buf(&self.v_buf, 0, 2);
                e.buf(&self.kv, 0, 3);
                e.bytes(&DsQkRopeKvArgs {
                    ntok: sub_n as u32, n_heads: DS_NKV as u32, pos0: (p0 + sub0) as u32, is_kv_write: 1,
                    kv_cap: self.kv_cap as u32, is_swa: if l.is_swa { 1 } else { 0 },
                    kv_layer_off_bytes: self.kv_layer_off[il], eps: self.eps, rope_theta: self.rope_theta,
                    pad0: 0, pad1: 0, pad2: 0,
                }, 4);
                e.dispatch((sub_n, DS_NKV, 1), 128);
            }
            sub0 += sub_n;
        }

        e.end();
        cb.commit();
        // Same FIFO HIP stream: no host sync needed before `draft_block` reads `self.kv` / `self.f_rnn_buf`!

        let mut s = self.sync.borrow_mut();
        s.synced_pos = p0 + n_tok;
        s.f_rnn_pos = Some(p0 + n_tok - 1);
        if keys.len() == n_tok {
            s.synced_keys.extend_from_slice(keys);
        } else {
            s.synced_keys.clear();
        }
    }

    /// Propose `n_draft` (`1..=self.max_draft`) speculative tokens starting at `pos0` given the
    /// last committed/emitted token `anchor_tok` (which sits at position `pos0`, NOT yet in target KV).
    ///
    /// When `temp <= 0.0`, draws greedily on GPU (`DraftDist` = `None`).
    /// When `temp > 0.0`, draws stochastically from top-64 softmax at `1 / temp` and returns the
    /// exact per-slot `DraftDist` for lossless rejection sampling (`verify_rejection_stochastic`).
    pub fn draft_block(
        &self,
        eng: &Engine,
        seq: usize,
        pos0: usize,
        anchor_tok: u32,
        n_draft: usize,
        temp: f32,
        rng_seed: u64,
    ) -> (Vec<u32>, Option<Vec<DraftDist>>) {
        let k_draft = n_draft.min(self.max_draft).min(self.block_size - 1);
        if k_draft == 0 || !self.is_synced(seq, pos0) {
            return (Vec::new(), None);
        }
        let n_blk = 1 + k_draft;
        let gpu = &eng.gpu;

        let greedy = temp <= 0.0;
        self.amax_out.write_range(0, &[anchor_tok]);

        // ------------------------------------------------------------------
        // Phase A (+ all greedy Phase B Markov steps in ONE command buffer!)
        // ------------------------------------------------------------------
        {
            let cb = gpu.cmd();
            let e = Enc::new(&cb);

            // 1. Build input block: [rms_norm(target_embd[anchor], tok_norm), mask_0..mask_{k-1}]
            e.pso(&self.psos.build_inp);
            e.buf(&eng.w, 0, 0);
            e.buf(&self.tok_norm, 0, 1);
            e.buf(&self.mask_embd, 0, 2);
            e.buf(&self.x_buf, 0, 3);
            e.bytes(&DsBuildInpArgs {
                emb_lo: eng.tok_embd.off as u32,
                emb_hi: (eng.tok_embd.off >> 32) as u32,
                row_bytes: eng.tok_embd.row_bytes,
                ty: eng.tok_embd.ty,
                anchor_tok,
                n_blk: n_blk as u32,
                eps: self.eps,
                pad: 0,
            }, 4);
            e.dispatch((n_blk, 1, 1), 256);

            // 2. 3 dense SwiGLU transformer layers
            let attn_scale = 1.0f32 / (DS_HD as f32).sqrt();
            for il in 0..DS_LAYERS {
                let l = &self.layers[il];

                // Pre-attn RMSNorm -> x_norm
                e.pso(&self.psos.rmsnorm);
                e.buf(&self.x_buf, 0, 0);
                e.buf(&l.attn_norm, 0, 1);
                e.buf(&self.x_norm, 0, 2);
                e.buf(&self.x_buf, 0, 3);
                e.bytes(&DsRmsNormArgs { ntok: n_blk as u32, in_off: 0, out_off: 0, has_res: 0, res_off: 0, eps: self.eps }, 4);
                e.dispatch((n_blk, 1, 1), 256);

                // Quantize x_norm once -> Q, K, V
                e.pso(&self.psos.quant_i8);
                e.buf(&self.x_norm, 0, 0);
                e.buf(&self.xq_buf, 0, 1);
                e.buf(&self.xd_buf, 0, 2);
                e.bytes(&DsQuantI8Args { ntok: n_blk as u32, k: DS_E as u32, in_off: 0, pad: 0 }, 3);
                e.dispatch((n_blk, DS_E / 32, 1), 32);

                for (w, dst, n_out) in [
                    (&l.wq, &self.q_buf, DS_NH * DS_HD),
                    (&l.wk, &self.k_buf, DS_NKV * DS_HD),
                    (&l.wv, &self.v_buf, DS_NKV * DS_HD),
                ] {
                    e.pso(&self.psos.mm);
                    e.buf(&w.buf, 0, 0);
                    e.buf(&self.x_norm, 0, 1);
                    e.buf(&self.xq_buf, 0, 2);
                    e.buf(&self.xd_buf, 0, 3);
                    e.buf(dst, 0, 4);
                    e.buf(dst, 0, 5);
                    e.bytes(&DsMmArgs {
                        ntok: n_blk as u32, n: n_out as u32, k: DS_E as u32,
                        out_off: 0, out_stride: n_out as u32, add_res: 0, res_off: 0,
                        wtype: w.ty, w_lo: 0, w_hi: 0, row_bytes: w.row_bytes, in_off: 0,
                    }, 6);
                    e.dispatch((n_out.div_ceil(4), n_blk.div_ceil(8), 1), 128);
                }

                // Per-head Q/K RMSNorm + NeoX RoPE (ephemeral block K/V, not written to KV)
                e.pso(&self.psos.qk_rope_kv);
                e.buf(&self.q_buf, 0, 0);
                e.buf(&l.attn_q_norm, 0, 1);
                e.buf(&self.v_buf, 0, 2);
                e.buf(&self.kv, 0, 3);
                e.bytes(&DsQkRopeKvArgs {
                    ntok: n_blk as u32, n_heads: DS_NH as u32, pos0: pos0 as u32, is_kv_write: 0,
                    kv_cap: self.kv_cap as u32, is_swa: 0, kv_layer_off_bytes: 0,
                    eps: self.eps, rope_theta: self.rope_theta, pad0: 0, pad1: 0, pad2: 0,
                }, 4);
                e.dispatch((n_blk, DS_NH, 1), 128);

                e.pso(&self.psos.qk_rope_kv);
                e.buf(&self.k_buf, 0, 0);
                e.buf(&l.attn_k_norm, 0, 1);
                e.buf(&self.v_buf, 0, 2);
                e.buf(&self.kv, 0, 3);
                e.bytes(&DsQkRopeKvArgs {
                    ntok: n_blk as u32, n_heads: DS_NKV as u32, pos0: pos0 as u32, is_kv_write: 0,
                    kv_cap: self.kv_cap as u32, is_swa: 0, kv_layer_off_bytes: 0,
                    eps: self.eps, rope_theta: self.rope_theta, pad0: 0, pad1: 0, pad2: 0,
                }, 4);
                e.dispatch((n_blk, DS_NKV, 1), 128);

                // Non-causal block attention over [ctx_lo .. pos0) + [0 .. n_blk)
                // GQA-grouped + block-shared + Split-K across context length
                let ctx_lo = if l.is_swa { (pos0 + 1).saturating_sub(DS_SWA_WINDOW) } else { 0 };
                let ctx_n = pos0.saturating_sub(ctx_lo);
                let n_splits = if ctx_n < 128 { 1 } else { (ctx_n / 128).clamp(2, DS_ATTN_MAX_SPLITS) };
                let attn_args = DsAttnArgs {
                    n_blk: n_blk as u32, ctx_lo: ctx_lo as u32, ctx_len: pos0 as u32,
                    is_swa: if l.is_swa { 1 } else { 0 }, kv_layer_off_bytes: self.kv_layer_off[il],
                    scale: attn_scale, n_splits: n_splits as u32, pad1: 0,
                };
                e.pso(&self.psos.attn_p1);
                e.buf(&self.q_buf, 0, 0);
                e.buf(&self.k_buf, 0, 1);
                e.buf(&self.v_buf, 0, 2);
                e.buf(&self.kv, 0, 3);
                e.buf(&self.attn_out, 0, 4);
                e.buf(&self.attn_part, 0, 5);
                e.bytes(&attn_args, 6);
                e.dispatch((n_splits, DS_NKV, 1), n_blk * 32);
                if n_splits > 1 {
                    e.pso(&self.psos.attn_p2);
                    e.buf(&self.attn_part, 0, 0);
                    e.buf(&self.attn_out, 0, 1);
                    e.bytes(&attn_args, 2);
                    e.dispatch((n_blk, DS_NH, 1), 128);
                }

                // Output projection + residual -> x_buf
                self.quant_and_mm(
                    &e, &l.wo, &self.attn_out, 0, n_blk, DS_E, DS_NH * DS_HD,
                    &self.x_buf, 0, DS_E, Some(&self.x_buf),
                );

                // Pre-FFN RMSNorm -> x_norm
                e.pso(&self.psos.rmsnorm);
                e.buf(&self.x_buf, 0, 0);
                e.buf(&l.ffn_norm, 0, 1);
                e.buf(&self.x_norm, 0, 2);
                e.buf(&self.x_buf, 0, 3);
                e.bytes(&DsRmsNormArgs { ntok: n_blk as u32, in_off: 0, out_off: 0, has_res: 0, res_off: 0, eps: self.eps }, 4);
                e.dispatch((n_blk, 1, 1), 256);

                // Quantize x_norm once -> ffn_gate + ffn_up
                e.pso(&self.psos.quant_i8);
                e.buf(&self.x_norm, 0, 0);
                e.buf(&self.xq_buf, 0, 1);
                e.buf(&self.xd_buf, 0, 2);
                e.bytes(&DsQuantI8Args { ntok: n_blk as u32, k: DS_E as u32, in_off: 0, pad: 0 }, 3);
                e.dispatch((n_blk, DS_E / 32, 1), 32);

                if l.ffn_gate.ty == T_Q8_0 && l.ffn_up.ty == T_Q8_0 {
                    e.pso(&self.psos.gate_up_swiglu);
                    e.buf(&l.ffn_gate.buf, 0, 0);
                    e.buf(&l.ffn_up.buf, 0, 1);
                    e.buf(&self.xq_buf, 0, 2);
                    e.buf(&self.xd_buf, 0, 3);
                    e.buf(&self.gate_buf, 0, 4);
                    e.bytes(&DsGateUpArgs {
                        ntok: n_blk as u32, n: DS_FF as u32, k: DS_E as u32, row_bytes: l.ffn_gate.row_bytes,
                    }, 5);
                    e.dispatch((DS_FF.div_ceil(4), n_blk.div_ceil(8), 1), 128);
                } else {
                    for (w, dst) in [(&l.ffn_gate, &self.gate_buf), (&l.ffn_up, &self.up_buf)] {
                        e.pso(&self.psos.mm);
                        e.buf(&w.buf, 0, 0);
                        e.buf(&self.x_norm, 0, 1);
                        e.buf(&self.xq_buf, 0, 2);
                        e.buf(&self.xd_buf, 0, 3);
                        e.buf(dst, 0, 4);
                        e.buf(dst, 0, 5);
                        e.bytes(&DsMmArgs {
                            ntok: n_blk as u32, n: DS_FF as u32, k: DS_E as u32,
                            out_off: 0, out_stride: DS_FF as u32, add_res: 0, res_off: 0,
                            wtype: w.ty, w_lo: 0, w_hi: 0, row_bytes: w.row_bytes, in_off: 0,
                        }, 6);
                        e.dispatch((DS_FF.div_ceil(4), n_blk.div_ceil(8), 1), 128);
                    }
                    // SwiGLU in-place on gate_buf
                    let n_elem = n_blk * DS_FF;
                    e.pso(&self.psos.swiglu);
                    e.buf(&self.gate_buf, 0, 0);
                    e.buf(&self.up_buf, 0, 1);
                    e.bytes(&DsElemArgs { n: n_elem as u32, pad0: 0, pad1: 0, pad2: 0 }, 2);
                    e.dispatch((n_elem.div_ceil(256), 1, 1), 256);
                }

                // FFN down + residual -> x_buf
                self.quant_and_mm(
                    &e, &l.ffn_down, &self.gate_buf, 0, n_blk, DS_E, DS_FF,
                    &self.x_buf, 0, DS_E, Some(&self.x_buf),
                );
            }

            // 3. Final RMSNorm -> x_norm (holds `hidden[0..n_blk]`)
            e.pso(&self.psos.rmsnorm);
            e.buf(&self.x_buf, 0, 0);
            e.buf(&self.output_norm, 0, 1);
            e.buf(&self.x_norm, 0, 2);
            e.buf(&self.x_buf, 0, 3);
            e.bytes(&DsRmsNormArgs { ntok: n_blk as u32, in_off: 0, out_off: 0, has_res: 0, res_off: 0, eps: self.eps }, 4);
            e.dispatch((n_blk, 1, 1), 256);

            // 4. Shared target LM head (`eng.output`) on draft slots `1..n_blk` (skipping anchor slot 0!)
            if eng.output.ty == T_Q8_0 {
                e.pso(&self.psos.quant_i8);
                e.buf(&self.x_norm, 0, 0);
                e.buf(&self.xq_buf, 0, 1);
                e.buf(&self.xd_buf, 0, 2);
                e.bytes(&DsQuantI8Args { ntok: k_draft as u32, k: E as u32, in_off: DS_E as u32, pad: 0 }, 3);
                e.dispatch((k_draft, E / 32, 1), 32);
            }
            e.pso(&self.psos.mm);
            e.buf(&eng.w, 0, 0);
            e.buf(&self.x_norm, 0, 1);
            e.buf(&self.xq_buf, 0, 2);
            e.buf(&self.xd_buf, 0, 3);
            e.buf(&self.base_logits, 0, 4);
            e.buf(&self.base_logits, 0, 5);
            e.bytes(&DsMmArgs {
                ntok: k_draft as u32,
                n: self.n_vocab as u32,
                k: E as u32,
                out_off: 0,
                out_stride: self.n_vocab as u32,
                add_res: 0,
                res_off: 0,
                wtype: eng.output.ty,
                w_lo: eng.output.off as u32,
                w_hi: (eng.output.off >> 32) as u32,
                row_bytes: eng.output.row_bytes,
                in_off: DS_E as u32,
            }, 6);
            e.dispatch((self.n_vocab.div_ceil(4), k_draft.div_ceil(8), 1), 128);

            let nparts = 128u32;
            if greedy {
                // Chain all K greedy Markov steps on GPU with ZERO host-GPU round-trips
                // (persistent markov_logits fuses argmax1 and skips writing step_logits!).
                for i in 0..k_draft {
                    let st_in = &self.state_buf[i & 1];
                    let st_out = &self.state_buf[(i + 1) & 1];
                    e.pso(&self.psos.joint_rnn);
                    e.buf(&self.joint_proj, 0, 0);
                    e.buf(&self.joint_proj_b, 0, 1);
                    e.buf(st_in, 0, 2);
                    e.buf(st_out, 0, 3);
                    e.buf(&self.markov_w1_host, 0, 4);
                    e.buf(&self.x_norm, 0, 5);
                    e.buf(&self.f_rnn_buf, 0, 6);
                    e.buf(&self.markov_buf, 0, 7);
                    e.bytes(&DsJointRnnArgs {
                        hidden_off: ((i + 1) * DS_E) as u32,
                        f_rnn_off: 0,
                        zero_state: if i == 0 { 1 } else { 0 },
                        prev_tok_idx: i as u32,
                        n_vocab: self.n_vocab as u32,
                        pad0: 0, pad1: 0, pad2: 0,
                    }, 8);
                    e.buf(&self.amax_out, 0, 9);
                    e.dispatch((DS_RANK, 1, 1), 32);

                    e.pso(&self.psos.markov_logits);
                    e.buf(&self.markov_w2, 0, 0);
                    e.buf(&self.markov_w2_b, 0, 1);
                    e.buf(&self.markov_buf, 0, 2);
                    e.buf(&self.base_logits, 0, 3);
                    e.buf(&self.step_logits, 0, 4);
                    e.bytes(&DsMarkovLogitsArgs {
                        n_vocab: self.n_vocab as u32,
                        base_off: (i * self.n_vocab) as u32,
                        softcap: self.softcap,
                        write_logits: 0,
                    }, 5);
                    e.buf(&self.amax_val, 0, 6);
                    e.buf(&self.amax_idx, 0, 7);
                    e.buf(&self.amax_z, 0, 8);
                    e.dispatch((nparts as usize, 1, 1), 256);

                    e.pso(&self.psos.argmax2);
                    e.buf(&self.amax_val, 0, 0);
                    e.buf(&self.amax_idx, 0, 1);
                    e.buf(&self.amax_z, 0, 2);
                    e.buf(&self.amax_out, 0, 3);
                    e.buf(&self.amax_prob, 0, 4);
                    e.bytes(&DsArgmaxArgs { n_vocab: self.n_vocab as u32, nparts, out_idx: (i + 1) as u32, pad1: 0 }, 5);
                    e.dispatch((1, 1, 1), 128);
                }
                e.end();
                cb.commit();
                cb.waitUntilCompleted();
                let mut drafts = self.amax_out.read_range::<u32>(4, k_draft);
                if self.adaptive && k_draft > 1 {
                    let probs = self.amax_prob.read_range::<f32>(4, k_draft);
                    let cal = self.sync.borrow().cal_ema;
                    let keep = choose_adaptive_k(&probs, cal);
                    drafts.truncate(keep);
                    self.sync.borrow_mut().last_probs = probs[..keep].to_vec();
                }
                return (drafts, None);
            }

            e.end();
            cb.commit();
        }

        // ------------------------------------------------------------------
        // Phase B (stochastic): Sequential rank-256 Markov RNN + top-64 draw
        // with online adaptive-K early exit (saves remaining Markov + verify!)
        // ------------------------------------------------------------------
        let mut drafts = Vec::with_capacity(k_draft);
        let mut dists = Vec::with_capacity(k_draft);
        let mut slot_probs = Vec::with_capacity(k_draft);
        let mut rng = rng_seed ^ 0x85EB_CA6B_C2B2_AE35;
        let cal = self.sync.borrow().cal_ema;

        let nparts = 128u32;
        let cand_margin = (14.0f32 * temp.max(0.05)).clamp(4.0, 24.0);

        for i in 0..k_draft {
            self.cand_cnt.write_range(0, &[0u32]);
            let cb = gpu.cmd();
            let e = Enc::new(&cb);

            let st_in = &self.state_buf[i & 1];
            let st_out = &self.state_buf[(i + 1) & 1];
            e.pso(&self.psos.joint_rnn);
            e.buf(&self.joint_proj, 0, 0);
            e.buf(&self.joint_proj_b, 0, 1);
            e.buf(st_in, 0, 2);
            e.buf(st_out, 0, 3);
            e.buf(&self.markov_w1_host, 0, 4);
            e.buf(&self.x_norm, 0, 5);
            e.buf(&self.f_rnn_buf, 0, 6);
            e.buf(&self.markov_buf, 0, 7);
            e.bytes(&DsJointRnnArgs {
                hidden_off: ((i + 1) * DS_E) as u32,
                f_rnn_off: 0,
                zero_state: if i == 0 { 1 } else { 0 },
                prev_tok_idx: i as u32,
                n_vocab: self.n_vocab as u32,
                pad0: 0, pad1: 0, pad2: 0,
            }, 8);
            e.buf(&self.amax_out, 0, 9);
            e.dispatch((DS_RANK, 1, 1), 32);

            e.pso(&self.psos.markov_logits);
            e.buf(&self.markov_w2, 0, 0);
            e.buf(&self.markov_w2_b, 0, 1);
            e.buf(&self.markov_buf, 0, 2);
            e.buf(&self.base_logits, 0, 3);
            e.buf(&self.step_logits, 0, 4);
            e.bytes(&DsMarkovLogitsArgs {
                n_vocab: self.n_vocab as u32,
                base_off: (i * self.n_vocab) as u32,
                softcap: self.softcap,
                write_logits: 1,
            }, 5);
            e.buf(&self.amax_val, 0, 6);
            e.buf(&self.amax_idx, 0, 7);
            e.buf(&self.amax_z, 0, 8);
            e.dispatch((nparts as usize, 1, 1), 256);

            e.pso(&self.psos.argmax2);
            e.buf(&self.amax_val, 0, 0);
            e.buf(&self.amax_idx, 0, 1);
            e.buf(&self.amax_z, 0, 2);
            e.buf(&self.amax_out, 0, 3);
            e.buf(&self.amax_prob, 0, 4);
            e.bytes(&DsArgmaxArgs { n_vocab: self.n_vocab as u32, nparts, out_idx: (i + 1) as u32, pad1: 0 }, 5);
            e.dispatch((1, 1, 1), 128);

            e.pso(&self.psos.top_cand);
            e.buf(&self.step_logits, 0, 0);
            e.buf(&self.amax_val, 0, 1);
            e.buf(&self.cand_idx, 0, 2);
            e.buf(&self.cand_val, 0, 3);
            e.buf(&self.cand_cnt, 0, 4);
            e.bytes(&DsTopCandArgs {
                n_vocab: self.n_vocab as u32,
                max_out: DS_TOP_CAND_MAX as u32,
                margin: cand_margin,
                pad: 0,
            }, 5);
            e.dispatch((nparts as usize, 1, 1), 256);

            e.end();
            cb.commit();
            cb.waitUntilCompleted();
            let cnt = self.cand_cnt.read_range::<u32>(0, 1)[0] as usize;
            let (tok, dist) = if cnt >= 1 && cnt <= DS_TOP_CAND_MAX {
                let cidx = self.cand_idx.read_range::<u32>(0, cnt);
                let cval = self.cand_val.read_range::<f32>(0, cnt);
                sample_top64_from_cands(&cidx, &cval, temp, &mut rng)
            } else {
                let lg = self.step_logits.read_range::<f32>(0, self.n_vocab);
                sample_top64_dist(&lg, temp, &mut rng)
            };
            let p_slot = dist.probs.first().map_or(0.0, |&(_, p)| p.clamp(0.05, 1.0).powf(0.25));
            drafts.push(tok);
            dists.push(dist);
            slot_probs.push(p_slot);
            if self.adaptive && i + 1 < k_draft {
                let mut probe = slot_probs.clone();
                probe.push(0.95);
                if choose_adaptive_k(&probe, cal) <= slot_probs.len() {
                    break;
                }
            }
            if i + 1 < k_draft {
                self.amax_out.write_range((i + 1) * 4, &[tok]);
            }
        }
        if self.adaptive && drafts.len() > 1 {
            let keep = choose_adaptive_k(&slot_probs, cal);
            drafts.truncate(keep);
            dists.truncate(keep);
            slot_probs.truncate(keep);
        }
        if self.adaptive {
            self.sync.borrow_mut().last_probs = slot_probs;
        }
        (drafts, Some(dists))
    }
}

/// Choose optimal draft count `k* in 1..=probs.len()` maximizing expected `tok / ms` against
/// Inkling-2-Mini's sparse 8-of-128 MoE verify cost curve (`T(k) = draft + base_ver + k * per_tok`).
pub fn choose_adaptive_k(probs: &[f32], cal: f32) -> usize {
    if probs.is_empty() {
        return 0;
    }
    // Empirically calibrated to RX 6800 verify scaling (`K=1..6 -> 24..44 ms` incl. 3.2 ms draft).
    const T_FIXED: f32 = 20.5;
    const T_PER_K: f32 = 3.6;
    let mut cum = 1.0f32;
    let mut exp_tok = 1.0f32;
    let mut best_k = 1usize;
    let mut best_tps = 0.0f32;
    for (idx, &p) in probs.iter().enumerate() {
        let k = idx + 1;
        let pk = (p * cal).clamp(0.05, 0.98);
        cum *= pk;
        exp_tok += cum;
        let tps = exp_tok / (T_FIXED + T_PER_K * (k as f32));
        if tps > best_tps {
            best_tps = tps;
            best_k = k;
        }
    }
    best_k
}

fn next_u01(rng: &mut u64) -> f64 {
    *rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let x = *rng;
    let z = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
}

/// Top-64 temperature softmax draw from pre-filtered GPU `(id, val)` candidates.
fn sample_top64_from_cands(cidx: &[u32], cval: &[f32], temp: f32, rng: &mut u64) -> (u32, DraftDist) {
    const K: usize = 64;
    let mut top: Vec<(u32, f32)> = cidx.iter().copied().zip(cval.iter().copied()).collect();
    top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    top.truncate(K);
    let inv_t = 1.0f32 / temp.max(1e-5);
    let max_l = top[0].1;
    let mut probs = Vec::with_capacity(top.len());
    let mut sum = 0.0f64;
    for &(id, v) in &top {
        let p = (((v - max_l) * inv_t) as f64).exp();
        probs.push((id, p as f32));
        sum += p;
    }
    let inv_s = (1.0 / sum) as f32;
    for (_, p) in &mut probs {
        *p *= inv_s;
    }
    let u = next_u01(rng) as f32;
    let mut cdf = 0.0f32;
    let mut chosen = probs[0].0;
    for &(id, p) in &probs {
        cdf += p;
        if u < cdf {
            chosen = id;
            break;
        }
    }
    (chosen, DraftDist { probs })
}

/// Top-64 temperature softmax draw matching DSpark's `draw()` (exact `q` for lossless rejection sampling).
fn sample_top64_dist(logits: &[f32], temp: f32, rng: &mut u64) -> (u32, DraftDist) {
    const K: usize = 64;
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(K + 1);
    let mut min_v = f32::NEG_INFINITY;
    let mut min_i = 0usize;
    for (id, &v) in logits.iter().enumerate() {
        if top.len() < K {
            top.push((id as u32, v));
            if top.len() == K {
                min_i = 0;
                min_v = top[0].1;
                for (j, &(_, tv)) in top.iter().enumerate().skip(1) {
                    if tv < min_v { min_v = tv; min_i = j; }
                }
            }
        } else if v > min_v {
            top[min_i] = (id as u32, v);
            min_i = 0;
            min_v = top[0].1;
            for (j, &(_, tv)) in top.iter().enumerate().skip(1) {
                if tv < min_v { min_v = tv; min_i = j; }
            }
        }
    }
    top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let inv_t = 1.0f32 / temp.max(1e-5);
    let max_l = top[0].1;
    let mut probs = Vec::with_capacity(top.len());
    let mut sum = 0.0f64;
    for &(id, v) in &top {
        let p = (((v - max_l) * inv_t) as f64).exp();
        probs.push((id, p as f32));
        sum += p;
    }
    let inv_s = (1.0 / sum) as f32;
    for (_, p) in &mut probs {
        *p *= inv_s;
    }
    let u = next_u01(rng) as f32;
    let mut cdf = 0.0f32;
    let mut chosen = probs[0].0;
    for &(id, p) in &probs {
        cdf += p;
        if u < cdf {
            chosen = id;
            break;
        }
    }
    (chosen, DraftDist { probs })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_k_shrinks_on_high_entropy_and_expands_on_code() {
        // High-entropy thinking prose: low confidence -> shrink to K=1..2
        assert_eq!(choose_adaptive_k(&[0.35, 0.25, 0.20, 0.15, 0.10], 0.90), 1);
        assert_eq!(choose_adaptive_k(&[0.65, 0.45, 0.20, 0.15, 0.10], 0.90), 2);
        // High-confidence code / JSON: expand to full K=5
        assert_eq!(choose_adaptive_k(&[0.95, 0.92, 0.90, 0.88, 0.85], 0.95), 5);
        // Drops immediately after a cliff
        assert_eq!(choose_adaptive_k(&[0.95, 0.92, 0.15, 0.90, 0.90], 0.95), 2);
    }
}
