//! `.qualia` (`QUALIA02`) — non-destructive weight-space, parameter-buffer, gated-bias,
//! low-rank, and logit-steering cartridge format.
//!
//! Binary layout (little-endian, 56-byte header matching `ref/research/neon/colab_g4/qualia_pack.py`):
//!   [0..8]   magic        = b"QUALIA02"
//!   [8..12]  version      = 2u32
//!   [12..16] flags        = 0u32
//!   [16..20] n_ternary    = u32
//!   [20..24] n_gain       = u32
//!   [24..28] n_bias       = u32
//!   [28..32] n_pb         = u32
//!   [32..36] n_gate       = u32
//!   [36..40] n_ctrlscale  = u32
//!   [40..44] n_lowrank    = u32
//!   [44..48] n_logit      = u32
//!   [48..52] meta_len     = u32
//!   [52..56] reserved     = 0u32
//!
//! Sections in fixed order: TERNARY -> GAIN -> BIAS -> PB -> GATE -> CTRLSCALE -> LOWRANK ->
//! LOGIT (prefixed with u32 count) -> META (UTF-8 JSON).

use std::fs;
use std::path::Path;

use crate::gguf::{T_BF16, T_F16, T_IQ4_NL, T_IQ4_XS, T_Q4_K, T_Q5_0, T_Q6_K, T_Q8_0};
use crate::hip::{Buf, Gpu};
use crate::kvrec::{f16_to_f32, f32_to_f16_bits};

pub const QUALIA_MAGIC: &[u8; 8] = b"QUALIA02";
pub const QUALIA_VERSION: u32 = 2;
/// Bias flag bit 0: apply only to tokens inside `<|content_thinking|>`.
pub const BIAS_FLAG_THINK_ONLY: u8 = 0x01;
/// Bias flag bit 1: skip during `--loop-cd` contrast tail pass.
pub const BIAS_FLAG_NO_CD_TAIL: u8 = 0x02;
/// Bias flags bits 2..3: controller index (`0=q, 1=k, 2=v, 3=ffn`) for `BiasTarget::CtrlLatent`.
pub const BIAS_CTRL_SHIFT: u8 = 2;
/// Sentinel `gate_id` meaning unconditional (not gated by a `GATE` record).
pub const NO_GATE: u16 = 0xFFFF;
/// Maximum supported low-rank rank `r` (fits in shared memory `tmp[64]` in `k_lowrank_add_f32`).
pub const MAX_LOWRANK_R: u8 = 64;
/// Inkling-2-Mini embedding dimension (used for `LOWRANK` payload validation).
pub const QUALIA_E: usize = 2304;
/// Number of logical layer executions (6 prelude + 3*12 loop + 6 coda).
pub const N_EXEC: usize = 48;

/// Map `(phys_layer, pass)` to logical execution index `0..48`.
#[inline]
pub fn exec_of(layer: usize, pass: usize) -> usize {
    if layer < 6 {
        layer
    } else if layer < 18 {
        match pass {
            0 => layer,
            1 => 18 + (layer - 6),
            _ => 30 + (layer - 6),
        }
    } else {
        24 + layer // 18..24 -> 42..48
    }
}

/// Map logical execution index `0..48` to `(phys_layer, pass)`.
#[inline]
pub fn exec_to_layer_pass(exec: usize) -> (usize, usize) {
    if exec < 6 {
        (exec, 0)
    } else if exec < 18 {
        (exec, 0)
    } else if exec < 30 {
        (6 + exec - 18, 1)
    } else if exec < 42 {
        (6 + exec - 30, 2)
    } else {
        (exec - 24, 0)
    }
}

/// Map `(phys_layer, slot)` (`slot` in `0..48` as used in `Engine`) to logical execution index `0..48`.
#[inline]
pub fn slot_to_pass(slot: usize) -> usize {
    if slot < 24 {
        0
    } else {
        1 + (slot - 24) / 12
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TernaryTarget {
    MoeUp = 0,
    MoeGate = 1,
    MoeDown = 2,
    AttnQ = 3,
    AttnO = 4,
    AttnGate = 5,
    AttnK = 6,
    AttnV = 7,
    AttnSink = 8,
    AttnRel = 9,
    KConvProj = 10,
    VConvProj = 11,
    CtrlDown = 12,
    CtrlGain = 13,
    CtrlForget = 14,
    MsgQuery = 15,
}

impl TernaryTarget {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::MoeUp),
            1 => Ok(Self::MoeGate),
            2 => Ok(Self::MoeDown),
            3 => Ok(Self::AttnQ),
            4 => Ok(Self::AttnO),
            5 => Ok(Self::AttnGate),
            6 => Ok(Self::AttnK),
            7 => Ok(Self::AttnV),
            8 => Ok(Self::AttnSink),
            9 => Ok(Self::AttnRel),
            10 => Ok(Self::KConvProj),
            11 => Ok(Self::VConvProj),
            12 => Ok(Self::CtrlDown),
            13 => Ok(Self::CtrlGain),
            14 => Ok(Self::CtrlForget),
            15 => Ok(Self::MsgQuery),
            _ => Err(format!("unknown .qualia weight target {v}")),
        }
    }
}

#[repr(i8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TernaryOp {
    Flip = -1,
    Zero = 0,
    Keep = 1,
}

impl TernaryOp {
    pub fn from_i8(v: i8) -> Result<Self, String> {
        match v {
            -1 => Ok(Self::Flip),
            0 => Ok(Self::Zero),
            1 => Ok(Self::Keep),
            _ => Err(format!("invalid .qualia ternary op {v} (expected -1, 0, or +1)")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TernaryEdit {
    pub layer: u8,
    pub target: TernaryTarget,
    pub expert: u16,
    pub index: u16,
    pub op: TernaryOp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GainEdit {
    pub layer: u8,
    pub target: TernaryTarget,
    pub expert: u16,
    pub index: u16,
    /// IEEE-754 fp16 raw bits (`1.0 == 0x3C00` is a no-op).
    pub scale_f16: u16,
}

impl GainEdit {
    #[inline]
    pub fn scale(&self) -> f32 {
        f16_to_f32(self.scale_f16)
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BiasTarget {
    PostAttn = 0,
    PostFfn = 1,
    AttnGatePre = 2,
    CtrlLatent = 3,
    RouterLogit = 4,
    MixIn = 5,
}

impl BiasTarget {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::PostAttn),
            1 => Ok(Self::PostFfn),
            2 => Ok(Self::AttnGatePre),
            3 => Ok(Self::CtrlLatent),
            4 => Ok(Self::RouterLogit),
            5 => Ok(Self::MixIn),
            _ => Err(format!("unknown .qualia bias target {v}")),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BiasEdit {
    pub layer: u8,
    pub pass_mask: u8,
    pub target: BiasTarget,
    pub flags: u8,
    pub gate_id: u16,
    pub scale: f32,
    pub data: Vec<f32>,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PbKind {
    ExpBias = 0,
    AttnNorm = 1,
    QInpNorm = 2,
    KInpNorm = 3,
    VInpNorm = 4,
    FfnNorm = 5,
    AttnResQuery = 6,
    FfnResQuery = 7,
    OutputResQuery = 8,
    QClip = 9,
    RelClip = 10,
    RelBiasTable = 11,
    KConv = 12,
    VConv = 13,
    AttnPostConv = 14,
    FfnPostConv = 15,
    CtrlDown = 16,
    CtrlGain = 17,
    CtrlForget = 18,
    MsgQuery = 19,
}

impl PbKind {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::ExpBias),
            1 => Ok(Self::AttnNorm),
            2 => Ok(Self::QInpNorm),
            3 => Ok(Self::KInpNorm),
            4 => Ok(Self::VInpNorm),
            5 => Ok(Self::FfnNorm),
            6 => Ok(Self::AttnResQuery),
            7 => Ok(Self::FfnResQuery),
            8 => Ok(Self::OutputResQuery),
            9 => Ok(Self::QClip),
            10 => Ok(Self::RelClip),
            11 => Ok(Self::RelBiasTable),
            12 => Ok(Self::KConv),
            13 => Ok(Self::VConv),
            14 => Ok(Self::AttnPostConv),
            15 => Ok(Self::FfnPostConv),
            16 => Ok(Self::CtrlDown),
            17 => Ok(Self::CtrlGain),
            18 => Ok(Self::CtrlForget),
            19 => Ok(Self::MsgQuery),
            _ => Err(format!("unknown .qualia PB kind {v}")),
        }
    }

    /// True if stored as IEEE-754 fp16 elements in `PB`, false if stored as fp32.
    #[inline]
    pub fn is_f16(self) -> bool {
        matches!(self, Self::CtrlDown | Self::CtrlGain | Self::CtrlForget)
    }

    /// Valid element count for `(self, layer)` in Inkling-2-Mini's `PB` buffer (0 if absent on `layer`).
    pub fn elem_count(self, layer: u8) -> usize {
        let l = layer as usize;
        let is_full = l % 6 == 5;
        let is_loop = (6..18).contains(&l);
        match self {
            Self::OutputResQuery => QUALIA_E,
            _ if l >= 24 => 0,
            Self::ExpBias => 128,
            Self::AttnNorm => if is_full { 0 } else { QUALIA_E },
            Self::QInpNorm | Self::KInpNorm | Self::VInpNorm => if is_full { QUALIA_E } else { 0 },
            Self::FfnNorm | Self::FfnResQuery => QUALIA_E,
            Self::AttnResQuery => if l == 0 { 0 } else if is_full { 3 * QUALIA_E } else { QUALIA_E },
            Self::QClip => 24 * 128,
            Self::RelClip => 24 * 16,
            Self::RelBiasTable => 1024 * 16,
            Self::KConv | Self::VConv => 8 * 128 * 4,
            Self::AttnPostConv | Self::FfnPostConv => QUALIA_E * 4,
            Self::CtrlDown => if is_loop { 4 * 64 * 2 * QUALIA_E } else { 0 },
            Self::CtrlGain | Self::CtrlForget => if is_loop { 4 * QUALIA_E * 64 } else { 0 },
            Self::MsgQuery => if is_loop { 4 * QUALIA_E } else { 0 },
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PbOp {
    Add = 0,
    Scale = 1,
}

impl PbOp {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Add),
            1 => Ok(Self::Scale),
            _ => Err(format!("unknown .qualia PB op {v}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PbEdit {
    pub kind: PbKind,
    pub layer: u8,
    pub op: PbOp,
    pub idx: u32,
    pub value: f32,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateKind {
    Think = 0,
    RouteSoft = 1,
    CtrlProbe = 2,
    ResProbe = 3,
    MixWeight = 4,
}

impl GateKind {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Think),
            1 => Ok(Self::RouteSoft),
            2 => Ok(Self::CtrlProbe),
            3 => Ok(Self::ResProbe),
            4 => Ok(Self::MixWeight),
            _ => Err(format!("unknown .qualia gate kind {v}")),
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateCombine {
    And = 0,
    Or = 1,
}

impl GateCombine {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::And),
            1 => Ok(Self::Or),
            _ => Err(format!("unknown .qualia gate combine {v}")),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum GateParams {
    Think,
    /// `(expert_id, theta, gamma)` tuples.
    RouteSoft(Vec<(u16, f32, f32)>),
    /// Linear probe `sigmoid(gamma * (dot(w, x) - theta))`.
    Probe { w: Vec<f32>, theta: f32, gamma: f32 },
    MixWeight,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Gate {
    pub kind: GateKind,
    pub combine: GateCombine,
    pub exec: u8,
    /// For `CtrlProbe`: bits 0..2 select controller index (`0=q, 1=k, 2=v, 3=ffn`).
    /// For `ResProbe`: bit 0 = `0` for PostAttn, `1` for PostFfn.
    pub flags: u16,
    pub params: GateParams,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CtrlScale {
    pub layer: u8,
    pub ctrl: u8,
    pub pass_mask: u8,
    pub kappa: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LowRank {
    pub layer: u8,
    pub pass_mask: u8,
    pub target: BiasTarget,
    pub gate_id: u16,
    pub r: u8,
    /// `[r * E]` row-major f32.
    pub a: Vec<f32>,
    /// `[r * E]` row-major f32.
    pub b: Vec<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogitBias {
    pub tok: u32,
    pub delta: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct QualiaFile {
    pub ternary: Vec<TernaryEdit>,
    pub gains: Vec<GainEdit>,
    pub biases: Vec<BiasEdit>,
    pub pbs: Vec<PbEdit>,
    pub gates: Vec<Gate>,
    pub ctrlscales: Vec<CtrlScale>,
    pub lowranks: Vec<LowRank>,
    pub logits: Vec<LogitBias>,
    pub meta: String,
}

impl QualiaFile {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let bytes = fs::read(path.as_ref())
            .map_err(|e| format!("read {}: {e}", path.as_ref().display()))?;
        Self::from_bytes(&bytes)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let bytes = self.to_bytes();
        fs::write(path.as_ref(), &bytes)
            .map_err(|e| format!("write {}: {e}", path.as_ref().display()))
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        if b.len() < 56 {
            return Err(format!(".qualia file truncated ({} B < 56 B QUALIA02 header)", b.len()));
        }
        if &b[0..8] != QUALIA_MAGIC {
            return Err(format!("invalid .qualia magic {:?} (expected QUALIA02)", &b[0..8]));
        }
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let f32_at = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let u16_at = |o: usize| u16::from_le_bytes([b[o], b[o + 1]]);
        let version = u32_at(8);
        if version != QUALIA_VERSION {
            return Err(format!("unsupported .qualia version {version} (expected {QUALIA_VERSION})"));
        }
        let n_ternary = u32_at(16) as usize;
        let n_gain = u32_at(20) as usize;
        let n_bias = u32_at(24) as usize;
        let n_pb = u32_at(28) as usize;
        let n_gate = u32_at(32) as usize;
        let n_ctrlscale = u32_at(36) as usize;
        let n_lowrank = u32_at(40) as usize;
        let n_logit_hdr = u32_at(44) as usize;
        let meta_len = u32_at(48) as usize;

        let mut off = 56usize;
        let need = |off: usize, n: usize, label: &str| -> Result<(), String> {
            if off.checked_add(n).is_none_or(|end| end > b.len()) {
                Err(format!(".qualia truncated in {label}"))
            } else {
                Ok(())
            }
        };

        // 1. TERNARY (8 B each)
        need(off, n_ternary.checked_mul(8).ok_or("n_ternary overflow")?, "ternary")?;
        let mut ternary = Vec::with_capacity(n_ternary);
        for _ in 0..n_ternary {
            ternary.push(TernaryEdit {
                layer: b[off],
                target: TernaryTarget::from_u8(b[off + 1])?,
                expert: u16_at(off + 2),
                index: u16_at(off + 4),
                op: TernaryOp::from_i8(b[off + 6] as i8)?,
            });
            off += 8;
        }

        // 2. GAIN (8 B each: layer u8, target u8, expert u16, index u16, scale_f16 u16)
        need(off, n_gain.checked_mul(8).ok_or("n_gain overflow")?, "gain")?;
        let mut gains = Vec::with_capacity(n_gain);
        for _ in 0..n_gain {
            gains.push(GainEdit {
                layer: b[off],
                target: TernaryTarget::from_u8(b[off + 1])?,
                expert: u16_at(off + 2),
                index: u16_at(off + 4),
                scale_f16: u16_at(off + 6),
            });
            off += 8;
        }

        // 3. BIAS (16 B header + dim*4 B payload)
        let max_bias = (b.len().saturating_sub(off)) / 16;
        if n_bias > max_bias {
            return Err(format!(".qualia n_bias={n_bias} exceeds remaining bytes"));
        }
        let mut biases = Vec::with_capacity(n_bias);
        for _ in 0..n_bias {
            need(off, 16, "bias header")?;
            let layer = b[off];
            if layer as usize >= 24 {
                return Err(format!(".qualia bias layer {layer} >= 24"));
            }
            let pass_mask = b[off + 1];
            let target = BiasTarget::from_u8(b[off + 2])?;
            let flags = b[off + 3];
            let gate_id = u16_at(off + 4);
            let scale = f32_at(off + 8);
            let dim = u32_at(off + 12) as usize;
            off += 16;
            match target {
                BiasTarget::PostAttn | BiasTarget::PostFfn | BiasTarget::MixIn => {
                    if dim != QUALIA_E {
                        return Err(format!(".qualia residual bias dim {dim} != {QUALIA_E}"));
                    }
                }
                BiasTarget::AttnGatePre => {
                    if dim != 24 && dim != 3072 {
                        return Err(format!(".qualia AttnGatePre bias dim {dim} not in {{24, 3072}}"));
                    }
                }
                BiasTarget::CtrlLatent => {
                    if dim != 64 {
                        return Err(format!(".qualia CtrlLatent bias dim {dim} != 64"));
                    }
                }
                BiasTarget::RouterLogit => {
                    if dim != 128 {
                        return Err(format!(".qualia RouterLogit bias dim {dim} != 128"));
                    }
                }
            }
            let d_bytes = dim.checked_mul(4).ok_or("bias dim overflow")?;
            need(off, d_bytes, "bias payload")?;
            let mut data = Vec::with_capacity(dim);
            for i in 0..dim {
                data.push(f32_at(off + i * 4));
            }
            off += d_bytes;
            biases.push(BiasEdit { layer, pass_mask, target, flags, gate_id, scale, data });
        }

        // 4. PB (12 B each)
        need(off, n_pb.checked_mul(12).ok_or("n_pb overflow")?, "pb")?;
        let mut pbs = Vec::with_capacity(n_pb);
        for _ in 0..n_pb {
            let kind = PbKind::from_u8(b[off])?;
            let layer = b[off + 1];
            let op = PbOp::from_u8(b[off + 2])?;
            let idx = u32_at(off + 4);
            let value = f32_at(off + 8);
            let max_elems = kind.elem_count(layer);
            if max_elems == 0 || (idx as usize) >= max_elems {
                return Err(format!(
                    ".qualia PB {:?} layer={layer} idx={idx} out of bounds (valid len={max_elems})",
                    kind
                ));
            }
            pbs.push(PbEdit { kind, layer, op, idx, value });
            off += 12;
        }

        // 5. GATE (12 B header + kind-specific payload)
        let max_gate = (b.len().saturating_sub(off)) / 12;
        if n_gate > max_gate {
            return Err(format!(".qualia n_gate={n_gate} exceeds remaining bytes"));
        }
        let mut gates = Vec::with_capacity(n_gate);
        for _ in 0..n_gate {
            need(off, 12, "gate header")?;
            let kind = GateKind::from_u8(b[off])?;
            let combine = GateCombine::from_u8(b[off + 1])?;
            let exec = b[off + 2];
            if (exec as usize) >= N_EXEC {
                return Err(format!(".qualia gate exec {exec} >= {N_EXEC}"));
            }
            let n = u32_at(off + 4) as usize;
            let flags = u16_at(off + 8);
            off += 12;
            let params = match kind {
                GateKind::Think => GateParams::Think,
                GateKind::MixWeight => GateParams::MixWeight,
                GateKind::RouteSoft => {
                    need(off, n.checked_mul(10).ok_or("gate route_soft overflow")?, "gate route_soft")?;
                    let mut exps = Vec::with_capacity(n);
                    for _ in 0..n {
                        let e = u16_at(off);
                        if e >= 128 {
                            return Err(format!(".qualia RouteSoft expert id {e} >= 128"));
                        }
                        let theta = f32_at(off + 2);
                        let gamma = f32_at(off + 6);
                        off += 10;
                        exps.push((e, theta, gamma));
                    }
                    GateParams::RouteSoft(exps)
                }
                GateKind::CtrlProbe | GateKind::ResProbe => {
                    need(off, 12, "gate probe header")?;
                    let dim = u32_at(off) as usize;
                    let theta = f32_at(off + 4);
                    let gamma = f32_at(off + 8);
                    off += 12;
                    let expect_dim = if kind == GateKind::CtrlProbe { 64 } else { QUALIA_E };
                    if dim != expect_dim {
                        return Err(format!(".qualia {:?} dim {dim} != {expect_dim}", kind));
                    }
                    need(off, dim * 4, "gate probe payload")?;
                    let mut w = Vec::with_capacity(dim);
                    for i in 0..dim {
                        w.push(f32_at(off + i * 4));
                    }
                    off += dim * 4;
                    GateParams::Probe { w, theta, gamma }
                }
            };
            gates.push(Gate { kind, combine, exec, flags, params });
        }

        // 6. CTRLSCALE (8 B each)
        need(off, n_ctrlscale.checked_mul(8).ok_or("n_ctrlscale overflow")?, "ctrlscale")?;
        let mut ctrlscales = Vec::with_capacity(n_ctrlscale);
        for _ in 0..n_ctrlscale {
            let layer = b[off];
            let ctrl = b[off + 1];
            if !(6..18).contains(&(layer as usize)) || ctrl >= 4 {
                return Err(format!(".qualia ctrlscale invalid layer={layer} ctrl={ctrl}"));
            }
            ctrlscales.push(CtrlScale {
                layer,
                ctrl,
                pass_mask: b[off + 2],
                kappa: f32_at(off + 4),
            });
            off += 8;
        }

        // 7. LOWRANK (8 B header + 2*r*E*4 B)
        let min_lr = 8 + QUALIA_E * 8;
        let max_lr = (b.len().saturating_sub(off)) / min_lr;
        if n_lowrank > max_lr {
            return Err(format!(".qualia n_lowrank={n_lowrank} exceeds remaining bytes"));
        }
        let mut lowranks = Vec::with_capacity(n_lowrank);
        for _ in 0..n_lowrank {
            need(off, 8, "lowrank header")?;
            let layer = b[off];
            if layer as usize >= 24 {
                return Err(format!(".qualia lowrank layer {layer} >= 24"));
            }
            let pass_mask = b[off + 1];
            let target = BiasTarget::from_u8(b[off + 2])?;
            let r = b[off + 3];
            let gate_id = u16_at(off + 4);
            off += 8;
            if r == 0 || r > MAX_LOWRANK_R {
                return Err(format!(".qualia lowrank r={r} out of 1..={MAX_LOWRANK_R}"));
            }
            let n_vals = (r as usize) * QUALIA_E;
            need(off, n_vals * 8, "lowrank payload")?;
            let mut a = Vec::with_capacity(n_vals);
            for i in 0..n_vals {
                a.push(f32_at(off + i * 4));
            }
            off += n_vals * 4;
            let mut bmat = Vec::with_capacity(n_vals);
            for i in 0..n_vals {
                bmat.push(f32_at(off + i * 4));
            }
            off += n_vals * 4;
            lowranks.push(LowRank { layer, pass_mask, target, gate_id, r, a, b: bmat });
        }

        // 8. LOGIT (4 B count + n*8 B)
        need(off, 4, "logit count")?;
        let n_logit = u32_at(off) as usize;
        off += 4;
        if n_logit != n_logit_hdr {
            return Err(format!(".qualia logit count mismatch: header {n_logit_hdr} != section {n_logit}"));
        }
        need(off, n_logit.checked_mul(8).ok_or("n_logit overflow")?, "logit payload")?;
        let mut logits = Vec::with_capacity(n_logit);
        for _ in 0..n_logit {
            logits.push(LogitBias { tok: u32_at(off), delta: f32_at(off + 4) });
            off += 8;
        }

        // Validate referenced gate_ids exist.
        for bi in &biases {
            if bi.gate_id != NO_GATE && (bi.gate_id as usize) >= gates.len() {
                return Err(format!(".qualia bias references missing gate_id {} (have {})", bi.gate_id, gates.len()));
            }
        }
        for lr in &lowranks {
            if lr.gate_id != NO_GATE && (lr.gate_id as usize) >= gates.len() {
                return Err(format!(".qualia lowrank references missing gate_id {} (have {})", lr.gate_id, gates.len()));
            }
        }

        // 9. META
        need(off, meta_len, "metadata")?;
        let meta = String::from_utf8(b[off..off + meta_len].to_vec())
            .map_err(|e| format!(".qualia invalid UTF-8 metadata: {e}"))?;

        Ok(Self { ternary, gains, biases, pbs, gates, ctrlscales, lowranks, logits, meta })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(QUALIA_MAGIC);
        out.extend_from_slice(&QUALIA_VERSION.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(self.ternary.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.gains.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.biases.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.pbs.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.gates.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.ctrlscales.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.lowranks.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.logits.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.meta.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());

        for t in &self.ternary {
            out.push(t.layer);
            out.push(t.target as u8);
            out.extend_from_slice(&t.expert.to_le_bytes());
            out.extend_from_slice(&t.index.to_le_bytes());
            out.push(t.op as i8 as u8);
            out.push(0);
        }
        for g in &self.gains {
            out.push(g.layer);
            out.push(g.target as u8);
            out.extend_from_slice(&g.expert.to_le_bytes());
            out.extend_from_slice(&g.index.to_le_bytes());
            out.extend_from_slice(&g.scale_f16.to_le_bytes());
        }
        for bi in &self.biases {
            out.push(bi.layer);
            out.push(bi.pass_mask);
            out.push(bi.target as u8);
            out.push(bi.flags);
            out.extend_from_slice(&bi.gate_id.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&bi.scale.to_le_bytes());
            out.extend_from_slice(&(bi.data.len() as u32).to_le_bytes());
            for &v in &bi.data {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        for p in &self.pbs {
            out.push(p.kind as u8);
            out.push(p.layer);
            out.push(p.op as u8);
            out.push(0);
            out.extend_from_slice(&p.idx.to_le_bytes());
            out.extend_from_slice(&p.value.to_le_bytes());
        }
        for g in &self.gates {
            let n = match &g.params {
                GateParams::RouteSoft(v) => v.len() as u32,
                _ => 0,
            };
            out.push(g.kind as u8);
            out.push(g.combine as u8);
            out.push(g.exec);
            out.push(0);
            out.extend_from_slice(&n.to_le_bytes());
            out.extend_from_slice(&g.flags.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            match &g.params {
                GateParams::Think | GateParams::MixWeight => {}
                GateParams::RouteSoft(exps) => {
                    for &(e, theta, gamma) in exps {
                        out.extend_from_slice(&e.to_le_bytes());
                        out.extend_from_slice(&theta.to_le_bytes());
                        out.extend_from_slice(&gamma.to_le_bytes());
                    }
                }
                GateParams::Probe { w, theta, gamma } => {
                    out.extend_from_slice(&(w.len() as u32).to_le_bytes());
                    out.extend_from_slice(&theta.to_le_bytes());
                    out.extend_from_slice(&gamma.to_le_bytes());
                    for &v in w {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        for cs in &self.ctrlscales {
            out.push(cs.layer);
            out.push(cs.ctrl);
            out.push(cs.pass_mask);
            out.push(0);
            out.extend_from_slice(&cs.kappa.to_le_bytes());
        }
        for lr in &self.lowranks {
            out.push(lr.layer);
            out.push(lr.pass_mask);
            out.push(lr.target as u8);
            out.push(lr.r);
            out.extend_from_slice(&lr.gate_id.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            for &v in &lr.a {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &lr.b {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out.extend_from_slice(&(self.logits.len() as u32).to_le_bytes());
        for lg in &self.logits {
            out.extend_from_slice(&lg.tok.to_le_bytes());
            out.extend_from_slice(&lg.delta.to_le_bytes());
        }
        out.extend_from_slice(self.meta.as_bytes());
        out
    }
}

/// Apply a bit-exact ternary edit (`Flip` = -1, `Zero` = 0) in-place to one quantized weight row.
/// Flips/zeros only the super-block `fp16` scale headers (zero requantization error!).
pub fn patch_quant_row(row: &mut [u8], ty: u32, op: TernaryOp) -> Result<(), String> {
    if op == TernaryOp::Keep {
        return Ok(());
    }
    let patch_f16 = |b: &mut [u8]| {
        let h = u16::from_le_bytes([b[0], b[1]]);
        let nh = match op {
            TernaryOp::Flip => h ^ 0x8000,
            TernaryOp::Zero => 0x0000,
            TernaryOp::Keep => h,
        };
        let bytes = nh.to_le_bytes();
        b[0] = bytes[0];
        b[1] = bytes[1];
    };
    let patch_f32 = |b: &mut [u8]| {
        let bits = u32::from_le_bytes(b[0..4].try_into().unwrap());
        let nb = match op {
            TernaryOp::Flip => bits ^ 0x8000_0000,
            TernaryOp::Zero => 0,
            TernaryOp::Keep => bits,
        };
        b[0..4].copy_from_slice(&nb.to_le_bytes());
    };
    match ty {
        T_IQ4_XS => for blk in row.chunks_exact_mut(136) { patch_f16(&mut blk[0..2]); },
        T_Q4_K => for blk in row.chunks_exact_mut(144) { patch_f16(&mut blk[0..2]); patch_f16(&mut blk[2..4]); },
        T_IQ4_NL => for blk in row.chunks_exact_mut(18) { patch_f16(&mut blk[0..2]); },
        T_Q8_0 => for blk in row.chunks_exact_mut(34) { patch_f16(&mut blk[0..2]); },
        T_Q5_0 => for blk in row.chunks_exact_mut(22) { patch_f16(&mut blk[0..2]); },
        T_Q6_K => for blk in row.chunks_exact_mut(210) { patch_f16(&mut blk[208..210]); },
        T_F16 | T_BF16 => for elem in row.chunks_exact_mut(2) { patch_f16(elem); },
        0 => for elem in row.chunks_exact_mut(4) { patch_f32(elem); }, // T_F32 (MsgQuery in PB)
        other => return Err(format!("unsupported quant type {other} for .qualia ternary patch")),
    }
    Ok(())
}

/// Apply a continuous scalar gain multiplier in-place to one quantized/fp16/fp32 weight row.
pub fn patch_quant_row_gain(row: &mut [u8], ty: u32, scale_f16: u16) -> Result<(), String> {
    if scale_f16 == 0x3C00 {
        return Ok(());
    }
    if scale_f16 == 0x0000 || scale_f16 == 0x8000 {
        return patch_quant_row(row, ty, TernaryOp::Zero);
    }
    if scale_f16 == 0xBC00 {
        return patch_quant_row(row, ty, TernaryOp::Flip);
    }
    let s = f16_to_f32(scale_f16);
    let scale_f16_elem = |b: &mut [u8]| {
        let v = f16_to_f32(u16::from_le_bytes([b[0], b[1]])) * s;
        b[0..2].copy_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    };
    let scale_bf16_elem = |b: &mut [u8]| {
        let bits = (u16::from_le_bytes([b[0], b[1]]) as u32) << 16;
        let v = f32::from_bits(bits) * s;
        let out = (v.to_bits().wrapping_add(0x7FFF + ((v.to_bits() >> 16) & 1)) >> 16) as u16;
        b[0..2].copy_from_slice(&out.to_le_bytes());
    };
    let scale_f32_elem = |b: &mut [u8]| {
        let v = f32::from_le_bytes(b[0..4].try_into().unwrap()) * s;
        b[0..4].copy_from_slice(&v.to_le_bytes());
    };
    match ty {
        T_IQ4_XS => for blk in row.chunks_exact_mut(136) { scale_f16_elem(&mut blk[0..2]); },
        T_Q4_K => for blk in row.chunks_exact_mut(144) { scale_f16_elem(&mut blk[0..2]); scale_f16_elem(&mut blk[2..4]); },
        T_IQ4_NL => for blk in row.chunks_exact_mut(18) { scale_f16_elem(&mut blk[0..2]); },
        T_Q8_0 => for blk in row.chunks_exact_mut(34) { scale_f16_elem(&mut blk[0..2]); },
        T_Q5_0 => for blk in row.chunks_exact_mut(22) { scale_f16_elem(&mut blk[0..2]); },
        T_Q6_K => for blk in row.chunks_exact_mut(210) { scale_f16_elem(&mut blk[208..210]); },
        T_F16 => for elem in row.chunks_exact_mut(2) { scale_f16_elem(elem); },
        T_BF16 => for elem in row.chunks_exact_mut(2) { scale_bf16_elem(elem); },
        0 => for elem in row.chunks_exact_mut(4) { scale_f32_elem(elem); },
        other => return Err(format!("unsupported quant type {other} for .qualia gain patch")),
    }
    Ok(())
}

/// GPU-resident table of pre-scaled `.qualia` bias vectors (all 6 targets).
pub struct QualiaBiases {
    pub buf: Buf,
    pub has_think_only: bool,
    pub router_mask: u64,
    pub ctrl_mask: u64,
    pub attn_gate_mask: u64,
    pub mixin_mask: u64,
    entries: Vec<BiasGpuEntry>,
}

#[derive(Clone, Copy)]
pub struct BiasGpuEntry {
    pub layer: u8,
    pub pass_mask: u8,
    pub target: BiasTarget,
    pub flags: u8,
    pub gate_id: u16,
    pub float_off: u32,
    pub dim: u32,
}

impl QualiaBiases {
    /// Merge biases sharing `(layer, pass_mask, target, flags, gate_id)` and upload once to GPU.
    /// Automatically expands 24-dim per-head `AttnGatePre` vectors to `3072 = 24 * 128`.
    pub fn build(gpu: &Gpu, biases: &[BiasEdit], dim_e: usize) -> Option<Self> {
        if biases.is_empty() {
            return None;
        }
        let mut merged: Vec<(u8, u8, BiasTarget, u8, u16, Vec<f32>)> = Vec::new();
        for b in biases {
            if b.scale == 0.0 { continue; }
            let vec: Vec<f32> = match b.target {
                BiasTarget::PostAttn | BiasTarget::PostFfn | BiasTarget::MixIn => {
                    assert_eq!(b.data.len(), dim_e, ".qualia residual bias dim {} != E={dim_e}", b.data.len());
                    b.data.iter().map(|&v| b.scale * v).collect()
                }
                BiasTarget::AttnGatePre => {
                    if b.data.len() == 24 {
                        let mut exp = Vec::with_capacity(3072);
                        for &h in &b.data {
                            let sv = b.scale * h;
                            for _ in 0..128 { exp.push(sv); }
                        }
                        exp
                    } else {
                        assert_eq!(b.data.len(), 3072, ".qualia AttnGatePre dim {} != 3072", b.data.len());
                        b.data.iter().map(|&v| b.scale * v).collect()
                    }
                }
                BiasTarget::CtrlLatent => {
                    assert_eq!(b.data.len(), 64, ".qualia CtrlLatent dim {} != 64", b.data.len());
                    b.data.iter().map(|&v| b.scale * v).collect()
                }
                BiasTarget::RouterLogit => {
                    assert_eq!(b.data.len(), 128, ".qualia RouterLogit dim {} != 128", b.data.len());
                    b.data.iter().map(|&v| b.scale * v).collect()
                }
            };
            if let Some(slot) = merged.iter_mut().find(|x| {
                x.0 == b.layer && x.1 == b.pass_mask && x.2 == b.target && x.3 == b.flags && x.4 == b.gate_id
            }) {
                for (dst, &v) in slot.5.iter_mut().zip(&vec) {
                    *dst += v;
                }
            } else {
                merged.push((b.layer, b.pass_mask, b.target, b.flags, b.gate_id, vec));
            }
        }
        if merged.is_empty() {
            return None;
        }
        let total_floats: usize = merged.iter().map(|m| m.5.len()).sum();
        let mut flat: Vec<f32> = Vec::with_capacity(total_floats);
        let mut entries = Vec::with_capacity(merged.len());
        let mut has_think_only = false;
        let mut router_mask = 0u64;
        let mut ctrl_mask = 0u64;
        let mut attn_gate_mask = 0u64;
        let mut mixin_mask = 0u64;
        for (layer, pass_mask, target, flags, gate_id, vec) in merged {
            if (flags & BIAS_FLAG_THINK_ONLY) != 0 { has_think_only = true; }
            for pass in 0..3usize {
                if pass_mask == 0xFF || (pass_mask & (1u8 << pass)) != 0 {
                    if layer < 6 && pass > 0 { continue; }
                    if layer >= 18 && pass > 0 { continue; }
                    let bit = 1u64 << exec_of(layer as usize, pass);
                    match target {
                        BiasTarget::RouterLogit => router_mask |= bit,
                        BiasTarget::CtrlLatent => ctrl_mask |= bit,
                        BiasTarget::AttnGatePre => attn_gate_mask |= bit,
                        BiasTarget::MixIn => mixin_mask |= bit,
                        BiasTarget::PostAttn | BiasTarget::PostFfn => {}
                    }
                }
            }
            let off = flat.len() as u32;
            let dim = vec.len() as u32;
            flat.extend_from_slice(&vec);
            entries.push(BiasGpuEntry { layer, pass_mask, target, flags, gate_id, float_off: off, dim });
        }
        let bytes = unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const u8, flat.len() * 4) };
        Some(Self { buf: gpu.buffer_with(bytes), has_think_only, router_mask, ctrl_mask, attn_gate_mask, mixin_mask, entries })
    }

    #[inline]
    pub fn matching(&self, layer: usize, pass: usize, target: BiasTarget) -> impl Iterator<Item = BiasGpuEntry> + '_ {
        let pbit = 1u8 << (pass.min(7));
        self.entries.iter().copied().filter(move |e| {
            e.layer as usize == layer && e.target == target && (e.pass_mask == 0xFF || (e.pass_mask & pbit) != 0)
        })
    }

    #[inline]
    pub fn has_router_at(&self, exec: usize) -> bool {
        (self.router_mask & (1u64 << exec)) != 0
    }
    #[inline]
    pub fn has_ctrl_at(&self, exec: usize) -> bool {
        (self.ctrl_mask & (1u64 << exec)) != 0
    }
    #[inline]
    pub fn has_attn_gate_at(&self, exec: usize) -> bool {
        (self.attn_gate_mask & (1u64 << exec)) != 0
    }
    #[inline]
    pub fn has_mixin_at(&self, exec: usize) -> bool {
        (self.mixin_mask & (1u64 << exec)) != 0
    }
}

/// GPU-resident `.qualia` self-gate table (`RouteSoft`, `CtrlProbe`, `ResProbe`, `Think`).
pub struct QualiaGates {
    pub param_buf: Buf,
    pub vals_buf: std::cell::RefCell<Buf>,
    pub vals_cap_tok: std::cell::Cell<usize>,
    pub route_soft_mask: u64,
    pub ctrl_probe_mask: u64,
    pub res_probe_mask: u64,
    pub entries: Vec<GateGpuEntry>,
}

#[derive(Clone, Copy)]
pub struct GateGpuEntry {
    pub id: u16,
    pub kind: GateKind,
    pub combine: GateCombine,
    pub exec: u8,
    pub flags: u16,
    pub n: u32,
    /// Offset in `param_buf` (in 32-bit words / floats).
    pub param_off: u32,
    pub theta: f32,
    pub gamma: f32,
}

impl QualiaGates {
    pub fn build(gpu: &Gpu, gates: &[Gate]) -> Option<Self> {
        if gates.is_empty() {
            return None;
        }
        let mut words: Vec<u32> = Vec::new();
        let mut entries = Vec::with_capacity(gates.len());
        let mut route_soft_mask = 0u64;
        let mut ctrl_probe_mask = 0u64;
        let mut res_probe_mask = 0u64;

        for (i, g) in gates.iter().enumerate() {
            let param_off = words.len() as u32;
            let bit = 1u64 << (g.exec as usize);
            let (n, theta, gamma) = match &g.params {
                GateParams::Think | GateParams::MixWeight => (0u32, 0.0f32, 0.0f32),
                GateParams::RouteSoft(exps) => {
                    route_soft_mask |= bit;
                    // Pack each (expert, theta, gamma) as 3 x u32 = 12 B aligned for GPU reads.
                    for &(e, th, ga) in exps {
                        words.push(e as u32);
                        words.push(th.to_bits());
                        words.push(ga.to_bits());
                    }
                    (exps.len() as u32, 0.0, 0.0)
                }
                GateParams::Probe { w, theta, gamma } => {
                    if g.kind == GateKind::CtrlProbe { ctrl_probe_mask |= bit; }
                    else { res_probe_mask |= bit; }
                    for &v in w {
                        words.push(v.to_bits());
                    }
                    (w.len() as u32, *theta, *gamma)
                }
            };
            entries.push(GateGpuEntry {
                id: i as u16,
                kind: g.kind,
                combine: g.combine,
                exec: g.exec,
                flags: g.flags,
                n,
                param_off,
                theta,
                gamma,
            });
        }
        if words.is_empty() {
            words.push(0);
        }
        let bytes = unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4) };
        let init_cap = 64usize;
        let vals_buf = gpu.buffer(gates.len() * init_cap * 4);
        Some(Self {
            param_buf: gpu.buffer_with(bytes),
            vals_buf: std::cell::RefCell::new(vals_buf),
            vals_cap_tok: std::cell::Cell::new(init_cap),
            route_soft_mask,
            ctrl_probe_mask,
            res_probe_mask,
            entries,
        })
    }

    pub fn ensure_cap(&self, gpu: &Gpu, ntok: usize) -> usize {
        let cap = self.vals_cap_tok.get();
        if ntok <= cap {
            return cap;
        }
        let new_cap = ntok.next_power_of_two().max(64);
        *self.vals_buf.borrow_mut() = gpu.buffer(self.entries.len() * new_cap * 4);
        self.vals_cap_tok.set(new_cap);
        new_cap
    }

    #[inline]
    pub fn has_route_soft_at(&self, exec: usize) -> bool {
        (self.route_soft_mask & (1u64 << exec)) != 0
    }
    #[inline]
    pub fn has_ctrl_probe_at(&self, exec: usize) -> bool {
        (self.ctrl_probe_mask & (1u64 << exec)) != 0
    }
    #[inline]
    pub fn has_res_probe_at(&self, exec: usize) -> bool {
        (self.res_probe_mask & (1u64 << exec)) != 0
    }
}

/// GPU-resident `.qualia` low-rank residual adapters (`B^T (A x)`).
pub struct QualiaLowRanks {
    pub buf: Buf,
    pub entries: Vec<LowRankGpuEntry>,
}

#[derive(Clone, Copy)]
pub struct LowRankGpuEntry {
    pub layer: u8,
    pub pass_mask: u8,
    pub target: BiasTarget,
    pub gate_id: u16,
    pub r: u8,
    pub a_off: u32,
    pub b_off: u32,
}

impl QualiaLowRanks {
    pub fn build(gpu: &Gpu, lrs: &[LowRank]) -> Option<Self> {
        if lrs.is_empty() {
            return None;
        }
        let mut flat: Vec<f32> = Vec::new();
        let mut entries = Vec::with_capacity(lrs.len());
        for lr in lrs {
            let a_off = flat.len() as u32;
            flat.extend_from_slice(&lr.a);
            let b_off = flat.len() as u32;
            flat.extend_from_slice(&lr.b);
            entries.push(LowRankGpuEntry {
                layer: lr.layer,
                pass_mask: lr.pass_mask,
                target: lr.target,
                gate_id: lr.gate_id,
                r: lr.r,
                a_off,
                b_off,
            });
        }
        let bytes = unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const u8, flat.len() * 4) };
        Some(Self { buf: gpu.buffer_with(bytes), entries })
    }

    #[inline]
    pub fn matching(&self, layer: usize, pass: usize, target: BiasTarget) -> impl Iterator<Item = LowRankGpuEntry> + '_ {
        let pbit = 1u8 << (pass.min(7));
        self.entries.iter().copied().filter(move |e| {
            e.layer as usize == layer && e.target == target && (e.pass_mask == 0xFF || (e.pass_mask & pbit) != 0)
        })
    }
}

/// GPU-resident sparse additive pre-softmax logit biases `(tok_id, delta)`.
pub struct QualiaLogits {
    pub buf: Buf,
    pub count: u32,
}

impl QualiaLogits {
    pub fn build(gpu: &Gpu, logits: &[LogitBias]) -> Option<Self> {
        if logits.is_empty() {
            return None;
        }
        let mut words: Vec<u32> = Vec::with_capacity(logits.len() * 2);
        for lg in logits {
            if lg.delta == 0.0 { continue; }
            words.push(lg.tok);
            words.push(lg.delta.to_bits());
        }
        if words.is_empty() {
            return None;
        }
        let count = (words.len() / 2) as u32;
        let bytes = unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4) };
        Some(Self { buf: gpu.buffer_with(bytes), count })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qualia2_roundtrip_all_sections_and_patchers() {
        let q = QualiaFile {
            ternary: vec![
                TernaryEdit { layer: 10, target: TernaryTarget::MoeUp, expert: 30, index: 1099, op: TernaryOp::Flip },
                TernaryEdit { layer: 14, target: TernaryTarget::CtrlGain, expert: 1, index: 12, op: TernaryOp::Zero },
            ],
            gains: vec![
                GainEdit { layer: 9, target: TernaryTarget::AttnK, expert: 0, index: 7, scale_f16: f32_to_f16_bits(0.5) },
            ],
            biases: vec![
                BiasEdit { layer: 14, pass_mask: 0x07, target: BiasTarget::PostAttn, flags: 0, gate_id: 0, scale: 2.0, data: vec![0.1; QUALIA_E] },
                BiasEdit { layer: 15, pass_mask: 0x04, target: BiasTarget::RouterLogit, flags: 0, gate_id: NO_GATE, scale: 1.0, data: vec![-0.08; 128] },
                BiasEdit { layer: 12, pass_mask: 0x04, target: BiasTarget::CtrlLatent, flags: 3 << BIAS_CTRL_SHIFT, gate_id: NO_GATE, scale: 1.0, data: vec![0.25; 64] },
                BiasEdit { layer: 9, pass_mask: 0x04, target: BiasTarget::AttnGatePre, flags: 0, gate_id: NO_GATE, scale: 1.0, data: vec![-3.0; 24] },
            ],
            pbs: vec![
                PbEdit { kind: PbKind::ExpBias, layer: 14, op: PbOp::Add, idx: 7, value: -0.25 },
                PbEdit { kind: PbKind::CtrlGain, layer: 12, op: PbOp::Scale, idx: 3, value: 0.5 },
            ],
            gates: vec![
                Gate { kind: GateKind::RouteSoft, combine: GateCombine::And, exec: 38, flags: 0, params: GateParams::RouteSoft(vec![(87, 0.5, 8.0)]) },
                Gate { kind: GateKind::CtrlProbe, combine: GateCombine::And, exec: 30, flags: 3, params: GateParams::Probe { w: vec![0.5; 64], theta: 0.1, gamma: 4.0 } },
                Gate { kind: GateKind::ResProbe, combine: GateCombine::Or, exec: 26, flags: 0, params: GateParams::Probe { w: vec![0.01; QUALIA_E], theta: 0.2, gamma: 2.0 } },
            ],
            ctrlscales: vec![CtrlScale { layer: 12, ctrl: 3, pass_mask: 0x04, kappa: 0.75 }],
            lowranks: vec![LowRank { layer: 14, pass_mask: 0x02, target: BiasTarget::PostFfn, gate_id: 0, r: 2, a: vec![0.01; 2 * QUALIA_E], b: vec![-0.02; 2 * QUALIA_E] }],
            logits: vec![LogitBias { tok: 42, delta: -1.5 }],
            meta: r#"{"name":"test-v2"}"#.into(),
        };
        let bytes = q.to_bytes();
        let q2 = QualiaFile::from_bytes(&bytes).expect("QUALIA02 roundtrip");
        assert_eq!(q, q2);

        // IQ4_XS row ternary & gain patching
        let mut row = vec![0xAAu8; 272];
        row[0..2].copy_from_slice(&f32_to_f16_bits(2.0).to_le_bytes());
        row[136..138].copy_from_slice(&f32_to_f16_bits(-4.0).to_le_bytes());
        patch_quant_row_gain(&mut row, T_IQ4_XS, f32_to_f16_bits(0.5)).unwrap();
        assert_eq!(f16_to_f32(u16::from_le_bytes([row[0], row[1]])), 1.0);
        assert_eq!(f16_to_f32(u16::from_le_bytes([row[136], row[137]])), -2.0);
        assert_eq!(row[2], 0xAA);
        patch_quant_row(&mut row, T_IQ4_XS, TernaryOp::Flip).unwrap();
        assert_eq!(f16_to_f32(u16::from_le_bytes([row[0], row[1]])), -1.0);
        patch_quant_row(&mut row, T_IQ4_XS, TernaryOp::Zero).unwrap();
        assert_eq!(u16::from_le_bytes([row[0], row[1]]), 0x0000);

        // Exec mapping round-trip
        for e in 0..N_EXEC {
            let (l, p) = exec_to_layer_pass(e);
            assert_eq!(exec_of(l, p), e);
        }

        // Reject missing gate_id & bad exec
        let mut bad = q.clone();
        bad.biases[0].gate_id = 99;
        assert!(QualiaFile::from_bytes(&bad.to_bytes()).is_err());

        // Reject crafted header counts (OOM guard), out-of-bounds PB idx, and bad RouteSoft expert id
        let mut crafted = vec![0u8; 56];
        crafted[0..8].copy_from_slice(QUALIA_MAGIC);
        crafted[8..12].copy_from_slice(&2u32.to_le_bytes());
        crafted[24..28].copy_from_slice(&u32::MAX.to_le_bytes()); // n_bias = 0xFFFF_FFFF
        assert!(QualiaFile::from_bytes(&crafted).is_err());

        let mut bad_pb = q.clone();
        bad_pb.pbs[0].idx = 999_999;
        assert!(QualiaFile::from_bytes(&bad_pb.to_bytes()).is_err());

        let mut bad_exp = q.clone();
        bad_exp.gates[0].params = GateParams::RouteSoft(vec![(200, 0.0, 1.0)]);
        assert!(QualiaFile::from_bytes(&bad_exp.to_bytes()).is_err());

        // Load real lighthouse.q2 if present in workspace
        let lh = Path::new("ref/research/neon/cartridges/lighthouse.q2");
        if lh.exists() {
            let f = QualiaFile::load(lh).expect("load lighthouse.q2");
            assert_eq!(f.biases.len(), 35);
            assert_eq!(f.gates.len(), 4);
        }
    }
}
