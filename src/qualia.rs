//! `.qualia` — compact, non-destructive weight-space & residual-bias cartridge format (`QUALIA01`).
//!
//! Applies two zero/near-zero-cost mechanisms at engine load time without mutating the GGUF on disk:
//! 1. **Ternary weight edits (`op in {-1, 0, +1}`)**: bit-exact sign-flip (`^= 0x8000`) or deletion
//!    (`= 0x0000`) on quantized block `fp16` scales (`IQ4_XS`, `Q4_K`, `IQ4_NL`, `Q8_0`, `Q5_0`, `Q6_K`,
//!    `F16`, `BF16`). Zero requantization, zero VRAM overhead, zero runtime tok/s overhead, and works
//!    identically across prefill, decode, batched decode, speculative verify, DSpark, and CPU offload.
//! 2. **Static per-layer residual biases**: compact `[f32; E]` vectors gated by `(phys_layer, pass_mask,
//!    target)` (e.g. `L14` outgoing/pure-anti-slop bias, ~3 us only on targeted layers).
//!
//! Binary layout (little-endian):
//!   [0..8]   magic     = b"QUALIA01"
//!   [8..12]  version   = 1u32
//!   [12..16] flags     = 0u32
//!   [16..20] n_ternary = u32
//!   [20..24] n_biases  = u32
//!   [24..28] meta_len  = u32
//!   [28..32] reserved  = 0u32
//!   Ternary records (n_ternary * 8 B):
//!     layer: u8, target: u8, expert: u16, index: u16, op: i8, pad: u8
//!   Bias records (n_biases * (12 + 4 * dim) B):
//!     layer: u8, pass_mask: u8, target: u8, flags: u8, scale: f32, dim: u32, data: [f32; dim]
//!     (flags bit 0 = BIAS_FLAG_THINK_ONLY: apply only to tokens inside `<|content_thinking|>`)
//!   Metadata: meta_len UTF-8 bytes (optional JSON description)

use std::fs;
use std::path::Path;

use crate::gguf::{T_BF16, T_F16, T_IQ4_NL, T_IQ4_XS, T_Q4_K, T_Q5_0, T_Q6_K, T_Q8_0};
use crate::hip::{Buf, Gpu};

pub const QUALIA_MAGIC: &[u8; 8] = b"QUALIA01";
pub const QUALIA_VERSION: u32 = 1;
/// Bias flag bit 0: apply only to tokens inside `<|content_thinking|>` (e.g. neuralese steering).
pub const BIAS_FLAG_THINK_ONLY: u8 = 0x01;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TernaryTarget {
    MoeUp = 0,
    MoeGate = 1,
    MoeDown = 2,
    AttnQ = 3,
    AttnO = 4,
    AttnGate = 5,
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
            _ => Err(format!("unknown .qualia ternary target {v}")),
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

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BiasTarget {
    PostAttn = 0,
    PostFfn = 1,
}

impl BiasTarget {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::PostAttn),
            1 => Ok(Self::PostFfn),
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
    pub scale: f32,
    pub data: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct QualiaFile {
    pub ternary: Vec<TernaryEdit>,
    pub biases: Vec<BiasEdit>,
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
        if b.len() < 32 {
            return Err(format!(".qualia file truncated ({} B < 32 B header)", b.len()));
        }
        if &b[0..8] != QUALIA_MAGIC {
            return Err(format!("invalid .qualia magic {:?} (expected QUALIA01)", &b[0..8]));
        }
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let version = u32_at(8);
        if version != QUALIA_VERSION {
            return Err(format!("unsupported .qualia version {version} (expected {QUALIA_VERSION})"));
        }
        let n_ternary = u32_at(16) as usize;
        let n_biases = u32_at(20) as usize;
        let meta_len = u32_at(24) as usize;

        let mut off = 32usize;
        let t_bytes = n_ternary.checked_mul(8).ok_or("n_ternary overflow")?;
        if off + t_bytes > b.len() {
            return Err(".qualia truncated in ternary section".into());
        }
        let mut ternary = Vec::with_capacity(n_ternary);
        for _ in 0..n_ternary {
            let layer = b[off];
            let target = TernaryTarget::from_u8(b[off + 1])?;
            let expert = u16::from_le_bytes([b[off + 2], b[off + 3]]);
            let index = u16::from_le_bytes([b[off + 4], b[off + 5]]);
            let op = TernaryOp::from_i8(b[off + 6] as i8)?;
            off += 8;
            ternary.push(TernaryEdit { layer, target, expert, index, op });
        }

        let mut biases = Vec::with_capacity(n_biases);
        for _ in 0..n_biases {
            if off + 12 > b.len() {
                return Err(".qualia truncated in bias header".into());
            }
            let layer = b[off];
            let pass_mask = b[off + 1];
            let target = BiasTarget::from_u8(b[off + 2])?;
            let flags = b[off + 3];
            let scale = f32::from_le_bytes(b[off + 4..off + 8].try_into().unwrap());
            let dim = u32::from_le_bytes(b[off + 8..off + 12].try_into().unwrap()) as usize;
            off += 12;
            let d_bytes = dim.checked_mul(4).ok_or("bias dim overflow")?;
            if off + d_bytes > b.len() {
                return Err(".qualia truncated in bias payload".into());
            }
            let mut data = Vec::with_capacity(dim);
            for i in 0..dim {
                let o = off + i * 4;
                data.push(f32::from_le_bytes(b[o..o + 4].try_into().unwrap()));
            }
            off += d_bytes;
            biases.push(BiasEdit { layer, pass_mask, target, flags, scale, data });
        }

        if off + meta_len > b.len() {
            return Err(".qualia truncated in metadata section".into());
        }
        let meta = String::from_utf8(b[off..off + meta_len].to_vec())
            .map_err(|e| format!(".qualia invalid UTF-8 metadata: {e}"))?;
        Ok(Self { ternary, biases, meta })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(QUALIA_MAGIC);
        out.extend_from_slice(&QUALIA_VERSION.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // flags
        out.extend_from_slice(&(self.ternary.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.biases.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.meta.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // reserved
        for t in &self.ternary {
            out.push(t.layer);
            out.push(t.target as u8);
            out.extend_from_slice(&t.expert.to_le_bytes());
            out.extend_from_slice(&t.index.to_le_bytes());
            out.push(t.op as i8 as u8);
            out.push(0);
        }
        for bi in &self.biases {
            out.push(bi.layer);
            out.push(bi.pass_mask);
            out.push(bi.target as u8);
            out.push(bi.flags);
            out.extend_from_slice(&bi.scale.to_le_bytes());
            out.extend_from_slice(&(bi.data.len() as u32).to_le_bytes());
            for &v in &bi.data {
                out.extend_from_slice(&v.to_le_bytes());
            }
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
    match ty {
        T_IQ4_XS => {
            // 136 B / 256 vals: fp16 d at [0..2]
            for blk in row.chunks_exact_mut(136) { patch_f16(&mut blk[0..2]); }
        }
        T_Q4_K => {
            // 144 B / 256 vals: fp16 d at [0..2], fp16 dmin at [2..4]
            for blk in row.chunks_exact_mut(144) {
                patch_f16(&mut blk[0..2]);
                patch_f16(&mut blk[2..4]);
            }
        }
        T_IQ4_NL => {
            // 18 B / 32 vals: fp16 d at [0..2]
            for blk in row.chunks_exact_mut(18) { patch_f16(&mut blk[0..2]); }
        }
        T_Q8_0 => {
            // 34 B / 32 vals: fp16 d at [0..2]
            for blk in row.chunks_exact_mut(34) { patch_f16(&mut blk[0..2]); }
        }
        T_Q5_0 => {
            // 22 B / 32 vals: fp16 d at [0..2]
            for blk in row.chunks_exact_mut(22) { patch_f16(&mut blk[0..2]); }
        }
        T_Q6_K => {
            // 210 B / 256 vals: fp16 d at [208..210]
            for blk in row.chunks_exact_mut(210) { patch_f16(&mut blk[208..210]); }
        }
        T_F16 | T_BF16 => {
            // IEEE-754 f16 / bf16 sign bit is bit 15
            for elem in row.chunks_exact_mut(2) { patch_f16(elem); }
        }
        other => return Err(format!("unsupported quant type {other} for .qualia ternary patch")),
    }
    Ok(())
}

/// GPU-resident table of pre-scaled `.qualia` residual bias vectors.
pub struct QualiaBiases {
    pub buf: Buf,
    pub has_think_only: bool,
    entries: Vec<(u8, u8, BiasTarget, u8, u32)>, // (layer, pass_mask, target, flags, float_off)
}

impl QualiaBiases {
    /// Merge any biases targeting the same `(layer, pass_mask, target, flags)` and upload once to GPU.
    pub fn build(gpu: &Gpu, biases: &[BiasEdit], dim: usize) -> Option<Self> {
        if biases.is_empty() {
            return None;
        }
        let mut merged: Vec<(u8, u8, BiasTarget, u8, Vec<f32>)> = Vec::new();
        for b in biases {
            assert_eq!(b.data.len(), dim, ".qualia bias dim {} != engine E={dim}", b.data.len());
            if b.scale == 0.0 { continue; }
            if let Some(slot) = merged.iter_mut().find(|x| x.0 == b.layer && x.1 == b.pass_mask && x.2 == b.target && x.3 == b.flags) {
                for (dst, &v) in slot.4.iter_mut().zip(&b.data) {
                    *dst += b.scale * v;
                }
            } else {
                let scaled: Vec<f32> = b.data.iter().map(|&v| b.scale * v).collect();
                merged.push((b.layer, b.pass_mask, b.target, b.flags, scaled));
            }
        }
        if merged.is_empty() {
            return None;
        }
        let mut flat: Vec<f32> = Vec::with_capacity(merged.len() * dim);
        let mut entries = Vec::with_capacity(merged.len());
        let mut has_think_only = false;
        for (layer, pass_mask, target, flags, vec) in merged {
            if (flags & BIAS_FLAG_THINK_ONLY) != 0 { has_think_only = true; }
            let off = flat.len() as u32;
            flat.extend_from_slice(&vec);
            entries.push((layer, pass_mask, target, flags, off));
        }
        let bytes = unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const u8, flat.len() * 4) };
        Some(Self { buf: gpu.buffer_with(bytes), has_think_only, entries })
    }

    /// Return all matching `(bias_float_off, flags)` for `(phys_layer, pass, target)`.
    #[inline]
    pub fn matching(&self, layer: usize, pass: usize, target: BiasTarget) -> impl Iterator<Item = (u32, u8)> + '_ {
        let pbit = 1u8 << (pass.min(7));
        self.entries.iter().filter_map(move |&(l, pm, t, flags, off)| {
            if l as usize == layer && t == target && (pm == 0xFF || (pm & pbit) != 0) {
                Some((off, flags))
            } else {
                None
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qualia_roundtrip_and_ternary_patch() {
        let q = QualiaFile {
            ternary: vec![
                TernaryEdit { layer: 10, target: TernaryTarget::MoeUp, expert: 30, index: 1099, op: TernaryOp::Flip },
                TernaryEdit { layer: 16, target: TernaryTarget::MoeUp, expert: 87, index: 143, op: TernaryOp::Zero },
            ],
            biases: vec![
                BiasEdit { layer: 14, pass_mask: 0x07, target: BiasTarget::PostAttn, flags: 0, scale: 4.0, data: vec![0.25, -0.5, 1.0] },
                BiasEdit { layer: 10, pass_mask: 0x02, target: BiasTarget::PostFfn, flags: BIAS_FLAG_THINK_ONLY, scale: -0.3, data: vec![1.0, 2.0, -0.5] },
            ],
            meta: r#"{"name":"test-qualia"}"#.into(),
        };
        let bytes = q.to_bytes();
        let q2 = QualiaFile::from_bytes(&bytes).expect("roundtrip");
        assert_eq!(q, q2);

        // IQ4_XS row (2 blocks = 272 bytes): verify bit-exact sign-flip & zero
        let mut row = vec![0xAAu8; 272];
        row[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // +1.0 f16
        row[136..138].copy_from_slice(&0xBC00u16.to_le_bytes()); // -1.0 f16
        patch_quant_row(&mut row, T_IQ4_XS, TernaryOp::Flip).unwrap();
        assert_eq!(u16::from_le_bytes([row[0], row[1]]), 0xBC00); // -1.0 f16
        assert_eq!(u16::from_le_bytes([row[136], row[137]]), 0x3C00); // +1.0 f16
        assert_eq!(row[2], 0xAA); // nibbles/scales untouched
        patch_quant_row(&mut row, T_IQ4_XS, TernaryOp::Zero).unwrap();
        assert_eq!(u16::from_le_bytes([row[0], row[1]]), 0x0000);
        assert_eq!(u16::from_le_bytes([row[136], row[137]]), 0x0000);
    }
}
