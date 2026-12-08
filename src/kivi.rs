//! Host codec, layout constants, and format metadata for Polarity-Flipped LS-KIVI-64 (`--kivi64`)
//! and LS-KIVI-72 (`--kivi72`).
//!
//! Exploits Inkling-2-Mini's NoPE + 4-tap depthwise conv + QK-clip + V-RMSNorm structure:
//! - Within any sealed 32-token page, >52% of K and V energy is a page-local per-channel DC mean,
//!   and per-channel centered AC is sub-Gaussian (`kurtosis ~ 2.64-2.71`).
//! - Each 32-token × 128-dim head half-block is quantized per-channel with clipped 2×2 OLS affine
//!   refit (`x[t, d] ≈ z[d] + q[t, d] * (rng[d] / lv)`), stored in token-major order for coalesced
//!   gfx1030 wave32 attention with **zero WHT-128** and **zero Lloyd-Max LUT gathers**.
//! - Per-channel metadata uses self-contained 8-bit floating point (`E3M4` signed `z` + `UFP8 E4M4`
//!   unsigned `rng` = 256 B/head-half, zero master-scale sideband).
//! - **PF-KIVI64 (`--kivi64`)** pairs a 3-bit half-block (`1792 B`, 28 CL) and a 4-bit half-block
//!   (`2304 B`, 36 CL) into an exact **`4096 B` (64 CL = `64 B/row` avg)** K+V head-block
//!   (`32,768 B` = exact `32 KiB` per 8-head page), with polarity matching Inkling's opposite K/V
//!   Jacobian sensitivity:
//!   - **SWA (40 slots):** `K = 3-bit (1792 B)` + `V = 4-bit (2304 B)`
//!   - **Full (8 slots):** `K = 4-bit (2304 B)` + `V = 3-bit (1792 B)` (K's 256 B header is also
//!     the exact Quest min/max summary for `--sparse-topk`!)
//! - **LS-KIVI72 (`--kivi72`)** uses 4-bit for both K and V (`4608 B` = 72 CL / head, `36,864 B` =
//!   `36 KiB` / page), upgrading the classic 80 B `kivi5` tier with lower KLD at 10% fewer bytes.
//! - Unsealed partial tail pages (`1..31` newest tokens, plus up to 8 speculative verify tokens)
//!   live in a per-stream `kv8` staging region (`KIVI_TAIL_ROWS = 40` rows/slot = `80 KiB/slot`)
//!   appended inside the same page pool buffer, sealing O(1) into `PF-KIVI64`/`LS-KIVI72` at
//!   every 32-token page boundary.

use crate::engine::{HD, NKV};
use crate::paged::KV_BLK;

/// K/V storage format for one pool kind (SWA or Full).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KvFmt {
    Fp16,
    Kv8,
    /// Polarity-Flipped LS-KIVI-64 (`32 KiB/page`, `64 B/row` avg): SWA=`K3/V4`, Full=`K4/V3`.
    Kivi64,
    /// Symmetric 4-bit LS-KIVI-72 (`36 KiB/page`, `72 B/row`): `K4/V4` (upgraded `kivi5` tier).
    Kivi72,
}

impl KvFmt {
    #[inline]
    pub const fn is_kivi(self) -> bool {
        matches!(self, KvFmt::Kivi64 | KvFmt::Kivi72)
    }
    /// Whether K uses 4-bit (`true`, 2304 B) or 3-bit (`false`, 1792 B) under KIVI.
    #[inline]
    pub const fn k_is_4b(self, swa: bool) -> bool {
        match self {
            KvFmt::Kivi72 => true,
            KvFmt::Kivi64 => !swa, // Full: K4/V3, SWA: K3/V4
            _ => false,
        }
    }
    /// Whether V uses 4-bit (`true`, 2304 B) or 3-bit (`false`, 1792 B) under KIVI.
    #[inline]
    pub const fn v_is_4b(self, swa: bool) -> bool {
        match self {
            KvFmt::Kivi72 => true,
            KvFmt::Kivi64 => swa, // SWA: K3/V4, Full: K4/V3
            _ => false,
        }
    }
    /// Mode flags packed into kernel args (`bit 0 = k_is_4b`, `bit 1 = v_is_4b`).
    #[inline]
    pub const fn kivi_mode_bits(self, swa: bool) -> u32 {
        (self.k_is_4b(swa) as u32) | ((self.v_is_4b(swa) as u32) << 1)
    }
    #[inline]
    pub const fn head_bytes(self) -> usize {
        match self {
            KvFmt::Kivi64 => KIVI64_HEAD_BYTES,
            KvFmt::Kivi72 => KIVI72_HEAD_BYTES,
            _ => 0,
        }
    }
    #[inline]
    pub const fn page_bytes(self) -> usize {
        match self {
            KvFmt::Fp16 => crate::paged::PAGE_ELEMS * 2,
            KvFmt::Kv8 => crate::paged::PAGE_ELEMS,
            KvFmt::Kivi64 => KIVI64_PAGE_BYTES,
            KvFmt::Kivi72 => KIVI72_PAGE_BYTES,
        }
    }
}

/// 256 B per-channel FP8 metadata: `z[128]` (E3M4 signed) then `rng[128]` (UFP8 E4M4 unsigned).
pub const KIVI_META_BYTES: usize = 2 * HD; // 256 B (4 cachelines)
/// 3-bit half-block: 256 B meta + 1024 B lo2 (`32 B/tok`) + 512 B hi1 (`16 B/tok`) = 1792 B (28 CL).
pub const KIVI3_LO2_OFF: usize = KIVI_META_BYTES; // 256
pub const KIVI3_LO2_BYTES: usize = KV_BLK * (HD / 4); // 1024 B
pub const KIVI3_HI1_OFF: usize = KIVI3_LO2_OFF + KIVI3_LO2_BYTES; // 1280
pub const KIVI3_HI1_BYTES: usize = KV_BLK * (HD / 8); // 512 B
pub const KIVI3_HALF_BYTES: usize = KIVI3_HI1_OFF + KIVI3_HI1_BYTES; // 1792 B (28 CL)

/// 4-bit half-block: 256 B meta + 2048 B nibbles (`64 B/tok` = 1 CL/tok) = 2304 B (36 CL).
pub const KIVI4_Q4_OFF: usize = KIVI_META_BYTES; // 256
pub const KIVI4_Q4_BYTES: usize = KV_BLK * (HD / 2); // 2048 B
pub const KIVI4_HALF_BYTES: usize = KIVI4_Q4_OFF + KIVI4_Q4_BYTES; // 2304 B (36 CL)

/// PF-KIVI64 K+V head-block (`1792 + 2304 = 4096 B` = 64 CL) and 8-head page (`32,768 B` = 32 KiB).
pub const KIVI64_HEAD_BYTES: usize = KIVI3_HALF_BYTES + KIVI4_HALF_BYTES; // 4096 B
pub const KIVI64_PAGE_BYTES: usize = NKV * KIVI64_HEAD_BYTES; // 32,768 B (32 KiB)

/// LS-KIVI72 K+V head-block (`2304 + 2304 = 4608 B` = 72 CL) and 8-head page (`36,864 B` = 36 KiB).
pub const KIVI72_HEAD_BYTES: usize = 2 * KIVI4_HALF_BYTES; // 4608 B
pub const KIVI72_PAGE_BYTES: usize = NKV * KIVI72_HEAD_BYTES; // 36,864 B (36 KiB)

/// Active partial tail staging geometry: 40 rows (`32 + 8` for specdec cross-page verify) of `kv8`
/// (`128 B/row`, LSB-embedded scale matching `src/kvrec.rs`), layout `[seq][slot][which][g][row][128]`.
pub const KIVI_TAIL_ROWS: usize = KV_BLK + 8; // 40 rows
pub const KIVI_TAIL_HEAD_BYTES: usize = KIVI_TAIL_ROWS * HD; // 5120 B (80 CL)
pub const KIVI_TAIL_SLOT_BYTES: usize = 2 * NKV * KIVI_TAIL_HEAD_BYTES; // 81,920 B (80 KiB)

/// Byte offset of sealed K+V head-block `(slot, pid, g)` inside a KIVI pool of `n_pages` pages.
#[inline]
pub const fn head_byte_off(n_pages: usize, pid: u32, slot: usize, g: usize, head_bytes: usize) -> usize {
    ((slot * n_pages + pid as usize) * NKV + g) * head_bytes
}

/// Byte offset of the K or V half-block within a sealed K+V head-block.
#[inline]
pub const fn half_sub_off(which: usize, k_is_4b: bool) -> usize {
    if which == 0 {
        0
    } else if k_is_4b {
        KIVI4_HALF_BYTES
    } else {
        KIVI3_HALF_BYTES
    }
}

/// Byte offset of the appended `kv8` active tail region inside a KIVI `PageClass.buf`.
#[inline]
pub const fn tail_region_off(n_slots: usize, n_pages: usize, page_bytes: usize) -> usize {
    n_slots * n_pages * page_bytes
}

/// Total bytes of the appended `kv8` active tail region for `n_streams` streams and `n_slots` slots.
#[inline]
pub const fn tail_region_bytes(n_streams: usize, n_slots: usize) -> usize {
    n_streams * n_slots * KIVI_TAIL_SLOT_BYTES
}

/// Byte offset of active `kv8` tail row `(seq, slot, which, g, row)` relative to `tail_region_off`.
#[inline]
pub const fn tail_row_rel_off(n_slots: usize, seq: usize, slot: usize, which: usize, g: usize, row: usize) -> usize {
    ((seq * n_slots + slot) * 2 * NKV + which * NKV + g) * KIVI_TAIL_HEAD_BYTES + row * HD
}

// ================================================================================================
// Self-contained FP8 metadata codecs (bit-identical to `src/hip_kivi.hip`):
//   - E3M4 signed (bias = 4): range [-15.5, +15.5], subnormal step 2^-7 = 0.0078125.
//   - UFP8 E4M4 unsigned (bias = 10): range [0.0, 62.0], subnormal step 2^-13, 16 octaves.
// ================================================================================================

/// Decode signed E3M4 (bias = 4) byte to `f32`.
#[inline]
pub fn dec_e3m4(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let e = ((b >> 4) & 0x7) as i32;
    let m = (b & 0xF) as f32;
    let mag = if e == 0 {
        m * (1.0f32 / 128.0f32) // m / 16 * 2^-3
    } else {
        let pow2 = f32::from_bits(((e - 4 + 127) as u32) << 23);
        (1.0f32 + m * (1.0f32 / 16.0f32)) * pow2
    };
    sign * mag
}

/// Encode `f32` to nearest signed E3M4 (bias = 4) byte (exact IEEE-754 integer rounding).
#[inline]
pub fn enc_e3m4(x: f32) -> u8 {
    let s: u8 = if x < 0.0 { 0x80 } else { 0 };
    let ax = x.abs();
    if !(ax > 0.0) {
        return 0;
    }
    if ax >= 15.5f32 {
        return s | 0x7F;
    }
    if ax < 0.125f32 {
        // Subnormal: step = 2^-7 = 1/128. Round to nearest; m == 16 carries to normal exp=1, m=0.
        let m = (ax * 128.0f32).round_ties_even() as u32;
        return if m >= 16 { s | 0x10 } else { s | (m as u8) };
    }
    // Normal: ax in [2^-3, 15.5). Round IEEE-754 f32 mantissa to top 4 bits (ties to even).
    let bits = ax.to_bits();
    let round_bit = 1u32 << 18;
    let lsb = (bits >> 19) & 1u32;
    let rbits = bits + (round_bit - 1) + lsb;
    let e = ((rbits >> 23) & 0xFF) as i32 - 127; // in [-3 .. 4]
    let eb = e + 4;
    if eb > 7 {
        return s | 0x7F;
    }
    let m = ((rbits >> 19) & 0xF) as u8;
    s | ((eb as u8) << 4) | m
}

/// Decode unsigned UFP8 E4M4 (bias = 10) byte to `f32`.
#[inline]
pub fn dec_ufp8(b: u8) -> f32 {
    let e = ((b >> 4) & 0xF) as i32;
    let m = (b & 0xF) as f32;
    if e == 0 {
        m * (1.0f32 / 8192.0f32) // m / 16 * 2^-9
    } else {
        let pow2 = f32::from_bits(((e - 10 + 127) as u32) << 23);
        (1.0f32 + m * (1.0f32 / 16.0f32)) * pow2
    }
}

/// Encode non-negative `f32` to nearest unsigned UFP8 E4M4 (bias = 10) byte.
#[inline]
pub fn enc_ufp8(x: f32) -> u8 {
    if !(x > 0.0) {
        return 0;
    }
    if x >= 62.0f32 {
        return 0xFF;
    }
    const MIN_NORM: f32 = 1.0f32 / 512.0f32; // 2^-9
    if x < MIN_NORM {
        let m = (x * 8192.0f32).round_ties_even() as u32;
        return if m >= 16 { 0x10 } else { m as u8 };
    }
    let bits = x.to_bits();
    let round_bit = 1u32 << 18;
    let lsb = (bits >> 19) & 1u32;
    let rbits = bits + (round_bit - 1) + lsb;
    let e = ((rbits >> 23) & 0xFF) as i32 - 127; // in [-9 .. 6]
    let eb = e + 10;
    if eb > 15 {
        return 0xFF;
    }
    let m = ((rbits >> 19) & 0xF) as u8;
    ((eb as u8) << 4) | m
}

/// Fit clipped 2×2 OLS affine parameters `(z_byte, rng_byte)` for one 32-token channel `x[0..32]`.
/// Matches `kivi_fit_channel` in `src/hip_kivi.hip` bit-for-bit.
#[inline]
pub fn fit_channel(x: &[f32; KV_BLK], is_4b: bool) -> (u8, u8) {
    let lv = if is_4b { 15.0f32 } else { 7.0f32 };
    let alpha = if is_4b { 0.95f32 } else { 0.85f32 };
    let ls_iters = if is_4b { 1 } else { 2 };

    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    let mut xsum = 0.0f32;
    for &v in x.iter() {
        if v < mn { mn = v; }
        if v > mx { mx = v; }
        xsum += v;
    }
    let xm = xsum * (1.0f32 / KV_BLK as f32);
    let raw_rng = mx - mn;
    if !(raw_rng > 1e-12f32) {
        return (enc_e3m4(xm), 0);
    }
    let mid = 0.5f32 * (mn + mx);
    let half = 0.5f32 * raw_rng * alpha + 1e-12f32;
    let mut z = mid - half;
    let mut s = (2.0f32 * half) / lv;

    for _ in 0..ls_iters {
        let inv_s = 1.0f32 / s.max(1e-8f32);
        let mut qs = [0.0f32; KV_BLK];
        let mut qsum = 0.0f32;
        for t in 0..KV_BLK {
            let q = ((x[t] - z) * inv_s).round_ties_even().clamp(0.0, lv);
            qs[t] = q;
            qsum += q;
        }
        let qm = qsum * (1.0f32 / KV_BLK as f32);
        let mut q2 = 0.0f32;
        let mut qx = 0.0f32;
        for t in 0..KV_BLK {
            let qd = qs[t] - qm;
            q2 += qd * qd;
            qx += qd * (x[t] - xm);
        }
        if q2 > 1e-8f32 {
            let s_new = (qx / q2).max(1e-8f32);
            z = xm - s_new * qm;
            s = s_new;
        }
    }
    (enc_e3m4(z), enc_ufp8((s * lv).max(0.0)))
}

/// Pack a 32×128 (`[tok][dim]`) f32 head half-block into `KIVI3_HALF_BYTES` (1792 B) or
/// `KIVI4_HALF_BYTES` (2304 B).
pub fn pack_half_block(rows: &[[f32; HD]; KV_BLK], is_4b: bool, dst: &mut [u8]) {
    let want = if is_4b { KIVI4_HALF_BYTES } else { KIVI3_HALF_BYTES };
    assert_eq!(dst.len(), want);
    dst.fill(0);

    let lv = if is_4b { 15.0f32 } else { 7.0f32 };
    let mut z_dec = [0.0f32; HD];
    let mut inv_s = [0.0f32; HD];
    let mut col = [0.0f32; KV_BLK];
    for d in 0..HD {
        for t in 0..KV_BLK {
            col[t] = rows[t][d];
        }
        let (zb, rb) = fit_channel(&col, is_4b);
        dst[d] = zb;
        dst[HD + d] = rb;
        z_dec[d] = dec_e3m4(zb);
        let r = dec_ufp8(rb);
        inv_s[d] = if r > 0.0 { lv / r } else { 0.0 };
    }

    if is_4b {
        for t in 0..KV_BLK {
            let row_off = KIVI4_Q4_OFF + t * (HD / 2);
            for d2 in 0..(HD / 2) {
                let d0 = d2 * 2;
                let d1 = d0 + 1;
                let q0 = ((rows[t][d0] - z_dec[d0]) * inv_s[d0]).round_ties_even().clamp(0.0, 15.0) as u8;
                let q1 = ((rows[t][d1] - z_dec[d1]) * inv_s[d1]).round_ties_even().clamp(0.0, 15.0) as u8;
                dst[row_off + d2] = q0 | (q1 << 4);
            }
        }
    } else {
        for t in 0..KV_BLK {
            let lo_off = KIVI3_LO2_OFF + t * (HD / 4);
            let hi_off = KIVI3_HI1_OFF + t * (HD / 8);
            for b in 0..(HD / 8) {
                let mut hi_byte = 0u8;
                for sub in 0..2 {
                    let mut lo_byte = 0u8;
                    for j in 0..4 {
                        let d = b * 8 + sub * 4 + j;
                        let q = ((rows[t][d] - z_dec[d]) * inv_s[d]).round_ties_even().clamp(0.0, 7.0) as u8;
                        lo_byte |= (q & 3) << (j * 2);
                        hi_byte |= ((q >> 2) & 1) << (sub * 4 + j);
                    }
                    dst[lo_off + b * 2 + sub] = lo_byte;
                }
                dst[hi_off + b] = hi_byte;
            }
        }
    }
}

/// Decode a KIVI half-block's 256-byte FP8 header into per-channel `(lo, step)` arrays ONCE so
/// callers unpacking multiple rows from the same page avoid repeating 256 FP8 decodes per row.
#[inline]
pub fn decode_half_header(src: &[u8], is_4b: bool) -> ([f32; HD], [f32; HD]) {
    let inv_lv = if is_4b { 1.0f32 / 15.0f32 } else { 1.0f32 / 7.0f32 };
    let mut lo = [0.0f32; HD];
    let mut step = [0.0f32; HD];
    for d in 0..HD {
        lo[d] = dec_e3m4(src[d]);
        step[d] = dec_ufp8(src[HD + d]) * inv_lv;
    }
    (lo, step)
}

/// Unpack a single token row `t` (`0..32`) using pre-decoded `(lo, step)` from `decode_half_header`.
#[inline]
pub fn unpack_row_with_header(src: &[u8], is_4b: bool, t: usize, lo: &[f32; HD], step: &[f32; HD], out: &mut [f32; HD]) {
    debug_assert!(t < KV_BLK);
    if is_4b {
        debug_assert_eq!(src.len(), KIVI4_HALF_BYTES);
        let row_off = KIVI4_Q4_OFF + t * (HD / 2);
        for d2 in 0..(HD / 2) {
            let byte = src[row_off + d2];
            let d0 = d2 * 2;
            let d1 = d0 + 1;
            out[d0] = lo[d0] + ((byte & 0x0F) as f32) * step[d0];
            out[d1] = lo[d1] + (((byte >> 4) & 0x0F) as f32) * step[d1];
        }
    } else {
        debug_assert_eq!(src.len(), KIVI3_HALF_BYTES);
        let lo_off = KIVI3_LO2_OFF + t * (HD / 4);
        let hi_off = KIVI3_HI1_OFF + t * (HD / 8);
        for b in 0..(HD / 8) {
            let hi_byte = src[hi_off + b];
            for sub in 0..2 {
                let lo_byte = src[lo_off + b * 2 + sub];
                for j in 0..4 {
                    let d = b * 8 + sub * 4 + j;
                    let q = ((lo_byte >> (j * 2)) & 3) | (((hi_byte >> (sub * 4 + j)) & 1) << 2);
                    out[d] = lo[d] + (q as f32) * step[d];
                }
            }
        }
    }
}

/// Unpack a single token row `t` (`0..32`) of a packed KIVI half-block into `[f32; HD]`.
pub fn unpack_row(src: &[u8], is_4b: bool, t: usize, out: &mut [f32; HD]) {
    let (lo, step) = decode_half_header(src, is_4b);
    unpack_row_with_header(src, is_4b, t, &lo, &step, out);
}

/// Unpack all 32 rows of a packed KIVI half-block into `[[f32; HD]; KV_BLK]`.
pub fn unpack_half_block(src: &[u8], is_4b: bool) -> [[f32; HD]; KV_BLK] {
    let (lo, step) = decode_half_header(src, is_4b);
    let mut out = [[0.0f32; HD]; KV_BLK];
    for t in 0..KV_BLK {
        unpack_row_with_header(src, is_4b, t, &lo, &step, &mut out[t]);
    }
    out
}

/// Extract Quest per-channel `(kmin, kmax)` bounds directly from a sealed KIVI K half-block's
/// 256-byte FP8 header without touching the quantized token payload.
#[inline]
pub fn extract_quest_minmax(k_half: &[u8], kmin: &mut [f32; HD], kmax: &mut [f32; HD]) {
    debug_assert!(k_half.len() >= KIVI_META_BYTES);
    for d in 0..HD {
        let z = dec_e3m4(k_half[d]);
        let r = dec_ufp8(k_half[HD + d]);
        kmin[d] = z;
        kmax[d] = z + r;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_constants_are_cacheline_and_os_page_aligned() {
        assert_eq!(KIVI_META_BYTES, 256);
        assert_eq!(KIVI3_HALF_BYTES, 1792);
        assert_eq!(KIVI4_HALF_BYTES, 2304);
        assert_eq!(KIVI3_HALF_BYTES % 64, 0);
        assert_eq!(KIVI4_HALF_BYTES % 64, 0);
        assert_eq!(KIVI3_LO2_OFF % 64, 0);
        assert_eq!(KIVI3_HI1_OFF % 64, 0);
        assert_eq!(KIVI4_Q4_OFF % 64, 0);
        assert_eq!(KIVI64_HEAD_BYTES, 4096);
        assert_eq!(KIVI64_PAGE_BYTES, 32_768);
        assert_eq!(KIVI72_HEAD_BYTES, 4608);
        assert_eq!(KIVI72_PAGE_BYTES, 36_864);
        assert_eq!(KIVI64_PAGE_BYTES % 4096, 0);
        assert_eq!(KIVI72_PAGE_BYTES % 4096, 0);
        assert_eq!(KIVI_TAIL_SLOT_BYTES, 81_920);
        assert_eq!(KIVI_TAIL_SLOT_BYTES % 4096, 0);
        assert_eq!(KvFmt::Kivi64.k_is_4b(true), false);
        assert_eq!(KvFmt::Kivi64.v_is_4b(true), true);
        assert_eq!(KvFmt::Kivi64.k_is_4b(false), true);
        assert_eq!(KvFmt::Kivi64.v_is_4b(false), false);
        assert_eq!(KvFmt::Kivi72.k_is_4b(true), true);
        assert_eq!(KvFmt::Kivi72.v_is_4b(true), true);
    }

    #[test]
    fn fp8_codecs_roundtrip_and_hit_nearest_codeword() {
        let e3_lut: Vec<f32> = (0u8..=255).map(dec_e3m4).collect();
        let u8_lut: Vec<f32> = (0u8..=255).map(dec_ufp8).collect();
        // Every codebook value encodes back to an exact-value byte
        for b in 0u8..=255 {
            let v = dec_e3m4(b);
            assert_eq!(dec_e3m4(enc_e3m4(v)), v, "E3M4 roundtrip failed at b={b} v={v}");
            let u = dec_ufp8(b);
            assert_eq!(dec_ufp8(enc_ufp8(u)), u, "UFP8 roundtrip failed at b={b} u={u}");
        }
        // Nearest-neighbor optimality across dense samples
        let mut s = 0x1234_5678u64;
        let mut next_u = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32) / ((1u32 << 24) as f32)
        };
        for _ in 0..4000 {
            let x = (next_u() * 2.0 - 1.0) * 16.0;
            let got = (dec_e3m4(enc_e3m4(x)) - x).abs();
            let best = e3_lut.iter().map(|&c| (c - x).abs()).fold(f32::INFINITY, f32::min);
            assert!((got - best).abs() <= 1e-6, "E3M4 suboptimal at x={x}: got={got} best={best}");

            let r = (next_u() * 14.0 - 10.0).exp();
            let got_r = (dec_ufp8(enc_ufp8(r)) - r).abs();
            let best_r = u8_lut.iter().map(|&c| (c - r).abs()).fold(f32::INFINITY, f32::min);
            assert!((got_r - best_r).abs() <= 1e-6, "UFP8 suboptimal at r={r}: got={got_r} best={best_r}");
        }
    }

    #[test]
    fn half_block_pack_unpack_hits_high_sqnr_and_handles_edge_channels() {
        let mut rows = [[0.0f32; HD]; KV_BLK];
        let mut s = 0xCAFE_BABEu64;
        let mut rand_sym = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let a = ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let b = ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            0.5 * (a + b) // triangular sub-Gaussian (kurtosis ~ 2.4)
        };
        // Mimic Inkling SWA: ~50% per-channel DC mean + 5x channel spread + zero & constant edge channels
        let mut dc = [0.0f32; HD];
        let mut amp = [0.0f32; HD];
        for d in 0..HD {
            dc[d] = rand_sym() * 2.0;
            amp[d] = 0.25 + 1.5 * ((d % 8) as f32 / 7.0);
        }
        for t in 0..KV_BLK {
            for d in 0..HD {
                rows[t][d] = dc[d] + amp[d] * rand_sym();
            }
            rows[t][0] = 0.0; // exact zero channel
            rows[t][1] = -3.25; // exact constant channel
        }

        let sqnr_db = |a: &[[f32; HD]; KV_BLK], b: &[[f32; HD]; KV_BLK]| -> f64 {
            let (mut sig, mut err) = (0.0f64, 0.0f64);
            for t in 0..KV_BLK {
                for d in 0..HD {
                    sig += (a[t][d] as f64).powi(2);
                    err += ((a[t][d] - b[t][d]) as f64).powi(2);
                }
            }
            10.0 * (sig / (err + 1e-12)).log10()
        };

        let mut buf3 = vec![0u8; KIVI3_HALF_BYTES];
        pack_half_block(&rows, false, &mut buf3);
        let rec3 = unpack_half_block(&buf3, false);
        let db3 = sqnr_db(&rows, &rec3);
        assert!(db3 > 20.0, "3-bit LS-KIVI SQNR too low: {db3:.2} dB");
        for t in 0..KV_BLK {
            assert_eq!(rec3[t][0], 0.0);
            assert!((rec3[t][1] - (-3.25)).abs() < 0.05);
        }

        let mut buf4 = vec![0u8; KIVI4_HALF_BYTES];
        pack_half_block(&rows, true, &mut buf4);
        let rec4 = unpack_half_block(&buf4, true);
        let db4 = sqnr_db(&rows, &rec4);
        assert!(db4 > 26.0, "4-bit LS-KIVI SQNR too low: {db4:.2} dB");
        for t in 0..KV_BLK {
            assert_eq!(rec4[t][0], 0.0);
            assert!((rec4[t][1] - (-3.25)).abs() < 0.05);
        }

        // Quest bounds cover the quantized points
        let (mut kmin, mut kmax) = ([0.0f32; HD], [0.0f32; HD]);
        extract_quest_minmax(&buf4, &mut kmin, &mut kmax);
        for t in 0..KV_BLK {
            for d in 0..HD {
                assert!(rec4[t][d] >= kmin[d] - 1e-5 && rec4[t][d] <= kmax[d] + 1e-5);
            }
        }
    }
}
