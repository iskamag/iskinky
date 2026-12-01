//! Host codec and layout constants for WHT-128 + Rademacher 4-bit K/V compression (`--kv4`).
//!
//! In hybrid mode (`--kv4`), the 40 sliding-window slots stay 8-bit (`--kv8`), while the 8
//! full-attention slots use WHT-KV4:
//! - Before quantisation, each 128-dim K or V vector is orthogonally rotated by
//!   `Q_{slot,g} = H_128 * D_{slot,g}`, where `D_{slot,g}` is a deterministic per-`(slot, g, d)`
//!   Rademacher sign in `{-1, +1}` and `H_128` is the normalized 128-point Walsh-Hadamard transform
//!   (`H_128^T = H_128`, `H_128^2 = I`). Because `Q` depends only on `(slot, g)` — never on token
//!   position — KV4 pages preserve NoPE position independence across SCR relocation and disk paste.
//! - Each 128-dim rotated vector is quantised to 16-level symmetric uniform 4-bit nibbles
//!   (`q in 0..15`, decoded as `(q - 7.5) * sc` with `sc = max(|y|) / 7.5`) plus an fp32 scale.
//!
//! Layout within a pool of `n_pages` pages for `N_FULL = 8` slots:
//! ```text
//! [slot][pid][which (0=K,1=V)][g (0..7)] -> KV4_BLK_BYTES = 2176 B:
//!   words[32][16] : u32   (2048 B, 16-byte aligned for uint4 loads)
//!   scales[32]    : f32   ( 128 B, 16-byte aligned)
//! ```
//! One page per slot is `2 * NKV * 2176 = 34,816 B` (34 KiB; 3.76x smaller than fp16, 1.88x smaller
//! than kv8). Across all 8 full slots, one page is `278,528 B = 68 * 4096 B` (exact 4 KiB aligned).

use crate::engine::{HD, NKV};
use crate::paged::KV_BLK;

/// 16 uint32 words (64 bytes = 128 4-bit nibbles) per rotated 128-dim vector
pub const KV4_ROW_WORDS: usize = HD / 8;
pub const KV4_ROW_NIBBLE_BYTES: usize = KV4_ROW_WORDS * 4; // 64 B
/// Bytes per `(slot, pid, which, g)` 32-token block: 32 * 64 B nibbles + 32 * 4 B fp32 scales
pub const KV4_BLK_WORDS_BYTES: usize = KV_BLK * KV4_ROW_NIBBLE_BYTES; // 2048 B
pub const KV4_BLK_SCALES_BYTES: usize = KV_BLK * 4; // 128 B
pub const KV4_BLK_BYTES: usize = KV4_BLK_WORDS_BYTES + KV4_BLK_SCALES_BYTES; // 2176 B
/// Bytes of one 32-token WHT-KV4 page for one slot (both K and V, all NKV groups)
pub const KV4_PAGE_BYTES: usize = 2 * NKV * KV4_BLK_BYTES; // 34,816 B

/// Byte offset of `(slot, pid, which, g)` block inside a KV4 page pool of `n_pages` pages
#[inline]
pub fn blk_byte_off(n_pages: usize, pid: u32, slot: usize, which: usize, g: usize) -> usize {
    ((slot * n_pages + pid as usize) * 2 * NKV + which * NKV + g) * KV4_BLK_BYTES
}

/// Deterministic per-(slot, g, d) Rademacher sign in {-1.0, +1.0}.
/// Matches `kv4_rademacher_sign` in `src/hip_kv4.hip` bit-for-bit.
#[inline]
pub fn rademacher_sign(slot: u32, g: u32, d: u32) -> f32 {
    let mut h = slot.wrapping_mul(2_654_435_761)
        ^ g.wrapping_mul(2_246_822_519)
        ^ d.wrapping_mul(3_266_489_917);
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    if (h & 1) != 0 { -1.0 } else { 1.0 }
}

/// Exact normalized 128-point Walsh-Hadamard transform in-place (`H_128 * x`, self-inverse).
pub fn wht128_inplace(x: &mut [f32; HD]) {
    let mut step = 1usize;
    while step < HD {
        let mut i = 0usize;
        while i < HD {
            for j in 0..step {
                let a = x[i + j];
                let b = x[i + j + step];
                x[i + j] = a + b;
                x[i + j + step] = a - b;
            }
            i += step * 2;
        }
        step <<= 1;
    }
    const INV_SQRT_128: f32 = 0.08838834764831845;
    for v in x.iter_mut() {
        *v *= INV_SQRT_128;
    }
}

/// Forward orthogonal rotation `y = H_128 * (D_{slot,g} * x)`.
pub fn rotate_forward(slot: u32, g: u32, x: &[f32; HD]) -> [f32; HD] {
    let mut y = [0.0f32; HD];
    for d in 0..HD {
        y[d] = x[d] * rademacher_sign(slot, g, d as u32);
    }
    wht128_inplace(&mut y);
    y
}

/// Inverse orthogonal rotation `x = D_{slot,g} * (H_128 * y)`.
pub fn rotate_inverse(slot: u32, g: u32, y: &[f32; HD]) -> [f32; HD] {
    let mut x = *y;
    wht128_inplace(&mut x);
    for d in 0..HD {
        x[d] *= rademacher_sign(slot, g, d as u32);
    }
    x
}

/// Pack one rotated 128-dim vector into 16 u32 words (8 nibbles/word) + fp32 scale.
/// 16-level uniform symmetric quantization: levels `(-7.5, -6.5, ..., +7.5) * sc`.
pub fn pack_rotated_row(y: &[f32; HD]) -> ([u32; KV4_ROW_WORDS], f32) {
    let mx = y.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    if !(mx > 0.0) {
        return ([0x8888_8888; KV4_ROW_WORDS], 0.0);
    }
    let sc = (mx / 7.5f32).max(1e-7f32);
    let inv_sc = 1.0f32 / sc;
    let mut words = [0u32; KV4_ROW_WORDS];
    for w in 0..KV4_ROW_WORDS {
        let mut acc = 0u32;
        for n in 0..8 {
            let v = y[w * 8 + n];
            let q = ((v * inv_sc + 8.0f32).floor() as i32).clamp(0, 15) as u32;
            acc |= q << (n * 4);
        }
        words[w] = acc;
    }
    (words, sc)
}

/// Unpack one rotated 128-dim vector from 16 u32 words + fp32 scale.
pub fn unpack_rotated_row(words: &[u32; KV4_ROW_WORDS], sc: f32) -> [f32; HD] {
    let mut y = [0.0f32; HD];
    if sc == 0.0 {
        return y;
    }
    for w in 0..KV4_ROW_WORDS {
        let u = words[w];
        for n in 0..8 {
            let q = ((u >> (n * 4)) & 0xFu32) as f32;
            y[w * 8 + n] = (q - 7.5f32) * sc;
        }
    }
    y
}

/// Encode an unrotated K or V vector directly into `(words, scale)`.
pub fn encode_row(slot: u32, g: u32, x: &[f32; HD]) -> ([u32; KV4_ROW_WORDS], f32) {
    let y = rotate_forward(slot, g, x);
    pack_rotated_row(&y)
}

/// Decode `(words, scale)` back into original (unrotated) space.
pub fn decode_row(slot: u32, g: u32, words: &[u32; KV4_ROW_WORDS], sc: f32) -> [f32; HD] {
    let y = unpack_rotated_row(words, sc);
    rotate_inverse(slot, g, &y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_constants_are_aligned_and_compact() {
        assert_eq!(KV4_BLK_BYTES, 2176);
        assert_eq!(KV4_BLK_BYTES % 16, 0);
        assert_eq!(KV4_PAGE_BYTES, 34_816);
        assert_eq!((8 * KV4_PAGE_BYTES) % 4096, 0, "8 full slots per page must be 4 KiB aligned");
        assert!(KV4_PAGE_BYTES * 2 < crate::paged::page_bytes(1) * 11 / 10);
    }

    #[test]
    fn rotation_is_exact_orthogonal_and_preserves_dot_products() {
        let mut q = [0.0f32; HD];
        let mut k = [0.0f32; HD];
        for d in 0..HD {
            q[d] = ((d as f32 * 0.37).sin()) * 2.5;
            k[d] = ((d as f32 * 0.71).cos()) * 1.8 + if d == 17 { 12.0 } else { 0.0 };
        }
        let rq = rotate_forward(3, 5, &q);
        let rk = rotate_forward(3, 5, &k);
        let dot_orig: f32 = q.iter().zip(&k).map(|(a, b)| a * b).sum();
        let dot_rot: f32 = rq.iter().zip(&rk).map(|(a, b)| a * b).sum();
        assert!((dot_orig - dot_rot).abs() < 1e-4, "dot drift: {dot_orig} vs {dot_rot}");

        let k_back = rotate_inverse(3, 5, &rk);
        let max_err = k.iter().zip(&k_back).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "inverse rotation error {max_err}");
    }

    #[test]
    fn kv4_round_trip_handles_outliers_with_high_cosine() {
        // Channel outlier (typical LLM K/V vector): WHT spreads the spike before 4-bit quantisation
        let mut x = [0.0f32; HD];
        for d in 0..HD {
            x[d] = ((d as f32 * 1.13 + 0.4).sin()) * 0.7;
        }
        x[7] = 18.5;
        x[91] = -14.2;

        let (words, sc) = encode_row(2, 4, &x);
        let rec = decode_row(2, 4, &words, sc);

        let dot: f32 = x.iter().zip(&rec).map(|(a, b)| a * b).sum();
        let nx: f32 = x.iter().map(|a| a * a).sum::<f32>().sqrt();
        let nr: f32 = rec.iter().map(|a| a * a).sum::<f32>().sqrt();
        let cos = dot / (nx * nr);
        assert!(cos > 0.995, "WHT-KV4 cosine too low on outlier vector: {cos:.6}");
    }

    #[test]
    fn zero_row_round_trips_to_exact_zero() {
        let z = [0.0f32; HD];
        let (words, sc) = encode_row(0, 0, &z);
        assert_eq!(sc, 0.0);
        assert_eq!(decode_row(0, 0, &words, sc), z);
    }
}
