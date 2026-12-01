//! The K/V record as the kernels store it, for the host-side dev tools.
//!
//! An fp16 record is `HD` halves (`2` bytes per value). A kv8 record is `HD` int8s whose scale for
//! that (group, position) is packed into the **low bit of the first eight bytes**: bits 0..3 of bytes
//! 0..3 carry the high nibble of the 8-bit scale code and bytes 4..7 the low nibble. The low bit of a
//! stored value is forced to the same bit, which is why the quantiser rounds to the matching parity
//! there (src/kernels.hip `kv_quant`). Copy, relocate and page-share are byte copies, so a reader must
//! recover the scale from the row itself -- never re-quantise.
//!
//! This mirrors `kv_code` / `kv_scale` / `kv_vscale` / `kv_quant` in `src/kernels.hip` bit for bit;
//! the tests pin that. `f32_to_f16_bits` is the `h16` conversion the kernels write fp16 rows with
//! (and `Engine` stores its fp16 parameter buffers with).

/// `kv_scale`: code -> step size. The low three bits are a 0..7 exponent bias and the rest a biased
/// fp32 exponent with an 8..15 mantissa, so the step is `(8 + (c & 7)) * 2^(c >> 3 - 20)`.
pub fn scale(code: u32) -> f32 {
    (8 + (code & 7)) as f32 * f32::from_bits(((code >> 3) + 107) << 23)
}

/// the 8-bit scale code a kv8 row carries (`kv_vscale`)
pub fn scale_code(row: &[u8]) -> u32 {
    assert!(row.len() >= 8, "a kv8 row's scale lives in its first eight bytes");
    let w = |i: usize| u32::from_le_bytes([row[4 * i], row[4 * i + 1], row[4 * i + 2], row[4 * i + 3]]);
    let gather = |x: u32| (x & 0x0101_0101).wrapping_mul(0x0804_0201) >> 24;
    let (hi, lo) = (gather(w(0)), gather(w(1)));
    ((hi & 15) << 4) | (lo & 15)
}

/// `kv_code`: the smallest code whose step covers `mx` (`mx <= scale(code) * 126`)
pub fn code(mx: f32) -> u32 {
    if !(mx > 0.0) { return 0; }
    let t = mx / 126.0;
    let mut ex = (t.log2().floor() as i32).clamp(-17, 14);
    let mut m = ((t * (-ex as f32).exp2() * 8.0).ceil() as i32).clamp(8, 16);
    if m == 16 { m = 8; ex += 1; }
    let mut c = (((ex + 17) << 3) | (m - 8)).min(255) as u32;
    if scale(c) * 126.0 < mx && c < 255 { c += 1; }
    c
}

/// `kv_quant`: the stored value for lane `i` of a row with step `s` and bits `c`
pub fn quant(x: f32, s: f32, c: u32, i: usize) -> f32 {
    let y = x / s;
    let r = |v: f32| v.round_ties_even();
    if i < 8 {
        let b = ((c >> (7 - i)) & 1) as f32;
        (2.0 * r((y - b) * 0.5) + b).clamp(-127.0, 127.0)
    } else {
        r(y).clamp(-127.0, 127.0)
    }
}

/// f32 -> IEEE fp16, round to nearest even, subnormals preserved (the `h16` cast of `src/kernels.hip`)
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff { return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 }; }
    let e = exp - 127 + 15;
    if e >= 0x1f { return sign | 0x7c00; }
    if e <= 0 {
        if e < -10 { return sign; }
        let shift = (14 - e) as u32;            // 14..24, implicit mantissa bit included
        let m = mant | 0x0080_0000;
        let half = 1u32 << (shift - 1);
        let rem = m & ((1u32 << shift) - 1);
        let mut q = m >> shift;
        if rem > half || (rem == half && q & 1 == 1) { q += 1; }
        return sign | q as u16;                 // q == 0x400 promotes to the smallest normal
    }
    let mut e = e as u32;
    let mut m = mant >> 13;
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && m & 1 == 1) {
        m += 1;
        if m == 0x400 { m = 0; e += 1; }
    }
    if e >= 0x1f { return sign | 0x7c00; }
    sign | ((e as u16) << 10) | m as u16
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sg = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let e = ((h >> 10) & 31) as i32;
    let m = (h & 1023) as f32;
    match e {
        0 => sg * m * 2f32.powi(-24),
        31 => 0.0,
        _ => sg * (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

/// decode `HD` values of one record into `out` (`kvb` = 2 for fp16, 1 for kv8)
pub fn row_to_f32(row: &[u8], kvb: usize, out: &mut [f32]) {
    assert_eq!(out.len(), row.len() / kvb, "row width");
    if kvb == 2 {
        for (o, c) in out.iter_mut().zip(row.chunks_exact(2)) { *o = f16_to_f32(u16::from_le_bytes([c[0], c[1]])); }
    } else {
        let s = scale(scale_code(row));
        for (o, &c) in out.iter_mut().zip(row) { *o = (c as i8) as f32 * s; }
    }
}

/// one group's K or V row as f32, the way the kernels see it
pub fn row_to_f32_vec(row: &[u8], kvb: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; row.len() / kvb];
    row_to_f32(row, kvb, &mut v);
    v
}

/// decode `rows.len() / (row_elems * kvb)` records of `row_elems` values each; every kv8 record
/// carries its own scale, so this cannot be one `row_to_f32` over the concatenation
pub fn rows_to_f32_vec(rows: &[u8], kvb: usize, row_elems: usize) -> Vec<f32> {
    assert!(row_elems > 0 && rows.len() % (row_elems * kvb) == 0, "record width");
    let mut v = vec![0.0f32; rows.len() / kvb];
    for (r, o) in rows.chunks_exact(row_elems * kvb).zip(v.chunks_exact_mut(row_elems)) {
        row_to_f32(r, kvb, o);
    }
    v
}

/// encode `HD` values as one record (`kvb` = 2 fp16, 1 kv8 with the in-row scale)
pub fn f32_to_row(vals: &[f32], kvb: usize, out: &mut [u8]) {
    assert_eq!(out.len(), vals.len() * kvb, "row width");
    if kvb == 2 {
        for (c, &v) in out.chunks_exact_mut(2).zip(vals) { c.copy_from_slice(&f32_to_f16_bits(v).to_le_bytes()); }
    } else {
        let c = code(vals.iter().fold(0.0f32, |m, v| m.max(v.abs())));
        let s = scale(c);
        for (o, (i, &v)) in out.iter_mut().zip(vals.iter().enumerate()) {
            *o = quant(v, s, c, i) as i8 as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_code_covers_its_max_and_stays_in_range() {
        for mx in [1e-6f32, 1e-3, 0.1, 1.0, 7.25, 42.0, 1e4] {
            let c = code(mx);
            assert!(c <= 255);
            assert!(scale(c) * 126.0 >= mx, "code {c} does not cover {mx} (step {})", scale(c));
            // and the next code down would not, i.e. the code is minimal
            if c > 0 { assert!(scale(c - 1) * 126.0 < mx, "code {c} is not minimal for {mx}"); }
        }
        assert_eq!(code(0.0), 0);
        assert_eq!(code(-1.0), 0);
    }

    #[test]
    fn fp16_rows_round_trip_exactly() {
        let vals: Vec<f32> = vec![0.0, 1.0, -2.5, 0.125, 1024.0, -0.0625, 3.140625, -65504.0];
        let mut row = vec![0u8; vals.len() * 2];
        f32_to_row(&vals, 2, &mut row);
        assert_eq!(row_to_f32_vec(&row, 2), vals);
        // 1.0 is 0x3C00 and -2.5 is 0xC100, little-endian
        assert_eq!(&row[2..4], &[0x00, 0x3c]);
        assert_eq!(&row[4..6], &[0x00, 0xc1]);
    }

    #[test]
    fn kv8_rows_carry_their_scale_and_stay_within_a_step() {
        let vals: Vec<f32> = (0..128).map(|i| ((i as f32) - 64.0) * 0.03125).collect();
        let mut row = vec![0u8; vals.len()];
        f32_to_row(&vals, 1, &mut row);
        let s = scale(scale_code(&row));
        assert!(s > 0.0);
        // the scale covers the row's largest magnitude and every stored word matches `quant`
        assert!(s * 126.0 >= vals.iter().fold(0.0f32, |m, v| m.max(v.abs())));
        let back = row_to_f32_vec(&row, 1);
        for (i, (a, b)) in vals.iter().zip(&back).enumerate() {
            assert!((a - b).abs() <= s, "lane {i}: {a} -> {b} (step {s})");
            assert_eq!(*b, quant(*a, s, scale_code(&row), i) * s);
        }
        // the low bit of lanes 0..8 is the scale's bit, as the kernels write it
        let c = scale_code(&row);
        for i in 0..8 {
            assert_eq!((row[i] & 1) as u32, (c >> (7 - i)) & 1);
        }
    }

    #[test]
    fn a_zero_row_does_not_divide_by_zero() {
        let vals = vec![0.0f32; 128];
        let mut row = vec![0u8; 128];
        f32_to_row(&vals, 1, &mut row);
        assert!(scale(scale_code(&row)) > 0.0);
        assert!(row_to_f32_vec(&row, 1).iter().all(|v| *v == 0.0));
    }

    #[test]
    fn fp16_conversion_is_ieee_round_to_nearest_even() {
        assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits(65504.0), 0x7bff);      // largest finite
        assert_eq!(f32_to_f16_bits(65536.0), 0x7c00);      // overflows to inf, as (h16) does
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7c00);
        assert_eq!(f32_to_f16_bits(f32::from_bits(0x33800000)), 0x0001);   // 2^-24: smallest subnormal
        assert_eq!(f32_to_f16_bits(f32::from_bits(0x33000000)), 0x0000);   // 2^-25: tie to even
        assert_eq!(f32_to_f16_bits(f32::from_bits(0x33c00000)), 0x0002);   // 1.5 * 2^-24: tie up to even
    }

    #[test]
    fn subnormal_fp16_rows_round_trip() {
        let vals: Vec<f32> = vec![2f32.powi(-24), 3.0 * 2f32.powi(-24), -2f32.powi(-23), 65504.0];
        let mut row = vec![0u8; vals.len() * 2];
        f32_to_row(&vals, 2, &mut row);
        assert_eq!(row_to_f32_vec(&row, 2), vals);
    }

    #[test]
    fn each_record_decodes_with_its_own_scale() {
        // three kv8 records of very different magnitude: the first record's scale must not leak
        let recs: Vec<Vec<f32>> = vec![
            (0..64).map(|i| ((i as f32) - 32.0) * 1e-4).collect(),
            (0..64).map(|i| ((i as f32) - 32.0) * 3.0).collect(),
            (0..64).map(|i| ((i as f32) - 32.0) * 0.05).collect(),
        ];
        let mut rows = Vec::new();
        for r in &recs {
            let mut b = vec![0u8; r.len()];
            f32_to_row(r, 1, &mut b);
            rows.extend_from_slice(&b);
        }
        let all = rows_to_f32_vec(&rows, 1, 64);
        for i in 0..recs.len() {
            let one: Vec<u8> = rows[i * 64..(i + 1) * 64].to_vec();
            assert_eq!(&all[i * 64..(i + 1) * 64], &row_to_f32_vec(&one, 1)[..]);
        }
        assert_ne!(scale(scale_code(&rows[..64])), scale(scale_code(&rows[64..128])));
    }
}
