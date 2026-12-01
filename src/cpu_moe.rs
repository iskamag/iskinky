//! CPU expert FFN for the host-tiered MoE experts (AVX2 + FMA + F16C, no AVX-512 on Zen 2).
//!
//! `Inkling-2-Mini-Q4_K_M` is 16.3 GiB and the card has 16 GiB, so `tier::plan` leaves the experts of a
//! few layers in pinned host memory. The GPU then reads ~110 MiB per token over PCIe for them
//! (`k_moe_gu` + `k_moe_down` of the tiered layers), stalling the queue while it does. Those bytes have
//! to come out of host DRAM either way, so the cheaper route is to *compute* the tiered experts where
//! their weights already are and send only the results back: 9 KiB of FFN input down, 9 KiB of expert
//! output up, per tiered layer.
//!
//! What runs here is the whole branch the two kernels implement for one layer:
//!
//!   for each of the TOPK routed experts: gate/up rows (Q4_K) -> SiTU -> down rows (Q8_0 or Q5_0)
//!   y = sum_k w_k * down_k(act_k)                (the weighted sum `k_moe_down` folds in)
//!
//! The short-conv post-epilogue and the residual stay on the GPU (`k_postconv_b` + `k_state_upd`, the same
//! pair the batched path uses), so the conv state never leaves the device.
//!
//! Numerics follow ggml's integer path for these formats, which is also what the parity oracle
//! (llama.cpp) computes: activations are quantized to Q8_K (Q4_K inputs) / Q8_0 (Q8_0, Q5_0 inputs), the
//! products use `_mm256_maddubs_epi16`, and the weight scale is applied in 16-bit before the pair sum.
//! `row_*_ref` are scalar transcriptions of the same integer algorithm; the unit tests compare the SIMD
//! kernels against them, so a wrong nibble order or scale index shows up as an exact mismatch rather
//! than as a small numeric drift.
//!
//! Designed from Strata's CPU kernels (`engine/include/strata/kernels/cpu/{expert,pool,kq_avx2}`): the row
//! loop is the outermost parallelism, the activation is quantized once per layer (not once per expert),
//! and the accumulator stays a vector until the end of the row.

use std::arch::x86_64::*;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

pub const E: usize = crate::engine::E;
pub const FF: usize = crate::engine::FF;
pub const TOPK: usize = crate::engine::TOPK;

const QK: usize = 256; // Q4_K / IQ4_XS elements per block
const GU_BLOCK: usize = 144; // bytes per Q4_K block
const GU_IQ4XS_BLOCK: usize = 136; // bytes per IQ4_XS block (fp16 d + u16 scales_h + 4 B scales_l + 128 B qs)
const DN_Q8_BLOCK: usize = 34; // bytes per Q8_0 block
const DN_Q5_BLOCK: usize = 22; // bytes per Q5_0 block
const DN_IQ4NL_BLOCK: usize = 18; // bytes per IQ4_NL block (fp16 d + 16 B qs)
const QK8: usize = 32; // activation elements per Q8_0/Q8_K chunk

/// ggml non-linear 4-bit codebook shared by IQ4_NL (type 20) and IQ4_XS (type 23).
const KV_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// Gate+up expert weight quant type.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GuTy { Q4K, Iq4Xs }

/// Down-projection expert weight quant type.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DnTy { Q8_0, Q5_0, Iq4Nl }

impl GuTy {
    pub fn from_gguf(ty: u32) -> Option<Self> {
        match ty {
            12 => Some(GuTy::Q4K),   // T_Q4_K
            23 => Some(GuTy::Iq4Xs), // T_IQ4_XS
            _ => None,
        }
    }
    #[inline]
    pub fn block_bytes(self) -> usize {
        match self { GuTy::Q4K => GU_BLOCK, GuTy::Iq4Xs => GU_IQ4XS_BLOCK }
    }
}

impl DnTy {
    pub fn from_gguf(ty: u32) -> Option<Self> {
        match ty {
            8 => Some(DnTy::Q8_0),   // T_Q8_0
            6 => Some(DnTy::Q5_0),   // T_Q5_0
            20 => Some(DnTy::Iq4Nl), // T_IQ4_NL
            _ => None,
        }
    }
    #[inline]
    pub fn block_bytes(self) -> usize {
        match self { DnTy::Q8_0 => DN_Q8_BLOCK, DnTy::Q5_0 => DN_Q5_BLOCK, DnTy::Iq4Nl => DN_IQ4NL_BLOCK }
    }
}

const H2D: i32 = 1;
const D2H: i32 = 2;

#[link(name = "amdhip64")]
extern "C" {
    fn hipMemcpyAsync(dst: *mut std::ffi::c_void, src: *const std::ffi::c_void, n: usize, kind: i32, s: crate::hip::Stream) -> i32;
    fn hipStreamSynchronize(s: crate::hip::Stream) -> i32;
}

/// Physical cores (Linux `/proc/cpuinfo`: `cpu cores` per socket, one socket assumed), falling back to
/// the logical count when the file is not readable.
fn physical_cores() -> usize {
    let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|t| {
            t.lines()
                .find(|l| l.starts_with("cpu cores"))
                .and_then(|l| l.split(':').nth(1))
                .and_then(|v| v.trim().parse::<usize>().ok())
        })
        .map(|c| c.min(logical).max(1))
        .unwrap_or(logical)
}

// ------------------------------------------------------------------------------------ half / helpers

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn h2f(bits: u16) -> f32 { _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32))) }

#[inline]
unsafe fn rd_u16(p: *const u8) -> u16 { std::ptr::read_unaligned(p as *const u16) }

#[inline]
unsafe fn rd_u32(p: *const u8) -> u32 { std::ptr::read_unaligned(p as *const u32) }

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn hsum_i32(v: __m256i) -> i32 {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let mut s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    _mm_cvtsi128_si32(s)
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn hsum_f32(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let mut s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    _mm_cvtss_f32(s)
}

#[inline]
fn sigm(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }

/// SiTU, exactly as `k_moe_gu`'s tail computes it.
#[inline]
fn situ(g: f32, u: f32, beta: f32, lbeta: f32) -> f32 {
    beta * (g / beta).tanh() * sigm(g) * (if lbeta > 0.0 { lbeta * (u / lbeta).tanh() } else { u })
}

// ------------------------------------------------------------------------------ activation quantization

/// Q8_K (ggml's layout: one f32 scale per 256, 16 bsums of 16) for the gate/up input vector.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn quantize_q8k(x: *const f32, nb: usize, d: *mut f32, qs: *mut i8, bs: *mut i16) {
    for b in 0..nb {
        let xb = x.add(b * QK);
        // ggml picks the *signed* value of the largest magnitude, which sets the code direction
        let mut amax = 0.0f32;
        let mut max = 0.0f32;
        for j in 0..QK {
            let v = *xb.add(j);
            let a = v.abs();
            if a > amax {
                amax = a;
                max = v;
            }
        }
        if amax == 0.0 {
            *d.add(b) = 0.0;
            std::ptr::write_bytes(qs.add(b * QK), 0, QK);
            std::ptr::write_bytes(bs.add(b * 16), 0, 32);
            continue;
        }
        let iscale = -128.0f32 / max;
        let visc = _mm256_set1_ps(iscale);
        for j in 0..QK / 8 {
            let v = _mm256_mul_ps(_mm256_loadu_ps(xb.add(j * 8)), visc);
            let r = _mm256_round_ps(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            let mut i = _mm256_cvtps_epi32(r);
            i = _mm256_min_epi32(i, _mm256_set1_epi32(127)); // ggml clamps at 127, so the peak code is -128
            i = _mm256_max_epi32(i, _mm256_set1_epi32(-128));
            let lo = _mm256_castsi256_si128(i);
            let hi = _mm256_extracti128_si256(i, 1);
            let p16 = _mm_packs_epi32(lo, hi); // 8 x i16
            let p8 = _mm_packs_epi16(p16, p16); // low 8 bytes are the values
            _mm_storel_epi64(qs.add(b * QK + j * 8) as *mut __m128i, p8);
        }
        for j in 0..16 {
            let mut s = 0i32;
            for i in 0..16 {
                s += *qs.add(b * QK + j * 16 + i) as i32;
            }
            *bs.add(b * 16 + j) = s as i16;
        }
        *d.add(b) = 1.0 / iscale;
    }
}

/// Q8_0 (ggml: one f32-in-fp16 scale per 32) for one expert's intermediate vector.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn quantize_q8_0(x: *const f32, nb: usize, d: *mut f32, qs: *mut i8) {
    for b in 0..nb {
        let xb = x.add(b * QK8);
        let v0 = _mm256_loadu_ps(xb);
        let v1 = _mm256_loadu_ps(xb.add(8));
        let v2 = _mm256_loadu_ps(xb.add(16));
        let v3 = _mm256_loadu_ps(xb.add(24));
        let mask = _mm256_set1_ps(-0.0);
        let m = _mm256_max_ps(
            _mm256_max_ps(_mm256_andnot_ps(mask, v0), _mm256_andnot_ps(mask, v1)),
            _mm256_max_ps(_mm256_andnot_ps(mask, v2), _mm256_andnot_ps(mask, v3)),
        );
        let m = _mm256_max_ps(m, _mm256_permute2f128_ps(m, m, 1));
        let m = _mm256_max_ps(m, _mm256_shuffle_ps(m, m, 0b00_11_10_11));
        let m = _mm256_max_ps(m, _mm256_permutevar8x32_ps(m, _mm256_set1_epi32(1)));
        let amax = _mm256_cvtss_f32(m);
        let dsc = amax / 127.0;
        let inv = if dsc != 0.0 { 1.0 / dsc } else { 0.0 };
        *d.add(b) = dsc;
        let vinv = _mm256_set1_ps(inv);
        for j in 0..4 {
            let v = _mm256_mul_ps(_mm256_loadu_ps(xb.add(j * 8)), vinv);
            let r = _mm256_round_ps(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            let i = _mm256_cvtps_epi32(r);
            let i = _mm256_min_epi32(i, _mm256_set1_epi32(127));
            let i = _mm256_max_epi32(i, _mm256_set1_epi32(-128));
            let lo = _mm256_castsi256_si128(i);
            let hi = _mm256_extracti128_si256(i, 1);
            let p16 = _mm_packs_epi32(lo, hi);
            let p8 = _mm_packs_epi16(p16, p16);
            _mm_storel_epi64(qs.add(b * QK8 + j * 8) as *mut __m128i, p8);
        }
    }
}

// ------------------------------------------------------------------------------------- row dot products

/// 8 six-bit scales and 8 six-bit mins out of a Q4_K block's 12 scale bytes.
#[inline]
unsafe fn q4k_scales(sc: *const u8, scl: &mut [i16; 8], mn: &mut [i16; 8]) {
    const K1: u32 = 0x3f3f_3f3f;
    const K2: u32 = 0x0f0f_0f0f;
    const K3: u32 = 0x0303_0303;
    let s0 = rd_u32(sc);
    let s1 = rd_u32(sc.add(4));
    let s2 = rd_u32(sc.add(8));
    let mut u = [0u32; 4];
    u[0] = s0 & K1;
    let aux = s1 & K1;
    u[1] = (s2 & K2) | (((s0 >> 6) & K3) << 4);
    u[2] = aux;
    u[3] = ((s2 >> 4) & K2) | (((s1 >> 6) & K3) << 4);
    let b = std::slice::from_raw_parts(u.as_ptr() as *const u8, 16);
    for j in 0..8 {
        scl[j] = b[j] as i16;
        mn[j] = b[8 + j] as i16;
    }
}

/// One Q4_K row against a Q8_K activation: the quantized dot `k_moe_gu`'s `dot_q4k` computes in f32.
///
/// Everything the block needs stays in registers: the 12 scale bytes are unpacked into four u32 words
/// (`u0..u3`, four 6-bit fields each), the 6-bit scales/mins are broadcast straight out of them, and the
/// min correction is one `hadd` + one `madd` over the Q8_K bsums. Doing the same thing through byte
/// arrays measured 10x slower: each partial-load re-read of a just-stored stack array stalls on store
/// forwarding, and there are 32 of them per block.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn row_q4k_q8k(w: *const u8, nb: usize, xd: *const f32, xq: *const i8, xb: *const i16) -> f32 {
    const K1: u32 = 0x3f3f_3f3f;
    const K2: u32 = 0x0f0f_0f0f;
    const K3: u32 = 0x0303_0303;
    let m4 = _mm256_set1_epi8(0x0f);
    let mut accf = 0.0f32;
    for b in 0..nb {
        let blk = w.add(b * GU_BLOCK);
        let d = h2f(rd_u16(blk));
        let dm = h2f(rd_u16(blk.add(2)));
        let s0 = rd_u32(blk.add(4));
        let s1 = rd_u32(blk.add(8));
        let s2 = rd_u32(blk.add(12));
        let u0 = s0 & K1; // scales 0..4
        let u1 = (s2 & K2) | (((s0 >> 6) & K3) << 4); // scales 4..8
        let u2 = s1 & K1; // mins 0..4
        let u3 = ((s2 >> 4) & K2) | (((s1 >> 6) & K3) << 4); // mins 4..8
        // 16 unsigned bytes -> 8 scale u16 then 8 min u16
        let sm = _mm256_cvtepu8_epi16(_mm_set_epi32(u3 as i32, u2 as i32, u1 as i32, u0 as i32));
        let scs = _mm256_extracti128_si256(sm, 0);
        let mns = _mm256_extracti128_si256(sm, 1);
        let qs = blk.add(16);
        let a = xq.add(b * QK);
        let mut acc = _mm256_setzero_si256();
        macro_rules! dot64 {
            ($j:expr) => {{
                let q = _mm256_loadu_si256(qs.add(32 * $j) as *const __m256i);
                let lo = _mm256_and_si256(q, m4);
                let hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
                let al = _mm256_loadu_si256(a.add(64 * $j) as *const __m256i);
                let ah = _mm256_loadu_si256(a.add(64 * $j + 32) as *const __m256i);
                let sl = _mm256_set1_epi16(_mm_extract_epi16(scs, 2 * $j) as i16);
                let sh = _mm256_set1_epi16(_mm_extract_epi16(scs, 2 * $j + 1) as i16);
                let pl = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, al), sl);
                let ph = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, ah), sh);
                acc = _mm256_add_epi32(acc, _mm256_add_epi32(pl, ph));
            }};
        }
        dot64!(0);
        dot64!(1);
        dot64!(2);
        dot64!(3);
        let iv = hsum_i32(acc);
        // min correction: the 16 bsums (sums of 16 Q8_K codes) pair up into the 8 sub-block sums
        let bs = _mm256_loadu_si256(xb.add(b * 16) as *const __m256i);
        let b32 = _mm256_hadd_epi16(bs, bs); // lane 0: sums of bsums 0..8, lane 1: 8..16 (4 + 4, then repeated)
        let ssum = _mm_unpacklo_epi64(_mm256_castsi256_si128(b32), _mm256_extracti128_si256(b32, 1)); // s0..s7
        let prod = _mm_madd_epi16(ssum, mns);
        let mt = _mm_cvtsi128_si32(prod)
            + _mm_extract_epi32(prod, 1)
            + _mm_extract_epi32(prod, 2)
            + _mm_extract_epi32(prod, 3);
        let xdb = *xd.add(b);
        accf += xdb * (d * iv as f32 - dm * mt as f32);
    }
    accf
}

/// One Q8_0 row against a Q8_0 activation.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn row_q8_0_q8(w: *const u8, nb: usize, ad: *const f32, aq: *const i8) -> f32 {
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    for b in 0..nb {
        let blk = w.add(b * DN_Q8_BLOCK);
        let dw = h2f(rd_u16(blk));
        let q = _mm256_loadu_si256(blk.add(2) as *const __m256i);
        let a = _mm256_loadu_si256(aq.add(b * QK8) as *const __m256i);
        let au = _mm256_sign_epi8(a, a); // |a|, the unsigned operand
        let qs = _mm256_sign_epi8(q, a); // q * sign(a)
        let p16 = _mm256_maddubs_epi16(au, qs);
        let p32 = _mm256_madd_epi16(p16, ones);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(dw * *ad.add(b)), acc);
    }
    hsum_f32(acc)
}

/// The 32 one-bit mask bytes of a Q5_0 high-bit word (ggml's `bytes_from_bits_32`).
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn bits_to_bytes(x: u32) -> __m256i {
    let shuf = _mm256_set_epi64x(
        0x0303_0303_0303_0303,
        0x0202_0202_0202_0202,
        0x0101_0101_0101_0101,
        0x0000_0000_0000_0000,
    );
    let bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(x as i32), shuf);
    let bit_mask = _mm256_set1_epi64x(0x7fbfdfeff7fbfdfeu64 as i64);
    _mm256_cmpeq_epi8(_mm256_or_si256(bytes, bit_mask), _mm256_set1_epi64x(-1))
}

/// One Q5_0 row against a Q8_0 activation.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn row_q5_0_q8(w: *const u8, nb: usize, ad: *const f32, aq: *const i8) -> f32 {
    let m4 = _mm256_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    for b in 0..nb {
        let blk = w.add(b * DN_Q5_BLOCK);
        let dw = h2f(rd_u16(blk));
        let qh = rd_u32(blk.add(2));
        let qs = _mm_loadu_si128(blk.add(6) as *const __m128i);
        let nib = _mm256_insertf128_si256(_mm256_castsi128_si256(qs), _mm_srli_epi16(qs, 4), 1);
        let codes = _mm256_and_si256(nib, m4);
        let hb = _mm256_and_si256(bits_to_bytes(qh), _mm256_set1_epi8(0x10));
        // 5-bit unsigned code -> signed value: order matches the 16-byte nibble layout of Q5_0
        let vals = _mm256_sub_epi8(_mm256_or_si256(codes, hb), _mm256_set1_epi8(16));
        let a = _mm256_loadu_si256(aq.add(b * QK8) as *const __m256i);
        let au = _mm256_sign_epi8(a, a);
        let qv = _mm256_sign_epi8(vals, a);
        let p16 = _mm256_maddubs_epi16(au, qv);
        let p32 = _mm256_madd_epi16(p16, ones);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(dw * *ad.add(b)), acc);
    }
    hsum_f32(acc)
}

/// One IQ4_XS row (136 B / 256 weights) against a Q8_K activation.
/// Uses a single `vpshufb` per 32 weights to map 4-bit nibbles through `KV_IQ4NL` (`[-127, 113]`).
/// Because `KV_IQ4NL` never holds -128, `_mm256_sign_epi8` + `_mm256_maddubs_epi16` never saturates
/// even when the Q8_K peak activation is -128 (`128 * 127 * 2 = 32512 <= 32767`).
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn row_iq4xs_q8k(w: *const u8, nb: usize, xd: *const f32, xq: *const i8) -> f32 {
    let lut128 = _mm_loadu_si128(KV_IQ4NL.as_ptr() as *const __m128i);
    let lut = _mm256_broadcastsi128_si256(lut128);
    let m4_128 = _mm_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let mut accf = 0.0f32;
    for b in 0..nb {
        let blk = w.add(b * GU_IQ4XS_BLOCK);
        let d = h2f(rd_u16(blk));
        let scales_h = rd_u16(blk.add(2)) as u32;
        let scales_l = rd_u32(blk.add(4));
        let qs = blk.add(8);
        let abase = xq.add(b * QK);
        let mut blk_i32 = _mm256_setzero_si256();
        for ib in 0..8usize {
            let ls = (((scales_l >> (4 * ib)) & 0xFu32) | (((scales_h >> (2 * ib)) & 0x3u32) << 4)) as i32 - 32;
            let q16 = _mm_loadu_si128(qs.add(16 * ib) as *const __m128i);
            let lo = _mm_and_si128(q16, m4_128);
            let hi = _mm_and_si128(_mm_srli_epi16(q16, 4), m4_128);
            let nib = _mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1);
            let vals = _mm256_shuffle_epi8(lut, nib);
            let a = _mm256_loadu_si256(abase.add(32 * ib) as *const __m256i);
            let au = _mm256_sign_epi8(a, a);
            let qv = _mm256_sign_epi8(vals, a);
            let p16 = _mm256_maddubs_epi16(au, qv);
            let p32 = _mm256_madd_epi16(p16, ones);
            blk_i32 = _mm256_add_epi32(blk_i32, _mm256_mullo_epi32(p32, _mm256_set1_epi32(ls)));
        }
        accf += *xd.add(b) * d * (hsum_i32(blk_i32) as f32);
    }
    accf
}

/// One IQ4_NL row (18 B / 32 weights) against a Q8_0 activation.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn row_iq4nl_q8(w: *const u8, nb: usize, ad: *const f32, aq: *const i8) -> f32 {
    let lut128 = _mm_loadu_si128(KV_IQ4NL.as_ptr() as *const __m128i);
    let lut = _mm256_broadcastsi128_si256(lut128);
    let m4_128 = _mm_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    for b in 0..nb {
        let blk = w.add(b * DN_IQ4NL_BLOCK);
        let dw = h2f(rd_u16(blk));
        let q16 = _mm_loadu_si128(blk.add(2) as *const __m128i);
        let lo = _mm_and_si128(q16, m4_128);
        let hi = _mm_and_si128(_mm_srli_epi16(q16, 4), m4_128);
        let nib = _mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1);
        let vals = _mm256_shuffle_epi8(lut, nib);
        let a = _mm256_loadu_si256(aq.add(b * QK8) as *const __m256i);
        let au = _mm256_sign_epi8(a, a);
        let qv = _mm256_sign_epi8(vals, a);
        let p16 = _mm256_maddubs_epi16(au, qv);
        let p32 = _mm256_madd_epi16(p16, ones);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(dw * *ad.add(b)), acc);
    }
    hsum_f32(acc)
}

// ------------------------------------------------------------------------------- scalar references

/// Scalar transcription of `row_q4k_q8k` (same integer algorithm, same order of float combines).
pub fn row_q4k_q8k_ref(w: &[u8], nb: usize, xd: &[f32], xq: &[i8], xb: &[i16]) -> f32 {
    let mut accf = 0.0f32;
    for b in 0..nb {
        let blk = &w[b * GU_BLOCK..];
        let d = f16_at(blk, 0);
        let dm = f16_at(blk, 2);
        let (scl, mn) = q4k_scales_ref(&blk[4..16]);
        let qs = &blk[16..144];
        let a = &xq[b * QK..b * QK + QK];
        let mut iv = 0i64;
        for j in 0..4 {
            for l in 0..32 {
                let q = qs[32 * j + l];
                let lo = (q & 0xF) as i64;
                let hi = (q >> 4) as i64;
                iv += lo * scl[2 * j] as i64 * a[64 * j + l] as i64;
                iv += hi * scl[2 * j + 1] as i64 * a[64 * j + 32 + l] as i64;
            }
        }
        let bb = &xb[b * 16..b * 16 + 16];
        let mut mt = 0i64;
        for j in 0..8 {
            mt += mn[j] as i64 * (bb[2 * j] as i64 + bb[2 * j + 1] as i64);
        }
        accf += xd[b] * (d * iv as f32 - dm * mt as f32);
    }
    accf
}

pub fn row_q8_0_q8_ref(w: &[u8], nb: usize, ad: &[f32], aq: &[i8]) -> f32 {
    let mut acc = 0.0f32;
    for b in 0..nb {
        let blk = &w[b * DN_Q8_BLOCK..];
        let dw = f16_at(blk, 0);
        let mut s = 0i64;
        for l in 0..QK8 {
            s += blk[2 + l] as i8 as i64 * aq[b * QK8 + l] as i64;
        }
        acc += dw * ad[b] * s as f32;
    }
    acc
}

pub fn row_q5_0_q8_ref(w: &[u8], nb: usize, ad: &[f32], aq: &[i8]) -> f32 {
    let mut acc = 0.0f32;
    for b in 0..nb {
        let blk = &w[b * DN_Q5_BLOCK..];
        let dw = f16_at(blk, 0);
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let mut s = 0i64;
        for l in 0..32 {
            let nib = if l < 16 { blk[6 + l] & 0xF } else { blk[6 + l - 16] >> 4 };
            let hi = ((qh >> l) & 1) as u8;
            let v = (nib | (hi << 4)) as i32 - 16;
            s += v as i64 * aq[b * QK8 + l] as i64;
        }
        acc += dw * ad[b] * s as f32;
    }
    acc
}

pub fn row_iq4xs_q8k_ref(w: &[u8], nb: usize, xd: &[f32], xq: &[i8]) -> f32 {
    let mut accf = 0.0f32;
    for b in 0..nb {
        let blk = &w[b * GU_IQ4XS_BLOCK..];
        let d = f16_at(blk, 0);
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]) as u32;
        let scales_l = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        let qs = &blk[8..136];
        let a = &xq[b * QK..b * QK + QK];
        let mut blk_sum = 0i64;
        for ib in 0..8usize {
            let ls = (((scales_l >> (4 * ib)) & 0xFu32) | (((scales_h >> (2 * ib)) & 0x3u32) << 4)) as i64 - 32;
            let mut s = 0i64;
            for l in 0..16usize {
                let q = qs[16 * ib + l];
                let vlo = KV_IQ4NL[(q & 0xF) as usize] as i64;
                let vhi = KV_IQ4NL[(q >> 4) as usize] as i64;
                s += vlo * a[32 * ib + l] as i64 + vhi * a[32 * ib + 16 + l] as i64;
            }
            blk_sum += ls * s;
        }
        accf += xd[b] * d * blk_sum as f32;
    }
    accf
}

pub fn row_iq4nl_q8_ref(w: &[u8], nb: usize, ad: &[f32], aq: &[i8]) -> f32 {
    let mut acc = 0.0f32;
    for b in 0..nb {
        let blk = &w[b * DN_IQ4NL_BLOCK..];
        let dw = f16_at(blk, 0);
        let mut s = 0i64;
        for l in 0..16usize {
            let q = blk[2 + l];
            let vlo = KV_IQ4NL[(q & 0xF) as usize] as i64;
            let vhi = KV_IQ4NL[(q >> 4) as usize] as i64;
            s += vlo * aq[b * QK8 + l] as i64 + vhi * aq[b * QK8 + 16 + l] as i64;
        }
        acc += dw * ad[b] * s as f32;
    }
    acc
}

fn f16_at(b: &[u8], off: usize) -> f32 {
    let bits = u16::from_le_bytes([b[off], b[off + 1]]);
    f16_bits_to_f32(bits)
}

pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let man = (bits & 0x3FF) as u32;
    let f = if exp == 0 {
        if man == 0 {
            sign << 31
        } else {
            // subnormal
            let mut e = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (sign << 31) | ((e as u32) << 23) | ((m & 0x3FF) << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xFF << 23) | (man << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(f)
}

fn q4k_scales_ref(sc: &[u8]) -> ([u8; 8], [u8; 8]) {
    const K1: u32 = 0x3f3f_3f3f;
    const K2: u32 = 0x0f0f_0f0f;
    const K3: u32 = 0x0303_0303;
    let s0 = u32::from_le_bytes([sc[0], sc[1], sc[2], sc[3]]);
    let s1 = u32::from_le_bytes([sc[4], sc[5], sc[6], sc[7]]);
    let s2 = u32::from_le_bytes([sc[8], sc[9], sc[10], sc[11]]);
    let mut u = [0u32; 4];
    u[0] = s0 & K1;
    let aux = s1 & K1;
    u[1] = (s2 & K2) | (((s0 >> 6) & K3) << 4);
    u[2] = aux;
    u[3] = ((s2 >> 4) & K2) | (((s1 >> 6) & K3) << 4);
    let mut scl = [0u8; 8];
    let mut mn = [0u8; 8];
    let bytes: [u8; 16] = unsafe { std::mem::transmute(u) };
    scl.copy_from_slice(&bytes[0..8]);
    mn.copy_from_slice(&bytes[8..16]);
    (scl, mn)
}

// ---------------------------------------------------------------------------------- quantizers (ref)

pub fn quantize_q8k_ref(x: &[f32], d: &mut [f32], qs: &mut [i8], bs: &mut [i16]) {
    let nb = x.len() / QK;
    for b in 0..nb {
        let mut amax = 0.0f32;
        let mut max = 0.0f32;
        for j in 0..QK {
            let v = x[b * QK + j];
            if v.abs() > amax {
                amax = v.abs();
                max = v;
            }
        }
        if amax == 0.0 {
            d[b] = 0.0;
            for j in 0..QK { qs[b * QK + j] = 0; }
            for j in 0..16 { bs[b * 16 + j] = 0; }
            continue;
        }
        let iscale = -128.0f32 / max;
        for j in 0..QK {
            let v = (iscale * x[b * QK + j]).round() as i32;
            qs[b * QK + j] = v.min(127).max(-128) as i8;
        }
        for j in 0..16 {
            let mut s = 0i32;
            for i in 0..16 { s += qs[b * QK + j * 16 + i] as i32; }
            bs[b * 16 + j] = s as i16;
        }
        d[b] = 1.0 / iscale;
    }
}

pub fn quantize_q8_0_ref(x: &[f32], d: &mut [f32], qs: &mut [i8]) {
    let nb = x.len() / QK8;
    for b in 0..nb {
        let mut amax = 0.0f32;
        for j in 0..QK8 { amax = amax.max(x[b * QK8 + j].abs()); }
        let dsc = amax / 127.0;
        let inv = if dsc != 0.0 { 1.0 / dsc } else { 0.0 };
        d[b] = dsc;
        for j in 0..QK8 {
            let v = (inv * x[b * QK8 + j]).round() as i32;
            qs[b * QK8 + j] = v.min(127).max(-128) as i8;
        }
    }
}

// ----------------------------------------------------------------------------------------- worker pool

/// Which halves of the FFN a job computes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Both,
    Gu,
    Dn,
}

/// One layer's work. Addresses are `usize` so the descriptor is trivially `Send`; the pool's barriers are
/// what make the raw-pointer access sound (the caller blocks until every worker is done).
#[derive(Clone, Copy)]
struct Job {
    gu: usize,
    gu_row: usize,
    gu_ty: GuTy,
    dn: usize,
    dn_row: usize,
    dn_ty: DnTy,
    sel: [i32; TOPK],
    w: [f32; TOPK],
    xd: usize,
    xq: usize,
    xb: usize,
    act: usize,
    actd: usize,
    actq: usize,
    out: usize,
    beta: f32,
    lbeta: f32,
    nthreads: usize,
    phase: Phase,
}

struct Pool {
    workers: usize, // spawned threads (the caller works too)
    gen: AtomicU64,
    done: AtomicUsize,
    bar: AtomicUsize,
    quit: AtomicBool,
    failed: AtomicBool,
    mx: Mutex<()>,
    cv: Condvar,
    job: Mutex<Option<Job>>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

// The job descriptor only holds addresses; ownership is enforced by the barrier protocol.
unsafe impl Send for Pool {}
unsafe impl Sync for Pool {}

impl Pool {
    fn new(workers: usize) -> Pool {
        Pool {
            workers,
            gen: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            bar: AtomicUsize::new(0),
            quit: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            mx: Mutex::new(()),
            cv: Condvar::new(),
            job: Mutex::new(None),
            handles: Vec::new(),
        }
    }

    /// Spawn the workers. They keep a raw pointer to this pool, so it must never move afterwards: it is
    /// owned by a `Box` (`CpuMoe::pool`) and `Drop for Pool` joins every thread before the memory goes away.
    fn start(&mut self) {
        for id in 1..=self.workers {
            // SAFETY: the pool outlives its threads (joined in Drop) and hands out no references.
            let p: &'static Pool = unsafe { &*(self as *const Pool) };
            self.handles.push(std::thread::spawn(move || p.worker(id)));
        }
    }

    fn worker(&self, id: usize) {
        let mut seen = 0u64;
        loop {
            let mut guard = self.mx.lock().unwrap();
            loop {
                if self.quit.load(Ordering::Relaxed) {
                    return;
                }
                let g = self.gen.load(Ordering::Acquire);
                if g != seen {
                    seen = g;
                    break;
                }
                guard = self.cv.wait(guard).unwrap();
            }
            drop(guard);
            let job = { self.job.lock().unwrap().unwrap() };
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_share(self, id, job)));
            if r.is_err() {
                self.failed.store(true, Ordering::Relaxed);
            }
            self.done.fetch_add(1, Ordering::AcqRel);
        }
    }

    fn barrier(&self, n: usize) {
        let v = self.bar.fetch_add(1, Ordering::AcqRel) + 1;
        if v == n {
            self.bar.store(0, Ordering::Release);
        } else {
            while self.bar.load(Ordering::Acquire) != 0 {
                std::hint::spin_loop();
            }
        }
    }

    /// Publish `job`, work on share 0, and return once every worker has finished it.
    fn run(&self, job: Job) {
        if self.workers == 0 {
            run_share(self, 0, job);
            return;
        }
        {
            let _g = self.mx.lock().unwrap();
            *self.job.lock().unwrap() = Some(job);
            self.done.store(0, Ordering::Relaxed);
            self.gen.fetch_add(1, Ordering::Release);
            self.cv.notify_all();
        }
        run_share(self, 0, job);
        while self.done.load(Ordering::Acquire) < self.workers {
            std::hint::spin_loop();
        }
        if self.failed.swap(false, Ordering::Relaxed) {
            panic!("cpu_moe: a worker thread panicked (see the panic message above)");
        }
    }
}

impl Drop for Pool {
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

/// Worker `id` of `n`: gate/up + SiTU for its share of the (expert, row) pairs, then the down rows.
fn run_share(pool: &Pool, id: usize, job: Job) {
    let n = job.nthreads;
    unsafe {
        let j = &job;
        // ---- phase 1: gate/up rows and SiTU. A share is a whole number of 32-value blocks so the
        // Q8_0 quantization of the intermediate at the end of the share covers complete blocks.
        if job.phase != Phase::Dn {
            let nblk = TOPK * (FF / QK8); // 8 experts x 36 blocks of 32
            let per = nblk.div_ceil(n);
            let b0 = (id * per).min(nblk);
            let b1 = ((id + 1) * per).min(nblk);
            if b0 < b1 {
                gu_share(j, b0, b1);
            }
        }
        if job.phase == Phase::Both {
            pool.barrier(n);
        }
        // ---- phase 2: down rows, each summing the weighted contribution of all TOPK experts
        if job.phase != Phase::Gu {
            let per_r = E.div_ceil(n);
            let r0 = (id * per_r).min(E);
            let r1 = ((id + 1) * per_r).min(E);
            if r0 < r1 {
                down_share(j, r0, r1);
            }
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gu_share(j: &Job, b0: usize, b1: usize) {
    let gu = j.gu as *const u8;
    let gu_expert = j.gu_row * 2 * FF;
    let nb = j.gu_row / j.gu_ty.block_bytes();
    let xd = j.xd as *const f32;
    let xq = j.xq as *const i8;
    let xb = j.xb as *const i16;
    let act = j.act as *mut f32;
    for b in b0..b1 {
        // b counts (slot, 32-value block): slot k holds the expert the router picked, `sel[k]`
        let k = b / (FF / QK8);
        let e = j.sel[k] as usize;
        let i0 = (b % (FF / QK8)) * QK8;
        let base = gu.add(e * gu_expert);
        match j.gu_ty {
            GuTy::Q4K => {
                for i in i0..i0 + QK8 {
                    let g = row_q4k_q8k(base.add(i * j.gu_row), nb, xd, xq, xb);
                    let u = row_q4k_q8k(base.add((FF + i) * j.gu_row), nb, xd, xq, xb);
                    *act.add(k * FF + i) = situ(g, u, j.beta, j.lbeta);
                }
            }
            GuTy::Iq4Xs => {
                for i in i0..i0 + QK8 {
                    let g = row_iq4xs_q8k(base.add(i * j.gu_row), nb, xd, xq);
                    let u = row_iq4xs_q8k(base.add((FF + i) * j.gu_row), nb, xd, xq);
                    *act.add(k * FF + i) = situ(g, u, j.beta, j.lbeta);
                }
            }
        }
        // quantize this 32-value block of the intermediate for the down projection
        quantize_q8_0(act.add(k * FF + i0), 1, (j.actd as *mut f32).add(k * (FF / QK8) + b % (FF / QK8)), (j.actq as *mut i8).add(k * FF + i0));
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn down_share(j: &Job, r0: usize, r1: usize) {
    let dn = j.dn as *const u8;
    let dn_expert = j.dn_row * E;
    let nb = j.dn_row / j.dn_ty.block_bytes();
    let actd = j.actd as *const f32;
    let actq = j.actq as *const i8;
    let out = j.out as *mut f32;
    for r in r0..r1 {
        let mut acc = 0.0f32;
        for k in 0..TOPK {
            let e = j.sel[k] as usize;
            let base = dn.add(e * dn_expert + r * j.dn_row);
            let ad = actd.add(k * (FF / QK8)); // the intermediate is indexed by slot, the weights by expert
            let aq = actq.add(k * FF);
            let d = match j.dn_ty {
                DnTy::Q8_0 => row_q8_0_q8(base, nb, ad, aq),
                DnTy::Q5_0 => row_q5_0_q8(base, nb, ad, aq),
                DnTy::Iq4Nl => row_iq4nl_q8(base, nb, ad, aq),
            };
            acc += j.w[k] * d;
        }
        *out.add(r) = acc;
    }
}

// -------------------------------------------------------------------------------------------- the API

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Off,
    /// only the experts that live in pinned host memory
    HostTiered,
    /// first `n` physical layers on CPU (from host copies made at load)
    FirstN(usize),
    /// every layer, from host copies made at load
    All,
}

/// Which halves of a layer's expert FFN the CPU can take (see `CpuMoe::sides`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MoeSide {
    /// both expert tensors are device-resident: leave the layer to the GPU
    None,
    /// both are host-resident: the whole FFN runs here
    Both,
}

pub struct CpuMoe {
    pool: Box<Pool>,
    nthreads: usize,
    mode: Mode,
    host: (usize, usize), // pinned host weight range
    /// (gu, dn) device address pair -> (gu, dn) host copy, for `Mode::All`
    copies: Vec<((u64, u64), (usize, usize))>,
    /// pinned staging: the FFN input, the 2*TOPK selection words, the result, and the intermediate
    stage: [crate::hip::Buf; 4],
    xh: Vec<f32>,
    selh: Vec<f32>,
    y: Vec<f32>,
    xd: Vec<f32>,
    xq: Vec<i8>,
    xb: Vec<i16>,
    act: Vec<f32>,
    actd: Vec<f32>,
    actq: Vec<i8>,
    /// the activation arena of the current call (device pointer, set by each entry point)
    arena: *mut std::ffi::c_void,
}

impl CpuMoe {
    /// `None` when the host CPU lacks AVX2/FMA/F16C or `INK_CPU_MOE=0`.
    pub fn new(gpu: &crate::hip::Gpu, host_base: u64, host_bytes: usize) -> Option<CpuMoe> {
        let mode = match std::env::var("INK_CPU_MOE").ok().as_deref() {
            Some("0") | Some("off") => Mode::Off,
            Some("all") => Mode::All,
            Some(s) => match s.parse::<usize>() {
                Ok(n) if n > 0 => Mode::FirstN(n),
                _ => Mode::HostTiered,
            },
            None => Mode::HostTiered,
        };
        if mode == Mode::Off {
            return None;
        }
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")) {
            eprintln!("[inkling] INK_CPU_MOE: this CPU has no AVX2/FMA/F16C; keeping the GPU expert path");
            return None;
        }
        // Default to up to 6 physical cores (IQ4_XS/IQ4_NL scale cleanly to 6 Zen 2 cores at DDR4 peak).
        // INK_CPU_MOE_THREADS overrides.
        let nthreads = std::env::var("INK_CPU_MOE_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| physical_cores().min(6))
            .clamp(1, 32);
        // the workers borrow the pool through a stable address, so it lives in its own allocation
        let mut pool = Box::new(Pool::new(nthreads - 1));
        pool.start();
        Some(CpuMoe {
            pool,
            nthreads,
            mode,
            host: (host_base as usize, host_bytes),
            copies: Vec::new(),
            stage: [gpu.buffer_host(E * 4), gpu.buffer_host(2 * TOPK * 4), gpu.buffer_host(E * 4), gpu.buffer_host(TOPK * FF * 4)],
            xh: vec![0.0; E],
            selh: vec![0.0; 2 * TOPK],
            y: vec![0.0; E],
            xd: vec![0.0; E / QK],
            xq: vec![0; E],
            xb: vec![0; E / 16],
            act: vec![0.0; TOPK * FF],
            actd: vec![0.0; TOPK * FF / QK8],
            actq: vec![0; TOPK * FF],
            arena: std::ptr::null_mut(),
        })
    }

    pub fn mode(&self) -> Mode { self.mode }

    pub fn nthreads(&self) -> usize { self.nthreads }

    fn in_host(&self, off: u64) -> bool { off as usize >= self.host.0 && (off as usize) < self.host.0 + self.host.1 }

    /// Host address of one expert tensor, or `None` when it stays on the device.
    fn host_ptr(&self, off: u64) -> Option<usize> {
        if self.in_host(off) {
            return Some(off as usize);
        }
        for &((g, d), (gp, dp)) in self.copies.iter() {
            if g == off {
                return Some(gp);
            }
            if d == off {
                return Some(dp);
            }
        }
        None
    }

    /// Which halves of a layer's expert FFN this branch can do: only a layer with both expert tensors in
    /// host RAM runs here, and it then runs whole (this module issues no GPU expert dispatch).
    pub fn sides(&self, gu: u64, dn: u64) -> MoeSide {
        match (self.host_ptr(gu), self.host_ptr(dn)) {
            (Some(_), Some(_)) => MoeSide::Both,
            _ => MoeSide::None,
        }
    }

    /// Host addresses of a layer's two expert tensors, or `None` when both stay on the GPU.
    pub fn expert_ptrs(&self, gu: u64, dn: u64) -> Option<(usize, usize)> {
        match (self.host_ptr(gu), self.host_ptr(dn)) {
            (Some(g), Some(d)) => Some((g, d)),
            _ => None,
        }
    }

    /// Zero-copy `Mode::All` / `Mode::FirstN(n)` binding: point directly at the already-`mmap`'d
    /// GGUF tensor bytes in host memory instead of allocating and copying GiBs over PCIe.
    /// `tensors` is `(gu_dev_addr, dn_dev_addr, gu_host_ptr, dn_host_ptr, total_bytes)`.
    pub fn adopt_mmap_experts(&mut self, tensors: &[(u64, u64, usize, usize, usize)]) {
        let limit = match self.mode {
            Mode::All => tensors.len(),
            Mode::FirstN(n) => n.min(tensors.len()),
            _ => return,
        };
        let mut total = 0usize;
        let mut count = 0usize;
        for &(g_dev, d_dev, g_host, d_host, bytes) in &tensors[..limit] {
            if self.in_host(g_dev) && self.in_host(d_dev) {
                continue;
            }
            self.copies.push(((g_dev, d_dev), (g_host, d_host)));
            total += bytes;
            count += 1;
        }
        eprintln!(
            "[inkling] INK_CPU_MOE={:?}: {:.2} GiB ({count} layers) of expert weights mapped zero-copy from GGUF",
            self.mode,
            total as f64 / (1u64 << 30) as f64,
        );
    }

    /// `Mode::All` / `Mode::FirstN(n)` support: copy the selected expert tensor pairs off the device
    /// into host memory. `tensors` is `(gu_addr, dn_addr, gu_bytes, dn_bytes)`.
    pub fn copy_experts_to_host(&mut self, tensors: &[(u64, u64, usize, usize)], stream: crate::hip::Stream) {
        let limit = match self.mode {
            Mode::All => tensors.len(),
            Mode::FirstN(n) => n.min(tensors.len()),
            _ => return,
        };
        let t0 = std::time::Instant::now();
        let mut total = 0usize;
        let mut made: Vec<Vec<u8>> = Vec::new();
        let mut plan: Vec<(u64, u64, usize, usize)> = Vec::new();
        for &(g, d, gb, db) in &tensors[..limit] {
            if self.in_host(g) && self.in_host(d) {
                continue; // already host-side
            }
            let mut v = vec![0u8; gb + db];
            plan.push((g, d, gb, db));
            total += gb + db;
            made.push(std::mem::take(&mut v));
        }
        for (i, &(g, d, gb, db)) in plan.iter().enumerate() {
            let buf = &mut made[i];
            unsafe {
                chk_hip(hipMemcpyAsync(buf.as_mut_ptr() as *mut std::ffi::c_void, g as *const std::ffi::c_void, gb, D2H, stream), "cpu_moe gu D2H");
                chk_hip(hipMemcpyAsync(buf.as_mut_ptr().add(gb) as *mut std::ffi::c_void, d as *const std::ffi::c_void, db, D2H, stream), "cpu_moe dn D2H");
                chk_hip(hipStreamSynchronize(stream), "cpu_moe copy sync");
            }
        }
        for (i, &(g, d, gb, _db)) in plan.iter().enumerate() {
            let buf = made[i].as_ptr();
            // SAFETY: `made` is leaked into `self.copies` below (never moved or freed) so the pointers
            // stay valid for the lifetime of the engine.
            self.copies.push(((g, d), (buf as usize, unsafe { buf.add(gb) } as usize)));
        }
        for b in made {
            Box::leak(b.into_boxed_slice());
        }
        eprintln!(
            "[inkling] INK_CPU_MOE={:?}: {:.2} GiB ({} layers) of expert weights copied to host RAM in {:.1} ms",
            self.mode,
            total as f64 / (1u64 << 30) as f64,
            plan.len(),
            t0.elapsed().as_secs_f64() * 1e3
        );
    }

    /// Pull the requested words of the arena down through the pinned staging buffers and wait.
    /// `reqs` is `(arena word offset, words, stage slot)`; the data is copied into `dsts` in the same order.
    /// Pageable destinations would make every copy cost ~0.4 ms (the driver stages them), so everything
    /// lands in pinned memory first and is memcpy'd from there.
    fn fetch(&mut self, stream: crate::hip::Stream, reqs: &[(u32, usize, usize)], dsts: &mut [&mut [f32]]) {
        unsafe {
            for &(off, words, slot) in reqs.iter() {
                let src = (self.arena as *const u8).add(off as usize * 4) as *const std::ffi::c_void;
                chk_hip(hipMemcpyAsync(self.stage[slot].dev_ptr(), src, words * 4, D2H, stream), "cpu_moe D2H");
            }
            chk_hip(hipStreamSynchronize(stream), "cpu_moe D2H sync");
        }
        for (i, dst) in dsts.iter_mut().enumerate() {
            let slot = reqs[i].2;
            unsafe { std::ptr::copy_nonoverlapping(self.stage[slot].dev_ptr() as *const f32, dst.as_mut_ptr(), dst.len()) };
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn job(&self, sel: [i32; TOPK], w: [f32; TOPK], gu: usize, gu_row: usize, gu_ty: GuTy, dn: usize, dn_row: usize, dn_ty: DnTy, beta: f32, lbeta: f32, phase: Phase) -> Job {
        Job {
            gu,
            gu_row,
            gu_ty,
            dn,
            dn_row,
            dn_ty,
            sel,
            w,
            xd: self.xd.as_ptr() as usize,
            xq: self.xq.as_ptr() as usize,
            xb: self.xb.as_ptr() as usize,
            act: self.act.as_ptr() as usize,
            actd: self.actd.as_ptr() as usize,
            actq: self.actq.as_ptr() as usize,
            out: self.y.as_ptr() as usize,
            beta,
            lbeta,
            nthreads: self.nthreads,
            phase,
        }
    }

    /// gate/up + SiTU only (the layer's `dn` stays on the device): returns the intermediate, TOPK*FF.
    #[allow(clippy::too_many_arguments)]
    pub fn layer_gu(&mut self, stream: crate::hip::Stream, arena: *mut std::ffi::c_void, x_off: u32, sel_off: u32,
                    gu: usize, gu_row: usize, gu_ty: GuTy, beta: f32, lbeta: f32) -> &[f32] {
        self.arena = arena;
        let mut xh = std::mem::take(&mut self.xh);
        let mut selh = std::mem::take(&mut self.selh);
        self.fetch(stream, &[(x_off, E, 0), (sel_off, 2 * TOPK, 1)], &mut [&mut xh[..], &mut selh[..]]);
        let (sel, w) = split_sel(&selh);
        self.xh = xh;
        self.selh = selh;
        unsafe { quantize_q8k(self.xh.as_ptr(), E / QK, self.xd.as_mut_ptr(), self.xq.as_mut_ptr(), self.xb.as_mut_ptr()) };
        let job = self.job(sel, w, gu, gu_row, gu_ty, 0, 0, DnTy::Q8_0, beta, lbeta, Phase::Gu);
        self.pool.run(job);
        &self.act
    }

    /// down projection only (the layer's `gu` stayed on the device, so `act` comes from the arena):
    /// returns the weighted expert sum, E floats.
    #[allow(clippy::too_many_arguments)]
    pub fn layer_dn(&mut self, stream: crate::hip::Stream, arena: *mut std::ffi::c_void, act_off: u32, sel_off: u32,
                    dn: usize, dn_row: usize, dn_ty: DnTy) -> &[f32] {
        self.arena = arena;
        let mut act = std::mem::take(&mut self.act);
        let mut selh = std::mem::take(&mut self.selh);
        self.fetch(stream, &[(act_off, TOPK * FF, 3), (sel_off, 2 * TOPK, 1)], &mut [&mut act[..], &mut selh[..]]);
        let (sel, w) = split_sel(&selh);
        self.act = act;
        self.selh = selh;
        // quantize each expert's intermediate for the integer down projection
        for k in 0..TOPK {
            unsafe { quantize_q8_0(self.act.as_ptr().add(k * FF), FF / QK8, self.actd.as_mut_ptr().add(k * (FF / QK8)), self.actq.as_mut_ptr().add(k * FF)) };
        }
        let job = self.job(sel, w, 0, 0, GuTy::Q4K, dn, dn_row, dn_ty, 0.0, 0.0, Phase::Dn);
        self.pool.run(job);
        &self.y
    }

    /// The expert FFN of one layer: pull the FFN input plus the routing down, compute, and hand the
    /// weighted expert output back (the conv epilogue stays on the GPU).
    ///
    /// Returns a slice of `E` f32 (the raw `y` before the short-conv epilogue).
    #[allow(clippy::too_many_arguments)]
    pub fn layer(
        &mut self,
        stream: crate::hip::Stream,
        act_dev: *mut std::ffi::c_void,
        x_off: u32,
        sel_off: u32,
        gu: usize,
        gu_row: usize,
        gu_ty: GuTy,
        dn: usize,
        dn_row: usize,
        dn_ty: DnTy,
        beta: f32,
        lbeta: f32,
    ) -> &[f32] {
        self.arena = act_dev;
        let mut xh = std::mem::take(&mut self.xh);
        let mut selh = std::mem::take(&mut self.selh);
        self.fetch(stream, &[(x_off, E, 0), (sel_off, 2 * TOPK, 1)], &mut [&mut xh[..], &mut selh[..]]);
        let (sel, w) = split_sel(&selh);
        self.xh = xh;
        self.selh = selh;
        unsafe { quantize_q8k(self.xh.as_ptr(), E / QK, self.xd.as_mut_ptr(), self.xq.as_mut_ptr(), self.xb.as_mut_ptr()) };
        let job = self.job(sel, w, gu, gu_row, gu_ty, dn, dn_row, dn_ty, beta, lbeta, Phase::Both);
        self.pool.run(job);
        &self.y
    }

    /// Host-only expert FFN execution with zero GPU interaction (used for concurrent CPU-decode +
    /// GPU-prefill overlap benchmarks and heterogeneous scheduling).
    #[allow(clippy::too_many_arguments)]
    pub fn run_host_layer(
        &mut self,
        x: &[f32],
        sel: [i32; TOPK],
        w: [f32; TOPK],
        gu: usize,
        gu_row: usize,
        gu_ty: GuTy,
        dn: usize,
        dn_row: usize,
        dn_ty: DnTy,
        beta: f32,
        lbeta: f32,
    ) -> &[f32] {
        assert_eq!(x.len(), E);
        unsafe { quantize_q8k(x.as_ptr(), E / QK, self.xd.as_mut_ptr(), self.xq.as_mut_ptr(), self.xb.as_mut_ptr()) };
        let job = self.job(sel, w, gu, gu_row, gu_ty, dn, dn_row, dn_ty, beta, lbeta, Phase::Both);
        self.pool.run(job);
        &self.y
    }
}

/// Standalone `Send` host-only MoE runner (zero HIP handles) so a background CPU thread can execute
/// MoE decode layers out of host DRAM completely concurrently while the GPU runs prefill chunks!
pub struct HostMoeWorker {
    pool: Box<Pool>,
    nthreads: usize,
    xd: Vec<f32>,
    xq: Vec<i8>,
    xb: Vec<i16>,
    act: Vec<f32>,
    actd: Vec<f32>,
    actq: Vec<i8>,
    y: Vec<f32>,
}

impl HostMoeWorker {
    pub fn new(nthreads: usize) -> Option<Self> {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")) {
            return None;
        }
        let nthreads = nthreads.clamp(1, 32);
        let mut pool = Box::new(Pool::new(nthreads - 1));
        pool.start();
        Some(Self {
            pool,
            nthreads,
            xd: vec![0.0; E / QK],
            xq: vec![0; E],
            xb: vec![0; E / 16],
            act: vec![0.0; TOPK * FF],
            actd: vec![0.0; TOPK * FF / QK8],
            actq: vec![0; TOPK * FF],
            y: vec![0.0; E],
        })
    }

    pub fn nthreads(&self) -> usize { self.nthreads }

    #[allow(clippy::too_many_arguments)]
    pub fn run_layer(
        &mut self,
        x: &[f32],
        sel: [i32; TOPK],
        w: [f32; TOPK],
        gu: &[u8],
        gu_row: usize,
        gu_ty: GuTy,
        dn: &[u8],
        dn_row: usize,
        dn_ty: DnTy,
        beta: f32,
        lbeta: f32,
    ) -> &[f32] {
        assert_eq!(x.len(), E);
        unsafe { quantize_q8k(x.as_ptr(), E / QK, self.xd.as_mut_ptr(), self.xq.as_mut_ptr(), self.xb.as_mut_ptr()) };
        let job = Job {
            gu: gu.as_ptr() as usize,
            gu_row,
            gu_ty,
            dn: dn.as_ptr() as usize,
            dn_row,
            dn_ty,
            sel,
            w,
            xd: self.xd.as_ptr() as usize,
            xq: self.xq.as_ptr() as usize,
            xb: self.xb.as_ptr() as usize,
            act: self.act.as_ptr() as usize,
            actd: self.actd.as_ptr() as usize,
            actq: self.actq.as_ptr() as usize,
            out: self.y.as_ptr() as usize,
            beta,
            lbeta,
            nthreads: self.nthreads,
            phase: Phase::Both,
        };
        self.pool.run(job);
        &self.y
    }
}

/// The router's selection: expert ids, then the normalized weights (`k_topk`'s layout).
fn split_sel(selh: &[f32]) -> ([i32; TOPK], [f32; TOPK]) {
    let mut sel = [0i32; TOPK];
    let mut w = [0.0f32; TOPK];
    for k in 0..TOPK {
        sel[k] = selh[k] as i32;
        w[k] = selh[TOPK + k];
    }
    (sel, w)
}

/// Read `n` f32 of the arena back to the host (blocking: for checks and probes, not the hot path).
pub unsafe fn dev_to_host(stream: crate::hip::Stream, src: *const u8, out: &mut [f32]) {
    chk_hip(hipMemcpyAsync(out.as_mut_ptr() as *mut std::ffi::c_void, src as *const std::ffi::c_void, out.len() * 4, D2H, stream), "cpu_moe D2H");
    chk_hip(hipStreamSynchronize(stream), "cpu_moe D2H sync");
}

/// Write `src` back into the arena and wait (checks and probes, not the hot path).
pub unsafe fn host_to_dev(stream: crate::hip::Stream, dst: *mut u8, src: &[f32]) {
    chk_hip(hipMemcpyAsync(dst as *mut std::ffi::c_void, src.as_ptr() as *const std::ffi::c_void, src.len() * 4, H2D, stream), "cpu_moe H2D");
    chk_hip(hipStreamSynchronize(stream), "cpu_moe H2D sync");
}

/// Stream-ordered host -> device copy of a finished expert output.
pub unsafe fn upload(stream: crate::hip::Stream, dst: *mut u8, src: *const f32, bytes: usize) {
    chk_hip(hipMemcpyAsync(dst as *mut std::ffi::c_void, src as *const std::ffi::c_void, bytes, H2D, stream), "cpu_moe y H2D");
}

#[inline]
unsafe fn chk_hip(e: i32, what: &str) {
    if e != 0 {
        panic!("cpu_moe: {what} failed ({e})");
    }
}

// ------------------------------------------------------------------------------------------------ tests

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }

    fn f32_to_f16_bits(v: f32) -> u16 {
        let b = v.to_bits();
        let sign = ((b >> 31) & 1) as u16;
        let exp = ((b >> 23) & 0xFF) as i32;
        let man = b & 0x7F_FFFF;
        if exp == 0 {
            return sign << 15;
        }
        let e = exp - 127 + 15;
        if e <= 0 {
            return sign << 15;
        }
        if e >= 31 {
            return (sign << 15) | 0x7C00;
        }
        (sign << 15) | ((e as u16) << 10) | ((man >> 13) as u16)
    }

    /// A Q4_K row of `nb` blocks with random data (scales/mins inside the 6-bit range).
    fn q4k_row(nb: usize, seed: &mut u64) -> Vec<u8> {
        let mut v = vec![0u8; nb * GU_BLOCK];
        for b in 0..nb {
            let off = b * GU_BLOCK;
            let d = 0.01 + 0.02 * rnd(seed).abs();
            let dm = 0.01 + 0.01 * rnd(seed).abs();
            v[off..off + 2].copy_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            v[off + 2..off + 4].copy_from_slice(&f32_to_f16_bits(dm).to_le_bytes());
            for i in 0..12 {
                v[off + 4 + i] = (*seed & 0xFF) as u8;
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            }
            for i in 0..128 {
                v[off + 16 + i] = (*seed & 0xFF) as u8;
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            }
        }
        v
    }

    fn q8_0_row(nb: usize, seed: &mut u64) -> Vec<u8> {
        let mut v = vec![0u8; nb * DN_Q8_BLOCK];
        for b in 0..nb {
            let off = b * DN_Q8_BLOCK;
            let d = 0.002 + 0.004 * rnd(seed).abs();
            v[off..off + 2].copy_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            for i in 0..32 {
                // ggml's quantizers scale by amax/127, so a stored code is never -128; the AVX2 pair sum
                // (`maddubs`) would saturate on a -128 x -128 pair, which is why the real files have none.
                let c = ((*seed >> 33) % 255) as i32 - 127;
                v[off + 2 + i] = c as i8 as u8;
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            }
        }
        v
    }

    fn q5_0_row(nb: usize, seed: &mut u64) -> Vec<u8> {
        let mut v = vec![0u8; nb * DN_Q5_BLOCK];
        for b in 0..nb {
            let off = b * DN_Q5_BLOCK;
            let d = 0.002 + 0.004 * rnd(seed).abs();
            v[off..off + 2].copy_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            for i in 0..20 {
                v[off + 2 + i] = (*seed & 0xFF) as u8;
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            }
        }
        v
    }

    #[test]
    fn q4k_matches_reference() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c")) {
            return;
        }
        let mut seed = 0x1234_5678_9abc_def0u64;
        let nb = 9;
        let w = q4k_row(nb, &mut seed);
        let x: Vec<f32> = (0..nb * QK).map(|_| rnd(&mut seed) * 3.0).collect();
        let mut xd = vec![0.0f32; nb];
        let mut xq = vec![0i8; nb * QK];
        let mut xb = vec![0i16; nb * 16];
        quantize_q8k_ref(&x, &mut xd, &mut xq, &mut xb);
        let mut xd2 = vec![0.0f32; nb];
        let mut xq2 = vec![0i8; nb * QK];
        let mut xb2 = vec![0i16; nb * 16];
        unsafe { quantize_q8k(x.as_ptr(), nb, xd2.as_mut_ptr(), xq2.as_mut_ptr(), xb2.as_mut_ptr()) };
        assert_eq!(xd, xd2, "Q8_K scales");
        assert_eq!(xq, xq2, "Q8_K quants");
        assert_eq!(xb, xb2, "Q8_K bsums");
        let want = row_q4k_q8k_ref(&w, nb, &xd, &xq, &xb);
        let got = unsafe { row_q4k_q8k(w.as_ptr(), nb, xd.as_ptr(), xq.as_ptr(), xb.as_ptr()) };
        let e = (want - got).abs() / want.abs().max(1e-6);
        assert!(e < 1e-6, "q4k row: ref {want} simd {got} rel {e}");
    }

    #[test]
    fn q8_0_matches_reference() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c")) {
            return;
        }
        let mut seed = 0xdead_beef_1234_5678u64;
        let nb = FF / QK8;
        let w = q8_0_row(nb, &mut seed);
        let x: Vec<f32> = (0..FF).map(|_| rnd(&mut seed) * 2.5).collect();
        let mut ad = vec![0.0f32; nb];
        let mut aq = vec![0i8; FF];
        quantize_q8_0_ref(&x, &mut ad, &mut aq);
        let mut ad2 = vec![0.0f32; nb];
        let mut aq2 = vec![0i8; FF];
        unsafe { quantize_q8_0(x.as_ptr(), nb, ad2.as_mut_ptr(), aq2.as_mut_ptr()) };
        assert_eq!(ad, ad2);
        assert_eq!(aq, aq2);
        let want = row_q8_0_q8_ref(&w, nb, &ad, &aq);
        let got = unsafe { row_q8_0_q8(w.as_ptr(), nb, ad.as_ptr(), aq.as_ptr()) };
        let e = (want - got).abs() / want.abs().max(1e-6);
        assert!(e < 1e-6, "q8_0 row: ref {want} simd {got} rel {e}");
    }

    #[test]
    fn q5_0_matches_reference() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c")) {
            return;
        }
        let mut seed = 0x0f0f_0f0f_5555_aaaau64;
        let nb = FF / QK8;
        let w = q5_0_row(nb, &mut seed);
        let x: Vec<f32> = (0..FF).map(|_| rnd(&mut seed) * 2.5).collect();
        let mut ad = vec![0.0f32; nb];
        let mut aq = vec![0i8; FF];
        quantize_q8_0_ref(&x, &mut ad, &mut aq);
        let want = row_q5_0_q8_ref(&w, nb, &ad, &aq);
        let got = unsafe { row_q5_0_q8(w.as_ptr(), nb, ad.as_ptr(), aq.as_ptr()) };
        let e = (want - got).abs() / want.abs().max(1e-6);
        assert!(e < 1e-6, "q5_0 row: ref {want} simd {got} rel {e}");
    }

    /// The AVX2 quantizers must agree with the f32 path to within int8 rounding, i.e. the dequantized
    /// activation must track the original vector.
    #[test]
    fn q8_quantization_error_is_small() {
        let mut seed = 0xfeed_face_cafe_babeu64;
        let x: Vec<f32> = (0..FF).map(|_| rnd(&mut seed) * 2.0).collect();
        let mut ad = vec![0.0f32; FF / QK8];
        let mut aq = vec![0i8; FF];
        quantize_q8_0_ref(&x, &mut ad, &mut aq);
        for b in 0..FF / QK8 {
            for i in 0..QK8 {
                let deq = aq[b * QK8 + i] as f32 * ad[b];
                assert!((deq - x[b * QK8 + i]).abs() <= ad[b] * 0.5 + 1e-6, "dequant error");
            }
        }
    }

    fn iq4xs_row(nb: usize, seed: &mut u64) -> Vec<u8> {
        let mut v = vec![0u8; nb * GU_IQ4XS_BLOCK];
        for b in 0..nb {
            let off = b * GU_IQ4XS_BLOCK;
            let d = 0.005 + 0.015 * rnd(seed).abs();
            v[off..off + 2].copy_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            for i in 2..GU_IQ4XS_BLOCK {
                v[off + i] = (*seed & 0xFF) as u8;
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            }
        }
        v
    }

    fn iq4nl_row(nb: usize, seed: &mut u64) -> Vec<u8> {
        let mut v = vec![0u8; nb * DN_IQ4NL_BLOCK];
        for b in 0..nb {
            let off = b * DN_IQ4NL_BLOCK;
            let d = 0.003 + 0.01 * rnd(seed).abs();
            v[off..off + 2].copy_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            for i in 2..DN_IQ4NL_BLOCK {
                v[off + i] = (*seed & 0xFF) as u8;
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            }
        }
        v
    }

    #[test]
    fn iq4xs_matches_reference_including_min_i8() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")) {
            return;
        }
        let mut seed = 0x51a7_c0de_1234_5678u64;
        let nb = E / QK;
        let mut w = iq4xs_row(nb, &mut seed);
        // Force worst-case nibble 0 (-127) and 15 (+113) paired with Q8_K activation -128
        w[8] = 0x00;
        w[9] = 0xFF;
        let mut x: Vec<f32> = (0..nb * QK).map(|_| rnd(&mut seed) * 3.0).collect();
        x[0] = 10.0; // forces xq[0] = -128 (peak)
        x[1] = 10.0;
        let mut xd = vec![0.0f32; nb];
        let mut xq = vec![0i8; nb * QK];
        let mut xb = vec![0i16; nb * 16];
        quantize_q8k_ref(&x, &mut xd, &mut xq, &mut xb);
        assert_eq!(xq[0], -128);
        let want = row_iq4xs_q8k_ref(&w, nb, &xd, &xq);
        let got = unsafe { row_iq4xs_q8k(w.as_ptr(), nb, xd.as_ptr(), xq.as_ptr()) };
        let e = (want - got).abs() / want.abs().max(1e-6);
        assert!(e < 1e-6, "iq4xs row: ref {want} simd {got} rel {e}");
    }

    #[test]
    fn iq4nl_matches_reference() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")) {
            return;
        }
        let mut seed = 0x89ab_cdef_0123_4567u64;
        let nb = FF / QK8;
        let w = iq4nl_row(nb, &mut seed);
        let x: Vec<f32> = (0..FF).map(|_| rnd(&mut seed) * 2.5).collect();
        let mut ad = vec![0.0f32; nb];
        let mut aq = vec![0i8; FF];
        quantize_q8_0_ref(&x, &mut ad, &mut aq);
        let want = row_iq4nl_q8_ref(&w, nb, &ad, &aq);
        let got = unsafe { row_iq4nl_q8(w.as_ptr(), nb, ad.as_ptr(), aq.as_ptr()) };
        let e = (want - got).abs() / want.abs().max(1e-6);
        assert!(e < 1e-6, "iq4nl row: ref {want} simd {got} rel {e}");
    }
}
