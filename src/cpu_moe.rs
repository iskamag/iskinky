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
pub(crate) unsafe fn h2f(bits: u16) -> f32 { _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32))) }

#[inline]
pub(crate) unsafe fn rd_u16(p: *const u8) -> u16 { std::ptr::read_unaligned(p as *const u16) }

#[inline]
pub(crate) unsafe fn rd_u32(p: *const u8) -> u32 { std::ptr::read_unaligned(p as *const u32) }

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn hsum_i32(v: __m256i) -> i32 {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let mut s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    _mm_cvtsi128_si32(s)
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn hsum_f32(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let mut s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    _mm_cvtss_f32(s)
}

#[inline]
pub(crate) fn sigm(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }

/// SiTU, exactly as `k_moe_gu`'s tail computes it (scalar reference for unit tests).
#[cfg(test)]
#[inline]
pub(crate) fn situ(g: f32, u: f32, beta: f32, lbeta: f32) -> f32 {
    beta * (g / beta).tanh() * sigm(g) * (if lbeta > 0.0 { lbeta * (u / lbeta).tanh() } else { u })
}

// ------------------------------------------------------------------------------ activation quantization

/// Compute unsigned magnitudes `xu[i] = |xq[i]|` (`u8` in `0..=128`) once per quantized activation
/// vector so inner matvec loops never repeat `_mm256_sign_epi8(a, a)`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn precompute_abs_i8(xq: *const i8, xu: *mut u8, len: usize) {
    let mut i = 0usize;
    while i + 32 <= len {
        let a = _mm256_loadu_si256(xq.add(i) as *const __m256i);
        let au = _mm256_sign_epi8(a, a);
        _mm256_storeu_si256(xu.add(i) as *mut __m256i, au);
        i += 32;
    }
    while i < len {
        *xu.add(i) = (*xq.add(i)).unsigned_abs();
        i += 1;
    }
}

/// Fast AVX2 8-lane `exp(x)` (Cephes/Estrin minimax polynomial, relative error < 1e-6 on [-80, 80]).
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn exp_f32_avx2(x: __m256) -> __m256 {
    let lo = _mm256_set1_ps(-88.376_26_f32);
    let hi = _mm256_set1_ps(88.376_26_f32);
    let x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
    let log2e = _mm256_set1_ps(1.442_695_04_f32);
    let n = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    // Cody-Waite range reduction: r = x - n * ln(2)
    let ln2_hi = _mm256_set1_ps(0.693_359_375_f32);
    let ln2_lo = _mm256_set1_ps(-2.121_944_4e-4_f32);
    let r = _mm256_fnmadd_ps(n, ln2_lo, _mm256_fnmadd_ps(n, ln2_hi, x));
    // Degree-5 minimax polynomial on [-ln(2)/2, ln(2)/2]
    let c5 = _mm256_set1_ps(1.987_569_1e-4_f32);
    let c4 = _mm256_set1_ps(1.398_199_9e-3_f32);
    let c3 = _mm256_set1_ps(8.333_452e-3_f32);
    let c2 = _mm256_set1_ps(4.166_579_6e-2_f32);
    let c1 = _mm256_set1_ps(1.666_666_6e-1_f32);
    let c0 = _mm256_set1_ps(5.0e-1_f32);
    let one = _mm256_set1_ps(1.0_f32);
    let mut p = _mm256_fmadd_ps(c5, r, c4);
    p = _mm256_fmadd_ps(p, r, c3);
    p = _mm256_fmadd_ps(p, r, c2);
    p = _mm256_fmadd_ps(p, r, c1);
    p = _mm256_fmadd_ps(p, r, c0);
    let r2 = _mm256_mul_ps(r, r);
    p = _mm256_fmadd_ps(p, r2, _mm256_add_ps(r, one));
    // Scale by 2^n via IEEE-754 exponent bits
    let ni = _mm256_cvtps_epi32(n);
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23));
    _mm256_mul_ps(p, pow2n)
}

/// Fast AVX2 8-lane `tanh(x)` via `(1 - exp(-2|x|)) / (1 + exp(-2|x|)) * sign(x)` (< 1e-6 error).
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn tanh_f32_avx2(x: __m256) -> __m256 {
    let sign_mask = _mm256_set1_ps(-0.0_f32);
    let sign = _mm256_and_ps(x, sign_mask);
    let ax = _mm256_andnot_ps(sign_mask, x);
    let e = exp_f32_avx2(_mm256_mul_ps(_mm256_set1_ps(-2.0_f32), ax));
    let one = _mm256_set1_ps(1.0_f32);
    let y = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
    _mm256_or_ps(y, sign)
}

/// Vectorized 8-lane SiTU: `beta * tanh(g / beta) * sigm(g) * (lbeta > 0 ? lbeta * tanh(u / lbeta) : u)`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn situ_8_avx2(g: __m256, u: __m256, beta: f32, lbeta: f32) -> __m256 {
    let vb = _mm256_set1_ps(beta);
    let inv_b = _mm256_set1_ps(1.0 / beta);
    let one = _mm256_set1_ps(1.0);
    let tg = _mm256_mul_ps(vb, tanh_f32_avx2(_mm256_mul_ps(g, inv_b)));
    let sg = _mm256_div_ps(one, _mm256_add_ps(one, exp_f32_avx2(_mm256_sub_ps(_mm256_setzero_ps(), g))));
    let uv = if lbeta > 0.0 {
        let vlb = _mm256_set1_ps(lbeta);
        let inv_lb = _mm256_set1_ps(1.0 / lbeta);
        _mm256_mul_ps(vlb, tanh_f32_avx2(_mm256_mul_ps(u, inv_lb)))
    } else {
        u
    };
    _mm256_mul_ps(_mm256_mul_ps(tg, sg), uv)
}

/// Q8_K (ggml's layout: one f32 scale per 256, 16 bsums of 16) for the gate/up input vector.
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn quantize_q8k(x: *const f32, nb: usize, d: *mut f32, qs: *mut i8, bs: *mut i16) {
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
pub(crate) unsafe fn quantize_q8_0(x: *const f32, nb: usize, d: *mut f32, qs: *mut i8) {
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
pub(crate) unsafe fn row_q4k_q8k(w: *const u8, nb: usize, xd: *const f32, xq: *const i8, xb: *const i16) -> f32 {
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
pub(crate) unsafe fn row_q8_0_q8(w: *const u8, nb: usize, ad: *const f32, aq: *const i8) -> f32 {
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

/// 4 consecutive Q8_0 rows against one Q8_0 activation with precomputed `au = |aq|`.
/// Shares activation loads and `ad` scale loads across 4 independent FMA chains.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn row_q8_0_q8_4(
    w0: *const u8, w1: *const u8, w2: *const u8, w3: *const u8,
    nb: usize, ad: *const f32, aq: *const i8, au: *const u8,
) -> (f32, f32, f32, f32) {
    let ones = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    for b in 0..nb {
        let a = _mm256_loadu_si256(aq.add(b * QK8) as *const __m256i);
        let u = _mm256_loadu_si256(au.add(b * QK8) as *const __m256i);
        let adb = *ad.add(b);

        let b0 = w0.add(b * DN_Q8_BLOCK);
        let q0 = _mm256_loadu_si256(b0.add(2) as *const __m256i);
        let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, _mm256_sign_epi8(q0, a)), ones);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(h2f(rd_u16(b0)) * adb), acc0);

        let b1 = w1.add(b * DN_Q8_BLOCK);
        let q1 = _mm256_loadu_si256(b1.add(2) as *const __m256i);
        let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, _mm256_sign_epi8(q1, a)), ones);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(h2f(rd_u16(b1)) * adb), acc1);

        let b2 = w2.add(b * DN_Q8_BLOCK);
        let q2 = _mm256_loadu_si256(b2.add(2) as *const __m256i);
        let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, _mm256_sign_epi8(q2, a)), ones);
        acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), _mm256_set1_ps(h2f(rd_u16(b2)) * adb), acc2);

        let b3 = w3.add(b * DN_Q8_BLOCK);
        let q3 = _mm256_loadu_si256(b3.add(2) as *const __m256i);
        let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, _mm256_sign_epi8(q3, a)), ones);
        acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3), _mm256_set1_ps(h2f(rd_u16(b3)) * adb), acc3);
    }
    (hsum_f32(acc0), hsum_f32(acc1), hsum_f32(acc2), hsum_f32(acc3))
}

/// Fused 2-row x 2-vector Q8_0 dot with precomputed `au0 = |aq0|`, `au1 = |aq1|`.
/// Reads each weight block once for both activations and amortizes activation loads across 2 rows.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn row_q8_0_q8_2x2(
    w0: *const u8, w1: *const u8, nb: usize,
    ad0: *const f32, aq0: *const i8, au0: *const u8,
    ad1: *const f32, aq1: *const i8, au1: *const u8,
) -> ((f32, f32), (f32, f32)) {
    let ones = _mm256_set1_epi16(1);
    let mut a00 = _mm256_setzero_ps();
    let mut a01 = _mm256_setzero_ps();
    let mut a10 = _mm256_setzero_ps();
    let mut a11 = _mm256_setzero_ps();
    for b in 0..nb {
        let x0 = _mm256_loadu_si256(aq0.add(b * QK8) as *const __m256i);
        let u0 = _mm256_loadu_si256(au0.add(b * QK8) as *const __m256i);
        let x1 = _mm256_loadu_si256(aq1.add(b * QK8) as *const __m256i);
        let u1 = _mm256_loadu_si256(au1.add(b * QK8) as *const __m256i);
        let d0 = *ad0.add(b);
        let d1 = *ad1.add(b);

        let blk0 = w0.add(b * DN_Q8_BLOCK);
        let dw0 = h2f(rd_u16(blk0));
        let q0 = _mm256_loadu_si256(blk0.add(2) as *const __m256i);
        let p00 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, _mm256_sign_epi8(q0, x0)), ones);
        let p01 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, _mm256_sign_epi8(q0, x1)), ones);
        a00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p00), _mm256_set1_ps(dw0 * d0), a00);
        a01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p01), _mm256_set1_ps(dw0 * d1), a01);

        let blk1 = w1.add(b * DN_Q8_BLOCK);
        let dw1 = h2f(rd_u16(blk1));
        let q1 = _mm256_loadu_si256(blk1.add(2) as *const __m256i);
        let p10 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, _mm256_sign_epi8(q1, x0)), ones);
        let p11 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, _mm256_sign_epi8(q1, x1)), ones);
        a10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p10), _mm256_set1_ps(dw1 * d0), a10);
        a11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p11), _mm256_set1_ps(dw1 * d1), a11);
    }
    ((hsum_f32(a00), hsum_f32(a01)), (hsum_f32(a10), hsum_f32(a11)))
}

/// Fused 2-vector Q8_0 dot: reads each Q8_0 weight block ONCE for two Q8_0 activations.
#[allow(dead_code)]
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn row_q8_0_q8_2(
    w: *const u8, nb: usize,
    ad0: *const f32, aq0: *const i8,
    ad1: *const f32, aq1: *const i8,
) -> (f32, f32) {
    let ones = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    for b in 0..nb {
        let blk = w.add(b * DN_Q8_BLOCK);
        let dw = h2f(rd_u16(blk));
        let q = _mm256_loadu_si256(blk.add(2) as *const __m256i);

        let a0 = _mm256_loadu_si256(aq0.add(b * QK8) as *const __m256i);
        let au0 = _mm256_sign_epi8(a0, a0);
        let qs0 = _mm256_sign_epi8(q, a0);
        let p32_0 = _mm256_madd_epi16(_mm256_maddubs_epi16(au0, qs0), ones);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32_0), _mm256_set1_ps(dw * *ad0.add(b)), acc0);

        let a1 = _mm256_loadu_si256(aq1.add(b * QK8) as *const __m256i);
        let au1 = _mm256_sign_epi8(a1, a1);
        let qs1 = _mm256_sign_epi8(q, a1);
        let p32_1 = _mm256_madd_epi16(_mm256_maddubs_epi16(au1, qs1), ones);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32_1), _mm256_set1_ps(dw * *ad1.add(b)), acc1);
    }
    (hsum_f32(acc0), hsum_f32(acc1))
}

/// One FP16 row (`len` halves, multiple of 8) against an FP32 vector (router / loop controllers).
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn row_f16_f32(w: *const u16, x: *const f32, len: usize) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= len {
        let vh = _mm_loadu_si128(w.add(i) as *const __m128i);
        let wf = _mm256_cvtph_ps(vh);
        let xf = _mm256_loadu_ps(x.add(i));
        acc = _mm256_fmadd_ps(wf, xf, acc);
        i += 8;
    }
    let mut sum = hsum_f32(acc);
    while i < len {
        sum += h2f(*w.add(i)) * *x.add(i);
        i += 1;
    }
    sum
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
pub(crate) unsafe fn row_q5_0_q8(w: *const u8, nb: usize, ad: *const f32, aq: *const i8) -> f32 {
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
/// Uses `_mm256_madd_epi16(p16, set1_epi16(ls))` (single-uop 16->32 multiply-add, no `vpmulld`),
/// unrolled 2 sub-blocks at a time with vector float accumulation (`hsum_f32` hoisted out of block loop).
#[allow(dead_code)]
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn row_iq4xs_q8k(w: *const u8, nb: usize, xd: *const f32, xq: *const i8) -> f32 {
    let lut128 = _mm_loadu_si128(KV_IQ4NL.as_ptr() as *const __m128i);
    let lut = _mm256_broadcastsi128_si256(lut128);
    let m4_128 = _mm_set1_epi8(0x0f);
    let mut acc = _mm256_setzero_ps();
    for b in 0..nb {
        let blk = w.add(b * GU_IQ4XS_BLOCK);
        let d = h2f(rd_u16(blk));
        let mut sh = rd_u16(blk.add(2)) as u32;
        let sl = rd_u32(blk.add(4));
        let qs = blk.add(8);
        let abase = xq.add(b * QK);
        let mut sum0 = _mm256_setzero_si256();
        let mut sum1 = _mm256_setzero_si256();
        for ib in (0..8usize).step_by(2) {
            let ls0 = ((((sl >> (4 * ib)) & 0xFu32) | ((sh << 4) & 0x30u32)) as i32 - 32) as i16;
            let ls1 = ((((sl >> (4 * ib + 4)) & 0xFu32) | ((sh << 2) & 0x30u32)) as i32 - 32) as i16;
            sh >>= 4;

            let q0 = _mm_loadu_si128(qs.add(16 * ib) as *const __m128i);
            let q1 = _mm_loadu_si128(qs.add(16 * ib + 16) as *const __m128i);
            let nib0 = _mm256_insertf128_si256(
                _mm256_castsi128_si256(_mm_and_si128(q0, m4_128)),
                _mm_and_si128(_mm_srli_epi16(q0, 4), m4_128),
                1,
            );
            let nib1 = _mm256_insertf128_si256(
                _mm256_castsi128_si256(_mm_and_si128(q1, m4_128)),
                _mm_and_si128(_mm_srli_epi16(q1, 4), m4_128),
                1,
            );
            let v0 = _mm256_shuffle_epi8(lut, nib0);
            let v1 = _mm256_shuffle_epi8(lut, nib1);
            let a0 = _mm256_loadu_si256(abase.add(32 * ib) as *const __m256i);
            let a1 = _mm256_loadu_si256(abase.add(32 * ib + 32) as *const __m256i);
            let p0 = _mm256_maddubs_epi16(_mm256_sign_epi8(a0, a0), _mm256_sign_epi8(v0, a0));
            let p1 = _mm256_maddubs_epi16(_mm256_sign_epi8(a1, a1), _mm256_sign_epi8(v1, a1));
            sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(p0, _mm256_set1_epi16(ls0)));
            sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(p1, _mm256_set1_epi16(ls1)));
        }
        let s = _mm256_add_epi32(sum0, sum1);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(*xd.add(b) * d), acc);
    }
    hsum_f32(acc)
}

/// One IQ4_XS row (136 B / 256 weights) against a Q8_K activation with precomputed `xu = |xq|`.
/// Zero YMM register spills, single-uop `_mm256_madd_epi16(p16, ls)`, 2x sub-block unroll,
/// and `hsum_f32` hoisted out of the block loop.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn row_iq4xs_q8k_preabs(
    w: *const u8, nb: usize, xd: *const f32, xq: *const i8, xu: *const u8,
) -> f32 {
    let lut128 = _mm_loadu_si128(KV_IQ4NL.as_ptr() as *const __m128i);
    let lut = _mm256_broadcastsi128_si256(lut128);
    let m4_128 = _mm_set1_epi8(0x0f);
    let mut acc = _mm256_setzero_ps();
    for b in 0..nb {
        let blk = w.add(b * GU_IQ4XS_BLOCK);
        let d = h2f(rd_u16(blk));
        let mut sh = rd_u16(blk.add(2)) as u32;
        let sl = rd_u32(blk.add(4));
        let qs = blk.add(8);
        let abase = xq.add(b * QK);
        let ubase = xu.add(b * QK);
        let mut sum0 = _mm256_setzero_si256();
        let mut sum1 = _mm256_setzero_si256();
        for ib in (0..8usize).step_by(2) {
            let ls0 = ((((sl >> (4 * ib)) & 0xFu32) | ((sh << 4) & 0x30u32)) as i32 - 32) as i16;
            let ls1 = ((((sl >> (4 * ib + 4)) & 0xFu32) | ((sh << 2) & 0x30u32)) as i32 - 32) as i16;
            sh >>= 4;

            let q0 = _mm_loadu_si128(qs.add(16 * ib) as *const __m128i);
            let q1 = _mm_loadu_si128(qs.add(16 * ib + 16) as *const __m128i);
            let nib0 = _mm256_insertf128_si256(
                _mm256_castsi128_si256(_mm_and_si128(q0, m4_128)),
                _mm_and_si128(_mm_srli_epi16(q0, 4), m4_128),
                1,
            );
            let nib1 = _mm256_insertf128_si256(
                _mm256_castsi128_si256(_mm_and_si128(q1, m4_128)),
                _mm_and_si128(_mm_srli_epi16(q1, 4), m4_128),
                1,
            );
            let v0 = _mm256_shuffle_epi8(lut, nib0);
            let v1 = _mm256_shuffle_epi8(lut, nib1);
            let a0 = _mm256_loadu_si256(abase.add(32 * ib) as *const __m256i);
            let u0 = _mm256_loadu_si256(ubase.add(32 * ib) as *const __m256i);
            let a1 = _mm256_loadu_si256(abase.add(32 * ib + 32) as *const __m256i);
            let u1 = _mm256_loadu_si256(ubase.add(32 * ib + 32) as *const __m256i);
            let p0 = _mm256_maddubs_epi16(u0, _mm256_sign_epi8(v0, a0));
            let p1 = _mm256_maddubs_epi16(u1, _mm256_sign_epi8(v1, a1));
            sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(p0, _mm256_set1_epi16(ls0)));
            sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(p1, _mm256_set1_epi16(ls1)));
        }
        let s = _mm256_add_epi32(sum0, sum1);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(*xd.add(b) * d), acc);
    }
    hsum_f32(acc)
}

/// One IQ4_XS row dotted against `M` (`2..=4`) Q8_K activations in a SINGLE weight-stream pass!
/// Dequantizes each 32-weight nibble block ONCE via `vpshufb` and multiplies against all `M` tokens,
/// amortizing both DDR4 bandwidth AND IQ4_XS nibble unpacking across `M` tokens.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn row_iq4xs_q8k_m<const M: usize>(
    w: *const u8, nb: usize,
    xds: &[*const f32; M], xqs: &[*const i8; M], xus: &[*const u8; M],
) -> [f32; M] {
    let lut128 = _mm_loadu_si128(KV_IQ4NL.as_ptr() as *const __m128i);
    let lut = _mm256_broadcastsi128_si256(lut128);
    let m4_128 = _mm_set1_epi8(0x0f);
    let mut acc = [_mm256_setzero_ps(); M];
    for b in 0..nb {
        let blk = w.add(b * GU_IQ4XS_BLOCK);
        let d = h2f(rd_u16(blk));
        let mut sh = rd_u16(blk.add(2)) as u32;
        let sl = rd_u32(blk.add(4));
        let qs = blk.add(8);
        let mut sum = [_mm256_setzero_si256(); M];
        for ib in 0..8usize {
            let ls = ((((sl >> (4 * ib)) & 0xFu32) | ((sh << 4) & 0x30u32)) as i32 - 32) as i16;
            sh >>= 2;
            let vls = _mm256_set1_epi16(ls);
            let q16 = _mm_loadu_si128(qs.add(16 * ib) as *const __m128i);
            let nib = _mm256_insertf128_si256(
                _mm256_castsi128_si256(_mm_and_si128(q16, m4_128)),
                _mm_and_si128(_mm_srli_epi16(q16, 4), m4_128),
                1,
            );
            let vals = _mm256_shuffle_epi8(lut, nib);
            let off = b * QK + 32 * ib;
            for t in 0..M {
                let a = _mm256_loadu_si256(xqs[t].add(off) as *const __m256i);
                let u = _mm256_loadu_si256(xus[t].add(off) as *const __m256i);
                let p = _mm256_maddubs_epi16(u, _mm256_sign_epi8(vals, a));
                sum[t] = _mm256_add_epi32(sum[t], _mm256_madd_epi16(p, vls));
            }
        }
        for t in 0..M {
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum[t]), _mm256_set1_ps(*xds[t].add(b) * d), acc[t]);
        }
    }
    let mut out = [0.0f32; M];
    for t in 0..M {
        out[t] = hsum_f32(acc[t]);
    }
    out
}

/// One IQ4_NL row dotted against `M` (`2..=4`) Q8_0 activations in a SINGLE weight-stream pass!
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn row_iq4nl_q8_m<const M: usize>(
    w: *const u8, nb: usize,
    ads: &[*const f32; M], aqs: &[*const i8; M], aus: &[*const u8; M],
) -> [f32; M] {
    let lut128 = _mm_loadu_si128(KV_IQ4NL.as_ptr() as *const __m128i);
    let lut = _mm256_broadcastsi128_si256(lut128);
    let m4_128 = _mm_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_ps(); M];
    for b in 0..nb {
        let blk = w.add(b * DN_IQ4NL_BLOCK);
        let dw = h2f(rd_u16(blk));
        let q16 = _mm_loadu_si128(blk.add(2) as *const __m128i);
        let nib = _mm256_insertf128_si256(
            _mm256_castsi128_si256(_mm_and_si128(q16, m4_128)),
            _mm_and_si128(_mm_srli_epi16(q16, 4), m4_128),
            1,
        );
        let vals = _mm256_shuffle_epi8(lut, nib);
        let off = b * QK8;
        for t in 0..M {
            let a = _mm256_loadu_si256(aqs[t].add(off) as *const __m256i);
            let u = _mm256_loadu_si256(aus[t].add(off) as *const __m256i);
            let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, _mm256_sign_epi8(vals, a)), ones);
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(dw * *ads[t].add(b)), acc[t]);
        }
    }
    let mut out = [0.0f32; M];
    for t in 0..M {
        out[t] = hsum_f32(acc[t]);
    }
    out
}

/// One IQ4_NL row (18 B / 32 weights) against a Q8_0 activation.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn row_iq4nl_q8(w: *const u8, nb: usize, ad: *const f32, aq: *const i8) -> f32 {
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

/// Four consecutive IQ4_NL rows simultaneously against one Q8_0 activation with precomputed `au = |aq|`.
/// Shares activation loads (`a`, `au`, `ad`), eliminates `sign_epi8(a, a)`, and keeps 4 independent FMA chains.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn row_iq4nl_q8_4(
    w0: *const u8, w1: *const u8, w2: *const u8, w3: *const u8,
    nb: usize, ad: *const f32, aq: *const i8, au: *const u8,
) -> (f32, f32, f32, f32) {
    let lut128 = _mm_loadu_si128(KV_IQ4NL.as_ptr() as *const __m128i);
    let lut = _mm256_broadcastsi128_si256(lut128);
    let m4_128 = _mm_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    for b in 0..nb {
        let a = _mm256_loadu_si256(aq.add(b * QK8) as *const __m256i);
        let u = _mm256_loadu_si256(au.add(b * QK8) as *const __m256i);
        let adb = *ad.add(b);

        macro_rules! step_row {
            ($wp:expr, $acc:expr) => {{
                let blk = $wp.add(b * DN_IQ4NL_BLOCK);
                let q16 = _mm_loadu_si128(blk.add(2) as *const __m128i);
                let nib = _mm256_insertf128_si256(
                    _mm256_castsi128_si256(_mm_and_si128(q16, m4_128)),
                    _mm_and_si128(_mm_srli_epi16(q16, 4), m4_128),
                    1,
                );
                let vals = _mm256_shuffle_epi8(lut, nib);
                let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, _mm256_sign_epi8(vals, a)), ones);
                $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(h2f(rd_u16(blk)) * adb), $acc);
            }};
        }
        step_row!(w0, acc0);
        step_row!(w1, acc1);
        step_row!(w2, acc2);
        step_row!(w3, acc3);
    }
    (hsum_f32(acc0), hsum_f32(acc1), hsum_f32(acc2), hsum_f32(acc3))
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
    xu: usize,
    xb: usize,
    act: usize,
    actd: usize,
    actq: usize,
    actu: usize,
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
    sleeping: AtomicUsize,
    quit: AtomicBool,
    failed: AtomicBool,
    mx: Mutex<()>,
    cv: Condvar,
    job: std::cell::UnsafeCell<Option<Job>>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

// The job descriptor only holds addresses; ownership is enforced by the release/acquire gen + done protocol.
unsafe impl Send for Pool {}
unsafe impl Sync for Pool {}

impl Pool {
    fn new(workers: usize) -> Pool {
        Pool {
            workers,
            gen: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            bar: AtomicUsize::new(0),
            sleeping: AtomicUsize::new(0),
            quit: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            mx: Mutex::new(()),
            cv: Condvar::new(),
            job: std::cell::UnsafeCell::new(None),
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
            // Short spin phase (~30-50 us) avoids futex wakeup latency during active decode while
            // falling back to 0%-CPU Condvar sleep when idle.
            let mut got = false;
            for _ in 0..8000 {
                if self.quit.load(Ordering::Relaxed) {
                    return;
                }
                let g = self.gen.load(Ordering::Acquire);
                if g != seen {
                    seen = g;
                    got = true;
                    break;
                }
                std::hint::spin_loop();
            }
            if !got {
                self.sleeping.fetch_add(1, Ordering::AcqRel);
                let mut guard = self.mx.lock().unwrap();
                loop {
                    if self.quit.load(Ordering::Relaxed) {
                        self.sleeping.fetch_sub(1, Ordering::AcqRel);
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
                self.sleeping.fetch_sub(1, Ordering::AcqRel);
            }
            // SAFETY: main thread writes `*self.job.get()` before release-storing `gen` and does not
            // overwrite it until all workers increment `done`.
            let job = unsafe { (*self.job.get()).unwrap() };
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
        // SAFETY: no worker is running a previous job because `run` always waits for `done == workers`.
        unsafe { *self.job.get() = Some(job) };
        self.done.store(0, Ordering::Relaxed);
        self.gen.fetch_add(1, Ordering::Release);
        if self.sleeping.load(Ordering::Acquire) > 0 {
            let _g = self.mx.lock().unwrap();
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
    let xu = j.xu as *const u8;
    let xb = j.xb as *const i16;
    let act = j.act as *mut f32;
    let actd = j.actd as *mut f32;
    let actq = j.actq as *mut i8;
    let actu = j.actu as *mut u8;
    let mut g_tmp = [0.0f32; QK8];
    let mut u_tmp = [0.0f32; QK8];
    for b in b0..b1 {
        // b counts (slot, 32-value block): slot k holds the expert the router picked, `sel[k]`
        let k = b / (FF / QK8);
        let e = j.sel[k] as usize;
        let i0 = (b % (FF / QK8)) * QK8;
        let base = gu.add(e * gu_expert);
        match j.gu_ty {
            GuTy::Q4K => {
                for l in 0..QK8 {
                    g_tmp[l] = row_q4k_q8k(base.add((i0 + l) * j.gu_row), nb, xd, xq, xb);
                }
                for l in 0..QK8 {
                    u_tmp[l] = row_q4k_q8k(base.add((FF + i0 + l) * j.gu_row), nb, xd, xq, xb);
                }
            }
            GuTy::Iq4Xs => {
                // Stream 32 consecutive gate rows, then 32 consecutive up rows using the zero-spill
                // 1-row preabs kernel (2x sub-block unrolled, madd_epi16, contiguous DRAM burst).
                for l in 0..QK8 {
                    g_tmp[l] = row_iq4xs_q8k_preabs(base.add((i0 + l) * j.gu_row), nb, xd, xq, xu);
                }
                for l in 0..QK8 {
                    u_tmp[l] = row_iq4xs_q8k_preabs(base.add((FF + i0 + l) * j.gu_row), nb, xd, xq, xu);
                }
            }
        }
        let dst = act.add(k * FF + i0);
        let mut l = 0usize;
        while l < QK8 {
            let gv = _mm256_loadu_ps(g_tmp.as_ptr().add(l));
            let uv = _mm256_loadu_ps(u_tmp.as_ptr().add(l));
            _mm256_storeu_ps(dst.add(l), situ_8_avx2(gv, uv, j.beta, j.lbeta));
            l += 8;
        }
        // quantize this 32-value block of the intermediate + precompute |actq| for down_share
        let qdst = actq.add(k * FF + i0);
        quantize_q8_0(dst, 1, actd.add(k * (FF / QK8) + b % (FF / QK8)), qdst);
        precompute_abs_i8(qdst, actu.add(k * FF + i0), QK8);
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn down_share(j: &Job, r0: usize, r1: usize) {
    let dn = j.dn as *const u8;
    let dn_expert = j.dn_row * E;
    let nb = j.dn_row / j.dn_ty.block_bytes();
    let actd = j.actd as *const f32;
    let actq = j.actq as *const i8;
    let actu = j.actu as *const u8;
    let out = j.out as *mut f32;
    // Expert-outer, row-inner in 256-row tiles (1 KiB L1-resident accumulator):
    // streams 100% sequentially through each expert's down weights 4 rows at a time instead of
    // jumping 1.42 MiB across TOPK=8 experts on every 576-byte row.
    const TILE: usize = 256;
    let mut tile_acc = [0.0f32; TILE];
    let mut t0 = r0;
    while t0 < r1 {
        let len = (r1 - t0).min(TILE);
        for v in &mut tile_acc[..len] {
            *v = 0.0;
        }
        for k in 0..TOPK {
            let e = j.sel[k] as usize;
            let wk = j.w[k];
            let ebase = dn.add(e * dn_expert);
            let ad = actd.add(k * (FF / QK8));
            let aq = actq.add(k * FF);
            let au = actu.add(k * FF);
            let mut i = 0usize;
            match j.dn_ty {
                DnTy::Iq4Nl => {
                    while i + 4 <= len {
                        let r = t0 + i;
                        let (d0, d1, d2, d3) = row_iq4nl_q8_4(
                            ebase.add(r * j.dn_row),
                            ebase.add((r + 1) * j.dn_row),
                            ebase.add((r + 2) * j.dn_row),
                            ebase.add((r + 3) * j.dn_row),
                            nb, ad, aq, au,
                        );
                        tile_acc[i] += wk * d0;
                        tile_acc[i + 1] += wk * d1;
                        tile_acc[i + 2] += wk * d2;
                        tile_acc[i + 3] += wk * d3;
                        i += 4;
                    }
                    while i < len {
                        let d = row_iq4nl_q8(ebase.add((t0 + i) * j.dn_row), nb, ad, aq);
                        tile_acc[i] += wk * d;
                        i += 1;
                    }
                }
                DnTy::Q8_0 => {
                    while i + 4 <= len {
                        let r = t0 + i;
                        let (d0, d1, d2, d3) = row_q8_0_q8_4(
                            ebase.add(r * j.dn_row),
                            ebase.add((r + 1) * j.dn_row),
                            ebase.add((r + 2) * j.dn_row),
                            ebase.add((r + 3) * j.dn_row),
                            nb, ad, aq, au,
                        );
                        tile_acc[i] += wk * d0;
                        tile_acc[i + 1] += wk * d1;
                        tile_acc[i + 2] += wk * d2;
                        tile_acc[i + 3] += wk * d3;
                        i += 4;
                    }
                    while i < len {
                        let d = row_q8_0_q8(ebase.add((t0 + i) * j.dn_row), nb, ad, aq);
                        tile_acc[i] += wk * d;
                        i += 1;
                    }
                }
                DnTy::Q5_0 => {
                    while i < len {
                        let d = row_q5_0_q8(ebase.add((t0 + i) * j.dn_row), nb, ad, aq);
                        tile_acc[i] += wk * d;
                        i += 1;
                    }
                }
            }
        }
        std::ptr::copy_nonoverlapping(tile_acc.as_ptr(), out.add(t0), len);
        t0 += len;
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
    xu: Vec<u8>,
    xb: Vec<i16>,
    act: Vec<f32>,
    actd: Vec<f32>,
    actq: Vec<i8>,
    actu: Vec<u8>,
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
            xu: vec![0; E],
            xb: vec![0; E / 16],
            act: vec![0.0; TOPK * FF],
            actd: vec![0.0; TOPK * FF / QK8],
            actq: vec![0; TOPK * FF],
            actu: vec![0; TOPK * FF],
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
            xu: self.xu.as_ptr() as usize,
            xb: self.xb.as_ptr() as usize,
            act: self.act.as_ptr() as usize,
            actd: self.actd.as_ptr() as usize,
            actq: self.actq.as_ptr() as usize,
            actu: self.actu.as_ptr() as usize,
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
        unsafe {
            quantize_q8k(self.xh.as_ptr(), E / QK, self.xd.as_mut_ptr(), self.xq.as_mut_ptr(), self.xb.as_mut_ptr());
            precompute_abs_i8(self.xq.as_ptr(), self.xu.as_mut_ptr(), E);
        }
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
            unsafe {
                quantize_q8_0(self.act.as_ptr().add(k * FF), FF / QK8, self.actd.as_mut_ptr().add(k * (FF / QK8)), self.actq.as_mut_ptr().add(k * FF));
                precompute_abs_i8(self.actq.as_ptr().add(k * FF), self.actu.as_mut_ptr().add(k * FF), FF);
            }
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
        unsafe {
            quantize_q8k(self.xh.as_ptr(), E / QK, self.xd.as_mut_ptr(), self.xq.as_mut_ptr(), self.xb.as_mut_ptr());
            precompute_abs_i8(self.xq.as_ptr(), self.xu.as_mut_ptr(), E);
        }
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
        unsafe {
            quantize_q8k(x.as_ptr(), E / QK, self.xd.as_mut_ptr(), self.xq.as_mut_ptr(), self.xb.as_mut_ptr());
            precompute_abs_i8(self.xq.as_ptr(), self.xu.as_mut_ptr(), E);
        }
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
    xu: Vec<u8>,
    xb: Vec<i16>,
    act: Vec<f32>,
    actd: Vec<f32>,
    actq: Vec<i8>,
    actu: Vec<u8>,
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
            xu: vec![0; E],
            xb: vec![0; E / 16],
            act: vec![0.0; TOPK * FF],
            actd: vec![0.0; TOPK * FF / QK8],
            actq: vec![0; TOPK * FF],
            actu: vec![0; TOPK * FF],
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
        unsafe {
            quantize_q8k(x.as_ptr(), E / QK, self.xd.as_mut_ptr(), self.xq.as_mut_ptr(), self.xb.as_mut_ptr());
            precompute_abs_i8(self.xq.as_ptr(), self.xu.as_mut_ptr(), E);
        }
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
            xu: self.xu.as_ptr() as usize,
            xb: self.xb.as_ptr() as usize,
            act: self.act.as_ptr() as usize,
            actd: self.actd.as_ptr() as usize,
            actq: self.actq.as_ptr() as usize,
            actu: self.actu.as_ptr() as usize,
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

/// Expert-grouped multi-token MoE batch runner (amortizes each unique expert's DDR4 weight read
/// across all tokens routed to it, breaking past the single-token DDR4 bandwidth ceiling!).
///
/// Groups `(token, k_slot)` assignments by expert ID `e`:
/// - Phase 1 (parallel over `(expert_group, 32-row block)`): streams expert `e`'s `gu` weights ONCE
///   for up to 4 tokens at a time via `row_iq4xs_q8k_m::<M>`, computes AVX2 SiTU + Q8_0 quantize + `|actq|`.
/// - Phase 2 (parallel over output row slices `r0..r1`): streams each unique expert `e`'s `dn` weights
///   ONCE for all tokens routed to `e` via `row_iq4nl_q8_m::<M>` and accumulates `w[t,k] * d` into `out[t, r]`.
#[derive(Clone, Copy)]
struct ExpertGroup {
    expert: usize,
    count: usize,
    /// `(token_idx, slot_idx)` pairs routed to `expert` (up to 8 tokens).
    toks: [usize; 8],
    slots: [usize; 8],
    ws: [f32; 8],
}

impl HostMoeWorker {
    /// Run a batch of `T` (`1..=8`) tokens through one MoE layer, grouping by expert ID so every
    /// shared expert is read from DDR4 **ONCE** across the batch!
    /// Returns the number of unique experts touched (`<= T * TOPK`) and fills `outs` (`T * E` floats).
    #[allow(clippy::too_many_arguments)]
    pub fn run_layer_batch(
        &mut self,
        xs: &[&[f32]],
        sels: &[[i32; TOPK]],
        ws: &[[f32; TOPK]],
        gu: &[u8],
        gu_row: usize,
        gu_ty: GuTy,
        dn: &[u8],
        dn_row: usize,
        dn_ty: DnTy,
        beta: f32,
        lbeta: f32,
        outs: &mut [f32],
    ) -> usize {
        let nt = xs.len();
        assert!((1..=8).contains(&nt) && sels.len() == nt && ws.len() == nt && outs.len() == nt * E);
        if nt == 1 {
            let y = self.run_layer(xs[0], sels[0], ws[0], gu, gu_row, gu_ty, dn, dn_row, dn_ty, beta, lbeta);
            outs.copy_from_slice(y);
            return TOPK;
        }
        // 1. Quantize all `nt` input vectors to Q8_K + precomputed |xq|
        let nb_gu = E / QK;
        let mut xds = vec![0.0f32; nt * nb_gu];
        let mut xqs = vec![0i8; nt * E];
        let mut xus = vec![0u8; nt * E];
        let mut xbs = vec![0i16; nt * (E / 16)];
        for t in 0..nt {
            assert_eq!(xs[t].len(), E);
            unsafe {
                quantize_q8k(
                    xs[t].as_ptr(), nb_gu,
                    xds.as_mut_ptr().add(t * nb_gu),
                    xqs.as_mut_ptr().add(t * E),
                    xbs.as_mut_ptr().add(t * (E / 16)),
                );
                precompute_abs_i8(xqs.as_ptr().add(t * E), xus.as_mut_ptr().add(t * E), E);
            }
        }

        // 2. Group all `nt * TOPK` assignments by expert ID `e`
        let mut groups: Vec<ExpertGroup> = Vec::with_capacity(nt * TOPK);
        for t in 0..nt {
            for k in 0..TOPK {
                let e = sels[t][k] as usize;
                let wk = ws[t][k];
                if let Some(g) = groups.iter_mut().find(|g| g.expert == e) {
                    let c = g.count;
                    if c < 8 {
                        g.toks[c] = t;
                        g.slots[c] = k;
                        g.ws[c] = wk;
                        g.count = c + 1;
                    }
                } else {
                    let mut g = ExpertGroup { expert: e, count: 1, toks: [0; 8], slots: [0; 8], ws: [0.0; 8] };
                    g.toks[0] = t;
                    g.slots[0] = k;
                    g.ws[0] = wk;
                    groups.push(g);
                }
            }
        }
        groups.sort_unstable_by_key(|g| g.expert);
        let n_uniq = groups.len();

        // Intermediate buffers indexed by `(t * TOPK + k)`
        let total_slots = nt * TOPK;
        let mut act = vec![0.0f32; total_slots * FF];
        let mut actd = vec![0.0f32; total_slots * (FF / QK8)];
        let mut actq = vec![0i8; total_slots * FF];
        let mut actu = vec![0u8; total_slots * FF];
        outs.fill(0.0);

        let nthreads = self.nthreads;
        let gu_ptr = gu.as_ptr() as usize;
        let dn_ptr = dn.as_ptr() as usize;
        let xds_ptr = xds.as_ptr() as usize;
        let xqs_ptr = xqs.as_ptr() as usize;
        let xus_ptr = xus.as_ptr() as usize;
        let xbs_ptr = xbs.as_ptr() as usize;
        let act_ptr = act.as_mut_ptr() as usize;
        let actd_ptr = actd.as_mut_ptr() as usize;
        let actq_ptr = actq.as_mut_ptr() as usize;
        let actu_ptr = actu.as_mut_ptr() as usize;
        let outs_ptr = outs.as_mut_ptr() as usize;
        let groups_ref = &groups;

        // Phase 1: GU + SiTU + Q8_0 across `(unique_expert, 32-row block)`
        let nblk_per_exp = FF / QK8;
        let total_blks = n_uniq * nblk_per_exp;
        std::thread::scope(|s| {
            for tid in 0..nthreads {
                let per = total_blks.div_ceil(nthreads);
                let b0 = (tid * per).min(total_blks);
                let b1 = ((tid + 1) * per).min(total_blks);
                s.spawn(move || unsafe {
                    gu_batch_share(
                        groups_ref, b0, b1, nblk_per_exp,
                        gu_ptr as *const u8, gu_row, gu_ty,
                        xds_ptr as *const f32, xqs_ptr as *const i8, xus_ptr as *const u8, xbs_ptr as *const i16,
                        act_ptr as *mut f32, actd_ptr as *mut f32, actq_ptr as *mut i8, actu_ptr as *mut u8,
                        beta, lbeta,
                    );
                });
            }
        });

        // Phase 2: DN across output rows `r0..r1`, expert-group outer!
        std::thread::scope(|s| {
            for tid in 0..nthreads {
                let per = E.div_ceil(nthreads);
                let r0 = (tid * per).min(E);
                let r1 = ((tid + 1) * per).min(E);
                s.spawn(move || unsafe {
                    dn_batch_share(
                        groups_ref, nt, r0, r1,
                        dn_ptr as *const u8, dn_row, dn_ty,
                        actd_ptr as *const f32, actq_ptr as *const i8, actu_ptr as *const u8,
                        outs_ptr as *mut f32,
                    );
                });
            }
        });
        n_uniq
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn gu_batch_share(
    groups: &[ExpertGroup], b0: usize, b1: usize, nblk_per_exp: usize,
    gu: *const u8, gu_row: usize, gu_ty: GuTy,
    xds: *const f32, xqs: *const i8, xus: *const u8, xbs: *const i16,
    act: *mut f32, actd: *mut f32, actq: *mut i8, actu: *mut u8,
    beta: f32, lbeta: f32,
) {
    let nb = gu_row / gu_ty.block_bytes();
    let gu_exp = gu_row * 2 * FF;
    let nb_q8k = E / QK;
    let mut g_tmp = [[0.0f32; QK8]; 4];
    let mut u_tmp = [[0.0f32; QK8]; 4];
    for b in b0..b1 {
        let gi = b / nblk_per_exp;
        let blk_i = b % nblk_per_exp;
        let i0 = blk_i * QK8;
        let grp = &groups[gi];
        let base = gu.add(grp.expert * gu_exp);
        let mut off = 0usize;
        while off < grp.count {
            let m = (grp.count - off).min(4);
            match (gu_ty, m) {
                (GuTy::Iq4Xs, 1) => {
                    let t0 = grp.toks[off];
                    let (xd0, xq0, xu0) = (xds.add(t0 * nb_q8k), xqs.add(t0 * E), xus.add(t0 * E));
                    for l in 0..QK8 { g_tmp[0][l] = row_iq4xs_q8k_preabs(base.add((i0 + l) * gu_row), nb, xd0, xq0, xu0); }
                    for l in 0..QK8 { u_tmp[0][l] = row_iq4xs_q8k_preabs(base.add((FF + i0 + l) * gu_row), nb, xd0, xq0, xu0); }
                }
                (GuTy::Iq4Xs, 2) => {
                    let (t0, t1) = (grp.toks[off], grp.toks[off + 1]);
                    let xd = [xds.add(t0 * nb_q8k), xds.add(t1 * nb_q8k)];
                    let xq = [xqs.add(t0 * E), xqs.add(t1 * E)];
                    let xu = [xus.add(t0 * E), xus.add(t1 * E)];
                    for l in 0..QK8 {
                        let o = row_iq4xs_q8k_m::<2>(base.add((i0 + l) * gu_row), nb, &xd, &xq, &xu);
                        g_tmp[0][l] = o[0]; g_tmp[1][l] = o[1];
                    }
                    for l in 0..QK8 {
                        let o = row_iq4xs_q8k_m::<2>(base.add((FF + i0 + l) * gu_row), nb, &xd, &xq, &xu);
                        u_tmp[0][l] = o[0]; u_tmp[1][l] = o[1];
                    }
                }
                (GuTy::Iq4Xs, 3) => {
                    let (t0, t1, t2) = (grp.toks[off], grp.toks[off + 1], grp.toks[off + 2]);
                    let xd = [xds.add(t0 * nb_q8k), xds.add(t1 * nb_q8k), xds.add(t2 * nb_q8k)];
                    let xq = [xqs.add(t0 * E), xqs.add(t1 * E), xqs.add(t2 * E)];
                    let xu = [xus.add(t0 * E), xus.add(t1 * E), xus.add(t2 * E)];
                    for l in 0..QK8 {
                        let o = row_iq4xs_q8k_m::<3>(base.add((i0 + l) * gu_row), nb, &xd, &xq, &xu);
                        g_tmp[0][l] = o[0]; g_tmp[1][l] = o[1]; g_tmp[2][l] = o[2];
                    }
                    for l in 0..QK8 {
                        let o = row_iq4xs_q8k_m::<3>(base.add((FF + i0 + l) * gu_row), nb, &xd, &xq, &xu);
                        u_tmp[0][l] = o[0]; u_tmp[1][l] = o[1]; u_tmp[2][l] = o[2];
                    }
                }
                (GuTy::Iq4Xs, 4) => {
                    let (t0, t1, t2, t3) = (grp.toks[off], grp.toks[off + 1], grp.toks[off + 2], grp.toks[off + 3]);
                    let xd = [xds.add(t0 * nb_q8k), xds.add(t1 * nb_q8k), xds.add(t2 * nb_q8k), xds.add(t3 * nb_q8k)];
                    let xq = [xqs.add(t0 * E), xqs.add(t1 * E), xqs.add(t2 * E), xqs.add(t3 * E)];
                    let xu = [xus.add(t0 * E), xus.add(t1 * E), xus.add(t2 * E), xus.add(t3 * E)];
                    for l in 0..QK8 {
                        let o = row_iq4xs_q8k_m::<4>(base.add((i0 + l) * gu_row), nb, &xd, &xq, &xu);
                        for j in 0..4 { g_tmp[j][l] = o[j]; }
                    }
                    for l in 0..QK8 {
                        let o = row_iq4xs_q8k_m::<4>(base.add((FF + i0 + l) * gu_row), nb, &xd, &xq, &xu);
                        for j in 0..4 { u_tmp[j][l] = o[j]; }
                    }
                }
                _ => {
                    for j in 0..m {
                        let t = grp.toks[off + j];
                        let (xd, xq, xb) = (xds.add(t * nb_q8k), xqs.add(t * E), xbs.add(t * (E / 16)));
                        for l in 0..QK8 { g_tmp[j][l] = row_q4k_q8k(base.add((i0 + l) * gu_row), nb, xd, xq, xb); }
                        for l in 0..QK8 { u_tmp[j][l] = row_q4k_q8k(base.add((FF + i0 + l) * gu_row), nb, xd, xq, xb); }
                    }
                }
            }
            for j in 0..m {
                let sidx = grp.toks[off + j] * TOPK + grp.slots[off + j];
                let dst = act.add(sidx * FF + i0);
                let mut l = 0usize;
                while l < QK8 {
                    let gv = _mm256_loadu_ps(g_tmp[j].as_ptr().add(l));
                    let uv = _mm256_loadu_ps(u_tmp[j].as_ptr().add(l));
                    _mm256_storeu_ps(dst.add(l), situ_8_avx2(gv, uv, beta, lbeta));
                    l += 8;
                }
                let qdst = actq.add(sidx * FF + i0);
                quantize_q8_0(dst, 1, actd.add(sidx * nblk_per_exp + blk_i), qdst);
                precompute_abs_i8(qdst, actu.add(sidx * FF + i0), QK8);
            }
            off += m;
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn dn_batch_share(
    groups: &[ExpertGroup], nt: usize, r0: usize, r1: usize,
    dn: *const u8, dn_row: usize, dn_ty: DnTy,
    actd: *const f32, actq: *const i8, actu: *const u8,
    outs: *mut f32,
) {
    let nb = dn_row / dn_ty.block_bytes();
    let dn_exp = dn_row * E;
    let nblk_ff = FF / QK8;
    const TILE: usize = 128;
    let mut tile_acc = [[0.0f32; TILE]; 8];
    let mut t0 = r0;
    while t0 < r1 {
        let len = (r1 - t0).min(TILE);
        for tok in 0..nt {
            for v in &mut tile_acc[tok][..len] { *v = 0.0; }
        }
        for grp in groups {
            let ebase = dn.add(grp.expert * dn_exp);
            let mut off = 0usize;
            while off < grp.count {
                let m = (grp.count - off).min(4);
                match (dn_ty, m) {
                    (DnTy::Iq4Nl, 1) => {
                        let tok = grp.toks[off];
                        let sidx = tok * TOPK + grp.slots[off];
                        let wk = grp.ws[off];
                        let (ad, aq, au) = (actd.add(sidx * nblk_ff), actq.add(sidx * FF), actu.add(sidx * FF));
                        let mut i = 0usize;
                        while i + 4 <= len {
                            let r = t0 + i;
                            let (d0, d1, d2, d3) = row_iq4nl_q8_4(
                                ebase.add(r * dn_row), ebase.add((r + 1) * dn_row),
                                ebase.add((r + 2) * dn_row), ebase.add((r + 3) * dn_row),
                                nb, ad, aq, au,
                            );
                            tile_acc[tok][i] += wk * d0;
                            tile_acc[tok][i + 1] += wk * d1;
                            tile_acc[tok][i + 2] += wk * d2;
                            tile_acc[tok][i + 3] += wk * d3;
                            i += 4;
                        }
                        while i < len {
                            tile_acc[tok][i] += wk * row_iq4nl_q8(ebase.add((t0 + i) * dn_row), nb, ad, aq);
                            i += 1;
                        }
                    }
                    (DnTy::Iq4Nl, 2) => {
                        let (t_a, t_b) = (grp.toks[off], grp.toks[off + 1]);
                        let (sa, sb) = (t_a * TOPK + grp.slots[off], t_b * TOPK + grp.slots[off + 1]);
                        let (wa, wb) = (grp.ws[off], grp.ws[off + 1]);
                        let ad = [actd.add(sa * nblk_ff), actd.add(sb * nblk_ff)];
                        let aq = [actq.add(sa * FF), actq.add(sb * FF)];
                        let au = [actu.add(sa * FF), actu.add(sb * FF)];
                        for i in 0..len {
                            let o = row_iq4nl_q8_m::<2>(ebase.add((t0 + i) * dn_row), nb, &ad, &aq, &au);
                            tile_acc[t_a][i] += wa * o[0];
                            tile_acc[t_b][i] += wb * o[1];
                        }
                    }
                    (DnTy::Iq4Nl, 3) => {
                        let (t_a, t_b, t_c) = (grp.toks[off], grp.toks[off + 1], grp.toks[off + 2]);
                        let (sa, sb, sc) = (t_a * TOPK + grp.slots[off], t_b * TOPK + grp.slots[off + 1], t_c * TOPK + grp.slots[off + 2]);
                        let (wa, wb, wc) = (grp.ws[off], grp.ws[off + 1], grp.ws[off + 2]);
                        let ad = [actd.add(sa * nblk_ff), actd.add(sb * nblk_ff), actd.add(sc * nblk_ff)];
                        let aq = [actq.add(sa * FF), actq.add(sb * FF), actq.add(sc * FF)];
                        let au = [actu.add(sa * FF), actu.add(sb * FF), actu.add(sc * FF)];
                        for i in 0..len {
                            let o = row_iq4nl_q8_m::<3>(ebase.add((t0 + i) * dn_row), nb, &ad, &aq, &au);
                            tile_acc[t_a][i] += wa * o[0];
                            tile_acc[t_b][i] += wb * o[1];
                            tile_acc[t_c][i] += wc * o[2];
                        }
                    }
                    (DnTy::Iq4Nl, 4) => {
                        let (t_a, t_b, t_c, t_d) = (grp.toks[off], grp.toks[off + 1], grp.toks[off + 2], grp.toks[off + 3]);
                        let (sa, sb, sc, sd) = (
                            t_a * TOPK + grp.slots[off], t_b * TOPK + grp.slots[off + 1],
                            t_c * TOPK + grp.slots[off + 2], t_d * TOPK + grp.slots[off + 3],
                        );
                        let (wa, wb, wc, wd) = (grp.ws[off], grp.ws[off + 1], grp.ws[off + 2], grp.ws[off + 3]);
                        let ad = [actd.add(sa * nblk_ff), actd.add(sb * nblk_ff), actd.add(sc * nblk_ff), actd.add(sd * nblk_ff)];
                        let aq = [actq.add(sa * FF), actq.add(sb * FF), actq.add(sc * FF), actq.add(sd * FF)];
                        let au = [actu.add(sa * FF), actu.add(sb * FF), actu.add(sc * FF), actu.add(sd * FF)];
                        for i in 0..len {
                            let o = row_iq4nl_q8_m::<4>(ebase.add((t0 + i) * dn_row), nb, &ad, &aq, &au);
                            tile_acc[t_a][i] += wa * o[0];
                            tile_acc[t_b][i] += wb * o[1];
                            tile_acc[t_c][i] += wc * o[2];
                            tile_acc[t_d][i] += wd * o[3];
                        }
                    }
                    _ => {
                        for j in 0..m {
                            let tok = grp.toks[off + j];
                            let sidx = tok * TOPK + grp.slots[off + j];
                            let wk = grp.ws[off + j];
                            let (ad, aq) = (actd.add(sidx * nblk_ff), actq.add(sidx * FF));
                            for i in 0..len {
                                let d = match dn_ty {
                                    DnTy::Q8_0 => row_q8_0_q8(ebase.add((t0 + i) * dn_row), nb, ad, aq),
                                    DnTy::Q5_0 => row_q5_0_q8(ebase.add((t0 + i) * dn_row), nb, ad, aq),
                                    DnTy::Iq4Nl => row_iq4nl_q8(ebase.add((t0 + i) * dn_row), nb, ad, aq),
                                };
                                tile_acc[tok][i] += wk * d;
                            }
                        }
                    }
                }
                off += m;
            }
        }
        for tok in 0..nt {
            std::ptr::copy_nonoverlapping(tile_acc[tok].as_ptr(), outs.add(tok * E + t0), len);
        }
        t0 += len;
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

    #[test]
    fn multirow_and_situ_avx2_match_reference() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")) {
            return;
        }
        let mut seed = 0x4242_cafe_1337_9999u64;
        // 1. row_iq4xs_q8k_preabs + row_iq4xs_q8k_m::<4>
        let nb = E / QK;
        let w0 = iq4xs_row(nb, &mut seed);
        let x: Vec<f32> = (0..nb * QK).map(|_| rnd(&mut seed) * 3.0).collect();
        let x1: Vec<f32> = (0..nb * QK).map(|_| rnd(&mut seed) * 3.0).collect();
        let mut xd = vec![0.0f32; nb];
        let mut xq = vec![0i8; nb * QK];
        let mut xu = vec![0u8; nb * QK];
        let mut xb = vec![0i16; nb * 16];
        let mut xd1 = vec![0.0f32; nb];
        let mut xq1 = vec![0i8; nb * QK];
        let mut xu1 = vec![0u8; nb * QK];
        let mut xb1 = vec![0i16; nb * 16];
        quantize_q8k_ref(&x, &mut xd, &mut xq, &mut xb);
        quantize_q8k_ref(&x1, &mut xd1, &mut xq1, &mut xb1);
        unsafe {
            precompute_abs_i8(xq.as_ptr(), xu.as_mut_ptr(), xq.len());
            precompute_abs_i8(xq1.as_ptr(), xu1.as_mut_ptr(), xq1.len());
        }
        let want0 = row_iq4xs_q8k_ref(&w0, nb, &xd, &xq);
        let want1 = row_iq4xs_q8k_ref(&w0, nb, &xd1, &xq1);
        let got0 = unsafe { row_iq4xs_q8k_preabs(w0.as_ptr(), nb, xd.as_ptr(), xq.as_ptr(), xu.as_ptr()) };
        assert!((want0 - got0).abs() / want0.abs().max(1e-6) < 1e-5, "iq4xs_preabs: {want0} vs {got0}");
        let got_m = unsafe {
            row_iq4xs_q8k_m::<4>(
                w0.as_ptr(), nb,
                &[xd.as_ptr(), xd1.as_ptr(), xd.as_ptr(), xd1.as_ptr()],
                &[xq.as_ptr(), xq1.as_ptr(), xq.as_ptr(), xq1.as_ptr()],
                &[xu.as_ptr(), xu1.as_ptr(), xu.as_ptr(), xu1.as_ptr()],
            )
        };
        assert!((want0 - got_m[0]).abs() / want0.abs().max(1e-6) < 1e-5);
        assert!((want1 - got_m[1]).abs() / want1.abs().max(1e-6) < 1e-5);
        assert!((want0 - got_m[2]).abs() / want0.abs().max(1e-6) < 1e-5);
        assert!((want1 - got_m[3]).abs() / want1.abs().max(1e-6) < 1e-5);

        // 2. row_iq4nl_q8_4
        let nbd = FF / QK8;
        let d0 = iq4nl_row(nbd, &mut seed);
        let d1 = iq4nl_row(nbd, &mut seed);
        let d2 = iq4nl_row(nbd, &mut seed);
        let d3 = iq4nl_row(nbd, &mut seed);
        let a: Vec<f32> = (0..FF).map(|_| rnd(&mut seed) * 2.5).collect();
        let mut ad = vec![0.0f32; nbd];
        let mut aq = vec![0i8; FF];
        let mut au = vec![0u8; FF];
        quantize_q8_0_ref(&a, &mut ad, &mut aq);
        unsafe { precompute_abs_i8(aq.as_ptr(), au.as_mut_ptr(), FF) };
        let got_nl = unsafe {
            row_iq4nl_q8_4(d0.as_ptr(), d1.as_ptr(), d2.as_ptr(), d3.as_ptr(), nbd, ad.as_ptr(), aq.as_ptr(), au.as_ptr())
        };
        for (idx, (row, got)) in [(&d0, got_nl.0), (&d1, got_nl.1), (&d2, got_nl.2), (&d3, got_nl.3)].iter().enumerate() {
            let want = row_iq4nl_q8_ref(row, nbd, &ad, &aq);
            assert!((want - *got).abs() / want.abs().max(1e-6) < 1e-5, "iq4nl_4[{idx}]: {want} vs {got}");
        }

        // 3. row_q8_0_q8_4 and row_q8_0_q8_2x2
        let q0 = q8_0_row(nbd, &mut seed);
        let q1 = q8_0_row(nbd, &mut seed);
        let q2 = q8_0_row(nbd, &mut seed);
        let q3 = q8_0_row(nbd, &mut seed);
        let got_q4 = unsafe {
            row_q8_0_q8_4(q0.as_ptr(), q1.as_ptr(), q2.as_ptr(), q3.as_ptr(), nbd, ad.as_ptr(), aq.as_ptr(), au.as_ptr())
        };
        for (idx, (row, got)) in [(&q0, got_q4.0), (&q1, got_q4.1), (&q2, got_q4.2), (&q3, got_q4.3)].iter().enumerate() {
            let want = row_q8_0_q8_ref(row, nbd, &ad, &aq);
            assert!((want - *got).abs() / want.abs().max(1e-6) < 1e-5, "q8_0_4[{idx}]: {want} vs {got}");
        }
        let a2: Vec<f32> = (0..FF).map(|_| rnd(&mut seed) * 2.5).collect();
        let mut ad2 = vec![0.0f32; nbd];
        let mut aq2 = vec![0i8; FF];
        let mut au2 = vec![0u8; FF];
        quantize_q8_0_ref(&a2, &mut ad2, &mut aq2);
        unsafe { precompute_abs_i8(aq2.as_ptr(), au2.as_mut_ptr(), FF) };
        let ((g00, g01), (g10, g11)) = unsafe {
            row_q8_0_q8_2x2(
                q0.as_ptr(), q1.as_ptr(), nbd,
                ad.as_ptr(), aq.as_ptr(), au.as_ptr(),
                ad2.as_ptr(), aq2.as_ptr(), au2.as_ptr(),
            )
        };
        for (label, got, want) in [
            ("00", g00, row_q8_0_q8_ref(&q0, nbd, &ad, &aq)),
            ("01", g01, row_q8_0_q8_ref(&q0, nbd, &ad2, &aq2)),
            ("10", g10, row_q8_0_q8_ref(&q1, nbd, &ad, &aq)),
            ("11", g11, row_q8_0_q8_ref(&q1, nbd, &ad2, &aq2)),
        ] {
            assert!((want - got).abs() / want.abs().max(1e-6) < 1e-5, "q8_0_2x2[{label}]: {want} vs {got}");
        }

        // 4. situ_8_avx2
        let gs = [-8.0f32, -2.5, -0.3, 0.0, 0.4, 1.7, 5.2, 12.0];
        let us = [-5.0f32, 3.1, -0.7, 0.0, 0.9, -2.2, 4.4, -10.0];
        let mut out = [0.0f32; 8];
        for (beta, lbeta) in [(3.0f32, 0.0f32), (3.0f32, 4.0f32)] {
            unsafe {
                let v = situ_8_avx2(_mm256_loadu_ps(gs.as_ptr()), _mm256_loadu_ps(us.as_ptr()), beta, lbeta);
                _mm256_storeu_ps(out.as_mut_ptr(), v);
            }
            for i in 0..8 {
                let want = situ(gs[i], us[i], beta, lbeta);
                let err = (want - out[i]).abs() / want.abs().max(1.0);
                assert!(err < 2e-6, "situ_8[{i}] ({beta},{lbeta}): want {want} got {} err {err}", out[i]);
            }
        }
    }

    #[test]
    #[ignore]
    fn cpu_moe_ablation_bench() {
        let mut seed = 0x1337_beef_cafe_0001u64;
        // Allocate realistic 32-expert buffers (> 32 MiB L3 so we hit real DDR4!)
        let nexp = 32usize;
        let gu_row = (E / QK) * GU_IQ4XS_BLOCK; // 9 * 136 = 1224 B
        let dn_row = (FF / QK8) * DN_IQ4NL_BLOCK; // 36 * 18 = 648 B
        let gu_exp_sz = gu_row * 2 * FF; // 2.69 MiB
        let dn_exp_sz = dn_row * E; // 1.42 MiB
        let mut gu_buf = vec![0u8; nexp * gu_exp_sz];
        let mut dn_buf = vec![0u8; nexp * dn_exp_sz];
        for b in gu_buf.iter_mut().step_by(64) { *b = 0x3C; }
        for b in dn_buf.iter_mut().step_by(64) { *b = 0x3C; }
        let x: Vec<f32> = (0..E).map(|_| rnd(&mut seed)).collect();
        let mut xd = vec![0.0f32; E / QK];
        let mut xq = vec![0i8; E];
        let mut xu = vec![0u8; E];
        let mut xb = vec![0i16; E / 16];
        unsafe {
            quantize_q8k(x.as_ptr(), E / QK, xd.as_mut_ptr(), xq.as_mut_ptr(), xb.as_mut_ptr());
            precompute_abs_i8(xq.as_ptr(), xu.as_mut_ptr(), E);
        }
        let mut ad = vec![0.0f32; FF / QK8];
        let mut aq = vec![0i8; FF];
        let mut au = vec![0u8; FF];
        unsafe {
            quantize_q8_0(x.as_ptr(), FF / QK8, ad.as_mut_ptr(), aq.as_mut_ptr());
            precompute_abs_i8(aq.as_ptr(), au.as_mut_ptr(), FF);
        }

        // 1. Single-thread IQ4_XS 1-row vs 2-row (16 experts = 43 MiB, > L3)
        let nb_gu = E / QK;
        let t0 = std::time::Instant::now();
        let mut sink = 0.0f32;
        for e in 0..16 {
            let base = unsafe { gu_buf.as_ptr().add(e * gu_exp_sz) };
            for r in 0..2 * FF {
                sink += unsafe { row_iq4xs_q8k(base.add(r * gu_row), nb_gu, xd.as_ptr(), xq.as_ptr()) };
            }
        }
        let dt_xs1 = t0.elapsed().as_secs_f64();

        let t0 = std::time::Instant::now();
        for e in 16..32 {
            let base = unsafe { gu_buf.as_ptr().add(e * gu_exp_sz) };
            for r in 0..2 * FF {
                sink += unsafe { row_iq4xs_q8k_preabs(base.add(r * gu_row), nb_gu, xd.as_ptr(), xq.as_ptr(), xu.as_ptr()) };
            }
        }
        let dt_xs2 = t0.elapsed().as_secs_f64();

        // 1b. Single-thread IQ4_XS M=4 (4 tokens sharing 1 weight stream!)
        let xds4 = [xd.as_ptr(); 4];
        let xqs4 = [xq.as_ptr(); 4];
        let xus4 = [xu.as_ptr(); 4];
        let t0 = std::time::Instant::now();
        for e in 0..16 {
            let base = unsafe { gu_buf.as_ptr().add(e * gu_exp_sz) };
            for r in 0..2 * FF {
                let o = unsafe { row_iq4xs_q8k_m::<4>(base.add(r * gu_row), nb_gu, &xds4, &xqs4, &xus4) };
                sink += o[0] + o[1] + o[2] + o[3];
            }
        }
        let dt_xsm4 = t0.elapsed().as_secs_f64();

        // 2. Single-thread IQ4_NL 1-row vs 4-row vs M=4 (16 experts = 22.8 MiB)
        let nb_dn = FF / QK8;
        let t0 = std::time::Instant::now();
        for e in 0..16 {
            let base = unsafe { dn_buf.as_ptr().add(e * dn_exp_sz) };
            for r in 0..E {
                sink += unsafe { row_iq4nl_q8(base.add(r * dn_row), nb_dn, ad.as_ptr(), aq.as_ptr()) };
            }
        }
        let dt_nl1 = t0.elapsed().as_secs_f64();

        let t0 = std::time::Instant::now();
        for e in 16..32 {
            let base = unsafe { dn_buf.as_ptr().add(e * dn_exp_sz) };
            for r in (0..E).step_by(4) {
                let (a, b, c, d) = unsafe {
                    row_iq4nl_q8_4(
                        base.add(r * dn_row), base.add((r + 1) * dn_row),
                        base.add((r + 2) * dn_row), base.add((r + 3) * dn_row),
                        nb_dn, ad.as_ptr(), aq.as_ptr(), au.as_ptr(),
                    )
                };
                sink += a + b + c + d;
            }
        }
        let dt_nl4 = t0.elapsed().as_secs_f64();

        let ads4 = [ad.as_ptr(); 4];
        let aqs4 = [aq.as_ptr(); 4];
        let aus4 = [au.as_ptr(); 4];
        let t0 = std::time::Instant::now();
        for e in 0..16 {
            let base = unsafe { dn_buf.as_ptr().add(e * dn_exp_sz) };
            for r in 0..E {
                let o = unsafe { row_iq4nl_q8_m::<4>(base.add(r * dn_row), nb_dn, &ads4, &aqs4, &aus4) };
                sink += o[0] + o[1] + o[2] + o[3];
            }
        }
        let dt_nlm4 = t0.elapsed().as_secs_f64();

        // 2b. Single-thread Q8_0 1-row vs 4-row (16 MiB)
        let q8_row = (E / QK8) * DN_Q8_BLOCK;
        let q8_rows = 8192usize;
        let q8_buf = vec![0x3Cu8; q8_rows * q8_row];
        let nb_q8 = E / QK8;
        let mut qd = vec![0.0f32; nb_q8];
        let mut qq = vec![0i8; E];
        let mut qu = vec![0u8; E];
        unsafe {
            quantize_q8_0(x.as_ptr(), nb_q8, qd.as_mut_ptr(), qq.as_mut_ptr());
            precompute_abs_i8(qq.as_ptr(), qu.as_mut_ptr(), E);
        }
        let t0 = std::time::Instant::now();
        for r in 0..q8_rows {
            sink += unsafe { row_q8_0_q8(q8_buf.as_ptr().add(r * q8_row), nb_q8, qd.as_ptr(), qq.as_ptr()) };
        }
        let dt_q8_1 = t0.elapsed().as_secs_f64();
        let t0 = std::time::Instant::now();
        for r in (0..q8_rows).step_by(4) {
            let (a, b, c, d) = unsafe {
                row_q8_0_q8_4(
                    q8_buf.as_ptr().add(r * q8_row), q8_buf.as_ptr().add((r + 1) * q8_row),
                    q8_buf.as_ptr().add((r + 2) * q8_row), q8_buf.as_ptr().add((r + 3) * q8_row),
                    nb_q8, qd.as_ptr(), qq.as_ptr(), qu.as_ptr(),
                )
            };
            sink += a + b + c + d;
        }
        let dt_q8_4 = t0.elapsed().as_secs_f64();

        let gu_bytes = (16 * gu_exp_sz) as f64;
        let dn_bytes = (16 * dn_exp_sz) as f64;
        let q8_bytes = (q8_rows * q8_row) as f64;
        eprintln!(
            "1T IQ4_XS: 1-row={:.2} ms ({:.2} GB/s) | preabs={:.2} ms ({:.2} GB/s) | M=4={:.2} ms ({:.2} eff GB/s) | sink={sink:.1}",
            dt_xs1 * 1e3, gu_bytes / dt_xs1 / 1e9,
            dt_xs2 * 1e3, gu_bytes / dt_xs2 / 1e9,
            dt_xsm4 * 1e3, (4.0 * gu_bytes) / dt_xsm4 / 1e9
        );
        eprintln!(
            "1T IQ4_NL: 1-row={:.2} ms ({:.2} GB/s) | 4-row={:.2} ms ({:.2} GB/s) | M=4={:.2} ms ({:.2} eff GB/s)",
            dt_nl1 * 1e3, dn_bytes / dt_nl1 / 1e9,
            dt_nl4 * 1e3, dn_bytes / dt_nl4 / 1e9,
            dt_nlm4 * 1e3, (4.0 * dn_bytes) / dt_nlm4 / 1e9
        );
        eprintln!(
            "1T Q8_0:   1-row={:.2} ms ({:.2} GB/s) | 4-row={:.2} ms ({:.2} GB/s)",
            dt_q8_1 * 1e3, q8_bytes / dt_q8_1 / 1e9,
            dt_q8_4 * 1e3, q8_bytes / dt_q8_4 / 1e9
        );

        // 3. Multi-thread HostMoeWorker scaling across 1,2,4,6,8,10,12 threads (gu + dn + total)
        let w = [0.22f32, 0.18, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05];
        let act_bytes = TOPK * (gu_exp_sz + dn_exp_sz);
        for &nt in &[1usize, 2, 4, 6, 8, 10, 12] {
            let mut worker = HostMoeWorker::new(nt).unwrap();
            let sel0 = [0i32, 1, 2, 3, 4, 5, 6, 7];
            let _ = worker.run_layer(&x, sel0, w, &gu_buf, gu_row, GuTy::Iq4Xs, &dn_buf, dn_row, DnTy::Iq4Nl, 3.0, 0.0);
            let reps = 16usize;
            let t0 = std::time::Instant::now();
            for r in 0..reps {
                let off = ((r * 8) % nexp) as i32;
                let sel = [off, (off+1)%32, (off+2)%32, (off+3)%32, (off+4)%32, (off+5)%32, (off+6)%32, (off+7)%32];
                let _ = worker.run_layer(&x, sel, w, &gu_buf, gu_row, GuTy::Iq4Xs, &dn_buf, dn_row, DnTy::Iq4Nl, 3.0, 0.0);
            }
            let dt = t0.elapsed().as_secs_f64();
            let ms = dt * 1e3 / reps as f64;
            let gbps = (reps * act_bytes) as f64 / dt / 1e9;
            eprintln!("  {nt:2}T HostMoeWorker: {ms:6.3} ms/layer ({gbps:5.2} GB/s) -> 48L = {:5.1} ms ({:5.2} tok/s)", ms * 48.0, 1e3 / (ms * 48.0));
        }

        // 4. Batched expert-grouped HostMoeWorker::run_layer_batch (T=4 tokens, realistic overlap)
        let mut worker6 = HostMoeWorker::new(6).unwrap();
        let xs_owned: Vec<Vec<f32>> = (0..4).map(|_| (0..E).map(|_| rnd(&mut seed)).collect()).collect();
        let xs_refs: Vec<&[f32]> = xs_owned.iter().map(|v| v.as_slice()).collect();
        let ws4 = [w; 4];
        for (label, sels) in [
            ("T=4 full-reuse (8 uniq)", [[0,1,2,3,4,5,6,7], [0,1,2,3,4,5,6,7], [0,1,2,3,4,5,6,7], [0,1,2,3,4,5,6,7]]),
            ("T=4 code-like (12 uniq)", [[0,1,2,3,4,5,6,7], [0,1,2,3,4,5,8,9], [0,1,2,3,4,6,8,10], [0,1,2,3,5,7,9,11]]),
            ("T=4 mixed (18 uniq)",     [[0,1,2,3,4,5,6,7], [0,1,2,8,9,10,11,12], [0,3,4,8,13,14,15,16], [1,5,9,13,14,15,16,17]]),
        ] {
            let mut outs = vec![0.0f32; 4 * E];
            // Exactness check against sequential run_layer!
            let uniq = worker6.run_layer_batch(&xs_refs, &sels, &ws4, &gu_buf, gu_row, GuTy::Iq4Xs, &dn_buf, dn_row, DnTy::Iq4Nl, 3.0, 0.0, &mut outs);
            let mut max_diff = 0.0f32;
            for t in 0..4 {
                let ref_y = worker6.run_layer(xs_refs[t], sels[t], ws4[t], &gu_buf, gu_row, GuTy::Iq4Xs, &dn_buf, dn_row, DnTy::Iq4Nl, 3.0, 0.0);
                for r in 0..E {
                    max_diff = max_diff.max((outs[t * E + r] - ref_y[r]).abs());
                }
            }
            assert!(max_diff < 1e-4, "run_layer_batch {label} max_diff={max_diff}");
            let reps = 8usize;
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                let _ = worker6.run_layer_batch(&xs_refs, &sels, &ws4, &gu_buf, gu_row, GuTy::Iq4Xs, &dn_buf, dn_row, DnTy::Iq4Nl, 3.0, 0.0, &mut outs);
            }
            let dt = t0.elapsed().as_secs_f64();
            let ms_per_tok_layer = dt * 1e3 / (reps * 4) as f64;
            let est_tps = 1e3 / (ms_per_tok_layer * 48.0);
            eprintln!("  6T batch {label} (uniq={uniq:2}): {ms_per_tok_layer:5.3} ms/tok/layer -> 48L = {:5.1} ms ({est_tps:5.2} tok/s!! max_diff={max_diff:.1e})", ms_per_tok_layer * 48.0);
        }

        // 5. Raw 6T & 12T DDR4 sequential read ceiling (64-byte strided AVX2 sum over gu_buf = 86 MiB)
        for &nt in &[1usize, 6, 12] {
            let t0 = std::time::Instant::now();
            let reps = 8usize;
            let chunk = gu_buf.len() / nt;
            let ptr = gu_buf.as_ptr() as usize;
            std::thread::scope(|s| {
                for tid in 0..nt {
                    s.spawn(move || {
                        let base = (ptr + tid * chunk) as *const u8;
                        let mut acc = 0u64;
                        for _ in 0..reps {
                            let mut i = 0usize;
                            while i + 64 <= chunk {
                                acc = acc.wrapping_add(unsafe { *(base.add(i) as *const u64) });
                                i += 64;
                            }
                        }
                        std::hint::black_box(acc);
                    });
                }
            });
            let dt = t0.elapsed().as_secs_f64();
            let gbps = (reps * gu_buf.len()) as f64 / dt / 1e9;
            eprintln!("  raw {nt:2}T DDR4 read ceiling: {gbps:5.2} GB/s");
        }
    }
}
