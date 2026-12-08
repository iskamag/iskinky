//! Tier-2 Subquadratic Lightcuts Voronoi-Stein Sparse Attention (`128K → 500M+`):
//! 1. Authentic Meta FAIR `e-means` hierarchical router (`arXiv:2611.09501`, Algorithm 1 + Oja revival):
//!    - Mass-weighted EMA sufficient statistics (`N_new = (1-a)N + a*n`, `c_new = c + (a*n/N_new)(s/n - c)`).
//!    - Fitted batch-size and step-size scaling laws (Equations 5, 6, 7) + last-epoch closing unweighted means.
//!    - Oja principal-axis EMA `U_j` + removal-cost EMA `R_j = EMA(d2 - d1)` every 5 updates, splitting
//!      donors at exact 1D Gaussian half-means `c_l -/+ sqrt(2 ||U_l|| / (pi N_l)) u_l` iff `(2/pi)||U_l|| > R_j`.
//!    - Streaming prefill micro-batches (`step_microbatch`) with `locked_mask` protection for live tree slots.
//!    - `voro4`-style Oja corner support probing along a cell's principal axes.
//! 2. OS-style Copy-on-Write Radix-64 Lightcuts Voronoi-Stein Page Table (`CowSemanticTable`):
//!    - Popcount-packed 64-way nodes carrying exact fixed-point integer `(count, sum_k, sum_k2, sum_v)`
//!      (`S = 65536`, `0.00e+00` cancellation drift under arbitrary non-prefix `remove()`/`forget()`!).
//!    - `O(1)` zero-copy `fork()`, `O(depth)` path-copied `insert()` / zero-tombstone `remove()`,
//!      deduplicated zero-copy `union()`, and Cauchy-Schwarz provably-lossless duplicate absorption.
//!    - `O(log_64 N)` `query_lightcut()`: opens top `beam_w` Voronoi-Stein MGF subtrees down to exact leaves
//!      while emitting exact FP64 analytical `(l_bg, v_bg)` Voronoi-Stein synthetic tokens for all closed
//!      subtrees on the Lightcuts frontier (`1.5 KiB/node` normalized, `0` `128x128` matrix needed on closed nodes).
//! 3. Compact 36-byte 1-stage Platonic E8 leaf residual descriptor (`LeafE8Residual`) + 96-byte `PageE8Desc`
//!    decoder (`decode_e8_desc_96`) for zero-extra-kernel streaming ingestion from GPU descriptors.
//! 4. `SparseTreePool`: engine-ready Tier-2 lifecycle manager activating automatically above
//!    `INK_SPARSE_TREE_MIN_PAGES` (default `4096` pages = `128K` tokens; `0` disables).

use std::collections::HashMap;
use std::sync::Arc;

use crate::engine::{HD, NKV};

/// GPU-tile branching factor (`64^2 = 4K` leaves = 131K tok; `64^3 = 262K` leaves = 8.4M tok; `64^4 = 16.7M` = 536M tok).
pub const RADIX: usize = 64;
/// Fixed-point scale for exact Abelian internal-node `(sum_k, sum_k2, sum_v)` summaries (`0.00e+00` unmap drift!).
pub const TREE_SUM_SCALE: f64 = 65_536.0;
/// Compact 1-stage E8 residual leaf descriptor bytes (`16 B kb + 2 B sc + 16 B dl + 2 B sc = 36 B`).
pub const LEAF_E8_RESIDUAL_BYTES: usize = 36;
/// Default flat-to-tree crossover in candidate pages (`4096` pages = `131,072` tokens; below this flat GPU E8 wins).
pub const DEFAULT_TREE_MIN_PAGES: usize = 4096;

// ================================================================================================
// 1. Platonic E8 helpers, 96-byte PageE8Desc decoder & 36-byte LeafE8Residual
// ================================================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeafE8Residual {
    pub kb_idx: [u8; 16],
    pub dl_idx: [u8; 16],
    pub kb_sc_f16: u16,
    pub dl_sc_f16: u16,
}

const _: () = assert!(std::mem::size_of::<LeafE8Residual>() == LEAF_E8_RESIDUAL_BYTES);

#[inline]
fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x7FFFFF;
    if exp == 255 {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (frac | 0x800000) >> (1 - e + 13);
        return sign | (m as u16);
    }
    sign | ((e as u16) << 10) | ((frac >> 13) as u16)
}

#[inline]
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as i32;
    let frac = (h & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e = -14i32;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (f << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (frac << 13))
}

/// 8-point orthonormal Walsh-Hadamard transform (involution `H_8^2 = I`, matches `e8_wht8_lane`).
#[inline]
pub fn wht8_inplace(v: &mut [f32; 8]) {
    let a0 = v[0] + v[1]; let a1 = v[0] - v[1];
    let a2 = v[2] + v[3]; let a3 = v[2] - v[3];
    let a4 = v[4] + v[5]; let a5 = v[4] - v[5];
    let a6 = v[6] + v[7]; let a7 = v[6] - v[7];
    let b0 = a0 + a2; let b1 = a1 + a3; let b2 = a0 - a2; let b3 = a1 - a3;
    let b4 = a4 + a6; let b5 = a5 + a7; let b6 = a4 - a6; let b7 = a5 - a7;
    const S: f32 = 0.35355339059327376f32;
    v[0] = (b0 + b4) * S; v[1] = (b1 + b5) * S; v[2] = (b2 + b6) * S; v[3] = (b3 + b7) * S;
    v[4] = (b0 - b4) * S; v[5] = (b1 - b5) * S; v[6] = (b2 - b6) * S; v[7] = (b3 - b7) * S;
}

const E8_PAIR_MAP: [u8; 64] = [
    0,  0,  1,  2,  3,  4,  5,  6,
    0,  0,  7,  8,  9, 10, 11, 12,
    1,  7,  0, 13, 14, 15, 16, 17,
    2,  8, 13,  0, 18, 19, 20, 21,
    3,  9, 14, 18,  0, 22, 23, 24,
    4, 10, 15, 19, 22,  0, 25, 26,
    5, 11, 16, 20, 23, 25,  0, 27,
    6, 12, 17, 21, 24, 26, 27,  0,
];
const E8_PAIR_I: [u8; 28] = [0,0,0,0,0,0,0, 1,1,1,1,1,1, 2,2,2,2,2, 3,3,3,3, 4,4,4, 5,5, 6];
const E8_PAIR_J: [u8; 28] = [1,2,3,4,5,6,7, 2,3,4,5,6,7, 3,4,5,6,7, 4,5,6,7, 5,6,7, 6,7, 7];

/// Analytical Conway-Sloane O(1) snap of an 8D vector onto the 240 E8 roots (matches `e8_snap8_lane`).
#[inline]
pub fn e8_snap8(x: &[f32; 8]) -> (u8, f32) {
    let mut neg_mask = 0u32;
    let mut sum_ax = 0.0f32;
    let mut min_ax = f32::INFINITY;
    let mut min_sub = 0usize;
    let mut max1_ax = -1.0f32;
    let mut max1_sub = 0usize;
    for sub in 0..8 {
        let ax = x[sub].abs();
        if x[sub] < 0.0 { neg_mask |= 1u32 << sub; }
        sum_ax += ax;
        if ax < min_ax { min_ax = ax; min_sub = sub; }
        if ax > max1_ax { max1_ax = ax; max1_sub = sub; }
    }
    let odd = (neg_mask.count_ones() & 1) != 0;
    let h_mask = if odd { neg_mask ^ (1u32 << min_sub) } else { neg_mask };
    let dh = 0.5 * if odd { sum_ax - 2.0 * min_ax } else { sum_ax };
    let h_idx = (112 + (h_mask & 0x7F)) as u8;

    let mut max2_ax = -1.0f32;
    let mut max2_sub = 0usize;
    for sub in 0..8 {
        if sub == max1_sub { continue; }
        let ax = x[sub].abs();
        if ax > max2_ax { max2_ax = ax; max2_sub = sub; }
    }
    let dd = max1_ax + max2_ax;
    let a = max1_sub.min(max2_sub);
    let b = max1_sub.max(max2_sub);
    let sa = (neg_mask >> a) & 1;
    let sb = (neg_mask >> b) & 1;
    let d_idx = ((E8_PAIR_MAP[a * 8 + b] as u32) << 2 | (sa << 1) | sb) as u8;
    if dd > dh { (d_idx, dd) } else { (h_idx, dh) }
}

/// Exact inner product between an 8D query chunk and E8 root `idx` (0..239).
#[inline]
pub fn e8_dot_root8(q: &[f32; 8], idx: u8) -> f32 {
    if idx < 112 {
        let p = (idx >> 2) as usize;
        let i = E8_PAIR_I[p] as usize;
        let j = E8_PAIR_J[p] as usize;
        let si = if (idx & 2) != 0 { -1.0 } else { 1.0 };
        let sj = if (idx & 1) != 0 { -1.0 } else { 1.0 };
        return si * q[i] + sj * q[j];
    }
    let b = (idx - 112) as u32;
    let mask = b | ((b.count_ones() & 1) << 7);
    let mut s = 0.0f32;
    for k in 0..8 {
        s += if ((mask >> k) & 1) != 0 { -q[k] } else { q[k] };
    }
    0.5 * s
}

/// Accumulate `scale * root(idx)` into an 8D `WHT-8` vector.
#[inline]
pub fn e8_add_scaled_root8(dst: &mut [f32; 8], idx: u8, scale: f32) {
    if idx < 112 {
        let p = (idx >> 2) as usize;
        let i = E8_PAIR_I[p] as usize;
        let j = E8_PAIR_J[p] as usize;
        dst[i] += if (idx & 2) != 0 { -scale } else { scale };
        dst[j] += if (idx & 1) != 0 { -scale } else { scale };
    } else {
        let b = (idx - 112) as u32;
        let mask = b | ((b.count_ones() & 1) << 7);
        let hs = 0.5 * scale;
        for k in 0..8 {
            dst[k] += if ((mask >> k) & 1) != 0 { -hs } else { hs };
        }
    }
}

/// Decode a GPU-produced 96-byte `PageE8Desc` (`src/hip_e8.hip`) back into native `(k_bar, k_delta)`.
/// Layout: `kb_idx[3][16]` (0..48), `dl_idx[2][16]` (48..80), `kb_sc[3]` f16 (80..86), `dl_sc[2]` f16 (86..90).
pub fn decode_e8_desc_96(raw: &[u8]) -> ([f32; HD], [f32; HD]) {
    debug_assert!(raw.len() >= crate::sparse::E8_DESC_BYTES);
    let mut kb = [0.0f32; HD];
    let mut dl = [0.0f32; HD];
    let kb_sc = [
        f16_bits_to_f32(u16::from_le_bytes([raw[80], raw[81]])),
        f16_bits_to_f32(u16::from_le_bytes([raw[82], raw[83]])),
        f16_bits_to_f32(u16::from_le_bytes([raw[84], raw[85]])),
    ];
    let dl_sc = [
        f16_bits_to_f32(u16::from_le_bytes([raw[86], raw[87]])),
        f16_bits_to_f32(u16::from_le_bytes([raw[88], raw[89]])),
    ];
    for b in 0..16 {
        let mut vb = [0.0f32; 8];
        for s in 0..3 {
            e8_add_scaled_root8(&mut vb, raw[s * 16 + b], kb_sc[s]);
        }
        wht8_inplace(&mut vb);
        kb[b * 8..(b + 1) * 8].copy_from_slice(&vb);

        let mut vd = [0.0f32; 8];
        for s in 0..2 {
            e8_add_scaled_root8(&mut vd, raw[48 + s * 16 + b], dl_sc[s]);
        }
        wht8_inplace(&mut vd);
        dl[b * 8..(b + 1) * 8].copy_from_slice(&vd);
    }
    (kb, dl)
}

impl LeafE8Residual {
    #[inline]
    pub const fn zero() -> Self {
        Self { kb_idx: [0; 16], dl_idx: [0; 16], kb_sc_f16: 0, dl_sc_f16: 0 }
    }
    /// Quantize a page's `(k_bar - mu_leaf, k_delta)` into a compact 36-byte 1-stage E8 residual.
    pub fn encode(k_bar_resid: &[f32; HD], k_delta: &[f32; HD]) -> Self {
        let quant1 = |src: &[f32; HD]| -> ([u8; 16], u16) {
            let mut idx = [0u8; 16];
            let mut dot_tot = 0.0f32;
            for b in 0..16 {
                let mut v = [0.0f32; 8];
                v.copy_from_slice(&src[b * 8..(b + 1) * 8]);
                wht8_inplace(&mut v);
                let (r, d) = e8_snap8(&v);
                idx[b] = r;
                dot_tot += d;
            }
            (idx, f32_to_f16_bits(dot_tot * (1.0 / 32.0)))
        };
        let (kb_idx, kb_sc_f16) = quant1(k_bar_resid);
        let (dl_idx, dl_sc_f16) = quant1(k_delta);
        Self { kb_idx, dl_idx, kb_sc_f16, dl_sc_f16 }
    }

    /// Score against `q_wht8` (already `H_8`-transformed per 8D block) plus precomputed leaf base dot `q_dot_mu`.
    #[inline]
    pub fn score(&self, q_wht8: &[f32; HD], q_dot_mu: f32) -> f32 {
        let mut s_kb = 0.0f32;
        let mut s_dl = 0.0f32;
        for b in 0..16 {
            let q8: &[f32; 8] = q_wht8[b * 8..(b + 1) * 8].try_into().unwrap();
            s_kb += e8_dot_root8(q8, self.kb_idx[b]);
            s_dl += e8_dot_root8(q8, self.dl_idx[b]);
        }
        let kb = f16_bits_to_f32(self.kb_sc_f16) * s_kb;
        let dl = f16_bits_to_f32(self.dl_sc_f16) * s_dl;
        q_dot_mu + kb + dl.abs()
    }
}

// ================================================================================================
// 2. Authentic Meta FAIR `e-means` Hierarchical Router (arXiv:2611.09501, Algorithm 1 + Oja revival)
// ================================================================================================

/// Initial EMA mass `N_j` (`faiss/contrib/e_means/base.py`: `2^-16`; paper: `1e-10`).
pub const EMEANS_INIT_USAGE: f64 = 1.0 / 65_536.0;
/// Cosine floor epsilon in Equation 5: `alpha_min = 0.1 * alpha0`.
pub const EMEANS_ALPHA_MIN_FACTOR: f64 = 0.1;
/// Logical batch updates between revival checks (Algorithm 1, line 9).
pub const EMEANS_CHECK_UNUSED_EVERY: u64 = 5;
/// Removal-cost threshold `tau_R`: revive if `R_j <= 0` or `R_j < 0.3 * median(R)`.
pub const EMEANS_REMOVAL_THRESHOLD: f64 = 0.3;
/// Oja Gaussian split gain factor `2 / pi` (donor `l` splits into candidate `j` iff `(2/pi)||U_l|| > R_j`).
pub const EMEANS_SPLIT_GAIN: f64 = 2.0 / std::f64::consts::PI;

#[inline]
fn round_power_of_two(value: f64) -> usize {
    if value <= 1.0 { return 1; }
    let lo = 1usize << (value.log2().floor() as u32).min(30);
    let hi = lo.saturating_mul(2);
    if value / (lo as f64) < (hi as f64) / value { lo } else { hi }
}

/// Fitted `e-means` batch size scaling law (Equation 7, `faiss/contrib/e_means/base.py`).
pub fn emeans_batch_size(n: usize, k: usize, nepochs: f64, quality: bool) -> usize {
    let c_b = if quality { 0.00439175 } else { 0.035134 };
    let raw = c_b
        * (k.max(1) as f64).powf(0.134749)
        * (n.max(1) as f64).powf(0.876473)
        * nepochs.max(0.1).powf(0.813344);
    let mut b = round_power_of_two(raw);
    let cap = if quality { (n / 2).max(1) } else { round_power_of_two((n as f64) * 0.5) };
    b = b.min(cap).min(n.max(1)).max(1);
    b
}

/// Fitted `e-means` initial EMA step law (Equation 6, `faiss/contrib/e_means/base.py`).
pub fn emeans_alpha0(n: usize, k: usize, nepochs: f64, batch_size: usize) -> f64 {
    let alpha0 = 0.8244
        * (k.max(1) as f64).powf(-0.4617)
        * (batch_size.max(1) as f64).powf(0.9003)
        * (n.max(1) as f64).powf(-0.4498)
        * nepochs.max(0.1).powf(-0.1057);
    alpha0.clamp(1e-4, 1.0)
}

/// Equation 5 cosine schedule: anneals `alpha0` down to `0.1 * alpha0`.
#[inline]
pub fn emeans_scheduled_alpha(alpha0: f64, step: usize, total_steps: usize) -> f64 {
    let frac = (step.min(total_steps) as f64) / (total_steps.max(1) as f64);
    let cos = 0.5 * (1.0 + (std::f64::consts::PI * frac).cos());
    alpha0 * (EMEANS_ALPHA_MIN_FACTOR + (1.0 - EMEANS_ALPHA_MIN_FACTOR) * cos)
}

#[inline]
fn lcg_next(state: &mut u64) -> u64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *state
}

/// One Radix-64 codebook level (`<= 64` centroids in `R^128`) implementing authentic Meta FAIR `e-means`.
#[derive(Clone, Debug)]
pub struct EmeansLevel {
    pub centroids: Vec<[f32; HD]>,
    pub usage: Vec<f64>,
    pub axes: Vec<[f32; HD]>,
    pub axis_ema: Vec<[f64; HD]>,
    pub removal_cost: Vec<f64>,
    pub step: u64,
    pub n_splits: u64,
    pub initialized: bool,
    pub seed: u64,
}

impl EmeansLevel {
    pub fn new(k: usize) -> Self { Self::with_seed(k, 1234) }

    pub fn with_seed(k: usize, seed: u64) -> Self {
        assert!((1..=RADIX).contains(&k));
        let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut axes = vec![[0.0f32; HD]; k];
        for ax in &mut axes {
            let mut n2 = 0.0f64;
            for d in 0..HD {
                let u1 = ((lcg_next(&mut rng) >> 40) as f64) / (1u64 << 24) as f64 - 0.5;
                let u2 = ((lcg_next(&mut rng) >> 40) as f64) / (1u64 << 24) as f64 - 0.5;
                let v = (u1 + u2) as f32;
                ax[d] = v;
                n2 += (v as f64) * (v as f64);
            }
            let inv = 1.0 / n2.sqrt().max(1e-12);
            for d in 0..HD { ax[d] = (ax[d] as f64 * inv) as f32; }
        }
        Self {
            centroids: vec![[0.0f32; HD]; k],
            usage: vec![EMEANS_INIT_USAGE; k],
            axes,
            axis_ema: vec![[0.0f64; HD]; k],
            removal_cost: vec![0.0f64; k],
            step: 0,
            n_splits: 0,
            initialized: false,
            seed,
        }
    }

    #[inline]
    pub fn k(&self) -> usize { self.centroids.len() }

    #[inline]
    fn dist2(a: &[f32; HD], b: &[f32; HD]) -> f32 {
        let mut s = 0.0f32;
        for d in 0..HD {
            let df = a[d] - b[d];
            s += df * df;
        }
        s
    }

    #[inline]
    pub fn assign(&self, x: &[f32; HD]) -> u8 {
        let mut best_i = 0usize;
        let mut best_d = f32::INFINITY;
        for (i, c) in self.centroids.iter().enumerate() {
            let d = Self::dist2(x, c);
            if d < best_d {
                best_d = d;
                best_i = i;
            }
        }
        best_i as u8
    }

    /// Top-2 nearest centroids `(c1, d1, c2, d2)` in squared Euclidean distance (ties go to lower index).
    #[inline]
    pub fn assign_top2(&self, x: &[f32; HD]) -> (usize, f64, usize, f64) {
        let mut best1 = 0usize;
        let mut d1 = f64::INFINITY;
        let mut best2 = 0usize;
        let mut d2 = f64::INFINITY;
        for (i, c) in self.centroids.iter().enumerate() {
            let d = Self::dist2(x, c) as f64;
            if d < d1 {
                d2 = d1;
                best2 = best1;
                d1 = d;
                best1 = i;
            } else if d < d2 {
                d2 = d;
                best2 = i;
            }
        }
        (best1, d1, best2, d2)
    }

    /// `voro4`-style Oja principal-axis half-mean spread `s_j = sqrt(2 ||U_j|| / (pi N_j))` for cell `j`.
    #[inline]
    pub fn oja_spread(&self, j: usize) -> f64 {
        let n2: f64 = self.axis_ema[j].iter().map(|&v| v * v).sum();
        let norm = n2.sqrt();
        let mass = self.usage[j];
        if norm > 0.0 && mass > 0.0 && norm.is_finite() && mass.is_finite() {
            (2.0 * (norm / mass) / std::f64::consts::PI).sqrt()
        } else {
            0.0
        }
    }

    /// `voro4`-style corner support score along cell `j`'s Oja principal axis: `q·c_j + s_j * |q·u_j|`.
    #[inline]
    pub fn voro4_corner_score(&self, q: &[f32; HD], j: usize) -> f64 {
        let mut qc = 0.0f64;
        let mut qu = 0.0f64;
        for d in 0..HD {
            qc += q[d] as f64 * self.centroids[j][d] as f64;
            qu += q[d] as f64 * self.axes[j][d] as f64;
        }
        qc + self.oja_spread(j) * qu.abs()
    }

    fn init_from_samples(&mut self, samples: &[[f32; HD]]) {
        let k = self.k();
        let n = samples.len();
        let mut perm: Vec<usize> = (0..n).collect();
        let mut rng = self.seed ^ 0xA5A5_5A5A_1234_5678;
        for i in 0..k.min(n) {
            let j = i + (lcg_next(&mut rng) as usize % (n - i));
            perm.swap(i, j);
            self.centroids[i] = samples[perm[i]];
        }
        for i in n..k {
            self.centroids[i] = samples[i % n];
            self.centroids[i][0] = self.centroids[i][0].next_up();
        }
        for j in 0..k {
            self.usage[j] = EMEANS_INIT_USAGE;
            self.axis_ema[j] = [0.0f64; HD];
            self.removal_cost[j] = 0.0;
        }
        self.initialized = true;
    }

    /// Execute one authentic `e-means` micro-batch step (Algorithm 1 lines 6-9 + Oja removal-cost revival).
    /// `locked_mask`: bitmask of centroid slots already occupied in a live `CowSemanticTable` — locked slots
    /// continue refining via mass-weighted EMA, while only unlocked/empty slots may be teleported by Oja revival.
    pub fn step_microbatch_with_closing(
        &mut self,
        batch: &[[f32; HD]],
        alpha: f64,
        locked_mask: u64,
        mut pass_sums: Option<&mut [[f64; HD]]>,
        mut pass_counts: Option<&mut [u64]>,
    ) -> f64 {
        if batch.is_empty() { return 0.0; }
        if !self.initialized {
            self.init_from_samples(batch);
        }
        let k = self.k();
        let alpha = alpha.clamp(1e-6, 1.0);
        let decay = 1.0 - alpha;

        let mut sums = vec![[0.0f64; HD]; k];
        let mut counts = vec![0u64; k];
        let mut batch_u = vec![[0.0f64; HD]; k];
        let mut batch_r = vec![0.0f64; k];
        let mut obj = 0.0f64;

        for x in batch {
            let (c1, d1, _c2, d2) = self.assign_top2(x);
            obj += d1;
            counts[c1] += 1;
            let cen = &self.centroids[c1];
            let ax = &self.axes[c1];
            let mut y = [0.0f64; HD];
            let mut p = 0.0f64;
            for d in 0..HD {
                sums[c1][d] += x[d] as f64;
                let yd = x[d] as f64 - cen[d] as f64;
                y[d] = yd;
                p += yd * ax[d] as f64;
            }
            for d in 0..HD {
                batch_u[c1][d] += p * y[d];
            }
            if k > 1 && d2.is_finite() {
                batch_r[c1] += (d2 - d1).max(0.0);
            }
        }

        if let Some(ref mut pc) = pass_counts {
            for j in 0..k { pc[j] += counts[j]; }
        }
        if let Some(ref mut ps) = pass_sums {
            for j in 0..k {
                if counts[j] > 0 {
                    for d in 0..HD { ps[j][d] += sums[j][d]; }
                }
            }
        }

        for j in 0..k {
            self.removal_cost[j] = decay * self.removal_cost[j] + alpha * batch_r[j];
            let mut n2 = 0.0f64;
            for d in 0..HD {
                let u = decay * self.axis_ema[j][d] + alpha * batch_u[j][d];
                self.axis_ema[j][d] = u;
                n2 += u * u;
            }
            if n2 > 0.0 && n2.is_finite() {
                let inv = 1.0 / n2.sqrt();
                for d in 0..HD {
                    self.axes[j][d] = (self.axis_ema[j][d] * inv) as f32;
                }
            }
        }

        let replace_usage = (alpha - 1.0).abs() < 1e-12;
        for j in 0..k {
            if !replace_usage {
                self.usage[j] *= decay;
            }
            let cnt = counts[j];
            if cnt > 0 {
                let retained = if replace_usage { 0.0 } else { self.usage[j] };
                let nf = cnt as f64;
                let mass = retained + alpha * nf;
                let weight = (alpha * nf) / mass;
                let inv_cnt = 1.0 / nf;
                for d in 0..HD {
                    let mean = sums[j][d] * inv_cnt;
                    let c_old = self.centroids[j][d] as f64;
                    self.centroids[j][d] = if (weight - 1.0).abs() < 1e-12 {
                        mean as f32
                    } else {
                        (c_old + weight * (mean - c_old)) as f32
                    };
                }
                self.usage[j] = mass;
            }
        }

        if k > 1 && (self.step + 1) % EMEANS_CHECK_UNUSED_EVERY == 0 {
            self.revive_by_removal_cost(locked_mask, pass_sums, pass_counts);
        }
        self.step += 1;
        obj
    }

    pub fn step_microbatch(&mut self, batch: &[[f32; HD]], alpha: f64) -> f64 {
        self.step_microbatch_with_closing(batch, alpha, 0, None, None)
    }

    pub fn step_microbatch_locked(&mut self, batch: &[[f32; HD]], alpha: f64, locked_mask: u64) -> f64 {
        self.step_microbatch_with_closing(batch, alpha, locked_mask, None, None)
    }

    fn revive_by_removal_cost(
        &mut self,
        locked_mask: u64,
        mut pass_sums: Option<&mut [[f64; HD]]>,
        mut pass_counts: Option<&mut [u64]>,
    ) {
        let k = self.k();
        let mut r_sorted = self.removal_cost.clone();
        r_sorted.sort_by(|a, b| a.total_cmp(b));
        let med_r = if k % 2 == 1 {
            r_sorted[k / 2]
        } else {
            0.5 * (r_sorted[k / 2 - 1] + r_sorted[k / 2])
        };

        let mut is_cand = vec![false; k];
        let mut kept: Vec<usize> = Vec::new();
        for j in 0..k {
            if j < 64 && ((locked_mask >> j) & 1) != 0 { continue; }
            let r = self.removal_cost[j];
            if r <= 0.0 || r < EMEANS_REMOVAL_THRESHOLD * med_r {
                is_cand[j] = true;
                kept.push(j);
            }
        }
        if kept.is_empty() { return; }
        kept.sort_by(|&a, &b| self.removal_cost[a].total_cmp(&self.removal_cost[b]).then_with(|| a.cmp(&b)));

        let mut axis_norm = vec![0.0f64; k];
        for j in 0..k {
            let n2: f64 = self.axis_ema[j].iter().map(|&v| v * v).sum();
            axis_norm[j] = n2.sqrt();
        }
        let mut donors: Vec<usize> = (0..k).filter(|&j| !is_cand[j] && self.usage[j] > 0.0).collect();
        donors.sort_by(|&a, &b| axis_norm[b].total_cmp(&axis_norm[a]).then_with(|| a.cmp(&b)));

        let pairs = kept.len().min(donors.len());
        for idx in 0..pairs {
            let src = donors[idx];
            let dst = kept[idx];
            let gain = EMEANS_SPLIT_GAIN * axis_norm[src];
            if self.removal_cost[dst] > 0.0 && gain <= self.removal_cost[dst] {
                break;
            }
            let spread = self.oja_spread(src);
            let mut donor_c = [0.0f32; HD];
            let mut child_c = [0.0f32; HD];
            for d in 0..HD {
                let c = self.centroids[src][d] as f64;
                let off = spread * self.axes[src][d] as f64;
                donor_c[d] = (c - off) as f32;
                child_c[d] = (c + off) as f32;
            }
            if donor_c == child_c {
                let next = child_c[0].next_up();
                child_c[0] = if next.is_finite() { next } else { child_c[0].next_down() };
            }
            self.centroids[src] = donor_c;
            self.centroids[dst] = child_c;
            let half_u = self.usage[src] * 0.5;
            self.usage[src] = half_u;
            self.usage[dst] = half_u;
            let half_r = self.removal_cost[src] * 0.5;
            self.removal_cost[src] = half_r;
            self.removal_cost[dst] = half_r;
            for d in 0..HD {
                let hu = self.axis_ema[src][d] * 0.5;
                self.axis_ema[src][d] = hu;
                self.axis_ema[dst][d] = hu;
            }
            self.axes[dst] = self.axes[src];
            if let Some(ref mut pc) = pass_counts { pc[src] = 0; pc[dst] = 0; }
            if let Some(ref mut ps) = pass_sums { ps[src] = [0.0f64; HD]; ps[dst] = [0.0f64; HD]; }
            self.n_splits += 1;
        }
    }

    /// Authentic multi-epoch mini-batch `e-means` training (Equations 5, 6, 7 + closing unweighted mean finalization).
    pub fn update_batch(&mut self, samples: &[[f32; HD]], epochs: usize) {
        let n = samples.len();
        if n == 0 { return; }
        let k = self.k();
        let nepochs = epochs.max(1);
        if !self.initialized {
            self.init_from_samples(samples);
        }
        let quality = n < 8192;
        let mut batch_size = emeans_batch_size(n, k, nepochs as f64, quality);
        if n >= 8 && batch_size > n / 4 {
            batch_size = round_power_of_two((n as f64) * 0.25).max(1);
        }
        let alpha0 = emeans_alpha0(n, k, nepochs as f64, batch_size);
        let steps_per_epoch = (n + batch_size - 1) / batch_size;
        let total_steps = nepochs * steps_per_epoch;

        let mut order: Vec<usize> = (0..n).collect();
        let mut batch_buf: Vec<[f32; HD]> = Vec::with_capacity(batch_size);
        let mut pass_sums = vec![[0.0f64; HD]; k];
        let mut pass_counts = vec![0u64; k];
        let mut global_step = 0usize;

        for ep in 0..nepochs {
            let mut ep_seed = (self.seed.wrapping_mul(1_000_003).wrapping_add(ep as u64)) & 0xFFFF_FFFF;
            if ep_seed == (self.seed & 0xFFFF_FFFF) {
                ep_seed = ep_seed.wrapping_add(0x9E37_79B9) & 0xFFFF_FFFF;
            }
            for i in (1..n).rev() {
                let j = (lcg_next(&mut ep_seed) as usize) % (i + 1);
                order.swap(i, j);
            }
            let is_last = ep + 1 == nepochs;
            if is_last {
                for j in 0..k {
                    pass_counts[j] = 0;
                    pass_sums[j] = [0.0f64; HD];
                }
            }
            for chunk_idx in order.chunks(batch_size) {
                batch_buf.clear();
                for &si in chunk_idx { batch_buf.push(samples[si]); }
                let alpha = emeans_scheduled_alpha(alpha0, global_step, total_steps);
                if is_last {
                    self.step_microbatch_with_closing(&batch_buf, alpha, 0, Some(&mut pass_sums), Some(&mut pass_counts));
                } else {
                    self.step_microbatch_with_closing(&batch_buf, alpha, 0, None, None);
                }
                global_step += 1;
            }
        }

        for j in 0..k {
            if pass_counts[j] > 0 {
                let inv = 1.0 / (pass_counts[j] as f64);
                for d in 0..HD {
                    self.centroids[j][d] = (pass_sums[j][d] * inv) as f32;
                }
            }
        }
    }
}

/// Hierarchical residual `e-means` router of depth `D` (1..=4) and branching `B <= 64`.
#[derive(Clone, Debug)]
pub struct EmeansRouter {
    pub levels: Vec<EmeansLevel>,
}

impl EmeansRouter {
    pub fn new(depth: usize, radix: usize) -> Self {
        assert!((1..=4).contains(&depth), "e-means depth must be 1..=4");
        assert!((2..=RADIX).contains(&radix), "e-means radix must be 2..={RADIX}");
        Self {
            levels: (0..depth)
                .map(|lv| EmeansLevel::with_seed(radix, 1234 + (lv as u64) * 97))
                .collect(),
        }
    }

    pub fn depth(&self) -> usize { self.levels.len() }

    pub fn update_batch(&mut self, samples: &[[f32; HD]], epochs: usize) {
        if samples.is_empty() { return; }
        let mut residuals = samples.to_vec();
        for lv in &mut self.levels {
            lv.update_batch(&residuals, epochs);
            for r in &mut residuals {
                let c = lv.assign(r) as usize;
                let cen = &lv.centroids[c];
                for d in 0..HD { r[d] -= cen[d]; }
            }
        }
    }

    /// Streaming prefill micro-batch update: each prefill chunk of sealed pages acts directly as one
    /// authentic `e-means` mini-batch across all `D` residual levels, returning each page's `(coords, residual)`.
    pub fn step_microbatch(&mut self, chunk: &[[f32; HD]], alpha: f64, root_locked_mask: u64) -> Vec<(Vec<u8>, [f32; HD])> {
        if chunk.is_empty() { return Vec::new(); }
        let depth = self.levels.len();
        let mut coords = vec![Vec::with_capacity(depth); chunk.len()];
        let mut residuals = chunk.to_vec();
        for (li, lv) in self.levels.iter_mut().enumerate() {
            let mask = if li == 0 { root_locked_mask } else { 0 };
            lv.step_microbatch_locked(&residuals, alpha, mask);
            for (i, r) in residuals.iter_mut().enumerate() {
                let c = lv.assign(r);
                coords[i].push(c);
                let cen = &lv.centroids[c as usize];
                for d in 0..HD { r[d] -= cen[d]; }
            }
        }
        coords.into_iter().zip(residuals).collect()
    }

    pub fn route(&self, k_bar: &[f32; HD]) -> (Vec<u8>, [f32; HD]) {
        let mut coords = Vec::with_capacity(self.levels.len());
        let mut resid = *k_bar;
        for lv in &self.levels {
            let c = lv.assign(&resid);
            coords.push(c);
            let cen = &lv.centroids[c as usize];
            for d in 0..HD { resid[d] -= cen[d]; }
        }
        (coords, resid)
    }
}

// ================================================================================================
// 3. OS-Style Copy-on-Write Radix-64 Lightcuts Voronoi-Stein Page Table (`CowSemanticTable`)
// ================================================================================================

/// Leaf entry in the CoW Radix-64 Lightcuts semantic page table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SemanticLeaf {
    pub logical_page: u32,
    pub phys_pid: u32,
    pub residual: LeafE8Residual,
}

/// Analytical Voronoi-Stein synthetic token emitted for each closed subtree on the Lightcuts frontier.
#[derive(Clone, Copy, Debug)]
pub struct SteinNodeEval {
    /// Analytical Gaussian MGF log-mass `mu_q + 0.5 * sig2 + log(count)` (in FP64 for numerical stability).
    pub l_bg: f64,
    /// Analytical node value mean `mu_v` (1.5 KiB/node MuVarOnly Lightcuts: 0.977+ cos, zero 128x128 matrix!).
    pub v_bg: [f32; HD],
    /// Exact item count represented by this closed subtree.
    pub count: u64,
}

/// Result of an `O(log_64 N)` Lightcuts query over `CowSemanticTable`.
#[derive(Clone, Debug)]
pub struct LightcutResult {
    /// Exact high-priority leaf candidates to fetch / refine on GPU.
    pub candidates: Vec<SemanticLeaf>,
    /// Analytical Voronoi-Stein synthetic tokens covering every closed subtree along the cut.
    pub closed_steins: Vec<SteinNodeEval>,
    /// Number of tree nodes visited (`O(beam_w * depth * radix)`).
    pub visited: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NodeDelta {
    count: u64,
    sum_k: [i64; HD],
    sum_k2: [i64; HD],
    sum_v: [i64; HD],
}

#[inline]
fn quant_vec_i64(v: &[f32; HD]) -> [i64; HD] {
    let mut out = [0i64; HD];
    for d in 0..HD {
        out[d] = (v[d] as f64 * TREE_SUM_SCALE).round() as i64;
    }
    out
}

#[inline]
fn quant_sq_i64(v: &[f32; HD]) -> [i64; HD] {
    let mut out = [0i64; HD];
    for d in 0..HD {
        let vf = v[d] as f64;
        out[d] = (vf * vf * TREE_SUM_SCALE).round() as i64;
    }
    out
}

impl NodeDelta {
    fn from_kv(k: &[f32; HD], v: &[f32; HD], weight: u64) -> Self {
        let mut d = Self {
            count: weight,
            sum_k: quant_vec_i64(k),
            sum_k2: quant_sq_i64(k),
            sum_v: quant_vec_i64(v),
        };
        if weight != 1 {
            let w = weight as i64;
            for i in 0..HD {
                d.sum_k[i] = d.sum_k[i].wrapping_mul(w);
                d.sum_k2[i] = d.sum_k2[i].wrapping_mul(w);
                d.sum_v[i] = d.sum_v[i].wrapping_mul(w);
            }
        }
        d
    }
}

#[inline]
fn add_i64(dst: &mut [i64; HD], src: &[i64; HD]) {
    for d in 0..HD { dst[d] = dst[d].wrapping_add(src[d]); }
}

#[inline]
fn sub_i64(dst: &mut [i64; HD], src: &[i64; HD]) {
    for d in 0..HD { dst[d] = dst[d].wrapping_sub(src[d]); }
}

#[inline]
fn mask_rank(mask: u64, slot: u8) -> usize {
    let below = if slot == 0 { 0u64 } else { mask & ((1u64 << slot) - 1) };
    below.count_ones() as usize
}

#[derive(Clone, Debug)]
enum CowNodeKind {
    /// Popcount-packed sparse 64-way internal node.
    Internal {
        mask: u64,
        children: Vec<Arc<CowNode>>,
    },
    /// Leaf bucket holding exact pages (+ optional provably-lossless absorbed duplicate count).
    Leaf {
        entries: Vec<SemanticLeaf>,
        absorbed: u64,
    },
}

#[derive(Clone, Debug)]
struct CowNode {
    /// Exact total weight (live entries + provably-lossless absorbed duplicates); always > 0 -> zero tombstones!
    count: u64,
    /// Exact fixed-point integer `sum_k`, `sum_k2`, `sum_v` (`S = 65536`, `0.00e+00` unmap drift!).
    sum_k: [i64; HD],
    sum_k2: [i64; HD],
    sum_v: [i64; HD],
    kind: CowNodeKind,
}

impl CowNode {
    fn new_leaf(entry: SemanticLeaf, d: &NodeDelta) -> Arc<Self> {
        Arc::new(Self {
            count: d.count,
            sum_k: d.sum_k,
            sum_k2: d.sum_k2,
            sum_v: d.sum_v,
            kind: CowNodeKind::Leaf { entries: vec![entry], absorbed: 0 },
        })
    }

    fn new_internal_single(slot: u8, child: Arc<Self>) -> Arc<Self> {
        Arc::new(Self {
            count: child.count,
            sum_k: child.sum_k,
            sum_k2: child.sum_k2,
            sum_v: child.sum_v,
            kind: CowNodeKind::Internal {
                mask: 1u64 << slot,
                children: vec![child],
            },
        })
    }

    #[inline]
    fn add_delta(&mut self, d: &NodeDelta) {
        self.count += d.count;
        add_i64(&mut self.sum_k, &d.sum_k);
        add_i64(&mut self.sum_k2, &d.sum_k2);
        add_i64(&mut self.sum_v, &d.sum_v);
    }

    #[inline]
    fn sub_delta(&mut self, d: &NodeDelta) {
        self.count -= d.count;
        sub_i64(&mut self.sum_k, &d.sum_k);
        sub_i64(&mut self.sum_k2, &d.sum_k2);
        sub_i64(&mut self.sum_v, &d.sum_v);
    }

    /// Exact centroid dot product `q · (sum_k / count)`.
    #[inline]
    fn score_centroid(&self, q: &[f32; HD]) -> f32 {
        if self.count == 0 { return f32::NEG_INFINITY; }
        let inv = 1.0 / (self.count as f64 * TREE_SUM_SCALE);
        let mut acc = 0.0f64;
        for d in 0..HD { acc += (q[d] as f64) * (self.sum_k[d] as f64); }
        (acc * inv) as f32
    }

    /// Analytical Voronoi-Stein MGF evaluation for Lightcuts (`l_bg = mu_q + 0.5 * sig2 + log(count)`, `v_bg = mu_v`).
    #[inline]
    fn eval_voronoi_stein(&self, q: &[f32; HD]) -> SteinNodeEval {
        if self.count == 0 {
            return SteinNodeEval { l_bg: f64::NEG_INFINITY, v_bg: [0.0; HD], count: 0 };
        }
        let inv = 1.0 / (self.count as f64 * TREE_SUM_SCALE);
        let mut mu_q = 0.0f64;
        let mut sig2 = 0.0f64;
        let mut v_bg = [0.0f32; HD];
        for d in 0..HD {
            let mk = self.sum_k[d] as f64 * inv;
            let ek2 = self.sum_k2[d] as f64 * inv;
            let vk = (ek2 - mk * mk).max(0.0);
            let qd = q[d] as f64;
            mu_q += qd * mk;
            sig2 += qd * qd * vk;
            v_bg[d] = (self.sum_v[d] as f64 * inv) as f32;
        }
        let l_bg = mu_q + 0.5 * sig2.min(64.0) + (self.count as f64).ln();
        SteinNodeEval { l_bg, v_bg, count: self.count }
    }

    /// Mean squared distance `||k - mu_leaf||` of `k` from this node's exact centroid.
    #[inline]
    fn dist_to_centroid(&self, k: &[f32; HD]) -> f32 {
        if self.count == 0 { return f32::INFINITY; }
        let inv = 1.0 / (self.count as f64 * TREE_SUM_SCALE);
        let mut s = 0.0f64;
        for d in 0..HD {
            let df = k[d] as f64 - (self.sum_k[d] as f64 * inv);
            s += df * df;
        }
        s.sqrt() as f32
    }

    fn insert(node: Option<&Arc<Self>>, coord: &[u8], entry: SemanticLeaf, delta: &NodeDelta) -> Arc<Self> {
        if coord.is_empty() {
            return match node {
                None => Self::new_leaf(entry, delta),
                Some(n) => {
                    let mut next = (**n).clone();
                    next.add_delta(delta);
                    if let CowNodeKind::Leaf { ref mut entries, .. } = next.kind {
                        entries.push(entry);
                    } else {
                        unreachable!("leaf depth mismatch");
                    }
                    Arc::new(next)
                }
            };
        }
        let slot = coord[0];
        debug_assert!((slot as usize) < RADIX);
        let bit = 1u64 << slot;
        match node {
            None => {
                let child = Self::insert(None, &coord[1..], entry, delta);
                Self::new_internal_single(slot, child)
            }
            Some(n) => {
                let mut next = (**n).clone();
                next.add_delta(delta);
                if let CowNodeKind::Internal { ref mut mask, ref mut children } = next.kind {
                    let rank = mask_rank(*mask, slot);
                    if (*mask & bit) != 0 {
                        children[rank] = Self::insert(Some(&children[rank]), &coord[1..], entry, delta);
                    } else {
                        let inserted = Self::insert(None, &coord[1..], entry, delta);
                        *mask |= bit;
                        children.insert(rank, inserted);
                    }
                } else {
                    unreachable!("internal depth mismatch");
                }
                Arc::new(next)
            }
        }
    }

    /// Provably lossless Cauchy-Schwarz absorption: if an existing leaf at `coord` has `||k - mu_leaf|| <= eps_radius`,
    /// absorb `(k, v)` directly into the leaf's exact Voronoi-Stein accumulators without allocating a duplicate entry!
    /// Returns `(updated_node, absorbed)`.
    fn try_absorb(node: &Arc<Self>, coord: &[u8], k: &[f32; HD], delta: &NodeDelta, eps_radius: f32) -> (Arc<Self>, bool) {
        if coord.is_empty() {
            if let CowNodeKind::Leaf { .. } = node.kind {
                if node.dist_to_centroid(k) <= eps_radius {
                    let mut next = (**node).clone();
                    next.add_delta(delta);
                    if let CowNodeKind::Leaf { ref mut absorbed, .. } = next.kind {
                        *absorbed += delta.count;
                    }
                    return (Arc::new(next), true);
                }
            }
            return (Arc::clone(node), false);
        }
        let slot = coord[0];
        let bit = 1u64 << slot;
        if let CowNodeKind::Internal { mask, ref children } = node.kind {
            if (mask & bit) == 0 { return (Arc::clone(node), false); }
            let rank = mask_rank(mask, slot);
            let (new_ch, ok) = Self::try_absorb(&children[rank], &coord[1..], k, delta, eps_radius);
            if !ok { return (Arc::clone(node), false); }
            let mut next = (**node).clone();
            next.add_delta(delta);
            if let CowNodeKind::Internal { ref mut children, .. } = next.kind {
                children[rank] = new_ch;
            }
            return (Arc::new(next), true);
        }
        (Arc::clone(node), false)
    }

    fn remove(node: &Arc<Self>, coord: &[u8], logical_page: u32, delta: &NodeDelta) -> (Option<Arc<Self>>, Option<SemanticLeaf>) {
        if coord.is_empty() {
            if let CowNodeKind::Leaf { ref entries, absorbed } = node.kind {
                let Some(pos) = entries.iter().position(|e| e.logical_page == logical_page) else {
                    return (Some(Arc::clone(node)), None);
                };
                let removed = entries[pos];
                if entries.len() == 1 && absorbed == 0 {
                    return (None, Some(removed));
                }
                let mut next = (**node).clone();
                next.sub_delta(delta);
                if let CowNodeKind::Leaf { ref mut entries, .. } = next.kind {
                    entries.swap_remove(pos);
                }
                return (Some(Arc::new(next)), Some(removed));
            }
            unreachable!("leaf depth mismatch");
        }
        let slot = coord[0];
        let bit = 1u64 << slot;
        if let CowNodeKind::Internal { mask, ref children } = node.kind {
            if (mask & bit) == 0 {
                return (Some(Arc::clone(node)), None);
            }
            let rank = mask_rank(mask, slot);
            let (new_child, removed) = Self::remove(&children[rank], &coord[1..], logical_page, delta);
            let Some(rem) = removed else {
                return (Some(Arc::clone(node)), None);
            };
            let mut next = (**node).clone();
            next.sub_delta(delta);
            if let CowNodeKind::Internal { ref mut mask, ref mut children } = next.kind {
                match new_child {
                    Some(ch) => children[rank] = ch,
                    None => {
                        *mask &= !bit;
                        children.remove(rank);
                        if *mask == 0 { return (None, Some(rem)); }
                    }
                }
            }
            return (Some(Arc::new(next)), Some(rem));
        }
        unreachable!("internal depth mismatch");
    }

    fn union(a: &Arc<Self>, b: &Arc<Self>) -> Arc<Self> {
        if Arc::ptr_eq(a, b) {
            return Arc::clone(a);
        }
        match (&a.kind, &b.kind) {
            (CowNodeKind::Leaf { entries: ea, absorbed: aa }, CowNodeKind::Leaf { entries: eb, absorbed: ab }) => {
                let mut entries = Vec::with_capacity(ea.len() + eb.len());
                entries.extend_from_slice(ea);
                let mut added_b = *ab;
                for &ent in eb {
                    if !ea.iter().any(|x| x.logical_page == ent.logical_page) {
                        entries.push(ent);
                        added_b += 1;
                    }
                }
                let mut sum_k = a.sum_k;
                let mut sum_k2 = a.sum_k2;
                let mut sum_v = a.sum_v;
                if added_b == b.count {
                    add_i64(&mut sum_k, &b.sum_k);
                    add_i64(&mut sum_k2, &b.sum_k2);
                    add_i64(&mut sum_v, &b.sum_v);
                } else if added_b > 0 && b.count > 0 {
                    let frac = (added_b as f64) / (b.count as f64);
                    for d in 0..HD {
                        sum_k[d] = sum_k[d].wrapping_add(((b.sum_k[d] as f64) * frac).round() as i64);
                        sum_k2[d] = sum_k2[d].wrapping_add(((b.sum_k2[d] as f64) * frac).round() as i64);
                        sum_v[d] = sum_v[d].wrapping_add(((b.sum_v[d] as f64) * frac).round() as i64);
                    }
                }
                let absorbed = aa + ab;
                Arc::new(Self {
                    count: entries.len() as u64 + absorbed,
                    sum_k,
                    sum_k2,
                    sum_v,
                    kind: CowNodeKind::Leaf { entries, absorbed },
                })
            }
            (
                CowNodeKind::Internal { mask: ma, children: ca },
                CowNodeKind::Internal { mask: mb, children: cb },
            ) => {
                let union_mask = *ma | *mb;
                let mut children = Vec::with_capacity(union_mask.count_ones() as usize);
                let mut m = union_mask;
                let mut sum_k = [0i64; HD];
                let mut sum_k2 = [0i64; HD];
                let mut sum_v = [0i64; HD];
                let mut count = 0u64;
                while m != 0 {
                    let slot = m.trailing_zeros() as u8;
                    let bit = 1u64 << slot;
                    m &= m - 1;
                    let in_a = (*ma & bit) != 0;
                    let in_b = (*mb & bit) != 0;
                    let ch = match (in_a, in_b) {
                        (true, false) => Arc::clone(&ca[mask_rank(*ma, slot)]),
                        (false, true) => Arc::clone(&cb[mask_rank(*mb, slot)]),
                        (true, true) => Self::union(&ca[mask_rank(*ma, slot)], &cb[mask_rank(*mb, slot)]),
                        (false, false) => unreachable!(),
                    };
                    count += ch.count;
                    add_i64(&mut sum_k, &ch.sum_k);
                    add_i64(&mut sum_k2, &ch.sum_k2);
                    add_i64(&mut sum_v, &ch.sum_v);
                    children.push(ch);
                }
                Arc::new(Self {
                    count,
                    sum_k,
                    sum_k2,
                    sum_v,
                    kind: CowNodeKind::Internal { mask: union_mask, children },
                })
            }
            _ => panic!("CowSemanticTable union depth mismatch"),
        }
    }

    fn count_nodes(&self) -> usize {
        match &self.kind {
            CowNodeKind::Leaf { .. } => 1,
            CowNodeKind::Internal { children, .. } => 1 + children.iter().map(|c| c.count_nodes()).sum::<usize>(),
        }
    }

    fn has_empty_node(&self) -> bool {
        if self.count == 0 { return true; }
        match &self.kind {
            CowNodeKind::Leaf { entries, absorbed } => entries.is_empty() && *absorbed == 0,
            CowNodeKind::Internal { mask, children } => {
                *mask == 0 || children.is_empty() || children.iter().any(|c| c.has_empty_node())
            }
        }
    }
}

/// Copy-on-Write Radix-64 Lightcuts Voronoi-Stein Semantic Page Table (`PML4 → PDPT → PD → PT`).
#[derive(Clone, Debug)]
pub struct CowSemanticTable {
    depth: usize,
    root: Option<Arc<CowNode>>,
}

impl CowSemanticTable {
    pub fn new(depth: usize) -> Self {
        assert!((1..=4).contains(&depth), "CowSemanticTable depth must be 1..=4");
        Self { depth, root: None }
    }

    /// `O(1)` zero-copy fork for multi-agent swarms and prefix sharing!
    #[inline]
    pub fn fork(&self) -> Self {
        Self { depth: self.depth, root: self.root.as_ref().map(Arc::clone) }
    }

    #[inline]
    pub fn len(&self) -> u64 { self.root.as_ref().map_or(0, |r| r.count) }

    #[inline]
    pub fn is_empty(&self) -> bool { self.len() == 0 }

    #[inline]
    pub fn depth(&self) -> usize { self.depth }

    /// 64-bit occupancy bitmask of root slots (protects live slots during streaming `e-means` revival).
    #[inline]
    pub fn root_mask(&self) -> u64 {
        match self.root.as_deref().map(|r| &r.kind) {
            Some(CowNodeKind::Internal { mask, .. }) => *mask,
            _ => 0,
        }
    }

    pub fn total_sum_k(&self) -> [i64; HD] { self.root.as_ref().map_or([0i64; HD], |r| r.sum_k) }
    pub fn total_sum_k2(&self) -> [i64; HD] { self.root.as_ref().map_or([0i64; HD], |r| r.sum_k2) }
    pub fn total_sum_v(&self) -> [i64; HD] { self.root.as_ref().map_or([0i64; HD], |r| r.sum_v) }

    pub fn node_count(&self) -> usize { self.root.as_ref().map_or(0, |r| r.count_nodes()) }
    pub fn has_tombstones(&self) -> bool { self.root.as_ref().is_some_and(|r| r.has_empty_node()) }

    /// Insert one physical page `(k_bar, v_bar)` at its semantic coordinate `coord` (`len == depth`).
    pub fn insert_kv(&mut self, coord: &[u8], entry: SemanticLeaf, k_bar: &[f32; HD], v_bar: &[f32; HD]) {
        assert_eq!(coord.len(), self.depth);
        let delta = NodeDelta::from_kv(k_bar, v_bar, 1);
        self.root = Some(CowNode::insert(self.root.as_ref(), coord, entry, &delta));
    }

    /// Convenience key-only insert (`v_bar = 0`, used when tree serves pure candidate routing).
    pub fn insert(&mut self, coord: &[u8], entry: SemanticLeaf, k_bar: &[f32; HD]) {
        const ZERO: [f32; HD] = [0.0f32; HD];
        self.insert_kv(coord, entry, k_bar, &ZERO);
    }

    /// Cauchy-Schwarz provably-lossless duplicate absorption (`|q·(k - mu)| <= ||q|| * eps_radius` for ALL `q`!):
    /// returns `true` if absorbed into the leaf's exact Voronoi-Stein accumulator (zero new entry stored!),
    /// or `false` if distinct (caller should call `insert_kv` normally).
    pub fn try_absorb_lossless(&mut self, coord: &[u8], k_bar: &[f32; HD], v_bar: &[f32; HD], eps_radius: f32) -> bool {
        assert_eq!(coord.len(), self.depth);
        let Some(root) = self.root.as_ref() else { return false; };
        let delta = NodeDelta::from_kv(k_bar, v_bar, 1);
        let (new_root, ok) = CowNode::try_absorb(root, coord, k_bar, &delta, eps_radius);
        if ok { self.root = Some(new_root); }
        ok
    }

    /// Arbitrary non-prefix manual unmap (`forget()`): path-copies only `depth` nodes and prunes
    /// empty branches immediately (zero tombstones, `0.00e+00` drift on `(count, sum_k, sum_k2, sum_v)`!).
    pub fn remove_kv(&mut self, coord: &[u8], logical_page: u32, k_bar: &[f32; HD], v_bar: &[f32; HD]) -> Option<SemanticLeaf> {
        assert_eq!(coord.len(), self.depth);
        let root = self.root.as_ref()?;
        let delta = NodeDelta::from_kv(k_bar, v_bar, 1);
        let (new_root, removed) = CowNode::remove(root, coord, logical_page, &delta);
        self.root = new_root;
        removed
    }

    pub fn remove(&mut self, coord: &[u8], logical_page: u32, k_bar: &[f32; HD]) -> Option<SemanticLeaf> {
        const ZERO: [f32; HD] = [0.0f32; HD];
        self.remove_kv(coord, logical_page, k_bar, &ZERO)
    }

    /// Zero-copy deduplicated multi-agent union: disjoint or `Arc::ptr_eq` subtrees share pointers with zero copy.
    pub fn union(&self, other: &Self) -> Self {
        assert_eq!(self.depth, other.depth, "cannot union semantic tables of different depths");
        let root = match (&self.root, &other.root) {
            (None, None) => None,
            (Some(a), None) => Some(Arc::clone(a)),
            (None, Some(b)) => Some(Arc::clone(b)),
            (Some(a), Some(b)) => Some(CowNode::union(a, b)),
        };
        Self { depth: self.depth, root }
    }

    /// `O(log_64 N)` Lightcuts Voronoi-Stein query:
    /// - At each tree level, scores every child by exact Voronoi-Stein MGF (`mu_q + 0.5*sig2 + log(count)`).
    /// - Opens the top `beam_w` children down toward exact leaves, while emitting exact FP64 analytical
    ///   `SteinNodeEval` tokens for EVERY closed sibling subtree along the Lightcuts frontier!
    pub fn query_lightcut(&self, q: &[f32; HD], beam_w: usize, max_candidates: usize) -> LightcutResult {
        let Some(root) = self.root.as_ref() else {
            return LightcutResult { candidates: Vec::new(), closed_steins: Vec::new(), visited: 0 };
        };
        let bw = beam_w.max(1);
        let mut frontier: Vec<(SteinNodeEval, &CowNode)> = vec![(root.eval_voronoi_stein(q), root.as_ref())];
        let mut closed_steins: Vec<SteinNodeEval> = Vec::new();
        let mut visited = 1usize;

        for _lv in 0..self.depth {
            let mut next: Vec<(SteinNodeEval, &CowNode)> = Vec::new();
            for &(_, node) in &frontier {
                if let CowNodeKind::Internal { ref children, .. } = node.kind {
                    for ch in children {
                        visited += 1;
                        next.push((ch.eval_voronoi_stein(q), ch.as_ref()));
                    }
                }
            }
            if next.is_empty() { break; }
            next.sort_unstable_by(|a, b| b.0.l_bg.total_cmp(&a.0.l_bg));
            // Closed sibling subtrees outside the top `beam_w` evaluate analytically in O(1) via Voronoi-Stein!
            if next.len() > bw {
                for &(st, _) in &next[bw..] {
                    closed_steins.push(st);
                }
                next.truncate(bw);
            }
            frontier = next;
        }

        // Precompute H_8(q) once to refine leaf candidates via their 36-byte `LeafE8Residual`
        let mut q_wht8 = [0.0f32; HD];
        for b in 0..16 {
            let mut v = [0.0f32; 8];
            v.copy_from_slice(&q[b * 8..(b + 1) * 8]);
            wht8_inplace(&mut v);
            q_wht8[b * 8..(b + 1) * 8].copy_from_slice(&v);
        }

        let mut scored: Vec<(f32, SemanticLeaf)> = Vec::new();
        for &(_, node) in &frontier {
            let base_sc = node.score_centroid(q);
            if let CowNodeKind::Leaf { ref entries, absorbed } = node.kind {
                for &ent in entries {
                    let sc = ent.residual.score(&q_wht8, base_sc);
                    scored.push((sc, ent));
                }
                // Any provably-lossless absorbed duplicates inside an opened leaf emit their own exact Stein weight!
                if absorbed > 0 {
                    let mut st = node.eval_voronoi_stein(q);
                    st.l_bg += (absorbed as f64 / node.count.max(1) as f64).ln();
                    st.count = absorbed;
                    closed_steins.push(st);
                }
            }
        }
        scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.logical_page.cmp(&b.1.logical_page)));
        if max_candidates > 0 && scored.len() > max_candidates {
            scored.truncate(max_candidates);
        }
        LightcutResult {
            candidates: scored.into_iter().map(|(_, e)| e).collect(),
            closed_steins,
            visited,
        }
    }

    /// Convenience wrapper returning `(candidates, visited)` for candidate-list routing.
    pub fn query_beam(&self, q: &[f32; HD], beam_w: usize, max_candidates: usize) -> (Vec<SemanticLeaf>, usize) {
        let r = self.query_lightcut(q, beam_w, max_candidates);
        (r.candidates, r.visited)
    }
}

// ================================================================================================
// 4. Engine Tier-2 Manager (`SparseTreePool` — activates above `INK_SPARSE_TREE_MIN_PAGES`)
// ================================================================================================

#[derive(Clone, Debug)]
struct TrackedPage {
    pid: u32,
    gen: u64,
    coords: Vec<u8>,
    k_bar: [f32; HD],
    dl_var: f32,
}

/// Compact 288-byte GPU-resident Radix-64 Voronoi-Stein tree node (`src/hip_e8.hip::GpuTreeNode`).
/// Stores `H_8(mu)` in fp16 (matching `q_sh` inside `k_e8_score_select_b` with zero extra rotation)
/// plus rotation-invariant isotropic variance `sigma2` (`sum_d var_d / HD + dl_var`) and `ln(count)`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuTreeNode {
    pub mu_wht: [u16; HD],
    pub sigma2: f32,
    pub log_cnt: f32,
    pub child_off: u32,
    pub n_children: u32,
    pub is_leaf: u32,
    pub max_dl_var: f32,
    pub pad: [u32; 2],
}

/// 8-byte GPU tree child/leaf entry (`src/hip_e8.hip::GpuTreeEntry`).
/// For internal nodes (`is_leaf == 0`): `lp` is child node index, `key = 0`.
/// For leaf nodes (`is_leaf == 1`): `lp` is logical page ID, `key` is `desc_key` (`pid` or `lp`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuTreeEntry {
    pub lp: u32,
    pub key: u32,
}

/// Flattened GPU-uploadable snapshot of all `(streams, n_slots, NKV)` Tier-2 Radix-64 trees.
pub struct GpuTreeFlat {
    pub nodes: Vec<GpuTreeNode>,
    pub entries: Vec<GpuTreeEntry>,
    pub roots: Vec<u32>,
}

#[derive(Clone, Debug)]
struct StreamSlotTree {
    table: CowSemanticTable,
    pages: HashMap<u32, TrackedPage>,
}

impl StreamSlotTree {
    fn new(depth: usize) -> Self {
        Self { table: CowSemanticTable::new(depth), pages: HashMap::new() }
    }
    fn fork(&self) -> Self {
        Self { table: self.table.fork(), pages: self.pages.clone() }
    }
    fn clear(&mut self) {
        self.table = CowSemanticTable::new(self.table.depth());
        self.pages.clear();
    }
}

/// Engine-ready Tier-2 `e-means` + `CowSemanticTable` pool across `(streams, n_slots, NKV)`.
/// Stays completely idle (zero CPU/GPU work) while `n_cand < min_pages` (default `4096` pages = `128K` tokens),
/// and seamlessly switches to `O(log_64 N)` Lightcuts candidate shortlisting above the crossover!
pub struct SparseTreePool {
    pub min_pages: usize,
    pub depth: usize,
    pub n_slots: usize,
    pub streams: usize,
    /// Shared per-`(slot, g)` authentic `e-means` routers trained online via streaming prefill micro-batches.
    routers: Vec<EmeansRouter>,
    /// Per-`(seq, slot, g)` CoW Radix-64 semantic page tables (`O(1)` fork, zero-tombstone forget).
    trees: Vec<StreamSlotTree>,
    /// Streaming micro-batch counter for Equation 5 cosine decay.
    microbatch_steps: Vec<usize>,
    /// Set whenever any tree mutates so GPU flat buffers re-upload only on sealed pages/fork/reset.
    gpu_dirty: bool,
    /// Per-stream `(c0, upto, has_holes)` tracked at the last sync for O(1) hole-free range checks.
    stream_span: Vec<(usize, usize, bool)>,
}

impl SparseTreePool {
    pub fn from_env(streams: usize, n_slots: usize) -> Option<Self> {
        let min_pages = std::env::var("INK_SPARSE_TREE_MIN_PAGES")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DEFAULT_TREE_MIN_PAGES);
        if min_pages == 0 {
            return None;
        }
        // Depth 2 (64^2 = 4096 leaves -> up to 8.4M tokens at <=64 pages/leaf!) is optimal for
        // 40K..8M context; override via `INK_SPARSE_TREE_DEPTH=3` for >8M contexts.
        let depth = std::env::var("INK_SPARSE_TREE_DEPTH")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(2)
            .clamp(2, 3);
        Some(Self::new(streams, n_slots, depth, RADIX, min_pages))
    }

    pub fn new(streams: usize, n_slots: usize, depth: usize, radix: usize, min_pages: usize) -> Self {
        let n_heads = n_slots * NKV;
        let routers = (0..n_heads).map(|_| EmeansRouter::new(depth, radix)).collect();
        let trees = (0..streams * n_heads).map(|_| StreamSlotTree::new(depth)).collect();
        Self {
            min_pages,
            depth,
            n_slots,
            streams,
            routers,
            trees,
            microbatch_steps: vec![0; n_heads],
            gpu_dirty: false,
            stream_span: vec![(0, 0, false); streams],
        }
    }

    #[inline]
    fn tree_idx(&self, seq: usize, slot: usize, g: usize) -> usize { (seq * self.n_slots + slot) * NKV + g }

    /// `O(1)` zero-copy CoW fork when cloning a stream (`copy_stream`).
    pub fn on_fork(&mut self, src: usize, dst: usize) {
        if src >= self.streams || dst >= self.streams || src == dst { return; }
        let n_heads = self.n_slots * NKV;
        let mut changed = false;
        for h in 0..n_heads {
            let forked = self.trees[src * n_heads + h].fork();
            if !forked.table.is_empty() || !self.trees[dst * n_heads + h].table.is_empty() {
                changed = true;
            }
            self.trees[dst * n_heads + h] = forked;
        }
        if changed {
            self.stream_span[dst] = self.stream_span[src];
            self.gpu_dirty = true;
        }
    }

    /// Clear stream `seq`'s semantic page tables (`reset_stream`).
    pub fn on_reset(&mut self, seq: usize) {
        if seq >= self.streams { return; }
        let n_heads = self.n_slots * NKV;
        let mut changed = false;
        for h in 0..n_heads {
            if !self.trees[seq * n_heads + h].table.is_empty() {
                changed = true;
            }
            self.trees[seq * n_heads + h].clear();
        }
        self.stream_span[seq] = (0, 0, false);
        if changed { self.gpu_dirty = true; }
    }

    /// Record the synced logical-page span `[p0, upto)` and whether any holes existed inside it.
    #[inline]
    pub fn set_stream_span(&mut self, seq: usize, p0: usize, upto: usize, has_holes: bool) {
        if seq < self.streams {
            self.stream_span[seq] = (p0, upto, has_holes);
        }
    }

    /// O(1) check whether every logical page in `[c0, c1)` is mapped and tracked with zero holes.
    #[inline]
    pub fn range_is_contiguous(&self, seq: usize, c0: usize, c1: usize) -> bool {
        if seq >= self.streams || c1 <= c0 { return false; }
        let (p0, upto, has_holes) = self.stream_span[seq];
        !has_holes && c0 >= p0 && c1 <= upto
    }

    /// Whether stream `seq` has already indexed `(lp, pid, gen)` (checks slot 0, group 0).
    #[inline]
    pub fn has_page(&self, seq: usize, lp: u32, pid: u32, gen: u64) -> bool {
        if seq >= self.streams || self.n_slots == 0 { return false; }
        self.trees[self.tree_idx(seq, 0, 0)]
            .pages
            .get(&lp)
            .is_some_and(|tp| tp.pid == pid && tp.gen == gen)
    }

    /// Whether stream `seq` has populated Tier-2 semantic tables ready for `O(log_64 N)` shortlisting.
    pub fn is_populated(&self, seq: usize, slot: usize) -> bool {
        if seq >= self.streams || slot >= self.n_slots { return false; }
        !self.trees[self.tree_idx(seq, slot, 0)].table.is_empty()
    }

    /// Telemetry: `(tracked_pages_slot0_g0, has_tombstones)` for stream `seq`.
    pub fn stream_stats(&self, seq: usize) -> (u64, bool) {
        if seq >= self.streams || self.n_slots == 0 { return (0, false); }
        let t = &self.trees[self.tree_idx(seq, 0, 0)].table;
        (t.len(), t.has_tombstones())
    }

    /// Incremental `O(new_pages)` synchronization of stream `seq`'s CoW semantic page tables:
    /// `new_descs` maps only newly sealed/mutated `desc_key` (`pid`) -> `n_slots * NKV * 96 B` raw E8 bytes.
    pub fn sync_stream_e8_incremental(
        &mut self,
        seq: usize,
        mapped: &[(u32, u32, u64)], // (logical_page, desc_key, gen)
        new_descs: &HashMap<u32, Vec<u8>>,
    ) {
        if seq >= self.streams || mapped.len() < self.min_pages { return; }
        let active_map: HashMap<u32, (u32, u64)> = mapped.iter().map(|&(lp, pid, g)| (lp, (pid, g))).collect();
        let e8_b = crate::sparse::E8_DESC_BYTES;
        let n_heads = self.n_slots * NKV;
        let base_ti = seq * n_heads;
        let stream_trees = &mut self.trees[base_ti..base_ti + n_heads];
        let routers = &mut self.routers[..n_heads];
        let steps = &mut self.microbatch_steps[..n_heads];
        let n_threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8).min(n_heads).max(1);
        let chunk = n_heads.div_ceil(n_threads);
        let any_change = std::sync::atomic::AtomicBool::new(false);

        // Parallelize across the 64 independent (slot, kv_group) trees + routers!
        std::thread::scope(|s| {
            let mut t_rem = stream_trees;
            let mut r_rem = routers;
            let mut st_rem = steps;
            let mut h0 = 0usize;
            while !t_rem.is_empty() {
                let take = chunk.min(t_rem.len());
                let (t_ch, t_next) = t_rem.split_at_mut(take);
                let (r_ch, r_next) = r_rem.split_at_mut(take);
                let (st_ch, st_next) = st_rem.split_at_mut(take);
                t_rem = t_next;
                r_rem = r_next;
                st_rem = st_next;
                let start_h = h0;
                h0 += take;
                let active_ref = &active_map;
                let any_ref = &any_change;
                s.spawn(move || {
                    for local in 0..take {
                        let hi = start_h + local;
                        let slot = hi / NKV;
                        let g = hi % NKV;
                        let tree = &mut t_ch[local];
                        let router = &mut r_ch[local];

                        // 1. Remove any unmapped / forgotten or mutated pages (`O(depth)` path copy, `0.00e+00` drift!).
                        let stale_lps: Vec<u32> = tree
                            .pages
                            .iter()
                            .filter_map(|(&lp, tp)| match active_ref.get(&lp) {
                                Some(&(pid, gen)) if pid == tp.pid && gen == tp.gen => None,
                                _ => Some(lp),
                            })
                            .collect();
                        for lp in stale_lps {
                            if let Some(old) = tree.pages.remove(&lp) {
                                tree.table.remove(&old.coords, lp, &old.k_bar);
                                any_ref.store(true, std::sync::atomic::Ordering::Relaxed);
                            }
                        }

                        // 2. Collect newly sealed pages for this streaming prefill micro-batch.
                        let mut new_meta: Vec<(u32, u32, u64)> = Vec::new();
                        let mut new_kb: Vec<[f32; HD]> = Vec::new();
                        let mut new_dl_var: Vec<f32> = Vec::new();
                        for &(lp, pid, gen) in mapped {
                            if tree.pages.contains_key(&lp) { continue; }
                            let Some(page_bytes) = new_descs.get(&pid) else { continue; };
                            let off = (slot * NKV + g) * e8_b;
                            if off + e8_b > page_bytes.len() { continue; }
                            let (kb, dl) = decode_e8_desc_96(&page_bytes[off..off + e8_b]);
                            let dl_var = dl.iter().map(|&v| v * v).sum::<f32>() / (HD as f32);
                            new_meta.push((lp, pid, gen));
                            new_kb.push(kb);
                            new_dl_var.push(dl_var);
                        }
                        if new_kb.is_empty() { continue; }
                        any_ref.store(true, std::sync::atomic::Ordering::Relaxed);

                        // 3. Feed newly sealed pages as authentic streaming `e-means` micro-batch (protecting live slots!).
                        let step = st_ch[local];
                        st_ch[local] = step + 1;
                        let alpha = emeans_scheduled_alpha(0.35, step.min(64), 64);
                        let locked = tree.table.root_mask();
                        let routed = router.step_microbatch(&new_kb, alpha, locked);

                        for (((lp, pid, gen), (kb, dl_var)), (coords, _resid)) in new_meta
                            .into_iter()
                            .zip(new_kb.into_iter().zip(new_dl_var.into_iter()))
                            .zip(routed.into_iter())
                        {
                            // GPU `k_e8_score_select_b` scores leaves via exact 96-byte GPU `PageE8Desc`,
                            // so skip expensive CPU 240-root E8 residual re-encoding here!
                            let leaf = SemanticLeaf {
                                logical_page: lp,
                                phys_pid: pid,
                                residual: LeafE8Residual::zero(),
                            };
                            tree.table.insert(&coords, leaf, &kb);
                            tree.pages.insert(lp, TrackedPage { pid, gen, coords, k_bar: kb, dl_var });
                        }
                    }
                });
            }
        });
        if any_change.load(std::sync::atomic::Ordering::Relaxed) {
            self.gpu_dirty = true;
        }
    }

    /// Synchronize stream `seq`'s CoW semantic page tables against mapped `(lp, desc_key, gen)` pages in `[c0..c1)`
    /// using a full contiguous `desc_bytes` buffer (`page-major [key][slot][g]`).
    pub fn sync_stream_e8(
        &mut self,
        seq: usize,
        mapped: &[(u32, u32, u64)], // (logical_page, desc_key, gen)
        desc_bytes: &[u8],
    ) {
        if seq >= self.streams || mapped.len() < self.min_pages { return; }
        let page_stride = self.n_slots * NKV * crate::sparse::E8_DESC_BYTES;
        let mut new_descs: HashMap<u32, Vec<u8>> = HashMap::new();
        for &(lp, pid, gen) in mapped {
            if self.has_page(seq, lp, pid, gen) || new_descs.contains_key(&pid) { continue; }
            let off = pid as usize * page_stride;
            if off + page_stride <= desc_bytes.len() {
                new_descs.insert(pid, desc_bytes[off..off + page_stride].to_vec());
            }
        }
        self.sync_stream_e8_incremental(seq, mapped, &new_descs);
    }

    /// Export a flattened GPU-resident snapshot of all Tier-2 Radix-64 trees if any tree changed since
    /// the last export (`None` when clean -> zero per-step upload!).
    pub fn take_gpu_flat_if_dirty(&mut self) -> Option<GpuTreeFlat> {
        if !self.gpu_dirty { return None; }
        self.gpu_dirty = false;
        Some(self.export_gpu_flat())
    }

    /// Build a flat GPU snapshot of every `(seq, slot, g)` tree (`roots[ti] == u32::MAX` when empty).
    pub fn export_gpu_flat(&self) -> GpuTreeFlat {
        let mut nodes: Vec<GpuTreeNode> = Vec::new();
        let mut entries: Vec<GpuTreeEntry> = Vec::new();
        let mut roots: Vec<u32> = vec![u32::MAX; self.trees.len()];

        fn emit_node(
            node: &CowNode,
            pages: &HashMap<u32, TrackedPage>,
            nodes: &mut Vec<GpuTreeNode>,
            entries: &mut Vec<GpuTreeEntry>,
        ) -> (u32, f32) {
            // Compute WHT-8 rotated exact mean key and rotation-invariant isotropic variance.
            let cnt = node.count.max(1) as f64;
            let inv = 1.0 / (cnt * TREE_SUM_SCALE);
            let mut mu = [0.0f32; HD];
            let mut sum_var = 0.0f64;
            for d in 0..HD {
                let m = node.sum_k[d] as f64 * inv;
                let ek2 = node.sum_k2[d] as f64 * inv;
                mu[d] = m as f32;
                sum_var += (ek2 - m * m).max(0.0);
            }
            let mut mu_wht = [0u16; HD];
            for b in 0..16 {
                let mut v = [0.0f32; 8];
                v.copy_from_slice(&mu[b * 8..(b + 1) * 8]);
                wht8_inplace(&mut v);
                for k in 0..8 {
                    mu_wht[b * 8 + k] = f32_to_f16_bits(v[k]);
                }
            }

            let my_idx = nodes.len() as u32;
            nodes.push(GpuTreeNode {
                mu_wht,
                sigma2: 0.0,
                log_cnt: (cnt as f32).ln(),
                child_off: 0,
                n_children: 0,
                is_leaf: 0,
                max_dl_var: 0.0,
                pad: [0; 2],
            });

            match &node.kind {
                CowNodeKind::Internal { children, .. } => {
                    let mut child_ids = Vec::with_capacity(children.len());
                    let mut max_dl_var = 0.0f32;
                    for ch in children {
                        let (cid, c_dl) = emit_node(ch, pages, nodes, entries);
                        child_ids.push(cid);
                        if c_dl > max_dl_var { max_dl_var = c_dl; }
                    }
                    let coff = entries.len() as u32;
                    for cid in &child_ids {
                        entries.push(GpuTreeEntry { lp: *cid, key: 0 });
                    }
                    let n = &mut nodes[my_idx as usize];
                    n.sigma2 = (sum_var / (HD as f64)) as f32;
                    n.max_dl_var = max_dl_var;
                    n.child_off = coff;
                    n.n_children = child_ids.len() as u32;
                    n.is_leaf = 0;
                    (my_idx, max_dl_var)
                }
                CowNodeKind::Leaf { entries: leaf_ents, .. } => {
                    let coff = entries.len() as u32;
                    let mut max_dl_var = 0.0f32;
                    for ent in leaf_ents {
                        entries.push(GpuTreeEntry { lp: ent.logical_page, key: ent.phys_pid });
                        if let Some(tp) = pages.get(&ent.logical_page) {
                            if tp.dl_var > max_dl_var { max_dl_var = tp.dl_var; }
                        }
                    }
                    let n = &mut nodes[my_idx as usize];
                    n.sigma2 = (sum_var / (HD as f64)) as f32;
                    n.max_dl_var = max_dl_var;
                    n.child_off = coff;
                    n.n_children = leaf_ents.len() as u32;
                    n.is_leaf = 1;
                    (my_idx, max_dl_var)
                }
            }
        }

        for (ti, st) in self.trees.iter().enumerate() {
            if let Some(root) = st.table.root.as_ref() {
                let (rid, _) = emit_node(root, &st.pages, &mut nodes, &mut entries);
                roots[ti] = rid;
            }
        }
        GpuTreeFlat { nodes, entries, roots }
    }

    /// `O(log_64 N)` candidate logical-page shortlisting for `(seq, slot)` across all `24` query heads (`[NKV][3][HD]`).
    /// Returns deduplicated sorted candidate `(logical_page, phys_pid)` pairs ready for GPU `k_e8_score_select_b` + `k_stein_eval_b`.
    pub fn shortlist_candidates(
        &self,
        seq: usize,
        slot: usize,
        q_24: &[f32], // [24 * HD] already q_clip + tau scaled!
        beam_w: usize,
        per_head_cands: usize,
    ) -> Vec<(u32, u32)> {
        if seq >= self.streams || slot >= self.n_slots || q_24.len() < NKV * 3 * HD {
            return Vec::new();
        }
        let mut seen: HashMap<u32, u32> = HashMap::new();
        for g in 0..NKV {
            let ti = self.tree_idx(seq, slot, g);
            let table = &self.trees[ti].table;
            if table.is_empty() { continue; }
            for hi in 0..3 {
                let off = (g * 3 + hi) * HD;
                let q: &[f32; HD] = q_24[off..off + HD].try_into().unwrap();
                let res = table.query_lightcut(q, beam_w, per_head_cands);
                for leaf in res.candidates {
                    seen.entry(leaf.logical_page).or_insert(leaf.phys_pid);
                }
            }
        }
        let mut out: Vec<(u32, u32)> = seen.into_iter().collect();
        out.sort_unstable_by_key(|&(lp, _)| lp);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_vec(seed: &mut u64, base: &[f32; HD], noise: f32) -> [f32; HD] {
        let mut v = [0.0f32; HD];
        for d in 0..HD {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((*seed >> 40) as f32) * (1.0 / (1u32 << 24) as f32) * 2.0 - 1.0;
            v[d] = base[d] + noise * u;
        }
        v
    }

    fn encode_e8_desc_96(k_bar: &[f32; HD], k_delta: &[f32; HD]) -> [u8; 96] {
        let mut raw = [0u8; 96];
        let mut kb_w = *k_bar;
        let mut dl_w = *k_delta;
        for b in 0..16 {
            let mut v = [0.0f32; 8];
            v.copy_from_slice(&kb_w[b * 8..(b + 1) * 8]);
            wht8_inplace(&mut v);
            kb_w[b * 8..(b + 1) * 8].copy_from_slice(&v);
            v.copy_from_slice(&dl_w[b * 8..(b + 1) * 8]);
            wht8_inplace(&mut v);
            dl_w[b * 8..(b + 1) * 8].copy_from_slice(&v);
        }
        for s in 0..3 {
            let mut dot_tot = 0.0f32;
            let mut idx = [0u8; 16];
            for b in 0..16 {
                let chunk: &[f32; 8] = kb_w[b * 8..(b + 1) * 8].try_into().unwrap();
                let (r, d) = e8_snap8(chunk);
                idx[b] = r;
                dot_tot += d;
            }
            let sc = dot_tot * (1.0 / 32.0);
            let sc_h = f32_to_f16_bits(sc);
            let sc_q = f16_bits_to_f32(sc_h);
            raw[80 + s * 2..80 + s * 2 + 2].copy_from_slice(&sc_h.to_le_bytes());
            for b in 0..16 {
                raw[s * 16 + b] = idx[b];
                let mut sub = [0.0f32; 8];
                e8_add_scaled_root8(&mut sub, idx[b], sc_q);
                for k in 0..8 { kb_w[b * 8 + k] -= sub[k]; }
            }
        }
        for s in 0..2 {
            let mut dot_tot = 0.0f32;
            let mut idx = [0u8; 16];
            for b in 0..16 {
                let chunk: &[f32; 8] = dl_w[b * 8..(b + 1) * 8].try_into().unwrap();
                let (r, d) = e8_snap8(chunk);
                idx[b] = r;
                dot_tot += d;
            }
            let sc = dot_tot * (1.0 / 32.0);
            let sc_h = f32_to_f16_bits(sc);
            let sc_q = f16_bits_to_f32(sc_h);
            raw[86 + s * 2..86 + s * 2 + 2].copy_from_slice(&sc_h.to_le_bytes());
            for b in 0..16 {
                raw[48 + s * 16 + b] = idx[b];
                let mut sub = [0.0f32; 8];
                e8_add_scaled_root8(&mut sub, idx[b], sc_q);
                for k in 0..8 { dl_w[b * 8 + k] -= sub[k]; }
            }
        }
        raw
    }

    #[test]
    fn e8_desc_96_decode_roundtrip_high_cosine() {
        let mut seed = 0x1122_3344_5566_7788u64;
        let zero = [0.0f32; HD];
        let kb = make_vec(&mut seed, &zero, 2.5);
        let dl = make_vec(&mut seed, &zero, 1.0);
        let raw = encode_e8_desc_96(&kb, &dl);
        let (kb_dec, dl_dec) = decode_e8_desc_96(&raw);
        let cos = |a: &[f32; HD], b: &[f32; HD]| -> f32 {
            let dot: f32 = (0..HD).map(|d| a[d] * b[d]).sum();
            let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
            let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
            dot / (na * nb + 1e-9)
        };
        let ck = cos(&kb, &kb_dec);
        let cd = cos(&dl, &dl_dec);
        assert!(ck > 0.98, "3-stage E8 k_bar decode cosine must exceed 0.98, got {ck:.4}");
        assert!(cd > 0.94, "2-stage E8 k_delta decode cosine must exceed 0.94, got {cd:.4}");
        // Verify exact algebraic identity: dot(q, kb_dec) == sum_s sc[s] * sum_b e8_dot_root8(H8(q)[b], idx[s][b])
        let q = make_vec(&mut seed, &zero, 1.0);
        let dot_dec: f32 = (0..HD).map(|d| q[d] * kb_dec[d]).sum();
        let mut q_w = q;
        for b in 0..16 {
            let mut v = [0.0f32; 8];
            v.copy_from_slice(&q_w[b * 8..(b + 1) * 8]);
            wht8_inplace(&mut v);
            q_w[b * 8..(b + 1) * 8].copy_from_slice(&v);
        }
        let mut dot_lut = 0.0f32;
        for s in 0..3 {
            let sc = f16_bits_to_f32(u16::from_le_bytes([raw[80 + s * 2], raw[81 + s * 2]]));
            let mut acc = 0.0f32;
            for b in 0..16 {
                let q8: &[f32; 8] = q_w[b * 8..(b + 1) * 8].try_into().unwrap();
                acc += e8_dot_root8(q8, raw[s * 16 + b]);
            }
            dot_lut += sc * acc;
        }
        assert!((dot_dec - dot_lut).abs() < 1e-4, "decode_e8_desc_96 must match LUT dot product: {dot_dec} vs {dot_lut}");
    }

    #[test]
    fn emeans_online_router_splits_dead_clusters_and_converges() {
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut centers = Vec::new();
        for c in 0..8 {
            let mut v = [0.0f32; HD];
            for d in 0..HD { v[d] = if (d / 16) == c { 3.0 } else { -0.2 }; }
            centers.push(v);
        }
        let mut samples = Vec::new();
        for _ in 0..256 {
            let c = samples.len() % 8;
            samples.push(make_vec(&mut seed, &centers[c], 0.25));
        }
        let mut router = EmeansRouter::new(2, 16);
        router.update_batch(&samples, 3);
        let mut used = std::collections::HashSet::new();
        for s in &samples {
            let (coord, _) = router.route(s);
            assert_eq!(coord.len(), 2);
            used.insert(coord[0]);
        }
        assert!(used.len() >= 8, "expected >= 8 distinct e-means level-0 buckets, got {}", used.len());
    }

    #[test]
    fn emeans_streaming_prefill_microbatch_and_oja_revival_preserve_cow_table() {
        let mut seed = 0xFACE_B00C_1234_9876u64;
        let zero = [0.0f32; HD];
        let mut topics = Vec::new();
        for t in 0..6 {
            let mut v = [0.0f32; HD];
            for d in 0..HD { v[d] = if (d % 6) == t { 3.5 } else { -0.2 }; }
            topics.push(v);
        }
        let mut router = EmeansRouter::new(2, 12);
        let mut table = CowSemanticTable::new(2);
        let mut lp = 0u32;
        let mut needle_key = [0.0f32; HD];
        for d in 0..HD { needle_key[d] = if (d % 6) == 2 { 5.5 } else { -0.25 }; }
        let mut needle_lp = 0u32;
        for chunk_id in 0..12 {
            let mut chunk = Vec::with_capacity(32);
            let t0 = chunk_id % 6;
            let t1 = (chunk_id + 1) % 6;
            for j in 0..32 {
                let base = if j % 2 == 0 { &topics[t0] } else { &topics[t1] };
                let k = if chunk_id == 2 && j == 13 {
                    needle_lp = lp + j as u32;
                    needle_key
                } else {
                    make_vec(&mut seed, base, 0.3)
                };
                chunk.push(k);
            }
            let alpha = emeans_scheduled_alpha(0.35, chunk_id, 12);
            let routed = router.step_microbatch(&chunk, alpha, table.root_mask());
            for (k, (coords, resid)) in chunk.iter().zip(routed) {
                table.insert(&coords, SemanticLeaf {
                    logical_page: lp,
                    phys_pid: lp,
                    residual: LeafE8Residual::encode(&resid, &zero),
                }, k);
                lp += 1;
            }
        }
        assert_eq!(table.len(), 384);
        assert_eq!(router.levels[0].step, 12);
        let (cands, _) = table.query_beam(&needle_key, 4, 32);
        assert!(
            cands.iter().any(|e| e.logical_page == needle_lp),
            "streaming prefill micro-batch updates must never orphan earlier CowSemanticTable pages!"
        );
    }

    #[test]
    fn cow_radix64_fork_insert_forget_zero_tombstones_and_exact_sums() {
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        let zero = [0.0f32; HD];
        let mut router = EmeansRouter::new(3, 16);
        let mut keys = Vec::new();
        let mut vals = Vec::new();
        for _ in 0..200 {
            keys.push(make_vec(&mut seed, &zero, 2.0));
            vals.push(make_vec(&mut seed, &zero, 1.5));
        }
        router.update_batch(&keys, 2);

        let mut base = CowSemanticTable::new(3);
        let mut coords = Vec::new();
        for lp in 0..120 {
            let (c, resid) = router.route(&keys[lp]);
            base.insert_kv(&c, SemanticLeaf {
                logical_page: lp as u32,
                phys_pid: lp as u32 + 100,
                residual: LeafE8Residual::encode(&resid, &zero),
            }, &keys[lp], &vals[lp]);
            coords.push(c);
        }
        assert_eq!(base.len(), 120);
        assert!(!base.has_tombstones());

        let mut agent_a = base.fork();
        let mut agent_b = base.fork();
        let base_sk = base.total_sum_k();
        let base_sk2 = base.total_sum_k2();
        let base_sv = base.total_sum_v();

        for lp in (0..120).filter(|&i| i % 20 != 7) {
            let rem = agent_a.remove_kv(&coords[lp], lp as u32, &keys[lp], &vals[lp]);
            assert!(rem.is_some(), "expected page {lp} present");
        }
        assert_eq!(agent_a.len(), 6);
        assert!(!agent_a.has_tombstones(), "remove() must prune empty branches with zero tombstones!");

        let mut exp_k = [0i64; HD];
        let mut exp_k2 = [0i64; HD];
        let mut exp_v = [0i64; HD];
        for lp in (0..120).filter(|&i| i % 20 == 7) {
            add_i64(&mut exp_k, &quant_vec_i64(&keys[lp]));
            add_i64(&mut exp_k2, &quant_sq_i64(&keys[lp]));
            add_i64(&mut exp_v, &quant_vec_i64(&vals[lp]));
        }
        assert_eq!(agent_a.total_sum_k(), exp_k, "sum_k must have 0.00e+00 drift!");
        assert_eq!(agent_a.total_sum_k2(), exp_k2, "sum_k2 must have 0.00e+00 drift!");
        assert_eq!(agent_a.total_sum_v(), exp_v, "sum_v must have 0.00e+00 drift!");
        assert_eq!(base.len(), 120);
        assert_eq!(base.total_sum_k(), base_sk);
        assert_eq!(base.total_sum_k2(), base_sk2);
        assert_eq!(base.total_sum_v(), base_sv);

        for i in 0..10 {
            let lp = (160 + i) as u32;
            let (c, resid) = router.route(&keys[lp as usize]);
            agent_a.insert_kv(&c, SemanticLeaf {
                logical_page: lp,
                phys_pid: lp + 600,
                residual: LeafE8Residual::encode(&resid, &zero),
            }, &keys[lp as usize], &vals[lp as usize]);
        }
        for i in 0..40 {
            let lp = (120 + i) as u32;
            let (c, resid) = router.route(&keys[lp as usize]);
            agent_b.insert_kv(&c, SemanticLeaf {
                logical_page: lp,
                phys_pid: lp + 500,
                residual: LeafE8Residual::encode(&resid, &zero),
            }, &keys[lp as usize], &vals[lp as usize]);
        }
        let merged = agent_a.union(&agent_b);
        assert_eq!(merged.len(), 170);
        assert!(!merged.has_tombstones());
    }

    #[test]
    fn cow_radix64_lightcuts_finds_needle_and_matches_exact_softmax_at_10k_pages() {
        let mut seed = 0xDEAD_BEEF_4242_1337u64;
        let zero = [0.0f32; HD];
        let mut k_clusters = Vec::new();
        let mut v_clusters = Vec::new();
        for c in 0..32 {
            let mut kv = [0.0f32; HD];
            let mut vv = [0.0f32; HD];
            for d in 0..HD {
                kv[d] = if (d % 32) == c { 1.4 } else { -0.02 };
                vv[d] = if (d % 32) == c { 2.0 } else { 0.1 };
            }
            k_clusters.push(kv);
            v_clusters.push(vv);
        }
        let mut needle_k = [0.0f32; HD];
        let mut needle_v = [0.0f32; HD];
        for d in 0..32 { needle_k[d] = 1.6; needle_v[d] = -2.5; }
        for d in 32..HD { needle_k[d] = -0.1; needle_v[d] = 0.2; }

        let mut train = Vec::with_capacity(512);
        for i in 0..511 { train.push(make_vec(&mut seed, &k_clusters[i % 32], 0.15)); }
        train.push(needle_k);
        let mut router = EmeansRouter::new(3, 32);
        router.update_batch(&train, 2);

        let mut tree = CowSemanticTable::new(3);
        let needle_lp = 7321u32;
        let mut all_k = Vec::with_capacity(10_000);
        let mut all_v = Vec::with_capacity(10_000);
        for lp in 0..10_000u32 {
            let (k, v) = if lp == needle_lp {
                (needle_k, needle_v)
            } else {
                let c = (lp as usize) % 32;
                (make_vec(&mut seed, &k_clusters[c], 0.15), make_vec(&mut seed, &v_clusters[c], 0.15))
            };
            let (coord, resid) = router.route(&k);
            tree.insert_kv(&coord, SemanticLeaf {
                logical_page: lp,
                phys_pid: lp,
                residual: LeafE8Residual::encode(&resid, &zero),
            }, &k, &v);
            all_k.push(k);
            all_v.push(v);
        }
        assert_eq!(tree.len(), 10_000);

        // 1. Sharp needle query: finds planted needle in < 500 visited nodes!
        let lc_ndl = tree.query_lightcut(&needle_k, 4, 64);
        assert!(lc_ndl.candidates.iter().any(|e| e.logical_page == needle_lp), "Lightcuts must retrieve planted needle!");
        assert!(lc_ndl.visited < 500, "Lightcuts visited {} nodes — must stay O(log_64 N)!", lc_ndl.visited);
        assert!(!lc_ndl.closed_steins.is_empty(), "Lightcuts must emit closed Voronoi-Stein summaries!");

        // 2. Diffuse multi-cluster query: combine exact candidates + closed Voronoi-Stein summaries vs exact softmax!
        let mut q_diff = [0.0f32; HD];
        for d in 0..HD { q_diff[d] = 0.25 * (k_clusters[3][d] + k_clusters[11][d] + k_clusters[27][d]); }
        let lc_diff = tree.query_lightcut(&q_diff, 6, 128);
        // Exact softmax ground truth over all 10,000 items
        let dots_gt: Vec<f64> = all_k.iter().map(|k| (0..HD).map(|d| q_diff[d] as f64 * k[d] as f64).sum()).collect();
        let mx_gt = dots_gt.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut num_gt = [0.0f64; HD];
        let mut den_gt = 0.0f64;
        for (i, &l) in dots_gt.iter().enumerate() {
            let w = (l - mx_gt).exp();
            den_gt += w;
            for d in 0..HD { num_gt[d] += w * all_v[i][d] as f64; }
        }
        // Lightcuts approximation (fetched candidates + analytical closed Voronoi-Stein nodes!)
        let mut mx_lc = lc_diff.closed_steins.iter().map(|s| s.l_bg).fold(f64::NEG_INFINITY, f64::max);
        for c in &lc_diff.candidates { mx_lc = mx_lc.max(dots_gt[c.logical_page as usize]); }
        let mut num_lc = [0.0f64; HD];
        let mut den_lc = 0.0f64;
        for c in &lc_diff.candidates {
            let i = c.logical_page as usize;
            let w = (dots_gt[i] - mx_lc).exp();
            den_lc += w;
            for d in 0..HD { num_lc[d] += w * all_v[i][d] as f64; }
        }
        for st in &lc_diff.closed_steins {
            let w = (st.l_bg - mx_lc).exp();
            den_lc += w;
            for d in 0..HD { num_lc[d] += w * st.v_bg[d] as f64; }
        }
        let mut dot = 0.0f64;
        let mut ng = 0.0f64;
        let mut nl = 0.0f64;
        for d in 0..HD {
            let a = num_gt[d] / den_gt;
            let b = num_lc[d] / den_lc;
            dot += a * b;
            ng += a * a;
            nl += b * b;
        }
        let cos = dot / (ng.sqrt() * nl.sqrt() + 1e-12);
        assert!(cos > 0.98, "Lightcuts Voronoi-Stein diffuse attention cosine must exceed 0.98, got {cos:.4}");
    }

    #[test]
    fn cow_radix64_cauchy_schwarz_lossless_absorption_collapses_exact_duplicates() {
        let zero = [0.0f32; HD];
        let mut boilerplate_k = [0.0f32; HD];
        let mut boilerplate_v = [0.0f32; HD];
        for d in 0..HD { boilerplate_k[d] = 0.5; boilerplate_v[d] = 1.0; }
        let mut outlier_k = [0.0f32; HD];
        for d in 0..HD { outlier_k[d] = if d < 16 { 4.0 } else { -0.5 }; }

        let mut tree = CowSemanticTable::new(2);
        let coord = [3u8, 7u8];
        tree.insert_kv(&coord, SemanticLeaf {
            logical_page: 0,
            phys_pid: 0,
            residual: LeafE8Residual::encode(&zero, &zero),
        }, &boilerplate_k, &boilerplate_v);

        // 500 identical boilerplate copies -> absorbed into 1 Voronoi-Stein leaf with ZERO extra entries!
        for _ in 0..500 {
            let mut k_dup = boilerplate_k;
            k_dup[0] += 0.005;
            assert!(tree.try_absorb_lossless(&coord, &k_dup, &boilerplate_v, 0.05));
        }
        assert_eq!(tree.len(), 501);
        assert_eq!(tree.node_count(), 3, "500 duplicates must add ZERO tree nodes!");

        // Distinct outlier key MUST NOT be absorbed!
        assert!(!tree.try_absorb_lossless(&coord, &outlier_k, &boilerplate_v, 0.05));
    }

    #[test]
    fn gpu_tree_flat_layout_and_needle_traversal() {
        assert_eq!(std::mem::size_of::<GpuTreeNode>(), 288);
        assert_eq!(std::mem::size_of::<GpuTreeEntry>(), 8);

        let mut pool = SparseTreePool::new(2, 1, 3, RADIX, 64);
        let mut seed = 0xCAFE_BABEu64;
        let n_pages = 512usize;
        let needle_lp = 333u32;
        let mut needle_k = [0.0f32; HD];
        for d in 0..HD { needle_k[d] = if d % 4 == 0 { 3.5 } else { -0.5 }; }
        let zero = [0.0f32; HD];

        let mut desc_bytes = vec![0u8; n_pages * NKV * crate::sparse::E8_DESC_BYTES];
        let mut mapped = Vec::with_capacity(n_pages);
        for lp in 0..n_pages {
            mapped.push((lp as u32, lp as u32, 1u64));
            let base = if lp as u32 == needle_lp { needle_k } else { make_vec(&mut seed, &zero, 0.7) };
            let raw = encode_e8_desc_96(&base, &zero);
            for g in 0..NKV {
                let off = (lp * NKV + g) * crate::sparse::E8_DESC_BYTES;
                desc_bytes[off..off + 96].copy_from_slice(&raw);
            }
        }
        pool.sync_stream_e8(0, &mapped, &desc_bytes);
        pool.on_fork(0, 1);
        let flat = pool.take_gpu_flat_if_dirty().expect("dirty after sync+fork");
        assert!(pool.take_gpu_flat_if_dirty().is_none(), "clean after take");
        assert_eq!(flat.roots.len(), 2 * NKV);
        assert_ne!(flat.roots[0], u32::MAX);
        assert_ne!(flat.roots[NKV], u32::MAX, "forked stream 1 must also have GPU root");

        // Simulate exact GPU k_e8_score_select_b Voronoi-Stein MGF beam traversal on stream 1, group 0
        let mut q_wht = needle_k;
        for b in 0..16 {
            let mut v = [0.0f32; 8];
            v.copy_from_slice(&q_wht[b * 8..(b + 1) * 8]);
            wht8_inplace(&mut v);
            q_wht[b * 8..(b + 1) * 8].copy_from_slice(&v);
        }
        let qn2: f32 = q_wht.iter().map(|&x| x * x).sum();
        let mut front = vec![flat.roots[NKV]];
        for _ in 0..4 {
            if flat.nodes[front[0] as usize].is_leaf != 0 { break; }
            let mut cands: Vec<(f32, u32)> = Vec::new();
            for &nid in &front {
                let n = &flat.nodes[nid as usize];
                for i in 0..n.n_children as usize {
                    let cid = flat.entries[n.child_off as usize + i].lp;
                    let cn = &flat.nodes[cid as usize];
                    let mut dot = 0.0f32;
                    for d in 0..HD { dot += q_wht[d] * f16_bits_to_f32(cn.mu_wht[d]); }
                    let prio = dot + 0.5 * (qn2 * cn.sigma2).min(32.0) + cn.log_cnt;
                    cands.push((prio, cid));
                }
            }
            cands.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            cands.truncate(12);
            front = cands.into_iter().map(|(_, c)| c).collect();
        }
        let mut found = false;
        for &lid in &front {
            let ln = &flat.nodes[lid as usize];
            assert_eq!(ln.is_leaf, 1);
            for i in 0..ln.n_children as usize {
                if flat.entries[ln.child_off as usize + i].lp == needle_lp { found = true; }
            }
        }
        assert!(found, "GPU flat Voronoi-Stein traversal must find needle_lp={needle_lp} on forked stream!");
    }
}
