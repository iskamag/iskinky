//! Offline fit of the latent-step projection `W_a` (SwarmEvolve, arXiv:2611.08483 eq. 2):
//!
//! ```text
//! W_a = W_in^T W_out (W_out^T W_out + rho I)^-1     (d x d, paper's row of eq. 2)
//! gamma = mean_v || W_in[v] ||
//! e = gamma * (W_a h) / || W_a h ||
//! ```
//!
//! With `W_in, W_out` as `[V][d]` row matrices this is the transpose of the least-squares map
//! `M = (W_out^T W_out + rho I)^-1 W_out^T W_in` (`min_M ||W_out M - W_in||`), i.e. `W_a = M^T`.
//! `h` is the LM-head input; `e` lives in the input-embedding space.
//!
//! The Gram matrices are accumulated in blocks of `f32` outer products (bounded f32 error) into
//! `f64` per-thread accumulators; the ridge, Cholesky and solve are all `f64`. `V d^2` is the only
//! expensive step and is split across `threads`.

use std::path::Path;

use crate::gguf::{Gguf, Tensor, T_BF16, T_F16, T_F32, T_Q8_0};

pub const MAGIC: &[u8; 4] = b"WAV1";

pub struct Wa {
    pub d: usize,
    /// mean L2 norm of an input-embedding row
    pub gamma: f32,
    /// ridge actually used (absolute)
    pub rho: f64,
    /// `d x d` row-major; `e = W_a h`, i.e. `e[a] = sum_b w[a*d + b] * h[b]`
    pub w: Vec<f32>,
}

impl Wa {
    pub fn matvec(&self, h: &[f32]) -> Vec<f32> {
        assert_eq!(h.len(), self.d);
        let d = self.d;
        let mut out = vec![0f32; d];
        for a in 0..d {
            let row = &self.w[a * d..(a + 1) * d];
            let mut s = 0f32;
            for b in 0..d { s += row[b] * h[b]; }
            out[a] = s;
        }
        out
    }
    /// the paper's latent vector: `gamma * (W_a h) / ||W_a h||`
    pub fn latent_vec(&self, h: &[f32]) -> Vec<f32> {
        let mut e = self.matvec(h);
        unit_scale(&mut e, self.gamma);
        e
    }
    /// `cos(W_a y, x)`: the held-out check for a vocabulary row `(y = W_out[v], x = W_in[v])`.
    pub fn reproduce_cos(&self, y: &[f32], x: &[f32]) -> f32 {
        assert_eq!(y.len(), self.d);
        assert_eq!(x.len(), self.d);
        let e = self.matvec(y);
        let (mut dot, mut ne, mut nx) = (0f64, 0f64, 0f64);
        for (&a, &b) in e.iter().zip(x) { dot += (a as f64) * (b as f64); ne += (a as f64) * (a as f64); nx += (b as f64) * (b as f64); }
        (dot / (ne.sqrt() * nx.sqrt()).max(1e-30)) as f32
    }
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let mut b = Vec::with_capacity(24 + self.w.len() * 4);
        b.extend_from_slice(MAGIC);
        b.extend_from_slice(&(self.d as u32).to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&self.gamma.to_le_bytes());
        b.extend_from_slice(&self.rho.to_le_bytes());
        for x in &self.w { b.extend_from_slice(&x.to_le_bytes()); }
        std::fs::write(path, b)
    }
    pub fn load(path: &Path) -> std::io::Result<Wa> {
        let b = std::fs::read(path)?;
        assert!(b.len() >= 24 && &b[..4] == MAGIC, "{} is not a W_a file", path.display());
        let d = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
        let gamma = f32::from_le_bytes(b[12..16].try_into().unwrap());
        let rho = f64::from_le_bytes(b[16..24].try_into().unwrap());
        assert_eq!(b.len(), 24 + d * d * 4, "truncated W_a file");
        let mut w = Vec::with_capacity(d * d);
        for c in b[24..].chunks_exact(4) { w.push(f32::from_le_bytes(c.try_into().unwrap())); }
        Ok(Wa { d, gamma, rho, w })
    }
}

fn unit_scale(v: &mut [f32], gamma: f32) {
    let mut ss = 0f64;
    for &x in v.iter() { ss += (x as f64) * (x as f64); }
    let r = if ss > 0.0 { gamma as f64 / ss.sqrt() } else { 0.0 };
    for x in v.iter_mut() { *x = (*x as f64 * r) as f32; }
}

/// Dequantize the first `rows` rows of a `[d, rows]` tensor to f32 row-major.
pub fn dequant_rows(g: &Gguf, t: &Tensor, rows: usize) -> Vec<f32> {
    let d = t.ne[0] as usize;
    assert!(rows <= t.ne[1] as usize, "{}: asked {rows} rows of {}", t.name, t.ne[1]);
    let raw = &g.bytes(t)[..t.row_bytes() as usize * rows];
    let mut out = vec![0f32; d * rows];
    match t.ty {
        T_Q8_0 => {
            let rb = d / 32 * 34;
            for r in 0..rows {
                let src = &raw[r * rb..(r + 1) * rb];
                let dst = &mut out[r * d..(r + 1) * d];
                for blk in 0..d / 32 {
                    let b = &src[blk * 34..blk * 34 + 34];
                    let scale = crate::kvrec::f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                    for i in 0..32 { dst[blk * 32 + i] = scale * b[2 + i] as i8 as f32; }
                }
            }
        }
        T_F32 => {
            for r in 0..rows { for i in 0..d { out[r * d + i] = f32::from_le_bytes(raw[(r * d + i) * 4..][..4].try_into().unwrap()); } }
        }
        T_F16 | T_BF16 => {
            for r in 0..rows {
                for i in 0..d {
                    let h = u16::from_le_bytes([raw[(r * d + i) * 2], raw[(r * d + i) * 2 + 1]]);
                    out[r * d + i] = if t.ty == T_F16 { crate::kvrec::f16_to_f32(h) } else { f32::from_bits((h as u32) << 16) };
                }
            }
        }
        other => panic!("W_a fit: {} has unsupported type {other} (Q8_0, F16, BF16, F32 only)", t.name),
    }
    out
}

/// Output-tile edge for the Gram accumulation. A `T x T` f64 tile stays in L2 while every
/// vocabulary row streams past it, so the `d^2` matrix is touched once per tile instead of once
/// per row (the latter is a ~10 TB memory-bound walk and was 11 minutes on this box).
const TILE: usize = 128;

/// `(G, C)` over all rows, parallel over output tiles; `G = W_out^T W_out`, `C = W_out^T W_in`.
fn grams(win: &[f32], wout: &[f32], n: usize, d: usize, threads: usize)
    -> (Vec<f64>, Vec<f64>, f64) {
    let nt = d.div_ceil(TILE);
    let tiles: Vec<(usize, usize)> = (0..nt).flat_map(|a| (0..nt).map(move |b| (a, b))).collect();
    let gamma: f64 = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads).map(|t| {
            let lo = n * t / threads;
            let hi = n * (t + 1) / threads;
            s.spawn(move || {
                let mut g = 0f64;
                for r in lo..hi { let x = &win[r * d..(r + 1) * d]; g += x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt(); }
                g
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).sum()
    });
    let parts: Vec<(usize, usize, Vec<f64>, Vec<f64>)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads).map(|t| {
            let chunk: Vec<(usize, usize)> = tiles.iter().copied().skip(t).step_by(threads).collect();
            s.spawn(move || {
                let mut out = Vec::with_capacity(chunk.len());
                for (ta, tb) in chunk {
                    let (a0, b0) = (ta * TILE, tb * TILE);
                    let na = (d - a0).min(TILE);
                    let nb = (d - b0).min(TILE);
                    let mut gt = vec![0f64; na * nb];
                    let mut ct = vec![0f64; na * nb];
                    for r in 0..n {
                        let y = &wout[r * d..(r + 1) * d];
                        let x = &win[r * d..(r + 1) * d];
                        for ai in 0..na {
                            let ya = y[a0 + ai] as f64;
                            if ya == 0.0 { continue; }
                            let gr = &mut gt[ai * nb..(ai + 1) * nb];
                            let cr = &mut ct[ai * nb..(ai + 1) * nb];
                            let yb = &y[b0..b0 + nb];
                            let xb = &x[b0..b0 + nb];
                            for bi in 0..nb { gr[bi] += ya * yb[bi] as f64; cr[bi] += ya * xb[bi] as f64; }
                        }
                    }
                    out.push((a0, b0, gt, ct));
                }
                out
            })
        }).collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    let mut g = vec![0f64; d * d];
    let mut c = vec![0f64; d * d];
    for (a0, b0, gt, ct) in parts {
        let na = (d - a0).min(TILE);
        let nb = (d - b0).min(TILE);
        for ai in 0..na { for bi in 0..nb { g[(a0 + ai) * d + b0 + bi] = gt[ai * nb + bi]; c[(a0 + ai) * d + b0 + bi] = ct[ai * nb + bi]; } }
    }
    (g, c, gamma)
}

/// Fit `W_a` from two dequantized `[n][d]` row-major matrices (one row per vocabulary entry).
/// `threads == 0` uses the machine's parallelism.
pub fn fit_from_rows(win: &[f32], wout: &[f32], n: usize, d: usize, rho_rel: f64, threads: usize) -> Wa {
    assert_eq!(win.len(), n * d);
    assert_eq!(wout.len(), n * d);
    let threads = if threads == 0 {
        std::thread::available_parallelism().map(|x| x.get()).unwrap_or(1)
    } else { threads }.clamp(1, 12);
    let (g, c, gamma_sum) = grams(win, wout, n, d, threads);
    finish(g, c, gamma_sum, n, d, rho_rel)
}

/// Fit from a GGUF (`token_embd.weight` = W_in, `output.weight` = W_out), `vocab` rows, CPU.
pub fn fit_gguf(g: &Gguf, vocab: usize, rho_rel: f64, threads: usize) -> Wa {
    let d = g.tensor("token_embd.weight").ne[0] as usize;
    let win = dequant_rows(g, g.tensor("token_embd.weight"), vocab);
    let wout = dequant_rows(g, g.tensor("output.weight"), vocab);
    fit_from_rows(&win, &wout, vocab, d, rho_rel, threads)
}

/// `gamma`, the ridge, and the Cholesky solve, from the two accumulated Grams (f64).
pub fn finish(mut g: Vec<f64>, c: Vec<f64>, gamma_sum: f64, n: usize, d: usize, rho_rel: f64) -> Wa {
    let gamma = gamma_sum / n as f64;
    let mean_diag: f64 = (0..d).map(|i| g[i * d + i]).sum::<f64>() / d as f64;
    let (mut dmin, mut dmax) = (f64::INFINITY, 0f64);
    let (mut amax, mut smax) = (0f64, 0f64);
    for i in 0..d {
        dmin = dmin.min(g[i * d + i]);
        dmax = dmax.max(g[i * d + i]);
        for j in i + 1..d {
            amax = amax.max(g[i * d + j].abs());
            smax = smax.max((g[i * d + j] - g[j * d + i]).abs());
        }
    }
    println!("[swarm-fit] G: diag {dmin:.4e}..{dmax:.4e} mean {mean_diag:.4e}, max |offdiag| {amax:.4e}, max asym {smax:.3e}");
    let rho = rho_rel * mean_diag;
    for i in 0..d { g[i * d + i] += rho; }
    let l = cholesky(g, d);
    let a = solve(&l, c, d);           // A solves (W_out^T W_out + rho I) A = W_out^T W_in
    // the model feeds a column vector: store W_a = A^T (e = A^T h)
    let mut w = vec![0f32; d * d];
    for i in 0..d { for j in 0..d { w[i * d + j] = a[j * d + i] as f32; } }
    Wa { d, gamma: gamma as f32, rho, w }
}

fn cholesky(mut a: Vec<f64>, d: usize) -> Vec<f64> {
    for j in 0..d {
        let mut s = a[j * d + j];
        for k in 0..j { s -= a[j * d + k] * a[j * d + k]; }
        assert!(s > 0.0, "W_a fit: Gram is not positive definite at {j} (raise rho)");
        let ljj = s.sqrt();
        a[j * d + j] = ljj;
        for i in j + 1..d {
            let mut s = a[i * d + j];
            for k in 0..j { s -= a[i * d + k] * a[j * d + k]; }
            a[i * d + j] = s / ljj;
        }
    }
    for i in 0..d { for j in i + 1..d { a[i * d + j] = 0.0; } }
    a
}

/// Solve `L L^T X = C` for `X` (`C` is `d x d` row-major, destroyed).
fn solve(l: &[f64], mut c: Vec<f64>, d: usize) -> Vec<f64> {
    for row in 0..d {
        let li = &l[row * d..(row + 1) * d];
        for col in 0..d {
            let mut s = c[row * d + col];
            for k in 0..row { s -= li[k] * c[k * d + col]; }
            c[row * d + col] = s / li[row];
        }
    }
    for row in (0..d).rev() {
        for col in 0..d {
            let mut s = c[row * d + col];
            for k in row + 1..d { s -= l[k * d + row] * c[k * d + col]; }
            c[row * d + col] = s / l[row * d + row];
        }
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(s: &mut u64) -> f32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*s >> 33) as f32 / (1u64 << 31) as f32) - 0.5
    }

    /// With `W_out == W_in`, `W_a` is the ridge-regularized identity on the row space.
    #[test]
    fn ridge_identity_reproduces_rows() {
        let (n, d) = (48usize, 6usize);
        let mut s = 7u64;
        let w: Vec<f32> = (0..n * d).map(|_| lcg(&mut s)).collect();
        let wa = fit_from_rows(&w, &w, n, d, 1e-9, 2);
        assert_eq!(wa.d, d);
        for r in 0..n {
            let c = wa.reproduce_cos(&w[r * d..(r + 1) * d], &w[r * d..(r + 1) * d]);
            assert!(c > 0.999, "row {r}: cos {c}");
        }
        let mut h = vec![0f32; d];
        for a in 0..d { h[a] = lcg(&mut s); }
        let e = wa.latent_vec(&h);
        let nrm: f32 = e.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((nrm - wa.gamma).abs() < 1e-5, "unit norm rescaled by gamma");
    }

    #[test]
    fn rank_deficient_is_finite() {
        let (n, d) = (16usize, 5usize);
        let mut s = 11u64;
        let base: Vec<f32> = (0..d).map(|_| lcg(&mut s)).collect();
        let mut wout = Vec::new();
        for r in 0..n { let k = r as f32 * 0.1; for i in 0..d { wout.push(base[i] * k); } }
        let win: Vec<f32> = (0..n * d).map(|_| lcg(&mut s)).collect();
        let wa = fit_from_rows(&win, &wout, n, d, 1e-3, 2);
        assert!(wa.w.iter().all(|x| x.is_finite()));
    }

    /// `W_out = W_in R` with `R` invertible: the least-squares map must be `R^-1`, i.e. applying the
    /// fitted matrix to `W_out[v]` returns `W_in[v]`. Locks the row/column convention.
    #[test]
    fn orientation_maps_output_back_to_input() {
        let (n, d) = (40usize, 4usize);
        let mut s = 3u64;
        let win: Vec<f32> = (0..n * d).map(|_| lcg(&mut s)).collect();
        let mut r = vec![0f32; d * d];
        for i in 0..d { for j in 0..d { r[i * d + j] = if i == j { 1.5 } else { 0.1 * (i + 1) as f32 }; } }
        let mut wout = vec![0f32; n * d];
        for v in 0..n { for i in 0..d { for j in 0..d { wout[v * d + i] += win[v * d + j] * r[j * d + i]; } } }
        let wa = fit_from_rows(&win, &wout, n, d, 1e-9, 4);
        for v in 0..n {
            let c = wa.reproduce_cos(&wout[v * d..(v + 1) * d], &win[v * d..(v + 1) * d]);
            assert!(c > 0.999, "row {v}: cos {c}");
        }
    }

    /// `threads` splits the vocabulary without changing the fit.
    #[test]
    fn threads_do_not_change_the_fit() {
        let (n, d) = (64usize, 6usize);
        let mut s = 5u64;
        let win: Vec<f32> = (0..n * d).map(|_| lcg(&mut s)).collect();
        let wout: Vec<f32> = (0..n * d).map(|_| lcg(&mut s)).collect();
        let a = fit_from_rows(&win, &wout, n, d, 1e-4, 1);
        let b = fit_from_rows(&win, &wout, n, d, 1e-4, 4);
        for (x, y) in a.w.iter().zip(&b.w) { assert!((x - y).abs() <= 1e-5 * x.abs().max(1.0), "{x} vs {y}"); }
        assert!((a.gamma - b.gamma).abs() < 1e-6);
    }

    #[test]
    fn save_load_roundtrip() {
        let wa = Wa { d: 3, gamma: 1.25, rho: 0.5, w: (0..9).map(|i| i as f32).collect() };
        let p = std::env::temp_dir().join("wa_roundtrip.bin");
        wa.save(&p).unwrap();
        let got = Wa::load(&p).unwrap();
        assert_eq!((got.d, got.gamma, got.rho), (wa.d, wa.gamma, wa.rho));
        assert_eq!(got.w, wa.w);
        let _ = std::fs::remove_file(p);
    }
}

/// Dequantize one row of `[d, rows]` to f32.
pub fn dequant_row(g: &Gguf, t: &crate::gguf::Tensor, row: u32) -> Vec<f32> {
    let d = t.ne[0] as usize;
    assert!((row as usize) < t.ne[1] as usize, "{}: row {row} of {}", t.name, t.ne[1]);
    let rb = t.row_bytes() as usize;
    let raw = g.read_range_bytes(t.file_off + row as u64 * rb as u64, rb);
    let mut out = vec![0f32; d];
    match t.ty {
        T_Q8_0 => {
            for blk in 0..d / 32 {
                let b = &raw[blk * 34..blk * 34 + 34];
                let scale = crate::kvrec::f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                for i in 0..32 { out[blk * 32 + i] = scale * b[2 + i] as i8 as f32; }
            }
        }
        T_F32 => for i in 0..d { out[i] = f32::from_le_bytes(raw[i * 4..][..4].try_into().unwrap()); },
        T_F16 | T_BF16 => for i in 0..d {
            let h = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
            out[i] = if t.ty == T_F16 { crate::kvrec::f16_to_f32(h) } else { f32::from_bits((h as u32) << 16) };
        },
        other => panic!("{}: unsupported type {other}", t.name),
    }
    out
}
