//! The latent step's input vector and the three candidate injection arms.
//!
//! `k_embed_override` writes verbatim into the activation the layers consume, replacing
//! `RMSNorm_w(embd)`. The paper's `e` lives in the raw input-embedding space (norm `gamma`), while
//! the layers expect a normed vector, so which arm is fed back is a measurement, not a derivation:
//!
//! - `NormTok` (paper-faithful): `RMSNorm_{token_embd_norm}(gamma * W_a h / ||W_a h||)`
//! - `Hidden`: `h` itself (`ar.fout`, what the LM head reads)
//! - `Raw`: `gamma * W_a h / ||W_a h||` with no norm

use super::fit::Wa;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Inject { NormTok, Hidden, Raw, Soft }

impl Inject {
    pub fn parse(s: &str) -> Option<Inject> {
        match s.to_ascii_lowercase().as_str() {
            "norm" | "normtok" | "a" => Some(Inject::NormTok),
            "hidden" | "fout" | "b" => Some(Inject::Hidden),
            "raw" | "c" => Some(Inject::Raw),
            "soft" | "d" => Some(Inject::Soft),
            _ => None,
        }
    }
    pub fn label(&self) -> &'static str {
        match self { Inject::NormTok => "norm_tok", Inject::Hidden => "hidden", Inject::Raw => "raw", Inject::Soft => "soft" }
    }
}

/// `RMSNorm_w(x)` exactly as `k_embed` computes it: `x_i * w_i * rsqrt(mean(x^2) + eps)`.
pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), w.len());
    let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let r = (1.0 / (ss / x.len() as f64 + eps as f64).sqrt()) as f32;
    x.iter().zip(w).map(|(&a, &b)| a * r * b).collect()
}

pub fn latent_input(wa: Option<&Wa>, h: &[f32], inject: Inject, norm_w: &[f32], eps: f32) -> Vec<f32> {
    if inject == Inject::Hidden { return h.to_vec(); }
    assert!(inject != Inject::Soft, "Soft injection is distribution-driven; use soft_input");
    let wa = wa.expect("the NormTok/Raw injection arms need a fitted W_a");
    let e = wa.latent_vec(h);
    match inject {
        Inject::NormTok => rmsnorm(&e, norm_w, eps),
        Inject::Raw => e,
        Inject::Hidden | Inject::Soft => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmsnorm_matches_the_kernel_formula() {
        let x = [3.0f32, 4.0, 0.0, 0.0];
        let w = [1.0f32, 2.0, 1.0, 1.0];
        let y = rmsnorm(&x, &w, 0.0);
        // mean(x^2) = 25/4, r = 2/5
        assert!((y[0] - 1.2).abs() < 1e-6);
        assert!((y[1] - 3.2).abs() < 1e-6);
        assert_eq!(y[2], 0.0);
    }

    #[test]
    fn hidden_arm_passes_through() {
        let h = vec![0.1f32; 8];
        assert_eq!(latent_input(None, &h, Inject::Hidden, &[], 1e-6), h);
    }
}

/// The soft latent step's parameters (see the latent-step report): mix the model's own next-token
/// distribution in the normed embedding dictionary, then rescale to the mean embedding norm.
#[derive(Clone, Copy, Debug)]
pub struct SoftCfg {
    pub top_k: usize,
    pub temp: f32,
    pub target_norm: f32,
    /// blend fraction of the uncentred ridge output (`0` = pure soft embedding)
    pub ridge_blend: f32,
}

impl Default for SoftCfg { fn default() -> Self { SoftCfg { top_k: 256, temp: 2.0, target_norm: 44.98, ridge_blend: 0.0 } } }

/// Top-k of `softmax(softcap(logits)/temp)`, descending.
pub fn topk_soft(logits: &[f32], softcap: f32, temp: f32, k: usize) -> Vec<(u32, f32)> {
    let sc = |x: f32| if softcap > 0.0 { (x / softcap).tanh() * softcap } else { x };
    let mut m = f32::NEG_INFINITY;
    for &x in logits { m = m.max(sc(x) / temp); }
    let mut p: Vec<(u32, f32)> = logits.iter().enumerate()
        .map(|(i, &x)| (i as u32, (sc(x) / temp - m).exp()))
        .collect();
    let sum: f64 = p.iter().map(|x| x.1 as f64).sum();
    for x in &mut p { x.1 = (x.1 as f64 / sum.max(1e-30)) as f32; }
    let k = k.min(p.len());
    if k < p.len() {
        p.select_nth_unstable_by(k - 1, |a, b| b.1.partial_cmp(&a.1).unwrap());
        p.truncate(k);
    }
    p.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    p
}

/// `e = Σ w_v RMSNorm_{tok_norm}(token_embd[v])`, optionally blended with `W_a h`, rescaled.
pub fn soft_input(eng: &crate::engine::Engine, top: &[(u32, f32)], h: &[f32], wa: Option<&Wa>,
                  norm_w: &[f32], eps: f32, cfg: &SoftCfg) -> Vec<f32> {
    let d = norm_w.len();
    assert!(!top.is_empty());
    let mut e = vec![0f32; d];
    for &(id, w) in top {
        let row = eng.token_embd_row(id);
        let n = rmsnorm(&row, norm_w, eps);
        for (a, b) in e.iter_mut().zip(&n) { *a += w * b; }
    }
    if cfg.ridge_blend > 0.0 {
        if let Some(wa) = wa {
            let mut hard = wa.latent_vec(h);
            let mut soft = e.clone();
            let ns: f32 = soft.iter().map(|x| x * x).sum::<f32>().sqrt();
            let nh: f32 = hard.iter().map(|x| x * x).sum::<f32>().sqrt();
            if ns > 0.0 { for x in &mut soft { *x /= ns; } }
            if nh > 0.0 { for x in &mut hard { *x /= nh; } }
            let b = cfg.ridge_blend.clamp(0.0, 1.0);
            for i in 0..d { e[i] = (1.0 - b) * soft[i] + b * hard[i]; }
        }
    }
    let n: f32 = e.iter().map(|x| x * x).sum::<f32>().sqrt();
    let r = if n > 0.0 { cfg.target_norm / n } else { 0.0 };
    for x in &mut e { *x *= r; }
    e
}
