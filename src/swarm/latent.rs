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
pub enum Inject { NormTok, Hidden, Raw }

impl Inject {
    pub fn parse(s: &str) -> Option<Inject> {
        match s.to_ascii_lowercase().as_str() {
            "norm" | "normtok" | "a" => Some(Inject::NormTok),
            "hidden" | "fout" | "b" => Some(Inject::Hidden),
            "raw" | "c" => Some(Inject::Raw),
            _ => None,
        }
    }
    pub fn label(&self) -> &'static str {
        match self { Inject::NormTok => "norm_tok", Inject::Hidden => "hidden", Inject::Raw => "raw" }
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
    let wa = wa.expect("the NormTok/Raw injection arms need a fitted W_a");
    let e = wa.latent_vec(h);
    match inject {
        Inject::NormTok => rmsnorm(&e, norm_w, eps),
        Inject::Raw => e,
        Inject::Hidden => unreachable!(),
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
