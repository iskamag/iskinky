//! CPU sampler over the GPU logits: softcap -> top-k -> temperature -> top-p -> draw.

pub struct Sampler {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub softcap: f32,
    state: u64,
    /// a draw `sample` takes instead of the next RNG value (0 = use the RNG)
    forced_u: f32,
    cand: Vec<(f32, u32)>,
}

impl Sampler {
    pub fn new(temp: f32, top_k: usize, top_p: f32, softcap: f32, seed: u64) -> Sampler {
        Sampler { temp, top_k: top_k.max(1), top_p, softcap, state: seed ^ 0x9E37_79B9_7F4A_7C15, forced_u: 0.0, cand: Vec::with_capacity(256) }
    }

    pub fn greedy(&self) -> bool { self.temp <= 0.0 }
    /// An independent copy of this run's state, for a replay that must not advance this sampler.
    pub fn fork(&self) -> Sampler {
        Sampler { forced_u: self.forced_u, cand: Vec::with_capacity(256), ..*self }
    }
    /// Draw as if the run had this temperature (state and forced draw untouched).
    pub fn at_temp(&mut self, temp: f32) { self.temp = temp; }
    /// Consume `u` as the next `sample` draw, then go back to the RNG (0 hands the choice back).
    pub fn force_u(&mut self, u: f32) { self.forced_u = u; }

    fn next_f32(&mut self) -> f32 {
        // splitmix64
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn next_u01(&mut self) -> f64 {
        self.next_f32() as f64
    }

    fn collect_topk(&mut self, logits: &[f32]) {
        let k = self.top_k.min(logits.len());
        self.cand.clear();
        let mut floor = f32::NEG_INFINITY;
        for (i, &x) in logits.iter().enumerate() {
            if x <= floor && self.cand.len() == k { continue; }
            if self.cand.len() < k {
                self.cand.push((x, i as u32));
                if self.cand.len() == k { floor = self.cand.iter().map(|c| c.0).fold(f32::INFINITY, f32::min); }
            } else {
                let j = self.cand.iter().position(|c| c.0 == floor).unwrap();
                self.cand[j] = (x, i as u32);
                floor = self.cand.iter().map(|c| c.0).fold(f32::INFINITY, f32::min);
            }
        }
        self.cand.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    }

    /// Exact post-(softcap, top-k, temp, top-p) normalized distribution `p(id)` from pre-sorted
    /// descending `(logit, token_id)` top-K candidates (e.g., GPU `k_topk_logits_b` output).
    pub fn probs_from_topk(&self, topk: &[(f32, u32)]) -> Vec<(u32, f32)> {
        let k = self.top_k.min(topk.len());
        if k == 0 { return Vec::new(); }
        let c = self.softcap;
        let t = self.temp;
        let mut p: Vec<f32> = Vec::with_capacity(k);
        let mut m = f32::NEG_INFINITY;
        for &(x, _) in &topk[..k] {
            let s = (if c > 0.0 { c * (x / c).tanh() } else { x }) / t;
            if s > m { m = s; }
            p.push(s);
        }
        let mut sum = 0.0f32;
        for v in p.iter_mut() { *v = (*v - m).exp(); sum += *v; }
        for v in p.iter_mut() { *v /= sum; }
        let mut cum = 0.0f32;
        let mut n = p.len();
        for (i, &v) in p.iter().enumerate() { cum += v; if cum >= self.top_p { n = i + 1; break; } }
        let total: f32 = p[..n].iter().sum();
        let inv = if total > 0.0 { 1.0 / total } else { 1.0 };
        (0..n).map(|i| (topk[i].1, p[i] * inv)).collect()
    }

    /// Sample one token from pre-sorted descending `(logit, token_id)` top-K candidates,
    /// bit-identical to `sample(&logits)` when `topk` holds the exact top `self.top_k` entries.
    pub fn sample_from_topk(&mut self, topk: &[(f32, u32)]) -> u32 {
        let k = self.top_k.min(topk.len());
        if k == 0 { return 0; }
        if self.temp <= 0.0 || k == 1 { return topk[0].1; }
        let c = self.softcap;
        let t = self.temp;
        let mut p: Vec<f32> = Vec::with_capacity(k);
        let mut m = f32::NEG_INFINITY;
        for &(x, _) in &topk[..k] {
            let s = (if c > 0.0 { c * (x / c).tanh() } else { x }) / t;
            if s > m { m = s; }
            p.push(s);
        }
        let mut sum = 0.0f32;
        for v in p.iter_mut() { *v = (*v - m).exp(); sum += *v; }
        for v in p.iter_mut() { *v /= sum; }
        let mut cum = 0.0f32;
        let mut n = p.len();
        for (i, &v) in p.iter().enumerate() { cum += v; if cum >= self.top_p { n = i + 1; break; } }
        let total: f32 = p[..n].iter().sum();
        let mut r = if self.forced_u > 0.0 { std::mem::take(&mut self.forced_u) } else { self.next_f32() } * total;
        for i in 0..n { r -= p[i]; if r <= 0.0 { return topk[i].1; } }
        topk[n - 1].1
    }

    /// Exact post-(softcap, top-k, temp, top-p) normalized distribution `p(id)` for rejection sampling.
    pub fn probs(&mut self, logits: &[f32]) -> Vec<(u32, f32)> {
        self.collect_topk(logits);
        self.probs_from_topk(&self.cand)
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        self.collect_topk(logits);
        let cand = std::mem::take(&mut self.cand);
        let tok = self.sample_from_topk(&cand);
        self.cand = cand;
        tok
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topk_probs_and_sample_match_full_logits_bit_exact() {
        let mut logits = vec![-5.0f32; 4096];
        for i in 0..4096 {
            logits[i] = ((i * 73 % 997) as f32 - 500.0) * 0.03;
        }
        // Inject exact bit-equal ties near the top to test lowest-index tie-break.
        logits[100] = 14.5;
        logits[250] = 14.5;
        logits[42] = 14.5;
        let mut topk: Vec<(f32, u32)> = logits.iter().enumerate().map(|(i, &v)| (v, i as u32)).collect();
        topk.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        topk.truncate(40);

        let mut s_full = Sampler::new(0.7, 40, 0.9, 30.0, 12345);
        let mut s_topk = Sampler::new(0.7, 40, 0.9, 30.0, 12345);
        assert_eq!(s_full.probs(&logits), s_topk.probs_from_topk(&topk));
        for _ in 0..32 {
            assert_eq!(s_full.sample(&logits), s_topk.sample_from_topk(&topk));
        }
    }
}
