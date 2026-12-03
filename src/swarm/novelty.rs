//! The swarm's novelty filter (SwarmEvolve eqs. 4-5): keep a maximally diverse subset of the
//! agents by greedy farthest-point sampling in cosine distance.
//!
//! `h̄_j` is the mean hidden state of agent `j` over its latent steps. The swarm mean `mu` is
//! subtracted, every agent is unit-normalised, the seed is the agent closest to `mu` (the most
//! typical one), and each next pick maximises its minimum cosine distance to the kept set.

/// Column-wise mean of `steps` vectors (all the same length).
pub fn mean_hidden(steps: &[Vec<f32>]) -> Vec<f32> {
    assert!(!steps.is_empty(), "an agent has at least one hidden state");
    let d = steps[0].len();
    let mut m = vec![0f64; d];
    for h in steps {
        assert_eq!(h.len(), d);
        for (a, &b) in m.iter_mut().zip(h) { *a += b as f64; }
    }
    let n = steps.len() as f64;
    m.into_iter().map(|x| (x / n) as f32).collect()
}

pub fn centroid(means: &[Vec<f32>]) -> Vec<f32> {
    mean_hidden(means)
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0f64;
    for (&x, &y) in a.iter().zip(b) { s += (x as f64) * (y as f64); }
    s as f32
}

pub fn norm(a: &[f32]) -> f32 { dot(a, a).max(0.0).sqrt() }

/// `(h̄_j - mu)` for every agent, not yet normalised.
pub fn centred(means: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let mu = centroid(means);
    means.iter().map(|m| m.iter().zip(&mu).map(|(&a, &b)| a - b).collect()).collect()
}

pub fn unitise(v: &[f32]) -> Vec<f32> {
    let n = norm(v);
    if n > 0.0 { v.iter().map(|&x| x / n).collect() } else { vec![0.0; v.len()] }
}

/// Keep `k` of `n` agents. Returns the agent indices in selection order (seed first).
/// `k == 0` or `k >= n` keeps every agent in index order. Ties break on the lower index.
pub fn select(means: &[Vec<f32>], k: usize) -> Vec<usize> {
    let n = means.len();
    assert!(n > 0);
    if k == 0 || k >= n { return (0..n).collect(); }
    let c = centred(means);
    let z: Vec<Vec<f32>> = c.iter().map(|v| unitise(v)).collect();
    // seed: closest to the swarm mean
    let mut seed = 0usize;
    let mut best = f32::INFINITY;
    for (j, v) in c.iter().enumerate() {
        let d = norm(v);
        if d < best { best = d; seed = j; }
    }
    let mut kept = vec![seed];
    let mut mindist = vec![f32::INFINITY; n];
    for j in 0..n { mindist[j] = 1.0 - dot(&z[j], &z[seed]); }
    mindist[seed] = f32::NEG_INFINITY;
    while kept.len() < k {
        let mut pick = usize::MAX;
        let mut best = f32::NEG_INFINITY;
        for j in 0..n {
            if mindist[j] > best { best = mindist[j]; pick = j; }
        }
        assert!(pick != usize::MAX, "FPS ran out of candidates");
        kept.push(pick);
        mindist[pick] = f32::NEG_INFINITY;
        for j in 0..n {
            let d = 1.0 - dot(&z[j], &z[pick]);
            if d < mindist[j] { mindist[j] = d; }
        }
    }
    kept
}

/// Mean pairwise cosine distance over `idx` (E4's diversity statistic).
pub fn diversity(means: &[Vec<f32>], idx: &[usize]) -> f32 {
    if idx.len() < 2 { return 0.0; }
    let c = centred(means);
    let z: Vec<Vec<f32>> = c.iter().map(|v| unitise(v)).collect();
    let mut s = 0f64;
    let mut n = 0usize;
    for a in 0..idx.len() {
        for b in a + 1..idx.len() {
            s += 1.0 - dot(&z[idx[a]], &z[idx[b]]) as f64;
            n += 1;
        }
    }
    (s / n as f64) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pts() -> Vec<Vec<f32>> {
        // two tight clusters plus two outliers in 2-d
        vec![
            vec![1.0, 0.0], vec![1.0, 0.01], vec![1.0, -0.01], vec![0.0, 1.0],
            vec![0.0, 1.01], vec![-1.0, -1.0], vec![0.9, 0.9],
        ]
    }

    /// Reference implementation: the same greedy max-min rule, but re-deriving every candidate's
    /// minimum distance from the kept set on each round (no incremental bookkeeping to share bugs
    /// with `select`).
    fn reference_select(means: &[Vec<f32>], k: usize) -> Vec<usize> {
        let c = centred(means);
        let z: Vec<Vec<f32>> = c.iter().map(|v| unitise(v)).collect();
        let seed = (0..means.len()).min_by(|&a, &b| norm(&c[a]).partial_cmp(&norm(&c[b])).unwrap()).unwrap();
        let mut kept = vec![seed];
        while kept.len() < k {
            let mut pick = usize::MAX;
            let mut best = f32::NEG_INFINITY;
            for j in 0..z.len() {
                if kept.contains(&j) { continue; }
                let mut m = f32::INFINITY;
                for &i in &kept { m = m.min(1.0 - dot(&z[j], &z[i])); }
                if m > best { best = m; pick = j; }
            }
            kept.push(pick);
        }
        kept
    }

    fn min_pair(means: &[Vec<f32>], idx: &[usize]) -> f32 {
        let c = centred(means);
        let z: Vec<Vec<f32>> = c.iter().map(|v| unitise(v)).collect();
        let mut m = f32::INFINITY;
        for a in 0..idx.len() { for b in a + 1..idx.len() { m = m.min(1.0 - dot(&z[idx[a]], &z[idx[b]])); } }
        m
    }

    #[test]
    fn fps_matches_brute_force_min_distance() {
        let m = pts();
        for k in 2..=5 {
            let kept = select(&m, k);
            let seed = (0..m.len()).min_by(|&a, &b| norm(&centred(&m)[a]).partial_cmp(&norm(&centred(&m)[b])).unwrap()).unwrap();
            assert_eq!(kept[0], seed, "seed must be the most typical agent");
            assert_eq!(kept, reference_select(&m, k), "k={k}");
            assert!(min_pair(&m, &kept) > 0.0, "k={k}: kept set is degenerate");
        }
    }

    #[test]
    fn fps_beats_random_diversity() {
        let m = pts();
        let kept = select(&m, 4);
        let random = [0usize, 1, 2, 3];
        assert!(diversity(&m, &kept) > diversity(&m, &random));
    }

    #[test]
    fn keep_all_and_none() {
        let m = pts();
        assert_eq!(select(&m, 0), (0..m.len()).collect::<Vec<_>>());
        assert_eq!(select(&m, 99), (0..m.len()).collect::<Vec<_>>());
    }

    #[test]
    fn identical_agents_are_still_enumerable() {
        let m = vec![vec![1.0f32, 2.0]; 5];
        let kept = select(&m, 3);
        assert_eq!(kept.len(), 3);
        assert_eq!(kept[0], 0);
    }
}
