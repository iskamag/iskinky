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

/// How the swarm picks which agents reach the bus. `Fps` is the paper's novelty filter; the rest are
/// controls for "does novelty predict anything, or only diversity?".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Select { Fps, Random, Last, Mean, Kmeans }

impl Select {
    pub fn parse(s: &str) -> Option<Select> {
        match s.to_ascii_lowercase().as_str() {
            "fps" | "novelty" => Some(Select::Fps),
            "random" => Some(Select::Random),
            "last" => Some(Select::Last),
            "mean" => Some(Select::Mean),
            "kmeans" => Some(Select::Kmeans),
            _ => None,
        }
    }
    pub fn label(&self) -> &'static str {
        match self { Select::Fps => "fps", Select::Random => "random", Select::Last => "last",
                     Select::Mean => "mean", Select::Kmeans => "kmeans" }
    }
}

fn xorshift(mut x: u64) -> u64 { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x }

/// `select` with an explicit strategy. `last[j]` is agent `j`'s final latent hidden (for `Last`).
pub fn select_by(means: &[Vec<f32>], last: &[Vec<f32>], k: usize, method: Select, seed: u64) -> Vec<usize> {
    let n = means.len();
    assert!(n > 0);
    if k == 0 || k >= n { return (0..n).collect(); }
    match method {
        Select::Fps => select(means, k),
        Select::Last => {
            let last: Vec<Vec<f32>> = if last.len() == n { last.to_vec() } else { means.to_vec() };
            select(&last, k)
        }
        Select::Random => {
            let mut idx: Vec<usize> = (0..n).collect();
            let mut st = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            for i in (1..n).rev() {
                st = xorshift(st);
                idx.swap(i, (st % (i as u64 + 1)) as usize);
            }
            idx.truncate(k);
            idx.sort_unstable();
            idx
        }
        Select::Mean => {
            let mu = centroid(means);
            let mut order: Vec<(usize, f32)> = (0..n)
                .map(|j| (j, 1.0 - dot(&unitise(&means[j]), &unitise(&mu))))
                .collect();
            order.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap().then(a.0.cmp(&b.0)));
            order.into_iter().take(k).map(|x| x.0).collect()
        }
        Select::Kmeans => kmeans_agents(means, k),
    }
}

/// k-means++ seeding on the mean hiddens, one Lloyd round, then the agent closest to each centre.
pub fn kmeans_agents(means: &[Vec<f32>], k: usize) -> Vec<usize> {
    let n = means.len();
    let z: Vec<Vec<f32>> = means.iter().map(|v| unitise(v)).collect();
    let mut centres: Vec<Vec<f32>> = vec![z[0].clone()];
    let mut st = 0x1234_5678_9abc_def0u64;
    while centres.len() < k {
        st = xorshift(st);
        let d: Vec<f32> = z.iter().map(|v| 1.0 - centres.iter().map(|c| dot(v, c)).fold(f32::NEG_INFINITY, f32::max)).collect();
        let sum: f64 = d.iter().map(|&x| x.max(0.0) as f64).sum();
        let mut pick = 0usize;
        if sum <= 0.0 {
            pick = (0..n).find(|&j| !centres.iter().any(|c| *c == z[j])).unwrap_or(0);
        } else {
            let mut r = (st >> 11) as f64 / (1u64 << 53) as f64 * sum;
            for (j, &dj) in d.iter().enumerate() {
                r -= dj.max(0.0) as f64;
                if r <= 0.0 { pick = j; break; }
            }
        }
        centres.push(z[pick].clone());
    }
    for _ in 0..4 {
        let mut sums = vec![vec![0f64; z[0].len()]; k];
        let mut counts = vec![0usize; k];
        for v in &z {
            let mut best = (0usize, f32::NEG_INFINITY);
            for (ci, c) in centres.iter().enumerate() {
                let d = dot(v, c);
                if d > best.1 { best = (ci, d); }
            }
            counts[best.0] += 1;
            for (a, &b) in sums[best.0].iter_mut().zip(v) { *a += b as f64; }
        }
        for ci in 0..k {
            if counts[ci] > 0 {
                centres[ci] = sums[ci].iter().map(|&x| (x / counts[ci] as f64) as f32).collect();
            }
        }
    }
    let mut kept: Vec<usize> = Vec::with_capacity(k);
    for c in &centres {
        let j = (0..n).filter(|j| !kept.contains(j))
            .max_by(|&a, &b| dot(&z[a], c).partial_cmp(&dot(&z[b], c)).unwrap())
            .unwrap_or(0);
        kept.push(j);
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
    fn strategies_are_valid_and_deterministic() {
        let m = pts();
        let last = m.iter().map(|v| vec![v[1], v[0]]).collect::<Vec<_>>();
        for method in [Select::Fps, Select::Random, Select::Last, Select::Mean, Select::Kmeans] {
            let a = select_by(&m, &last, 3, method, 7);
            let b = select_by(&m, &last, 3, method, 7);
            assert_eq!(a, b, "{method:?} not deterministic");
            assert_eq!(a.len(), 3);
            let mut u = a.clone(); u.sort_unstable(); u.dedup();
            assert_eq!(u.len(), 3, "{method:?} repeated an agent");
        }
        assert_eq!(select_by(&m, &last, 1, Select::Mean, 0).len(), 1);
        assert_ne!(select_by(&m, &last, 3, Select::Random, 1), select_by(&m, &last, 3, Select::Random, 2));
    }

    #[test]
    fn identical_agents_are_still_enumerable() {
        let m = vec![vec![1.0f32, 2.0]; 5];
        let kept = select(&m, 3);
        assert_eq!(kept.len(), 3);
        assert_eq!(kept[0], 0);
    }
}
