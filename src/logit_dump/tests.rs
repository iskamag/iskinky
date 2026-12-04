//! `logit_dump` behaviour: the host reduction the kernel mirrors, the row the kernel writes, and
//! the JSONL line (append-only schema).
use super::*;

/// Logits with a known answer: `top` at `1.0`, every other token at `0.0`.
fn flat(n: usize, top: &[usize]) -> Vec<f32> {
    let mut v = vec![0.0f32; n];
    for &i in top { v[i] = 1.0; }
    v
}

/// The top-k is 32 unless a test opened the sink with something else (one sink per process).
fn k() -> usize { if enabled() { top_k() } else { 32 } }

#[test]
fn summarize_matches_the_closed_form() {
    let mut lg = flat(1000, &[7]);
    lg[7] = 2.0;
    // three-way: 2.0, 1.0 and 998 zeros
    let mut lg3 = lg;
    lg3[9] = 1.0;
    let f = summarize(5, 3, 7, &lg3, 0.0).unwrap();
    let (a, b, c) = ((2.0f32).exp(), 1.0f32.exp(), 1.0f32);
    let z = a + b + 998.0 * c;
    assert!((f.lse - z.ln()).abs() < 1e-4, "lse {} vs {}", f.lse, z.ln());
    let h = (a * (a / z).ln() + b * (b / z).ln() + 998.0 * c * (c / z).ln()) / z;
    assert!((f.h + h).abs() < 1e-3, "h {} vs {}", f.h, -h);
    assert_eq!(f.pos, 5);
    assert_eq!(f.seq, 3);
    assert_eq!(f.tok, 7);
    assert!((f.lp - (2.0 - z.ln())).abs() < 1e-4);
    assert_eq!(f.topk[0].0, 7);
    assert_eq!(f.topk[1].0, 9);
    // the remaining top-k entries are the tied zeros, in ascending id order
    let zeros: Vec<u32> = (0..1000u32).filter(|i| *i != 7 && *i != 9).take(k() - 2).collect();
    assert_eq!(&f.topk[2..].iter().map(|e| e.0).collect::<Vec<_>>(), &zeros);
}

#[test]
fn softcap_is_applied_but_keeps_the_ranking() {
    let lg = flat(64, &[5, 6]);
    let off = summarize(0, 0, 5, &lg, 0.0).unwrap();
    // 0.5 * tanh(1.0 / 0.5) is not 1.0, but the pair still ranks above everything else
    let on = summarize(0, 0, 5, &lg, 0.5).unwrap();
    assert_eq!(&off.topk[..3].iter().map(|e| e.0).collect::<Vec<_>>(), &[5, 6, 0]);
    assert_eq!(&on.topk[..3].iter().map(|e| e.0).collect::<Vec<_>>(), &[5, 6, 0]);
    // capping 1.0 with c = 0.5: 0.5 * tanh(2)
    let lg2 = flat(64, &[5]);
    let capped = summarize(0, 0, 5, &lg2, 0.5).unwrap();
    let z = (0.5 * 2.0f32.tanh()).exp() + 63.0;
    assert!((capped.lse - z.ln()).abs() < 1e-5);
}

#[test]
fn a_row_without_finite_values_is_dropped() {
    assert!(summarize(0, 0, 0, &[], 0.0).is_none());
    assert!(summarize(0, 0, 0, &[f32::NAN, f32::NAN], 0.0).is_none());
    assert!(summarize(0, 0, 0, &[f32::NEG_INFINITY; 4], 0.0).is_none());
}

#[test]
fn a_large_negative_row_does_not_exp_underflow_to_zero_mass() {
    let lg: Vec<f32> = (0..4096).map(|i| -1e30 + (i % 7) as f32).collect();
    let f = summarize(0, 1, 3, &lg, 0.0).unwrap();
    assert!(f.lse.is_finite(), "lse {}", f.lse);
    assert!(f.h.is_finite(), "h {}", f.h);
    assert!(f.lp.is_finite());
}

/// The `k_logit_stats` row a saturated (one-hot) row produces: the maximum ties are split into the
/// strictly-greater pass and the equal pass, so this is the shape `read_row` must accept.
#[test]
fn read_row_round_trips_the_kernel_layout() {
    let k = 3;
    let row = [
        -0.7f32, 8.25, -0.75, k as f32, // lse, h, chosen, k
        -0.05, 5.0, -0.10, 9.0, -0.12, f32::INFINITY, // (logp, id) pairs, absent entries id +inf
    ];
    let f = read_row(&row, 11, 2, 5).unwrap();
    assert_eq!(row_floats(k), 9);
    assert_eq!((f.pos, f.seq, f.tok), (11, 2, 5));
    assert_eq!(f.lse, -0.7);
    assert_eq!(f.h, 8.25);
    assert_eq!(f.lp, -0.75);
    assert_eq!(f.topk, &[(5, -0.05), (9, -0.10)], "the absent slot is dropped");
    assert!(read_row(&row[..5], 0, 0, 0).is_none(), "a truncated row is rejected");
}

/// Every line the dump writes keeps the established field order and appends `seq` last.
#[test]
fn the_line_is_backward_compatible() {
    let f = StepLogprobs { pos: 40, seq: 2, tok: 1234, lp: -1.5, lse: 10.25, h: 4.0,
                           topk: vec![(1234, -1.5), (7, -2.0)] };
    assert_eq!(f.to_jsonl_line(),
               "{\"pos\":40,\"tok\":1234,\"lp\":-1.5000,\"lse\":10.2500,\"h\":4.0000,\"topk\":[[1234,-1.5000],[7,-2.0000]],\"seq\":2}\n");
}

/// The sink is process-wide and `init` opens it once: repeated calls must not truncate the file.
#[test]
fn init_is_idempotent() {
    let dir = std::env::temp_dir().join(format!("logit-dump-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("a.jsonl");
    let ps = p.to_str().unwrap();
    init(ps, 4).unwrap();
    record(0, 0, 1, &flat(8, &[1]), 0.0);
    init(ps, 16).unwrap();
    assert_eq!(top_k(), 4, "the first init fixes k");
    record(1, 0, 2, &flat(8, &[2]), 0.0);
    finish();
    let text = std::fs::read_to_string(&p).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 2);
    assert!(lines[0].starts_with("{\"pos\":0,\"tok\":1,\"lp\":"), "{}", lines[0]);
    assert!(lines[0].ends_with(",\"seq\":0}"), "{}", lines[0]);
    assert_eq!(lines[1].matches("[[").count(), 1);
    assert_eq!(lines[1].matches("],[").count(), 3, "k = 4 pairs");
    std::fs::remove_dir_all(&dir).unwrap();
}
