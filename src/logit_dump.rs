//! `--logits-dump PATH`: the next-token distribution of every generated step, one JSON line each.
//!
//! `inkling kld` already writes full-vocab logits, but only at the last position of each
//! prefill chunk of a *corpus* -- there is no view of a generation. Reading style levers needs
//! exactly that: the entropy of the thinking tokens, and the log-probability of named tokens
//! (bold openers, refusals, symbols) at each step, which is how the archive scored voice and
//! refusal (`dOutLO`, `pRef`) instead of counting words in the reply.
//!
//! Each line is `{"pos","tok","lp","lse","h","topk":[[id,logp],...],"seq"}`, computed on the
//! softcapped logits (what the sampler sees): `lp` is the chosen token's log-probability, `lse`
//! the log-sum-exp over the vocabulary, `h` the entropy in nats, `seq` the engine stream slot the
//! step belongs to (0 for the single-stream path). The file is opened by `init` from `Opts`.
//!
//! Two ways in. `record` takes the whole vocabulary on the host (single-stream `Session::generate`,
//! which already reads it for sampling). `to_fields` takes the fixed-layout summary
//! `k_logit_stats` writes (src/hip_stats.hip): lse, entropy and the top-k pairs, read back as
//! (2k+3) floats instead of n_vocab, which is what the batched/paged serve paths use.
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::{Mutex, OnceLock};

static SINK: OnceLock<Mutex<BufWriter<File>>> = OnceLock::new();
static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static K: OnceLock<usize> = OnceLock::new();

/// Open `path` for the run; later calls are ignored (one dump per process).
pub fn init(path: &str, k: usize) -> std::io::Result<()> {
    if path.is_empty() || SINK.get().is_some() {
        return Ok(());
    }
    let f = File::create(path)?;
    let _ = K.set(k.max(1));
    let _ = SINK.set(Mutex::new(BufWriter::new(f)));
    Ok(())
}

/// True the first time it is asked, so an unusable run explains itself once instead of silently
/// writing an empty file.
pub fn warned() -> bool {
    !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed)
}

pub fn enabled() -> bool {
    SINK.get().is_some()
}

pub fn finish() {
    if let Some(m) = SINK.get() {
        if let Ok(mut w) = m.lock() {
            let _ = w.flush();
        }
    }
}

/// Top-k entries per step (the `--logits-dump` option; 32 by default), clamped to what
/// `k_logit_stats` can hold.
pub fn top_k() -> usize {
    K.get().copied().unwrap_or(32).clamp(1, MAX_K)
}

/// The largest top-k a dump can hold (the device row is `2k+3` floats: 131 for k = 64).
pub const MAX_K: usize = 64;

pub fn softcap(x: f32, c: f32) -> f32 {
    if c > 0.0 { c * (x / c).tanh() } else { x }
}

/// One step's next-token distribution as the engine reduces it: the token that was sampled, its
/// log-probability, the log-sum-exp and entropy over the vocabulary and the top-k pairs. The JSONL
/// dump renders it as one line; a per-token logprobs API entry needs the same numbers.
#[derive(Clone, Debug, PartialEq)]
pub struct StepLogprobs {
    /// prefill position the row scores (the sampled token follows it)
    pub pos: usize,
    /// engine stream slot the step belongs to
    pub seq: usize,
    pub tok: u32,
    /// log-probability of `tok`
    pub lp: f32,
    /// log-sum-exp over the (softcapped) vocabulary
    pub lse: f32,
    /// entropy of the distribution, in nats
    pub h: f32,
    /// (id, log-probability) pairs, descending by log-probability, ties by ascending id
    pub topk: Vec<(u32, f32)>,
}

impl StepLogprobs {
    /// The dump's line: the established fields in their order, `seq` appended last.
    pub fn to_jsonl_line(&self) -> String {
        let mut out = Vec::new();
        let _ = write_str(&mut out, self);
        String::from_utf8(out).expect("the line is ASCII")
    }
}

/// One generated step: `tok` was selected from `logits`, softcapped by `softcap` (0 = off).
pub fn record(pos: usize, seq: usize, tok: u32, logits: &[f32], softcap: f32) {
    let Some(mut f) = summarize(pos, seq, tok, logits, softcap) else { return };
    f.topk.truncate(top_k());
    write(&f);
}

/// The host-side reduction `k_logit_stats` performs on the device: softcap, log-sum-exp, entropy in
/// nats and the top-k by (logit desc, id asc), all in f32 like the kernel.
pub fn summarize(pos: usize, seq: usize, tok: u32, logits: &[f32], cap: f32) -> Option<StepLogprobs> {
    if logits.is_empty() {
        return None;
    }
    let mut m = f32::NEG_INFINITY;
    for &x in logits { m = m.max(softcap(x, cap)); }
    if !m.is_finite() {
        return None;
    }
    // `e` is a running `sum w * ln w` (what the device kernel's row holds); entropy is
    // `ln(sum w) - e / sum w` in nats
    let (mut s, mut e) = (0.0f32, 0.0f32);
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(logits.len());
    for (i, &x) in logits.iter().enumerate() {
        let y = softcap(x, cap);
        let w = (y - m).exp();
        s += w;
        if w > 0.0 { e += w * (y - m); }
        top.push((y, i as u32));
    }
    let lse = m + s.ln();
    let h = s.ln() - e / s;
    if !lse.is_finite() || !h.is_finite() {
        return None;
    }
    let k = top_k().min(top.len());
    top.select_nth_unstable_by(k - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    top.truncate(k);
    top.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let chosen = softcap(logits[(tok as usize).min(logits.len() - 1)], cap) - lse;
    let topk: Vec<(u32, f32)> = top.into_iter().map(|(y, id)| (id, y - lse)).collect();
    Some(StepLogprobs { pos, tok, seq, lp: chosen, lse, h, topk })
}

/// Floats a stats row occupies for top-k `k`: `[lse, h, chosen, k, (logp, id) * k]`.
pub fn row_floats(k: usize) -> usize { 2 * k + 3 }

/// Read one `k_logit_stats` row: `[lse, h, chosen, k, (logp, id) * k]`. `tok` must be the token
/// the sampler picked for this step. Entries the kernel left absent are dropped.
pub fn read_row(row: &[f32], pos: usize, seq: usize, tok: u32) -> Option<StepLogprobs> {
    if row.len() < 4 {
        return None;
    }
    let k = row[3] as usize;
    if row.len() < row_floats(k) {
        return None;
    }
    let topk: Vec<(u32, f32)> = (0..k)
        .map(|i| (row[4 + 2 * i + 1] as u32, row[4 + 2 * i]))
        .filter(|&(id, _)| id != u32::MAX)
        .collect();
    Some(StepLogprobs { pos, seq, tok, lp: row[2], lse: row[0], h: row[1], topk })
}

/// Append one line. A no-op when no sink is open.
pub fn write(f: &StepLogprobs) {
    let Some(sink) = SINK.get() else { return };
    let Ok(mut w) = sink.lock() else { return };
    let _ = write_str(&mut *w, f);
}

/// The line itself: the established fields in their established order, `seq` appended last.
fn write_str(w: &mut impl Write, f: &StepLogprobs) -> std::io::Result<()> {
    write!(w, "{{\"pos\":{},\"tok\":{},\"lp\":{:.4},\"lse\":{:.4},\"h\":{:.4},\"topk\":[",
           f.pos, f.tok, f.lp, f.lse, f.h)?;
    for (j, (id, lp)) in f.topk.iter().enumerate() {
        if j > 0 { w.write_all(b",")?; }
        write!(w, "[{id},{lp:.4}]")?;
    }
    writeln!(w, "],\"seq\":{}}}", f.seq)
}

#[cfg(test)]
pub(crate) mod tests;
