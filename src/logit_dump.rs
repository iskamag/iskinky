//! `--logits-dump PATH`: the next-token distribution of every generated step, one JSON line each.
//!
//! `inkling kld` already writes full-vocab logits, but only at the last position of each
//! prefill chunk of a *corpus* -- there is no view of a generation. Reading style levers needs
//! exactly that: the entropy of the thinking tokens, and the log-probability of named tokens
//! (bold openers, refusals, symbols) at each step, which is how the archive scored voice and
//! refusal (`dOutLO`, `pRef`) instead of counting words in the reply.
//!
//! Each line is `{"pos","tok","lp","lse","h","topk":[[id,logp],...]}`, computed on the
//! softcapped logits (what the sampler sees): `lp` is the chosen token's log-probability, `lse`
//! the log-sum-exp over the vocabulary, `h` the entropy in nats. The file is opened by
//! `init` from `Opts`; `record` is called from `Session::generate` and is a no-op when unset.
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

/// One generated step: `tok` was selected from `logits`, softcapped by `softcap` (0 = off).
pub fn record(pos: usize, tok: u32, logits: &[f32], softcap: f32) {
    let Some(sink) = SINK.get() else { return };
    let k = *K.get().unwrap_or(&32).min(&logits.len());
    if logits.is_empty() {
        return;
    }
    // softcap, then lse and entropy over the whole vocabulary
    let cap = |x: f32| if softcap > 0.0 { softcap * (x / softcap).tanh() } else { x };
    let mut lse = f32::NEG_INFINITY;
    for &x in logits {
        let y = cap(x);
        if y > lse {
            lse = y;
        }
    }
    let (mut sum, mut ent) = (0.0f64, 0.0f64);
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(logits.len());
    for (i, &x) in logits.iter().enumerate() {
        let y = cap(x);
        let w = ((y - lse) as f64).exp();
        sum += w;
        if w > 0.0 {
            ent -= w * ((y - lse) as f64);
        }
        top.push((y, i as u32));
    }
    let total = sum.max(f64::MIN_POSITIVE);
    lse += total.ln() as f32;
    let h = ent / total + total.ln();
    let chosen = cap(logits[(tok as usize).min(logits.len() - 1)]) - lse;
    top.select_nth_unstable_by(k.saturating_sub(1), |a, b| b.0.partial_cmp(&a.0).unwrap());
    top.truncate(k);
    top.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let Ok(mut w) = sink.lock() else { return };
    let _ = write!(w, "{{\"pos\":{pos},\"tok\":{tok},\"lp\":{chosen:.4},\"lse\":{lse:.4},\"h\":{h:.4},\"topk\":[");
    for (j, (y, id)) in top.iter().enumerate() {
        if j > 0 {
            let _ = w.write_all(b",");
        }
        let _ = write!(w, "[{id},{:.4}]", y - lse);
    }
    let _ = w.write_all(b"]}\n");
}
