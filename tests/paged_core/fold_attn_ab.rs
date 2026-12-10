//! Prefill fold attribution at the production point (`--sparse-topk 32 --sparse-recent 32`): the
//! full-attention output (`attn_z`, post-gate) of the last chunk's rows, in three prefills that
//! share a **dense prefix** (identical prior K/V and hidden state) and differ only in the last
//! chunk — dense, sparse with the per-row ProtoMem fold, sparse without it — compared per (row, head).
//!
//! That isolates the fold from the selection and from the cascade: all three runs see the same keys
//! for the same rows. `bias` is the share of the error vector that is constant across the chunk's
//! rows, the rest is row-dependent (it survives the following LayerNorm / residual stream).
//!
//!   INK_LISP_DIR=target/mi/mezzano_lisp INK_AB_POS=32256 INK_AB_IP=23 \
//!     ./tools/inkdev.sh test paged_core --paged -- fold_attn_ab
//!
//! Needs the IQ4_XS model and a GPU; ignored by default.

use inkling::engine::{Engine, LoadOpts, ProbeCollector, HD};
use inkling::kivi::KvFmt;
use inkling::paged::PageBudget;
use inkling::sparse::SparseCfg;
use inkling::tokenizer::Tokenizer;

const NH: usize = 24;

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// Real Mezzano Lisp, the corpus the sparse KLD wall and the fold oracle use.
fn real_tokens(tk: &Tokenizer, want: usize) -> Vec<u32> {
    let dir = std::env::var("INK_LISP_DIR").unwrap_or_else(|_| "target/mi/mezzano_lisp".into());
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("read {dir}: {e}"))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "lisp"))
        .collect();
    files.sort();
    let mut text = String::new();
    for p in &files {
        if let Ok(s) = std::fs::read_to_string(p) {
            text.push_str(&s);
            text.push('\n');
        }
        if text.len() > 2_000_000 { break; }
    }
    let mut toks = tk.encode(&text, false);
    assert!(toks.len() >= want, "need {want} tokens, got {}", toks.len());
    toks.truncate(want);
    toks
}

/// Prefill `toks` in `chunk`-sized pieces with a **dense prefix** and return the last chunk's
/// `attn_z` `[rows][NH*HD]`. Only the last chunk varies: `sparse_last` selects sparse prefill there,
/// `fold` enables the fused per-row ProtoMem fold.
fn attn_z(toks: &[u32], chunk: usize, top_k: usize, recent: usize, sparse_last: bool, fold: bool) -> Vec<f32> {
    std::env::set_var("INK_SPARSE_PREFILL", "0");
    if fold { std::env::remove_var("INK_SPARSE_PREFILL_FOLD"); }
    else    { std::env::set_var("INK_SPARSE_PREFILL_FOLD", "0"); }
    let eng = Engine::load_with_opts(&model(), LoadOpts {
        max_ctx: (toks.len() + 8).div_ceil(64) * 64,
        streams: 1,
        full_fmt: Some(KvFmt::Kivi72),
        swa_fmt: Some(KvFmt::Kivi72),
        sparse: SparseCfg { top_k, prefetch_k: 0, sink_pages: 2, recent_pages: recent },
        page_budget: Some(PageBudget::from_env()),
        ..Default::default()
    });
    assert!(eng.paged_decode() && eng.sparse_on(), "needs a sparse paged engine (INK_PAGED_KV=1)");
    let ip = env_usize("INK_AB_IP", 23);
    let exec = eng.debug_exec_of(ip);
    eng.reset_stream(0);
    eng.set_tokens_on(0, 0, toks);
    eng.reserve(toks.len() + 1, true);
    eng.ensure_batch(chunk);
    // the final chunk is one full `chunk`, so the probe rows are a whole tile set
    let p_last = toks.len().saturating_sub(chunk);
    let n_last = toks.len() - p_last;
    let mut p = 0usize;
    while p < p_last {
        let cb = eng.gpu.cmd();
        eng.encode_prefill_on(0, &cb, p, chunk, false, false);
        cb.commit();
        cb.waitUntilCompleted();
        p += chunk;
    }
    // Probes only on the final chunk: one tap at the full layer's tail execution.
    *eng.probe.borrow_mut() = Some(ProbeCollector::new(&eng.gpu, vec!["attn_z".into()], vec![exec], n_last));
    if sparse_last { std::env::remove_var("INK_SPARSE_PREFILL"); } else { std::env::set_var("INK_SPARSE_PREFILL", "0"); }
    {
        let cb = eng.gpu.cmd();
        eng.encode_prefill_on(0, &cb, p_last, n_last, false, false);
        cb.commit();
        cb.waitUntilCompleted();
    }
    {
        let mut pb = eng.probe.borrow_mut();
        pb.as_mut().unwrap().finish_step(&toks[p_last..]);
    }
    eng.paged_finish_prefill_on(0);
    std::env::remove_var("INK_SPARSE_PREFILL");
    std::env::remove_var("INK_SPARSE_PREFILL_FOLD");
    if std::env::var_os("INK_AB_DEBUG").is_some() {
        eprintln!("[fold_ab] sparse_last={sparse_last} fold={fold:?} listed={} proto_dispatch={} sparse={} nlist_slots={}",
                  eng.listed_prefills.get(), eng.proto_mem_dispatches(), eng.sparse_on(), eng.paged_decode());
    }
    let pb = eng.probe.borrow();
    let pc = pb.as_ref().unwrap();
    assert_eq!(pc.n_tokens, n_last, "probe captured {} rows", pc.n_tokens);
    let v = pc.captured.get("attn_z").expect("attn_z tap").clone();
    if std::env::var_os("INK_AB_DEBUG").is_some() {
        let l1: f32 = v.iter().map(|x| x.abs()).sum();
        eprintln!("[fold_ab] exec {exec} rows {n_last} dim {} l1 {l1:.3e}", v.len() / n_last);
    }
    v
}

fn head(v: &[f32], r: usize, h: usize) -> &[f32] { &v[(r * NH + h) * HD..(r * NH + h + 1) * HD] }

fn norm(v: &[f32]) -> f32 { v.iter().map(|x| x * x).sum::<f32>().sqrt() }

#[test]
#[ignore]
fn fold_attn_ab() {
    let pos = env_usize("INK_AB_POS", 32256) / 512 * 512;
    let chunk = env_usize("INK_AB_CHUNK", 512);
    let (top_k, recent) = (env_usize("INK_AB_TOPK", 32), env_usize("INK_AB_RECENT", 32));
    let ip = env_usize("INK_AB_IP", 23);
    let tk_eng = Engine::load_with_opts(&model(), LoadOpts {
        max_ctx: 4096, streams: 1, full_fmt: Some(KvFmt::Kivi72), swa_fmt: Some(KvFmt::Kivi72),
        sparse: SparseCfg { top_k, prefetch_k: 0, sink_pages: 2, recent_pages: recent },
        page_budget: Some(PageBudget::from_env()), ..Default::default()
    });
    let toks = real_tokens(&Tokenizer::load(&tk_eng.g), pos);
    drop(tk_eng);
    println!("[fold_ab] {pos} tok, k={top_k} recent={recent} ip={ip}, last chunk {chunk}");

    let dense = attn_z(&toks, chunk, top_k, recent, false, false);
    let rows = dense.len() / (NH * HD);
    let with = attn_z(&toks, chunk, top_k, recent, true, true);
    let without = attn_z(&toks, chunk, top_k, recent, true, false);
    assert_eq!(with.len(), dense.len());
    assert_eq!(without.len(), dense.len());

    // per config x head: relative error, its row-constant (bias) share, and the output norm ratio
    let stats = |v: &[f32]| -> (f64, f64, f64) {
        let mut err = 0.0f64;
        let mut bias = 0.0f64;
        let mut ratio = 0.0f64;
        for h in 0..NH {
            let mut diffs: Vec<Vec<f32>> = Vec::with_capacity(rows);
            for r in 0..rows {
                let d = head(&dense, r, h);
                let a = head(v, r, h);
                ratio += (norm(a) / norm(d).max(1e-9)) as f64;
                diffs.push(a.iter().zip(d).map(|(x, y)| x - y).collect());
            }
            let mean: Vec<f32> = (0..HD).map(|i| diffs.iter().map(|d| d[i]).sum::<f32>() / rows as f32).collect();
            let row_mean_sq = diffs.iter().map(|d| norm(d).powi(2) as f64).sum::<f64>() / rows as f64;
            let bias_sq = norm(&mean).powi(2) as f64;
            let rel = diffs.iter().zip(0..rows).map(|(d, r)| {
                norm(d) as f64 / norm(head(&dense, r, h)).max(1e-9) as f64
            }).sum::<f64>() / rows as f64;
            err += rel;
            bias += if row_mean_sq > 0.0 { (bias_sq / row_mean_sq).sqrt() } else { 0.0 };
        }
        (err / NH as f64, bias / NH as f64, ratio / (NH * rows) as f64)
    };
    let (e_with, b_with, n_with) = stats(&with);
    let (e_without, b_without, n_without) = stats(&without);
    println!("[fold_ab] fold per-row vs dense: relErr {e_with:.4}, row-constant share {b_with:.3}, |o| ratio {n_with:.3}");
    println!("[fold_ab] fold OFF     vs dense: relErr {e_without:.4}, row-constant share {b_without:.3}, |o| ratio {n_without:.3}");

    // per-head relErr, so a few loud heads cannot hide the rest
    let mut per_head: Vec<(usize, f64, f64)> = (0..NH).map(|h| {
        let one = |v: &[f32]| -> f64 {
            (0..rows).map(|r| {
                let d = head(&dense, r, h);
                let a = head(v, r, h);
                let dd: Vec<f32> = a.iter().zip(d).map(|(x, y)| x - y).collect();
                norm(&dd) as f64 / norm(d).max(1e-9) as f64
            }).sum::<f64>() / rows as f64
        };
        (h, one(&with), one(&without))
    }).collect();
    per_head.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let worst: Vec<String> = per_head[..8].iter().map(|(h, w, o)| format!("h{h}:{w:.3}/{o:.3}")).collect();
    per_head.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
    let worst_off: Vec<String> = per_head[..8].iter().map(|(h, w, o)| format!("h{h}:{w:.3}/{o:.3}")).collect();
    println!("[fold_ab] worst heads (per-row/fold-off): {}", worst.join(" "));
    println!("[fold_ab] worst heads (fold-off/per-row): {}", worst_off.join(" "));

    // Position inside the 16-token sub-block: the fold's query is the sub-block's last row, so
    // position 15 must tie and the interior rows show what the stale query costs.
    // Prime here is 512 tokens, i.e. 32 sub-blocks of 16 rows; the last chunk is the sub-block set.
    let sb_len = env_usize("INK_AB_SB", 16).max(1);
    let mut pos_row = vec![0.0f64; sb_len];
    let mut pos_off = vec![0.0f64; sb_len];
    let mut pos_n = vec![0usize; sb_len];
    for r in 0..rows {
        let p = r % sb_len;
        for h in 0..NH {
            let d = head(&dense, r, h);
            let e = |v: &[f32]| -> f64 {
                let a = head(v, r, h);
                let dd: Vec<f32> = a.iter().zip(d).map(|(x, y)| x - y).collect();
                norm(&dd) as f64 / norm(d).max(1e-9) as f64
            };
            pos_row[p] += e(&with);
            pos_off[p] += e(&without);
        }
        pos_n[p] += NH;
    }
    let fmt = |v: &[f64]| -> String {
        (0..sb_len).map(|p| format!("{:.3}", v[p] / pos_n[p].max(1) as f64)).collect::<Vec<_>>().join(" ")
    };
    println!("[fold_ab] per-pos per-row : {}", fmt(&pos_row));
    println!("[fold_ab] per-pos fold-off: {}", fmt(&pos_off));
}
