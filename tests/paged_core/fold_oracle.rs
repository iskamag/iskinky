//! Mass-fold oracle: dump one sparse-prefill chunk's real attention inputs, exact context K/V,
//! selector lists, `T_cut`, and the `ProtoMem` module for offline float64 analysis.
//! The manifest records `cadence row` (fused per-row fold, no `SteinTok` written) or `off`.
//!
//! Real data only (`INK_LISP_DIR`, default `target/mi/mezzano_lisp`). Shape of the dump:
//!   sink_pages/recent/top_k/P/T/exec/slot  -> `manifest.txt`
//!   q[P+T][NH*HD] (raw projection, pre-qclip), rel[T][NH*NREL], sink[T][NH], gate[T][NH*HD],
//!   attn_z[T][NH*HD] (post-gate engine output), qclip[NH*HD], relclip[NH*NREL], relbias[EXT][NREL],
//!   tau[T], tokens[T], kv[n_pages][2][NKV][32][HD] (target slot, f16 bits), pids[n_pages],
//!   sel[n_sb][NKV][n_sel], stein[n_sb][NKV][1552], tcut[n_sb][NKV][3], proto (raw ProtoModule).
//!
//!   INK_ORACLE_POS=3008 INK_ORACLE_CHUNK=512 INK_ORACLE_TOPK=32 INK_ORACLE_LAYER=11 \
//!     ./tools/inkdev.sh test paged_core --paged -- fold_oracle_dump
//!
//! The Python side (`tools/fold_oracle.py`) computes exact far-field attention in float64 and
//! decomposes the fold error (mass, v direction, T_cut binding, prototype contamination).

use inkling::engine::{Engine, LoadOpts, ProbeCollector};
use inkling::paged::{PageBudget, KV_BLK};
use inkling::sparse::{SparseCfg, DEFAULT_RECENT_PAGES, STEIN_TOK_BYTES};
use inkling::tokenizer::Tokenizer;
use std::io::Write;
use std::path::PathBuf;

const NH: usize = 24;
const NKV: usize = 8;
const HD: usize = 128;
const NREL: usize = 16;
const EXT: usize = 1024;

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn real_tokens(tk: &Tokenizer, want: usize) -> Vec<u32> {
    let dir = std::env::var("INK_LISP_DIR").unwrap_or_else(|_| "target/mi/mezzano_lisp".into());
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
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

struct Out { dir: PathBuf, lines: Vec<String> }
impl Out {
    fn new(dir: PathBuf) -> Out {
        std::fs::create_dir_all(&dir).expect("oracle dir");
        Out { dir, lines: Vec::new() }
    }
    fn raw(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: &[u8]) {
        std::fs::write(self.dir.join(name), bytes).expect("write oracle array");
        let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        self.lines.push(format!("{name} {dtype} {}", dims.join(" ")));
    }
    fn u32(&mut self, name: &str, shape: &[usize], v: &[u32]) {
        let mut b = Vec::with_capacity(v.len() * 4);
        for x in v { b.extend_from_slice(&x.to_le_bytes()); }
        self.raw(name, "u32", shape, &b);
    }
    fn f32(&mut self, name: &str, shape: &[usize], v: &[f32]) {
        let mut b = Vec::with_capacity(v.len() * 4);
        for x in v { b.extend_from_slice(&x.to_le_bytes()); }
        self.raw(name, "f32", shape, &b);
    }
    fn finish(&mut self, cfg: &str) {
        self.lines.push(cfg.to_string());
        let mut f = std::fs::File::create(self.dir.join("manifest.txt")).expect("manifest");
        for l in &self.lines { writeln!(f, "{l}").expect("manifest write"); }
    }
}

#[test]
#[ignore]
fn fold_oracle_dump() {
    let p_pos = env_usize("INK_ORACLE_POS", 3008) / KV_BLK * KV_BLK; // prefix must be page-aligned
    let t_len = env_usize("INK_ORACLE_CHUNK", 512) / 16 * 16;
    let top_k = env_usize("INK_ORACLE_TOPK", 32);
    let ip = env_usize("INK_ORACLE_LAYER", 23);
    let dir: PathBuf = std::env::var("INK_ORACLE_DIR").unwrap_or_else(|_| "target/mi/fold_oracle".into()).into();
    let head = 2usize; // sink_pages
    let recent = env_usize("INK_ORACLE_RECENT", DEFAULT_RECENT_PAGES);

    let eng = Engine::load_with_opts(&model(), LoadOpts {
        max_ctx: p_pos + t_len + 64,
        streams: 1,
        page_budget: Some(PageBudget::from_env()),
        sparse: SparseCfg { top_k, prefetch_k: 0, sink_pages: head, recent_pages: recent },
        ..Default::default()
    });
    assert!(eng.paged_decode() && eng.sparse_on(), "oracle needs a sparse paged engine");
    let exec = eng.debug_exec_of(ip);
    let tk = Tokenizer::load(&eng.g);
    let toks = real_tokens(&tk, p_pos + t_len);
    let (swa, slot_i) = eng.slot_kind[ip];
    assert!(!swa, "oracle layer must be full-attention");
    println!("[oracle] P={p_pos} T={t_len} top_k={top_k} ip={ip} exec={exec} full_slot={slot_i}");

    // ---- exact prefix (dense prefill), prototypes accumulate to P/32 pages
    std::env::set_var("INK_SPARSE_PREFILL", "0");
    eng.reset_stream(0);
    eng.set_tokens_on(0, 0, &toks[..p_pos + t_len]);
    eng.reserve(p_pos + t_len + 1, true);
    eng.ensure_batch(eng.chunk);
    let mut p = 0usize;
    while p < p_pos {
        let t = eng.chunk.min(p_pos - p);
        let cb = eng.gpu.cmd();
        eng.encode_prefill_on(0, &cb, p, t, false, false);
        cb.commit();
        cb.waitUntilCompleted();
        p += t;
    }
    eng.paged_finish_prefill_on(0);
    let proto = eng.export_proto_module(0).expect("proto module");
    // The state `k_proto_eval_b` will see for the sparse chunk: `paged_finish_prefill_on` above
    // accumulated the prefix, and nothing folds the chunk's own pages until the chunk is finished.
    eng.gpu.sync();
    let state_pre = eng.debug_proto_state();
    println!("[oracle] prefix exact, proto atoms {} slots {} nkv {}", proto.n_atoms, proto.n_slots, proto.n_kv);

    // ---- the final chunk runs sparse prefill with probes on
    let taps: Vec<String> = ["q", "rel", "sink", "gate", "attn_z"].iter().map(|s| s.to_string()).collect();
    *eng.probe.borrow_mut() = Some(ProbeCollector::new(&eng.gpu, taps, vec![exec], t_len));
    {
        let mut pb = eng.probe.borrow_mut();
        let pc = pb.as_mut().unwrap();
        pc.enabled = true;
        pc.last_only = false;
        pc.begin_step();
    }
    std::env::remove_var("INK_SPARSE_PREFILL");
    // Pin the prefill fold on: this dump is the fold's own inputs/outputs, so a change to the
    // shipped default must not silently turn the oracle's `stein`/`tcut` arrays into zeros.
    std::env::set_var("INK_SPARSE_PREFILL_FOLD", "1");
    let ids = &toks[p_pos..p_pos + t_len];
    {
        let cb = eng.gpu.cmd();
        eng.encode_prefill_on(0, &cb, p_pos, t_len, false, false);
        cb.commit();
        cb.waitUntilCompleted();
    }
    {
        let mut pb = eng.probe.borrow_mut();
        pb.as_mut().unwrap().finish_step(ids);
    }
    eng.paged_finish_prefill_on(0);
    std::env::remove_var("INK_SPARSE_PREFILL_FOLD");
    eng.gpu.sync(); // host-pinned page lists / T_cut are read below; the chunk's kernels must be done

    // ---- probes: captured arrays are [rows][execs][dim]
    let mut out = Out::new(dir.clone());
    {
        let pb = eng.probe.borrow();
        let pc = pb.as_ref().unwrap();
        assert_eq!(pc.n_tokens, t_len, "probe captured {} rows", pc.n_tokens);
        let cap = |name: &str, dim: usize| -> Vec<f32> {
            let v = pc.captured.get(name).expect("probe tap");
            assert_eq!(v.len(), t_len * dim, "tap {name} len {}", v.len());
            v.clone()
        };
        out.f32("q.f32", &[t_len, NH * HD], &cap("q", NH * HD));
        out.f32("rel.f32", &[t_len, NH * NREL], &cap("rel", NH * NREL));
        out.f32("sink.f32", &[t_len, NH], &cap("sink", NH));
        out.f32("gate.f32", &[t_len, NH * HD], &cap("gate", NH * HD));
        out.f32("attn_z.f32", &[t_len, NH * HD], &cap("attn_z", NH * HD));
    }
    // model clip/bias tables for the target layer
    let layer = &eng.layers[ip];
    // PB offsets are bytes (see `Pb::f32`), not float indices.
    let qclip = eng.pb.read_range::<f32>(layer.q_clip as usize, NH * HD);
    let relclip = eng.pb.read_range::<f32>(layer.rel_clip as usize, NH * NREL);
    let relbias = eng.pb.read_range::<f32>(layer.rel_bias as usize, EXT * NREL);
    out.f32("qclip.f32", &[NH * HD], &qclip);
    out.f32("relclip.f32", &[NH * NREL], &relclip);
    out.f32("relbias.f32", &[EXT, NREL], &relbias);
    out.f32("tau.f32", &[t_len], &(0..t_len).map(|i| eng.debug_tau(p_pos + i)).collect::<Vec<_>>());
    out.u32("tokens.u32", &[t_len], ids);

    // ---- per-sub-block selection & fold (16-token sub-blocks; chunk is a multiple of 16)
    let sb_len = 16usize;
    let n_sb = t_len.div_ceil(sb_len);
    let mut n_sel = vec![0u32; n_sb];
    let mut max_sel = 0usize;
    let mut sels: Vec<Vec<u32>> = Vec::new();
    let mut stein: Vec<u8> = Vec::new();
    let mut tcut: Vec<f32> = Vec::new();
    for sb in 0..n_sb {
        let slot = eng.debug_prefill_list_slot(sb);
        let sb_last = p_pos + ((sb + 1) * sb_len).min(t_len) - 1;
        let total = sb_last / KV_BLK + 1;
        let cand_end = total.saturating_sub(recent).max(head).min(total);
        let n_cand = cand_end.saturating_sub(head);
        // dense context: sinks + min(top_k, cand) + recent
        let n = head + top_k.min(n_cand) + (total - cand_end);
        n_sel[sb] = n as u32;
        max_sel = max_sel.max(n);
        sels.push(eng.debug_page_set_list(slot, n * NKV));
        stein.extend_from_slice(&eng.debug_stein_tok(slot));
        tcut.extend_from_slice(&eng.debug_tcut(slot));
    }
    let mut flat = Vec::with_capacity(n_sb * NKV * max_sel);
    for sb in 0..n_sb {
        for g in 0..NKV {
            for i in 0..max_sel {
                flat.push(if i < n_sel[sb] as usize { sels[sb][g * n_sel[sb] as usize + i] } else { 0 });
            }
        }
    }
    out.u32("sel.u32", &[n_sb, NKV, max_sel], &flat);
    out.u32("n_sel.u32", &[n_sb], &n_sel);
    out.raw("stein.u8", "u8", &[n_sb, NKV, STEIN_TOK_BYTES], &stein);
    out.f32("tcut.f32", &[n_sb, NKV, 3], &tcut);
    // whole-table snapshots: which list slots did the selector/evaluator actually touch?
    let slot0 = eng.debug_prefill_list_slot(0);
    out.u32("slot0.u32", &[1], &[slot0 as u32]);
    {
        let (n_slots, tc) = eng.debug_tcut_all();
        out.f32("tcut_all.f32", &[n_slots, NKV, 3], &tc);
        let (n_slots2, all) = eng.debug_stein_all();
        out.raw("stein_all.u8", "u8", &[n_slots2, NKV, STEIN_TOK_BYTES], &all);
    }
    let spans: Vec<u32> = (0..n_sb).flat_map(|sb| {
        let sb0 = sb * sb_len;
        let sb1 = (sb0 + sb_len).min(t_len);
        let sb_last = p_pos + sb1 - 1;
        let total = sb_last / KV_BLK + 1;
        let cand_end = total.saturating_sub(recent).max(head).min(total);
        [sb0 as u32, sb1 as u32, total as u32, cand_end as u32]
    }).collect();
    out.u32("spans.u32", &[n_sb, 4], &spans);

    // ---- exact context K/V of the target slot, all logical pages that hold positions
    let n_pages = (p_pos + t_len).div_ceil(KV_BLK);
    let pg = eng.paged.borrow();
    let pool = pg.as_ref().expect("pool");
    let pids: Vec<u32> = (0..n_pages).map(|lp| pool.seqs[0].full.entry(lp)).collect();
    drop(pg);
    let pb_bytes = eng.kind_page_bytes(1);
    let n_full = eng.read_page_all_slots_raw(1, pids[0]).len() / pb_bytes;
    let mut kv: Vec<u16> = Vec::with_capacity(n_pages * n_full * 2 * NKV * KV_BLK * HD);
    for &pid in &pids {
        let all = eng.read_page_all_slots_raw(1, pid);
        let words = unsafe { std::slice::from_raw_parts(all.as_ptr() as *const u16, all.len() / 2) };
        kv.extend_from_slice(words);   // every full slot, so the analysis can verify the slot map
    }
    let mut kbuf = Vec::with_capacity(kv.len() * 2);
    for w in &kv { kbuf.extend_from_slice(&w.to_le_bytes()); }
    out.raw("kv.u16", "u16", &[n_pages, n_full, 2, NKV, KV_BLK, HD], &kbuf);
    out.u32("n_full.u32", &[1], &[n_full as u32]);
    out.u32("pids.u32", &[n_pages], &pids);
    out.raw("proto.u8", "u8", &[proto.n_slots, proto.n_kv, proto.n_atoms], proto.atoms_as_bytes());
    {
        let (n_heads, raw) = state_pre;
        let per = raw.len() / n_heads;
        out.raw("proto_state_pre.u8", "u8", &[n_heads, per], &raw);
    }
    {
        let (n_heads, raw) = eng.debug_proto_state();
        let per = raw.len() / n_heads;
        out.raw("proto_state.u8", "u8", &[n_heads, per], &raw);
    }

    let cadence = if std::env::var("INK_SPARSE_PREFILL_FOLD").ok().as_deref() == Some("0") {
        "off"
    } else {
        "row"
    };
    out.finish(&format!(
        "cfg P {p_pos} T {t_len} topk {top_k} sink {head} recent {recent} ip {ip} exec {exec} slot {slot_i} \
         n_sb {n_sb} sb_len {sb_len} n_pages {n_pages} proto_atoms {} cadence {cadence}",
        proto.n_atoms
    ));
    println!("[oracle] dumped {} bytes to {}", std::fs::read_dir(&dir).unwrap().count(), dir.display());
}
