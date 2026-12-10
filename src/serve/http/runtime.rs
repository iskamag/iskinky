//! Scheduler-side command loop for the HTTP server. The GPU owner thread consumes typed commands
//! from `HttpShared` and emits token events to the HTTP threads.

use std::collections::{BTreeMap, VecDeque};
use std::net::TcpListener;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};

use crate::engine::Engine;
use crate::json::json_escape;
use crate::kv_native::{KvNative, Placement, Step};
use crate::paged::KV_BLK;
use crate::tokenizer::Tokenizer;
use super::super::scheduler::PagedBatchEngine;
use super::super::ServeStats;
use super::types::*;
use super::handle_http_conn;

fn classify_bus_err(e: String) -> CmdErr {
    if e.starts_with("unknown context") || e.starts_with("unknown span") || e.starts_with("unknown or inactive request") {
        CmdErr::not_found(e)
    } else if e.contains("no free stream slot") || e.contains("insufficient") {
        CmdErr::unavailable(e)
    } else {
        CmdErr::bad(e)
    }
}

pub fn run_serve_paged(eng: &Engine, tk: Tokenizer, cfg: ServeHttpCfg) {
    let addr = format!("0.0.0.0:{}", cfg.port);
    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| panic!("bind {addr}: {e}"));
    let max_full_toks = {
        let pg = eng.paged.borrow();
        pg.as_ref().map(|p| p.full.n_pages * KV_BLK).unwrap_or(eng.max_ctx)
    };
    let kv_fmt = eng.kv_format().label();
    eprintln!(
        "[inkling serve-paged] listening on http://{addr} (model={}, max_batch={}, max_ctx={}, kv_fmt={}, kv_host={}, kv8={}, swa_window={}, loop_cd={}, prefill_fast={}, prefix_sharing={}, chunk_reuse={}, stitch_pad={}, swa_replay={}, host_cache_mib={}, cpu_offload={}, spec_draft={}, ikv={})",
        cfg.model_id, cfg.max_batch, eng.max_ctx, kv_fmt, eng.kv_host, eng.kv8, eng.swa_window(), eng.loop_cd.get(), eng.prefill_fast(),
        cfg.prefix_sharing, cfg.chunk_reuse, cfg.stitch_pad, cfg.chunk_swa_replay, cfg.host_cache_mib, cfg.cpu_offload, cfg.spec.max_draft, cfg.ikv_paths.len()
    );

    let shared = Arc::new((
        Mutex::new(HttpShared {
            incoming: VecDeque::new(),
            ikv_cmds: VecDeque::new(),
            bus_cmds: VecDeque::new(),
            kv_cmds: VecDeque::new(),
            stats: ServeStats::default(),
            bus_stats: crate::shared_kv::KvStats::default(),
            max_ctx: eng.max_ctx,
            max_full_toks,
            streams: cfg.max_batch,
            kv8: eng.kv8,
            kv_fmt,
            kv_host: eng.kv_host,
            swa_window: eng.swa_window(),
            loop_cd: eng.loop_cd.get(),
        }),
        Condvar::new(),
    ));
    let tk_arc = Arc::new(tk);

    // Spawn HTTP acceptor thread; main thread owns the GPU & `PagedBatchEngine`.
    let sh_acc = shared.clone();
    let tk_acc = tk_arc.clone();
    let cfg_acc = cfg.clone();
    std::thread::spawn(move || {
        let mut req_counter = 0u64;
        for stream in listener.incoming().flatten() {
            req_counter += 1;
            let sh = sh_acc.clone();
            let tk = tk_acc.clone();
            let c = cfg_acc.clone();
            let seed_bump = req_counter;
            std::thread::spawn(move || handle_http_conn(stream, sh, tk, c, seed_bump));
        }
    });

    // GPU scheduler loop on the main thread.
    let mut engine = PagedBatchEngine::new(eng, cfg.max_batch)
        .with_prefix_sharing(cfg.prefix_sharing)
        .with_chunk_reuse(cfg.chunk_reuse)
        .with_stitch_pad(cfg.stitch_pad)
        .with_chunk_swa_replay(cfg.chunk_swa_replay)
        .with_host_cache_mib(cfg.host_cache_mib)
        .with_cpu_offload(cfg.cpu_offload, 256)
        .with_spec(cfg.spec);
    for p in &cfg.ikv_paths {
        match engine.mount_ikv(Path::new(p)) {
            Ok(h) => eprintln!("[inkling serve-paged] mounted .ikv {} ({} tok, {} full pages, mode={})", p, h.n_tokens, h.n_pages, h.mode.name()),
            Err(e) => eprintln!("[inkling serve-paged] warning: failed to mount .ikv {p}: {e}"),
        }
    }
    let mut clients: BTreeMap<u64, (mpsc::Sender<ClientMsg>, Arc<AtomicBool>)> = BTreeMap::new();

    loop {
        // Drain `.ikv` mount/pack commands FIRST (prevents Pack starvation under continuous load),
        // then newly submitted HTTP inference requests.
        let mut pending_ikv: Vec<IkvCmd> = Vec::new();
        let mut pending_bus: Vec<BusCmd> = Vec::new();
        let mut pending_kv: Vec<KvCmd> = Vec::new();
        let mut pending_inc: Vec<IncomingReq> = Vec::new();
        {
            let (lock, cvar) = &*shared;
            let mut g = lock.lock().unwrap();
            while g.incoming.is_empty() && g.ikv_cmds.is_empty() && g.bus_cmds.is_empty()
                && g.kv_cmds.is_empty() && !engine.has_work() {
                g.stats = engine.stats();
                g.bus_stats = engine.peer_stats();
                g = cvar.wait(g).unwrap();
            }
            while let Some(cmd) = g.kv_cmds.pop_front() {
                pending_kv.push(cmd);
            }
            while let Some(cmd) = g.ikv_cmds.pop_front() {
                pending_ikv.push(cmd);
            }
            while let Some(cmd) = g.bus_cmds.pop_front() {
                pending_bus.push(cmd);
            }
            while let Some(inc) = g.incoming.pop_front() {
                pending_inc.push(inc);
            }
        }
        for cmd in pending_ikv {
            match cmd {
                IkvCmd::Mount { path, start_tok, end_tok, tx } => {
                    let res = match (start_tok, end_tok) {
                        (Some(s), Some(e)) => engine.mount_ikv_slice(Path::new(&path), s, e).map(|n| {
                            format!("{{\"status\":\"mounted\",\"path\":{},\"tokens\":{n},\"slice\":[{s},{e}]}}\n", json_escape(&path))
                        }),
                        (None, None) => engine.mount_ikv(Path::new(&path)).map(|h| {
                            format!("{{\"status\":\"mounted\",\"path\":{},\"label\":{},\"tokens\":{},\"pages\":{},\"swa_pages\":{},\"mode\":{}}}\n",
                                json_escape(&path), json_escape(&h.label), h.n_tokens, h.n_pages, h.n_swa_pages, json_escape(h.mode.name()))
                        }),
                        _ => Err("both start_tok and end_tok are required for slice mount".into()),
                    };
                    let _ = tx.send(res.map_err(CmdErr::bad));
                }
                IkvCmd::Pack { text, label, bos_sink, squads, out_path, mount, tx } => {
                    // Check slot + page budget (preserving active reservations!) before running pack_ikv.
                    let aligned_n = tk_arc.encode(&text, false).len().div_ceil(KV_BLK) * KV_BLK;
                    let opts = crate::ikv::PackOpts { bos_sink, squads, ..Default::default() };
                    let opening_len = tk_arc.encode(crate::ikv::IKV_BOS_OPENING, true).len();
                    let (need_swa, need_full) = opts.page_demand(opening_len, aligned_n, eng.chunk);
                    let (res_swa, res_full) = engine.tracker.reserved_remaining(&engine.active_demands());
                    let can_fit = if engine.free_slots.is_empty() || engine.inflight_b1.is_some() {
                        false
                    } else {
                        loop {
                            let (fs, ff) = {
                                let pg = eng.paged.borrow();
                                let p = pg.as_ref().unwrap();
                                (p.free_pages(0), p.free_pages(1))
                            };
                            if fs >= res_swa + need_swa && ff >= res_full + need_full {
                                break true;
                            }
                            if !engine.chunk_cache.evict_one_lru(eng, &[]) {
                                break false;
                            }
                        }
                    };
                    if can_fit {
                        let slot = engine.free_slots.pop_front().unwrap();
                        let outp = Path::new(&out_path);
                        let res = crate::ikv::pack_ikv(eng, &tk_arc, &text, &label, crate::ikv::PackOpts { slot, ..opts }, outp)
                            .map_err(|e| CmdErr::bad(e.to_string()))
                            .and_then(|h| {
                                if mount {
                                    engine.mount_ikv(outp).map_err(CmdErr::bad)?;
                                }
                                Ok(format!("{{\"status\":\"packed\",\"path\":{},\"label\":{},\"tokens\":{},\"content_tokens\":{},\"pages\":{},\"swa_pages\":{},\"bos_stripped\":{},\"squads\":{},\"mode\":{},\"mounted\":{}}}\n",
                                    json_escape(&out_path), json_escape(&h.label), h.n_tokens, h.n_content_tokens, h.n_pages, h.n_swa_pages, h.bos_stripped, h.has_squads(), json_escape(h.mode.name()), mount))
                            });
                        engine.free_slots.push_back(slot);
                        let _ = tx.send(res);
                    } else if engine.active.is_empty() {
                        let _ = tx.send(Err(CmdErr::unavailable("insufficient paged KV capacity for pack-ikv")));
                    } else {
                        // Defer until an active sequence finishes and frees slots/pages.
                        let (lock, _) = &*shared;
                        lock.lock().unwrap().ikv_cmds.push_front(IkvCmd::Pack { text, label, bos_sink, squads, out_path, mount, tx });
                    }
                }
            }
        }
        if !pending_kv.is_empty() || !pending_bus.is_empty() {
            if engine.inflight_b1.is_some() {
                let mut ev = super::super::StepEvent::default();
                engine.drain_inflight_b1(&mut ev);
                dispatch_step_event(&mut engine, &mut clients, ev);
            }
        }
        for cmd in pending_kv {
            match cmd {
                KvCmd::Serve { steps, opts, tx, cancel_flag } => {
                    let mut plan = Placement::new();
                    let mut build = Ok(());
                    for step in steps {
                        build = match step {
                            Step::Write(toks) => plan.append(&toks).map_err(|e| e.to_string()),
                            Step::Pad(n) => plan.pad(n).map_err(|e| e.to_string()),
                            Step::Map { id, from_page, pages } =>
                                plan.map(&engine, id, from_page, pages, 1).map_err(|e| e.to_string()),
                        };
                        if build.is_err() { break; }
                    }
                    let result = build.and_then(|_| engine.kv_serve_ex(&plan, opts)
                        .map_err(|e| e.to_string()));
                    match result {
                        Ok(id) => {
                            // Plans that finish synchronously on admission (e.g. frontier mount with
                            // `max_new == 1` or immediate stop) land in `self.done`; reply right away.
                            if let Some(outcome) = engine.take_done(id) {
                                let _ = tx.send(ClientMsg::Done(outcome));
                            } else {
                                clients.insert(id, (tx, cancel_flag));
                            }
                        }
                        Err(e) => {
                            let msg = if e.contains("no free stream slot") || e.contains("insufficient KV capacity") {
                                ClientMsg::Unavailable(e)
                            } else {
                                ClientMsg::Error(e)
                            };
                            let _ = tx.send(msg);
                        }
                    }
                }
                KvCmd::Forget { id, at, remove, tx } => {
                    let res = engine.forget(id, at, remove)
                        .map(|pages| format!("{{\"status\":\"forgotten\",\"id\":{id},\"pages\":{pages}}}\n"))
                        .map_err(classify_bus_err);
                    let _ = tx.send(res);
                }
            }
        }
        for cmd in pending_bus {
            match cmd {
                BusCmd::Publish { tokens, embd, encoder_fp, sender, summary, ttl, mode, seam, tx } => {
                    let body = match engine.publish_native_ex(&tokens, &embd, &encoder_fp, &sender, &summary, ttl, &mode, seam) {
                        Ok((id, notice)) => {
                            let info = engine.shared_info(id);
                            Ok(match info {
                                Some(c) => format!("{{\"status\":\"published\",\"id\":{id},\"tokens\":{},\"pages\":{},\"notice\":{}}}\n",
                                                   c.tokens, c.pages, json_escape(&notice)),
                                None => format!("{{\"status\":\"published\",\"id\":{id},\"notice\":{}}}\n", json_escape(&notice)),
                            })
                        }
                        Err(e) => Err(classify_bus_err(e)),
                    };
                    let _ = tx.send(body);
                }
                BusCmd::Release { id, tx } => {
                    let res = engine.release_peer(id)
                        .map(|_| format!("{{\"status\":\"released\",\"id\":{id}}}\n"))
                        .map_err(classify_bus_err);
                    let _ = tx.send(res);
                }
                BusCmd::Demote { id, tier, tx } => {
                    let res = engine.kv_demote_to(id, tier)
                        .map(|_| format!("{{\"status\":\"demoted\",\"id\":{id},\"tier\":\"{}\"}}\n",
                                         engine.kv_tier(id).map_or("unknown", |t| t.label())))
                        .map_err(|e| classify_bus_err(e.to_string()));
                    let _ = tx.send(res);
                }
                BusCmd::Info { id, tx } => {
                    let body = engine.shared_info(id)
                        .map(|c| format!(
                            "{{\"id\":{},\"tier\":\"{}\",\"tokens\":{},\"pages\":{},\"bytes\":{},\"has_seam\":{},\"has_first_logits\":{},\"refcount\":{},\"leases\":{},\"ttl\":{},\"kind\":\"{}\"}}\n",
                            c.id, c.tier.label(), c.tokens, c.pages, c.bytes, c.has_seam, c.has_first_logits,
                            c.refcount, c.leases, c.ttl, c.kind.label()))
                        .ok_or_else(|| CmdErr::not_found(format!("unknown context {id}")));
                    let _ = tx.send(body);
                }
                BusCmd::List { tx } => {
                    let mut body = String::from("[");
                    for (i, c) in engine.shared_list().into_iter().enumerate() {
                        if i > 0 { body.push(','); }
                        body.push_str(&format!(
                            "{{\"id\":{},\"sender\":{},\"summary\":{},\"tokens\":{},\"pages\":{},\"bytes\":{},\"has_seam\":{},\"has_first_logits\":{},\"attached\":{},\"leases\":{},\"ttl\":{},\"kind\":\"{}\",\"tier\":\"{}\"}}",
                            c.id, json_escape(&c.sender), json_escape(&c.summary), c.tokens, c.pages,
                            c.bytes, c.has_seam, c.has_first_logits,
                            c.refcount, c.leases, c.ttl, c.kind.label(), c.tier.label()));
                    }
                    body.push(']');
                    let _ = tx.send(Ok(body + "\n"));
                }
            }
        }
        for inc in pending_inc {
            match engine.admit_multimodal(inc.req, inc.thinking_budget, inc.embd_overrides) {
                Ok(id) => { clients.insert(id, (inc.tx, inc.cancel_flag)); }
                Err(err) => { let _ = inc.tx.send(ClientMsg::Error(err)); }
            }
        }
        {
            let (lock, _) = &*shared;
            let mut g = lock.lock().unwrap();
            g.stats = engine.stats();
            g.bus_stats = engine.peer_stats();
        }

        // Cancel any requests whose HTTP client disconnected.
        let cancelled_ids: Vec<u64> = clients.iter()
            .filter(|(_, (_, cf))| cf.load(Ordering::Relaxed))
            .map(|(&id, _)| id)
            .collect();
        for id in cancelled_ids {
            engine.cancel(id);
            let _ = engine.take_done(id);
            clients.remove(&id);
        }

        if engine.has_work() {
            let ev = engine.step();
            let had_finish = !ev.finished.is_empty();
            dispatch_step_event(&mut engine, &mut clients, ev);
            if had_finish || engine.stats.decode_steps & 15 == 0 {
                let (lock, _) = &*shared;
                let mut g = lock.lock().unwrap();
                g.stats = engine.stats();
                g.bus_stats = engine.peer_stats();
            }
        }
    }
}

fn dispatch_step_event(
    engine: &mut PagedBatchEngine<'_>,
    clients: &mut BTreeMap<u64, (mpsc::Sender<ClientMsg>, Arc<AtomicBool>)>,
    ev: super::super::StepEvent,
) {
    for (id, tok) in ev.emitted {
        if let Some((tx, cf)) = clients.get(&id) {
            if tx.send(ClientMsg::Token(tok)).is_err() {
                cf.store(true, Ordering::Relaxed);
            }
        }
    }
    for id in ev.finished {
        if let Some(outcome) = engine.take_done(id) {
            let fail = engine.take_fail(id);
            if let Some((tx, _)) = clients.remove(&id) {
                let msg = match fail {
                    Some(reason) => ClientMsg::Unavailable(reason),
                    None => ClientMsg::Done(outcome),
                };
                let _ = tx.send(msg);
            }
        }
    }
}
