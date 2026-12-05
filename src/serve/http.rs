use std::collections::{BTreeMap, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, mpsc};

use crate::engine::{BatchSample, Engine};
use crate::json::{json_escape, parse_json, JVal};
use crate::kv_native::{KvNative, Placement};
use crate::paged::KV_BLK;
use crate::specdec::SpecCfg;
use crate::tokenizer::Tokenizer;
use super::openai::*;
use super::scheduler::*;
use super::*;

// ============================================================================
// Zero-dependency HTTP/SSE server for `inkling serve-paged` (no persona adapter)
// ============================================================================
/// `contexts` entries name a published context, a copy count and the page-aligned position it is
/// inserted at; `from_page` and `pages` mount a page range of it instead of the whole (`pages`
/// absent or 0: through its end). The adapter invents no offset: a missing `at` is an error, not a
/// prefix.
fn parse_contexts(json: &crate::json::JVal) -> Result<Vec<CtxAttach>, String> {
    let Some(arr) = json.get("contexts").and_then(|v| v.as_arr()) else { return Ok(Vec::new()); };
    let mut out = Vec::with_capacity(arr.len());
    for c in arr {
        let id = c.get("id").and_then(|x| x.as_u64()).ok_or("each context needs an id")?;
        let gain = c.get("gain").and_then(|x| x.as_u64()).map(|g| g.max(1) as usize).unwrap_or(1);
        let at = c.get("at").and_then(|x| x.as_u64()).ok_or("each context needs a page-aligned at")? as usize;
        let field = |k: &str| c.get(k).and_then(|x| x.as_u64()).map(|v| v as usize);
        let (from_page, pages) = (field("from_page").unwrap_or(0), field("pages").unwrap_or(0));
        out.push(if from_page == 0 && pages == 0 { CtxAttach::new(id, gain, at) }
                 else { CtxAttach::range(id, gain, at, from_page, pages) });
    }
    Ok(out)
}

/// One step of the canonical token/span request. `write` supplies the tokens this request computes;
/// `map` supplies whole pages of a published span at the plan's current frontier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum KvStep {
    Write(Vec<u32>),
    Map { id: u64, from_page: u32, pages: u32 },
}

fn parse_tokens(v: &JVal, what: &str) -> Result<Vec<u32>, String> {
    let arr = v.as_arr().ok_or_else(|| format!("{what} must be an array of token ids"))?;
    arr.iter().map(|x| {
        if x.as_f64().is_some_and(|n| n < 0.0) { return Err(format!("{what} has a negative token id")); }
        let n = x.as_u64().ok_or_else(|| format!("{what} has a non-numeric token id"))?;
        if n > u32::MAX as u64 { return Err(format!("{what} token id {n} is not a u32")); }
        Ok(n as u32)
    }).collect()
}

fn parse_kv_steps(json: &JVal) -> Result<Vec<KvStep>, String> {
    let arr = json.get("steps").and_then(|v| v.as_arr())
        .ok_or("a kv request needs a steps array")?;
    if arr.is_empty() { return Err("a kv request needs at least one step".into()); }
    let mut out = Vec::with_capacity(arr.len());
    for s in arr {
        if s.get("write").is_some() && s.get("map").is_some() {
            return Err("a step cannot be both write and map".into());
        }
        if let Some(t) = s.get("write") {
            let toks = parse_tokens(t, "write")?;
            if toks.is_empty() { return Err("a write step needs at least one token".into()); }
            out.push(KvStep::Write(toks));
        } else if let Some(m) = s.get("map") {
            let id = m.get("id").and_then(|x| x.as_u64())
                .ok_or("a map step needs an id")?;
            let u32_field = |k: &str| -> Result<u32, String> {
                let n = m.get(k).and_then(|x| x.as_u64()).unwrap_or(0);
                if n > u32::MAX as u64 { return Err(format!("map {k} {n} is not a u32")); }
                Ok(n as u32)
            };
            out.push(KvStep::Map { id, from_page: u32_field("from_page")?, pages: u32_field("pages")? });
        } else {
            return Err("each step needs write or map".into());
        }
    }
    Ok(out)
}


#[derive(Clone)]
pub struct ServeHttpCfg {
    pub port: u16,
    pub max_batch: usize,
    pub default_temp: f32,
    pub default_top_k: usize,
    pub default_top_p: f32,
    pub default_effort: String,
    pub default_system: String,
    pub base_seed: u64,
    pub prefix_sharing: bool,
    pub chunk_reuse: bool,
    pub chunk_swa_replay: usize,
    pub host_cache_mib: usize,
    pub ikv_paths: Vec<String>,
    pub cpu_offload: bool,
    pub spec: SpecCfg,
    pub model_id: String,
    pub vision: Option<Arc<crate::vision::VisionEncoder>>,
}

pub(super) enum ClientMsg {
    Token(u32),
    Done(SeqOutcome),
    /// The request was admitted but the scheduler could not serve it (insufficient KV capacity).
    /// Distinct from `Error` (a rejected request) because the caller may retry successfully later.
    Unavailable(String),
    Error(String),
}

pub(super) struct IncomingReq {
    pub(super) req: ServeReq,
    pub(super) thinking_budget: Option<ThinkingBudget>,
    pub(super) embd_overrides: Vec<(usize, Vec<f32>)>,
    pub(super) tx: mpsc::Sender<ClientMsg>,
    pub(super) cancel_flag: Arc<std::sync::atomic::AtomicBool>,
}

pub(super) enum BusCmd {
    Publish { tokens: Vec<u32>, sender: String, summary: String, ttl: u64, mode: String, tx: mpsc::Sender<Result<String, String>> },
    Release { id: u64, tx: mpsc::Sender<Result<String, String>> },
    Demote { id: u64, tx: mpsc::Sender<Result<String, String>> },
    Info { id: u64, tx: mpsc::Sender<Result<String, String>> },
    List { tx: mpsc::Sender<Result<String, String>> },
}

pub(super) enum KvCmd {
    Serve {
        steps: Vec<KvStep>,
        max_new: usize,
        seed: u64,
        sample: BatchSample,
        tx: mpsc::Sender<ClientMsg>,
    },
}

pub(super) enum IkvCmd {
    Mount {
        path: String,
        start_tok: Option<usize>,
        end_tok: Option<usize>,
        tx: mpsc::Sender<Result<String, String>>,
    },
    Pack {
        text: String,
        label: String,
        bos_sink: usize,
        out_path: String,
        mount: bool,
        tx: mpsc::Sender<Result<String, String>>,
    },
}

pub(super) struct HttpShared {
    pub(super) incoming: VecDeque<IncomingReq>,
    pub(super) ikv_cmds: VecDeque<IkvCmd>,
    pub(super) bus_cmds: VecDeque<BusCmd>,
    pub(super) kv_cmds: VecDeque<KvCmd>,
    pub(super) stats: ServeStats,
    pub(super) bus_stats: crate::shared_kv::KvStats,
    pub(super) max_ctx: usize,
    pub(super) max_full_toks: usize,
    pub(super) streams: usize,
    pub(super) kv8: bool,
    pub(super) kv4: bool,
    pub(super) loop_cd: f32,
}


/// Start the multi-stream paged HTTP server (`inkling serve-paged`).
/// Endpoints: `GET /health`, `GET /stats`, `GET /v1/models`, `POST /generate`,
/// `POST /v1/completions`, `POST /v1/chat/completions` (full Inkling-2-Mini chat template,
/// `tools` / `tool_calls`, `reasoning_content`, and OpenAI `chat.completion.chunk` SSE streaming).
pub fn run_serve_paged(eng: &Engine, tk: Tokenizer, cfg: ServeHttpCfg) {
    let addr = format!("0.0.0.0:{}", cfg.port);
    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| panic!("bind {addr}: {e}"));
    let max_full_toks = {
        let pg = eng.paged.borrow();
        pg.as_ref().map(|p| p.full.n_pages * KV_BLK).unwrap_or(eng.max_ctx)
    };
    eprintln!(
        "[inkling serve-paged] listening on http://{addr} (model={}, max_batch={}, max_ctx={}, kv8={}, kv4={}, loop_cd={}, prefill_fast={}, prefix_sharing={}, chunk_reuse={}, swa_replay={}, host_cache_mib={}, cpu_offload={}, spec_draft={}, ikv={})",
        cfg.model_id, cfg.max_batch, eng.max_ctx, eng.kv8, eng.kv4, eng.loop_cd.get(), eng.prefill_fast(),
        cfg.prefix_sharing, cfg.chunk_reuse, cfg.chunk_swa_replay, cfg.host_cache_mib, cfg.cpu_offload, cfg.spec.max_draft, cfg.ikv_paths.len()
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
            kv4: eng.kv4,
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
    let mut clients: BTreeMap<u64, (mpsc::Sender<ClientMsg>, Arc<std::sync::atomic::AtomicBool>)> = BTreeMap::new();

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
                    let _ = tx.send(res);
                }
                IkvCmd::Pack { text, label, bos_sink, out_path, mount, tx } => {
                    // Check slot + page budget (preserving active reservations!) before running pack_ikv.
                    let aligned_n = (tk_arc.encode(&text, false).len() / KV_BLK) * KV_BLK;
                    let opts = crate::ikv::PackOpts { bos_sink, ..Default::default() };
                    let (need_swa, need_full) = opts.page_demand(aligned_n, eng.chunk);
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
                            .map_err(|e| e.to_string())
                            .and_then(|h| {
                                if mount {
                                    engine.mount_ikv(outp)?;
                                }
                                Ok(format!("{{\"status\":\"packed\",\"path\":{},\"label\":{},\"tokens\":{},\"pages\":{},\"swa_pages\":{},\"bos_stripped\":{},\"mode\":{},\"mounted\":{}}}\n",
                                    json_escape(&out_path), json_escape(&h.label), h.n_tokens, h.n_pages, h.n_swa_pages, h.bos_stripped, json_escape(h.mode.name()), mount))
                            });
                        engine.free_slots.push_back(slot);
                        let _ = tx.send(res);
                    } else if engine.active.is_empty() {
                        let _ = tx.send(Err("insufficient paged KV capacity for pack-ikv".into()));
                    } else {
                        // Defer until an active sequence finishes and frees slots/pages.
                        let (lock, _) = &*shared;
                        lock.lock().unwrap().ikv_cmds.push_front(IkvCmd::Pack { text, label, bos_sink, out_path, mount, tx });
                    }
                }
            }
        }
        for cmd in pending_kv {
            match cmd {
                KvCmd::Serve { steps, max_new, seed, sample, tx } => {
                    let mut plan = Placement::new();
                    let mut build = Ok(());
                    for step in steps {
                        build = match step {
                            KvStep::Write(toks) => plan.append(&toks).map_err(|e| e.to_string()),
                            KvStep::Map { id, from_page, pages } =>
                                plan.map(&engine, id, from_page, pages, 1).map_err(|e| e.to_string()),
                        };
                        if build.is_err() { break; }
                    }
                    let result = build.and_then(|_| engine.kv_serve(&plan, max_new, seed, sample)
                        .map_err(|e| e.to_string()));
                    match result {
                        Ok(id) => {
                            clients.insert(id, (tx, Arc::new(std::sync::atomic::AtomicBool::new(false))));
                        }
                        Err(e) => { let _ = tx.send(ClientMsg::Error(e)); }
                    }
                }
            }
        }
        for cmd in pending_bus {
            match cmd {
                BusCmd::Publish { tokens, sender, summary, ttl, mode, tx } => {
                    let body = match engine.publish_context(&tokens, &sender, &summary, ttl, &mode) {
                        Ok((id, notice)) => {
                            let info = engine.shared_list().into_iter().find(|c| c.id == id);
                            Ok(match info {
                                Some(c) => format!("{{\"status\":\"published\",\"id\":{id},\"tokens\":{},\"pages\":{},\"notice\":{}}}\n",
                                                   c.tokens, c.pages, json_escape(&notice)),
                                None => format!("{{\"status\":\"published\",\"id\":{id},\"notice\":{}}}\n", json_escape(&notice)),
                            })
                        }
                        Err(e) => Err(e),
                    };
                    let _ = tx.send(body);
                }
                BusCmd::Release { id, tx } => {
                    let res = engine.release_peer(id)
                        .map(|_| format!("{{\"status\":\"released\",\"id\":{id}}}\n"));
                    let _ = tx.send(res);
                }
                BusCmd::Demote { id, tx } => {
                    use crate::kv_native::KvNative;
                    let res = engine.kv_demote(id)
                        .map(|_| format!("{{\"status\":\"demoted\",\"id\":{id},\"tier\":\"{}\"}}\n",
                                         engine.kv_tier(id).map_or("unknown", |t| t.label())));
                    let _ = tx.send(res.map_err(|e| e.to_string()));
                }
                BusCmd::Info { id, tx } => {
                    let body = engine.shared_list().into_iter().find(|c| c.id == id)
                        .map(|c| format!(
                            "{{\"id\":{},\"tier\":\"{}\",\"tokens\":{},\"pages\":{},\"refcount\":{},\"leases\":{},\"ttl\":{},\"kind\":\"{}\"}}\n",
                            c.id, c.tier.label(), c.tokens, c.pages, c.refcount, c.leases, c.ttl, c.kind.label()))
                        .ok_or_else(|| format!("unknown context {id}"));
                    let _ = tx.send(body);
                }
                BusCmd::List { tx } => {
                    let mut body = String::from("[");
                    for (i, c) in engine.shared_list().into_iter().enumerate() {
                        if i > 0 { body.push(','); }
                        body.push_str(&format!(
                            "{{\"id\":{},\"sender\":{},\"summary\":{},\"tokens\":{},\"pages\":{},\"attached\":{},\"leases\":{},\"ttl\":{},\"kind\":\"{}\",\"tier\":\"{}\"}}",
                            c.id, json_escape(&c.sender), json_escape(&c.summary), c.tokens, c.pages,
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
            lock.lock().unwrap().stats = engine.stats();
        }

        // Cancel any requests whose HTTP client disconnected.
        let cancelled_ids: Vec<u64> = clients.iter()
            .filter(|(_, (_, cf))| cf.load(std::sync::atomic::Ordering::Relaxed))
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
            for (id, tok) in ev.emitted {
                if let Some((tx, cf)) = clients.get(&id) {
                    if tx.send(ClientMsg::Token(tok)).is_err() {
                        cf.store(true, std::sync::atomic::Ordering::Relaxed);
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
            if had_finish || engine.stats.decode_steps & 15 == 0 {
                let (lock, _) = &*shared;
                lock.lock().unwrap().stats = engine.stats();
            }
        }
    }
}

pub(super) fn write_http_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) {
    let hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

pub(super) fn read_chunked_body<R: BufRead>(reader: &mut R, limit: usize) -> Result<Vec<u8>, ()> {
    let mut out = Vec::new();
    loop {
        let mut sz_line = String::new();
        if reader.read_line(&mut sz_line).unwrap_or(0) == 0 { return Err(()); }
        let hex = sz_line.trim().split(';').next().unwrap_or("").trim();
        let sz = usize::from_str_radix(hex, 16).map_err(|_| ())?;
        if sz == 0 {
            let mut trailer = String::new();
            let _ = reader.read_line(&mut trailer);
            break;
        }
        let Some(need) = out.len().checked_add(sz) else { return Err(()); };
        if need > limit { return Err(()); }
        let start = out.len();
        out.resize(need, 0);
        reader.read_exact(&mut out[start..]).map_err(|_| ())?;
        let mut crlf = [0u8; 2];
        let _ = reader.read_exact(&mut crlf);
    }
    Ok(out)
}

pub(super) fn handle_http_conn(
    mut stream: TcpStream,
    shared: Arc<(Mutex<HttpShared>, Condvar)>,
    tk: Arc<Tokenizer>,
    cfg: ServeHttpCfg,
    seed_bump: u64,
) {
    let mut reader = BufReader::new(match stream.try_clone() { Ok(s) => s, Err(_) => return });
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 { return; }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 { return; }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or(parts[1]);

    let mut content_len = 0usize;
    let mut is_chunked = false;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 { break; }
        let trimmed = line.trim();
        if trimmed.is_empty() { break; }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            } else if k.eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            }
        }
    }

    if method == "OPTIONS" {
        write_http_response(&mut stream, "204 No Content", "text/plain", "");
        return;
    }

    if method == "GET" && path == "/health" {
        let g = shared.0.lock().unwrap();
        let body = format!(
            "{{\"status\":\"ok\",\"streams\":{},\"max_ctx\":{},\"kv8\":{},\"kv4\":{},\"loop_cd\":{}}}\n",
            g.streams, g.max_ctx, g.kv8, g.kv4, g.loop_cd
        );
        write_http_response(&mut stream, "200 OK", "application/json", &body);
        return;
    }

    if method == "GET" && (path == "/v1/models" || path == "/models") {
        let (max_ctx, model_id) = {
            let g = shared.0.lock().unwrap();
            (g.max_ctx, cfg.model_id.clone())
        };
        let def_eff = match cfg.default_effort.trim() {
            "none" | "minimal" | "low" | "medium" | "high" | "xhigh" => cfg.default_effort.trim(),
            "max" => "xhigh",
            _ => "high",
        };
        let max_out = max_ctx;
        let in_mods = if cfg.vision.is_some() { "[\"text\",\"image\"]" } else { "[\"text\"]" };
        let body = format!(
            "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"inkling\",\"context_length\":{max_ctx},\"context_window\":{max_ctx},\"max_model_len\":{max_ctx},\"max_output_tokens\":{max_out},\"capabilities\":{{\"reasoning_efforts\":[\"none\",\"minimal\",\"low\",\"medium\",\"high\",\"xhigh\"],\"default_reasoning_effort\":{}}},\"supported_reasoning_levels\":[\"none\",\"minimal\",\"low\",\"medium\",\"high\",\"xhigh\"],\"default_reasoning_level\":{},\"interleaved\":{{\"field\":\"reasoning_content\"}},\"modalities\":{{\"input\":{in_mods},\"output\":[\"text\"]}}}}]}}\n",
            json_escape(&model_id), json_escape(def_eff), json_escape(def_eff)
        );
        write_http_response(&mut stream, "200 OK", "application/json", &body);
        return;
    }

    if method == "GET" && path == "/context/stats" {
        let (lock, _) = &*shared;
        let mut g = lock.lock().unwrap();
        let st = g.bus_stats.clone();
        let body = format!(
            "{{\"published\":{},\"copied\":{},\"zeroed\":{},\"released\":{},\"attached\":{},\"detached\":{},\"expired\":{},\"denied\":{},\"live\":{},\"live_pages\":{},\"live_cs_bytes\":{},\"attached_contexts\":{}}}\n",
            st.published, st.copied, st.zeroed, st.released, st.attached, st.detached, st.expired,
            st.denied, st.live, st.live_pages, st.live_cs_bytes, st.attached_ctx
        );
        let _ = &mut g;
        drop(g);
        write_http_response(&mut stream, "200 OK", "application/json", &body);
        return;
    }

    if method == "GET" && path == "/stats" {
        let s = shared.0.lock().unwrap().stats;
        let body = format!(
            "{{\"admitted\":{},\"rejected\":{},\"completed\":{},\"cancelled\":{},\"queued\":{},\"prefilling\":{},\"decoding\":{},\"prompt_tokens\":{},\"cached_tokens\":{},\"gen_tokens\":{},\"prefill_chunks\":{},\"decode_steps\":{},\"peak_batch\":{},\"prefix_hits\":{},\"prefix_entries\":{},\"prefix_evictions\":{},\"chunk_hits\":{},\"chunk_entries\":{},\"chunk_reused_tokens\":{},\"span_injected_tokens\":{},\"scr_edits\":{},\"scr_replayed_tokens\":{},\"mount_replayed_tokens\":{},\"host_spills\":{},\"host_promotions\":{},\"host_prefix_entries\":{},\"host_chunk_entries\":{},\"host_cache_bytes\":{},\"mounted_ikv\":{},\"free_swa_pages\":{},\"total_swa_pages\":{},\"free_full_pages\":{},\"total_full_pages\":{},\"reserved_swa_pages\":{},\"reserved_full_pages\":{},\"cpu_demotions\":{},\"cpu_promotions\":{},\"cpu_decode_tokens\":{},\"spec_rounds\":{},\"spec_proposed\":{},\"spec_accepted\":{}}}\n",
            s.admitted, s.rejected, s.completed, s.cancelled, s.queued, s.prefilling, s.decoding,
            s.prompt_tokens, s.cached_tokens, s.gen_tokens, s.prefill_chunks, s.decode_steps,
            s.peak_batch, s.prefix_hits, s.prefix_entries, s.prefix_evictions,
            s.chunk_hits, s.chunk_entries, s.chunk_reused_tokens, s.span_injected_tokens, s.scr_edits, s.scr_replayed_tokens, s.mount_replayed_tokens,
            s.host_spills, s.host_promotions, s.host_prefix_entries, s.host_chunk_entries,
            s.host_cache_bytes, s.mounted_ikv,
            s.free_swa_pages, s.total_swa_pages, s.free_full_pages, s.total_full_pages,
            s.reserved_swa_pages, s.reserved_full_pages,
            s.cpu_demotions, s.cpu_promotions, s.cpu_decode_tokens,
            s.spec.verify_rounds, s.spec.draft_proposed, s.spec.draft_accepted
        );
        write_http_response(&mut stream, "200 OK", "application/json", &body);
        return;
    }

    if method == "GET" && path == "/context" {
        let (tx, rx) = mpsc::channel();
        {
            let (lock, cvar) = &*shared;
            let mut g = lock.lock().unwrap();
            g.bus_cmds.push_back(BusCmd::List { tx });
            cvar.notify_one();
        }
        match rx.recv() {
            Ok(Ok(body)) => write_http_response(&mut stream, "200 OK", "application/json", &body),
            Ok(Err(e)) => write_http_response(&mut stream, "500 Internal Server Error", "application/json", &format!("{{\"error\":{}}}\n", json_escape(&e))),
            Err(_) => write_http_response(&mut stream, "500 Internal Server Error", "application/json", "{\"error\":\"scheduler closed\"}\n"),
        }
        return;
    }

    if method == "GET" && path.starts_with("/kv/") {
        let Some(id) = path.strip_prefix("/kv/").and_then(|s| s.parse::<u64>().ok()) else {
            write_http_response(&mut stream, "400 Bad Request", "application/json", "{\"error\":\"bad span id\"}\n");
            return;
        };
        let (tx, rx) = mpsc::channel();
        {
            let (lock, cvar) = &*shared;
            let mut g = lock.lock().unwrap();
            g.bus_cmds.push_back(BusCmd::Info { id, tx });
            cvar.notify_one();
        }
        match rx.recv() {
            Ok(Ok(body)) => write_http_response(&mut stream, "200 OK", "application/json", &body),
            Ok(Err(e)) => write_http_response(&mut stream, "404 Not Found", "application/json", &format!("{{\"error\":{}}}\n", json_escape(&e))),
            Err(_) => write_http_response(&mut stream, "500 Internal Server Error", "application/json", "{\"error\":\"scheduler closed\"}\n"),
        }
        return;
    }

    if method != "POST" || !matches!(path, "/generate" | "/v1/completions" | "/v1/chat/completions" | "/v1/kv/serve" | "/v1/ikv/mount" | "/v1/ikv/pack" | "/context/publish" | "/context/release" | "/context/demote") {
        write_http_response(&mut stream, "404 Not Found", "application/json", "{\"error\":\"not found\"}\n");
        return;
    }

    const MAX_BODY: usize = 32 << 20;
    let body_bytes = if is_chunked {
        match read_chunked_body(&mut reader, MAX_BODY) {
            Ok(b) => b,
            Err(()) => {
                write_http_response(&mut stream, "400 Bad Request", "application/json", "{\"error\":\"bad chunked body\"}\n");
                return;
            }
        }
    } else {
        let mut b = vec![0u8; content_len.min(MAX_BODY)];
        if reader.read_exact(&mut b).is_err() {
            write_http_response(&mut stream, "400 Bad Request", "application/json", "{\"error\":\"short body\"}\n");
            return;
        }
        b
    };
    let body_str = String::from_utf8_lossy(&body_bytes);
    let json = match parse_json(&body_str) {
        Ok(v) => v,
        Err(e) => {
            let msg = format!("{{\"error\":{}}}\n", json_escape(&e));
            write_http_response(&mut stream, "400 Bad Request", "application/json", &msg);
            return;
        }
    };

    if path == "/v1/kv/serve" {
        let steps = match parse_kv_steps(&json) {
            Ok(s) => s,
            Err(e) => {
                write_http_response(&mut stream, "400 Bad Request", "application/json",
                                    &format!("{{\"error\":{}}}\n", json_escape(&e)));
                return;
            }
        };
        let cap = shared.0.lock().unwrap().max_ctx;
        let max_new = json.get("max_new").and_then(|v| v.as_f64())
            .map(|x| (x.max(1.0) as usize).min(cap)).unwrap_or(16);
        let seed = json.get("seed").and_then(|v| v.as_f64())
            .map(|x| x as u64).unwrap_or(cfg.base_seed.wrapping_add(seed_bump));
        let sample = BatchSample {
            temp: json.get("temperature").and_then(|v| v.as_f64()).map(|x| x as f32)
                .unwrap_or(cfg.default_temp),
            top_k: json.get("top_k").and_then(|v| v.as_f64()).map(|x| x.max(1.0) as usize)
                .unwrap_or(cfg.default_top_k),
            top_p: json.get("top_p").and_then(|v| v.as_f64()).map(|x| x as f32)
                .unwrap_or(cfg.default_top_p),
        };
        let (tx, rx) = mpsc::channel();
        {
            let (lock, cvar) = &*shared;
            let mut g = lock.lock().unwrap();
            g.kv_cmds.push_back(KvCmd::Serve { steps, max_new, seed, sample, tx });
            cvar.notify_one();
        }
        loop {
            match rx.recv() {
                Ok(ClientMsg::Done(o)) => {
                    let ids = o.tokens.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",");
                    let body = format!(
                        "{{\"id\":{},\"tokens\":[{ids}],\"prompt_tokens\":{},\"cached_tokens\":{}}}\n",
                        o.id, o.prompt_tokens, o.cached_tokens);
                    write_http_response(&mut stream, "200 OK", "application/json", &body);
                    break;
                }
                Ok(ClientMsg::Error(e)) | Ok(ClientMsg::Unavailable(e)) => {
                    write_http_response(&mut stream, "400 Bad Request", "application/json",
                                        &format!("{{\"error\":{}}}\n", json_escape(&e)));
                    break;
                }
                Ok(ClientMsg::Token(_)) => {}
                Err(_) => {
                    write_http_response(&mut stream, "500 Internal Server Error", "application/json",
                                        "{\"error\":\"scheduler closed\"}\n");
                    break;
                }
            }
        }
        return;
    }

    if path == "/v1/ikv/mount" {
        let Some(p) = json.get("path").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else {
            write_http_response(&mut stream, "400 Bad Request", "application/json", "{\"error\":\"missing path\"}\n");
            return;
        };
        let start_tok = json.get("start_tok").and_then(|v| v.as_f64()).map(|x| x.max(0.0) as usize);
        let end_tok = json.get("end_tok").and_then(|v| v.as_f64()).map(|x| x.max(0.0) as usize);
        if start_tok.is_some() != end_tok.is_some() {
            write_http_response(&mut stream, "400 Bad Request", "application/json", "{\"error\":\"both start_tok and end_tok are required for slice mount\"}\n");
            return;
        }
        let (tx, rx) = mpsc::channel();
        {
            let (lock, cvar) = &*shared;
            let mut g = lock.lock().unwrap();
            g.ikv_cmds.push_back(IkvCmd::Mount { path: p.to_string(), start_tok, end_tok, tx });
            cvar.notify_one();
        }
        match rx.recv() {
            Ok(Ok(body)) => write_http_response(&mut stream, "200 OK", "application/json", &body),
            Ok(Err(e)) => write_http_response(&mut stream, "400 Bad Request", "application/json", &format!("{{\"error\":{}}}\n", json_escape(&e))),
            Err(_) => write_http_response(&mut stream, "500 Internal Server Error", "application/json", "{\"error\":\"scheduler closed\"}\n"),
        }
        return;
    }

    if path == "/v1/ikv/pack" {
        let Some(out_path) = json.get("out").or_else(|| json.get("path")).and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else {
            write_http_response(&mut stream, "400 Bad Request", "application/json", "{\"error\":\"missing out path\"}\n");
            return;
        };
        let text = if let Some(t) = json.get("text").and_then(|v| v.as_str()) {
            t.to_string()
        } else if let Some(fp) = json.get("file").and_then(|v| v.as_str()) {
            match std::fs::read_to_string(fp) {
                Ok(s) => s,
                Err(e) => {
                    write_http_response(&mut stream, "400 Bad Request", "application/json", &format!("{{\"error\":{}}}\n", json_escape(&e.to_string())));
                    return;
                }
            }
        } else {
            write_http_response(&mut stream, "400 Bad Request", "application/json", "{\"error\":\"missing text or file\"}\n");
            return;
        };
        let label = json.get("label").and_then(|v| v.as_str())
            .or_else(|| json.get("file").and_then(|v| v.as_str()))
            .unwrap_or(out_path).to_string();
        let bos_sink = json.get("bos_sink").and_then(|v| v.as_f64()).map(|x| x.max(0.0) as usize).unwrap_or(crate::ikv::DEFAULT_BOS_SINK);
        let mount = json.get("mount").and_then(|v| v.as_bool()).unwrap_or(true);
        let (tx, rx) = mpsc::channel();
        {
            let (lock, cvar) = &*shared;
            let mut g = lock.lock().unwrap();
            g.ikv_cmds.push_back(IkvCmd::Pack { text, label, bos_sink, out_path: out_path.to_string(), mount, tx });
            cvar.notify_one();
        }
        match rx.recv() {
            Ok(Ok(body)) => write_http_response(&mut stream, "200 OK", "application/json", &body),
            Ok(Err(e)) => write_http_response(&mut stream, "400 Bad Request", "application/json", &format!("{{\"error\":{}}}\n", json_escape(&e))),
            Err(_) => write_http_response(&mut stream, "500 Internal Server Error", "application/json", "{\"error\":\"scheduler closed\"}\n"),
        }
        return;
    }

    if path == "/context/publish" {
        let tokens = if let Some(arr) = json.get("tokens") {
            match parse_tokens(arr, "tokens") {
                Ok(t) => t,
                Err(e) => {
                    write_http_response(&mut stream, "400 Bad Request", "application/json",
                                        &format!("{{\"error\":{}}}\n", json_escape(&e)));
                    return;
                }
            }
        } else if let Some(text) = json.get("text").and_then(|v| v.as_str()) {
            tk.encode(text, true)
        } else {
            Vec::new()
        };
        if tokens.is_empty() {
            write_http_response(&mut stream, "400 Bad Request", "application/json", "{\"error\":\"missing tokens or text\"}\n");
            return;
        }
        let sender = json.get("sender").and_then(|v| v.as_str()).unwrap_or("peer").to_string();
        let summary = json.get("summary").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let ttl = json.get("ttl").and_then(|v| v.as_f64()).map(|x| x.max(0.0) as u64).unwrap_or(0);
        let mode = json.get("mode").and_then(|v| v.as_str()).unwrap_or("real").to_string();
        let (tx, rx) = mpsc::channel();
        {
            let (lock, cvar) = &*shared;
            let mut g = lock.lock().unwrap();
            g.bus_cmds.push_back(BusCmd::Publish { tokens, sender, summary, ttl, mode, tx });
            cvar.notify_one();
        }
        match rx.recv() {
            Ok(Ok(body)) => write_http_response(&mut stream, "200 OK", "application/json", &body),
            Ok(Err(e)) => write_http_response(&mut stream, "400 Bad Request", "application/json", &format!("{{\"error\":{}}}\n", json_escape(&e))),
            Err(_) => write_http_response(&mut stream, "500 Internal Server Error", "application/json", "{\"error\":\"scheduler closed\"}\n"),
        }
        return;
    }

    if path == "/context/release" {
        let id = json.get("id").and_then(|v| v.as_u64()).unwrap_or(0);
        let (tx, rx) = mpsc::channel();
        {
            let (lock, cvar) = &*shared;
            let mut g = lock.lock().unwrap();
            g.bus_cmds.push_back(BusCmd::Release { id, tx });
            cvar.notify_one();
        }
        match rx.recv() {
            Ok(Ok(body)) => write_http_response(&mut stream, "200 OK", "application/json", &body),
            Ok(Err(e)) => write_http_response(&mut stream, "400 Bad Request", "application/json", &format!("{{\"error\":{}}}\n", json_escape(&e))),
            Err(_) => write_http_response(&mut stream, "500 Internal Server Error", "application/json", "{\"error\":\"scheduler closed\"}\n"),
        }
        return;
    }

    if path == "/context/demote" {
        let id = json.get("id").and_then(|v| v.as_u64()).unwrap_or(0);
        let (tx, rx) = mpsc::channel();
        {
            let (lock, cvar) = &*shared;
            let mut g = lock.lock().unwrap();
            g.bus_cmds.push_back(BusCmd::Demote { id, tx });
            cvar.notify_one();
        }
        match rx.recv() {
            Ok(Ok(body)) => write_http_response(&mut stream, "200 OK", "application/json", &body),
            Ok(Err(e)) => write_http_response(&mut stream, "400 Bad Request", "application/json", &format!("{{\"error\":{}}}\n", json_escape(&e))),
            Err(_) => write_http_response(&mut stream, "500 Internal Server Error", "application/json", "{\"error\":\"scheduler closed\"}\n"),
        }
        return;
    }

    let raw = json.get("raw").and_then(|v| v.as_bool()).unwrap_or(false);
    let want_stream = json.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let req_model = json.get("model").and_then(|v| v.as_str()).unwrap_or(&cfg.model_id).to_string();
    let rc_ctl = parse_reasoning_controls(&json, &cfg.default_effort);
    let stop_seqs = parse_stop_seqs(&json);
    let n_choices = if want_stream {
        1usize
    } else {
        json.get("n").and_then(|v| v.as_f64()).map(|x| (x.max(1.0) as usize).min(cfg.max_batch)).unwrap_or(1)
    };
    let max_new_raw = json.get("max_completion_tokens")
        .or_else(|| json.get("max_tokens"))
        .or_else(|| json.get("max_new"))
        .and_then(|v| v.as_f64())
        .map(|x| x.max(1.0) as usize)
        .unwrap_or(2048);
    let temp = json.get("temperature").or_else(|| json.get("temp"))
        .and_then(|v| v.as_f64()).map(|x| x as f32).unwrap_or(cfg.default_temp);
    let top_k = json.get("top_k").and_then(|v| v.as_f64()).map(|x| x.max(1.0) as usize).unwrap_or(cfg.default_top_k);
    let top_p = json.get("top_p").and_then(|v| v.as_f64()).map(|x| x as f32).unwrap_or(cfg.default_top_p);
    let seed = json.get("seed").and_then(|v| v.as_f64()).map(|x| x as u64).unwrap_or(cfg.base_seed.wrapping_add(seed_bump));
    let contexts = match parse_contexts(&json) {
        Ok(c) => c,
        Err(e) => {
            write_http_response(&mut stream, "400 Bad Request", "application/json",
                                &format!("{{\"error\":{}}}\n", json_escape(&e)));
            return;
        }
    };

    let (prompt_toks, embd_overrides) = if path == "/v1/chat/completions" {
        match render_openai_chat_tokens(
            &json,
            &cfg.default_system,
            &cfg.default_effort,
            &tk,
            cfg.vision.as_deref(),
        ) {
            Ok(pair) => pair,
            Err(e) => {
                let msg = format!("{{\"error\":{{\"message\":{},\"type\":\"invalid_request_error\"}}}}\n", json_escape(&e));
                write_http_response(&mut stream, "400 Bad Request", "application/json", &msg);
                return;
            }
        }
    } else if let Some(p) = json.get("prompt").and_then(|v| v.as_str()) {
        let prompt_text = if raw { p.to_string() } else { format_chat_prompt(&cfg.default_system, &rc_ctl.effort, p) };
        (tk.encode(&prompt_text, true), Vec::new())
    } else {
        write_http_response(&mut stream, "400 Bad Request", "application/json", "{\"error\":\"missing prompt\"}\n");
        return;
    };
    let (max_ctx, max_full_toks) = {
        let g = shared.0.lock().unwrap();
        (g.max_ctx, g.max_full_toks)
    };
    let cap_toks = max_ctx.min(max_full_toks.saturating_sub(4 * KV_BLK));
    if prompt_toks.len() + 2 >= cap_toks {
        let msg = format!(
            "{{\"error\":{{\"message\":\"prompt length {} exceeds context limit {}\",\"type\":\"invalid_request_error\"}}}}\n",
            prompt_toks.len(), cap_toks
        );
        write_http_response(&mut stream, "400 Bad Request", "application/json", &msg);
        return;
    }
    let max_new = max_new_raw.min(cap_toks - prompt_toks.len() - 2).max(1);

    // Build optional hard thinking-token budget (`reasoning.max_tokens` / `thinking.budget_tokens`).
    let thinking_budget = rc_ctl.max_thinking_tokens.and_then(|budget| {
        let ts = tk.encode("<|content_thinking|>", true);
        let em = tk.encode("<|end_message|>", true);
        let close = tk.encode("<|end_message|><|message_model|><|content_text|>", true);
        if ts.len() == 1 && em.len() == 1 && !close.is_empty() {
            Some(ThinkingBudget {
                max_tokens: budget,
                think_start_tok: ts[0],
                end_msg_tok: em[0],
                force_close_toks: close,
            })
        } else {
            None
        }
    });

    let mut rxs = Vec::with_capacity(n_choices);
    let mut cancel_flags = Vec::with_capacity(n_choices);
    {
        let (lock, cvar) = &*shared;
        let mut g = lock.lock().unwrap();
        for ci in 0..n_choices {
            let req = ServeReq {
                prompt: prompt_toks.clone(),
                max_new,
                sample: BatchSample { temp, top_k, top_p },
                seed: seed.wrapping_add(ci as u64 * 0x9E37_79B9_7F4A_7C15),
                eos: Some(tk.eos),
                contexts: contexts.clone(),
            };
            let (tx, rx) = mpsc::channel();
            let cf = Arc::new(std::sync::atomic::AtomicBool::new(false));
            g.incoming.push_back(IncomingReq {
                req,
                thinking_budget: thinking_budget.clone(),
                embd_overrides: embd_overrides.clone(),
                tx,
                cancel_flag: cf.clone(),
            });
            rxs.push(rx);
            cancel_flags.push(cf);
        }
        cvar.notify_one();
    }

    let cmpl_id = format!("chatcmpl-{seed_bump}");
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(1700000000);

    if want_stream {
        let rx = rxs.remove(0);
        let cancel_flag = cancel_flags.remove(0);
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
        if stream.write_all(hdr.as_bytes()).is_err() {
            cancel_flag.store(true, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        if path == "/v1/chat/completions" {
            let mut parser = InklingStreamParser::new(seed_bump);
            let mut sent_role = false;
            let mut tool_count = 0usize;
            let mut reasoning_toks = 0usize;
            let mut emitted_toks = 0usize;
            let mut content_acc = String::new();
            let mut sent_up_to = 0usize;
            let max_stop_len = stop_seqs.iter().map(|s| s.len()).max().unwrap_or(0);
            let mut hit_stop = false;
            let mut final_out: Option<SeqOutcome> = None;
            let send_delta = |stream: &mut TcpStream, delta_json: &str| -> bool {
                let line = format!(
                    "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{delta_json},\"finish_reason\":null}}]}}\n\n",
                    json_escape(&cmpl_id), json_escape(&req_model)
                );
                stream.write_all(line.as_bytes()).is_ok() && stream.flush().is_ok()
            };
            while let Ok(msg) = rx.recv() {
                match msg {
                    ClientMsg::Token(t) => {
                        emitted_toks += 1;
                        let piece = tk.decode_bytes(t);
                        let is_sp = tk.is_special(t) || t == tk.eos;
                        for d in parser.push_token(&piece, is_sp) {
                            match d {
                                StreamDelta::Reasoning(s) => {
                                    reasoning_toks += 1;
                                    if !rc_ctl.include_reasoning { continue; }
                                    let role_pfx = if !sent_role { sent_role = true; "\"role\":\"assistant\"," } else { "" };
                                    let dj = format!("{{{role_pfx}\"reasoning_content\":{}}}", json_escape(&s));
                                    if !send_delta(&mut stream, &dj) {
                                        cancel_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                                        return;
                                    }
                                }
                                StreamDelta::Content(s) => {
                                    content_acc.push_str(&s);
                                    let emit_end = if !stop_seqs.is_empty() {
                                        if let Some(sp) = find_stop_pos(&content_acc, &stop_seqs) {
                                            hit_stop = true;
                                            cancel_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                                            sp
                                        } else {
                                            let mut e = content_acc.len().saturating_sub(max_stop_len.saturating_sub(1));
                                            while e > sent_up_to && !content_acc.is_char_boundary(e) { e -= 1; }
                                            e
                                        }
                                    } else {
                                        content_acc.len()
                                    };
                                    if emit_end > sent_up_to {
                                        let emit_s = &content_acc[sent_up_to..emit_end];
                                        sent_up_to = emit_end;
                                        let role_pfx = if !sent_role { sent_role = true; "\"role\":\"assistant\"," } else { "" };
                                        let dj = format!("{{{role_pfx}\"content\":{}}}", json_escape(emit_s));
                                        if !send_delta(&mut stream, &dj) {
                                            cancel_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                                            return;
                                        }
                                    }
                                    if hit_stop { break; }
                                }
                                StreamDelta::ToolCall(tc) => {
                                    let idx = tool_count;
                                    tool_count += 1;
                                    let role_pfx = if !sent_role { sent_role = true; "\"role\":\"assistant\"," } else { "" };
                                    let dj = format!(
                                        "{{{role_pfx}\"tool_calls\":[{{\"index\":{idx},\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}]}}",
                                        json_escape(&tc.id), json_escape(&tc.name), json_escape(&tc.arguments)
                                    );
                                    if !send_delta(&mut stream, &dj) {
                                        cancel_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                                        return;
                                    }
                                }
                            }
                        }
                        if hit_stop { break; }
                    }
                    ClientMsg::Done(out) => {
                        final_out = Some(out);
                        break;
                    }
                    ClientMsg::Unavailable(e) => {
                        let line = format!("data: {{\"error\":{{\"message\":{},\"type\":\"overloaded\"}}}}\n\n", json_escape(&e));
                        let _ = stream.write_all(line.as_bytes());
                        let _ = stream.flush();
                        return;
                    }
                    ClientMsg::Error(e) => {
                        let line = format!("data: {{\"error\":{{\"message\":{}}}}}\n\n", json_escape(&e));
                        let _ = stream.write_all(line.as_bytes());
                        let _ = stream.flush();
                        return;
                    }
                }
            }
            if !hit_stop {
                for d in parser.finish() {
                    match d {
                        StreamDelta::Reasoning(s) => {
                            if !rc_ctl.include_reasoning { continue; }
                            let role_pfx = if !sent_role { sent_role = true; "\"role\":\"assistant\"," } else { "" };
                            let dj = format!("{{{role_pfx}\"reasoning_content\":{}}}", json_escape(&s));
                            let _ = send_delta(&mut stream, &dj);
                        }
                        StreamDelta::Content(s) => content_acc.push_str(&s),
                        StreamDelta::ToolCall(tc) => {
                            let idx = tool_count;
                            tool_count += 1;
                            let role_pfx = if !sent_role { sent_role = true; "\"role\":\"assistant\"," } else { "" };
                            let dj = format!(
                                "{{{role_pfx}\"tool_calls\":[{{\"index\":{idx},\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}]}}",
                                json_escape(&tc.id), json_escape(&tc.name), json_escape(&tc.arguments)
                            );
                            let _ = send_delta(&mut stream, &dj);
                        }
                    }
                }
                let final_end = if !stop_seqs.is_empty() {
                    if let Some(sp) = find_stop_pos(&content_acc, &stop_seqs) {
                        hit_stop = true;
                        sp
                    } else {
                        content_acc.len()
                    }
                } else {
                    content_acc.len()
                };
                if final_end > sent_up_to {
                    let emit_s = &content_acc[sent_up_to..final_end];
                    let role_pfx = if !sent_role { "\"role\":\"assistant\"," } else { "" };
                    let dj = format!("{{{role_pfx}\"content\":{}}}", json_escape(emit_s));
                    let _ = send_delta(&mut stream, &dj);
                }
            }
            let (p_toks, c_toks, cached_toks, hit_len) = match final_out {
                Some(ref out) => (
                    out.prompt_tokens,
                    out.tokens.len(),
                    out.cached_tokens,
                    out.tokens.len() >= max_new && out.tokens.last() != Some(&tk.eos),
                ),
                None => (prompt_toks.len(), emitted_toks, 0, false),
            };
            let finish_reason = if hit_stop { "stop" } else if tool_count > 0 { "tool_calls" } else if hit_len { "length" } else { "stop" };
            let total_toks = p_toks + c_toks;
            let end_line = format!(
                "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{p_toks},\"completion_tokens\":{c_toks},\"total_tokens\":{total_toks},\"prompt_tokens_details\":{{\"cached_tokens\":{cached_toks}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{reasoning_toks}}}}}}}\n\ndata: [DONE]\n\n",
                json_escape(&cmpl_id), json_escape(&req_model), json_escape(finish_reason)
            );
            let _ = stream.write_all(end_line.as_bytes());
            let _ = stream.flush();
            return;
        } else {
            let mut raw_utf8: Vec<u8> = Vec::new();
            let mut text_acc = String::new();
            let mut sent_up_to = 0usize;
            let max_stop_len = stop_seqs.iter().map(|s| s.len()).max().unwrap_or(0);
            let mut hit_stop = false;
            let mut emitted_toks = 0usize;
            let mut final_out: Option<SeqOutcome> = None;
            while let Ok(msg) = rx.recv() {
                match msg {
                    ClientMsg::Token(t) => {
                        emitted_toks += 1;
                        if t == tk.eos { continue; }
                        raw_utf8.extend_from_slice(&tk.decode_bytes(t));
                        drain_valid_utf8(&mut raw_utf8, &mut text_acc, false);
                        let emit_end = if !stop_seqs.is_empty() {
                            if let Some(sp) = find_stop_pos(&text_acc, &stop_seqs) {
                                hit_stop = true;
                                cancel_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                                sp
                            } else {
                                let mut e = text_acc.len().saturating_sub(max_stop_len.saturating_sub(1));
                                while e > sent_up_to && !text_acc.is_char_boundary(e) { e -= 1; }
                                e
                            }
                        } else {
                            text_acc.len()
                        };
                        if emit_end > sent_up_to {
                            let emit_s = &text_acc[sent_up_to..emit_end];
                            sent_up_to = emit_end;
                            let line = format!("data: {{\"token\":{t},\"text\":{}}}\n\n", json_escape(emit_s));
                            if stream.write_all(line.as_bytes()).is_err() || stream.flush().is_err() {
                                cancel_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                                return;
                            }
                        }
                        if hit_stop { break; }
                    }
                    ClientMsg::Done(out) => {
                        final_out = Some(out);
                        break;
                    }
                    ClientMsg::Unavailable(e) => {
                        let line = format!("data: {{\"error\":{{\"message\":{},\"type\":\"overloaded\"}}}}\n\n", json_escape(&e));
                        let _ = stream.write_all(line.as_bytes());
                        let _ = stream.flush();
                        return;
                    }
                    ClientMsg::Error(e) => {
                        let line = format!("data: {{\"error\":{}}}\n\n", json_escape(&e));
                        let _ = stream.write_all(line.as_bytes());
                        let _ = stream.flush();
                        return;
                    }
                }
            }
            if !hit_stop {
                drain_valid_utf8(&mut raw_utf8, &mut text_acc, true);
            }
            if !hit_stop && text_acc.len() > sent_up_to {
                let emit_end = find_stop_pos(&text_acc, &stop_seqs).unwrap_or(text_acc.len());
                if emit_end > sent_up_to {
                    let line = format!("data: {{\"token\":0,\"text\":{}}}\n\n", json_escape(&text_acc[sent_up_to..emit_end]));
                    let _ = stream.write_all(line.as_bytes());
                }
            }
            let (p_toks, cached_toks, gen_toks) = match final_out {
                Some(ref out) => (out.prompt_tokens, out.cached_tokens, out.tokens.len()),
                None => (prompt_toks.len(), 0, emitted_toks),
            };
            let line = format!(
                "data: {{\"done\":true,\"prompt_tokens\":{p_toks},\"cached_tokens\":{cached_toks},\"gen_tokens\":{gen_toks}}}\n\ndata: [DONE]\n\n"
            );
            let _ = stream.write_all(line.as_bytes());
            let _ = stream.flush();
            return;
        }
    } else {
        let mut outcomes: Vec<SeqOutcome> = Vec::with_capacity(n_choices);
        for rx in rxs {
            while let Ok(msg) = rx.recv() {
                match msg {
                    ClientMsg::Token(_) => {}
                    ClientMsg::Done(outcome) => {
                        outcomes.push(outcome);
                        break;
                    }
                    ClientMsg::Unavailable(e) => {
                        for cf in &cancel_flags {
                            cf.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        // admitted but the pool could not serve it; the caller may retry later
                        let body = format!("{{\"error\":{{\"message\":{},\"type\":\"overloaded\"}}}}\n", json_escape(&e));
                        write_http_response(&mut stream, "503 Service Unavailable", "application/json", &body);
                        return;
                    }
                    ClientMsg::Error(e) => {
                        for cf in &cancel_flags {
                            cf.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        // admission errors are permanent (bad id, over-long prompt): 429 would tell an
                        // agent to retry forever
                        let body = format!("{{\"error\":{{\"message\":{},\"type\":\"invalid_request_error\"}}}}\n", json_escape(&e));
                        write_http_response(&mut stream, "400 Bad Request", "application/json", &body);
                        return;
                    }
                }
            }
        }
        if outcomes.is_empty() {
            return;
        }
        let body = if path == "/v1/chat/completions" {
            let mut choices_json = Vec::with_capacity(outcomes.len());
            let mut total_completion = 0usize;
            let mut total_reasoning_toks = 0usize;
            for (ci, outcome) in outcomes.iter().enumerate() {
                let mut parser = InklingStreamParser::new(seed_bump.wrapping_add(ci as u64));
                let mut reasoning = String::new();
                let mut content = String::new();
                let mut tool_calls: Vec<ParsedToolCall> = Vec::new();
                for &t in &outcome.tokens {
                    let piece = tk.decode_bytes(t);
                    let is_sp = tk.is_special(t) || t == tk.eos;
                    for d in parser.push_token(&piece, is_sp) {
                        match d {
                            StreamDelta::Reasoning(s) => {
                                total_reasoning_toks += 1;
                                reasoning.push_str(&s);
                            }
                            StreamDelta::Content(s) => content.push_str(&s),
                            StreamDelta::ToolCall(tc) => tool_calls.push(tc),
                        }
                    }
                }
                for d in parser.finish() {
                    match d {
                        StreamDelta::Reasoning(s) => reasoning.push_str(&s),
                        StreamDelta::Content(s) => content.push_str(&s),
                        StreamDelta::ToolCall(tc) => tool_calls.push(tc),
                    }
                }
                let mut hit_stop = false;
                if !stop_seqs.is_empty() {
                    if let Some(sp) = find_stop_pos(&content, &stop_seqs) {
                        content.truncate(sp);
                        hit_stop = true;
                    }
                }
                let mut msg_fields = vec![format!("\"role\":\"assistant\"")];
                if rc_ctl.include_reasoning && !reasoning.is_empty() {
                    msg_fields.push(format!("\"reasoning_content\":{}", json_escape(&reasoning)));
                }
                if content.is_empty() && !tool_calls.is_empty() {
                    msg_fields.push("\"content\":null".to_string());
                } else {
                    msg_fields.push(format!("\"content\":{}", json_escape(&content)));
                }
                if !tool_calls.is_empty() {
                    let tcs_json: Vec<String> = tool_calls.iter().map(|tc| {
                        format!(
                            "{{\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
                            json_escape(&tc.id), json_escape(&tc.name), json_escape(&tc.arguments)
                        )
                    }).collect();
                    msg_fields.push(format!("\"tool_calls\":[{}]", tcs_json.join(",")));
                }
                let finish_reason = if hit_stop { "stop" } else if !tool_calls.is_empty() { "tool_calls" } else if outcome.tokens.len() >= max_new && outcome.tokens.last() != Some(&tk.eos) { "length" } else { "stop" };
                // One line per request, at the only place that sees every path's outcome: without
                // it the serve log says nothing about a generation, so a slow or runaway request
                // can only be guessed at. Set INK_SERVE_LOG=1.
                if std::env::var_os("INK_SERVE_LOG").is_some() {
                    eprintln!("[serve] req done: prompt {} tok ({} cached), gen {} tok (max {}), why {}, {} tool call(s)",
                              outcome.prompt_tokens, outcome.cached_tokens,
                              outcome.tokens.len(), max_new, finish_reason, tool_calls.len());
                }
                total_completion += outcome.tokens.len();
                choices_json.push(format!(
                    "{{\"index\":{ci},\"message\":{{{}}},\"finish_reason\":{}}}",
                    msg_fields.join(","), json_escape(finish_reason)
                ));
            }
            let prompt_tokens = outcomes[0].prompt_tokens;
            let cached_tokens = outcomes[0].cached_tokens;
            let total_toks = prompt_tokens + total_completion;
            format!(
                "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{created},\"model\":{},\"choices\":[{}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{total_reasoning_toks}}}}}}}\n",
                json_escape(&cmpl_id), json_escape(&req_model), choices_json.join(","),
                prompt_tokens, total_completion, total_toks, cached_tokens
            )
        } else {
            let outcome = &outcomes[0];
            let bytes: Vec<u8> = outcome.tokens.iter()
                .take_while(|&&t| t != tk.eos)
                .flat_map(|&t| tk.decode_bytes(t))
                .collect();
            let mut text = String::from_utf8_lossy(&bytes).to_string();
            if !stop_seqs.is_empty() {
                if let Some(sp) = find_stop_pos(&text, &stop_seqs) {
                    text.truncate(sp);
                }
            }
            format!(
                "{{\"text\":{},\"prompt_tokens\":{},\"cached_tokens\":{},\"gen_tokens\":{}}}\n",
                json_escape(&text), outcome.prompt_tokens, outcome.cached_tokens, outcome.tokens.len()
            )
        };
        write_http_response(&mut stream, "200 OK", "application/json", &body);
    }
}

/// Incrementally drain complete valid UTF-8 code points from `buf` into `out`, holding back
/// incomplete trailing multi-byte sequences until subsequent tokens arrive (or flushing lossily
/// when `flush_all` is true at end-of-stream).
pub(super) fn drain_valid_utf8(buf: &mut Vec<u8>, out: &mut String, flush_all: bool) {
    loop {
        match std::str::from_utf8(buf) {
            Ok(s) => {
                out.push_str(s);
                buf.clear();
                return;
            }
            Err(e) => {
                let valid_up_to = e.valid_up_to();
                if valid_up_to > 0 {
                    out.push_str(std::str::from_utf8(&buf[..valid_up_to]).unwrap());
                    buf.drain(..valid_up_to);
                    continue;
                }
                if let Some(bad_len) = e.error_len() {
                    out.push('\u{FFFD}');
                    buf.drain(..bad_len);
                    continue;
                }
                if flush_all && !buf.is_empty() {
                    out.push_str(&String::from_utf8_lossy(buf));
                    buf.clear();
                }
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn chunked_body_rejects_usize_overflow_without_panicking() {
        let payload = b"1\r\nA\r\nffffffffffffffff\r\n";
        let mut cur = Cursor::new(&payload[..]);
        assert!(read_chunked_body(&mut cur, 1024).is_err());
    }

    #[test]
    fn drain_valid_utf8_preserves_split_multibyte_codepoints() {
        let emoji = "🦊こんにちは";
        let raw = emoji.as_bytes();
        let mut buf = Vec::new();
        let mut out = String::new();
        for &b in raw {
            buf.push(b);
            drain_valid_utf8(&mut buf, &mut out, false);
        }
        assert_eq!(out, emoji);
        assert!(buf.is_empty());
    }

    #[test]
    fn a_kv_request_parses_writes_and_span_maps_without_text() {
        let json = parse_json(r#"{"steps":[{"write":[1,2,3]},{"map":{"id":7,"from_page":2,"pages":0}}],"max_new":4,"seed":9}"#).unwrap();
        assert_eq!(parse_kv_steps(&json).unwrap(), vec![
            KvStep::Write(vec![1, 2, 3]),
            KvStep::Map { id: 7, from_page: 2, pages: 0 },
        ]);
    }

    #[test]
    fn a_kv_request_refuses_steps_that_are_not_writes_or_maps() {
        let json = parse_json(r#"{"steps":[{"text":"hello"}]}"#).unwrap();
        assert!(parse_kv_steps(&json).is_err());
        let json = parse_json(r#"{"steps":[{"write":[4294967296]}]}"#).unwrap();
        assert!(parse_kv_steps(&json).is_err());
        let json = parse_json(r#"{"steps":[{"map":{"from_page":0}}]}"#).unwrap();
        assert!(parse_kv_steps(&json).is_err());
        let json = parse_json(r#"{"steps":[{"write":[1],"map":{"id":7}}]}"#).unwrap();
        assert!(parse_kv_steps(&json).is_err());
    }
}

