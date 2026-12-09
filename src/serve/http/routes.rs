//! Typed HTTP routes. Parsing, command submission and generation live in sibling modules.

use std::net::TcpStream;
use std::sync::atomic::AtomicBool;
use std::sync::{mpsc, Arc, Condvar, Mutex};

use crate::engine::BatchSample;
use crate::json::{json_escape, JVal};
use crate::tokenizer::Tokenizer;

use super::generation::{self, GenMode};
use super::parse::{
    opt_u32_strict, opt_u64_strict, opt_usize_strict, parse_embd, parse_kv_steps, parse_tokens,
    parse_u64_strict, parse_usize_strict,
};
use super::super::KvServeOpts;
use super::types::{BusCmd, CmdErr, HttpShared, IkvCmd, KvCmd};
use super::write_http_response;

pub(super) enum Route {
    Options,
    Get(Get),
    Post(Post),
    NotFound,
}

pub(super) enum Get {
    Health,
    Models,
    ContextStats,
    Stats,
    ContextList,
    KvInfo(u64),
}

pub(super) enum Post {
    KvServe,
    KvPublish,
    KvForget,
    Tokenize,
    Detokenize,
    IkvMount,
    IkvPack,
    ContextPublish,
    ContextRelease,
    ContextDemote,
    ChatCompletions,
    TextGenerate,
}

impl Route {
    pub(super) fn parse(method: &str, path: &str) -> Self {
        if method == "OPTIONS" { return Self::Options; }
        if method == "GET" {
            let get = match path {
                "/health" => Get::Health,
                "/v1/models" | "/models" => Get::Models,
                "/context/stats" => Get::ContextStats,
                "/stats" => Get::Stats,
                "/context" => Get::ContextList,
                _ => match path.strip_prefix("/kv/").and_then(|id| id.parse().ok()) {
                    Some(id) => Get::KvInfo(id),
                    None => return Self::NotFound,
                },
            };
            return Self::Get(get);
        }
        if method != "POST" { return Self::NotFound; }
        let post = match path {
            "/v1/kv/serve" => Post::KvServe,
            "/v1/kv/publish" => Post::KvPublish,
            "/v1/kv/forget" => Post::KvForget,
            "/v1/tokenize" | "/tokenize" => Post::Tokenize,
            "/v1/detokenize" | "/detokenize" => Post::Detokenize,
            "/v1/ikv/mount" => Post::IkvMount,
            "/v1/ikv/pack" => Post::IkvPack,
            "/context/publish" => Post::ContextPublish,
            "/context/release" => Post::ContextRelease,
            "/context/demote" => Post::ContextDemote,
            "/v1/chat/completions" => Post::ChatCompletions,
            "/generate" | "/v1/completions" => Post::TextGenerate,
            _ => return Self::NotFound,
        };
        Self::Post(post)
    }
}

type Shared = Arc<(Mutex<HttpShared>, Condvar)>;

/// Submit a scheduler command and map its typed reply to an HTTP response.
fn command_to(
    stream: &mut TcpStream,
    shared: &Shared,
    enqueue: impl FnOnce(&mut HttpShared, mpsc::Sender<Result<String, CmdErr>>),
) {
    let (tx, rx) = mpsc::channel();
    {
        let (lock, cvar) = &**shared;
        let mut g = lock.lock().unwrap();
        enqueue(&mut g, tx);
        cvar.notify_one();
    }
    match rx.recv() {
        Ok(Ok(body)) => write_http_response(stream, "200 OK", "application/json", &body),
        Ok(Err(e)) => write_http_response(
            stream,
            e.status,
            "application/json",
            &format!("{{\"error\":{}}}\n", json_escape(&e.message)),
        ),
        Err(_) => write_http_response(
            stream,
            "500 Internal Server Error",
            "application/json",
            "{\"error\":\"scheduler closed\"}\n",
        ),
    }
}

fn err_resp(stream: &mut TcpStream, status: &str, e: &str) {
    write_http_response(stream, status, "application/json",
                        &format!("{{\"error\":{}}}\n", json_escape(e)));
}

fn bad(stream: &mut TcpStream, e: &str) {
    err_resp(stream, "400 Bad Request", e);
}

pub(super) fn get(route: &Get, stream: &mut TcpStream, shared: &Shared, cfg: &super::ServeHttpCfg) {
    match route {
        Get::Health => {
            let g = shared.0.lock().unwrap();
            let body = format!(
                "{{\"status\":\"ok\",\"streams\":{},\"max_ctx\":{},\"kv_fmt\":\"{}\",\"kv_host\":{},\"kv8\":{},\"swa_window\":{},\"loop_cd\":{}}}\n",
                g.streams, g.max_ctx, g.kv_fmt, g.kv_host, g.kv8, g.swa_window, g.loop_cd);
            write_http_response(stream, "200 OK", "application/json", &body);
        }
        Get::Models => {
            let max_ctx = shared.0.lock().unwrap().max_ctx;
            let def_eff = match cfg.default_effort.trim() {
                "none" | "minimal" | "low" | "medium" | "high" | "xhigh" => cfg.default_effort.trim(),
                "max" => "xhigh",
                _ => "high",
            };
            let in_mods = if cfg.vision.is_some() { "[\"text\",\"image\"]" } else { "[\"text\"]" };
            let body = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"inkling\",\"context_length\":{max_ctx},\"context_window\":{max_ctx},\"max_model_len\":{max_ctx},\"max_output_tokens\":{max_ctx},\"capabilities\":{{\"reasoning_efforts\":[\"none\",\"minimal\",\"low\",\"medium\",\"high\",\"xhigh\"],\"default_reasoning_effort\":{}}},\"supported_reasoning_levels\":[\"none\",\"minimal\",\"low\",\"medium\",\"high\",\"xhigh\"],\"default_reasoning_level\":{},\"interleaved\":{{\"field\":\"reasoning_content\"}},\"modalities\":{{\"input\":{in_mods},\"output\":[\"text\"]}}}}]}}\n",
                json_escape(&cfg.model_id), json_escape(def_eff), json_escape(def_eff));
            write_http_response(stream, "200 OK", "application/json", &body);
        }
        Get::ContextStats => {
            let st = shared.0.lock().unwrap().bus_stats.clone();
            let body = format!(
                "{{\"published\":{},\"copied\":{},\"zeroed\":{},\"released\":{},\"attached\":{},\"detached\":{},\"expired\":{},\"denied\":{},\"live\":{},\"live_pages\":{},\"live_cs_bytes\":{},\"attached_contexts\":{}}}\n",
                st.published, st.copied, st.zeroed, st.released, st.attached, st.detached, st.expired,
                st.denied, st.live, st.live_pages, st.live_cs_bytes, st.attached_ctx);
            write_http_response(stream, "200 OK", "application/json", &body);
        }
        Get::Stats => {
            let s = shared.0.lock().unwrap().stats;
            let body = format!(
                "{{\"admitted\":{},\"rejected\":{},\"completed\":{},\"cancelled\":{},\"queued\":{},\"prefilling\":{},\"decoding\":{},\"prompt_tokens\":{},\"cached_tokens\":{},\"gen_tokens\":{},\"prefill_chunks\":{},\"decode_steps\":{},\"peak_batch\":{},\"prefix_hits\":{},\"prefix_entries\":{},\"prefix_evictions\":{},\"chunk_hits\":{},\"chunk_entries\":{},\"chunk_reused_tokens\":{},\"span_injected_tokens\":{},\"scr_edits\":{},\"scr_replayed_tokens\":{},\"mount_replayed_tokens\":{},\"host_spills\":{},\"host_promotions\":{},\"host_prefix_entries\":{},\"host_chunk_entries\":{},\"host_cache_bytes\":{},\"disk_spills\":{},\"disk_promotions\":{},\"disk_entries\":{},\"disk_cache_bytes\":{},\"mounted_ikv\":{},\"mounted_pages\":{},\"prefilled_tokens\":{},\"padded_tokens\":{},\"free_swa_pages\":{},\"total_swa_pages\":{},\"free_full_pages\":{},\"total_full_pages\":{},\"reserved_swa_pages\":{},\"reserved_full_pages\":{},\"cpu_demotions\":{},\"cpu_promotions\":{},\"cpu_decode_tokens\":{},\"proto_mem_dispatches\":{},\"subq_dispatches\":{},\"subq_builds\":{},\"spec_rounds\":{},\"spec_proposed\":{},\"spec_accepted\":{}}}\n",
                s.admitted, s.rejected, s.completed, s.cancelled, s.queued, s.prefilling, s.decoding,
                s.prompt_tokens, s.cached_tokens, s.gen_tokens, s.prefill_chunks, s.decode_steps,
                s.peak_batch, s.prefix_hits, s.prefix_entries, s.prefix_evictions,
                s.chunk_hits, s.chunk_entries, s.chunk_reused_tokens, s.span_injected_tokens, s.scr_edits,
                s.scr_replayed_tokens, s.mount_replayed_tokens, s.host_spills, s.host_promotions,
                s.host_prefix_entries, s.host_chunk_entries, s.host_cache_bytes,
                s.disk_spills, s.disk_promotions, s.disk_entries, s.disk_cache_bytes, s.mounted_ikv,
                s.mounted_pages, s.prefilled_tokens, s.padded_tokens,
                s.free_swa_pages, s.total_swa_pages, s.free_full_pages, s.total_full_pages,
                s.reserved_swa_pages, s.reserved_full_pages, s.cpu_demotions, s.cpu_promotions,
                s.cpu_decode_tokens, s.proto_mem_dispatches, s.subq_dispatches, s.subq_builds, s.spec.verify_rounds, s.spec.draft_proposed, s.spec.draft_accepted);
            write_http_response(stream, "200 OK", "application/json", &body);
        }
        Get::ContextList => command_to(stream, shared, |g, tx| g.bus_cmds.push_back(BusCmd::List { tx })),
        Get::KvInfo(id) => command_to(stream, shared, |g, tx| g.bus_cmds.push_back(BusCmd::Info { id: *id, tx })),
    }
}

pub(super) fn post(
    route: &Post,
    stream: &mut TcpStream,
    shared: &Shared,
    tk: &Arc<Tokenizer>,
    cfg: super::ServeHttpCfg,
    seed_bump: u64,
    json: &JVal,
) {
    match route {
        Post::ChatCompletions => generation::handle(stream, shared, tk, cfg, seed_bump, GenMode::Chat, json),
        Post::TextGenerate => generation::handle(stream, shared, tk, cfg, seed_bump, GenMode::Text, json),
        Post::KvServe => kv_serve(stream, shared, cfg, seed_bump, json),
        Post::KvPublish | Post::ContextPublish => publish(stream, shared, tk, cfg, matches!(route, Post::KvPublish), json),
        Post::KvForget => kv_forget(stream, shared, json),
        Post::Tokenize => tokenize_req(stream, tk, json),
        Post::Detokenize => detokenize_req(stream, tk, json),
        Post::IkvMount => ikv_mount(stream, shared, json),
        Post::IkvPack => ikv_pack(stream, shared, json),
        Post::ContextRelease => {
            let id = match json.get("id").ok_or_else(|| "missing context id".to_string()).and_then(|v| parse_u64_strict(v, "id")) {
                Ok(id) => id,
                Err(e) => return bad(stream, &e),
            };
            command_to(stream, shared, move |g, tx| g.bus_cmds.push_back(BusCmd::Release { id, tx }));
        }
        Post::ContextDemote => {
            let id = match json.get("id").ok_or_else(|| "missing context id".to_string()).and_then(|v| parse_u64_strict(v, "id")) {
                Ok(id) => id,
                Err(e) => return bad(stream, &e),
            };
            let tier = match json.get("tier") {
                None | Some(JVal::Null) => crate::kv_native::Tier::Host,
                Some(v) => match v.as_str().map(|s| s.to_ascii_lowercase()).as_deref() {
                    Some("host") => crate::kv_native::Tier::Host,
                    Some("disk") => crate::kv_native::Tier::Disk,
                    _ => return bad(stream, "demote tier must be \"host\" or \"disk\""),
                },
            };
            command_to(stream, shared, move |g, tx| g.bus_cmds.push_back(BusCmd::Demote { id, tier, tx }));
        }
    }
}

fn kv_serve(stream: &mut TcpStream, shared: &Shared, cfg: super::ServeHttpCfg, seed_bump: u64, json: &JVal) {
    let steps = match parse_kv_steps(json) {
        Ok(s) => s,
        Err(e) => return bad(stream, &e),
    };
    let cap = shared.0.lock().unwrap().max_ctx;
    let max_new = match opt_usize_strict(json, "max_new", "max_new") {
        Ok(v) => v.map(|x| x.max(1).min(cap)).unwrap_or(16),
        Err(e) => return bad(stream, &e),
    };
    let seed = match opt_u64_strict(json, "seed", "seed") {
        Ok(v) => v.unwrap_or(cfg.base_seed.wrapping_add(seed_bump)),
        Err(e) => return bad(stream, &e),
    };
    let top_k = match opt_usize_strict(json, "top_k", "top_k") {
        Ok(v) => v.map(|x| x.max(1)).unwrap_or(cfg.default_top_k),
        Err(e) => return bad(stream, &e),
    };
    let sample = BatchSample {
        temp: json.get("temperature").and_then(|v| v.as_f64()).map(|x| x as f32).unwrap_or(cfg.default_temp),
        top_k,
        top_p: json.get("top_p").and_then(|v| v.as_f64()).map(|x| x as f32).unwrap_or(cfg.default_top_p),
    };
    let eos = match opt_u32_strict(json, "eos", "eos") {
        Ok(v) => v,
        Err(e) => return bad(stream, &e),
    };
    let stop_tokens = match json.get("stop_tokens") {
        None | Some(JVal::Null) => Vec::new(),
        Some(v) => match parse_tokens(v, "stop_tokens") {
            Ok(t) => t,
            Err(e) => return bad(stream, &e),
        },
    };
    let publish_output = json.get("publish_output").and_then(|v| v.as_bool()).unwrap_or(false);
    let publish_seam = json.get("publish_seam").and_then(|v| v.as_bool()).unwrap_or(true);
    let publish_sender = json.get("publish_sender").and_then(|v| v.as_str()).unwrap_or("kv").to_string();
    let publish_summary = json.get("publish_summary").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let publish_ttl = match opt_u64_strict(json, "publish_ttl", "publish_ttl") {
        Ok(v) => v.unwrap_or(0),
        Err(e) => return bad(stream, &e),
    };
    let opts = KvServeOpts {
        max_new,
        seed,
        sample,
        eos,
        stop_tokens,
        publish_output,
        publish_seam,
        publish_sender,
        publish_summary,
        publish_ttl,
    };
    let (tx, rx) = mpsc::channel();
    let cancel_flag = Arc::new(AtomicBool::new(false));
    {
        let (lock, cvar) = &**shared;
        let mut g = lock.lock().unwrap();
        g.kv_cmds.push_back(KvCmd::Serve {
            steps,
            opts,
            tx,
            cancel_flag: cancel_flag.clone(),
        });
        cvar.notify_one();
    }
    loop {
        match rx.recv() {
            Ok(super::ClientMsg::Done(o)) => {
                let ids = o.tokens.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",");
                let span_field = match o.span_id {
                    Some(sid) => format!(",\"span_id\":{sid}"),
                    None => String::new(),
                };
                let body = format!(
                    "{{\"id\":{},\"tokens\":[{ids}],\"prompt_tokens\":{},\"cached_tokens\":{},\"finish_reason\":{},\"mounted_pages\":{},\"prefilled_tokens\":{},\"padded_tokens\":{}{span_field}}}\n",
                    o.id, o.prompt_tokens, o.cached_tokens, json_escape(o.finish_reason),
                    o.mounted_pages, o.prefilled_tokens, o.padded_tokens);
                write_http_response(stream, "200 OK", "application/json", &body);
                break;
            }
            Ok(super::ClientMsg::Unavailable(e)) => {
                err_resp(stream, "503 Service Unavailable", &e);
                break;
            }
            Ok(super::ClientMsg::Error(e)) => {
                bad(stream, &e);
                break;
            }
            Ok(super::ClientMsg::Token(_)) => {}
            Err(_) => {
                cancel_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                err_resp(stream, "500 Internal Server Error", "scheduler closed");
                break;
            }
        }
    }
}

fn publish(stream: &mut TcpStream, shared: &Shared, tk: &Arc<Tokenizer>, cfg: super::ServeHttpCfg,
           native: bool, json: &JVal) {
    let tokens = if native {
        let Some(arr) = json.get("tokens") else { return bad(stream, "a native publish needs tokens"); };
        match parse_tokens(arr, "tokens") { Ok(t) => t, Err(e) => return bad(stream, &e) }
    } else {
        let Some(text) = json.get("text").and_then(|v| v.as_str()) else {
            return bad(stream, "a text publish needs text; use /v1/kv/publish for tokens");
        };
        tk.encode(text, true)
    };
    if tokens.is_empty() { return bad(stream, "tokens are empty"); }
    let (embd, encoder_fp) = if native {
        match parse_embd(json, &cfg) { Ok(v) => v, Err(e) => return bad(stream, &e) }
    } else { (Vec::new(), String::new()) };
    let sender = json.get("sender").and_then(|v| v.as_str()).unwrap_or("peer").to_string();
    let summary = json.get("summary").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let ttl = match opt_u64_strict(json, "ttl", "ttl") {
        Ok(v) => v.unwrap_or(0),
        Err(e) => return bad(stream, &e),
    };
    let mode = json.get("mode").and_then(|v| v.as_str()).unwrap_or("real").to_string();
    let seam = json.get("seam").and_then(|v| v.as_bool()).unwrap_or(true);
    command_to(stream, shared, move |g, tx| g.bus_cmds.push_back(BusCmd::Publish {
        tokens, embd, encoder_fp, sender, summary, ttl, mode, seam, tx,
    }));
}

fn kv_forget(stream: &mut TcpStream, shared: &Shared, json: &JVal) {
    let id = match json.get("id").ok_or_else(|| "missing request id".to_string()).and_then(|v| parse_u64_strict(v, "id")) {
        Ok(id) => id,
        Err(e) => return bad(stream, &e),
    };
    let at = match json.get("at").ok_or_else(|| "missing at".to_string()).and_then(|v| parse_usize_strict(v, "at")) {
        Ok(v) => v,
        Err(e) => return bad(stream, &e),
    };
    let remove = match json.get("remove").ok_or_else(|| "missing remove".to_string()).and_then(|v| parse_usize_strict(v, "remove")) {
        Ok(v) => v,
        Err(e) => return bad(stream, &e),
    };
    command_to(stream, shared, move |g, tx| g.kv_cmds.push_back(KvCmd::Forget { id, at, remove, tx }));
}

fn tokenize_req(stream: &mut TcpStream, tk: &Arc<Tokenizer>, json: &JVal) {
    let Some(text) = json.get("text").and_then(|v| v.as_str()) else {
        return bad(stream, "missing text");
    };
    let special = json.get("special").and_then(|v| v.as_bool()).unwrap_or(true);
    let toks = tk.encode(text, special);
    let ids = toks.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",");
    let body = format!("{{\"tokens\":[{ids}],\"count\":{},\"eos\":{}}}\n", toks.len(), tk.eos);
    write_http_response(stream, "200 OK", "application/json", &body);
}

fn detokenize_req(stream: &mut TcpStream, tk: &Arc<Tokenizer>, json: &JVal) {
    let Some(arr) = json.get("tokens") else {
        return bad(stream, "missing tokens");
    };
    let toks = match parse_tokens(arr, "tokens") {
        Ok(t) => t,
        Err(e) => return bad(stream, &e),
    };
    let vlen = tk.vocab_len();
    let mut raw = Vec::with_capacity(toks.len() * 4);
    for &id in &toks {
        if (id as usize) >= vlen {
            return bad(stream, &format!("token id {id} exceeds vocab size {vlen}"));
        }
        raw.extend_from_slice(&tk.decode_bytes(id));
    }
    let text = String::from_utf8_lossy(&raw);
    let body = format!("{{\"text\":{}}}\n", json_escape(&text));
    write_http_response(stream, "200 OK", "application/json", &body);
}

fn ikv_mount(stream: &mut TcpStream, shared: &Shared, json: &JVal) {
    let Some(path) = json.get("path").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else {
        return bad(stream, "missing path");
    };
    let start_tok = match opt_usize_strict(json, "start_tok", "start_tok") {
        Ok(v) => v,
        Err(e) => return bad(stream, &e),
    };
    let end_tok = match opt_usize_strict(json, "end_tok", "end_tok") {
        Ok(v) => v,
        Err(e) => return bad(stream, &e),
    };
    if start_tok.is_some() != end_tok.is_some() {
        return bad(stream, "both start_tok and end_tok are required for slice mount");
    }
    let path = path.to_string();
    command_to(stream, shared, move |g, tx| g.ikv_cmds.push_back(IkvCmd::Mount {
        path, start_tok, end_tok, tx,
    }));
}

fn ikv_pack(stream: &mut TcpStream, shared: &Shared, json: &JVal) {
    let out_path = json.get("out").or_else(|| json.get("path")).and_then(|v| v.as_str()).filter(|s| !s.is_empty());
    let Some(out_path) = out_path else { return bad(stream, "missing out path"); };
    let text = if let Some(t) = json.get("text").and_then(|v| v.as_str()) {
        t.to_string()
    } else if let Some(fp) = json.get("file").and_then(|v| v.as_str()) {
        match std::fs::read_to_string(fp) {
            Ok(s) => s,
            Err(e) => return bad(stream, &e.to_string()),
        }
    } else {
        return bad(stream, "missing text or file");
    };
    let label = json.get("label").and_then(|v| v.as_str())
        .or_else(|| json.get("file").and_then(|v| v.as_str()))
        .unwrap_or(out_path).to_string();
    let bos_sink = match opt_usize_strict(json, "bos_sink", "bos_sink") {
        Ok(v) => v.unwrap_or(crate::ikv::DEFAULT_BOS_SINK),
        Err(e) => return bad(stream, &e),
    };
    let squads = json.get("squads").and_then(|v| v.as_bool()).unwrap_or(false);
    let mount = json.get("mount").and_then(|v| v.as_bool()).unwrap_or(true);
    let out_path = out_path.to_string();
    command_to(stream, shared, move |g, tx| g.ikv_cmds.push_back(IkvCmd::Pack {
        text, label, bos_sink, squads, out_path, mount, tx,
    }));
}
