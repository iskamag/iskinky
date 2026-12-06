//! Text/OpenAI generation routes. They render text into the same token requests the native API
//! accepts; all streaming protocol state stays here.

use std::io::Write;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::Instant;

use crate::engine::BatchSample;
use crate::json::{json_escape, JVal};
use crate::paged::KV_BLK;
use crate::tokenizer::Tokenizer;
use super::super::openai::*;
use super::super::scheduler::ThinkingBudget;
use super::super::{clamp_max_new, serve_log_end, ServeReq, SeqOutcome};
use super::parse::parse_contexts;
use super::types::{ClientMsg, HttpShared, IncomingReq, ServeHttpCfg};
use super::{drain_valid_utf8, write_http_response};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum GenMode {
    Chat,
    Text,
}

/// Sliding-window stop-sequence buffer shared by both SSE chat and SSE text streaming.
/// Holds back up to `max_stop_len - 1` trailing bytes so a stop sequence split across tokens is
/// never emitted to the client.
pub(super) struct StopWindow<'a> {
    stops: &'a [String],
    max_len: usize,
    acc: String,
    sent: usize,
    pub hit: bool,
}

impl<'a> StopWindow<'a> {
    pub(super) fn new(stops: &'a [String]) -> Self {
        let max_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        Self { stops, max_len, acc: String::new(), sent: 0, hit: false }
    }

    pub(super) fn push(&mut self, s: &str) -> &str {
        self.acc.push_str(s);
        let emit_end = if !self.stops.is_empty() {
            if let Some(sp) = find_stop_pos(&self.acc, self.stops) {
                self.hit = true;
                sp
            } else {
                let mut e = self.acc.len().saturating_sub(self.max_len.saturating_sub(1));
                while e > self.sent && !self.acc.is_char_boundary(e) { e -= 1; }
                e
            }
        } else {
            self.acc.len()
        };
        if emit_end > self.sent {
            let start = self.sent;
            self.sent = emit_end;
            &self.acc[start..emit_end]
        } else {
            ""
        }
    }

    pub(super) fn flush(&mut self) -> &str {
        if self.hit || self.acc.len() <= self.sent {
            return "";
        }
        let end = if !self.stops.is_empty() {
            if let Some(sp) = find_stop_pos(&self.acc, self.stops) {
                self.hit = true;
                sp
            } else {
                self.acc.len()
            }
        } else {
            self.acc.len()
        };
        if end > self.sent {
            let start = self.sent;
            self.sent = end;
            &self.acc[start..end]
        } else {
            ""
        }
    }
}

struct ChatSseEmitter<'a> {
    stream: &'a mut TcpStream,
    cmpl_id: &'a str,
    model: &'a str,
    created: u64,
    sent_role: bool,
    tool_count: usize,
}

impl<'a> ChatSseEmitter<'a> {
    fn send_delta(&mut self, field_json: &str) -> bool {
        let role_pfx = if !self.sent_role { self.sent_role = true; "\"role\":\"assistant\"," } else { "" };
        let line = format!(
            "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{{role_pfx}{field_json}}},\"finish_reason\":null}}]}}\n\n",
            json_escape(self.cmpl_id), self.created, json_escape(self.model)
        );
        self.stream.write_all(line.as_bytes()).is_ok() && self.stream.flush().is_ok()
    }

    fn emit_reasoning(&mut self, s: &str) -> bool {
        self.send_delta(&format!("\"reasoning_content\":{}", json_escape(s)))
    }

    fn emit_content(&mut self, s: &str) -> bool {
        self.send_delta(&format!("\"content\":{}", json_escape(s)))
    }

    fn emit_tool_call(&mut self, tc: &ParsedToolCall) -> bool {
        let idx = self.tool_count;
        self.tool_count += 1;
        let field = format!(
            "\"tool_calls\":[{{\"index\":{idx},\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}]",
            json_escape(&tc.id), json_escape(&tc.name), json_escape(&tc.arguments)
        );
        self.send_delta(&field)
    }
}

pub(super) fn handle(
    mut stream: &mut TcpStream,
    shared: &Arc<(Mutex<HttpShared>, Condvar)>,
    tk: &Arc<Tokenizer>,
    cfg: ServeHttpCfg,
    seed_bump: u64,
    mode: GenMode,
    json: &JVal,
) {
    let t_start = Instant::now();
    let is_chat = mode == GenMode::Chat;
    let raw = json.get("raw").and_then(|v| v.as_bool()).unwrap_or(false);
    let want_stream = json.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let req_model = json.get("model").and_then(|v| v.as_str()).unwrap_or(&cfg.model_id).to_string();
    let rc_ctl = parse_reasoning_controls(json, &cfg.default_effort);
    let stop_seqs = parse_stop_seqs(json);
    let n_choices = if want_stream || !is_chat {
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
    let contexts = match parse_contexts(json) {
        Ok(c) => c,
        Err(e) => {
            write_http_response(&mut stream, "400 Bad Request", "application/json",
                                &format!("{{\"error\":{}}}\n", json_escape(&e)));
            return;
        }
    };

    let (prompt_toks, embd_overrides) = if is_chat {
        match render_openai_chat_tokens(
            json,
            &cfg.default_system,
            &cfg.default_effort,
            tk,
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
    let max_new = clamp_max_new(cap_toks.saturating_sub(1), prompt_toks.len(), max_new_raw);
    if max_new == 0 {
        let msg = format!(
            "{{\"error\":{{\"message\":\"prompt length {} exceeds context limit {}\",\"type\":\"invalid_request_error\"}}}}\n",
            prompt_toks.len(), cap_toks
        );
        write_http_response(&mut stream, "400 Bad Request", "application/json", &msg);
        return;
    }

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
        let (lock, cvar) = &**shared;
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
            let cf = Arc::new(AtomicBool::new(false));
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
            cancel_flag.store(true, Ordering::Relaxed);
            return;
        }
        if is_chat {
            stream_chat(stream, rx, &cancel_flag, tk, &cmpl_id, &req_model, created,
                        seed_bump, max_new, prompt_toks.len(), rc_ctl.include_reasoning, &stop_seqs, t_start);
        } else {
            stream_text(stream, rx, &cancel_flag, tk, max_new, prompt_toks.len(), &stop_seqs, t_start);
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
                        for cf in &cancel_flags { cf.store(true, Ordering::Relaxed); }
                        let body = format!("{{\"error\":{{\"message\":{},\"type\":\"overloaded\"}}}}\n", json_escape(&e));
                        write_http_response(&mut stream, "503 Service Unavailable", "application/json", &body);
                        return;
                    }
                    ClientMsg::Error(e) => {
                        for cf in &cancel_flags { cf.store(true, Ordering::Relaxed); }
                        let body = format!("{{\"error\":{{\"message\":{},\"type\":\"invalid_request_error\"}}}}\n", json_escape(&e));
                        write_http_response(&mut stream, "400 Bad Request", "application/json", &body);
                        return;
                    }
                }
            }
        }
        if outcomes.is_empty() {
            write_http_response(&mut stream, "500 Internal Server Error", "application/json",
                                "{\"error\":\"scheduler closed\"}\n");
            return;
        }
        let body = if is_chat {
            format_chat_response(&outcomes, tk, &cmpl_id, &req_model, created, seed_bump,
                                 max_new, rc_ctl.include_reasoning, &stop_seqs, t_start)
        } else {
            format_text_response(&outcomes[0], tk, max_new, &stop_seqs, t_start)
        };
        write_http_response(&mut stream, "200 OK", "application/json", &body);
    }
}

#[allow(clippy::too_many_arguments)]
fn stream_chat(
    stream: &mut TcpStream,
    rx: mpsc::Receiver<ClientMsg>,
    cancel_flag: &AtomicBool,
    tk: &Tokenizer,
    cmpl_id: &str,
    req_model: &str,
    created: u64,
    seed_bump: u64,
    max_new: usize,
    prompt_len: usize,
    include_reasoning: bool,
    stop_seqs: &[String],
    t_start: Instant,
) {
    let mut parser = InklingStreamParser::new(seed_bump);
    let mut emitter = ChatSseEmitter { stream, cmpl_id, model: req_model, created, sent_role: false, tool_count: 0 };
    let mut stops = StopWindow::new(stop_seqs);
    let mut reasoning_toks = 0usize;
    let mut emitted_toks = 0usize;
    let mut final_out: Option<SeqOutcome> = None;

    while let Ok(msg) = rx.recv() {
        match msg {
            ClientMsg::Token(t) => {
                emitted_toks += 1;
                let piece = tk.decode_bytes(t);
                let is_sp = tk.is_special(t) || t == tk.eos;
                for d in parser.push_token(&piece, is_sp) {
                    let ok = match d {
                        StreamDelta::Reasoning(s) => {
                            reasoning_toks += 1;
                            !include_reasoning || emitter.emit_reasoning(&s)
                        }
                        StreamDelta::Content(s) => {
                            let emit_s = stops.push(&s);
                            let ok = emit_s.is_empty() || emitter.emit_content(emit_s);
                            if stops.hit { cancel_flag.store(true, Ordering::Relaxed); }
                            ok
                        }
                        StreamDelta::ToolCall(tc) => emitter.emit_tool_call(&tc),
                    };
                    if !ok {
                        cancel_flag.store(true, Ordering::Relaxed);
                        return;
                    }
                    if stops.hit { break; }
                }
                if stops.hit { break; }
            }
            ClientMsg::Done(out) => {
                final_out = Some(out);
                break;
            }
            ClientMsg::Unavailable(e) => {
                let line = format!("data: {{\"error\":{{\"message\":{},\"type\":\"overloaded\"}}}}\n\n", json_escape(&e));
                let _ = emitter.stream.write_all(line.as_bytes());
                let _ = emitter.stream.flush();
                return;
            }
            ClientMsg::Error(e) => {
                let line = format!("data: {{\"error\":{{\"message\":{}}}}}\n\n", json_escape(&e));
                let _ = emitter.stream.write_all(line.as_bytes());
                let _ = emitter.stream.flush();
                return;
            }
        }
    }
    if !stops.hit {
        for d in parser.finish() {
            match d {
                StreamDelta::Reasoning(s) if include_reasoning => { let _ = emitter.emit_reasoning(&s); }
                StreamDelta::Reasoning(_) => {}
                StreamDelta::Content(s) => {
                    let out_s = stops.push(&s);
                    if !out_s.is_empty() { let _ = emitter.emit_content(out_s); }
                    if stops.hit { break; }
                }
                StreamDelta::ToolCall(tc) => { let _ = emitter.emit_tool_call(&tc); }
            }
        }
        if !stops.hit {
            let tail = stops.flush();
            if !tail.is_empty() {
                let _ = emitter.emit_content(tail);
            }
        }
    }
    let (req_id, p_toks, c_toks, cached_toks, hit_len) = match final_out {
        Some(ref out) => (
            out.id,
            out.prompt_tokens,
            out.tokens.len(),
            out.cached_tokens,
            out.tokens.len() >= max_new && out.tokens.last() != Some(&tk.eos),
        ),
        None => (0, prompt_len, emitted_toks, 0, false),
    };
    let finish_reason = if stops.hit { "stop" } else if emitter.tool_count > 0 { "tool_calls" } else if hit_len { "length" } else { "stop" };
    serve_log_end(req_id, p_toks, c_toks, max_new, finish_reason, t_start.elapsed().as_secs_f64());
    let total_toks = p_toks + c_toks;
    let end_line = format!(
        "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{p_toks},\"completion_tokens\":{c_toks},\"total_tokens\":{total_toks},\"prompt_tokens_details\":{{\"cached_tokens\":{cached_toks}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{reasoning_toks}}}}}}}\n\ndata: [DONE]\n\n",
        json_escape(cmpl_id), json_escape(req_model), json_escape(finish_reason)
    );
    let _ = emitter.stream.write_all(end_line.as_bytes());
    let _ = emitter.stream.flush();
}

#[allow(clippy::too_many_arguments)]
fn stream_text(
    stream: &mut TcpStream,
    rx: mpsc::Receiver<ClientMsg>,
    cancel_flag: &AtomicBool,
    tk: &Tokenizer,
    max_new: usize,
    prompt_len: usize,
    stop_seqs: &[String],
    t_start: Instant,
) {
    let mut raw_utf8: Vec<u8> = Vec::new();
    let mut piece_utf8 = String::new();
    let mut stops = StopWindow::new(stop_seqs);
    let mut emitted_toks = 0usize;
    let mut final_out: Option<SeqOutcome> = None;

    while let Ok(msg) = rx.recv() {
        match msg {
            ClientMsg::Token(t) => {
                emitted_toks += 1;
                if t == tk.eos { continue; }
                raw_utf8.extend_from_slice(&tk.decode_bytes(t));
                piece_utf8.clear();
                drain_valid_utf8(&mut raw_utf8, &mut piece_utf8, false);
                let emit_s = stops.push(&piece_utf8);
                let write_err = if !emit_s.is_empty() {
                    let line = format!("data: {{\"token\":{t},\"text\":{}}}\n\n", json_escape(emit_s));
                    stream.write_all(line.as_bytes()).is_err() || stream.flush().is_err()
                } else {
                    false
                };
                if stops.hit { cancel_flag.store(true, Ordering::Relaxed); }
                if write_err {
                    cancel_flag.store(true, Ordering::Relaxed);
                    return;
                }
                if stops.hit { break; }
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
    if !stops.hit {
        piece_utf8.clear();
        drain_valid_utf8(&mut raw_utf8, &mut piece_utf8, true);
        if !piece_utf8.is_empty() {
            let emit_s = stops.push(&piece_utf8);
            if !emit_s.is_empty() {
                let line = format!("data: {{\"token\":0,\"text\":{}}}\n\n", json_escape(emit_s));
                let _ = stream.write_all(line.as_bytes());
            }
        }
        if !stops.hit {
            let tail = stops.flush();
            if !tail.is_empty() {
                let line = format!("data: {{\"token\":0,\"text\":{}}}\n\n", json_escape(tail));
                let _ = stream.write_all(line.as_bytes());
            }
        }
    }
    let (req_id, p_toks, cached_toks, gen_toks) = match final_out {
        Some(ref out) => (out.id, out.prompt_tokens, out.cached_tokens, out.tokens.len()),
        None => (0, prompt_len, 0, emitted_toks),
    };
    serve_log_end(req_id, p_toks, gen_toks, max_new, if stops.hit { "stop" } else { "done" }, t_start.elapsed().as_secs_f64());
    let line = format!(
        "data: {{\"done\":true,\"prompt_tokens\":{p_toks},\"cached_tokens\":{cached_toks},\"gen_tokens\":{gen_toks}}}\n\ndata: [DONE]\n\n"
    );
    let _ = stream.write_all(line.as_bytes());
    let _ = stream.flush();
}

#[allow(clippy::too_many_arguments)]
fn format_chat_response(
    outcomes: &[SeqOutcome],
    tk: &Tokenizer,
    cmpl_id: &str,
    req_model: &str,
    created: u64,
    seed_bump: u64,
    max_new: usize,
    include_reasoning: bool,
    stop_seqs: &[String],
    t_start: Instant,
) -> String {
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
            if let Some(sp) = find_stop_pos(&content, stop_seqs) {
                content.truncate(sp);
                hit_stop = true;
            }
        }
        let mut msg_fields = vec!["\"role\":\"assistant\"".to_string()];
        if include_reasoning && !reasoning.is_empty() {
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
        serve_log_end(outcome.id, outcome.prompt_tokens, outcome.tokens.len(), max_new, finish_reason, t_start.elapsed().as_secs_f64());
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
        json_escape(cmpl_id), json_escape(req_model), choices_json.join(","),
        prompt_tokens, total_completion, total_toks, cached_tokens
    )
}

fn format_text_response(
    outcome: &SeqOutcome,
    tk: &Tokenizer,
    max_new: usize,
    stop_seqs: &[String],
    t_start: Instant,
) -> String {
    let bytes: Vec<u8> = outcome.tokens.iter()
        .take_while(|&&t| t != tk.eos)
        .flat_map(|&t| tk.decode_bytes(t))
        .collect();
    let mut text = String::from_utf8_lossy(&bytes).to_string();
    let mut why = "done";
    if !stop_seqs.is_empty() {
        if let Some(sp) = find_stop_pos(&text, stop_seqs) {
            text.truncate(sp);
            why = "stop";
        }
    }
    serve_log_end(outcome.id, outcome.prompt_tokens, outcome.tokens.len(), max_new, why, t_start.elapsed().as_secs_f64());
    format!(
        "{{\"text\":{},\"prompt_tokens\":{},\"cached_tokens\":{},\"gen_tokens\":{}}}\n",
        json_escape(&text), outcome.prompt_tokens, outcome.cached_tokens, outcome.tokens.len()
    )
}
