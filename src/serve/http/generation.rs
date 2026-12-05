//! Text/OpenAI generation routes. They render text into the same token requests the native API
//! accepts; all streaming protocol state stays here.

use std::io::Write;
use std::net::TcpStream;
use std::sync::{mpsc, Arc, Condvar, Mutex};

use crate::engine::BatchSample;
use crate::json::{json_escape, JVal};
use crate::paged::KV_BLK;
use crate::tokenizer::Tokenizer;
use super::super::openai::*;
use super::super::scheduler::ThinkingBudget;
use super::super::{ServeReq, SeqOutcome};
use super::parse::parse_contexts;
use super::types::{ClientMsg, HttpShared, IncomingReq, ServeHttpCfg};
use super::{drain_valid_utf8, write_http_response};

pub(super) fn handle(
    mut stream: &mut TcpStream,
    shared: &Arc<(Mutex<HttpShared>, Condvar)>,
    tk: &Arc<Tokenizer>,
    cfg: ServeHttpCfg,
    seed_bump: u64,
    path: &str,
    json: &JVal,
) {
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
