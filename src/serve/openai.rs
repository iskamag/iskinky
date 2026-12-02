use std::collections::BTreeMap;

use crate::json::{json_escape, parse_json, JVal};
use crate::tokenizer::Tokenizer;

pub(super) fn normalize_effort(effort: &str) -> String {
    match effort.trim() {
        "none" => "0".to_string(),
        "minimal" => "0.1".to_string(),
        "low" => "0.2".to_string(),
        "medium" => "0.7".to_string(),
        "high" => "0.9".to_string(),
        "xhigh" | "max" => "0.99".to_string(),
        x => {
            let n = x.parse::<f64>().unwrap_or(0.9).clamp(0.0, 0.99);
            if n == 0.0 { "0".to_string() } else { format!("{n}") }
        }
    }
}

pub(super) fn format_chat_prompt(system: &str, effort: &str, user: &str) -> String {
    let eff = normalize_effort(effort);
    let mut s = String::new();
    if !system.is_empty() {
        s += &format!("<|message_system|><|content_text|>{system}<|end_message|>");
    }
    s += &format!("<|message_system|><|content_text|>Thinking effort level: {eff}<|end_message|>");
    s += &format!("<|message_user|><|content_text|>{user}<|end_message|>");
    s
}

/// Parsed reasoning & thinking controls across OpenAI (`reasoning_effort`, `reasoning.effort`,
/// `reasoning.max_tokens`, `reasoning.exclude`), Anthropic/LiteLLM (`thinking.type`, `thinking.budget_tokens`),
/// and vLLM/llama.cpp (`chat_template_kwargs.enable_thinking`, `enable_thinking`, `include_reasoning`,
/// `max_thinking_tokens`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReasoningControls {
    pub effort: String,
    pub max_thinking_tokens: Option<usize>,
    pub include_reasoning: bool,
}

pub(super) fn effort_from_jval(v: &JVal) -> Option<String> {
    match v {
        JVal::Str(s) if !s.trim().is_empty() => Some(normalize_effort(s)),
        JVal::Num(n) => {
            let c = n.clamp(0.0, 0.99);
            Some(if c == 0.0 { "0".to_string() } else { format!("{c}") })
        }
        _ => None,
    }
}

pub fn parse_reasoning_controls(json: &JVal, default_effort: &str) -> ReasoningControls {
    let reasoning_obj = json.get("reasoning");
    let thinking_obj = json.get("thinking");
    let template_kwargs = json.get("chat_template_kwargs");

    let thinking_disabled = json.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false)
        || template_kwargs.and_then(|o| o.get("enable_thinking")).and_then(|v| v.as_bool()) == Some(false)
        || thinking_obj.and_then(|o| o.get("type")).and_then(|v| v.as_str()) == Some("disabled");

    let effort = if thinking_disabled {
        "0".to_string()
    } else {
        json.get("reasoning_effort")
            .or_else(|| reasoning_obj.and_then(|o| o.get("effort")))
            .or_else(|| json.get("effort"))
            .or_else(|| template_kwargs.and_then(|o| o.get("reasoning_effort")))
            .and_then(effort_from_jval)
            .unwrap_or_else(|| normalize_effort(default_effort))
    };

    let max_thinking_tokens = json.get("max_thinking_tokens")
        .or_else(|| reasoning_obj.and_then(|o| o.get("max_tokens").or_else(|| o.get("budget_tokens"))))
        .or_else(|| thinking_obj.and_then(|o| o.get("budget_tokens").or_else(|| o.get("max_tokens"))))
        .and_then(|v| v.as_f64())
        .map(|x| x.max(1.0) as usize);

    let exclude = reasoning_obj.and_then(|o| o.get("exclude")).and_then(|v| v.as_bool()).unwrap_or(false);
    let include_reasoning = json.get("include_reasoning").and_then(|v| v.as_bool()).unwrap_or(!exclude);

    ReasoningControls { effort, max_thinking_tokens, include_reasoning }
}

/// Parse OpenAI `stop` parameter (single string or array of strings).
pub(super) fn parse_stop_seqs(json: &JVal) -> Vec<String> {
    match json.get("stop") {
        Some(JVal::Str(s)) if !s.is_empty() => vec![s.clone()],
        Some(JVal::Arr(arr)) => arr.iter()
            .filter_map(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect(),
        _ => Vec::new(),
    }
}

/// Check if `text` contains any stop string; returns earliest match byte offset.
pub(super) fn find_stop_pos(text: &str, stops: &[String]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for s in stops {
        if let Some(pos) = text.find(s.as_str()) {
            best = Some(best.map_or(pos, |b| b.min(pos)));
        }
    }
    best
}

pub(super) enum ChatContentPart {
    Text(String),
    Image(String),
}

pub(super) enum PromptSegment {
    Text(String),
    Image(String),
}

/// Extract ordered text and image parts from OpenAI/Anthropic/vLLM message `content`.
pub(super) fn extract_message_parts(v: &JVal, allow_images: bool) -> Result<Vec<ChatContentPart>, String> {
    match v {
        JVal::Str(s) => Ok(vec![ChatContentPart::Text(s.clone())]),
        JVal::Arr(parts) => {
            let mut out = Vec::new();
            for p in parts {
                match p {
                    JVal::Str(s) => out.push(ChatContentPart::Text(s.clone())),
                    JVal::Obj(_) => {
                        let ty = p.get("type").and_then(|t| t.as_str()).unwrap_or("text");
                        if matches!(ty, "text" | "input_text") {
                            if let Some(t) = p.get("text").and_then(|t| t.as_str()) {
                                out.push(ChatContentPart::Text(t.to_string()));
                            }
                        } else if matches!(ty, "image_url" | "input_image" | "image") {
                            if !allow_images {
                                return Err("image inputs require an Inkling-2-Mini vision projector (--mmproj); no mmproj is currently loaded".to_string());
                            }
                            let url = p.get("image_url")
                                .and_then(|iu| match iu {
                                    JVal::Str(s) => Some(s.as_str()),
                                    JVal::Obj(_) => iu.get("url").and_then(|u| u.as_str()),
                                    _ => None,
                                })
                                .or_else(|| p.get("url").and_then(|u| u.as_str()))
                                .ok_or_else(|| "image part missing image_url/url string".to_string())?;
                            out.push(ChatContentPart::Image(url.to_string()));
                        }
                    }
                    _ => {}
                }
            }
            Ok(out)
        }
        _ => Ok(Vec::new()),
    }
}

pub(super) fn render_openai_chat_segments(
    json: &JVal,
    default_system: &str,
    default_effort: &str,
    allow_images: bool,
) -> Result<Vec<PromptSegment>, String> {
    let msgs = json.get("messages").and_then(|v| v.as_arr()).ok_or_else(|| "missing messages".to_string())?;
    let rc_ctl = parse_reasoning_controls(json, default_effort);
    let effort_str = rc_ctl.effort;

    let mut segs: Vec<PromptSegment> = Vec::new();
    let mut cur_text = String::new();
    let flush_text = |segs: &mut Vec<PromptSegment>, cur: &mut String| {
        if !cur.is_empty() {
            segs.push(PromptSegment::Text(std::mem::take(cur)));
        }
    };

    // 1. Optional tools declaration (`<|message_system|>tool_declare<|content_xml|>[...]<|end_message|>`)
    if let Some(tools) = json.get("tools").and_then(|v| v.as_arr()) {
        if !tools.is_empty() {
            let mut specs = Vec::with_capacity(tools.len());
            for tool in tools {
                let fn_obj = tool.get("function").unwrap_or(tool);
                let name = fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let desc = fn_obj.get("description").and_then(|v| v.as_str()).unwrap_or("");
                let params = fn_obj.get("parameters").cloned().unwrap_or(JVal::Obj(Vec::new()));
                let ty = tool.get("type").and_then(|v| v.as_str()).unwrap_or("function");
                specs.push(JVal::Obj(vec![
                    ("description".to_string(), JVal::Str(desc.to_string())),
                    ("name".to_string(), JVal::Str(name.to_string())),
                    ("parameters".to_string(), params),
                    ("type".to_string(), JVal::Str(ty.to_string())),
                ]));
            }
            cur_text.push_str("<|message_system|>tool_declare<|content_xml|>");
            cur_text.push_str(&JVal::Arr(specs).to_json(true));
            cur_text.push_str("<|end_message|>");
        }
    }

    // Inject default_system only if the caller provided no system/developer message.
    let has_system = msgs.iter().any(|m| {
        matches!(m.get("role").and_then(|r| r.as_str()), Some("system") | Some("developer"))
    });
    if !has_system && !default_system.is_empty() {
        cur_text.push_str("<|message_system|><|content_text|>");
        cur_text.push_str(default_system);
        cur_text.push_str("<|end_message|>");
    }

    // Build tool_call_id -> function.name map for resolving `role: "tool"` headers.
    let mut call_id_to_name: BTreeMap<String, String> = BTreeMap::new();
    for m in msgs {
        if m.get("role").and_then(|r| r.as_str()) == Some("assistant") {
            if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_arr()) {
                for tc in tcs {
                    if let (Some(id), Some(name)) = (
                        tc.get("id").and_then(|v| v.as_str()),
                        tc.get("function").and_then(|f| f.get("name")).and_then(|v| v.as_str()),
                    ) {
                        call_id_to_name.insert(id.to_string(), name.to_string());
                    }
                }
            }
        }
    }

    let mut effort_emitted = false;
    for m in msgs {
        let raw_role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        let role = if raw_role == "developer" { "system" } else { raw_role };
        let base_tok = match role {
            "system" => "<|message_system|>",
            "user" => "<|message_user|>",
            "assistant" => "<|message_model|>",
            "tool" => "<|message_tool|>",
            other => return Err(format!("unknown message role: {other}")),
        };
        if !effort_emitted && role != "system" {
            cur_text.push_str("<|message_system|><|content_text|>Thinking effort level: ");
            cur_text.push_str(&effort_str);
            cur_text.push_str("<|end_message|>");
            effort_emitted = true;
        }

        let mut header = base_tok.to_string();
        if role == "tool" {
            if let Some(name) = m.get("name").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                header.push_str(name);
            } else if let Some(cid) = m.get("tool_call_id").and_then(|v| v.as_str()) {
                if let Some(name) = call_id_to_name.get(cid) {
                    header.push_str(name);
                }
            }
        } else if role == "assistant" {
            if let Some(name) = m.get("name").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                header.push_str(name);
            }
        }

        let rc = if role == "assistant" {
            m.get("reasoning_content")
                .or_else(|| m.get("reasoning"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
        } else {
            None
        };
        if let Some(thinking) = rc {
            cur_text.push_str(&header);
            cur_text.push_str("<|content_thinking|>");
            cur_text.push_str(thinking);
            cur_text.push_str("<|end_message|>");
        }

        let tcs = if role == "assistant" {
            m.get("tool_calls").and_then(|v| v.as_arr()).filter(|a| !a.is_empty())
        } else {
            None
        };

        if let Some(cv) = m.get("content") {
            let parts = extract_message_parts(cv, allow_images)?;
            if parts.len() == 1 {
                match &parts[0] {
                    ChatContentPart::Text(s) => {
                        if !s.is_empty() || !(role == "assistant" && (tcs.is_some() || rc.is_some())) {
                            cur_text.push_str(&header);
                            cur_text.push_str("<|content_text|>");
                            cur_text.push_str(s);
                            cur_text.push_str("<|end_message|>");
                        }
                    }
                    ChatContentPart::Image(url) => {
                        if !matches!(role, "user" | "tool") {
                            return Err("image content is only supported for user and tool messages".to_string());
                        }
                        cur_text.push_str(&header);
                        cur_text.push_str("<|content_image|>");
                        flush_text(&mut segs, &mut cur_text);
                        segs.push(PromptSegment::Image(url.clone()));
                        cur_text.push_str("<|end_message|>");
                    }
                }
            } else {
                for p in parts {
                    match p {
                        ChatContentPart::Text(s) => {
                            cur_text.push_str(&header);
                            cur_text.push_str("<|content_text|>");
                            cur_text.push_str(&s);
                            cur_text.push_str("<|end_message|>");
                        }
                        ChatContentPart::Image(url) => {
                            if !matches!(role, "user" | "tool") {
                                return Err("image content is only supported for user and tool messages".to_string());
                            }
                            cur_text.push_str(&header);
                            cur_text.push_str("<|content_image|>");
                            flush_text(&mut segs, &mut cur_text);
                            segs.push(PromptSegment::Image(url));
                            cur_text.push_str("<|end_message|>");
                        }
                    }
                }
            }
        } else if role != "assistant" || (tcs.is_none() && rc.is_none()) {
            cur_text.push_str(&header);
            cur_text.push_str("<|content_text|><|end_message|>");
        }

        if let Some(tool_calls) = tcs {
            for tc in tool_calls {
                let fn_obj = tc.get("function").unwrap_or(tc);
                let name = fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let args_val = match fn_obj.get("arguments") {
                    Some(JVal::Str(s)) => parse_json(s).unwrap_or(JVal::Obj(Vec::new())),
                    Some(v @ JVal::Obj(_)) => v.clone(),
                    _ => JVal::Obj(Vec::new()),
                };
                cur_text.push_str("<|message_model|>");
                cur_text.push_str(name);
                cur_text.push_str("<|content_invoke_tool_json|>{\"name\":");
                cur_text.push_str(&json_escape(name));
                cur_text.push_str(",\"args\":");
                cur_text.push_str(&args_val.to_json(true));
                cur_text.push_str("}<|end_message|>");
            }
        }

        if role == "assistant" {
            cur_text.push_str("<|content_model_end_sampling|>");
        }
    }

    if !effort_emitted {
        cur_text.push_str("<|message_system|><|content_text|>Thinking effort level: ");
        cur_text.push_str(&effort_str);
        cur_text.push_str("<|end_message|>");
    }
    flush_text(&mut segs, &mut cur_text);
    Ok(segs)
}

/// Render an OpenAI `/v1/chat/completions` JSON request to text (text-only; rejects images).
pub fn render_openai_chat_prompt(json: &JVal, default_system: &str, default_effort: &str) -> Result<String, String> {
    let segs = render_openai_chat_segments(json, default_system, default_effort, false)?;
    let mut out = String::new();
    for s in segs {
        if let PromptSegment::Text(t) = s {
            out.push_str(&t);
        }
    }
    Ok(out)
}

/// Render & tokenize an OpenAI `/v1/chat/completions` JSON request, encoding any `image_url`/
/// `input_image` parts on CPU via `vision` and returning `(prompt_tokens, embd_overrides)`.
pub fn render_openai_chat_tokens(
    json: &JVal,
    default_system: &str,
    default_effort: &str,
    tk: &Tokenizer,
    vision: Option<&crate::vision::VisionEncoder>,
) -> Result<(Vec<u32>, Vec<(usize, Vec<f32>)>), String> {
    let segs = render_openai_chat_segments(json, default_system, default_effort, vision.is_some())?;
    let placeholder_tok = tk.encode("<|unused_200054|>", true).first().copied().unwrap_or(0);
    let mut toks: Vec<u32> = Vec::new();
    let mut overrides: Vec<(usize, Vec<f32>)> = Vec::new();
    for s in segs {
        match s {
            PromptSegment::Text(t) => {
                toks.extend(tk.encode(&t, true));
            }
            PromptSegment::Image(url) => {
                let enc = vision
                    .ok_or_else(|| "image inputs require --mmproj".to_string())?
                    .encode_source(&url)?;
                let pos0 = toks.len();
                toks.resize(pos0 + enc.n_tokens, placeholder_tok);
                for i in 0..enc.n_tokens {
                    overrides.push((
                        pos0 + i,
                        enc.embds[i * enc.proj_dim..(i + 1) * enc.proj_dim].to_vec(),
                    ));
                }
            }
        }
    }
    Ok((toks, overrides))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamDelta {
    Reasoning(String),
    Content(String),
    ToolCall(ParsedToolCall),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ParseChannel {
    Idle,
    Header,
    Thinking,
    Text,
    ToolJson,
}

/// Incremental parser for Inkling-2-Mini's native structured output blocks:
/// - `<|message_model|><|content_thinking|>...<|end_message|>` -> `StreamDelta::Reasoning`
/// - `<|message_model|><|content_text|>...<|end_message|>` -> `StreamDelta::Content`
/// - `<|message_model|>{fn}<|content_invoke_tool_json|>{"name":...,"args":...}<|end_message|>` -> `StreamDelta::ToolCall`
pub struct InklingStreamParser {
    pub(super) ch: ParseChannel,
    pub(super) header_buf: String,
    pub(super) tool_buf: String,
    pub(super) byte_buf: Vec<u8>,
    pub(super) req_id: u64,
    pub(super) tool_idx: usize,
}

impl InklingStreamParser {
    pub fn new(req_id: u64) -> Self {
        Self {
            ch: ParseChannel::Idle,
            header_buf: String::new(),
            tool_buf: String::new(),
            byte_buf: Vec::new(),
            req_id,
            tool_idx: 0,
        }
    }

    pub(super) fn flush_utf8(&mut self, force: bool) -> String {
        if self.byte_buf.is_empty() {
            return String::new();
        }
        match std::str::from_utf8(&self.byte_buf) {
            Ok(s) => {
                let out = s.to_string();
                self.byte_buf.clear();
                out
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    let out = std::str::from_utf8(&self.byte_buf[..valid]).unwrap().to_string();
                    self.byte_buf.drain(..valid);
                    if force && !self.byte_buf.is_empty() {
                        let rest = String::from_utf8_lossy(&self.byte_buf).to_string();
                        self.byte_buf.clear();
                        return out + &rest;
                    }
                    out
                } else if force || e.error_len().is_some() {
                    let out = String::from_utf8_lossy(&self.byte_buf).to_string();
                    self.byte_buf.clear();
                    out
                } else {
                    String::new()
                }
            }
        }
    }

    pub(super) fn finish_tool_call(&mut self) -> Option<ParsedToolCall> {
        let tail = self.flush_utf8(true);
        self.tool_buf.push_str(&tail);
        let raw = self.tool_buf.trim();
        if raw.is_empty() {
            self.tool_buf.clear();
            return None;
        }
        let parsed = parse_json(raw).ok();
        let name = parsed.as_ref()
            .and_then(|v| v.get("name"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| self.header_buf.trim().to_string());
        let arguments = parsed.as_ref()
            .and_then(|v| v.get("args").or_else(|| v.get("arguments")))
            .map(|v| match v {
                JVal::Str(s) => s.clone(),
                other => other.to_json(false),
            })
            .unwrap_or_else(|| "{}".to_string());
        self.tool_buf.clear();
        self.header_buf.clear();
        if name.is_empty() {
            return None;
        }
        let id = format!("call_{}_{}", self.req_id, self.tool_idx);
        self.tool_idx += 1;
        Some(ParsedToolCall { id, name, arguments })
    }

    pub fn push_token(&mut self, piece: &[u8], is_special: bool) -> Vec<StreamDelta> {
        let mut out = Vec::new();
        if is_special {
            let tag = String::from_utf8_lossy(piece);
            // Flush any pending bytes in the current channel before switching.
            match self.ch {
                ParseChannel::Thinking => {
                    let s = self.flush_utf8(true);
                    if !s.is_empty() { out.push(StreamDelta::Reasoning(s)); }
                }
                ParseChannel::Text => {
                    let s = self.flush_utf8(true);
                    if !s.is_empty() { out.push(StreamDelta::Content(s)); }
                }
                ParseChannel::ToolJson => {
                    if tag == "<|end_message|>" || tag == "<|content_model_end_sampling|>" {
                        if let Some(tc) = self.finish_tool_call() {
                            out.push(StreamDelta::ToolCall(tc));
                        }
                    }
                }
                _ => { self.byte_buf.clear(); }
            }
            match tag.as_ref() {
                "<|message_model|>" => {
                    self.ch = ParseChannel::Header;
                    self.header_buf.clear();
                }
                "<|content_thinking|>" => {
                    self.ch = ParseChannel::Thinking;
                }
                "<|content_text|>" => {
                    self.ch = ParseChannel::Text;
                }
                "<|content_invoke_tool_json|>" => {
                    self.ch = ParseChannel::ToolJson;
                    self.tool_buf.clear();
                }
                "<|end_message|>" | "<|content_model_end_sampling|>" => {
                    self.ch = ParseChannel::Idle;
                    self.header_buf.clear();
                }
                _ => {}
            }
            return out;
        }

        self.byte_buf.extend_from_slice(piece);
        let s = self.flush_utf8(false);
        if s.is_empty() {
            return out;
        }
        match self.ch {
            ParseChannel::Header => self.header_buf.push_str(&s),
            ParseChannel::Thinking => out.push(StreamDelta::Reasoning(s)),
            ParseChannel::Text | ParseChannel::Idle => out.push(StreamDelta::Content(s)),
            ParseChannel::ToolJson => self.tool_buf.push_str(&s),
        }
        out
    }

    pub fn finish(&mut self) -> Vec<StreamDelta> {
        let mut out = Vec::new();
        match self.ch {
            ParseChannel::Thinking => {
                let s = self.flush_utf8(true);
                if !s.is_empty() { out.push(StreamDelta::Reasoning(s)); }
            }
            ParseChannel::Text | ParseChannel::Idle => {
                let s = self.flush_utf8(true);
                if !s.is_empty() { out.push(StreamDelta::Content(s)); }
            }
            ParseChannel::ToolJson => {
                if let Some(tc) = self.finish_tool_call() {
                    out.push(StreamDelta::ToolCall(tc));
                }
            }
            ParseChannel::Header => { self.byte_buf.clear(); }
        }
        out
    }
}

