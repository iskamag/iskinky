//! Request parsers shared by native and adapter routes.

use crate::engine::E;
use crate::json::JVal;
use crate::tokenizer::Tokenizer;
use super::super::CtxAttach;
use super::types::ServeHttpCfg;

// ============================================================================
// Zero-dependency HTTP/SSE server for `inkling serve-paged` (no persona adapter)
// ============================================================================
/// `contexts` entries name a published context, a copy count and the page-aligned position it is
/// inserted at; `from_page` and `pages` mount a page range of it instead of the whole (`pages`
/// absent or 0: through its end). The adapter invents no offset: a missing `at` is an error, not a
/// prefix.
pub(super) fn parse_contexts(json: &crate::json::JVal) -> Result<Vec<CtxAttach>, String> {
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
pub enum KvStep {
    Write(Vec<u32>),
    Map { id: u64, from_page: u32, pages: u32 },
}

pub(super) fn parse_tokens(v: &JVal, what: &str) -> Result<Vec<u32>, String> {
    let arr = v.as_arr().ok_or_else(|| format!("{what} must be an array of token ids"))?;
    arr.iter().map(|x| {
        if x.as_f64().is_some_and(|n| n < 0.0) { return Err(format!("{what} has a negative token id")); }
        let n = x.as_u64().ok_or_else(|| format!("{what} has a non-numeric token id"))?;
        if n > u32::MAX as u64 { return Err(format!("{what} token id {n} is not a u32")); }
        Ok(n as u32)
    }).collect()
}

/// Explicit embedding records: `{pos, vectors: [f32, ...]}` with one or more consecutive E-dimensional
/// rows, or `{pos, image_ref, encoder_fp}` resolved by the HTTP adapter into vectors. The native
/// publish path never infers images from strings.
pub(super) fn parse_embd(json: &JVal, tk: &Tokenizer, cfg: &ServeHttpCfg) -> Result<(Vec<(usize, Vec<f32>)>, String), String> {
    let Some(arr) = json.get("embd").and_then(|v| v.as_arr()) else { return Ok((Vec::new(), String::new())); };
    let _ = tk;
    let mut out = Vec::new();
    let mut fp = json.get("fingerprint").and_then(|v| v.get("encoder")).and_then(|v| v.as_str())
        .unwrap_or("").to_string();
    for rec in arr {
        let pos = rec.get("pos").and_then(|v| v.as_u64()).ok_or("an embd record needs pos")? as usize;
        let label = rec.get("encoder_fp").and_then(|v| v.as_str()).unwrap_or("");
        if !label.is_empty() {
            if !fp.is_empty() { fp.push('|'); }
            fp.push_str(label);
        }
        let vectors: Vec<f32> = if let Some(v) = rec.get("vectors").and_then(|v| v.as_arr()) {
            v.iter().map(|x| x.as_f64().map(|n| n as f32).ok_or("embedding vectors must be numbers"))
                .collect::<Result<Vec<_>, _>>()?
        } else if let Some(src) = rec.get("image_ref").and_then(|v| v.as_str()) {
            let vision = cfg.vision.as_deref().ok_or("image_ref requires --mmproj")?;
            let enc = vision.encode_source(src)?;
            if enc.proj_dim != E { return Err(format!("vision projector {} != model E={E}", enc.proj_dim)); }
            enc.embds.clone()
        } else {
            return Err("an embd record needs vectors or image_ref".into());
        };
        if vectors.is_empty() || vectors.len() % E != 0 {
            return Err(format!("embedding rows must be multiples of E={E}"));
        }
        let rows = vectors.len() / E;
        for i in 0..rows {
            out.push((pos + i, vectors[i * E..(i + 1) * E].to_vec()));
        }
    }
    Ok((out, fp))
}

pub(super) fn parse_kv_steps(json: &JVal) -> Result<Vec<KvStep>, String> {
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
