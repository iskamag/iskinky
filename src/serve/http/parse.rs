//! Request parsers shared by native and adapter routes.

use crate::engine::E;
use crate::json::JVal;
use crate::kv_native::Step;
use super::super::CtxAttach;
use super::types::ServeHttpCfg;

/// Parse a non-negative integer JSON number strictly (rejecting negatives, NaN/Inf, fractions,
/// and non-numbers). `JVal::as_u64` saturates negatives and truncates floats.
pub(super) fn parse_u64_strict(v: &JVal, what: &str) -> Result<u64, String> {
    let n = v.as_f64().ok_or_else(|| format!("{what} must be a non-negative integer"))?;
    if !n.is_finite() || n < 0.0 || n.fract() != 0.0 || n >= u64::MAX as f64 {
        return Err(format!("{what} must be a non-negative integer"));
    }
    Ok(n as u64)
}

pub(super) fn parse_u32_strict(v: &JVal, what: &str) -> Result<u32, String> {
    let n = parse_u64_strict(v, what)?;
    u32::try_from(n).map_err(|_| format!("{what} value {n} is not a u32"))
}

pub(super) fn parse_usize_strict(v: &JVal, what: &str) -> Result<usize, String> {
    let n = parse_u64_strict(v, what)?;
    usize::try_from(n).map_err(|_| format!("{what} value {n} is out of range"))
}

/// Optional non-negative integer field: `Ok(None)` when absent, `Err` when present and invalid.
pub(super) fn opt_u64_strict(obj: &JVal, key: &str, what: &str) -> Result<Option<u64>, String> {
    match obj.get(key) {
        None | Some(JVal::Null) => Ok(None),
        Some(v) => parse_u64_strict(v, what).map(Some),
    }
}

pub(super) fn opt_u32_strict(obj: &JVal, key: &str, what: &str) -> Result<Option<u32>, String> {
    match obj.get(key) {
        None | Some(JVal::Null) => Ok(None),
        Some(v) => parse_u32_strict(v, what).map(Some),
    }
}

pub(super) fn opt_usize_strict(obj: &JVal, key: &str, what: &str) -> Result<Option<usize>, String> {
    match obj.get(key) {
        None | Some(JVal::Null) => Ok(None),
        Some(v) => parse_usize_strict(v, what).map(Some),
    }
}

/// `contexts` entries name a published context, a copy count and the page-aligned position it is
/// inserted at; `from_page` and `pages` mount a page range of it instead of the whole (`pages`
/// absent or 0: through its end). The adapter invents no offset: a missing `at` is an error, not a
/// prefix.
pub(super) fn parse_contexts(json: &JVal) -> Result<Vec<CtxAttach>, String> {
    let Some(v) = json.get("contexts") else { return Ok(Vec::new()); };
    if matches!(v, JVal::Null) { return Ok(Vec::new()); }
    let arr = v.as_arr().ok_or("contexts must be an array")?;
    let mut out = Vec::with_capacity(arr.len());
    for c in arr {
        let id = c.get("id")
            .ok_or_else(|| "each context needs an id".to_string())
            .and_then(|x| parse_u64_strict(x, "context id"))?;
        let gain = opt_usize_strict(c, "gain", "context gain")?.map(|g| g.max(1)).unwrap_or(1);
        let at = c.get("at")
            .ok_or_else(|| "each context needs a page-aligned at".to_string())
            .and_then(|x| parse_usize_strict(x, "context at"))?;
        let from_page = opt_usize_strict(c, "from_page", "context from_page")?.unwrap_or(0);
        let pages = opt_usize_strict(c, "pages", "context pages")?.unwrap_or(0);
        out.push(if from_page == 0 && pages == 0 {
            CtxAttach::new(id, gain, at)
        } else {
            CtxAttach::range(id, gain, at, from_page, pages)
        });
    }
    Ok(out)
}

pub(super) fn parse_tokens(v: &JVal, what: &str) -> Result<Vec<u32>, String> {
    let arr = v.as_arr().ok_or_else(|| format!("{what} must be an array of token ids"))?;
    arr.iter().map(|x| parse_u32_strict(x, what)).collect()
}

/// Explicit embedding records: `{pos, vectors: [f32, ...]}` with one or more consecutive E-dimensional
/// rows, or `{pos, image_ref, encoder_fp}` resolved by the HTTP adapter into vectors. The native
/// publish path never infers images from strings.
pub(super) fn parse_embd(json: &JVal, cfg: &ServeHttpCfg) -> Result<(Vec<(usize, Vec<f32>)>, String), String> {
    let Some(arr) = json.get("embd").and_then(|v| v.as_arr()) else {
        return Ok((Vec::new(), String::new()));
    };
    let mut out = Vec::new();
    let mut fp = json.get("fingerprint").and_then(|v| v.get("encoder")).and_then(|v| v.as_str())
        .or_else(|| json.get("encoder_fp").and_then(|v| v.as_str()))
        .unwrap_or("")
        .to_string();
    for rec in arr {
        let pos = rec.get("pos")
            .ok_or_else(|| "an embd record needs pos".to_string())
            .and_then(|v| parse_usize_strict(v, "embd pos"))?;
        let label = rec.get("encoder_fp").and_then(|v| v.as_str()).unwrap_or("");
        if !label.is_empty() {
            if !fp.is_empty() { fp.push('|'); }
            fp.push_str(label);
        }
        let vectors: Vec<f32> = if let Some(v) = rec.get("vectors").and_then(|v| v.as_arr()) {
            v.iter().map(|x| {
                x.as_f64()
                    .filter(|n| n.is_finite())
                    .map(|n| n as f32)
                    .ok_or("embedding vectors must be finite numbers")
            }).collect::<Result<Vec<_>, _>>()?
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

pub(super) fn parse_kv_steps(json: &JVal) -> Result<Vec<Step>, String> {
    let arr = json.get("steps").and_then(|v| v.as_arr())
        .ok_or("a kv request needs a steps array")?;
    if arr.is_empty() { return Err("a kv request needs at least one step".into()); }
    let mut out = Vec::with_capacity(arr.len());
    for s in arr {
        let kinds = usize::from(s.get("write").is_some())
            + usize::from(s.get("map").is_some())
            + usize::from(s.get("pad").is_some());
        if kinds > 1 {
            return Err("a step must have exactly one of write, map, or pad".into());
        }
        if let Some(t) = s.get("write") {
            let toks = parse_tokens(t, "write")?;
            if toks.is_empty() { return Err("a write step needs at least one token".into()); }
            out.push(Step::Write(toks));
        } else if let Some(m) = s.get("map") {
            let id = m.get("id")
                .ok_or_else(|| "a map step needs an id".to_string())
                .and_then(|x| parse_u64_strict(x, "map id"))?;
            let from_page = opt_u32_strict(m, "from_page", "map from_page")?.unwrap_or(0);
            let pages = opt_u32_strict(m, "pages", "map pages")?.unwrap_or(0);
            out.push(Step::Map { id, from_page, pages });
        } else if let Some(p) = s.get("pad") {
            let n = parse_usize_strict(p, "pad")?;
            if n == 0 { return Err("a pad step needs a positive token count".into()); }
            out.push(Step::Pad(n));
        } else {
            return Err("each step needs write, map, or pad".into());
        }
    }
    Ok(out)
}
