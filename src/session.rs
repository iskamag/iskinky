//! A generation session: owns the context (tokens + KV/conv state on the GPU), prefill and decode loops.

use crate::engine::Engine;
use crate::hip::CmdBuf;
use crate::sampler::Sampler;
use crate::tokenizer::Tokenizer;

use std::collections::VecDeque;
use std::time::{Duration, Instant};

pub struct Session<'a> {
    pub eng: &'a Engine,
    pub tk: &'a Tokenizer,
    /// index into the engine's per-stream state (pages, conv state, token rows)
    pub stream: usize,
    /// tokens whose K/V and conv state are in the cache
    pub n_past: usize,
    /// a sampled token not yet fed through the model (it becomes the first input of the next step)
    pending: Option<u32>,
    /// committed token history for prompt/n-gram lookup speculation
    pub history: Vec<u32>,
    pub stats: Stats,
    pub spec_stats: crate::specdec::SpecStats,
}

#[derive(Default, Clone, Copy)]
pub struct Stats { pub prompt_tokens: usize, pub prompt_time: Duration, pub gen_tokens: usize, pub gen_time: Duration,
                   /// largest activation buffer (decode arena + prefill arena) any prefill needed, bytes
                   pub peak_scratch: usize }

impl<'a> Session<'a> {
    /// Stream 0's session; clears the whole engine (every stream).
    pub fn new(eng: &'a Engine, tk: &'a Tokenizer) -> Session<'a> {
        eng.reset();
        Session { eng, tk, stream: 0, n_past: 0, pending: None, history: Vec::new(), stats: Stats::default(), spec_stats: Default::default() }
    }

    /// A session on stream `stream` of an engine sized for several sequences. Clears only that
    /// stream; the other streams keep their context.
    pub fn with_stream(eng: &'a Engine, tk: &'a Tokenizer, stream: usize) -> Session<'a> {
        eng.reset_stream(stream);
        Session { eng, tk, stream, n_past: 0, pending: None, history: Vec::new(), stats: Stats::default(), spec_stats: Default::default() }
    }

    /// Resume a session whose first `n_past` tokens are already committed in `eng`'s KV/conv cache.
    pub fn resume(eng: &'a Engine, tk: &'a Tokenizer, n_past: usize) -> Session<'a> {
        assert!(!eng.paged_mode, "Session::resume trusts a caller-supplied dense cache; the paged path has no such cache to point at");
        Session { eng, tk, stream: 0, n_past, pending: None, history: Vec::new(), stats: Stats::default(), spec_stats: Default::default() }
    }

    /// Resume a paged-KV session on `stream` whose first `n_past` tokens were populated by
    /// persistent disk-cache load (`Engine::load_disk_cache`) or SCR (`Engine::scr_apply`).
    pub fn resume_paged(eng: &'a Engine, tk: &'a Tokenizer, stream: usize, n_past: usize) -> Session<'a> {
        assert!(eng.paged_decode(), "Session::resume_paged requires INK_PAGED_KV=1");
        assert!(stream < eng.streams, "stream {stream} of {}", eng.streams);
        Session { eng, tk, stream, n_past, pending: None, history: Vec::new(), stats: Stats::default(), spec_stats: Default::default() }
    }

    pub fn ctx_left(&self) -> usize { self.eng.max_ctx.saturating_sub(self.n_past + 1) }

    /// Feed `toks` (preceded by any pending sampled token) through the model in prefill chunks.
    /// Returns the greedy next token (argmax of the last position); logits stay available in the engine.
    pub fn prefill(&mut self, toks: &[u32]) -> u32 {
        self.prefill_impl(toks, true);
        self.eng.token_at_on(self.stream, self.n_past)
    }

    /// Prefill without the last chunk's logits. Callers that only need the stored K/V and conv state
    /// (`pack_ikv`) take this: a logits request runs the `--loop-cd` contrast tail, which is a
    /// diagnostic-only second pass and must not influence what the cartridge stores.
    pub fn prefill_kv_only(&mut self, toks: &[u32]) {
        self.prefill_impl(toks, false);
    }

    fn prefill_impl(&mut self, toks: &[u32], want_logits: bool) {
        let mut all: Vec<u32> = self.pending.take().into_iter().collect();
        all.extend_from_slice(toks);
        assert!(!all.is_empty());
        assert!(self.n_past + all.len() < self.eng.max_ctx, "context full ({} tokens)", self.eng.max_ctx);
        let t0 = Instant::now();
        self.eng.tier_leave(self.n_past);       // (--kv-disk) a prefill attends through the whole cache in memory
        self.eng.set_tokens_on(self.stream, self.n_past, &all);
        let end = self.n_past + all.len();
        self.eng.reserve(end + 1, true);
        self.eng.ensure_batch(all.len().min(self.eng.chunk));
        self.stats.peak_scratch = self.stats.peak_scratch.max(self.eng.mem().1);
        let mut p0 = self.n_past;
        let mut last: Option<CmdBuf> = None;
        let dspark_on = self.eng.dspark_enabled();
        let tail = self.eng.pf_tail_tokens();
        let (probe_on, probe_last_only) = self.eng.probe.borrow().as_ref()
            .map(|p| (p.enabled, p.last_only)).unwrap_or((false, false));
        while p0 < end {
            let t = (end - p0).min(self.eng.chunk);
            let is_last = p0 + t == end;
            let flush_chunk = probe_on && (!probe_last_only || is_last);
            if probe_on && probe_last_only {
                self.eng.probe.borrow_mut().as_mut().unwrap().enabled = is_last;
            }
            let cb = self.eng.gpu.cmd();
            let cheap = self.eng.pf_fast.get() && (end - (p0 + t)) >= tail;
            self.eng.pf_cheat.set(cheap);
            self.eng.encode_prefill_on(self.stream, &cb, p0, t, is_last && want_logits, is_last && want_logits);
            self.eng.pf_cheat.set(false);
            cb.commit();
            // dev probe: flush this chunk before the staging buffer is reused (one extra wait per chunk)
            if dspark_on || flush_chunk {
                cb.waitUntilCompleted();
                if dspark_on { self.eng.dspark_inject_taps(self.stream, p0, t); }
                if flush_chunk {
                    let ids = if probe_last_only {
                        &all[all.len() - 1..]
                    } else {
                        &all[p0 - self.n_past..p0 - self.n_past + t]
                    };
                    self.eng.probe.borrow_mut().as_mut().unwrap().finish_step(ids);
                }
            } else {
                last = Some(cb);
            }
            p0 += t;
        }
        if probe_on && probe_last_only {
            self.eng.probe.borrow_mut().as_mut().unwrap().enabled = true;
        }
        if let Some(cb) = last { cb.waitUntilCompleted(); }
        // INK_PAGED_KV: the prefill wrote the pages; both decode parity tables get the mappings now
        self.eng.paged_finish_prefill_on(self.stream);
        self.n_past = end;
        self.history.extend_from_slice(&all);
        self.stats.prompt_tokens += all.len();
        self.stats.prompt_time += t0.elapsed();
    }

    /// Generate up to `max` tokens after a prefill. `on_token` returns false to stop early.
    /// Greedy decoding is fully pipelined on the GPU: the argmax of step p is the embedding input of step p+1, so the CPU
    /// never sits between steps. Exactly two steps are kept in flight, so the in-flight step always processes the token
    /// just emitted: when generation stops, the context (KV + conv state) is exactly "everything emitted so far".
    /// Sampling reads the logits back each step.
    pub fn generate(&mut self, first: u32, max: usize, sampler: &mut Sampler, mut on_token: impl FnMut(u32) -> bool) -> usize {
        let t0 = Instant::now();
        let eng = self.eng;
        let eos = self.tk.eos;
        eng.release_batch();      // the prefill arena is not needed while generating
        let dump = std::env::var("INK_DUMP_TOKENS").is_ok();
        // `Engine::logits` is the single-stream slot: a batched (paged) session would record
        // another stream's distribution, so only stream 0 of the single-stream path is dumped.
        let ldump = crate::logit_dump::enabled() && self.stream == 0 && !eng.paged_decode();
        if crate::logit_dump::enabled() && !ldump && !crate::logit_dump::warned() {
            eprintln!("[logits-dump] disabled for this run: only the single-stream decode path dumps");
        }
        if ldump {
            crate::logit_dump::record(self.n_past.saturating_sub(1), 0, first, eng.logits(), eng.softcap);
        }
        if std::env::var("INK_DUMP_LOGITS").is_ok() {
            let lg = eng.logits();
            let mut idx: Vec<usize> = (0..lg.len()).collect();
            idx.sort_unstable_by(|&a, &b| lg[b].partial_cmp(&lg[a]).unwrap());
            let top: Vec<String> = idx.iter().take(8).map(|&i| format!("{i}:{:.4}", lg[i])).collect();
            eprintln!("[logits] n={} min={:.4} max={:.4} top8 {}", lg.len(), lg.iter().cloned().fold(f32::INFINITY, f32::min),
                      lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max), top.join(" "));
        }
        let mut tok = if sampler.greedy() {
            first
        } else {
            let lg = eng.logits();                       // forces the logits range D2H
            sampler.sample(lg)
        };
        if dump { eprintln!("[tok] {}", tok); }
        let mut n = 1usize;
        let mut stop = tok == eos || !on_token(tok) || n >= max || self.ctx_left() < 2;
        if sampler.greedy() {
            if stop { self.pending = Some(tok); }
            else {
                eng.set_tokens_on(self.stream, self.n_past, &[tok]);
                let mut inflight: VecDeque<(usize, CmdBuf)> = VecDeque::new();
                let step = |pos: usize| (pos, eng.step_on(self.stream, pos, true, true));
                eng.gen_reserve(self.n_past);
                let pipeline_2deep = !ldump && !eng.lazy_loop_cd_on(true);
                inflight.push_back(step(self.n_past));
                loop {
                    if pipeline_2deep && inflight.len() < 2 {
                        let pos = inflight.back().unwrap().0 + 1;
                        if pos >= eng.gen_capacity() {
                            // the K/V buffers must grow (or, with --kv-disk, be re-sized): nothing may be in flight meanwhile
                            for (_, cb) in inflight.iter() { cb.waitUntilCompleted(); }
                            eng.gen_reserve(pos);
                        }
                        inflight.push_back(step(pos));
                    }
                    let (pos, cb) = inflight.pop_front().unwrap();
                    cb.waitUntilCompleted();
                    self.n_past = pos + 1;
                    tok = eng.token_at_on(self.stream, pos + 1);
                    if ldump {
                        crate::logit_dump::record(pos, 0, tok, eng.logits(), eng.softcap);
                    }
                    if dump { eprintln!("[tok] {}", tok); }     // the pipelined loop is the generation path for every token but the first
                    n += 1;
                    stop = tok == eos || !on_token(tok) || n >= max || self.ctx_left() < 3;
                    if stop {
                        // the remaining in-flight step consumes `tok` (a real token): keep it in the context
                        match inflight.pop_front() {
                            Some((p2, cb2)) => { cb2.waitUntilCompleted(); self.n_past = p2 + 1; self.pending = None; }
                            None => self.pending = Some(tok),
                        }
                        break;
                    }
                    if !pipeline_2deep {
                        let next_pos = self.n_past;
                        if next_pos >= eng.gen_capacity() {
                            eng.gen_reserve(next_pos);
                        }
                        inflight.push_back(step(next_pos));
                    }
                }
            }
        } else {
            while !stop {
                eng.set_tokens_on(self.stream, self.n_past, &[tok]);
                eng.gen_reserve(self.n_past);
                eng.step_on(self.stream, self.n_past, true, false).waitUntilCompleted();
                self.n_past += 1;
                let lg = eng.logits();
                tok = sampler.sample(lg);
                if ldump {
                    crate::logit_dump::record(self.n_past.saturating_sub(1), 0, tok, lg, eng.softcap);
                }
                if dump { eprintln!("[tok] {}", tok); }
                n += 1;
                stop = tok == eos || !on_token(tok) || n >= max || self.ctx_left() < 2;
            }
            self.pending = Some(tok);
        }
        self.stats.gen_tokens += n;
        self.stats.gen_time += t0.elapsed();
        n
    }

    /// Lossless speculative decoding (prompt/n-gram lookup + batched-decode verify + exact 48-slot CS rollback).
    /// Requires paged KV (`INK_PAGED_KV=1`); falls back to `generate` if speculation is disabled or paged KV is off.
    pub fn generate_spec(
        &mut self,
        first: u32,
        max: usize,
        sampler: &mut Sampler,
        cfg: crate::specdec::SpecCfg,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> usize {
        if (!cfg.enabled() && !self.eng.dspark_enabled()) || !self.eng.paged_decode() || self.eng.tier_on() {
            return self.generate(first, max, sampler, on_token);
        }
        let t0 = Instant::now();
        let eng = self.eng;
        let eos = self.tk.eos;
        eng.release_batch();

        let mut tok = if sampler.greedy() { first } else { sampler.sample(eng.logits()) };
        let hist_slice = &self.history[self.history.len().saturating_sub(32768)..];
        let mut sam = crate::specdec::DualSamDrafter::from_prompt(
            hist_slice,
            cfg.min_ngram.max(3),
            crate::specdec::SPEC_MAX_VERIFY - 1,
        );
        self.history.push(tok);
        sam.observe_committed(tok);
        let mut n = 1usize;
        let mut stop = tok == eos || !on_token(tok) || n >= max || self.ctx_left() < 2;

        let diag = std::env::var("INK_DSPARK_DIAG").is_ok();
        let mut diag_slot_acc = [0usize; 8];
        let mut diag_slot_prop = [0usize; 8];
        let mut diag_draft_s = 0.0f64;
        let mut diag_verify_s = 0.0f64;
        let mut diag_commit_s = 0.0f64;

        while !stop {
            let max_rem = (max - n).saturating_sub(1).min(self.ctx_left().saturating_sub(1)).min(crate::specdec::SPEC_MAX_VERIFY - 1);
            if !eng.dspark_is_synced(self.stream, self.n_past) && cfg.loop_enabled() && max_rem >= 1 {
                // Zero-VRAM shared-prefix loop-skipping self-speculation (`--spec-loop`)
                let k_draft = cfg.loop_draft.min(max_rem);
                let pos0 = self.n_past;
                let tv0 = Instant::now();
                let mut draft_smp = if sampler.greedy() {
                    None
                } else {
                    let seed = (pos0 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (tok as u64) ^ 0x517C_C1B7;
                    Some(Sampler::new(sampler.temp, sampler.top_k, sampler.top_p, eng.softcap, seed))
                };
                let (drafts, draft_dists, target_am) = eng.spec_loop_round_on(
                    self.stream, pos0, tok, k_draft, cfg.loop_mode, draft_smp.as_mut(),
                );
                diag_verify_s += tv0.elapsed().as_secs_f64();
                let ntok = drafts.len() + 1;

                let (emitted, accepted, committed) = if sampler.greedy() {
                    crate::specdec::verify_greedy(&drafts, &target_am)
                } else {
                    crate::specdec::verify_rejection_stochastic_lazy(&drafts, draft_dists.as_ref().unwrap(), |b| eng.batch_logits(b), sampler)
                };

                if diag {
                    for s in 0..drafts.len().min(8) {
                        diag_slot_prop[s] += 1;
                        if s < accepted { diag_slot_acc[s] += 1; }
                    }
                }

                // Emit tokens and stop at EOS / max / callback false BEFORE committing KV/CS so
                // multi-turn `Session` never over-commits past the final emitted pending token.
                let mut last_tok = tok;
                let mut pushed = 0usize;
                for &et in &emitted {
                    self.spec_stats.verify_emitted += 1;
                    self.history.push(et);
                    sam.observe_committed(et);
                    last_tok = et;
                    n += 1;
                    pushed += 1;
                    if et == eos || !on_token(et) || n >= max || eng.max_ctx.saturating_sub(pos0 + pushed) < 2 {
                        stop = true;
                        break;
                    }
                }
                let actual_commit = pushed.min(committed).max(1);
                let tc0 = Instant::now();
                eng.commit_spec_loop_on(self.stream, pos0, actual_commit, ntok, cfg.loop_mode);
                diag_commit_s += tc0.elapsed().as_secs_f64();
                self.n_past = pos0 + actual_commit;

                self.spec_stats.verify_rounds += 1;
                self.spec_stats.draft_proposed += drafts.len();
                self.spec_stats.draft_accepted += accepted.min(actual_commit.saturating_sub(1));
                tok = last_tok;
                continue;
            }
            let td0 = Instant::now();
            let sam_verbatim = if max_rem >= 1 {
                sam.propose(6, max_rem).map(|(_, toks)| toks)
            } else {
                None
            };
            let (drafts, draft_dists) = if let Some(toks) = sam_verbatim {
                (toks, None)
            } else if eng.dspark_is_synced(self.stream, self.n_past) && max_rem >= 1 {
                let d_temp = if sampler.greedy() { 0.0 } else { sampler.temp };
                let seed = (self.n_past as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (tok as u64);
                eng.dspark_draft_block(self.stream, self.n_past, tok, max_rem, d_temp, seed)
            } else if cfg.max_draft > 0 && max_rem >= 1 {
                let k = cfg.max_draft.min(max_rem);
                (sam.propose(cfg.min_ngram, k).map_or_else(Vec::new, |(_, t)| t), None)
            } else {
                (Vec::new(), None)
            };
            diag_draft_s += td0.elapsed().as_secs_f64();
            if drafts.is_empty() {
                // No draft match: normal single-token decode step (zero speculation overhead).
                eng.set_tokens_on(self.stream, self.n_past, &[tok]);
                eng.gen_reserve(self.n_past);
                eng.step_on(self.stream, self.n_past, true, sampler.greedy()).waitUntilCompleted();
                self.n_past += 1;
                self.spec_stats.fallback_steps += 1;
                tok = if sampler.greedy() {
                    eng.token_at_on(self.stream, self.n_past)
                } else {
                    sampler.sample(eng.logits())
                };
                self.history.push(tok);
                sam.observe_committed(tok);
                n += 1;
                stop = tok == eos || !on_token(tok) || n >= max || self.ctx_left() < 2;
            } else {
                // Verify [tok, drafts[0], ..., drafts[d-1]] in ONE batched-decode GEMV pass.
                let mut block = Vec::with_capacity(1 + drafts.len());
                block.push(tok);
                block.extend_from_slice(&drafts);
                let ntok = block.len();
                let pos0 = self.n_past;
                let tv0 = Instant::now();
                let target_am = eng.verify_batch_on(self.stream, pos0, &block);
                diag_verify_s += tv0.elapsed().as_secs_f64();

                let (emitted, accepted, committed) = if sampler.greedy() {
                    crate::specdec::verify_greedy(&drafts, &target_am)
                } else if let Some(ref dists) = draft_dists {
                    crate::specdec::verify_rejection_stochastic_lazy(&drafts, dists, |b| eng.batch_logits(b), sampler)
                } else {
                    crate::specdec::verify_rejection_deterministic_lazy(&drafts, |b| eng.batch_logits(b), sampler)
                };

                if diag {
                    for s in 0..drafts.len().min(8) {
                        diag_slot_prop[s] += 1;
                        if s < accepted { diag_slot_acc[s] += 1; }
                    }
                    if self.spec_stats.verify_rounds < 8 {
                        let d_s: Vec<String> = drafts.iter().map(|&t| format!("{t}({:?})", String::from_utf8_lossy(&self.tk.decode_bytes(t)))).collect();
                        let t_s: Vec<String> = target_am.iter().map(|&t| format!("{t}({:?})", String::from_utf8_lossy(&self.tk.decode_bytes(t)))).collect();
                        eprintln!("[dspark-diag] r={} pos={} acc={}/{} | draft=[{}] | target=[{}]",
                            self.spec_stats.verify_rounds, pos0, accepted, drafts.len(), d_s.join(", "), t_s.join(", "));
                    }
                }

                // Emit verified tokens in exact order; stop on eos / max / callback false BEFORE
                // committing KV/CS + DSpark taps so multi-turn state never over-commits.
                let mut last_tok = tok;
                let mut pushed = 0usize;
                for &et in &emitted {
                    self.spec_stats.verify_emitted += 1;
                    self.history.push(et);
                    sam.observe_committed(et);
                    last_tok = et;
                    n += 1;
                    pushed += 1;
                    if et == eos || !on_token(et) || n >= max || eng.max_ctx.saturating_sub(pos0 + pushed) < 2 {
                        stop = true;
                        break;
                    }
                }
                let actual_commit = pushed.min(committed).max(1);
                let tc0 = Instant::now();
                eng.commit_verify_on(self.stream, pos0, actual_commit, ntok);
                diag_commit_s += tc0.elapsed().as_secs_f64();
                self.n_past = pos0 + actual_commit;

                self.spec_stats.verify_rounds += 1;
                self.spec_stats.draft_proposed += drafts.len();
                self.spec_stats.draft_accepted += accepted.min(actual_commit.saturating_sub(1));
                tok = last_tok;
            }
        }
        if diag && self.spec_stats.verify_rounds > 0 {
            let r = self.spec_stats.verify_rounds as f64;
            let slots: Vec<String> = (0..7)
                .filter(|&s| diag_slot_prop[s] > 0)
                .map(|s| format!("s{}={}/{} ({:.1}%)",
                    s, diag_slot_acc[s], diag_slot_prop[s], 100.0 * diag_slot_acc[s] as f64 / diag_slot_prop[s].max(1) as f64))
                .collect();
            eprintln!("[dspark-diag] per-round avg: draft={:.2} ms | verify={:.2} ms | commit+inj={:.2} ms | {}",
                1e3 * diag_draft_s / r, 1e3 * diag_verify_s / r, 1e3 * diag_commit_s / r, slots.join(" "));
        }
        self.pending = Some(tok);
        self.stats.gen_tokens += n;
        self.stats.gen_time += t0.elapsed();
        n
    }
}

/// Streams model output: hides protocol tokens, dims the reasoning, emits valid UTF-8 only.
pub struct Renderer { buf: Vec<u8>, pub thinking: bool, pub show_thinking: bool, pub raw: bool, think_note: bool }

impl Renderer {
    pub fn new(show_thinking: bool, raw: bool) -> Renderer { Renderer { buf: Vec::new(), thinking: false, show_thinking, raw, think_note: false } }

    pub fn push(&mut self, tk: &Tokenizer, t: u32, out: &mut impl std::io::Write) {
        if self.raw { self.emit(&tk.decode_bytes(t), out); return; }
        if tk.is_special(t) {
            let s = String::from_utf8_lossy(&tk.decode_bytes(t)).to_string();
            match s.as_str() {
                "<|content_thinking|>" => {
                    self.thinking = true;
                    if self.show_thinking { let _ = write!(out, "\x1b[2m"); } else if !self.think_note { let _ = write!(out, "\x1b[2m(thinking…)\x1b[0m "); self.think_note = true; }
                }
                "<|content_text|>" => { self.thinking = false; }
                "<|end_message|>" => { if self.thinking && self.show_thinking { let _ = write!(out, "\x1b[0m\n\n"); } self.thinking = false; }
                "<|message_model|>" | "<|content_model_end_sampling|>" => {}
                _ => { let _ = write!(out, "{s}"); }
            }
            let _ = out.flush();
            return;
        }
        if self.thinking && !self.show_thinking { return; }
        self.emit(&tk.decode_bytes(t), out);
    }

    fn emit(&mut self, bytes: &[u8], out: &mut impl std::io::Write) {
        self.buf.extend_from_slice(bytes);
        let valid = match std::str::from_utf8(&self.buf) { Ok(_) => self.buf.len(), Err(e) => e.valid_up_to() };
        if valid > 0 {
            let _ = out.write_all(&self.buf[..valid]);
            let _ = out.flush();
            self.buf.drain(..valid);
        }
        if self.buf.len() > 8 { self.buf.clear(); }
    }

    pub fn end(&mut self, out: &mut impl std::io::Write) {
        if self.thinking && self.show_thinking { let _ = write!(out, "\x1b[0m"); }
        let _ = out.flush();
    }
}
