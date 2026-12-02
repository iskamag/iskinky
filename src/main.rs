use inkling::batch::{self, BatchEngine, SampleCfg};
use inkling::engine::{self, BatchSample, Engine, LoadOpts};
use inkling::paged::PageBudget;
use inkling::serve::{self, PagedBatchEngine, ServeHttpCfg, ServeReq};
use inkling::{kv256k, kv_probe, kv_share, metal, offload, persona, webui};
use inkling::multistream::{MsAdapter, MsEngine, MsSamplerCfg, CH_AGENT_IN, CH_USER_IN};
use inkling::sampler::Sampler;
use inkling::session::{Renderer, Session};
use inkling::tokenizer::Tokenizer;

use std::collections::VecDeque;
use std::io::{BufRead, Write};

const DEFAULT_MODEL: &str = "~/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf";
const DEFAULT_ADAPTER: &str = "/Users/eris/Documents/Programming/Projects/inkling-multistream/checkpoints/native_ms_v5_selfplay_rl_best.imsa";

const USAGE: &str = "inkling - a hand-fused Metal inference engine for Thinking Machines Inkling 2 Mini

usage: inkling <command> [options]

commands:
  chat              interactive multi-turn chat (KV cache reused across turns)
  run -p TEXT       one prompt, streamed
  multistream       run 7-channel Multi-Stream inference with an .imsa adapter (-a PATH -p TEXT)
  serve             launch interactive 7-channel Multi-Stream WebUI (--adapter PATH --port 8765)
  persona-serve     launch single-stream Dual-Persona (Eris <-> Ziz) Option B LoRA Chat WebUI
  persona-check     verify Option B Dual-Persona prefill/decode parity and sample speed
  batch             high-throughput parallel batch generation (-b N, -p TEXT or --prompts FILE)
  batch-paged       ROCm paged multi-stream batch generation (-b N, -p TEXT or --prompts FILE)
  serve-paged       ROCm paged multi-stream HTTP/SSE server (--port N, -b N)
  pack-ikv          compile a text/file into a BOS-stripped .ikv KV cartridge (-f FILE --out PATH)
  inspect-ikv       inspect header metadata of an .ikv KV cartridge (--ikv PATH)
  info              load the model and print the type census + weight placement plan (no step)
  bench             greedy prefill + decode benchmark
  bench-batch       parallel batched decode throughput sweep (-b N or -b 1,8,32,64,128,256)
  check --ref P     compare logits against a llama.cpp reference dump (tools/ref_logits)
  check-batch --ref P  verify batched decode (independent & shared-prefix) against single-stream & ref

options:
  -m, --model PATH  GGUF file (default: LM Studio's Inkling-2-Mini Q4_K_M)
  -a, --adapter PATH  .imsa Multi-Stream adapter file (multistream/serve)
  --port N          HTTP port for WebUI (serve, default 8765)
  --ticks N         max ticks for multistream CLI (default 96)
  --max-kv N        max non-silent KV keys for multistream/serve (default 4096)
  --silence-penalty F  logit penalty subtracted from <|silence|> (default 0.0)
  --interrupt TEXT  schedule a mid-stream user_input interrupt (multistream CLI)
  --interrupt-at T  tick to inject --interrupt (default 14)
  --peer-kv STR     auto-peer key=val list (e.g. 'code_18=831', multistream CLI)
  -p, --prompt TEXT prompt text (run/bench/batch/multistream)  -f FILE  read the prompt from a file
  --prompts FILE    file with one prompt per line (batch / bench-batch independent mode)
  -b, --batch N     batch size or comma-separated sweep (e.g. -b 256 or -b 1,16,64,128,256)
  --shared          share prompt prefix KV cache across streams (batch/bench-batch/prof-batch)
  --independent     give each stream its own independent KV cache (bench-batch/prof-batch)
  -n N              max new tokens (default 2048, bench 128)
  -c, --ctx N       context length (default 16384)
  --effort E        reasoning effort: none|minimal|low|medium|high|xhigh|<0..0.99> (default high)
  --system TEXT     system prompt
  --temp T          temperature (default 1.0; 0 = greedy, fully GPU-pipelined)
  --top-p P, --top-k K, --seed S
  --greedy          same as --temp 0
  --hide-thinking   do not print the reasoning stream
  --loop-cd A       loop-wise contrastive decoding: z = (1 + A) * z_last - A * z_early,
                    where z_early is the same position's logits at the end of an early loop pass
                    (default 0.35; 0 = off, 0.25-0.5 recommended)
  --loop-cd-pass N  which loop pass to contrast against (0..2, default 0)
  --kv-disk         keep only half of the K/V cache in memory while generating (fp16 or --kv8); the older half lives
                    in a temporary file and is read back for every token (slower generation). With INK_PAGED_KV=1 it
                    tiers the full-attention pages instead of the dense rings
  --kv-cache-save P persist the paged K/V cache (full-attention pages + tokens + conv seam) to P after prefill
  --kv-cache-load P restore a persisted paged K/V cache from P (exact full-slot paste + SWA bounded replay or SCR)
  --swa-replay N    SWA bounded replay window in tokens on --kv-cache-load (default 1024; 0 = exact paste if SWA saved)
  --kv-cache-exact  also persist SWA pages when saving (--kv-cache-save) for zero-replay exact paste
  --scr-repair W    SCR repair window W tokens at seams when --kv-cache-load prompt differs (default 3)
  --scr-max-spans K max relocated spans for SCR (default 6)
  --kv8             8-bit K/V cache (lossy; opt-out of default --kv4)
  --kv4             hybrid WHT-KV4 full-attention + 8-bit SWA (default for run/chat/serve-paged/batch-paged/pack-ikv)
  --fp16-kv         full 16-bit K/V cache (opt-out of default --kv4)
  --sparse-topk K   paged sparse full-attention: attend top-K Quest-scored far pages + sink + recent (interacts with --kv-disk)
  --sparse-recent R always-kept trailing recent full-attention pages for --sparse-topk (default 4)
  --spec-lookup     lossless prompt/n-gram lookup speculative decoding on paged KV (implies paged KV)
  --spec-draft D    max draft tokens per speculative verify step (1..=7, default 3 when --spec-lookup is set)
  --spec-loop       zero-VRAM 1-pass loop-skipping self-speculation (drafts via Pass 2 KV slots without loopcd, verifies full model)
  --spec-loop-n K   draft tokens per --spec-loop round (1..=7, default 3)
  --spec-loop-mode M  --spec-loop draft path: l2t (1-pass Pass 2 KV, default), l02 (Loop 0 -> Loop 2), or l0 (Loop 0 -> Tail)
  --dspark PATH     load Inkling-2-Mini native DSpark block-8 drafter GGUF for lossless speculative decoding (implies paged KV)
  --dspark-n D      max draft tokens per DSpark round (1..=7, default 5 with adaptive K)
  --qualia PATH     apply a .qualia ternary weight-edit + static residual-bias cartridge at load time (non-destructive)
  --mmproj PATH     load Inkling-2-Mini inkling2v vision projector GGUF into Host RAM (0 MB VRAM, CPU AVX2)
  --image PATH      attach image file/URL/data-URL to `run` prompt (repeatable; requires --mmproj)
  --cpu-offload     dynamic CPU↔GPU decode demotion during long prefills + auto-promotion back to GPU (batch-paged/serve-paged)
  --ikv PATH        mount an .ikv cartridge (repeatable; 0 GPU VRAM until hit) or inspect with inspect-ikv
  --out PATH        output path for pack-ikv
  --bos-sink N      throwaway BOS sink tokens prepended & stripped by pack-ikv (default 8)
  --chunk-reuse     enable cross-user arbitrary-offset NoPE chunk reuse (default on in serve-paged)
  --no-chunk-reuse  disable cross-user NoPE chunk reuse
  --host-cache-mib N Host-RAM spill cache budget in MiB for evicted GPU KV pages (default 6144; 0 = off)
  --max-mem GB      hard cap on batch working GPU memory in GiB (default: safe auto <= 10 GiB)
  --raw             do not apply the chat template; print special tokens";

struct Opts {
    model: String, prompt: String, n: usize, ctx: usize, raw: bool, effort: String, reference: String, quiet: bool, stop: usize,
    system: String, temp: f32, top_p: f32, top_k: usize, seed: u64, hide_thinking: bool, n_set: bool,
    batch: String, prompts_file: String, shared: bool, independent: bool, max_mem: Option<f64>,
    adapter: String, adapter_set: bool, port: u16, ticks: usize, max_kv: usize, silence_penalty: f32,
    interrupt: String, interrupt_at: u32, peer_kv: String, temp_set: bool,
    eris: String, ziz: String, webui: String, contexts: String, policy: String, subtest: String,
    kv_bits: u32, topk_pages: usize, loop_cd: f32, loop_cd_pass: usize,
    kv_cache_save: String, kv_cache_load: String, swa_replay: usize, kv_cache_exact: bool,
    scr_repair: usize, scr_max_spans: usize,
    spec_draft: usize, spec_loop: inkling::specdec::SpecLoopMode, spec_loop_n: usize,
    dspark_path: String, dspark_n: usize, qualia_path: String, mmproj: String, images: Vec<String>, cpu_offload: bool,
    ikv_paths: Vec<String>, out_path: String, bos_sink: usize,
    chunk_reuse: Option<bool>, host_cache_mib: Option<usize>,
}

fn parse() -> (String, Opts) {
    let mut args = std::env::args().skip(1);
    let cmd = args.next().unwrap_or_else(|| "help".into());
    let home = std::env::var("HOME").unwrap_or_default();
    let mut o = Opts { model: DEFAULT_MODEL.replace('~', &home), prompt: "Write a haiku about the ocean.".into(), n: 2048, ctx: 16384,
                       raw: false, effort: "high".into(), reference: String::new(), quiet: false, stop: 1, system: String::new(),
                       temp: 1.0, top_p: 0.95, top_k: 64, seed: 0, hide_thinking: false, n_set: false,
                       batch: "64".into(), prompts_file: String::new(), shared: false, independent: false, max_mem: None,
                       adapter: DEFAULT_ADAPTER.into(), adapter_set: false, port: 8765, ticks: 96, max_kv: 4096, silence_penalty: 0.0,
                       interrupt: String::new(), interrupt_at: 14, peer_kv: String::new(), temp_set: false,
                       eris: "/Users/eris/Documents/Programming/Projects/ErisLLM/inkling2/runs/eris/pass3_think/adapter_final.ilora".into(),
                       ziz: "/Users/eris/Documents/Programming/Projects/ErisLLM/inkling2/runs/zizzyinky/run1/adapter_best.ilora".into(),
                       webui: "/Users/eris/Documents/Programming/Projects/ErisLLM/inkling2/webui/index.html".into(),
                       contexts: "/Users/eris/Documents/Programming/Projects/ErisLLM/data/dataset/contexts.json".into(),
                       policy: "sweep".into(), subtest: "all".into(), kv_bits: 4, topk_pages: 64, loop_cd: engine::DEFAULT_LOOP_CD, loop_cd_pass: 0,
                       kv_cache_save: String::new(), kv_cache_load: String::new(), swa_replay: engine::EXT,
                       kv_cache_exact: false, scr_repair: inkling::scr::DEFAULT_REPAIR_W, scr_max_spans: inkling::scr::DEFAULT_MAX_SPANS,
                       spec_draft: 0, spec_loop: inkling::specdec::SpecLoopMode::Off, spec_loop_n: 3,
                       dspark_path: String::new(), dspark_n: 5, qualia_path: String::new(), mmproj: String::new(), images: Vec::new(), cpu_offload: false,
                       ikv_paths: Vec::new(), out_path: String::new(), bos_sink: inkling::ikv::DEFAULT_BOS_SINK,
                       chunk_reuse: None, host_cache_mib: None };
    let mut kv_explicit = false;
    while let Some(a) = args.next() {
        let mut v = || args.next().unwrap_or_else(|| { eprintln!("missing value for {a}"); std::process::exit(2) });
        match a.as_str() {
            "-m" | "--model" => o.model = v(),
            "-a" | "--adapter" => { o.adapter = v(); o.adapter_set = true; }
            "--eris" => o.eris = v(),
            "--ziz" => o.ziz = v(),
            "--webui" => o.webui = v(),
            "--contexts" => o.contexts = v(),
            "--policy" => o.policy = v(),
            "--subtest" => o.subtest = v(),
            "--kv-bits" => o.kv_bits = v().parse().expect("kv-bits"),
            "--topk-pages" => o.topk_pages = v().parse().expect("topk-pages"),
            "--port" => o.port = v().parse().expect("port"),
            "--ticks" => o.ticks = v().parse().expect("ticks"),
            "--max-kv" => o.max_kv = v().parse().expect("max-kv"),
            "--silence-penalty" => o.silence_penalty = v().parse().expect("silence-penalty"),
            "--interrupt" => o.interrupt = v(),
            "--interrupt-at" => o.interrupt_at = v().parse().expect("interrupt-at"),
            "--peer-kv" => o.peer_kv = v(),
            "-p" | "--prompt" => o.prompt = v(),
            "-f" | "--file" => o.prompt = std::fs::read_to_string(v()).expect("read prompt file"),
            "--prompts" => o.prompts_file = v(),
            "-b" | "--batch" => o.batch = v(),
            "--shared" => o.shared = true,
            "--independent" => o.independent = true,
            "--max-mem" => o.max_mem = Some(v().parse().expect("max-mem GiB")),
            "-n" => { o.n = v().parse().unwrap(); o.n_set = true; }
            "-c" | "--ctx" => o.ctx = v().parse::<usize>().unwrap().div_ceil(64) * 64,
            "--raw" => o.raw = true,
            "--kv8" => {
                engine::KV8.store(true, std::sync::atomic::Ordering::Relaxed);
                engine::KV4.store(false, std::sync::atomic::Ordering::Relaxed);
                kv_explicit = true;
            }
            "--kv4" => {
                engine::KV4.store(true, std::sync::atomic::Ordering::Relaxed);
                kv_explicit = true;
            }
            "--fp16-kv" => {
                engine::KV4.store(false, std::sync::atomic::Ordering::Relaxed);
                engine::KV8.store(false, std::sync::atomic::Ordering::Relaxed);
                kv_explicit = true;
            }
            "--sparse-topk" => engine::SPARSE_TOPK.store(v().parse().expect("sparse-topk"), std::sync::atomic::Ordering::Relaxed),
            "--sparse-recent" => engine::SPARSE_RECENT.store(v().parse().expect("sparse-recent"), std::sync::atomic::Ordering::Relaxed),
            "--spec-lookup" => { if o.spec_draft == 0 { o.spec_draft = 3; } std::env::set_var("INK_PAGED_KV", "1"); }
            "--spec-draft" => { o.spec_draft = v().parse::<usize>().expect("spec-draft").min(inkling::specdec::SPEC_MAX_VERIFY - 1); if o.spec_draft > 0 { std::env::set_var("INK_PAGED_KV", "1"); } }
            "--spec-loop" => { if o.spec_loop == inkling::specdec::SpecLoopMode::Off { o.spec_loop = inkling::specdec::SpecLoopMode::L2t; } std::env::set_var("INK_PAGED_KV", "1"); }
            "--spec-loop-n" => { o.spec_loop_n = v().parse::<usize>().expect("spec-loop-n").clamp(1, inkling::specdec::SPEC_MAX_VERIFY - 1); if o.spec_loop == inkling::specdec::SpecLoopMode::Off { o.spec_loop = inkling::specdec::SpecLoopMode::L2t; } std::env::set_var("INK_PAGED_KV", "1"); }
            "--spec-loop-mode" => {
                o.spec_loop = match v().to_ascii_lowercase().as_str() {
                    "l2t" | "2t" | "2" => inkling::specdec::SpecLoopMode::L2t,
                    "l02" | "0-2" | "02" => inkling::specdec::SpecLoopMode::L02,
                    "l0" | "0" => inkling::specdec::SpecLoopMode::L0,
                    "off" | "none" => inkling::specdec::SpecLoopMode::Off,
                    other => panic!("unknown --spec-loop-mode '{other}' (expected l2t|l02|l0|off)"),
                };
                if o.spec_loop != inkling::specdec::SpecLoopMode::Off { std::env::set_var("INK_PAGED_KV", "1"); }
            }
            "--dspark" => { o.dspark_path = v(); std::env::set_var("INK_PAGED_KV", "1"); }
            "--dspark-n" => { o.dspark_n = v().parse::<usize>().expect("dspark-n").clamp(1, inkling::specdec::SPEC_MAX_VERIFY - 1); }
            "--qualia" => o.qualia_path = v(),
            "--mmproj" => o.mmproj = v(),
            "--image" => o.images.push(v()),
            "--cpu-offload" => o.cpu_offload = true,
            "--ikv" => o.ikv_paths.push(v()),
            "--out" => o.out_path = v(),
            "--bos-sink" => o.bos_sink = v().parse().expect("bos-sink"),
            "--chunk-reuse" => o.chunk_reuse = Some(true),
            "--no-chunk-reuse" => o.chunk_reuse = Some(false),
            "--host-cache-mib" => o.host_cache_mib = Some(v().parse().expect("host-cache-mib")),
            "--kv-disk" => engine::KV_DISK.store(true, std::sync::atomic::Ordering::Relaxed),
            "--kv-cache-save" => o.kv_cache_save = v(),
            "--kv-cache-load" => o.kv_cache_load = v(),
            "--swa-replay" => o.swa_replay = v().parse().expect("swa-replay"),
            "--kv-cache-exact" => o.kv_cache_exact = true,
            "--scr-repair" => o.scr_repair = v().parse().expect("scr-repair"),
            "--scr-max-spans" => o.scr_max_spans = v().parse().expect("scr-max-spans"),
            "--effort" => o.effort = v(),
            "--system" => o.system = v(),
            "--temp" => { o.temp = v().parse().unwrap(); o.temp_set = true; }
            "--top-p" => o.top_p = v().parse().unwrap(),
            "--top-k" => o.top_k = v().parse().unwrap(),
            "--seed" => o.seed = v().parse().unwrap(),
            "--greedy" => { o.temp = 0.0; o.temp_set = true; }
            "--hide-thinking" => o.hide_thinking = true,
            "--loop-cd" => o.loop_cd = v().parse().expect("loop-cd alpha"),
            "--loop-cd-pass" => o.loop_cd_pass = v().parse().expect("loop-cd pass"),
            "--ref" => o.reference = v(),
            "-q" => o.quiet = true,
            "--stop" => o.stop = v().parse().unwrap(),
            "-h" | "--help" => { println!("{USAGE}"); std::process::exit(0) }
            _ => { eprintln!("unknown option {a}\n\n{USAGE}"); std::process::exit(2) }
        }
    }
    if !kv_explicit && matches!(cmd.as_str(), "run" | "chat" | "batch-paged" | "serve-paged" | "pack-ikv") {
        engine::KV4.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    if o.seed == 0 { o.seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64; }
    (cmd, o)
}

/// reasoning effort as rendered by the GGUF chat template
fn effort_str(e: &str) -> String {
    let v = match e.trim() {
        "none" => 0.0, "minimal" => 0.1, "low" => 0.2, "medium" => 0.7, "high" => 0.9, "xhigh" | "max" => 0.99,
        x => x.parse::<f64>().unwrap_or(0.9).clamp(0.0, 0.99),
    };
    if v == 0.0 { "0".into() } else { format!("{v}") }
}

fn first_turn(o: &Opts, user: &str) -> String {
    let mut s = String::new();
    if !o.system.is_empty() { s += &format!("<|message_system|><|content_text|>{}<|end_message|>", o.system); }
    s += &format!("<|message_system|><|content_text|>Thinking effort level: {}<|end_message|>", effort_str(&o.effort));
    s += &format!("<|message_user|><|content_text|>{user}<|end_message|>");
    s
}

fn softcap(x: f32, c: f32) -> f32 { if c > 0.0 { c * (x / c).tanh() } else { x } }

/// --loop-cd: loop-wise contrastive decoding on prefill's last token and decode steps (0 disables)
fn set_loop_cd(eng: &Engine, o: &Opts) {
    eng.loop_cd.set(o.loop_cd);
    eng.loop_cd_pass.set(o.loop_cd_pass);
    if o.loop_cd != 0.0 {
        eprintln!("[inkling] --loop-cd {} against pass {}", o.loop_cd, o.loop_cd_pass);
    }
    if !o.qualia_path.is_empty() {
        eng.apply_qualia(&o.qualia_path);
    }
    if !o.dspark_path.is_empty() {
        eng.attach_dspark(&o.dspark_path, o.dspark_n);
    }
}

fn dspark_reserve_bytes(o: &Opts) -> usize {
    if !o.dspark_path.is_empty() {
        (478 << 20) + o.ctx * inkling::dspark::DS_KV_TOK_STRIDE
    } else {
        0
    }
}

fn run(o: &Opts) {
    let extra_reserve_bytes = dspark_reserve_bytes(o);
    let eng = if extra_reserve_bytes > 0 {
        Engine::load_with_opts(&o.model, LoadOpts {
            max_ctx: o.ctx,
            kv8: engine::KV8.load(std::sync::atomic::Ordering::Relaxed),
            kv4: engine::KV4.load(std::sync::atomic::Ordering::Relaxed),
            streams: 1,
            extra_reserve_bytes,
            ..Default::default()
        })
    } else {
        Engine::load(&o.model, o.ctx)
    };
    set_loop_cd(&eng, o);
    let tk = Tokenizer::load(&eng.g);
    let mut sampler = Sampler::new(o.temp, o.top_k, o.top_p, eng.softcap, o.seed);
    let mut toks: Vec<u32> = Vec::new();
    let mut vision_overrides: Vec<(usize, Vec<f32>)> = Vec::new();
    if !o.images.is_empty() {
        if o.mmproj.is_empty() {
            eprintln!("error: --image requires --mmproj <path>");
            std::process::exit(2);
        }
        let vision = inkling::vision::VisionEncoder::load(&o.mmproj).expect("load mmproj");
        let placeholder_tok = tk.encode("<|unused_200054|>", true).first().copied().unwrap_or(0);
        let mut prefix = String::new();
        if !o.system.is_empty() {
            prefix += &format!("<|message_system|><|content_text|>{}<|end_message|>", o.system);
        }
        prefix += &format!("<|message_system|><|content_text|>Thinking effort level: {}<|end_message|>", effort_str(&o.effort));
        toks.extend(tk.encode(&prefix, true));
        for img_src in &o.images {
            let enc = vision.encode_source(img_src).unwrap_or_else(|e| {
                eprintln!("error encoding image '{img_src}': {e}");
                std::process::exit(2);
            });
            toks.extend(tk.encode("<|message_user|><|content_image|>", true));
            let pos0 = toks.len();
            toks.resize(pos0 + enc.n_tokens, placeholder_tok);
            for i in 0..enc.n_tokens {
                vision_overrides.push((pos0 + i, enc.embds[i * enc.proj_dim..(i + 1) * enc.proj_dim].to_vec()));
            }
            toks.extend(tk.encode("<|end_message|>", true));
        }
        toks.extend(tk.encode(&format!("<|message_user|><|content_text|>{}<|end_message|>", o.prompt), true));
    } else {
        let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt) };
        toks = tk.encode(&text, true);
    }
    let (mut sess, first) = if !o.kv_cache_load.is_empty() {
        let path = std::path::Path::new(&o.kv_cache_load);
        let hdr = inkling::kvcache_disk::read_header(path).expect("read disk KV cache header");
        let same_toks = vision_overrides.is_empty()
            && hdr.n_tokens as usize == toks.len()
            && hdr.toks_hash == inkling::kvcache_disk::hash_tokens(&toks);
        if same_toks {
            let (_loaded, st) = eng.load_disk_cache(
                0,
                path,
                inkling::kvcache_disk::LoadCacheOpts { swa_replay: o.swa_replay, ..Default::default() },
            ).expect("load disk KV cache");
            assert!(sampler.greedy() || st.restored_logits,
                    "--kv-cache-load exact-paste without saved logits requires --greedy (or --swa-replay > 0)");
            eprintln!("[inkling] loaded disk KV cache: {} tok ({} full pages pasted, replayed {} tok from {}, direct_io={})",
                      st.n_tokens, st.n_full_pages, st.replay_tokens, st.replay_start, st.direct_io);
            (Session::resume_paged(&eng, &tk, 0, st.n_tokens), st.first_token)
        } else {
            let (old_toks, st) = eng.load_disk_cache(
                0,
                path,
                inkling::kvcache_disk::LoadCacheOpts { skip_replay: true, compute_logits: false, ..Default::default() },
            ).expect("load disk KV cache for SCR");
            let scr_cfg = inkling::scr::ScrConfig {
                max_spans: o.scr_max_spans,
                repair_w: o.scr_repair,
                swa_replay: o.swa_replay,
                preserve_intact_swa: false,
                ..Default::default()
            };
            let scr = if vision_overrides.is_empty() {
                eng.scr_apply(0, &old_toks, &toks, scr_cfg)
            } else {
                let new_keys = inkling::vision::build_vision_cache_keys(&toks, &vision_overrides);
                inkling::scr::apply_scr_with_keys(&eng, 0, &old_toks, &new_keys, &toks, &vision_overrides, scr_cfg)
            };
            eprintln!("[inkling] disk KV + SCR: {} -> {} tok | reused {} ({} zc pages, {} row-copied), prefilled {} tok (direct_io={})",
                      old_toks.len(), toks.len(), scr.plan.reused_tokens, scr.reloc.zero_copy_pages.len(),
                      scr.reloc.row_copied_tokens, scr.prefilled_tokens, st.direct_io);
            (Session::resume_paged(&eng, &tk, 0, toks.len()), scr.first_token)
        }
    } else {
        let mut sess = Session::new(&eng, &tk);
        if !vision_overrides.is_empty() {
            eng.set_embd_overrides(0, &vision_overrides);
        }
        eng.prepare(toks.len(), toks.len());       // working memory for this prompt, mapped before the prefill starts
        let first = sess.prefill(&toks);
        (sess, first)
    };
    if !o.kv_cache_save.is_empty() {
        let st = eng.save_disk_cache(
            0,
            std::path::Path::new(&o.kv_cache_save),
            &toks,
            inkling::kvcache_disk::SaveOpts { save_cs: true, save_swa: o.kv_cache_exact, next_token: first, ..Default::default() },
        ).expect("save disk KV cache");
        eprintln!("[inkling] saved disk KV cache to {}: {} tok, {} full pages, {} swa pages ({:.1} MiB, direct_io={})",
                  o.kv_cache_save, st.n_tokens, st.n_full_pages, st.n_swa_pages, st.file_bytes as f64 / 1048576.0, st.direct_io);
    }
    let mut out = std::io::stdout();
    let mut r = Renderer::new(!o.hide_thinking, o.raw);
    let spec_cfg = inkling::specdec::SpecCfg::lookup(o.spec_draft).with_loop(o.spec_loop, o.spec_loop_n);
    if spec_cfg.enabled() || eng.dspark_enabled() {
        sess.generate_spec(first, o.n, &mut sampler, spec_cfg, |t| { if !o.quiet { r.push(&tk, t, &mut out); } true });
    } else {
        sess.generate(first, o.n, &mut sampler, |t| { if !o.quiet { r.push(&tk, t, &mut out); } true });
    }
    r.end(&mut out);
    let s = sess.stats;
    let p_tps = if s.prompt_time.as_secs_f64() > 0.0 { s.prompt_tokens as f64 / s.prompt_time.as_secs_f64() } else { 0.0 };
    let sp_note = if spec_cfg.enabled() || eng.dspark_enabled() {
        let ss = sess.spec_stats;
        let tau = if ss.verify_rounds > 0 { ss.verify_emitted as f64 / ss.verify_rounds as f64 } else { 0.0 };
        format!(" | spec rounds={} acc={}/{} ({:.1}%, tau={:.2}) fallback={}", ss.verify_rounds, ss.draft_accepted, ss.draft_proposed, ss.accept_rate() * 100.0, tau, ss.fallback_steps)
    } else { String::new() };
    eprintln!("\n[inkling] prompt {} tok @ {:.1} tok/s | generated {} tok @ {:.2} tok/s{}{} | {} at {} tokens",
              s.prompt_tokens, p_tps, s.gen_tokens, s.gen_tokens as f64 / s.gen_time.as_secs_f64(),
              if sampler.greedy() { " (greedy)" } else { "" }, sp_note, kv_note(&eng, sess.n_past), sess.n_past);
}

fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            if chars.next() == Some('[') {
                for c2 in chars.by_ref() {
                    if c2 == 'm' { break; }
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// 1-load parity gate: loads the checkpoint ONCE (`ctx=1024`, `--loop-cd 0`, `--effort none`, greedy)
/// and runs both prompts across default and/or strict parity modes (`INK_GATE_MODE=both|default|strict`,
/// `INK_GATE_EXP1`, `INK_GATE_EXP2`, or `INK_GATE_PRINT=1` to print actual strings).
fn run_gate(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx.min(1024));
    eng.loop_cd.set(0.0);
    let tk = Tokenizer::load(&eng.g);
    let mode_cfg = std::env::var("INK_GATE_MODE").unwrap_or_else(|_| "both".into());
    let modes: Vec<(&str, bool)> = match mode_cfg.as_str() {
        "default" => vec![("default", false)],
        "strict" => vec![("strict", true)],
        _ => vec![("default", false), ("strict", true)],
    };
    let print_only = std::env::var("INK_GATE_PRINT").is_ok();
    let exp1 = std::env::var("INK_GATE_EXP1").unwrap_or_default();
    let exp2 = std::env::var("INK_GATE_EXP2").unwrap_or_default();
    let kv8 = eng.kv8;
    let paged = std::env::var("INK_PAGED_KV").is_ok();
    let prompts: [(&str, usize, &str); 2] = [
        ("Say hello in French.", 24, &exp1),
        ("The capital of France is", 16, &exp2),
    ];
    let mut fail = false;
    for (mname, is_strict) in modes {
        inkling::engine::set_strict_parity(is_strict);
        for (idx, &(prompt, n_tok, exp)) in prompts.iter().enumerate() {
            eng.reset();
            let text = format!(
                "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>{prompt}<|end_message|>"
            );
            let toks = tk.encode(&text, true);
            let mut sess = Session::new(&eng, &tk);
            eng.prepare(toks.len(), toks.len());
            let first = sess.prefill(&toks);
            let mut sampler = Sampler::new(0.0, 0, 1.0, eng.softcap, 0);
            let mut buf: Vec<u8> = Vec::new();
            let mut r = Renderer::new(true, false);
            sess.generate(first, n_tok, &mut sampler, |t| { r.push(&tk, t, &mut buf); true });
            r.end(&mut buf);
            let got = strip_ansi(&String::from_utf8_lossy(&buf));
            let tag = format!(
                "{}{}{}-p{}",
                mname,
                if kv8 { "-kv8" } else { "" },
                if paged { "-paged" } else { "" },
                idx + 1
            );
            if print_only || exp.is_empty() {
                println!("[gate] {tag:<28} GOT: {got:?}");
            } else if got == exp {
                println!("[gate] {tag:<28} MATCH");
            } else {
                eprintln!("[gate] {tag:<28} FAIL\n  want: {exp:?}\n  got : {got:?}");
                fail = true;
            }
        }
    }
    if fail {
        std::process::exit(1);
    }
}

fn chat(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    set_loop_cd(&eng, o);
    let tk = Tokenizer::load(&eng.g);
    let mut sess = Session::new(&eng, &tk);
    let mut sampler = Sampler::new(o.temp, o.top_k, o.top_p, eng.softcap, o.seed);
    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    eprintln!("[inkling] chat ready (effort {}, {}). empty line or Ctrl-D to quit, /reset to clear the context.",
              o.effort, if sampler.greedy() { "greedy".to_string() } else { format!("temp {}", o.temp) });
    let mut turn = 0;
    loop {
        print!("\n\x1b[1m> \x1b[0m"); out.flush().ok();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 { break; }
        let line = line.trim_end_matches(['\n', '\r']).to_string();
        if line.trim().is_empty() { break; }
        if line.trim() == "/reset" { sess = Session::new(&eng, &tk); turn = 0; eprintln!("[context cleared]"); continue; }
        let text = if turn == 0 { first_turn(o, &line) } else { format!("<|message_user|><|content_text|>{line}<|end_message|>") };
        turn += 1;
        let before = sess.stats;
        let toks = tk.encode(&text, true);
        if sess.ctx_left() < toks.len() + 64 { eprintln!("[context full: /reset]"); continue; }
        let first = sess.prefill(&toks);
        let mut r = Renderer::new(!o.hide_thinking, o.raw);
        let max = o.n.min(sess.ctx_left().saturating_sub(4));
        sess.generate(first, max, &mut sampler, |t| { r.push(&tk, t, &mut out); true });
        r.end(&mut out);
        let s = sess.stats;
        let (pt, gt) = (s.prompt_tokens - before.prompt_tokens, s.gen_tokens - before.gen_tokens);
        eprintln!("\n\x1b[2m[{pt} prompt tok @ {:.0} tok/s · {gt} tok @ {:.1} tok/s · context {}/{} · {}]\x1b[0m",
                  pt as f64 / (s.prompt_time - before.prompt_time).as_secs_f64(), gt as f64 / (s.gen_time - before.gen_time).as_secs_f64(),
                  sess.n_past, eng.max_ctx, kv_note(&eng, sess.n_past));
    }
}

fn bench(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    set_loop_cd(&eng, o);
    if let Ok(v) = std::env::var("INK_SKIP") { eng.skip.set(v.parse().unwrap()); }
    let tk = Tokenizer::load(&eng.g);
    let n = if o.n_set { o.n } else { 128 };
    let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt) };
    let toks = tk.encode(&text, true);
    let mut sampler = Sampler::new(0.0, 1, 1.0, eng.softcap, 0);
    // warm-up pass (pipelines, page mappings)
    { let mut s = Session::new(&eng, &tk); let f = s.prefill(&toks[..toks.len().min(64)]); s.generate(f, 8, &mut sampler, |_| true); }
    let mut sess = Session::new(&eng, &tk);
    eng.prepare(toks.len(), toks.len());       // as `run` does: working memory allocated and mapped before the clock starts
    let first = sess.prefill(&toks);
    let spec_cfg = inkling::specdec::SpecCfg::lookup(o.spec_draft).with_loop(o.spec_loop, o.spec_loop_n);
    if spec_cfg.enabled() || eng.dspark_enabled() {
        sess.generate_spec(first, n, &mut sampler, spec_cfg, |_| true);
    } else {
        sess.generate(first, n, &mut sampler, |_| true);
    }
    let s = sess.stats;
    println!("prompt {:5} tok: {:8.1} ms  {:7.1} tok/s | decode {:4} tok: {:8.1} ms  {:6.2} tok/s",
             s.prompt_tokens, s.prompt_time.as_secs_f64() * 1e3, s.prompt_tokens as f64 / s.prompt_time.as_secs_f64(),
             s.gen_tokens, s.gen_time.as_secs_f64() * 1e3, s.gen_tokens as f64 / s.gen_time.as_secs_f64());
    if spec_cfg.enabled() || eng.dspark_enabled() {
        let ss = sess.spec_stats;
        println!("spec (dspark={}, loop={:?}, lookup_D={}): rounds={} emitted={} acc={}/{} ({:.1}%, {:.2} tok/verify) fallback={}",
                 eng.dspark_enabled(), spec_cfg.loop_mode, spec_cfg.max_draft, ss.verify_rounds, ss.verify_emitted, ss.draft_accepted, ss.draft_proposed,
                 ss.accept_rate() * 100.0, ss.mean_emitted_per_verify(), ss.fallback_steps);
    }
    println!("memory besides the weights: {} at {} tokens | prefill scratch {:.0} MiB while prefilling, {:.1} MiB while generating",
             kv_note(&eng, sess.n_past), sess.n_past, s.peak_scratch as f64 / 1048576.0, eng.mem().1 as f64 / 1048576.0);
    if eng.tier_on() {
        let (rb, rt) = eng.tier_io();
        println!("K/V file: {:.0} MiB read per token, {:.1} GiB/s, {:.1} ms of each token's {:.1} ms", rb as f64 / 1048576.0 / s.gen_tokens as f64,
                 rb as f64 / 1073741824.0 / rt.as_secs_f64(), rt.as_secs_f64() * 1e3 / s.gen_tokens as f64, s.gen_time.as_secs_f64() * 1e3 / s.gen_tokens as f64);
    }
}

/// the K/V cache as it is held right now (with --kv-disk: the part in memory and the part that is only in the file)
fn kv_note(eng: &Engine, n: usize) -> String {
    let mib = |b: usize| b as f64 / 1048576.0;
    let tag = if eng.kv4 { " [kv4-full+kv8-swa]" } else if eng.kv8 { " [kv8]" } else { "" };
    if eng.tier_on() {
        let sp = if eng.sparse_on() {
            let (rp, sp) = eng.sparse_disk_stats();
            let pct = 100.0 * sp as f64 / (rp + sp).max(1) as f64;
            format!(", sparse disk {rp} read / {sp} skipped ({pct:.0}%)")
        } else { String::new() };
        format!("K/V cache{tag} {:.0} MiB in memory + {:.0} MiB on disk (all in memory: {:.0} MiB{sp})", mib(eng.mem().0), mib(eng.kv_disk_bytes(n)), mib(eng.kv_exact_bytes(n)))
    } else {
        format!("K/V cache{tag} {:.0} MiB", mib(eng.mem().0))
    }
}


/// KLD between the prefill GEMM paths. Two runs of the same tokens, the second against the first's dump:
///
///   INK_PF_LEGACY=1 inkling kld -f ~/AI/wikitext-2-raw/wiki.test.raw -n 98304 --ref /tmp/kld/a
///   inkling kld -f ~/AI/wikitext-2-raw/wiki.test.raw -n 98304 --ref /tmp/kld/a
///
/// Each run prefills the text in chunks and keeps the softcapped logits of the last position of every
/// chunk (that is the position the engine has a distribution for), so the KLD is exact over all n_vocab
/// entries at `tokens / chunk` positions. Documents are cut at the context length and the K/V cache is
/// reset between them, so the comparison never spans a document boundary. The file is a plain f32 stream:
/// n_vocab values per compared position, in order.
fn kld(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.loop_cd.set(0.0);        // prefill GEMM KLD compares prefill paths without decode contrast tail
    let tk = Tokenizer::load(&eng.g);
    let text = if o.prompt.len() > 1 && std::path::Path::new(&o.prompt).is_file() {
        std::fs::read_to_string(&o.prompt).unwrap()
    } else { o.prompt.clone() };
    let want: usize = if o.n_set { o.n } else { 98304 };
    let mut docs: Vec<Vec<u32>> = Vec::new();
    let mut total = 0usize;
    for line in text.lines() {
        if total >= want { break; }
        let l = line.trim();
        if l.len() < 64 { continue; }
        let mut t = tk.encode(l, false);
        if t.len() < 33 { continue; }
        let cap = (o.ctx - 8).min(4096);
        if t.len() > cap { t.truncate(cap); }
        total += t.len();
        docs.push(t);
    }
    let nv = eng.n_vocab;
    let chunk = eng.chunk;
    let writing = !o.reference.is_empty() && !std::path::Path::new(&format!("{}.kld", o.reference)).exists();
    let comparing = !writing;
    let mut refrd: Option<std::io::BufReader<std::fs::File>> = None;
    let mut refw: Option<std::io::BufWriter<std::fs::File>> = None;
    if writing {
        refw = Some(std::io::BufWriter::new(std::fs::File::create(format!("{}.kld", o.reference)).unwrap()));
        eprintln!("[kld] writing {} positions x {} logits to {}.kld", total / chunk, nv, o.reference);
    } else {
        eprintln!("[kld] comparing against {}.kld", o.reference);
        refrd = Some(std::io::BufReader::new(std::fs::File::open(format!("{}.kld", o.reference)).unwrap()));
    }
    eng.reserve(o.ctx, false);
    eng.ensure_batch(eng.chunk);
    let mut npos = 0usize;
    let mut agree = 0usize;
    let (mut kld_ab, mut kld_ba, mut worst, mut worst_at) = (0f64, 0f64, 0f64, 0usize);
    let mut ra = vec![0f32; nv];
    let mut lg = vec![0f32; nv];
    for doc in docs.iter() {
        eng.reset();
        eng.set_tokens(0, doc);
        let mut p0 = 0usize;
        while p0 < doc.len() {
            let t = chunk.min(doc.len() - p0);
            let cb = eng.gpu.cmd();
            let last = p0 + t == doc.len();
            eng.encode_prefill(&cb, p0, t, true, false);
            cb.commit();
            cb.waitUntilCompleted();
            p0 += t;
            if !last && t < chunk { continue; }
            for (i, &x) in eng.logits().iter().enumerate() { lg[i] = softcap(x, eng.softcap); }
            let lse = |v: &[f32]| { let m = v.iter().cloned().fold(f32::MIN, f32::max); m + v.iter().map(|x| (x - m).exp()).sum::<f32>().ln() };
            if writing {
                use std::io::Write;
                let mut b = Vec::with_capacity(nv * 4);
                for &x in lg.iter() { b.extend_from_slice(&x.to_le_bytes()); }
                refw.as_mut().unwrap().write_all(&b).unwrap();
                npos += 1;
            } else {
                use std::io::Read;
                let mut b = vec![0u8; nv * 4];
                if refrd.as_mut().unwrap().read_exact(&mut b).is_err() { eprintln!("[kld] reference ended at position {npos}"); break; }
                for i in 0..nv { ra[i] = f32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap()); }
                let (la, lb) = (lse(&ra), lse(&lg));
                let mut ab = 0f64;
                let mut ba = 0f64;
                for i in 0..nv {
                    let (pa, pb) = (ra[i], lg[i]);
                    let xa = (pa - la).exp();
                    let xb = (pb - lb).exp();
                    if xa > 0.0 { ab += (xa as f64) * ((pa - la) - (pb - lb)) as f64; }
                    if xb > 0.0 { ba += (xb as f64) * ((pb - lb) - (pa - la)) as f64; }
                }
                let am = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
                if am(&ra) == am(&lg) { agree += 1; }
                kld_ab += ab; kld_ba += ba;
                if ab > worst { worst = ab; worst_at = npos; }
                npos += 1;
            }
        }
    }
    if writing {
        use std::io::Write;
        refw.as_mut().unwrap().flush().unwrap();
        println!("kld dump: {npos} positions written");
        return;
    }
    println!("kld over {npos} positions x {nv} vocab entries (chunk {chunk}):");
    println!("  KLD(ref || ours) = {:.6}", kld_ab / npos.max(1) as f64);
    println!("  KLD(ours || ref) = {:.6}", kld_ba / npos.max(1) as f64);
    println!("  worst position {worst_at}: KLD {worst:.6}; argmax agreement {agree}/{npos}");
}

fn check(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    // this tool walks positions one decode step at a time and prints a bit hash over every logit of every
    // one of them, which is what makes `--loop-cd 1 --loop-cd-pass 2` an exact self-check (see docs/loop-cd.md)
    set_loop_cd(&eng, o);
    eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
    let toks: Vec<u32> = std::fs::read_to_string(format!("{}.tokens", o.reference)).unwrap().lines().map(|l| l.trim().parse().unwrap()).collect();
    let raw = std::fs::read(format!("{}.logits", o.reference)).unwrap();
    let nv = eng.n_vocab;
    let reflog: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    // the dump may hold only the last positions (trimmed references): align it to the end of the token list
    assert!(reflog.len() % nv == 0 && reflog.len() <= toks.len() * nv);
    let first_ref = toks.len() - reflog.len() / nv;
    eng.reset();
    eng.set_tokens(0, &toks);
    let mut agree = 0;
    let mut worst = 0f32;
    let kv_disk = engine::KV_DISK.load(std::sync::atomic::Ordering::Relaxed);
    let mut bits_hash = 0xcbf29ce484222325u64;       // over the raw bits of every logit of every checked step
    for pos in 0..toks.len() {
        let cb = eng.gpu.cmd();
        if kv_disk {
            eng.gen_reserve(pos);
            eng.step(pos, true, false).waitUntilCompleted();
        } else { eng.encode_step(&cb, pos, true, false); }
        cb.commit();
        cb.waitUntilCompleted();
        let lg: Vec<f32> = eng.logits().iter().map(|&x| softcap(x, eng.softcap)).collect();
        for x in eng.logits() { bits_hash = (bits_hash ^ x.to_bits() as u64).wrapping_mul(0x100000001b3); }
        if pos < first_ref { continue; }
        let r = &reflog[(pos - first_ref) * nv..(pos - first_ref + 1) * nv];
        let am = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
        let (a1, a2) = (am(&lg), am(r));
        let maxdiff = lg.iter().zip(r).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        // KL(ref || ours)
        let lse = |v: &[f32]| { let m = v.iter().cloned().fold(f32::MIN, f32::max); m + v.iter().map(|x| (x - m).exp()).sum::<f32>().ln() };
        let (l1, l2) = (lse(&lg), lse(r));
        let kl: f32 = r.iter().zip(&lg).map(|(b, a)| { let pb = (b - l2).exp(); pb * ((b - l2) - (a - l1)) }).sum();
        if a1 == a2 { agree += 1; }
        worst = worst.max(kl);
        println!("pos {pos:3} tok {:6} argmax ours {a1:6} ref {a2:6} {} maxdiff {maxdiff:.4} KL {kl:.6}", toks[pos], if a1 == a2 { "OK " } else { "XX " });
    }
    println!("argmax agreement {agree}/{} worst KL {worst:.6}", toks.len() - first_ref);
    eprintln!("logit bits hash {bits_hash:016x}");
    if eng.tier_on() {
        let (n, (rb, rt)) = (toks.len(), eng.tier_io());
        eprintln!("disk tier: {:.1} MiB in memory, {:.1} MiB on disk only (all in memory: {:.1} MiB); read {:.0} MiB in {:.0} ms",
                  eng.mem().0 as f64 / 1048576.0, eng.kv_disk_bytes(n) as f64 / 1048576.0, eng.kv_exact_bytes(n) as f64 / 1048576.0, rb as f64 / 1048576.0, rt.as_secs_f64() * 1e3);
    }
}

fn stats(name: &str, v: &[f32]) {
    let n = v.len();
    let s: f64 = v.iter().map(|&x| x as f64).sum();
    println!("{name:>12} [{:9.4} {:9.4} {:9.4} ... {:9.4} {:9.4} {:9.4}] sum = {s:.6}", v[0], v[1], v[2], v[n - 3], v[n - 2], v[n - 1]);
}

fn debug(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.loop_cd.set(0.0);
    eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
    let tk = Tokenizer::load(&eng.g);
    let toks = tk.encode(&o.prompt, true);
    eng.reset();
    eng.set_tokens(0, &toks);
    for pos in 0..toks.len() {
        eng.stop.set(if pos + 1 == toks.len() { o.stop } else { usize::MAX });
        let cb = eng.gpu.cmd();
        eng.encode_step(&cb, pos, o.stop == usize::MAX, false);
        cb.commit();
        cb.waitUntilCompleted();
    }
    let ar = eng.ar;
    stats("x0", &eng.arena(0, engine::E));
    stats("inp0", &eng.arena(ar.inp[0], engine::E));
    stats("q", &eng.arena(ar.q, 3072));
    stats("k", &eng.arena(ar.k, 1024));
    stats("v", &eng.arena(ar.v, 1024));
    stats("rel", &eng.arena(ar.rel, 384));
    stats("sink", &eng.arena(ar.sink, 24));
    stats("attn_g", &eng.arena(ar.attn_g, 3072));
    stats("ffn_inp", &eng.arena(engine::Arena::vec(eng.last_mid.get()), engine::E));
    stats("fin", &eng.arena(ar.fin, engine::E));
    stats("rlog", &eng.arena(ar.rlog, 128));
    stats("sel", &eng.arena(ar.sel, 16));
    stats("act", &eng.arena(ar.act, 8 * 1152));
    stats("l_out", &eng.arena(engine::Arena::vec(eng.last_out.get()), engine::E));
}

fn prof_pf(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    set_loop_cd(&eng, o);
    eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
    eng.reset();
    eng.set_tokens(0, &(0..8192).map(|i| 1000 + (i * 7) % 5000).collect::<Vec<u32>>());
    if o.prompt.len() > 500 {
        let tk = Tokenizer::load(&eng.g);
        let pt = tk.encode(&first_turn(o, &o.prompt), true);
        println!("using prompt ({} tokens)", pt.len());
        eng.set_tokens(0, &pt);
    }
    eng.tail.set(false);      // profile full layers (the MoE classes re-use the routing of the last layer)
    let t = eng.chunk;
    let p0 = o.n.min(o.ctx - t);
    // fill the cache up to p0 so attention sees a realistic context
    let mut q = 0;
    while q < p0 { let n = (p0 - q).min(t); let cb = eng.gpu.cmd(); eng.encode_prefill(&cb, q, n, false, false); cb.commit(); cb.waitUntilCompleted(); q += n; }
    let once = |skip: u32| -> f64 {
        eng.skip.set(skip);
        let cb = eng.gpu.cmd();
        eng.encode_prefill(&cb, p0, t, true, true);
        cb.commit(); cb.waitUntilCompleted();
        (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3
    };
    once(0); once(0);
    let med = |mut v: Vec<f64>| { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] };
    let base = med((0..5).map(|_| once(0)).collect());
    println!("prefill chunk of {t} tokens at p0={p0}: {base:.1} ms ({:.0} tok/s)", t as f64 / base * 1e3);
    { let tl = eng.moe_tiles(); let s: u32 = tl.iter().flatten().sum();
      println!("  last-layer MoE tiles: {} of 8 simdgroups, {} of 4; assignments {s}, 16-token slots used {}", tl[0].len(), tl[1].len(),
               tl.iter().flatten().map(|&c| c.div_ceil(16)).sum::<u32>() * 16); }
    // isolation: run only one class (buffers keep realistic contents, incl. MoE routing, from the full pass)
    let mut tot = 0.0;
    for (c, name) in engine::CLS_NAMES.iter().enumerate() {
        once(0);
        let d = med((0..3).map(|_| once(!(1u32 << c) & !(1 << 21))).collect());
        let empty = med((0..3).map(|_| once(u32::MAX)).collect());
        let d = d - empty;
        tot += d;
        if d > 0.3 { println!("  {name:>11}: {d:8.2} ms ({:5.1}%)", d / base * 100.0); }
    }
    println!("  sum of isolated classes: {tot:.1} ms");
}

/// dev: greedy-generate and log tokens + per-layer expert routing of every step (for speculation analysis)
fn routes(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.loop_cd.set(0.0);        // routes() reads the 48 real layer executions from sel_log
    eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
    let tk = Tokenizer::load(&eng.g);
    let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt) };
    let prompt = tk.encode(&text, true);
    let mut sess = Session::new(&eng, &tk);
    let mut tok = sess.prefill(&prompt);
    let mut out = String::new();
    for t in &prompt { out += &format!("P {t}\n"); }
    for _ in 0..o.n {
        let pos = sess.n_past;
        eng.set_tokens(pos, &[tok]);
        let cb = eng.gpu.cmd();
        eng.encode_step(&cb, pos, true, true);
        cb.commit(); cb.waitUntilCompleted();
        sess.n_past += 1;
        let r = eng.routes();
        out += &format!("G {tok} {}\n", r.iter().map(|x| x.iter().map(|e| e.to_string()).collect::<Vec<_>>().join(",")).collect::<Vec<_>>().join(";"));
        tok = eng.token_at(pos + 1);
        if tok == tk.eos { break; }
    }
    std::fs::write(&o.reference, out).unwrap();
}

/// dev: cost of a batched pass of T tokens vs one decode step
fn vcost(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    set_loop_cd(&eng, o);
    eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
    eng.reset();
    eng.set_tokens(0, &(0..4096).map(|i| 1000 + (i * 7) % 5000).collect::<Vec<u32>>());
    let pos = 300usize;
    let time = |f: &dyn Fn(&metal::CmdBuf)| -> f64 {
        let mut ts = Vec::new();
        for _ in 0..12 { let cb = eng.gpu.cmd(); f(&cb); cb.commit(); cb.waitUntilCompleted(); ts.push(cb.GPUEndTime() - cb.GPUStartTime()); }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap()); ts[6] * 1e3
    };
    let step = time(&|cb| eng.encode_step(cb, pos, true, true));
    println!("decode step: {step:.2} ms");
    for t in [1usize, 2, 4, 8, 16] {
        let pf = time(&|cb| eng.encode_prefill(cb, pos, t, true, true));
        println!("batched pass T={t:2}: {pf:6.2} ms = {:4.2} steps", pf / step);
    }
}

/// dev: speculative decoding probe — measures (1) verify_batch latency at T=2,4,6,8 vs single step,
/// (2) early-pass (pass 0 & pass 1 vs pass 2) argmax agreement on prose & code, and (3) interleaved
/// 3-pair A/B speed of `--spec-lookup` vs plain greedy decode.
fn specprobe(o: &Opts) {
    std::env::set_var("INK_PAGED_KV", "1");
    let eng = Engine::load(&o.model, o.ctx.max(2048));
    set_loop_cd(&eng, o);
    let tk = Tokenizer::load(&eng.g);

    // 1. Batched-decode verify cost T=1,2,4,6,8 vs single-token decode step
    let prompt_toks: Vec<u32> = (0..300).map(|i| 1000 + (i * 7) % 5000).collect();
    let mut sess = Session::new(&eng, &tk);
    let _ = sess.prefill(&prompt_toks);
    let pos0 = sess.n_past;
    let draft_toks: Vec<u32> = (0..8).map(|i| 2000 + i * 13).collect();

    // Warmup & single-step median (10 runs)
    let mut step_ms = Vec::new();
    for _ in 0..11 {
        eng.cs_snapshot_all(0);
        eng.set_tokens(pos0, &[draft_toks[0]]);
        let t0 = std::time::Instant::now();
        eng.step(pos0, true, true).waitUntilCompleted();
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        eng.cs_restore_all(0);
        {
            let mut pg = eng.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            p.seqs[0].n_pos = pos0;
            p.seqs[0].last_page = [(pos0 - 1) as i64 / 32; 2];
        }
        step_ms.push(dt);
    }
    step_ms.remove(0);
    step_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let base_step = step_ms[step_ms.len() / 2];
    println!("=== 1. verify_batch latency (loop_cd={:.2}) ===", eng.loop_cd.get());
    println!("  single step       : {base_step:6.2} ms (1.00x)");
    for &t in &[2usize, 3, 4, 5, 6, 7, 8] {
        let mut ts = Vec::new();
        for _ in 0..11 {
            let t0 = std::time::Instant::now();
            let _ = eng.verify_batch_on(0, pos0, &draft_toks[..t]);
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            eng.commit_verify_on(0, pos0, 1, t);
            eng.cs_restore_all(0);
            {
                let mut pg = eng.paged.borrow_mut();
                let p = pg.as_mut().unwrap();
                p.seqs[0].n_pos = pos0;
                p.seqs[0].last_page = [(pos0 - 1) as i64 / 32; 2];
            }
            ts.push(dt);
        }
        ts.remove(0);
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = ts[ts.len() / 2];
        println!("  verify_batch T={t:2} : {med:6.2} ms = {:4.2} steps ({:5.2} ms/tok at full accept)", med / base_step, med / t as f64);
    }

    // 2. Early-pass agreement probe (pass 0 = 1 loop, pass 1 = 2 loops vs pass 2 = 3 loops)
    println!("\n=== 2. Early-pass argmax agreement (pass 0 / pass 1 vs pass 2 target) ===");
    let domains: &[(&str, &str)] = &[
        ("prose", "The history of deep-sea exploration began in the nineteenth century when naturalists lowered dredges into the abyssal plains, discovering ecosystems sustained by hydrothermal vents rather than sunlight."),
        ("code", "pub fn partition_disk_pages(sel: &[u32], res_page: usize) -> (Vec<u32>, Vec<u32>) {\n    let res = res_page as u32;\n    let split = sel.partition_point(|&p| p < res);\n    (sel[..split].to_vec(), sel[split..].to_vec())\n}\n// Explain and extend this Rust function:"),
    ];
    let n_probe = 64usize;
    let saved_cd = eng.loop_cd.get();
    for &(name, prompt) in domains {
        let toks = tk.encode(prompt, true);
        let mut sess = Session::new(&eng, &tk);
        let mut tok = sess.prefill(&toks);
        let (mut ag0_p2, mut ag1_p2, mut ag02_p2, mut ag2n_p2, mut ag2m_p2) = (0usize, 0usize, 0usize, 0usize, 0usize);
        let (mut ag0_cd, mut ag02_cd, mut ag2n_cd, mut ag2m_cd) = (0usize, 0usize, 0usize, 0usize);
        for _ in 0..n_probe {
            let pos = sess.n_past;
            eng.set_tokens(pos, &[tok]);
            eng.cs_snapshot_all(0);
            let saved_n = { eng.paged.borrow().as_ref().unwrap().seqs[0].n_pos };
            let saved_lp = { eng.paged.borrow().as_ref().unwrap().seqs[0].last_page };
            let restore = || {
                eng.cs_restore_all(0);
                let mut pg = eng.paged.borrow_mut();
                let p = pg.as_mut().unwrap();
                let new_lp = p.seqs[0].last_page;
                if new_lp[0] > saved_lp[0] {
                    if let Some(pid) = p.seqs[0].swa.unset(new_lp[0] as usize) {
                        p.swa.pages.release(pid);
                    }
                }
                if new_lp[1] > saved_lp[1] {
                    if let Some(pid) = p.seqs[0].full.unset(new_lp[1] as usize) {
                        p.full.pages.release(pid);
                    }
                }
                p.seqs[0].n_pos = saved_n;
                p.seqs[0].last_page = saved_lp;
            };
            // alpha = -1.0 -> (1 + a)*z_last - a*z_early = z_early!
            eng.loop_cd.set(-1.0); eng.loop_cd_pass.set(0);
            eng.step(pos, true, true).waitUntilCompleted();
            let t_p0 = eng.token_at(pos + 1);
            restore();

            eng.loop_cd.set(-1.0); eng.loop_cd_pass.set(1);
            eng.step(pos, true, true).waitUntilCompleted();
            let t_p1 = eng.token_at(pos + 1);
            restore();

            // Loop 0 -> Loop 2 (skip Loop 1, no loopcd, using Pass 2's KV slots)
            let t_p02 = eng.step_loop0_to_loop2_on(0, pos);
            restore();

            // 1-pass l2t (Prelude -> Pass 2 KV slots -> Tail, 24L): msg=None vs msg=Some(prelude)
            let t_2n = eng.step_l2t_on(0, pos, false);
            restore();
            let t_2m = eng.step_l2t_on(0, pos, true);
            restore();

            eng.loop_cd.set(0.0);
            eng.step(pos, true, true).waitUntilCompleted();
            let t_p2 = eng.token_at(pos + 1);
            restore();

            eng.loop_cd.set(saved_cd); eng.loop_cd_pass.set(0);
            eng.step(pos, true, true).waitUntilCompleted();
            let t_cd = eng.token_at(pos + 1);

            if t_p0 == t_p2 { ag0_p2 += 1; }
            if t_p1 == t_p2 { ag1_p2 += 1; }
            if t_p02 == t_p2 { ag02_p2 += 1; }
            if t_2n == t_p2 { ag2n_p2 += 1; }
            if t_2m == t_p2 { ag2m_p2 += 1; }
            if t_p0 == t_cd { ag0_cd += 1; }
            if t_p02 == t_cd { ag02_cd += 1; }
            if t_2n == t_cd { ag2n_cd += 1; }
            if t_2m == t_cd { ag2m_cd += 1; }
            sess.n_past += 1;
            tok = t_cd;
            if tok == tk.eos { break; }
        }
        let m = sess.n_past - toks.len();
        println!("  {name:>5} ({m} tok): p0 {:4.1}%, p1 {:4.1}%, L0->L2 {:4.1}%, l2t(no-msg) {:4.1}%, l2t(msg) {:4.1}% | vs cd({saved_cd:.2}): p0 {:4.1}%, L0->L2 {:4.1}%, l2t(no-msg) {:4.1}%, l2t(msg) {:4.1}%",
                 100.0 * ag0_p2 as f64 / m.max(1) as f64,
                 100.0 * ag1_p2 as f64 / m.max(1) as f64,
                 100.0 * ag02_p2 as f64 / m.max(1) as f64,
                 100.0 * ag2n_p2 as f64 / m.max(1) as f64,
                 100.0 * ag2m_p2 as f64 / m.max(1) as f64,
                 100.0 * ag0_cd as f64 / m.max(1) as f64,
                 100.0 * ag02_cd as f64 / m.max(1) as f64,
                 100.0 * ag2n_cd as f64 / m.max(1) as f64,
                 100.0 * ag2m_cd as f64 / m.max(1) as f64);
    }
    eng.loop_cd.set(saved_cd);

    // 3. Interleaved 3-pair A/B of --spec-lookup (D=3) vs plain greedy decode on code-echo prompt
    println!("\n=== 3. Interleaved 3-pair A/B: --spec-lookup (D=3) vs plain greedy ===");
    let edit_prompt = concat!(
        "Repeat the following Rust struct and impl verbatim, changing only `foo` to `bar`:\n```rust\n",
        "pub struct FooConfig {\n    pub max_pages: usize,\n    pub sink_pages: usize,\n    pub recent_pages: usize,\n    pub top_k: usize,\n}\n",
        "impl FooConfig {\n    pub fn candidate_range(&self, total_pages: usize) -> Option<(usize, usize)> {\n",
        "        let keep_fixed = self.sink_pages + self.recent_pages;\n        if total_pages <= keep_fixed + self.top_k { return None; }\n",
        "        Some((self.sink_pages, total_pages - self.recent_pages))\n    }\n}\n```\n```rust\n"
    );
    let toks = tk.encode(edit_prompt, true);
    let n_gen = 96usize;
    let mut base_tps = Vec::new();
    let mut spec_tps = Vec::new();
    let mut last_ss = inkling::specdec::SpecStats::default();
    for pair in 0..3 {
        let mut s_a = Session::new(&eng, &tk);
        let f_a = s_a.prefill(&toks);
        let mut smp = Sampler::new(0.0, 1, 1.0, eng.softcap, 0);
        let mut tok_a = Vec::new();
        s_a.generate(f_a, n_gen, &mut smp, |t| { tok_a.push(t); true });
        let tps_a = s_a.stats.gen_tokens as f64 / s_a.stats.gen_time.as_secs_f64();

        let mut s_b = Session::new(&eng, &tk);
        let f_b = s_b.prefill(&toks);
        let mut smp_b = Sampler::new(0.0, 1, 1.0, eng.softcap, 0);
        let mut tok_b = Vec::new();
        s_b.generate_spec(f_b, n_gen, &mut smp_b, inkling::specdec::SpecCfg::lookup(3), |t| { tok_b.push(t); true });
        let tps_b = s_b.stats.gen_tokens as f64 / s_b.stats.gen_time.as_secs_f64();

        let exact = tok_a == tok_b;
        println!("  pair {}: plain={tps_a:6.2} tok/s | spec={tps_b:6.2} tok/s ({:.2}x) | exact={exact} | acc={}/{} ({:.1}%)",
                 pair + 1, tps_b / tps_a, s_b.spec_stats.draft_accepted, s_b.spec_stats.draft_proposed, s_b.spec_stats.accept_rate() * 100.0);
        base_tps.push(tps_a);
        spec_tps.push(tps_b);
        last_ss = s_b.spec_stats;
    }
    base_tps.sort_by(|a, b| a.partial_cmp(b).unwrap());
    spec_tps.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("  median: plain={:.2} tok/s | spec={:.2} tok/s ({:.2}x) | rounds={} emitted={} fallback={}",
             base_tps[1], spec_tps[1], spec_tps[1] / base_tps[1], last_ss.verify_rounds, last_ss.verify_emitted, last_ss.fallback_steps);
}

/// dev: heterogeneous CPU+GPU prefill/decode asymmetry probe — measures:
/// 1. AVX2 IQ4_XS + IQ4_NL CPU MoE layer throughput (ms/layer, DDR4 GB/s) on the host CPU.
/// 2. Concurrent overlap: RX 6800 GPU running 512-tok prefill chunks AT THE SAME TIME as
///    Zen 2 host cores execute IQ4_XS+IQ4_NL MoE decode layers from host RAM (3-pair interleaved A/B).
fn cpugpu(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx.max(2048));
    set_loop_cd(&eng, o);
    eng.reserve(2048, false);
    eng.ensure_batch(eng.chunk);

    // Grab layer 0's real IQ4_XS gate_up & IQ4_NL down tensors directly from the mmap'd GGUF in host RAM!
    let l0 = &eng.layers[0];
    let gu_ty = inkling::cpu_moe::GuTy::from_gguf(l0.gu.ty).expect("unsupported gu quant");
    let dn_ty = inkling::cpu_moe::DnTy::from_gguf(l0.dn.ty).expect("unsupported dn quant");
    let gu_bytes = eng.g.bytes(eng.g.tensor("blk.0.ffn_gate_up_exps.weight"));
    let dn_bytes = eng.g.bytes(eng.g.tensor("blk.0.ffn_down_exps.weight"));
    let gu_row = l0.gu.row_bytes as usize;
    let dn_row = l0.dn.row_bytes as usize;
    let active_bytes_per_layer = engine::TOPK * (2 * engine::FF * gu_row + engine::E * dn_row);
    let x: Vec<f32> = (0..engine::E).map(|i| ((i as f32 * 0.137).sin()) * 0.5).collect();
    let sel = [3i32, 17, 31, 49, 64, 83, 101, 122];
    let w = [0.22f32, 0.18, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05];

    println!("=== 1. AVX2 HostMoeWorker IQ4_XS/IQ4_NL microbenchmark ({gu_ty:?} + {dn_ty:?}, {:.2} MiB/layer) ===",
             active_bytes_per_layer as f64 / 1048576.0);
    for &nt in &[1usize, 2, 4, 6] {
        let mut worker = inkling::cpu_moe::HostMoeWorker::new(nt).expect("AVX2+FMA+F16C required");
        // Warmup
        let _ = worker.run_layer(&x, sel, w, gu_bytes, gu_row, gu_ty, dn_bytes, dn_row, dn_ty, eng.situ_beta, eng.situ_lbeta);
        let reps = 24usize;
        let t0 = std::time::Instant::now();
        for r in 0..reps {
            let s_rot = [
                (sel[0] + r as i32 * 5) & 127, (sel[1] + r as i32 * 7) & 127,
                (sel[2] + r as i32 * 11) & 127, (sel[3] + r as i32 * 13) & 127,
                (sel[4] + r as i32 * 17) & 127, (sel[5] + r as i32 * 19) & 127,
                (sel[6] + r as i32 * 23) & 127, (sel[7] + r as i32 * 29) & 127,
            ];
            let _ = worker.run_layer(&x, s_rot, w, gu_bytes, gu_row, gu_ty, dn_bytes, dn_row, dn_ty, eng.situ_beta, eng.situ_lbeta);
        }
        let dt = t0.elapsed().as_secs_f64();
        let ms_layer = dt * 1e3 / reps as f64;
        let gbps = (reps * active_bytes_per_layer) as f64 / dt / 1e9;
        let est_48_ms = ms_layer * 48.0;
        println!("  {nt} threads: {ms_layer:6.3} ms/layer ({gbps:5.2} GB/s) -> 48-layer MoE = {est_48_ms:6.1} ms ({:5.2} tok/s ceiling)", 1e3 / est_48_ms);
    }

    // 1b. Batched expert-grouped HostMoeWorker::run_layer_batch (T=4 tokens sharing weights)
    println!("\n=== 1b. Batched Expert-Grouped HostMoeWorker (T=4, 6 threads, IQ4_XS+IQ4_NL) ===");
    {
        let mut worker = inkling::cpu_moe::HostMoeWorker::new(6).unwrap();
        let xs_owned: Vec<Vec<f32>> = (0..4)
            .map(|t| (0..engine::E).map(|i| (((i + t * 31) as f32) * 0.137).sin() * 0.5).collect())
            .collect();
        let xs_refs: Vec<&[f32]> = xs_owned.iter().map(|v| v.as_slice()).collect();
        let ws4 = [w; 4];
        let mut outs = vec![0.0f32; 4 * engine::E];
        for (label, sels) in [
            ("full-reuse (8 uniq)", [[3,17,31,49,64,83,101,122], [3,17,31,49,64,83,101,122], [3,17,31,49,64,83,101,122], [3,17,31,49,64,83,101,122]]),
            ("code-like (12 uniq)", [[3,17,31,49,64,83,101,122], [3,17,31,49,64,83,105,125], [3,17,31,49,64,88,105,110], [3,17,31,49,68,88,105,115]]),
            ("mixed     (18 uniq)", [[3,17,31,49,64,83,101,122], [3,17,31,52,68,85,104,125], [3,20,35,52,70,89,108,126], [17,24,38,70,89,108,126,127]]),
        ] {
            let uniq = worker.run_layer_batch(&xs_refs, &sels, &ws4, gu_bytes, gu_row, gu_ty, dn_bytes, dn_row, dn_ty, eng.situ_beta, eng.situ_lbeta, &mut outs);
            let reps = 8usize;
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                let _ = worker.run_layer_batch(&xs_refs, &sels, &ws4, gu_bytes, gu_row, gu_ty, dn_bytes, dn_row, dn_ty, eng.situ_beta, eng.situ_lbeta, &mut outs);
            }
            let dt = t0.elapsed().as_secs_f64();
            let ms_tok_layer = dt * 1e3 / (reps * 4) as f64;
            let est_48 = ms_tok_layer * 48.0;
            println!("  T=4 {label} (uniq={uniq:2}): {ms_tok_layer:5.3} ms/tok/layer -> 48L = {est_48:5.1} ms ({:5.2} tok/s ceiling)", 1e3 / est_48);
        }
    }

    // 2. Concurrent GPU prefill (512 tok) || CPU MoE decode (48 layer executions = 1 full token's MoE!)
    println!("\n=== 2. Prefill/Decode Asymmetry: GPU 512-tok prefill || CPU 48-layer IQ4 MoE (3-pair interleaved A/B) ===");
    let pf_n = eng.chunk.min(512);
    let pf_toks: Vec<u32> = (0..pf_n).map(|i| (1000 + (i * 11) % 5000) as u32).collect();
    eng.reset();
    eng.set_tokens(0, &pf_toks);
    // Warmup GPU prefill
    { let cb = eng.gpu.cmd(); eng.encode_prefill(&cb, 0, pf_n, true, true); cb.commit(); cb.waitUntilCompleted(); }

    let cpu_threads = 4usize;
    let n_cpu_layers = 48usize; // 1 full 48-slot decode token of MoE work on CPU!
    let mut seq_ms = Vec::new();
    let mut ovl_ms = Vec::new();
    for pair in 0..3 {
        // Sequential A: GPU prefill, then CPU 48-layer MoE
        let mut worker = inkling::cpu_moe::HostMoeWorker::new(cpu_threads).unwrap();
        let t0 = std::time::Instant::now();
        let cb = eng.gpu.cmd();
        eng.encode_prefill(&cb, 0, pf_n, true, true);
        cb.commit();
        cb.waitUntilCompleted();
        let gpu_solo = t0.elapsed().as_secs_f64() * 1e3;
        let tc0 = std::time::Instant::now();
        for r in 0..n_cpu_layers {
            let s_rot = [
                (sel[0] + r as i32 * 5) & 127, (sel[1] + r as i32 * 7) & 127,
                (sel[2] + r as i32 * 11) & 127, (sel[3] + r as i32 * 13) & 127,
                (sel[4] + r as i32 * 17) & 127, (sel[5] + r as i32 * 19) & 127,
                (sel[6] + r as i32 * 23) & 127, (sel[7] + r as i32 * 29) & 127,
            ];
            let _ = worker.run_layer(&x, s_rot, w, gu_bytes, gu_row, gu_ty, dn_bytes, dn_row, dn_ty, eng.situ_beta, eng.situ_lbeta);
        }
        let cpu_solo = tc0.elapsed().as_secs_f64() * 1e3;
        let tot_seq = t0.elapsed().as_secs_f64() * 1e3;

        // Overlapped B: commit GPU prefill AND immediately run CPU 48-layer MoE concurrently before waiting on GPU!
        let to0 = std::time::Instant::now();
        let cb2 = eng.gpu.cmd();
        eng.encode_prefill(&cb2, 0, pf_n, true, true);
        cb2.commit();
        let mut cpu_ovl = 0.0f64;
        std::thread::scope(|sc| {
            let h = sc.spawn(|| {
                let ts = std::time::Instant::now();
                for r in 0..n_cpu_layers {
                    let s_rot = [
                        (sel[0] + r as i32 * 5) & 127, (sel[1] + r as i32 * 7) & 127,
                        (sel[2] + r as i32 * 11) & 127, (sel[3] + r as i32 * 13) & 127,
                        (sel[4] + r as i32 * 17) & 127, (sel[5] + r as i32 * 19) & 127,
                        (sel[6] + r as i32 * 23) & 127, (sel[7] + r as i32 * 29) & 127,
                    ];
                    let _ = worker.run_layer(&x, s_rot, w, gu_bytes, gu_row, gu_ty, dn_bytes, dn_row, dn_ty, eng.situ_beta, eng.situ_lbeta);
                }
                ts.elapsed().as_secs_f64() * 1e3
            });
            cb2.waitUntilCompleted();
            cpu_ovl = h.join().unwrap();
        });
        let tot_ovl = to0.elapsed().as_secs_f64() * 1e3;
        let overlap_pct = 100.0 * (tot_seq - tot_ovl).max(0.0) / cpu_solo.max(1e-6);
        println!("  pair {}: seq={tot_seq:6.1} ms (gpu {gpu_solo:5.1} + cpu {cpu_solo:5.1}) | ovl={tot_ovl:6.1} ms (cpu {cpu_ovl:5.1}) -> {:.2}x ({overlap_pct:.1}% of CPU MoE hidden behind GPU prefill)",
                 pair + 1, tot_seq / tot_ovl);
        seq_ms.push(tot_seq);
        ovl_ms.push(tot_ovl);
    }
    seq_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ovl_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("  median: seq={:.1} ms | overlapped={:.1} ms ({:.2}x)", seq_ms[1], ovl_ms[1], seq_ms[1] / ovl_ms[1]);

    // 3. Full standalone AVX2 CpuDecoder throughput (all 48/54 layers, zero GPU!)
    println!("\n=== 3. Full Standalone AVX2 CpuDecoder (all layers, zero-copy mmap, 6 threads) ===");
    if let Some(cm) = inkling::cpu_decode::CpuModel::from_engine(&eng).map(std::sync::Arc::new) {
        let mut dec = inkling::cpu_decode::CpuDecoder::new(std::sync::Arc::clone(&cm), 6);
        for &(label, cd) in &[("loop-cd=0.00 (48L)", 0.0f32), ("loop-cd=0.35 (54L)", 0.35f32)] {
            let mut st = inkling::cpu_decode::CpuStreamState::empty(&cm, 1);
            // 2 warmup tokens (faults mmap pages into page cache)
            let (mut tok, _) = dec.step(&mut st, 1, cd, 0);
            let (t2, _) = dec.step(&mut st, tok, cd, 0);
            tok = t2;
            let ntok = 8usize;
            let t0 = std::time::Instant::now();
            for _ in 0..ntok {
                let (nt, _) = dec.step(&mut st, tok, cd, 0);
                tok = nt;
            }
            let dt = t0.elapsed().as_secs_f64();
            println!("  {label}: {:.2} tok/s ({:.1} ms/tok over {ntok} warm toks)", ntok as f64 / dt, dt * 1e3 / ntok as f64);
        }
    }
}

fn main() {
    let (cmd, o) = parse();
    match cmd.as_str() {
        "check" => check(&o),
        "kld" => kld(&o),
        "debug" => debug(&o),
        "routes" => routes(&o),
        "vcost" => vcost(&o),
        "specprobe" => specprobe(&o),
        "cpugpu" => cpugpu(&o),
        "prof_pf" => prof_pf(&o),
        "kmoe" => {
            let eng = Engine::load(&o.model, 4096);

            // must match the geometry Engine::layer dispatches (src/hip_dec.hip)
            println!("k_moe_gu   (prod): {:6.1} GB/s", eng.kbench_moe("k_moe_gu", (engine::FF / 4, 8), 128));
            println!("k_moe_down (prod): {:6.1} GB/s", eng.kbench_moe("k_moe_down", (engine::E / 32, 1), 128));
        }
        "kgemm" => {
            let eng = Engine::load(&o.model, 4096);
            const T: usize = 512;             // tokens per measurement
            for (n, bm, bn) in [("kgs_64_128_8", 64, 128), ("kgs_64_64_4", 64, 64), ("kgs_64_32_4", 64, 32), ("kgs_64_96_6", 64, 96), ("kgs_64_112_7", 64, 112), ("kgs_64_192_12", 64, 192), ("kgs_64_256_16", 64, 256), ("kgb_64_128_8", 64, 128), ("kgb_64_64_4", 64, 64), ("kg_iso0_3", 64, 64), ("kg_iso2_3", 64, 64)] {
                println!("{n:>16}: {:5.1} TFLOPs", eng.kbench_gemm(n, bm, bn, T));
            }
        }
        "kmoepfq" => {
            // the quantized expert GEMMs alone, on the real routing of the prompt's last layer
            let eng = Engine::load(&o.model, o.ctx);
            eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);
            eng.tail.set(false);
            let tk = Tokenizer::load(&eng.g);
            let pt = tk.encode(&first_turn(&o, &o.prompt), true);
            let t = pt.len().min(eng.chunk);
            eng.reset();
            eng.set_tokens(0, &pt);
            let cb = eng.gpu.cmd(); eng.encode_prefill(&cb, 0, t, false, false); cb.commit(); cb.waitUntilCompleted();
            let kg = std::env::var("INK_GU_KERNEL").unwrap_or_else(|_| engine::gu_kernel(t).to_string());
            let kn = std::env::var("INK_DN_KERNEL").unwrap_or_else(|_| "k_moe_down_q".to_string());
            let (gu, dn) = eng.kbench_moe_pf_q(t, &kg, &kn);
            // 2 * E * FF MAC per assignment over the 24 physical layer executions the bench dispatches
            let mac = 24.0 * (t * engine::TOPK) as f64 * (engine::E * engine::FF) as f64;
            println!("T={t}: gate/up ({kg}) {gu:6.1} ms ({:.2} TMAC/s), down ({kn}) {dn:6.1} ms ({:.2} TMAC/s)",
                     mac * 2.0 / gu / 1e9, mac / dn / 1e9);
        }
        "kmoepf" => {
            // MoE GEMM kernels alone, on the real routing of the prompt's last layer
            let eng = Engine::load(&o.model, o.ctx);
            eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
            eng.tail.set(false);
            let tk = Tokenizer::load(&eng.g);
            let pt = tk.encode(&first_turn(&o, &o.prompt), true);
            let t = pt.len().min(eng.chunk);
            eng.reset();
            eng.set_tokens(0, &pt);
            let cb = eng.gpu.cmd(); eng.encode_prefill(&cb, 0, t, false, false); cb.commit(); cb.waitUntilCompleted();
            let tl = eng.moe_tiles();
            let (gu, dn) = eng.kbench_moe_pf(t);
            println!("T={t}: tiles {} x8sg {} x4sg | gate/up {gu:.1} TFLOPs, down {dn:.1} TFLOPs (real flops)", tl[0].len(), tl[1].len());
        }
        "ksg" => {
            // per-simdgroup tile ops: cost of a tile vs threadgroup size and number of simdgroups that have tokens
            let eng = Engine::load(&o.model, 4096);
            for (name, nsg, nact) in [("kgsg_8", 8, 8), ("kgsgf0_8", 8, 8), ("kgsgf0_8", 8, 6), ("kgsgf0_8", 8, 4), ("kgsgf0_8", 8, 2), ("kgsg_4", 4, 4),
                                      ("kgsgf0_4", 4, 4), ("kgsgf0_4", 4, 2), ("kgsgf0_4", 4, 1), ("kgsg_16", 16, 16), ("kgsgf0_16", 16, 16)] {
                let tf = eng.kbench_sgn(name, nsg, nact, 3840);
                println!("{name:>10} {nsg:2} simdgroups, {nact:2} with tokens: {tf:5.1} TFLOPs -> tile cost {:.2}", (16 * nact) as f64 / tf);
            }
        }
        "qclip" => {
            // dev: are any key dimensions unused by all three query heads of their group?
            let eng = Engine::load(&o.model, 64);
            let pb = unsafe { std::slice::from_raw_parts(eng.pb.contents().as_ptr() as *const f32, eng.pb.length() / 4) };
            for (i, l) in eng.layers.iter().enumerate() {
                let w = &pb[l.q_clip as usize / 4..l.q_clip as usize / 4 + 24 * 128];
                let mut eff: Vec<f32> = (0..8 * 128).map(|c| { let (g, d) = (c / 128, c % 128); (0..3).map(|h| w[(g * 3 + h) * 128 + d].abs()).fold(0f32, f32::max) }).collect();
                eff.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let zeros = eff.iter().filter(|&&x| x == 0.0).count();
                println!("layer {i:2} swa {}: max|qclip| over the 3 heads, per key dim: min {:.4} p5 {:.4} p25 {:.4} median {:.4} max {:.4}  exact zeros {zeros}",
                    l.swa as u8, eff[0], eff[51], eff[256], eff[512], eff[1023]);
            }
        }
        "lazytest" => println!("lazytest is a Metal-only experiment (no-copy buffer page commit); not part of the ROCm port"),
        "kvprune" => {
            // dev: what does evicting far keys of the full-attention layers cost? Prefill the prompt, decode -n tokens with the
            // whole cache (the reference), then decode the same tokens again with only a share of the far keys kept.
            let eng = Engine::load(&o.model, o.ctx);
            set_loop_cd(&eng, &o);
            eng.tail.set(false);
            let tk = Tokenizer::load(&eng.g);
            let pt = tk.encode(&first_turn(&o, &o.prompt), true);
            let (n, d) = (pt.len(), if o.n_set { o.n } else { 48 });
            eng.reset(); eng.reserve(n + d + 1, false); eng.ensure_batch(n.min(eng.chunk)); eng.qcap_alloc(n);
            eng.set_tokens(0, &pt);
            let mut p0 = 0;
            while p0 < n { let t = (n - p0).min(eng.chunk); let cb = eng.gpu.cmd(); eng.encode_prefill(&cb, p0, t, p0 + t == n, false); cb.commit(); cb.waitUntilCompleted(); p0 += t; }
            let am = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
            let first = am(eng.logits()) as u32;
            let snap = eng.snapshot();
            let run = |toks: Option<&[u32]>| -> (Vec<u32>, Vec<Vec<f32>>, f64) {
                eng.restore(&snap);
                let (mut tok, mut ts, mut lgs) = (first, Vec::new(), Vec::new());
                let t0 = std::time::Instant::now();
                for i in 0..d {
                    if let Some(tt) = toks { tok = tt[i]; }
                    eng.set_tokens(n + i, &[tok]);
                    let cb = eng.gpu.cmd(); eng.encode_step(&cb, n + i, true, false); cb.commit(); cb.waitUntilCompleted();
                    let lg: Vec<f32> = eng.logits().iter().map(|&x| softcap(x, eng.softcap)).collect();
                    ts.push(tok); tok = am(&lg) as u32; lgs.push(lg);
                }
                (ts, lgs, t0.elapsed().as_secs_f64() * 1e3 / d as f64)
            };
            let (toks, refl, ms0) = run(None);
            let (_, again, _) = run(Some(&toks));
            let same = refl.iter().zip(&again).all(|(a, b)| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
            println!("{n} prompt tokens, {d} decode steps, {ms0:.2} ms per step with the whole cache (rerun bit-identical: {same})");
            let full_mib = |keys: usize| (8 * keys * 4096) as f64 / 1048576.0;
            let lse = |v: &[f32]| { let m = v.iter().cloned().fold(f32::MIN, f32::max); m + v.iter().map(|x| (x - m).exp()).sum::<f32>().ln() };
            // eviction sweep over score modes and keep fractions of the far keys
            const NQ: usize = 192;
            const KEEP: &str = "1.0,0.5,0.25,0.125,0.0";
            const MODE: &str = "sum";
            let keeps = KEEP;
            for mode in MODE.split(',') { for sum in [false, true] { for keep in keeps.split(',').map(|k| k.parse::<f64>().unwrap()) {
                let t0 = std::time::Instant::now();
                let (far, kept) = eng.prune_build(n, keep, sum, NQ, mode);
                let tb = t0.elapsed().as_secs_f64();
                let (_, lg, ms) = run(Some(&toks));
                let (mut agree, mut worst, mut mean) = (0, 0f32, 0f32);
                for (a, r) in lg.iter().zip(&refl) {
                    let (l1, l2) = (lse(a), lse(r));
                    let kl: f32 = r.iter().zip(a).map(|(b, a)| { let pb = (b - l2).exp(); pb * ((b - l2) - (a - l1)) }).sum();
                    if am(a) == am(r) { agree += 1; }
                    worst = worst.max(kl); mean += kl / d as f32;
                }
                println!("score {mode:3} keep {:5.1}% of {far} far keys{}: full-attention cache {:.0} -> {:.0} MiB | argmax {agree}/{d}  KL mean {mean:.5} worst {worst:.5} | {ms:.2} ms/step (selection {tb:.1} s)",
                         keep * 100.0, if sum { " + summary key" } else { "              " }, full_mib(n + d), full_mib(kept + sum as usize + 1024 + d));
            } } }
            *eng.prune.borrow_mut() = None;
        }
        "kvscreen" => {
            let eng = Engine::load(&o.model, o.ctx);
            eng.tail.set(false);
            let tk = Tokenizer::load(&eng.g);
            let pt = tk.encode(&first_turn(&o, &o.prompt), true);
            let n = pt.len().min(eng.chunk);
            eng.reset(); eng.reserve(n + 1, false); eng.ensure_batch(n);
            eng.set_tokens(0, &pt);
            let cb = eng.gpu.cmd(); eng.encode_prefill(&cb, 0, n, false, false); cb.commit(); cb.waitUntilCompleted();
            let nq = 48.min(n);
            println!("last layer, {n} keys, last {nq} queries x 24 heads: share of keys within a margin of the best score");
            for (m, mean, worst) in eng.kv_screen(n, nq, &[8.0, 12.0, 17.0, 25.0]) {
                println!("  within {m:4.0} logits (weight > e^-{m:.0}): mean {:6.2}% of keys, worst head {:6.2}%", mean * 100.0, worst * 100.0);
            }
        }
        "kvdump" => {
            // dev: prefill the prompt and write the K/V payload to <ref>.swa / <ref>.full (to study its redundancy)
            let eng = Engine::load(&o.model, o.ctx);
            let tk = Tokenizer::load(&eng.g);
            let pt = tk.encode(&first_turn(&o, &o.prompt), true);
            let mut sess = Session::new(&eng, &tk);
            sess.prefill(&pt);
            let (swa, full) = eng.kv_dump(pt.len());
            std::fs::write(format!("{}.swa", o.reference), &swa).unwrap();
            std::fs::write(format!("{}.full", o.reference), &full).unwrap();
            println!("{} tokens: sliding-window payload {:.1} MiB, full-attention payload {:.1} MiB ({} bytes per K or V row)",
                     pt.len(), swa.len() as f64 / 1048576.0, full.len() as f64 / 1048576.0, engine::HD * if eng.kv8 { 1 } else { 2 });
        }
        "kpeak" => {
            let eng = Engine::load(&o.model, 4096);
            for (n, nsg) in [("kgpeak_8_0", 8), ("kgpeak_8_576", 8), ("kgpeak_8_128", 8), ("kgpeak_8_32", 8), ("kgpeak_4_0", 4), ("kgpeak_1_0", 1)] {
                println!("{n:>13}: {:5.1} TFLOPs", eng.kbench_peak(n, nsg, 1024));
            }
        }
        "kmode" => {
            let eng = Engine::load(&o.model, 4096);
            for n in ["kgmode_0_0", "kgmode_1_0", "kgmode_0_1", "kgmode_1_1"] {
                let (tf, rel, mx) = eng.kbench_mode(n, 1024);
                println!("{n}: {tf:5.1} TFLOPs   relative RMS error {rel:.2e}   max error / output RMS {mx:.2e}");
            }
        }
        "kbatch" => { let eng = Engine::load(&o.model, 4096); eng.kbench_batch_probe(); }
        "bw" => { let eng = Engine::load(&o.model, 4096); eng.bw_weights(); }
        "kbench" => {
            let eng = Engine::load(&o.model, 4096);
            for (n, nr, nsg) in [("k_moe_down", 2, 2), ("kd_dev_1_2", 1, 2), ("kd_dev_1_4", 1, 4), ("kd_dev_1_8", 1, 8), ("kd_dev_2_2", 2, 2),
                                 ("kd_dev_2_4", 2, 4), ("kd_dev_2_8", 2, 8), ("kd_dev_4_4", 4, 4), ("kd_tg_2_8", 2, 8)] {
                println!("{n:>14}: all {:6.1} GB/s | Q8_0 {:6.1} | Q5_0 {:6.1}", eng.kbench_down(n, nr * nsg, 32 * nsg, 0),
                         eng.kbench_down(n, nr * nsg, 32 * nsg, 8), eng.kbench_down(n, nr * nsg, 32 * nsg, 6));
            }
        }
        "info" => { let eng = Engine::load(&o.model, o.ctx); eng.info(); }
        "gate" => run_gate(&o),
        "run" => run(&o),
        "chat" => chat(&o),
        "multistream" => run_multistream(&o),
        "serve" => run_serve(&o),
        "persona-serve" => persona::run_persona_serve(&o.model, &o.eris, &o.ziz, &o.webui, &o.contexts, o.port, o.ctx),
        "persona-check" => persona::run_persona_check(&o.model, &o.eris, &o.ziz, o.ctx),
        "bench" => bench(&o),
        "batch" => run_batch(&o),
        "batch-paged" => run_batch_paged(&o),
        "serve-paged" => run_serve_paged_cli(&o),
        "pack-ikv" => run_pack_ikv(&o),
        "inspect-ikv" => run_inspect_ikv(&o),
        "bench-batch" => bench_batch(&o),
        "check-batch" => check_batch(&o),
        "prof-batch" => prof_batch(&o),
        "bench-offload" => {
            let eng = Engine::load(&o.model, o.ctx);
            offload::run_bench_offload(&eng, &o.policy, o.max_mem);
        }
        "kv-probe" => {
            let eng = Engine::load(&o.model, o.ctx);
            let tk = Tokenizer::load(&eng.g);
            let d = if o.n_set { o.n } else { 24 };
            kv_probe::run_kv_probe(&eng, &tk, &o.prompt, d, &o.subtest);
        }
        "bench-moe-opt" => {
            let eng = Engine::load(&o.model, o.ctx);
            let batches: Vec<usize> = o.batch.split(',').map(|s| s.trim().parse().expect("batch")).collect();
            kv256k::run_bench_moe_opt(&eng, &batches, o.max_mem);
        }
        "bench-256k" => {
            let ctx = o.ctx.max(262144);
            let eng = Engine::load(&o.model, ctx);
            let tk = Tokenizer::load(&eng.g);
            let n_inst: usize = o.batch.split(',').next().unwrap().parse().unwrap_or(64);
            kv256k::run_bench_256k(&eng, &tk, n_inst, ctx, o.topk_pages, o.kv_bits, o.max_mem);
        }
        "needle-10m" => {
            let eng = Engine::load(&o.model, 8192);
            let tk = Tokenizer::load(&eng.g);
            let eff: f32 = effort_str(&o.effort).parse().unwrap_or(0.0);
            kv256k::run_needle_1m_10m(&eng, &tk, o.topk_pages, eff, &o.subtest);
        }
        "kv-share-probe" => {
            let eng = Engine::load(&o.model, o.ctx);
            let tk = Tokenizer::load(&eng.g);
            let steps = if o.n_set { o.n } else { 32 };
            kv_share::run_kv_share_probe(&eng, &tk, steps);
        }
        _ => println!("{USAGE}"),
    }
}

fn run_batch(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.loop_cd.set(0.0);
    let tk = Tokenizer::load(&eng.g);
    let b: usize = o.batch.split(',').next().unwrap().parse().expect("batch size");
    let n = if o.n_set { o.n } else { 256 };
    let max_mem = BatchEngine::safe_mem_limit(&eng, o.max_mem);
    let sample = if o.temp <= 0.0 { None } else { Some(SampleCfg { temp: o.temp, top_k: o.top_k, top_p: o.top_p, seed: o.seed }) };
    let need_slice = sample.is_some();
    let (results, stats) = if !o.prompts_file.is_empty() {
        let lines: Vec<String> = std::fs::read_to_string(&o.prompts_file).expect("read prompts file")
            .lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect();
        let prompts: Vec<Vec<u32>> = lines.iter().map(|p| {
            let text = if o.raw { p.clone() } else { first_turn(o, p) };
            tk.encode(&text, true)
        }).collect();
        let max_p = prompts.iter().map(|p| p.len()).max().unwrap_or(64);
        let init_full = b.min(prompts.len()) * (max_p + n).div_ceil(batch::KV_BLK);
        let init_swa = b.min(prompts.len()) * (max_p + n).div_ceil(batch::KV_BLK).min(batch::SWA_RING_BLKS);
        let mut be = BatchEngine::try_new(&eng, b.min(prompts.len()), o.ctx, init_swa, init_full, need_slice, max_mem)
            .unwrap_or_else(|e| { eprintln!("error: {e}"); std::process::exit(1) });
        be.generate_independent(&prompts, n, sample, tk.eos, true)
    } else {
        let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt) };
        let toks = tk.encode(&text, true);
        let init_full = b * n.div_ceil(batch::KV_BLK);
        let init_swa = b * n.div_ceil(batch::KV_BLK).min(batch::SWA_RING_BLKS);
        let mut be = BatchEngine::try_new(&eng, b, o.ctx, init_swa, init_full, need_slice, max_mem)
            .unwrap_or_else(|e| { eprintln!("error: {e}"); std::process::exit(1) });
        be.generate_shared(&toks, b, n, sample, tk.eos, true)
    };
    if !o.quiet {
        let mut out = std::io::stdout();
        for (i, seq) in results.iter().enumerate() {
            println!("=== [{i}] ({} tokens) ===", seq.len());
            let mut r = Renderer::new(!o.hide_thinking, o.raw);
            for &t in seq { if t == tk.eos { break; } r.push(&tk, t, &mut out); }
            r.end(&mut out);
            println!();
        }
    }
    eprintln!(
        "[inkling batch] {} seqs (peak B={}) | prefill {} tok @ {:.1} tok/s ({:.1} ms) | decode {} tok in {} steps @ {:.1} tok/s ({:.2} tok/s/seq, {:.2} ms/step) | mem KV {:.0} MiB + CS {:.0} MiB + Act {:.0} MiB (cap {:.1} GiB)",
        results.len(), stats.peak_batch,
        stats.prompt_tokens, stats.prompt_tokens as f64 / stats.prompt_time.as_secs_f64().max(1e-9), stats.prompt_time.as_secs_f64() * 1e3,
        stats.gen_tokens, stats.decode_steps,
        stats.gen_tokens as f64 / stats.gen_time.as_secs_f64().max(1e-9),
        (stats.gen_tokens as f64 / stats.gen_time.as_secs_f64().max(1e-9)) / stats.peak_batch.max(1) as f64,
        stats.gen_time.as_secs_f64() * 1e3 / stats.decode_steps.max(1) as f64,
        stats.kv_bytes as f64 / 1048576.0, stats.cs_bytes as f64 / 1048576.0, stats.act_bytes as f64 / 1048576.0,
        max_mem as f64 / (1u64 << 30) as f64,
    );
}

fn bench_batch(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.loop_cd.set(0.0);
    let tk = Tokenizer::load(&eng.g);
    let n = if o.n_set { o.n } else { 64 };
    let max_mem = BatchEngine::safe_mem_limit(&eng, o.max_mem);
    let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt) };
    let base_toks = tk.encode(&text, true);
    let sizes: Vec<usize> = o.batch.split(',').map(|s| s.trim().parse().expect("batch size")).collect();
    let sample = if o.temp <= 0.0 || !std::env::args().any(|a| a == "--temp") { None } else { Some(SampleCfg { temp: o.temp, top_k: o.top_k, top_p: o.top_p, seed: o.seed }) };
    let need_slice = sample.is_some();
    let shared_mode = !o.independent;
    println!("bench-batch: prompt {} tok, gen {} tok/stream, mode={}, kv={}, sampling={}, mem_cap={:.2} GiB",
             base_toks.len(), n,
             if shared_mode { "shared-prefix" } else { "independent" },
             if eng.kv8 { "kv8" } else { "fp16" },
             if sample.is_some() { format!("temp={}", o.temp) } else { "greedy".into() },
             max_mem as f64 / (1u64 << 30) as f64);
    for &b in &sizes {
        let p_len = base_toks.len();
        let (init_swa, init_full) = if shared_mode {
            let pf = n.div_ceil(batch::KV_BLK);
            (b * pf.min(batch::SWA_RING_BLKS), b * pf)
        } else {
            let pf = (p_len + n).div_ceil(batch::KV_BLK);
            (b * pf.min(batch::SWA_RING_BLKS), b * pf)
        };
        let mut be = match BatchEngine::try_new(&eng, b, o.ctx, init_swa, init_full, need_slice, max_mem) {
            Ok(be) => be,
            Err(err) => { println!("  B={b:4} | SKIPPED ({err})"); continue; }
        };
        let (_, stats) = if shared_mode {
            be.generate_shared(&base_toks, b, n, sample, tk.eos, false)
        } else {
            // Create B slightly distinct prompts of the same length so routing diverges realistically
            let prompts: Vec<Vec<u32>> = (0..b).map(|i| {
                let mut v = base_toks.clone();
                let vl = v.len();
                if vl > 4 { v[vl - 2] = 1000 + ((i * 7919) % 50000) as u32; }
                v
            }).collect();
            be.generate_independent(&prompts, n, sample, tk.eos, false)
        };
        let agg = stats.gen_tokens as f64 / stats.gen_time.as_secs_f64();
        let per = agg / b as f64;
        let ms_step = stats.gen_time.as_secs_f64() * 1e3 / stats.decode_steps.max(1) as f64;
        let pf_tps = stats.prompt_tokens as f64 / stats.prompt_time.as_secs_f64().max(1e-9);
        println!("  B={b:4} | prefill {:6} tok @ {:7.1} tok/s ({:6.1} ms) | decode {:6} tok: {:7.1} ms ({:6.2} ms/step) -> {:7.1} tok/s ({:5.2}/seq) | KV {:5.0} + CS {:4.0} + Act {:3.0} MiB",
                 stats.prompt_tokens, pf_tps, stats.prompt_time.as_secs_f64() * 1e3,
                 stats.gen_tokens, stats.gen_time.as_secs_f64() * 1e3, ms_step, agg, per,
                 stats.kv_bytes as f64 / 1048576.0, stats.cs_bytes as f64 / 1048576.0, stats.act_bytes as f64 / 1048576.0);
        drop(be);
    }
}

fn check_batch(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.loop_cd.set(0.0);
    let max_mem = BatchEngine::safe_mem_limit(&eng, o.max_mem);
    let toks: Vec<u32> = std::fs::read_to_string(format!("{}.tokens", o.reference)).unwrap().lines().map(|l| l.trim().parse().unwrap()).collect();
    let raw = std::fs::read(format!("{}.logits", o.reference)).unwrap();
    let nv = eng.n_vocab;
    let reflog: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let first_ref = toks.len() - reflog.len() / nv;
    let am = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
    let lse = |v: &[f32]| { let m = v.iter().cloned().fold(f32::MIN, f32::max); m + v.iter().map(|x| (x - m).exp()).sum::<f32>().ln() };

    let b_test: usize = o.batch.split(',').next().unwrap().parse().unwrap_or(8).max(4);
    if toks.len() <= 200 {
        println!("=== check-batch Test 1: Independent paged decode (B={b_test}, checking stream 0 & stream {}) ===", b_test - 1);
        let init_p = b_test * toks.len().div_ceil(batch::KV_BLK) + 16;
        let mut be = BatchEngine::try_new(&eng, b_test, o.ctx, init_p.min(b_test * batch::SWA_RING_BLKS + 16), init_p, true, max_mem).unwrap();
        let mut seqs = be.make_seq_slots(b_test, false);
        let (mut agree0, mut agree_last, mut worst_kl, mut worst_pos) = (0usize, 0usize, 0f32, 0usize);
        for pos in 0..toks.len() {
            for (b, s) in seqs.iter_mut().enumerate() {
                s.next_tok = if b == 0 || b == b_test - 1 { toks[pos] } else { 1000 + ((b * 997 + pos * 31) % 30000) as u32 };
            }
            let lgs = be.step_logits(&mut seqs);
            if pos < first_ref { continue; }
            let r = &reflog[(pos - first_ref) * nv..(pos - first_ref + 1) * nv];
            let l2 = lse(r);
            for &(si, tag) in &[(0usize, 0usize), (b_test - 1, 1usize)] {
                let lg: Vec<f32> = lgs[si].iter().map(|&x| softcap(x, eng.softcap)).collect();
                let (a1, a2) = (am(&lg), am(r));
                let l1 = lse(&lg);
                let kl: f32 = r.iter().zip(&lg).map(|(b, a)| { let pb = (b - l2).exp(); pb * ((b - l2) - (a - l1)) }).sum();
                if tag == 0 && a1 == a2 { agree0 += 1; }
                if tag == 1 && a1 == a2 { agree_last += 1; }
                if kl > worst_kl { worst_kl = kl; worst_pos = pos; }
            }
        }
        let nchk = toks.len() - first_ref;
        println!("  stream 0 argmax {agree0}/{nchk}, stream {} argmax {agree_last}/{nchk}, worst KL {worst_kl:.6} (at pos {worst_pos})", b_test - 1);
    } else {
        println!("=== check-batch Test 1: skipped step-by-step ({} toks > 200); covered by Tests 2 & 3 ===", toks.len());
    }

    let p_len_t2 = if first_ref > 0 { first_ref } else { toks.len() / 2 };
    println!("=== check-batch Test 2: Shared-prefix cascade attention (prefix={p_len_t2}, B={b_test}) ===");
    {
        let rem = toks.len() - p_len_t2;
        let init_p = b_test * rem.div_ceil(batch::KV_BLK) + 16;
        let mut be = BatchEngine::try_new(&eng, b_test, o.ctx, init_p.min(b_test * batch::SWA_RING_BLKS + 16), init_p, true, max_mem).unwrap();
        be.set_prefix(&toks[..p_len_t2]);
        let mut seqs = be.make_seq_slots(b_test, true);
        let (mut agree, mut worst_kl, mut worst_pos, mut nchk) = (0usize, 0f32, 0usize, 0usize);
        for pos in p_len_t2..toks.len() {
            for (b, s) in seqs.iter_mut().enumerate() {
                s.next_tok = if b == 0 { toks[pos] } else { 2000 + ((b * 733 + pos * 17) % 30000) as u32 };
            }
            let lgs = be.step_logits(&mut seqs);
            if pos < first_ref { continue; }
            let r = &reflog[(pos - first_ref) * nv..(pos - first_ref + 1) * nv];
            let lg: Vec<f32> = lgs[0].iter().map(|&x| softcap(x, eng.softcap)).collect();
            let (a1, a2) = (am(&lg), am(r));
            let (l1, l2) = (lse(&lg), lse(r));
            let kl: f32 = r.iter().zip(&lg).map(|(b, a)| { let pb = (b - l2).exp(); pb * ((b - l2) - (a - l1)) }).sum();
            if a1 == a2 { agree += 1; }
            if kl > worst_kl { worst_kl = kl; worst_pos = pos; }
            nchk += 1;
        }
        println!("  shared-prefix cascade argmax {agree}/{nchk}, worst KL {worst_kl:.6} (at pos {worst_pos})");
    }

    println!("=== check-batch Test 3: Packed multi-prompt prefill + decode (B={b_test}) ===");
    {
        let p_len = (toks.len() - 1).max(1);
        let pf = toks.len().div_ceil(batch::KV_BLK);
        let mut be = BatchEngine::try_new(&eng, b_test, o.ctx, b_test * pf.min(batch::SWA_RING_BLKS) + 32, b_test * pf + 32, true, max_mem).unwrap();
        let mut alt_prompts: Vec<Vec<u32>> = Vec::with_capacity(b_test);
        for b in 0..b_test {
            if b == 0 || b == b_test - 1 { alt_prompts.push(toks[..p_len].to_vec()); }
            else { alt_prompts.push((0..((p_len / 2).min(256) + b * 3).max(5)).map(|i| 1500 + ((b * 101 + i * 29) % 20000) as u32).collect()); }
        }
        let items: Vec<(usize, &[u32], usize)> = alt_prompts.iter().enumerate().map(|(i, v)| (i, v.as_slice(), 4)).collect();
        let (mut seqs, _, _) = be.prefill_packed(&items, None);
        let r_pre = &reflog[(p_len - 1 - first_ref) * nv..(p_len - first_ref) * nv];
        let ref_tok_pre = am(r_pre) as u32;
        println!("  packed prefill next_tok: stream 0 = {} (ref {}), stream {} = {} (ref {})",
                 seqs[0].next_tok, ref_tok_pre, b_test - 1, seqs[b_test - 1].next_tok, ref_tok_pre);
        seqs[0].next_tok = toks[p_len];
        seqs[b_test - 1].next_tok = toks[p_len];
        let lgs = be.step_logits(&mut seqs);
        let r = &reflog[(p_len - first_ref) * nv..(p_len + 1 - first_ref) * nv];
        let l2 = lse(r);
        for &si in &[0usize, b_test - 1] {
            let lg: Vec<f32> = lgs[si].iter().map(|&x| softcap(x, eng.softcap)).collect();
            let (a1, a2) = (am(&lg), am(r));
            let l1 = lse(&lg);
            let kl: f32 = r.iter().zip(&lg).map(|(b, a)| { let pb = (b - l2).exp(); pb * ((b - l2) - (a - l1)) }).sum();
            println!("  after packed prefill, decode step stream {si}: argmax {a1} ref {a2} {} KL {kl:.6}", if a1 == a2 { "OK" } else { "XX" });
        }
    }

    println!("=== check-batch Test 4: Fused register-argmax & GPU top-k/top-p sampler (B={b_test}) ===");
    {
        let p_len = p_len_t2.min(toks.len() - 1);
        let mut be = BatchEngine::try_new(&eng, b_test, o.ctx, b_test * 2 + 16, b_test * 2 + 16, true, max_mem).unwrap();
        be.set_prefix(&toks[..p_len]);
        // Compare step_tokens(None) vs step_logits argmax on the exact same state
        let mut s_ref = be.make_seq_slots(b_test, true);
        for (b, s) in s_ref.iter_mut().enumerate() { s.next_tok = if b == 0 { toks[p_len] } else { 3000 + (b * 137) as u32 }; }
        let lgs = be.step_logits(&mut s_ref);
        let ref_am: Vec<u32> = lgs.iter().map(|v| am(v) as u32).collect();
        drop(be);

        let mut be2 = BatchEngine::try_new(&eng, b_test, o.ctx, b_test * 2 + 16, b_test * 2 + 16, true, max_mem).unwrap();
        be2.set_prefix(&toks[..p_len]);
        let mut s_am = be2.make_seq_slots(b_test, true);
        for (b, s) in s_am.iter_mut().enumerate() { s.next_tok = if b == 0 { toks[p_len] } else { 3000 + (b * 137) as u32 }; }
        let fused_am = be2.step_tokens(&mut s_am, None);
        let match_am = fused_am.iter().zip(&ref_am).filter(|(a, b)| a == b).count();
        println!("  fused k_lmhead_argmax exact match: {match_am}/{b_test} (stream 0: {} vs {})", fused_am[0], ref_am[0]);

        let sc = SampleCfg { temp: 1.0, top_k: 64, top_p: 0.95, seed: 42 };
        let sampled = be2.step_tokens(&mut s_am, Some(sc));
        let in_range = sampled.iter().all(|&t| (t as usize) < nv);
        let mut uniq = sampled.clone(); uniq.sort(); uniq.dedup();
        println!("  GPU top-k/top-p sampler: all in [0..{nv}) = {in_range}, unique tokens = {}/{b_test} {:?}", uniq.len(), &sampled[..b_test.min(8)]);
    }
}

fn prof_batch(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.loop_cd.set(0.0);
    let b: usize = o.batch.split(',').next().unwrap().parse().expect("batch size");
    let ctx_pos = if o.n_set { o.n } else { 256 };
    let shared = o.shared || !o.independent;
    let max_mem = BatchEngine::safe_mem_limit(&eng, o.max_mem);
    let sample = if std::env::args().any(|a| a == "--temp") && o.temp > 0.0 {
        Some(SampleCfg { temp: o.temp, top_k: o.top_k, top_p: o.top_p, seed: o.seed })
    } else { None };
    let suf_pos = if shared { 16usize } else { ctx_pos.max(16) };
    let pages_full = b * (suf_pos + 1).div_ceil(batch::KV_BLK) + 16;
    let pages_swa = b * (suf_pos + 1).div_ceil(batch::KV_BLK).min(batch::SWA_RING_BLKS) + 16;
    let mut be = BatchEngine::try_new(&eng, b, o.ctx, pages_swa, pages_full, sample.is_some(), max_mem)
        .unwrap_or_else(|e| { eprintln!("error: {e}"); std::process::exit(1) });
    be.profile_decode(b, ctx_pos, shared, sample);
}

fn run_multistream(o: &Opts) {
    let eng = Engine::load(&o.model, 64);
    let tk = Tokenizer::load(&eng.g);
    let adapter = MsAdapter::load(&eng, &o.adapter).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    });
    let sil = adapter.silence_id;
    let eom = adapter.eom_id;
    let nf = adapter.native_framing;
    let pre = adapter.preamble.clone();
    let mut ms = MsEngine::new(&eng, adapter, o.max_kv);
    if nf && !pre.is_empty() {
        ms.warm_preamble(&tk.encode(&pre, true));
    }
    let temp = if o.temp_set { o.temp } else { 0.0 };
    let mut sampler = MsSamplerCfg::new(temp, o.top_k, o.top_p, o.silence_penalty, o.seed);

    let enc_u = |s: &str| -> Vec<u32> {
        let mut v = if nf {
            tk.encode(&format!("<|message_user|><|content_text|>{s}"), true)
        } else {
            tk.encode(s, true)
        };
        v.push(eom);
        v
    };

    let mut q: [VecDeque<u32>; 3] = [VecDeque::new(), VecDeque::new(), VecDeque::new()];
    for t in enc_u(&o.prompt) { q[CH_USER_IN].push_back(t); }

    let mut int_toks: Option<Vec<u32>> = if !o.interrupt.is_empty() {
        Some(enc_u(&o.interrupt))
    } else {
        None
    };

    let mut peer_scheduled: Option<(u32, Vec<u32>)> = None;
    let mut peer_buf: Vec<u32> = Vec::new();
    let mut out_toks: [Vec<u32>; 4] = Default::default();
    let mut idle_ticks = 0usize;
    let mut total_ms = 0.0f64;
    let mut ran_ticks = 0usize;

    for tick in 0..o.ticks as u32 {
        if tick == o.interrupt_at {
            if let Some(vt) = int_toks.take() {
                for t in vt { q[CH_USER_IN].push_back(t); }
            }
        }
        if let Some((at, _)) = &peer_scheduled {
            if tick >= *at {
                let (_, vt) = peer_scheduled.take().unwrap();
                for t in vt { q[CH_AGENT_IN].push_back(t); }
            }
        }
        let inputs = [q[0].pop_front(), q[1].pop_front(), q[2].pop_front()];
        let res = ms.step_tick(inputs, &mut sampler);
        total_ms += res.elapsed_ms;
        ran_ticks += 1;

        for i in 0..4 {
            if res.emitted[i] != sil {
                out_toks[i].push(res.emitted[i]);
            }
        }
        // Optional auto-peer response for CLI testing
        if !o.peer_kv.is_empty() && res.emitted[2] != sil {
            if res.emitted[2] == eom {
                let req_bytes: Vec<u8> = peer_buf.iter().flat_map(|&t| tk.decode_bytes(t)).collect();
                let req = String::from_utf8_lossy(&req_bytes).to_ascii_lowercase();
                let mut reply = String::new();
                for pair in o.peer_kv.split(',') {
                    if let Some((k, v)) = pair.trim().split_once('=') {
                        if req.contains(&k.trim().to_ascii_lowercase()) {
                            reply = format!("{}={}", k.trim(), v.trim());
                            break;
                        }
                    }
                }
                if reply.is_empty() { reply = o.peer_kv.split(',').next().unwrap_or("ok").trim().to_string(); }
                let mut rt = tk.encode(&reply, true);
                rt.push(eom);
                peer_scheduled = Some((tick + 6, rt));
                peer_buf.clear();
            } else {
                peer_buf.push(res.emitted[2]);
            }
        }

        let any_act = inputs.iter().any(|x| x.is_some()) || res.emitted.iter().any(|&t| t != sil);
        if any_act || q.iter().any(|x| !x.is_empty()) || int_toks.is_some() || peer_scheduled.is_some() {
            idle_ticks = 0;
        } else {
            idle_ticks += 1;
            if idle_ticks >= 8 { break; }
        }
    }

    let names = ["thinking", "user_output", "agent_msg_output", "tool_calls"];
    for i in 0..4 {
        let bytes: Vec<u8> = out_toks[i].iter().flat_map(|&t| tk.decode_bytes(t)).collect();
        let text = String::from_utf8_lossy(&bytes);
        println!("[{:16}] ({:3} tok): {}", names[i], out_toks[i].len(), text);
    }
    let avg_ms = total_ms / ran_ticks.max(1) as f64;
    eprintln!(
        "[multistream] {} ticks @ {:.1} ticks/s ({:.1} ms/tick) | non-silent KV {} | GPU working {:.1} MiB",
        ran_ticks,
        1000.0 / avg_ms.max(0.01),
        avg_ms,
        ms.kv_ticks.len(),
        ms.mem_bytes() as f64 / (1 << 20) as f64
    );
}

fn run_serve(o: &Opts) {
    let eng = Engine::load(&o.model, 64);
    let tk = Tokenizer::load(&eng.g);
    let temp = if o.temp_set { o.temp } else { 0.4 };
    let path = if std::path::Path::new(&o.adapter).exists() {
        o.adapter.as_str()
    } else {
        "/Users/eris/Documents/Programming/Projects/inkling-multistream/checkpoints/sft_adapter_v3_best.imsa"
    };
    webui::run_server(&eng, tk, path, o.port, o.max_kv, temp, o.seed);
}

fn paged_batch_size(o: &Opts) -> usize {
    let raw = o.batch.split(',').next().unwrap_or("4").parse::<usize>().unwrap_or(4);
    // Default Opts.batch is "64" (for Metal batch); clamp cleanly to ROCm MVB_NT (4).
    let clamped = raw.clamp(1, engine::MVB_NT);
    if std::env::args().any(|a| a == "-b" || a == "--batch") && raw > engine::MVB_NT {
        eprintln!("[inkling] batch-paged/serve-paged: clamping -b {raw} to max_batch={clamped}");
    }
    clamped
}

fn run_batch_paged(o: &Opts) {
    let streams = paged_batch_size(o);
    let kv8 = engine::KV8.load(std::sync::atomic::Ordering::Relaxed);
    let kv4 = engine::KV4.load(std::sync::atomic::Ordering::Relaxed);
    // Reserve VRAM for DSpark weights + draft KV + SpecScratch inside the page-budgeted pool so
    // `serve-paged --dspark` never oversubscribes VRAM while keeping the full model weights budget.
    let extra_reserve_bytes = if !o.dspark_path.is_empty() {
        (478 << 20) + o.ctx * inkling::dspark::DS_KV_TOK_STRIDE
    } else {
        0
    };
    let eng = Engine::load_with_opts(&o.model, LoadOpts {
        max_ctx: o.ctx,
        kv8,
        kv4,
        streams,
        page_budget: Some(PageBudget::from_env()),
        extra_reserve_bytes,
        ..Default::default()
    });
    set_loop_cd(&eng, o);
    let tk = Tokenizer::load(&eng.g);
    let n = if o.n_set { o.n } else { 128 };
    let sample = if o.temp <= 0.0 {
        BatchSample::greedy()
    } else {
        BatchSample { temp: o.temp, top_k: o.top_k, top_p: o.top_p }
    };
    let prompts: Vec<Vec<u32>> = if !o.prompts_file.is_empty() {
        let lines: Vec<String> = std::fs::read_to_string(&o.prompts_file).expect("read prompts file")
            .lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect();
        lines.iter().map(|p| {
            let text = if o.raw { p.clone() } else { first_turn(o, p) };
            tk.encode(&text, true)
        }).collect()
    } else {
        let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt) };
        let toks = tk.encode(&text, true);
        (0..streams).map(|_| toks.clone()).collect()
    };

    let prefix_sharing = !o.independent;
    let chunk_reuse = o.chunk_reuse.unwrap_or(!o.ikv_paths.is_empty());
    let host_cache_mib = o.host_cache_mib.unwrap_or(serve::DEFAULT_HOST_CACHE_MIB);
    let spec = inkling::specdec::SpecCfg::lookup(o.spec_draft).with_loop(o.spec_loop, o.spec_loop_n);
    let mut srv = PagedBatchEngine::new(&eng, streams)
        .with_prefix_sharing(prefix_sharing)
        .with_chunk_reuse(chunk_reuse)
        .with_host_cache_mib(host_cache_mib)
        .with_cpu_offload(o.cpu_offload, 256)
        .with_spec(spec);
    for p in &o.ikv_paths {
        srv.mount_ikv(std::path::Path::new(p))
            .unwrap_or_else(|e| { eprintln!("mount .ikv {p} failed: {e}"); std::process::exit(1); });
    }
    for (i, p) in prompts.into_iter().enumerate() {
        srv.admit(ServeReq {
            prompt: p,
            max_new: n,
            sample,
            seed: o.seed.wrapping_add(i as u64),
            eos: Some(tk.eos),
        }).unwrap_or_else(|e| { eprintln!("admit request {i} rejected: {e}"); std::process::exit(1); });
    }
    let t0 = std::time::Instant::now();
    let outcomes = srv.run();
    let elapsed = t0.elapsed();
    let st = srv.stats();

    if !o.quiet {
        let mut out = std::io::stdout();
        for (i, res) in outcomes.iter().enumerate() {
            println!("=== [{i}] (id={}, prompt={}, cached={}, gen={}) ===",
                     res.id, res.prompt_tokens, res.cached_prefix_tokens, res.tokens.len());
            let mut r = Renderer::new(!o.hide_thinking, o.raw);
            for &t in &res.tokens { if t == tk.eos { break; } r.push(&tk, t, &mut out); }
            r.end(&mut out);
            println!();
        }
    }
    let cpu_note = if st.cpu_demotions > 0 {
        format!(" | cpu offload: {} demote / {} promote / {} tok", st.cpu_demotions, st.cpu_promotions, st.cpu_decode_tokens)
    } else {
        String::new()
    };
    eprintln!(
        "[inkling batch-paged] {} seqs (peak B={}) | prefill {} tok (+{} cached, {} hits) @ {:.1} tok/s | decode {} tok in {} steps @ {:.1} tok/s ({:.2} ms/step) | wall {:.2?} | pages free SWA {}/{} full {}/{}{}",
        outcomes.len(), st.peak_batch,
        st.prompt_tokens, st.cached_prefix_tokens, st.prefix_hits,
        st.prompt_tokens as f64 / st.prompt_time.as_secs_f64().max(1e-9),
        st.gen_tokens, st.decode_steps,
        st.gen_tokens as f64 / st.gen_time.as_secs_f64().max(1e-9),
        st.gen_time.as_secs_f64() * 1e3 / st.decode_steps.max(1) as f64,
        elapsed,
        st.free_swa_pages, st.total_swa_pages, st.free_full_pages, st.total_full_pages,
        cpu_note,
    );
}

fn run_serve_paged_cli(o: &Opts) {
    let streams = paged_batch_size(o);
    let kv8 = engine::KV8.load(std::sync::atomic::Ordering::Relaxed);
    let kv4 = engine::KV4.load(std::sync::atomic::Ordering::Relaxed);
    // Reserve VRAM for DSpark weights + draft KV + SpecScratch inside the page-budgeted pool so
    // `serve-paged --dspark` never oversubscribes VRAM while keeping the full model weights budget.
    let extra_reserve_bytes = if !o.dspark_path.is_empty() {
        (478 << 20) + o.ctx * inkling::dspark::DS_KV_TOK_STRIDE
    } else {
        0
    };
    let eng = Engine::load_with_opts(&o.model, LoadOpts {
        max_ctx: o.ctx,
        kv8,
        kv4,
        streams,
        page_budget: Some(PageBudget::from_env()),
        extra_reserve_bytes,
        ..Default::default()
    });
    set_loop_cd(&eng, o);
    let tk = Tokenizer::load(&eng.g);
    let spec = inkling::specdec::SpecCfg::lookup(o.spec_draft).with_loop(o.spec_loop, o.spec_loop_n);
    let model_id = std::path::Path::new(&o.model)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("inkling-2-mini")
        .to_string();
    let vision = if !o.mmproj.is_empty() {
        Some(std::sync::Arc::new(
            inkling::vision::VisionEncoder::load(&o.mmproj).expect("load --mmproj"),
        ))
    } else {
        None
    };
    let cfg = ServeHttpCfg {
        port: o.port,
        max_batch: streams,
        default_temp: if o.temp_set { o.temp } else { 0.0 },
        default_top_k: o.top_k,
        default_top_p: o.top_p,
        default_effort: o.effort.clone(),
        default_system: o.system.clone(),
        base_seed: o.seed,
        prefix_sharing: !o.independent,
        chunk_reuse: o.chunk_reuse.unwrap_or(!o.independent),
        host_cache_mib: o.host_cache_mib.unwrap_or(serve::DEFAULT_HOST_CACHE_MIB),
        ikv_paths: o.ikv_paths.clone(),
        cpu_offload: o.cpu_offload,
        spec,
        model_id,
        vision,
    };
    serve::run_serve_paged(&eng, tk, cfg);
}

fn run_pack_ikv(o: &Opts) {
    if o.out_path.is_empty() {
        eprintln!("pack-ikv requires --out PATH");
        std::process::exit(2);
    }
    let kv8 = engine::KV8.load(std::sync::atomic::Ordering::Relaxed);
    let kv4 = engine::KV4.load(std::sync::atomic::Ordering::Relaxed);
    let eng = Engine::load_with_opts(&o.model, LoadOpts {
        max_ctx: o.ctx,
        kv8,
        kv4,
        streams: 1,
        page_budget: Some(PageBudget::from_env()),
        ..Default::default()
    });
    set_loop_cd(&eng, o);
    let tk = Tokenizer::load(&eng.g);
    let t0 = std::time::Instant::now();
    let label = if !o.reference.is_empty() { o.reference.as_str() } else { o.out_path.as_str() };
    let hdr = inkling::ikv::pack_ikv(&eng, &tk, &o.prompt, label, o.bos_sink, std::path::Path::new(&o.out_path))
        .unwrap_or_else(|e| { eprintln!("pack-ikv failed: {e}"); std::process::exit(1); });
    let bytes = std::fs::metadata(&o.out_path).map(|m| m.len()).unwrap_or(0);
    println!(
        "[inkling pack-ikv] wrote {} ({:.2} MiB, {} tok, {} full pages, bos_stripped={}, mode={}, {:.2?})",
        o.out_path, bytes as f64 / 1048576.0, hdr.n_tokens, hdr.n_pages, hdr.bos_stripped, hdr.mode.name(), t0.elapsed()
    );
}

fn run_inspect_ikv(o: &Opts) {
    let target = o.ikv_paths.first().map(|s| s.as_str()).unwrap_or(o.out_path.as_str());
    if target.is_empty() {
        eprintln!("inspect-ikv requires --ikv PATH");
        std::process::exit(2);
    }
    let h = inkling::ikv::inspect_ikv(std::path::Path::new(target))
        .unwrap_or_else(|e| { eprintln!("inspect-ikv failed: {e}"); std::process::exit(1); });
    println!(
        "path={} version={} mode={} label={:?} tokens={} pages={} slots={} page_bytes={} bos_stripped={} model_fp=0x{:016x} token_hash=0x{:016x} payload_bytes={}",
        target, h.version, h.mode.name(), h.label, h.n_tokens, h.n_pages, h.n_full, h.page_bytes,
        h.bos_stripped, h.model_fp, h.token_hash, h.payload_bytes()
    );
}
