use inkling::engine::{self, BatchSample, Engine, LoadOpts};
use inkling::logit_dump::softcap;
use inkling::metal;
use inkling::paged::PageBudget;
use inkling::serve::{self, PagedBatchEngine, ServeHttpCfg, ServeReq};
use inkling::sampler::Sampler;
use inkling::session::{Renderer, Session};
use inkling::tokenizer::Tokenizer;

use std::io::{BufRead, Write};

const DEFAULT_MODEL: &str = "/models/Inkling-2-Mini-AD-IQ4_XS.gguf";

const USAGE: &str = "inkling - a hand-fused ROCm/HIP inference engine for Thinking Machines Inkling 2 Mini

usage: inkling <command> [options]

commands:
  chat              interactive multi-turn chat (KV cache reused across turns)
  run -p TEXT       one prompt, streamed
  batch-paged       ROCm paged multi-stream batch generation (-b N, -p TEXT or --prompts FILE)
  serve-paged       ROCm paged multi-stream HTTP/SSE server (--port N, -b N)
  pack-ikv          compile a text/file into a BOS-stripped .ikv KV cartridge (-f FILE --out PATH)
  inspect-ikv       inspect header metadata of an .ikv KV cartridge (--ikv PATH)
  mmproj-encode     encode an image via CPU ViT to .npy + JSON sidecar (--mmproj M --image X --out E.npy)
  probe             capture per-exec activations to .npy + meta.json (--probe-spec S --prompt P -n N --out DIR)
  steer             quick one-off direction steering sweep (--dir D.npy --execs E --alpha A [--think-only] [--base-q Q])
  info              load the model and print the type census + weight placement plan (no step)
  bench             greedy prefill + decode benchmark
  check --ref P     compare logits against a llama.cpp reference dump (tools/ref_logits)
  kld --ref P       prefill next-token KL vs P.kld (writes it if absent; honors --qualia, --special)
  loopkv-sweep      1-load per-layer INK_LOOP_KV causal KLD ablation (-f FILE [--out JSON] [--kivi72|--kivi64|--kv8|--fp16-kv])
  kv-atlas          1-load per-slot SWA window (1024->128) & KV quant (kv8/4/3/2) Atlas (-f FILE [--out JSON])
  gate              run the 4-prompt quality gate against ref/ baselines
  swarm-fit         fit the latent-step projection W_a from the GGUF (--out PATH [--rho R] [--threads N])
  swarm-rollout     one agent's latent rollout, all three injection arms (--wa PATH -p TEXT --steps N)
  swarm             N-agent latent swarm + bus + summarizer (--agents N --steps N --wa PATH --aperture near|far)
  swarm-gain        bus page-duplication sweep R=1,2,4 (same flags as swarm)

options:
  -m, --model PATH  GGUF file (default: /models/Inkling-2-Mini-AD-IQ4_XS.gguf)
  --port N          HTTP port for serve-paged (default 8090)
  -p, --prompt TEXT prompt text (run/bench/batch-paged)  -f FILE  read the prompt from a file
  --prompts FILE    file with one prompt per line (batch-paged independent mode)
  -b, --batch N     max concurrent streams for batch-paged/serve-paged (1..=64, default 4)
  --independent     disable prefix sharing across streams (batch-paged/serve-paged)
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
  --kv-disk         keep only half of the K/V cache in memory while generating (single-stream run/chat)
  --kv-host         offload paged full-attention K/V pool to zero-copy pinned Host RAM (0 B VRAM for full KV; SWA stays in VRAM)
  --kv-host-mib N   pinned Host-RAM budget in MiB for --kv-host in batch-paged/serve-paged (default 2048)
  --kv-host-cache-pages N  VRAM hot-page cache lines per full slot for --kv-host --sparse-topk (0 = off, default auto)
  --weight-stream-layers N spill at least N outer MoE layers (0..6, 18..24) to Host RAM for async SDMA weight streaming (0 = auto)
  --kv-cache-save P persist the paged K/V cache (full-attention pages + tokens + conv seam) to P after prefill
  --kv-cache-load P restore a persisted paged K/V cache from P (exact full-slot paste + SWA bounded replay or SCR)
  --swa-replay N    SWA bounded replay window in tokens on --kv-cache-load (default 1024; 0 = exact paste if SWA saved)
  --kv-cache-exact  also persist SWA pages when saving (--kv-cache-save) for zero-replay exact paste
  --scr-repair W    SCR repair window W tokens at seams when --kv-cache-load prompt differs (default 3)
  --scr-max-spans K max relocated spans for SCR (default 6)
  --kv8             8-bit K/V cache (lossy; opt-out of default --kivi72)
  --kivi64          Polarity-Flipped LS-KIVI-64 all-48 (32 KiB/page, 64 B/row avg: SWA K3/V4, Full K4/V3; implies paged)
  --kivi72          LS-KIVI-72 all-48 (36 KiB/page, 72 B/row: K4/V4 on all 48 slots; default for run/chat/serve-paged/batch-paged/pack-ikv)
  --swa-kivi64      PF-KIVI64 (K3/V4, 64 B/row) on SWA slots only (composes with any Full KV format)
  --swa-kivi72      LS-KIVI72 (K4/V4, 72 B/row) on SWA slots only (composes with any Full KV format)
  --swa-window N    active SWA sliding window in tokens (128..=1024, multiple of 32, default 1024)
  --fp16-kv         full 16-bit K/V cache (opt-out of default --kivi72)
  --sparse-topk K   paged sparse full-attention: attend top-K Platonic E8-scored far pages + sink + recent (interacts with --kv-disk)
  --sparse-prefetch-k K wide read-ahead cutoff: top-K is attended; the extra ranked pages are prefetched, not read by attention
  --sparse-recent R always-kept trailing recent full-attention pages for --sparse-topk (default 32 = the 1024-token relative-bias horizon)
  --spec-lookup     lossless prompt/n-gram lookup speculative decoding on paged KV (implies paged KV)
  --spec-draft D    max draft tokens per speculative verify step (1..=7, default 3 when --spec-lookup is set)
  --spec-loop       zero-VRAM 1-pass loop-skipping self-speculation (drafts via Pass 2 KV slots without loopcd, verifies full model)
  --spec-loop-n K   draft tokens per --spec-loop round (1..=7, default 3)
  --spec-loop-mode M  --spec-loop draft path: l2t (1-pass Pass 2 KV, default), l02 (Loop 0 -> Loop 2), or l0 (Loop 0 -> Tail)
  --dspark PATH     load Inkling-2-Mini native DSpark block-8 drafter GGUF for lossless speculative decoding (implies paged KV)
  --dspark-n D      max draft tokens per DSpark round (1..=7, default 5 with adaptive K)
  --qualia PATH     apply a .qualia (QUALIA02) weight/PB/gated-bias cartridge at load time (non-destructive)
  --mmproj PATH     load Inkling-2-Mini inkling2v vision projector GGUF into Host RAM (0 MB VRAM, CPU AVX2)
  --image PATH      attach image file/URL/data-URL to `run` / `mmproj-encode` prompt (repeatable)
  --embd-override P mount a [n_tok, E] f32 .npy embedding block at <|content_image|> positions (no tok_norm)
  --scores          with `routes --ref out.jsonl`, dump per-exec 128-expert router logits & biases as JSONL
  --probe-spec PATH JSON tap spec for `probe` (keys: taps, execs)
  --dir PATH        direction .npy ([E] or [48, E] f32) for `steer`
  --execs CSV       comma-separated exec indices (0..47) for `steer`
  --alpha F         steering scale multiplier for `steer` (default 0.06)
  --think-only      gate `steer` biases to <|content_thinking|> tokens
  --base-q PATH     optional base .qualia cartridge to merge before `steer` biases
  --cpu-offload     dynamic CPU<->GPU decode demotion during long prefills + auto-promotion back to GPU (batch-paged/serve-paged)
  --ikv PATH        mount an .ikv cartridge or directory of .ikv files (repeatable; 0 GPU VRAM until hit)
  --out PATH        output path for pack-ikv
  --pack-list FILE  batch pack-ikv manifest (one `src_path<TAB>out_path` per line, single model load)
  --bos-sink N      throwaway BOS length: chat opening + pad_token() filler (default 32 = 1-page strip; 0 = pos-0 exact)
  --no-swa-seam     omit trailing SWA + 3-tap conv seam in pack-ikv (tiny NoPE-only cartridge)
  --squads          pack cold full-attention pages into per-head NoPE Semantic Squads in pack-ikv
  --chunk-reuse     enable cross-user arbitrary-offset NoPE chunk reuse (default on in serve-paged)
  --no-chunk-reuse  disable cross-user NoPE chunk reuse
  --stitch-pad      pad gaps before page-sized stitched .ikv spans with pad_token() to 32-tok page boundaries (zero KIVI reloc)
  --prefill-fast    opt-in fast prefill: MoE top-6 + 256-tok SWA outside trailing 512-tok exact tail (~1.18x)
  --host-cache-mib N Host-RAM spill cache budget in MiB for evicted GPU KV pages (default 6144; 0 = off)
  --raw             do not apply the chat template; print special tokens
  --logits-dump P   write every generated step's next-token distribution to P (jsonl: pos, tok,
                    lp, lse, entropy, top-k log-probs, engine stream `seq`); every generate and
                    serve-paged path, --logits-k K sets how many are kept (default 32, max 64)
  --special         kld: keep special tokens in a corpus line (chat-templated corpora)
  --min-tokens N    kld: drop a corpus line shorter than N tokens (default 33)
  --min-chars N     kld: drop a corpus line shorter than N chars (default 64)";

struct Opts {
    model: String, prompt: String, n: usize, ctx: usize, raw: bool, effort: String, reference: String, quiet: bool, stop: usize,
    system: String, temp: f32, top_p: f32, top_k: usize, seed: u64, hide_thinking: bool, n_set: bool,
    batch: String, prompts_file: String, independent: bool,
    port: u16, temp_set: bool,
    loop_cd: f32, loop_cd_pass: usize,
    kv_cache_save: String, kv_cache_load: String, swa_replay: usize, kv_cache_exact: bool,
    scr_repair: usize, scr_max_spans: usize,
    spec_draft: usize, spec_loop: inkling::specdec::SpecLoopMode, spec_loop_n: usize,
    dspark_path: String, dspark_n: usize, qualia_path: String, mmproj: String, images: Vec<String>, cpu_offload: bool,
    embd_override: String, scores: bool, probe_spec: String, special: bool,
    min_tokens: usize, min_chars: usize,
    steer_dir: String, steer_execs: String, steer_alpha: f32, steer_think_only: bool, base_q: String,
    ikv_paths: Vec<String>, out_path: String, pack_list: String, bos_sink: usize, no_swa_seam: bool, ikv_squads: bool,
    chunk_reuse: Option<bool>, stitch_pad: bool, host_cache_mib: Option<usize>, prefill_fast: bool,
    swarm_agents: usize, swarm_steps: usize, swarm_inject: String, swarm_aperture: String,
    swarm_k: usize, swarm_gain: usize, wa_path: String, swarm_control: bool,
    swarm_threads: usize, swarm_rho: f64, swarm_vocab: usize, swarm_holdout: usize, swarm_no_bus: bool,
    swarm_mode: String, swarm_select: String, bus_mode: String, no_relbias: bool, text_summary: bool,
    bus_publish: String, bus_compare: bool, agent_context: String,
    swarm_chat: bool, reader_prompt: String, soft_topk: usize, soft_temp: f32, soft_target: f32, blend: f32,
    reader_prompt_file: String, context_file: String, assistant_prefix: String,
    logits_dump: String, logits_k: usize,
}

fn parse() -> (String, Opts) {
    let mut args = std::env::args().skip(1);
    let cmd = args.next().unwrap_or_else(|| "help".into());
    let mut o = Opts { model: DEFAULT_MODEL.into(), prompt: "Write a haiku about the ocean.".into(), n: 2048, ctx: 16384,
                       raw: false, effort: "high".into(), reference: String::new(), quiet: false, stop: 1, system: String::new(),
                       temp: 1.0, top_p: 0.95, top_k: 64, seed: 0, hide_thinking: false, n_set: false,
                       batch: "4".into(), prompts_file: String::new(), independent: false,
                       port: 8090, temp_set: false,
                       loop_cd: engine::DEFAULT_LOOP_CD, loop_cd_pass: 0,
                       kv_cache_save: String::new(), kv_cache_load: String::new(), swa_replay: engine::EXT,
                       kv_cache_exact: false, scr_repair: inkling::scr::DEFAULT_REPAIR_W, scr_max_spans: inkling::scr::DEFAULT_MAX_SPANS,
                       spec_draft: 0, spec_loop: inkling::specdec::SpecLoopMode::Off, spec_loop_n: 3,
                       dspark_path: String::new(), dspark_n: 5, qualia_path: String::new(), mmproj: String::new(), images: Vec::new(), cpu_offload: false,
                       embd_override: String::new(), scores: false, probe_spec: String::new(), special: false,
                       min_tokens: 33, min_chars: 64,
                       steer_dir: String::new(), steer_execs: String::new(), steer_alpha: 0.06, steer_think_only: false, base_q: String::new(),
                       ikv_paths: Vec::new(), out_path: String::new(), pack_list: String::new(), bos_sink: inkling::ikv::DEFAULT_BOS_SINK, no_swa_seam: false, ikv_squads: false,
                       chunk_reuse: None, stitch_pad: false, host_cache_mib: None, prefill_fast: false,
                       swarm_agents: 4, swarm_steps: 32, swarm_inject: String::new(), swarm_aperture: "near".into(),
                       swarm_k: 0, swarm_gain: 1, wa_path: String::new(), swarm_control: false,
                       swarm_threads: 0, swarm_rho: 1e-4, swarm_vocab: 0, swarm_holdout: 0, swarm_no_bus: false,
                       swarm_mode: "latent".into(), swarm_select: "fps".into(), bus_mode: "real".into(),
                       no_relbias: false, text_summary: false, bus_publish: "share".into(), bus_compare: false, agent_context: String::new(), swarm_chat: false, reader_prompt: String::new(), soft_topk: 256, soft_temp: 2.0, soft_target: 44.98, blend: 0.0, reader_prompt_file: String::new(), context_file: String::new(), assistant_prefix: String::new(), logits_dump: String::new(), logits_k: 32 };
    let mut kv_explicit = false;
    while let Some(a) = args.next() {
        let mut v = || args.next().unwrap_or_else(|| { eprintln!("missing value for {a}"); std::process::exit(2) });
        match a.as_str() {
            "-m" | "--model" => o.model = v(),
            "--port" => o.port = v().parse().expect("port"),
            "-p" | "--prompt" => o.prompt = v(),
            "-f" | "--file" => o.prompt = std::fs::read_to_string(v()).expect("read prompt file"),
            "--prompts" => o.prompts_file = v(),
            "-b" | "--batch" => o.batch = v(),
            "--independent" => o.independent = true,
            "-n" => { o.n = v().parse().unwrap(); o.n_set = true; }
            "-c" | "--ctx" => o.ctx = v().parse::<usize>().unwrap().div_ceil(64) * 64,
            "--raw" => o.raw = true,
            "--special" => o.special = true,
            "--logits-dump" => o.logits_dump = v(),
            "--logits-k" => o.logits_k = v().parse().unwrap_or(o.logits_k).clamp(1, inkling::logit_dump::MAX_K),
            "--min-tokens" => o.min_tokens = v().parse().expect("--min-tokens N"),
            "--min-chars" => o.min_chars = v().parse().expect("--min-chars N"),
            "--kv8" => {
                engine::KV8.store(true, std::sync::atomic::Ordering::Relaxed);
                engine::KIVI64.store(false, std::sync::atomic::Ordering::Relaxed);
                engine::KIVI72.store(false, std::sync::atomic::Ordering::Relaxed);
                kv_explicit = true;
            }
            "--kivi64" => {
                engine::KIVI64.store(true, std::sync::atomic::Ordering::Relaxed);
                engine::KIVI72.store(false, std::sync::atomic::Ordering::Relaxed);
                engine::SWA_KIVI64.store(false, std::sync::atomic::Ordering::Relaxed);
                engine::SWA_KIVI72.store(false, std::sync::atomic::Ordering::Relaxed);
                engine::KV8.store(false, std::sync::atomic::Ordering::Relaxed);
                kv_explicit = true;
            }
            "--kivi72" => {
                engine::KIVI72.store(true, std::sync::atomic::Ordering::Relaxed);
                engine::KIVI64.store(false, std::sync::atomic::Ordering::Relaxed);
                engine::SWA_KIVI64.store(false, std::sync::atomic::Ordering::Relaxed);
                engine::SWA_KIVI72.store(false, std::sync::atomic::Ordering::Relaxed);
                engine::KV8.store(false, std::sync::atomic::Ordering::Relaxed);
                kv_explicit = true;
            }
            "--swa-kivi64" => {
                engine::SWA_KIVI64.store(true, std::sync::atomic::Ordering::Relaxed);
                engine::SWA_KIVI72.store(false, std::sync::atomic::Ordering::Relaxed);
            }
            "--swa-kivi72" => {
                engine::SWA_KIVI72.store(true, std::sync::atomic::Ordering::Relaxed);
                engine::SWA_KIVI64.store(false, std::sync::atomic::Ordering::Relaxed);
            }
            "--swa-window" => {
                let w = engine::validate_swa_window(v().parse().expect("--swa-window N"));
                engine::SWA_WINDOW.store(w, std::sync::atomic::Ordering::Relaxed);
            }
            "--fp16-kv" => {
                engine::KV8.store(false, std::sync::atomic::Ordering::Relaxed);
                engine::KIVI64.store(false, std::sync::atomic::Ordering::Relaxed);
                engine::KIVI72.store(false, std::sync::atomic::Ordering::Relaxed);
                kv_explicit = true;
            }
            "--sparse-topk" => engine::SPARSE_TOPK.store(v().parse().expect("sparse-topk"), std::sync::atomic::Ordering::Relaxed),
            "--sparse-prefetch-k" => engine::SPARSE_PREFETCH_K.store(v().parse().expect("sparse-prefetch-k"), std::sync::atomic::Ordering::Relaxed),
            "--sparse-recent" => engine::SPARSE_RECENT.store(v().parse::<usize>().expect("sparse-recent").max(1), std::sync::atomic::Ordering::Relaxed),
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
            "--embd-override" => o.embd_override = v(),
            "--scores" => o.scores = true,
            "--probe-spec" => o.probe_spec = v(),
            "--dir" => o.steer_dir = v(),
            "--execs" => o.steer_execs = v(),
            "--alpha" => o.steer_alpha = v().parse().expect("alpha"),
            "--think-only" => o.steer_think_only = true,
            "--base-q" => o.base_q = v(),
            "--cpu-offload" => o.cpu_offload = true,
            "--ikv" => expand_ikv_arg(&v(), &mut o.ikv_paths),
            "--out" => o.out_path = v(),
            "--pack-list" => o.pack_list = v(),
            "--bos-sink" => o.bos_sink = v().parse().expect("bos-sink"),
            "--no-swa-seam" => o.no_swa_seam = true,
            "--squads" => o.ikv_squads = true,
            "--chunk-reuse" => o.chunk_reuse = Some(true),
            "--no-chunk-reuse" => o.chunk_reuse = Some(false),
            "--stitch-pad" => o.stitch_pad = true,
            "--prefill-fast" => o.prefill_fast = true,
            "--host-cache-mib" => o.host_cache_mib = Some(v().parse().expect("host-cache-mib")),
            "--kv-disk" => engine::KV_DISK.store(true, std::sync::atomic::Ordering::Relaxed),
            "--kv-host" => engine::KV_HOST.store(true, std::sync::atomic::Ordering::Relaxed),
            "--kv-host-mib" => {
                engine::KV_HOST.store(true, std::sync::atomic::Ordering::Relaxed);
                engine::KV_HOST_MIB.store(v().parse::<usize>().expect("kv-host-mib"), std::sync::atomic::Ordering::Relaxed);
            }
            "--kv-host-cache-pages" => {
                engine::KV_HOST_CACHE_PAGES.store(v().parse::<isize>().expect("kv-host-cache-pages").max(0), std::sync::atomic::Ordering::Relaxed);
            }
            "--weight-stream-layers" => {
                engine::WEIGHT_STREAM_LAYERS.store(v().parse::<usize>().expect("weight-stream-layers"), std::sync::atomic::Ordering::Relaxed);
            }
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
            "--agents" => o.swarm_agents = v().parse().expect("agents"),
            "--steps" => o.swarm_steps = v().parse().expect("steps"),
            "--inject" => o.swarm_inject = v(),
            "--aperture" => o.swarm_aperture = v(),
            "--novelty-k" => o.swarm_k = v().parse().expect("novelty-k"),
            "--gain" => o.swarm_gain = v().parse().expect("gain"),
            "--wa" => o.wa_path = v(),
            "--control" => o.swarm_control = true,
            "--threads" => o.swarm_threads = v().parse().expect("threads"),
            "--rho" => o.swarm_rho = v().parse().expect("rho"),
            "--vocab" => o.swarm_vocab = v().parse().expect("vocab"),
            "--holdout" => o.swarm_holdout = v().parse().expect("holdout"),
            "--no-bus" => o.swarm_no_bus = true,
            "--agent-mode" => o.swarm_mode = v(),
            "--select" => o.swarm_select = v(),
            "--bus-mode" => o.bus_mode = v(),
            "--no-relbias" => o.no_relbias = true,
            "--text-summary" => o.text_summary = true,
            "--bus-publish" => o.bus_publish = v(),
            "--bus-compare" => o.bus_compare = true,
            "--context" => o.agent_context = v(),
            "--chat" => o.swarm_chat = true,
            "--reader-prompt" => o.reader_prompt = v(),
            "--soft-topk" => o.soft_topk = v().parse().expect("soft-topk"),
            "--soft-temp" => o.soft_temp = v().parse().expect("soft-temp"),
            "--soft-target" => o.soft_target = v().parse().expect("soft-target"),
            "--blend" => o.blend = v().parse().expect("blend"),
            "--reader-prompt-file" => o.reader_prompt_file = v(),
            "--context-file" => o.context_file = v(),
            "--assistant-prefix" => o.assistant_prefix = v(),
            "-h" | "--help" => { println!("{USAGE}"); std::process::exit(0) }
            _ => { eprintln!("unknown option {a}\n\n{USAGE}"); std::process::exit(2) }
        }
    }
    let env_kv = ["INK_KIVI64", "INK_KIVI72"].iter().any(|k| {
        std::env::var(k).ok().as_deref().map_or(false, |v| matches!(v, "1" | "true" | "yes"))
    });
    if !kv_explicit && !env_kv && matches!(cmd.as_str(), "run" | "chat" | "batch-paged" | "serve-paged" | "pack-ikv") {
        engine::KIVI72.store(true, std::sync::atomic::Ordering::Relaxed);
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


/// --loop-cd: loop-wise contrastive decoding on prefill's last token and decode steps (0 disables)
fn set_loop_cd(eng: &Engine, o: &Opts) {
    eng.loop_cd.set(o.loop_cd);
    eng.loop_cd_pass.set(o.loop_cd_pass);
    if o.loop_cd != 0.0 {
        eprintln!("[inkling] --loop-cd {} against pass {}", o.loop_cd, o.loop_cd_pass);
    }
    if o.prefill_fast {
        eng.set_prefill_fast(true);
        eprintln!("[inkling] --prefill-fast enabled (topk=6, swa=256 outside trailing 512-tok exact tail)");
    }
    if !o.qualia_path.is_empty() {
        eng.apply_qualia(&o.qualia_path);
    }
    if !o.dspark_path.is_empty() {
        eng.attach_dspark(&o.dspark_path, o.dspark_n);
    }
}

fn dspark_reserve_bytes(o: &Opts, streams: usize) -> usize {
    if !o.dspark_path.is_empty() {
        let kv_host = engine::KV_HOST.load(std::sync::atomic::Ordering::Relaxed);
        inkling::dspark::dspark_vram_reserve_ex(o.ctx, streams, kv_host)
    } else {
        0
    }
}

fn run(o: &Opts) {
    let _ = inkling::logit_dump::init(&o.logits_dump, o.logits_k);
    let extra_reserve_bytes = dspark_reserve_bytes(o, 1);
    let eng = if extra_reserve_bytes > 0 {
        Engine::load_with_opts(&o.model, LoadOpts {
            max_ctx: o.ctx,
            kv8: engine::KV8.load(std::sync::atomic::Ordering::Relaxed),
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
    } else if !o.embd_override.is_empty() {
        let (shape, flat) = inkling::npy::read_npy_f32(&o.embd_override).unwrap_or_else(|e| {
            eprintln!("error reading --embd-override '{}': {e}", o.embd_override);
            std::process::exit(2);
        });
        assert!(
            shape.len() == 2 && shape[1] == engine::E,
            "--embd-override expected shape [n_tokens, {}], got {shape:?}",
            engine::E
        );
        let n_img = shape[0];
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &v in &flat {
            for b in v.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        eprintln!("[embd-override] loaded {}: [{n_img}, {}] hash={h:016x}", o.embd_override, engine::E);
        let placeholder_tok = tk.encode("<|unused_200054|>", true).first().copied().unwrap_or(0);
        if o.raw {
            toks = tk.encode(&o.prompt, true);
            let img_tok = tk.encode("<|content_image|>", true).first().copied();
            let pos0 = img_tok
                .and_then(|t| toks.iter().position(|&x| x == t).map(|i| i + 1))
                .unwrap_or(0);
            if pos0 + n_img > toks.len() || toks[pos0..pos0 + n_img].iter().any(|&t| t != placeholder_tok) {
                let mut spliced = Vec::with_capacity(toks.len() + n_img);
                spliced.extend_from_slice(&toks[..pos0]);
                spliced.resize(pos0 + n_img, placeholder_tok);
                spliced.extend_from_slice(&toks[pos0..]);
                toks = spliced;
            }
            for i in 0..n_img {
                vision_overrides.push((pos0 + i, flat[i * engine::E..(i + 1) * engine::E].to_vec()));
            }
        } else {
            let mut prefix = String::new();
            if !o.system.is_empty() {
                prefix += &format!("<|message_system|><|content_text|>{}<|end_message|>", o.system);
            }
            prefix += &format!("<|message_system|><|content_text|>Thinking effort level: {}<|end_message|>", effort_str(&o.effort));
            toks.extend(tk.encode(&prefix, true));
            toks.extend(tk.encode("<|message_user|><|content_image|>", true));
            let pos0 = toks.len();
            toks.resize(pos0 + n_img, placeholder_tok);
            for i in 0..n_img {
                vision_overrides.push((pos0 + i, flat[i * engine::E..(i + 1) * engine::E].to_vec()));
            }
            toks.extend(tk.encode("<|end_message|>", true));
            toks.extend(tk.encode(&format!("<|message_user|><|content_text|>{}<|end_message|>", o.prompt), true));
        }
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
    inkling::logit_dump::finish();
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
    let paged = engine::env_flag("INK_PAGED_KV");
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
    let _ = inkling::logit_dump::init(&o.logits_dump, o.logits_k);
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
    let tag = match (eng.full_fmt, eng.swa_fmt) {
        (inkling::kivi::KvFmt::Kivi64, inkling::kivi::KvFmt::Kivi64) => " [kivi64]",
        (inkling::kivi::KvFmt::Kivi72, inkling::kivi::KvFmt::Kivi72) => " [kivi72]",
        (inkling::kivi::KvFmt::Kivi72, inkling::kivi::KvFmt::Kivi64) => " [kivi72-full+kivi64-swa]",
        (inkling::kivi::KvFmt::Kivi64, inkling::kivi::KvFmt::Kivi72) => " [kivi64-full+kivi72-swa]",
        (inkling::kivi::KvFmt::Kv8, inkling::kivi::KvFmt::Kivi64) => " [kv8-full+kivi64-swa]",
        (inkling::kivi::KvFmt::Fp16, inkling::kivi::KvFmt::Kivi64) => " [fp16-full+kivi64-swa]",
        (inkling::kivi::KvFmt::Kv8, inkling::kivi::KvFmt::Kivi72) => " [kv8-full+kivi72-swa]",
        (inkling::kivi::KvFmt::Fp16, inkling::kivi::KvFmt::Kivi72) => " [fp16-full+kivi72-swa]",
        (inkling::kivi::KvFmt::Kv8, _) => " [kv8]",
        _ => "",
    };
    if eng.tier_on() {
        let sp = if eng.sparse_on() {
            let (rp, sp) = eng.sparse_disk_stats();
            let pct = 100.0 * sp as f64 / (rp + sp).max(1) as f64;
            format!(", sparse disk {rp} read / {sp} skipped ({pct:.0}%)")
        } else { String::new() };
        format!("K/V cache{tag} {:.0} MiB in memory + {:.0} MiB on disk (all in memory: {:.0} MiB{sp})", mib(eng.mem().0), mib(eng.kv_disk_bytes(n)), mib(eng.kv_exact_bytes(n)))
    } else if eng.kv_host {
        let mut parts: Vec<String> = Vec::new();
        if eng.sparse_summary_bytes() > 0 {
            parts.push(format!("{:.0} MiB E8+Stein", mib(eng.sparse_summary_bytes())));
        }
        if eng.hot_cache_bytes() > 0 {
            let (hits, misses, pf) = eng.hot_cache_stats();
            let tot = hits + misses;
            if tot > 0 {
                let pct = 100.0 * hits as f64 / tot as f64;
                let pf_s = if pf > 0 { format!(", {pf} pf") } else { String::new() };
                parts.push(format!("{:.0} MiB hot-cache {pct:.0}% hit{pf_s}", mib(eng.hot_cache_bytes())));
            } else {
                parts.push(format!("{:.0} MiB hot-cache", mib(eng.hot_cache_bytes())));
            }
        }
        let q = if parts.is_empty() { String::new() } else { format!(" incl. {}", parts.join(" + ")) };
        format!("K/V cache{tag} {:.0} MiB VRAM{q} + {:.0} MiB Host RAM", mib(eng.mem().0), mib(eng.kv_host_bytes()))
    } else {
        let q = if eng.sparse_summary_bytes() > 0 {
            format!(" (incl. {:.0} MiB E8+Stein)", mib(eng.sparse_summary_bytes()))
        } else {
            String::new()
        };
        format!("K/V cache{tag} {:.0} MiB{q}", mib(eng.mem().0))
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
    if !o.qualia_path.is_empty() {
        eng.apply_qualia(&o.qualia_path);   // zero-decode KL of a cartridge against the base dump
    }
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
        if l.len() < o.min_chars { continue; }
        let mut t = tk.encode(l, o.special);
        if t.len() < o.min_tokens { continue; }
        let cap = (o.ctx - 8).min(4096);
        if t.len() > cap { t.truncate(cap); }
        total += t.len();
        docs.push(t);
    }
    let nv = eng.n_vocab;
    let chunk = eng.chunk;
    let writing = !o.reference.is_empty() && !std::path::Path::new(&format!("{}.kld", o.reference)).exists();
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

fn loopkv_sweep(o: &Opts) {
    use engine::{LoopKv, LoopKvPlan, LOOP_END, LOOP_START};
    std::env::set_var("INK_PAGED_KV", "1");
    std::env::set_var("INK_LOOP_KV", "per_loop");
    let mut eng = Engine::load(&o.model, o.ctx);
    if !o.qualia_path.is_empty() { eng.apply_qualia(&o.qualia_path); }
    let decode_steps: usize = std::env::var("INK_SWEEP_DECODE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    if decode_steps > 0 {
        set_loop_cd(&eng, o);
    } else {
        eng.loop_cd.set(0.0);
    }
    let tk = Tokenizer::load(&eng.g);
    let text = if o.prompt.len() > 1 && std::path::Path::new(&o.prompt).is_file() {
        std::fs::read_to_string(&o.prompt).unwrap()
    } else { o.prompt.clone() };
    let want: usize = if o.n_set { o.n } else { 8192 };
    let chunk = eng.chunk;
    let mut docs: Vec<Vec<u32>> = Vec::new();
    let mut total = 0usize;
    let min_doc_len = if decode_steps > 0 { chunk + decode_steps } else { chunk + 1 };
    for line in text.lines() {
        if total >= want { break; }
        let l = line.trim();
        if l.len() < o.min_chars { continue; }
        let mut t = tk.encode(l, o.special);
        if t.len() < min_doc_len { continue; }
        let cap = (o.ctx - 8).min(4096);
        if t.len() > cap { t.truncate(cap); }
        total += t.len();
        docs.push(t);
    }
    assert!(!docs.is_empty(), "loopkv-sweep needs at least one line >= {min_doc_len} tokens");
    eng.reserve(o.ctx, false);
    eng.ensure_batch(chunk);
    let nv = eng.n_vocab;
    let swa_phys: Vec<bool> = eng.layers.iter().map(|l| l.swa).collect();

    let lse = |v: &[f32]| -> f32 {
        let m = v.iter().cloned().fold(f32::MIN, f32::max);
        m + v.iter().map(|&x| (x - m).exp()).sum::<f32>().ln()
    };
    let argmax = |v: &[f32]| -> usize {
        v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0
    };

    let run_eval = |eng: &Engine, on_logits: &mut dyn FnMut(&[f32])| {
        for doc in &docs {
            eng.reset();
            if decode_steps > 0 {
                let pf_len = doc.len() - decode_steps;
                eng.set_tokens(0, &doc[..pf_len]);
                let mut p0 = 0usize;
                while p0 < pf_len {
                    let t = chunk.min(pf_len - p0);
                    let cb = eng.gpu.cmd();
                    eng.encode_prefill(&cb, p0, t, false, false);
                    cb.commit();
                    cb.waitUntilCompleted();
                    p0 += t;
                }
                for step_i in 0..decode_steps {
                    let pos = pf_len + step_i;
                    eng.set_tokens(pos, &[doc[pos]]);
                    eng.step(pos, true, false).waitUntilCompleted();
                    on_logits(eng.logits());
                }
            } else {
                eng.set_tokens(0, doc);
                let mut p0 = 0usize;
                while p0 < doc.len() {
                    let t = chunk.min(doc.len() - p0);
                    let want_lg = p0 > 0 && (p0 + t == doc.len() || t == chunk);
                    let cb = eng.gpu.cmd();
                    eng.encode_prefill(&cb, p0, t, want_lg, false);
                    cb.commit();
                    cb.waitUntilCompleted();
                    if want_lg { on_logits(eng.logits()); }
                    p0 += t;
                }
            }
        }
    };

    // 1. Load external fp16 reference from --ref P.kld if it exists, or capture per_loop baseline (and write P.kld if --ref given).
    let ref_path = if !o.reference.is_empty() { Some(format!("{}.kld", o.reference)) } else { None };
    let mut refs: Vec<(Vec<f32>, f32, usize)> = Vec::new();
    if let Some(rp) = ref_path.as_ref().filter(|p| std::path::Path::new(p).exists()) {
        let raw = std::fs::read(rp).expect("read --ref .kld");
        assert!(raw.len() % (nv * 4) == 0 && !raw.is_empty(), "bad .kld size {}", raw.len());
        for ch in raw.chunks_exact(nv * 4) {
            let lg: Vec<f32> = ch.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            let l = lse(&lg);
            let am = argmax(&lg);
            refs.push((lg, l, am));
        }
        eprintln!("[loopkv-sweep] loaded {} reference positions from {rp}", refs.len());
    } else {
        run_eval(&eng, &mut |raw_lg| {
            let lg: Vec<f32> = raw_lg.iter().map(|&x| softcap(x, eng.softcap)).collect();
            let l = lse(&lg);
            let am = argmax(&lg);
            refs.push((lg, l, am));
        });
        if let Some(rp) = ref_path.as_ref() {
            let mut f = std::io::BufWriter::new(std::fs::File::create(rp).expect("create --ref .kld"));
            for (lg, _, _) in &refs {
                for &x in lg { f.write_all(&x.to_le_bytes()).unwrap(); }
            }
            f.flush().unwrap();
            eprintln!("[loopkv-sweep] wrote {} reference positions to {rp}", refs.len());
        }
    }
    let npos = refs.len();
    eprintln!(
        "[loopkv-sweep] {} docs ({total} tok), {npos} eval positions (mode={}, chunk={chunk}, cd={:.2}, full={:?}, swa={:?})",
        docs.len(), if decode_steps > 0 { format!("decode({decode_steps}/doc)") } else { "prefill".into() },
        eng.loop_cd.get(), eng.full_fmt, eng.swa_fmt
    );

    // 2. Build sweep plan list (INK_SWEEP_PLANS="spec1|spec2|..." overrides default full battery)
    let mut plans: Vec<(String, LoopKvPlan)> = Vec::new();
    if let Ok(raw) = std::env::var("INK_SWEEP_PLANS") {
        for s in raw.split('|').map(str::trim).filter(|s| !s.is_empty()) {
            let p = LoopKvPlan::parse(s).unwrap_or_else(|e| panic!("INK_SWEEP_PLANS {s:?}: {e}"));
            plans.push((s.to_string(), p));
        }
    } else {
        for name in ["l02", "p12", "l12", "l01", "first", "mid", "last", "l02r", "l02f", "no_swa"] {
            plans.push((format!("preset:{name}"), LoopKvPlan::parse(name).unwrap()));
        }
        for mode in [LoopKv::L02, LoopKv::P12, LoopKv::L12, LoopKv::L01, LoopKv::Mid, LoopKv::Last] {
            for ip in LOOP_START..LOOP_END {
                let mut arr = [LoopKv::PerLoop; engine::N_LOOP_LAYERS];
                arr[ip - LOOP_START] = mode;
                let kind = if swa_phys[ip] { "SWA" } else { "FULL" };
                plans.push((format!("only:{}:L{ip:02}({kind})", mode.name()), LoopKvPlan(arr)));
            }
        }
    }

    println!("{:<28} {:>9} {:>10} {:>10} {:>10} {:>8}  spec",
             "label", "rows(S+F)", "KLD(r||o)", "KLD(o||r)", "worst", "argmax");
    let mut json_rows: Vec<String> = Vec::new();
    let mut lg = vec![0f32; nv];
    for (label, plan) in &plans {
        eng.set_loop_kv_probe(*plan);
        let (_, _, n_swa, n_full) = engine::kv_slot_layout(&swa_phys, *plan);
        let (mut kld_ab, mut kld_ba, mut worst) = (0f64, 0f64, 0f64);
        let mut agree = 0usize;
        let mut idx = 0usize;
        run_eval(&eng, &mut |raw_lg| {
            for (i, &x) in raw_lg.iter().enumerate() { lg[i] = softcap(x, eng.softcap); }
            let (ref ra, la, am_r) = refs[idx];
            let lb = lse(&lg);
            if argmax(&lg) == am_r { agree += 1; }
            let (mut ab, mut ba) = (0f64, 0f64);
            for i in 0..nv {
                let (pa, pb) = (ra[i], lg[i]);
                let xa = (pa - la).exp();
                let xb = (pb - lb).exp();
                if xa > 0.0 { ab += (xa as f64) * ((pa - la) - (pb - lb)) as f64; }
                if xb > 0.0 { ba += (xb as f64) * ((pb - lb) - (pa - la)) as f64; }
            }
            kld_ab += ab;
            kld_ba += ba;
            if ab > worst { worst = ab; }
            idx += 1;
        });
        assert_eq!(idx, npos, "eval position count mismatch");
        let ab_m = kld_ab / npos as f64;
        let ba_m = kld_ba / npos as f64;
        let spec = plan.describe();
        println!(
            "{:<28} {:>2}({:>2}+{:>1}) {:>10.6} {:>10.6} {:>10.6} {:>3}/{:<4} {}",
            label, n_swa + n_full, n_swa, n_full, ab_m, ba_m, worst, agree, npos, spec
        );
        json_rows.push(format!(
            "  {{\"label\":{:?},\"spec\":{:?},\"n_swa\":{},\"n_full\":{},\"kld_ref_ours\":{:.8},\"kld_ours_ref\":{:.8},\"worst\":{:.8},\"agree\":{},\"npos\":{}}}",
            label, spec, n_swa, n_full, ab_m, ba_m, worst, agree, npos
        ));
    }
    if !o.out_path.is_empty() {
        let js = format!("{{\n\"docs\":{},\"tokens\":{},\"npos\":{},\"chunk\":{},\"decode_steps\":{},\"loop_cd\":{:.3},\"full_fmt\":\"{:?}\",\"swa_fmt\":\"{:?}\",\"kv8\":{},\n\"results\":[\n{}\n]\n}}\n",
                         docs.len(), total, npos, chunk, decode_steps, eng.loop_cd.get(), eng.full_fmt, eng.swa_fmt, eng.kv8, json_rows.join(",\n"));
        std::fs::write(&o.out_path, js).unwrap();
        eprintln!("[loopkv-sweep] wrote {}", o.out_path);
    }
}

fn kv_atlas(o: &Opts) {
    use engine::{slot_of, EXT, LOOP_END, LOOP_START, N_PHYS, N_SLOT};
    std::env::set_var("INK_PAGED_KV", "1");
    std::env::set_var("INK_LOOP_KV", "per_loop");
    engine::KIVI64.store(false, std::sync::atomic::Ordering::Relaxed);
    engine::KIVI72.store(false, std::sync::atomic::Ordering::Relaxed);
    engine::SWA_KIVI64.store(false, std::sync::atomic::Ordering::Relaxed);
    engine::SWA_KIVI72.store(false, std::sync::atomic::Ordering::Relaxed);
    engine::KV8.store(false, std::sync::atomic::Ordering::Relaxed);
    engine::SWA_WINDOW.store(EXT, std::sync::atomic::Ordering::Relaxed);
    let mut eng = Engine::load(&o.model, o.ctx);
    if !o.qualia_path.is_empty() { eng.apply_qualia(&o.qualia_path); }
    set_loop_cd(&eng, o);
    let decode_steps: usize = std::env::var("INK_SWEEP_DECODE").ok().and_then(|s| s.parse().ok()).unwrap_or(32);
    let mode = std::env::var("INK_ATLAS_MODE").unwrap_or_else(|_| "swa".into());
    let tk = Tokenizer::load(&eng.g);
    let text = if o.prompt.len() > 1 && std::path::Path::new(&o.prompt).is_file() {
        std::fs::read_to_string(&o.prompt).unwrap()
    } else { o.prompt.clone() };
    let want: usize = if o.n_set { o.n } else { 3200 };
    let chunk = eng.chunk;
    let mut docs: Vec<Vec<u32>> = Vec::new();
    let mut total = 0usize;
    let min_doc_len = (EXT + decode_steps + 64).min(o.ctx - 16);
    for line in text.lines() {
        if total >= want { break; }
        let l = line.trim();
        if l.len() < o.min_chars { continue; }
        let mut t = tk.encode(l, o.special);
        if t.len() < min_doc_len { continue; }
        let cap = (o.ctx - 8).min(1600);
        if t.len() > cap { t.truncate(cap); }
        total += t.len();
        docs.push(t);
    }
    assert!(!docs.is_empty(), "kv-atlas needs at least one line >= {min_doc_len} tokens (so SWA-1024 is full)");
    eng.reserve(o.ctx, false);
    eng.ensure_batch(chunk);
    let nv = eng.n_vocab;
    let swa_phys: Vec<bool> = eng.layers.iter().map(|l| l.swa).collect();

    let exec_slots: Vec<(String, usize, bool)> = {
        let mut v = Vec::with_capacity(N_SLOT);
        for ip in 0..LOOP_START {
            v.push((format!("Pre:L{ip:02}({})", if swa_phys[ip] { "SWA" } else { "FULL" }), ip, swa_phys[ip]));
        }
        for pass in 0..3 {
            for ip in LOOP_START..LOOP_END {
                v.push((format!("P{pass}:L{ip:02}({})", if swa_phys[ip] { "SWA" } else { "FULL" }), slot_of(pass, ip), swa_phys[ip]));
            }
        }
        for ip in LOOP_END..N_PHYS {
            v.push((format!("Tail:L{ip:02}({})", if swa_phys[ip] { "SWA" } else { "FULL" }), ip, swa_phys[ip]));
        }
        v
    };

    let lse = |v: &[f32]| -> f32 {
        let m = v.iter().cloned().fold(f32::MIN, f32::max);
        m + v.iter().map(|&x| (x - m).exp()).sum::<f32>().ln()
    };
    let argmax = |v: &[f32]| -> usize {
        v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0
    };
    let run_eval = |eng: &Engine, on_logits: &mut dyn FnMut(&[f32])| {
        for doc in &docs {
            eng.reset();
            let pf_len = doc.len() - decode_steps;
            eng.set_tokens(0, &doc[..pf_len]);
            let mut p0 = 0usize;
            while p0 < pf_len {
                let t = chunk.min(pf_len - p0);
                let cb = eng.gpu.cmd();
                eng.encode_prefill(&cb, p0, t, false, false);
                cb.commit();
                cb.waitUntilCompleted();
                p0 += t;
            }
            for step_i in 0..decode_steps {
                let pos = pf_len + step_i;
                eng.set_tokens(pos, &[doc[pos]]);
                eng.step(pos, true, false).waitUntilCompleted();
                on_logits(eng.logits());
            }
        }
    };

    // Capture fp16 full-window (1024) baseline in RAM
    let mut refs: Vec<(Vec<f32>, f32, usize)> = Vec::new();
    run_eval(&eng, &mut |raw_lg| {
        let lg: Vec<f32> = raw_lg.iter().map(|&x| softcap(x, eng.softcap)).collect();
        let l = lse(&lg);
        let am = argmax(&lg);
        refs.push((lg, l, am));
    });
    let npos = refs.len();
    eprintln!(
        "[kv-atlas:{mode}] {} docs ({total} tok), {npos} decode positions (cd={:.2})",
        docs.len(), eng.loop_cd.get()
    );

    type Cfg = (String, String, String, String, [u32; N_SLOT], [(u8, u8); N_SLOT]);
    let mut cfgs: Vec<Cfg> = Vec::new();
    let base_win = [EXT as u32; N_SLOT];
    let base_q = [(0u8, 0u8); N_SLOT];

    let slots_in = |pred: &dyn Fn(usize, usize, bool) -> bool| -> Vec<usize> {
        let mut out = Vec::new();
        for ip in 0..LOOP_START { if pred(0, ip, swa_phys[ip]) { out.push(ip); } }
        for pass in 0..3 {
            for ip in LOOP_START..LOOP_END { if pred(pass, ip, swa_phys[ip]) { out.push(slot_of(pass, ip)); } }
        }
        for ip in LOOP_END..N_PHYS { if pred(3, ip, swa_phys[ip]) { out.push(ip); } }
        out
    };

    if mode == "swa" {
        let groups: Vec<(&str, Vec<usize>)> = vec![
            ("all_swa(40)", slots_in(&|_, _, s| s)),
            ("pre_swa(5)",  slots_in(&|_, ip, s| s && ip < LOOP_START)),
            ("p0_swa(10)",  slots_in(&|p, ip, s| s && (LOOP_START..LOOP_END).contains(&ip) && p == 0)),
            ("p1_swa(10)",  slots_in(&|p, ip, s| s && (LOOP_START..LOOP_END).contains(&ip) && p == 1)),
            ("p2_swa(10)",  slots_in(&|p, ip, s| s && (LOOP_START..LOOP_END).contains(&ip) && p == 2)),
            ("tail_swa(5)", slots_in(&|_, ip, s| s && ip >= LOOP_END)),
            ("p01_swa(20)", slots_in(&|p, ip, s| s && (LOOP_START..LOOP_END).contains(&ip) && p < 2)),
            ("loop_swa(30)",slots_in(&|_, ip, s| s && (LOOP_START..LOOP_END).contains(&ip))),
        ];
        for &(gname, ref sls) in &groups {
            for w in [512u32, 256, 128] {
                let mut win = base_win;
                for &s in sls { win[s] = w; }
                cfgs.push((format!("grp:{gname}:W{w}"), "per_loop".into(), format!("{gname}:W{w}"), "fp16".into(), win, base_q));
            }
        }
        // Per-slot W=128 sensitivity map across all 40 SWA slots
        for (name, s, is_swa) in &exec_slots {
            if !*is_swa { continue; }
            let mut win = base_win;
            win[*s] = 128;
            cfgs.push((format!("only:{name}:W128"), "per_loop".into(), format!("{name}:W128"), "fp16".into(), win, base_q));
        }
    } else if mode == "quant" {
        let all48 = slots_in(&|_, _, _| true);
        let full8 = slots_in(&|_, _, s| !s);
        let swa40 = slots_in(&|_, _, s| s);
        let pre_swa = slots_in(&|_, ip, s| s && ip < LOOP_START);
        let tail_swa = slots_in(&|_, ip, s| s && ip >= LOOP_END);
        let loop_swa = slots_in(&|_, ip, s| s && (LOOP_START..LOOP_END).contains(&ip));
        let p0_all = slots_in(&|p, ip, _| (LOOP_START..LOOP_END).contains(&ip) && p == 0);
        let p1_all = slots_in(&|p, ip, _| (LOOP_START..LOOP_END).contains(&ip) && p == 1);
        let p2_all = slots_in(&|p, ip, _| (LOOP_START..LOOP_END).contains(&ip) && p == 2);
        let pre_all = slots_in(&|_, ip, _| ip < LOOP_START);
        let tail_all = slots_in(&|_, ip, _| ip >= LOOP_END);

        let mut add_q = |label: String, sls: &[usize], kb: u8, vb: u8| {
            let mut q = base_q;
            for &s in sls { q[s] = (kb, vb); }
            cfgs.push((label.clone(), "per_loop".into(), "w1024".into(), label, base_win, q));
        };
        for b in [8u8, 4, 3, 2] {
            add_q(format!("all48:kv{b}"), &all48, b, b);
            add_q(format!("full8:kv{b}"), &full8, b, b);
            add_q(format!("swa40:kv{b}"), &swa40, b, b);
        }
        // Asymmetric K vs V sensitivity on FULL and SWA
        for (kb, vb) in [(4u8, 3u8), (4, 2), (3, 4), (2, 4), (8, 4), (4, 8)] {
            add_q(format!("full8:k{kb}_v{vb}"), &full8, kb, vb);
            add_q(format!("swa40:k{kb}_v{vb}"), &swa40, kb, vb);
        }
        // Per-pass sensitivity at kv4 / kv3 / kv2
        for (pname, sls) in [("pre", &pre_all), ("p0", &p0_all), ("p1", &p1_all), ("p2", &p2_all), ("tail", &tail_all)] {
            for b in [4u8, 3, 2] {
                add_q(format!("pass:{pname}:kv{b}"), sls, b, b);
            }
        }
        // Per-slot kv3 map across ALL 48 slots (exposes every single quantization-sensitive layer!)
        for (name, s, _) in &exec_slots {
            add_q(format!("only:{name}:kv3"), &[*s], 3, 3);
        }
        drop(add_q);
        // Practical production hybrid combos!
        {
            let mut q = base_q;
            for &s in &full8 { q[s] = (4, 4); }
            for &s in &swa40 { q[s] = (8, 8); }
            cfgs.push(("combo:full4_swa8(prod)".into(), "per_loop".into(), "w1024".into(), "full4_swa8".into(), base_win, q));
        }
        {
            let mut q = base_q;
            for &s in &full8 { q[s] = (4, 4); }
            for &s in &loop_swa { q[s] = (4, 4); }
            for &s in &pre_swa { q[s] = (8, 8); }
            for &s in &tail_swa { q[s] = (8, 8); }
            cfgs.push(("combo:full4_loopswa4_pt8".into(), "per_loop".into(), "w1024".into(), "full4_loopswa4_pt8".into(), base_win, q));
        }
        {
            let mut q = base_q;
            for &s in &full8 { q[s] = (4, 4); }
            for &s in &loop_swa { q[s] = (3, 3); }
            for &s in &pre_swa { q[s] = (8, 8); }
            for &s in &tail_swa { q[s] = (8, 8); }
            cfgs.push(("combo:full4_loopswa3_pt8".into(), "per_loop".into(), "w1024".into(), "full4_loopswa3_pt8".into(), base_win, q));
        }
        {
            let mut q = base_q;
            for &s in &full8 { q[s] = (3, 3); }
            for &s in &swa40 { q[s] = (4, 4); }
            cfgs.push(("combo:full3_swa4".into(), "per_loop".into(), "w1024".into(), "full3_swa4".into(), base_win, q));
        }
    } else if mode == "joint" {
        // Joint Loop-KV x SWA-Atlas (W >= 128) x Quantization atlas in ONE load!
        // Build named SWA window profiles (all >= 128 per literature floor).
        let build_win = |f: &dyn Fn(usize, usize) -> u32| -> [u32; N_SLOT] {
            let mut w = base_win;
            for ip in 0..LOOP_START { if swa_phys[ip] { w[ip] = f(0, ip); } }
            for pass in 0..3 {
                for ip in LOOP_START..LOOP_END {
                    if swa_phys[ip] { w[slot_of(pass, ip)] = f(pass + 1, ip); }
                }
            }
            for ip in LOOP_END..N_PHYS { if swa_phys[ip] { w[ip] = f(4, ip); } }
            w
        };
        // stage: 0=Pre, 1=P0, 2=P1, 3=P2, 4=Tail
        let swa_profiles: Vec<(&str, [u32; N_SLOT])> = vec![
            ("w1024",      base_win),
            ("taper_mild", build_win(&|st, _| match st { 0 => 1024, 1 | 2 => 512, 3 => 256, _ => 128 })),
            ("taper_med",  build_win(&|st, _| match st { 0 | 1 => 512, 2 => 256, _ => 128 })),
            ("taper_grad", build_win(&|st, ip| match st {
                0 => if ip <= 3 { 512 } else { 256 },
                1 => if ip <= 8 { 512 } else { 256 },
                2 => 256,
                _ => 128,
            })),
            ("taper_agg",  build_win(&|st, _| match st { 0 => 512, 1 => 256, _ => 128 })),
            ("w512",       build_win(&|_, _| 512)),
            ("w256",       build_win(&|_, _| 256)),
            ("w128",       build_win(&|_, _| 128)),
        ];

        let build_q = |f: &dyn Fn(usize, usize, bool) -> (u8, u8)| -> [(u8, u8); N_SLOT] {
            let mut q = base_q;
            for ip in 0..LOOP_START { q[ip] = f(0, ip, swa_phys[ip]); }
            for pass in 0..3 {
                for ip in LOOP_START..LOOP_END { q[slot_of(pass, ip)] = f(pass + 1, ip, swa_phys[ip]); }
            }
            for ip in LOOP_END..N_PHYS { q[ip] = f(4, ip, swa_phys[ip]); }
            q
        };
        let q_profiles: Vec<(&str, [(u8, u8); N_SLOT])> = vec![
            ("fp16",       base_q),
            ("full4_swa8", build_q(&|_, _, s| if s { (8, 8) } else { (4, 4) })),
            ("all_kv4",    build_q(&|_, _, _| (4, 4))),
            ("depth_q43",  build_q(&|st, _, s| if !s || st <= 1 { (4, 4) } else { (3, 3) })),
            ("depth_k2v4", build_q(&|st, _, s| if !s || st <= 1 { (4, 4) } else { (2, 4) })),
            ("full4_swa3", build_q(&|_, _, s| if s { (3, 3) } else { (4, 4) })),
            ("all_kv3",    build_q(&|_, _, _| (3, 3))),
        ];

        // 1. Full 3-way joint grid across Loop-KV x SWA-Atlas x Quant!
        for plan in ["per_loop", "l02f", "l02r", "no_swa"] {
            for (sname, win) in &swa_profiles {
                for (qname, q) in &q_profiles {
                    // Keep grid compact (~115 configs): full cross on key SWA tapers, plus fp16/kv4/all_kv4 on all SWA profiles
                    let key_s = matches!(*sname, "w1024" | "taper_mild" | "taper_med" | "taper_grad" | "taper_agg");
                    let key_q = matches!(*qname, "fp16" | "full4_swa8" | "all_kv4");
                    if !(key_s || key_q) { continue; }
                    if plan == "per_loop" && *sname == "w1024" && *qname == "fp16" { continue; }
                    cfgs.push((
                        format!("{plan}|{sname}|{qname}"),
                        plan.into(), (*sname).into(), (*qname).into(), *win, *q,
                    ));
                }
            }
        }
        // 2. Per-layer loop quantization sensitivity INSIDE l02f and no_swa (kv3 on each L06..L17)
        for plan in ["l02f", "no_swa"] {
            for ip in LOOP_START..LOOP_END {
                let mut q = base_q;
                for pass in 0..3 { q[slot_of(pass, ip)] = (3, 3); }
                let kind = if swa_phys[ip] { "SWA" } else { "FULL" };
                cfgs.push((
                    format!("loopq:{plan}:L{ip:02}({kind}):kv3"),
                    plan.into(), "w1024".into(), format!("only_L{ip:02}_kv3"), base_win, q,
                ));
            }
        }
    } else if mode == "kivi" {
        let build_q = |f: &dyn Fn(usize, usize, bool) -> (u8, u8)| -> [(u8, u8); N_SLOT] {
            let mut q = base_q;
            for ip in 0..LOOP_START { q[ip] = f(0, ip, swa_phys[ip]); }
            for pass in 0..3 {
                for ip in LOOP_START..LOOP_END { q[slot_of(pass, ip)] = f(pass + 1, ip, swa_phys[ip]); }
            }
            for ip in LOOP_END..N_PHYS { q[ip] = f(4, ip, swa_phys[ip]); }
            q
        };
        let win_of = |w: u32| -> [u32; N_SLOT] { [w; N_SLOT] };
        const K2: u8 = 12; const K25: u8 = 15; const K3: u8 = 13; const K35: u8 = 21;
        const K4: u8 = 14; const K45: u8 = 22; const K5: u8 = 25; const KWF: u8 = 34; const KRAW4: u8 = 36;
        const FP16T: u8 = 0x40;
        const FP8M: u8 = 0x80;

        let swa_only: Vec<(&str, [(u8, u8); N_SLOT])> = vec![
            ("swa:kv8(132B)",              build_q(&|_, _, s| if s { (8, 8) } else { (0, 0) })),
            ("swa:wht4(68B)",              build_q(&|_, _, s| if s { (4, 4) } else { (0, 0) })),
            ("swa:wht3(52B)",              build_q(&|_, _, s| if s { (3, 3) } else { (0, 0) })),
            ("swa:wht_k3v4(60B)",          build_q(&|_, _, s| if s { (3, 4) } else { (0, 0) })),
            ("swa:wht_k2v4(52B)",          build_q(&|_, _, s| if s { (2, 4) } else { (0, 0) })),
            ("swa:kivi5_raw(80B)",         build_q(&|_, _, s| if s { (KRAW4, KRAW4) } else { (0, 0) })),
            ("swa:kivi_k4v4(72B)",         build_q(&|_, _, s| if s { (K4, K4) } else { (0, 0) })),
            ("swa:kivi_k3v4(64B)",         build_q(&|_, _, s| if s { (K3, K4) } else { (0, 0) })),
            ("swa:kivi_k3v4_fp16t(64B)",   build_q(&|_, _, s| if s { (K3|FP16T, K4|FP16T) } else { (0, 0) })),
            ("swa:kivi_k3v4_fp8m(64B)",    build_q(&|_, _, s| if s { (K3|FP8M, K4|FP8M) } else { (0, 0) })),
            ("swa:kivi_k25v45(64B)",       build_q(&|_, _, s| if s { (K25, K45) } else { (0, 0) })),
            ("swa:kivi_k2v5(64B)",         build_q(&|_, _, s| if s { (K2, K5) } else { (0, 0) })),
            ("swa:kivi_sym11(64B)",        build_q(&|_, _, s| if s { (K35, K35) } else { (0, 0) })),
            ("swa:kivi_wf64(64B)",         build_q(&|_, _, s| if s { (KWF, KWF) } else { (0, 0) })),
            ("swa:kivi_k2v4(56B)",         build_q(&|_, _, s| if s { (K2, K4) } else { (0, 0) })),
            ("swa:kivi_k3v3(56B)",         build_q(&|_, _, s| if s { (K3, K3) } else { (0, 0) })),
            ("swa:kivi_k2v3(48B)",         build_q(&|_, _, s| if s { (K2, K3) } else { (0, 0) })),
            ("swa:kivi_k2v2(40B)",         build_q(&|_, _, s| if s { (K2, K2) } else { (0, 0) })),
            ("swa:kivi_depth62(62B)",      build_q(&|st, _, s| if !s { (0, 0) } else if st <= 1 { (K4, K4) } else { (K2, K4) })),
        ];
        for (qname, q) in swa_only {
            cfgs.push((qname.into(), "per_loop".into(), "w1024".into(), qname.into(), base_win, q));
        }

        // Full+SWA production combinations (W=1024)
        let full_swa: Vec<(&str, [(u8, u8); N_SLOT])> = vec![
            ("all:full4_swa8(68/132B)",    build_q(&|_, _, s| if s { (8, 8) } else { (4, 4) })),
            ("all:wht4_all(68B)",          build_q(&|_, _, _| (4, 4))),
            ("all:PF-KIVI64(64B)",         build_q(&|_, _, s| if s { (K3, K4) } else { (K4, K3) })),
            ("all:PF-KIVI64_fp8m(64B)",    build_q(&|_, _, s| if s { (K3|FP8M, K4|FP8M) } else { (K4|FP8M, K3|FP8M) })),
            ("all:PF-KIVI64_k25v45(64B)",  build_q(&|_, _, s| if s { (K25, K45) } else { (K4, K3) })),
            ("all:PF-KIVI64_k2v5(64B)",    build_q(&|_, _, s| if s { (K2, K5) } else { (K4, K3) })),
            ("all:KIVI72_all(72B)",        build_q(&|_, _, _| (K4, K4))),
            ("all:KIVI64_sym11(64B)",      build_q(&|_, _, _| (K35, K35))),
            ("all:KIVI64_wf(64B)",         build_q(&|_, _, _| (KWF, KWF))),
            ("all:fullW4_swaKIVI5(68/80)", build_q(&|_, _, s| if s { (KRAW4, KRAW4) } else { (4, 4) })),
            ("all:fullW4_swaK4V4(68/72)",  build_q(&|_, _, s| if s { (K4, K4) } else { (4, 4) })),
            ("all:fullW4_swaK3V4(68/64)",  build_q(&|_, _, s| if s { (K3, K4) } else { (4, 4) })),
            ("all:fullW4_swaK25V45(64B)",  build_q(&|_, _, s| if s { (K25, K45) } else { (4, 4) })),
            ("all:fullW4_swaK2V5(64B)",    build_q(&|_, _, s| if s { (K2, K5) } else { (4, 4) })),
            ("all:fullW4_swaSym11(64B)",   build_q(&|_, _, s| if s { (K35, K35) } else { (4, 4) })),
            ("all:fullW4_swaWF64(64B)",    build_q(&|_, _, s| if s { (KWF, KWF) } else { (4, 4) })),
            ("all:fullW4_swaK2V4(56B)",    build_q(&|_, _, s| if s { (K2, K4) } else { (4, 4) })),
            ("all:fullW4_swaK2V3(48B)",    build_q(&|_, _, s| if s { (K2, K3) } else { (4, 4) })),
            ("all:fullK4V3_only(64B)",     build_q(&|_, _, s| if s { (0, 0) } else { (K4, K3) })),
            ("all:fullW4_only(68B)",       build_q(&|_, _, s| if s { (0, 0) } else { (4, 4) })),
        ];
        for (qname, q) in full_swa {
            cfgs.push((qname.into(), "per_loop".into(), "w1024".into(), qname.into(), base_win, q));
        }

        // Giant-batch extreme stacks: W=256 / W=128 x per_loop / l02f / no_swa
        let q_wht4 = build_q(&|_, _, _| (4, 4));
        let q_pf64 = build_q(&|_, _, s| if s { (K3, K4) } else { (K4, K3) });
        let q_w4k34 = build_q(&|_, _, s| if s { (K3, K4) } else { (4, 4) });
        let q_w4k23 = build_q(&|_, _, s| if s { (K2, K3) } else { (4, 4) });
        for (plan, w, sname) in [("per_loop", 256u32, "w256"), ("l02f", 128, "w128"), ("no_swa", 128, "w128")] {
            for (qn, q) in [("wht4_all", q_wht4), ("PF-KIVI64", q_pf64), ("fullW4_swaK3V4", q_w4k34), ("fullW4_swaK2V3", q_w4k23)] {
                cfgs.push((format!("{plan}|{sname}|{qn}"), plan.into(), sname.into(), qn.into(), win_of(w), q));
            }
        }
    } else if mode == "kivi_final" {
        let build_q = |f: &dyn Fn(usize, usize, bool) -> (u8, u8)| -> [(u8, u8); N_SLOT] {
            let mut q = base_q;
            for ip in 0..LOOP_START { q[ip] = f(0, ip, swa_phys[ip]); }
            for pass in 0..3 {
                for ip in LOOP_START..LOOP_END { q[slot_of(pass, ip)] = f(pass + 1, ip, swa_phys[ip]); }
            }
            for ip in LOOP_END..N_PHYS { q[ip] = f(4, ip, swa_phys[ip]); }
            q
        };
        let win_of = |w: u32| -> [u32; N_SLOT] { [w; N_SLOT] };
        const K2: u8 = 12; const K25: u8 = 15; const K3: u8 = 13; const K35: u8 = 21;
        const K4: u8 = 14; const K45: u8 = 22; const KWF: u8 = 34; const KRAW4: u8 = 36;
        const FP8M: u8 = 0x80;

        let finalists: Vec<(&str, [(u8, u8); N_SLOT])> = vec![
            ("all:full4_swa8(68/132B)",    build_q(&|_, _, s| if s { (8, 8) } else { (4, 4) })),
            ("all:wht4_all(68B)",          build_q(&|_, _, _| (4, 4))),
            ("all:KIVI5_raw(80B)",         build_q(&|_, _, _| (KRAW4, KRAW4))),
            ("all:KIVI72_all(72B)",        build_q(&|_, _, _| (K4, K4))),
            ("all:KIVI64_sym11(64B)",      build_q(&|_, _, _| (K35, K35))),
            ("all:KIVI64_sym11_fp8m(64B)", build_q(&|_, _, _| (K35|FP8M, K35|FP8M))),
            ("all:PF-KIVI64(64B)",         build_q(&|_, _, s| if s { (K3, K4) } else { (K4, K3) })),
            ("all:PF-KIVI64_fp8m(64B)",    build_q(&|_, _, s| if s { (K3|FP8M, K4|FP8M) } else { (K4|FP8M, K3|FP8M) })),
            ("all:KIVI64_wf(64B)",         build_q(&|_, _, _| (KWF, KWF))),
            ("all:PF-KIVI64_k25v45(64B)",  build_q(&|_, _, s| if s { (K25, K45) } else { (K4, K3) })),
            ("all:fullW4_swaKIVI5(68/80)", build_q(&|_, _, s| if s { (KRAW4, KRAW4) } else { (4, 4) })),
            ("all:fullW4_swaK4V4(68/72)",  build_q(&|_, _, s| if s { (K4, K4) } else { (4, 4) })),
            ("all:fullW4_swaSym11(68/64)", build_q(&|_, _, s| if s { (K35, K35) } else { (4, 4) })),
            ("all:fullW4_swaK3V4(68/64)",  build_q(&|_, _, s| if s { (K3, K4) } else { (4, 4) })),
            ("all:fullW4_swaK2V4(68/56)",  build_q(&|_, _, s| if s { (K2, K4) } else { (4, 4) })),
            ("all:fullW4_swaK2V3(68/48)",  build_q(&|_, _, s| if s { (K2, K3) } else { (4, 4) })),
        ];
        for (qn, q) in finalists {
            cfgs.push((qn.into(), "per_loop".into(), "w1024".into(), qn.into(), base_win, q));
        }
        let q_wht4 = build_q(&|_, _, _| (4, 4));
        let q_sym11 = build_q(&|_, _, _| (K35, K35));
        let q_pf64 = build_q(&|_, _, s| if s { (K3, K4) } else { (K4, K3) });
        for (plan, w, sname) in [("per_loop", 256u32, "w256"), ("l02f", 128, "w128")] {
            for (qn, q) in [("wht4_all", q_wht4), ("KIVI64_sym11", q_sym11), ("PF-KIVI64", q_pf64)] {
                cfgs.push((format!("{plan}|{sname}|{qn}"), plan.into(), sname.into(), qn.into(), win_of(w), q));
            }
        }
    } else {
        panic!("unknown INK_ATLAS_MODE={mode:?} (expected swa, quant, joint, kivi, or kivi_final)");
    }

    println!("{:<34} {:>7} {:>6} {:>10} {:>10} {:>10} {:>8}", "label", "rows", "avgW", "KLD(r||o)", "KLD(o||r)", "worst", "argmax");
    let mut json_rows: Vec<String> = Vec::new();
    let mut lg = vec![0f32; nv];
    let row_b = |bits: u8| -> f64 {
        match bits & 0x3F {
            0 => 256.0, 8 => 132.0, 4 => 68.0, 3 => 52.0, 2 => 36.0,
            12 => 40.0, 15 => 48.0, 13 => 56.0, 21 => 64.0, 34 => 64.0,
            14 => 72.0, 22 => 80.0, 36 => 80.0, 25 => 88.0,
            _ => 256.0,
        }
    };
    for (label, plan_s, swa_s, q_s, win, q) in &cfgs {
        let plan = engine::LoopKvPlan::parse(plan_s).unwrap();
        eng.set_loop_kv_probe(plan);
        let (slot_kind, _, n_swa, n_full) = engine::kv_slot_layout(&swa_phys, plan);
        // Compute REAL physical owner window (max across all passes sharing a physical SWA slot)
        // and REAL physical owner byte cost (max bits across sharing passes, so VRAM is never understated!).
        let mut phys_w = vec![0u32; n_swa];
        let mut phys_swa_rb = vec![0f64; n_swa];
        let mut phys_full_rb = vec![0f64; n_full];
        for slot in 0..N_SLOT {
            let (is_swa, idx) = slot_kind[slot];
            let (kb, vb) = q[slot];
            let rb = 0.5 * (row_b(kb) + row_b(vb)); // avg bytes per K or V row (128 dims)
            if is_swa {
                phys_w[idx] = phys_w[idx].max(win[slot]);
                phys_swa_rb[idx] = phys_swa_rb[idx].max(rb);
            } else {
                phys_full_rb[idx] = phys_full_rb[idx].max(rb);
            }
        }
        let avg_w: f64 = phys_w.iter().map(|&x| x as f64).sum::<f64>() / n_swa.max(1) as f64;
        // Exact SWA MiB/stream (each physical slot needs ceil(W/32)+1 pages x 2*NKV*32*rb)
        let swa_mib: f64 = (0..n_swa)
            .map(|i| ((phys_w[i] as usize).div_ceil(32) + 1) as f64 * (2.0 * 8.0 * 32.0 * phys_swa_rb[i]))
            .sum::<f64>() / 1048576.0;
        let full_mib_per_1k: f64 = (0..n_full)
            .map(|i| 1024.0 * 2.0 * 8.0 * phys_full_rb[i])
            .sum::<f64>() / 1048576.0;

        eng.swa_win_probe = *win;
        eng.kv_qbits_probe = *q;
        let (mut kld_ab, mut kld_ba, mut worst) = (0f64, 0f64, 0f64);
        let mut agree = 0usize;
        let mut idx = 0usize;
        run_eval(&eng, &mut |raw_lg| {
            for (i, &x) in raw_lg.iter().enumerate() { lg[i] = softcap(x, eng.softcap); }
            let (ref ra, la, am_r) = refs[idx];
            let lb = lse(&lg);
            if argmax(&lg) == am_r { agree += 1; }
            let (mut ab, mut ba) = (0f64, 0f64);
            for i in 0..nv {
                let (pa, pb) = (ra[i], lg[i]);
                let xa = (pa - la).exp();
                let xb = (pb - lb).exp();
                if xa > 0.0 { ab += (xa as f64) * ((pa - la) - (pb - lb)) as f64; }
                if xb > 0.0 { ba += (xb as f64) * ((pb - lb) - (pa - la)) as f64; }
            }
            kld_ab += ab;
            kld_ba += ba;
            if ab > worst { worst = ab; }
            idx += 1;
        });
        assert_eq!(idx, npos);
        let ab_m = kld_ab / npos as f64;
        let ba_m = kld_ba / npos as f64;
        println!(
            "{:<34} {:>2}({:>2}+{}) {:>5.0} {:>10.6} {:>10.6} {:>10.6} {:>3}/{:<4}",
            label, n_swa + n_full, n_swa, n_full, avg_w, ab_m, ba_m, worst, agree, npos
        );
        json_rows.push(format!(
            "  {{\"label\":{:?},\"loop_kv\":{:?},\"swa_profile\":{:?},\"quant_profile\":{:?},\"n_swa\":{},\"n_full\":{},\"avg_swa_w\":{:.1},\"swa_mib_stream\":{:.3},\"full_mib_1k\":{:.3},\"kld_ref_ours\":{:.8},\"kld_ours_ref\":{:.8},\"worst\":{:.8},\"agree\":{},\"npos\":{}}}",
            label, plan_s, swa_s, q_s, n_swa, n_full, avg_w, swa_mib, full_mib_per_1k, ab_m, ba_m, worst, agree, npos
        ));
    }
    if !o.out_path.is_empty() {
        let js = format!("{{\n\"mode\":{:?},\"docs\":{},\"tokens\":{},\"npos\":{},\"decode_steps\":{},\"loop_cd\":{:.3},\n\"results\":[\n{}\n]\n}}\n",
                         mode, docs.len(), total, npos, decode_steps, eng.loop_cd.get(), json_rows.join(",\n"));
        std::fs::write(&o.out_path, js).unwrap();
        eprintln!("[kv-atlas:{mode}] wrote {}", o.out_path);
    }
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

/// dev: greedy-generate and log tokens + per-layer expert routing (and optional `--scores` JSONL)
fn routes(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    if !o.qualia_path.is_empty() {
        eng.apply_qualia(&o.qualia_path);
    }
    eng.loop_cd.set(0.0);        // routes() reads the 48 real layer executions from sel_log
    if o.scores {
        eng.enable_route_logits();
    }
    eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
    let tk = Tokenizer::load(&eng.g);
    let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt) };
    let prompt = tk.encode(&text, true);
    let mut sess = Session::new(&eng, &tk);
    let mut tok = sess.prefill(&prompt);
    let mut out = String::new();
    let layer_biases: Vec<[f32; engine::NEXP]> = if o.scores {
        (0..engine::N_PHYS).map(|ip| eng.layer_exp_bias(ip)).collect()
    } else {
        Vec::new()
    };
    if !o.scores {
        for t in &prompt { out += &format!("P {t}\n"); }
    }
    for _ in 0..o.n {
        let pos = sess.n_past;
        eng.set_tokens(pos, &[tok]);
        let cb = eng.gpu.cmd();
        eng.encode_step(&cb, pos, true, true);
        cb.commit(); cb.waitUntilCompleted();
        sess.n_past += 1;
        let r = eng.routes();
        if o.scores {
            let rl = eng.route_logits();
            for exec in 0..inkling::qualia::N_EXEC {
                let (ip, _) = inkling::qualia::exec_to_layer_pass(exec);
                let top8: Vec<String> = r[exec].iter().map(|e| e.to_string()).collect();
                let logits_s: Vec<String> = rl[exec].iter().map(|v| format!("{v:.6}")).collect();
                let bias_s: Vec<String> = layer_biases[ip].iter().map(|v| format!("{v:.6}")).collect();
                out += &format!(
                    "{{\"tok\":{tok},\"pos\":{pos},\"exec\":{exec},\"top8\":[{}],\"logit\":[{}],\"bias\":[{}]}}\n",
                    top8.join(","), logits_s.join(","), bias_s.join(","),
                );
            }
        } else {
            out += &format!("G {tok} {}\n", r.iter().map(|x| x.iter().map(|e| e.to_string()).collect::<Vec<_>>().join(",")).collect::<Vec<_>>().join(";"));
        }
        tok = eng.token_at(pos + 1);
        if tok == tk.eos { break; }
    }
    std::fs::write(&o.reference, out).unwrap();
}

/// Local mechinterp P0 parity oracle: encode an image via CPU AVX2 ViT into `<out>.npy` + sidecar JSON.
fn mmproj_encode(o: &Opts) {
    if o.mmproj.is_empty() || o.images.is_empty() || o.out_path.is_empty() {
        eprintln!("usage: inkling mmproj-encode --mmproj <gguf> --image <img_path> --out <out.npy>");
        std::process::exit(2);
    }
    let vision = inkling::vision::VisionEncoder::load(&o.mmproj).expect("load mmproj");
    let enc = vision.encode_source(&o.images[0]).expect("encode image");
    inkling::npy::write_npy_f32(&o.out_path, &[enc.n_tokens, enc.proj_dim], &enc.embds)
        .expect("write .npy embeddings");
    let sidecar_path = std::path::Path::new(&o.out_path).with_extension("json");
    let sidecar = format!(
        "{{\"grid_h\":{},\"grid_w\":{},\"proj_dim\":{},\"n_tokens\":{},\"image_hash\":\"{:016x}\"}}\n",
        enc.grid_h, enc.grid_w, enc.proj_dim, enc.n_tokens, enc.hash
    );
    std::fs::write(&sidecar_path, &sidecar).expect("write sidecar json");
    eprintln!(
        "[mmproj-encode] wrote {} ([{}, {}], grid {}x{}, hash={:016x}) + {}",
        o.out_path, enc.n_tokens, enc.proj_dim, enc.grid_h, enc.grid_w, enc.hash, sidecar_path.display()
    );
}

fn parse_probe_spec(path: &str) -> (Vec<String>, Vec<usize>, String, bool) {
    let spec_txt = std::fs::read_to_string(path).expect("read --probe-spec");
    let jv = inkling::json::parse_json(&spec_txt).expect("parse --probe-spec JSON");
    let taps: Vec<String> = jv.get("taps").and_then(|v| v.as_arr())
        .expect("probe spec missing 'taps' array")
        .iter().map(|x| x.as_str().expect("tap string").to_string()).collect();
    let execs: Vec<usize> = jv.get("execs").and_then(|v| v.as_arr())
        .expect("probe spec missing 'execs' array")
        .iter().map(|x| x.as_u64().expect("exec u64") as usize).collect();
    let mode = jv.get("mode").and_then(|v| v.as_str()).unwrap_or("decode").to_string();
    let last_only = jv.get("last_only").and_then(|v| v.as_bool()).unwrap_or(false);
    assert!(matches!(mode.as_str(), "prefill" | "decode" | "both"), "probe spec 'mode' must be prefill|decode|both");
    for tap in &taps {
        assert!(engine::probe_tap_known(tap), "unknown probe tap {tap:?}");
    }
    assert!(!execs.is_empty(), "probe spec 'execs' is empty");
    (taps, execs, mode, last_only)
}

fn save_probe_dir(eng: &Engine, model: &str, mode: &str, out_path: &str, labels: &[String]) {
    let out_dir = std::path::Path::new(out_path);
    std::fs::create_dir_all(out_dir).expect("create probe out dir");
    let pc = eng.probe.borrow_mut().take().unwrap();
    let mut think = String::with_capacity(pc.tokens.len());
    for &(a, n) in &pc.samples {
        for b in eng.think_labels(&pc.tokens[a..a + n], false) { think.push(if b { '1' } else { '0' }); }
    }
    for tap in &pc.taps {
        let dim = engine::probe_tap_dim(tap);
        let data = &pc.captured[tap];
        let p = out_dir.join(format!("{tap}.npy"));
        inkling::npy::write_npy_f32(&p, &[pc.n_tokens, pc.execs.len(), dim], data).expect("write tap npy");
    }
    let labels_json = if labels.is_empty() { String::new() } else {
        format!(",\"labels\":[{}]", labels.iter().map(|s| inkling::json::json_escape(s)).collect::<Vec<_>>().join(","))
    };
    let meta = format!(
        "{{\"model\":{},\"qualia_fp\":\"{:016x}\",\"mode\":{},\"taps\":[{}],\"execs\":[{}],\"n_tokens\":{},\"samples\":[{}],\"think\":{},\"tokens\":[{}]{}}}\n",
        inkling::json::json_escape(model),
        eng.qualia_fingerprint(),
        inkling::json::json_escape(mode),
        pc.taps.iter().map(|t| inkling::json::json_escape(t)).collect::<Vec<_>>().join(","),
        pc.execs.iter().map(|e| e.to_string()).collect::<Vec<_>>().join(","),
        pc.n_tokens,
        pc.samples.iter().map(|(s, n)| format!("[{s},{n}]")).collect::<Vec<_>>().join(","),
        inkling::json::json_escape(&think),
        pc.tokens.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","),
        labels_json,
    );
    std::fs::write(out_dir.join("meta.json"), meta).expect("write probe meta.json");
    eprintln!("[probe] wrote {} taps x {} execs x {} tokens to {}", pc.taps.len(), pc.execs.len(), pc.n_tokens, out_dir.display());
}

/// Dev-only local activation prober: captures requested taps across requested execs into `.npy` + `meta.json`.
fn probe(o: &Opts) {
    if o.probe_spec.is_empty() || o.out_path.is_empty() {
        eprintln!("usage: inkling probe -m MODEL --probe-spec spec.json -p PROMPT -n N --out DIR");
        std::process::exit(2);
    }
    let (taps, execs, mode, last_only) = parse_probe_spec(&o.probe_spec);
    let want_prefill = mode != "decode";
    let want_decode = mode != "prefill";

    let mut eng = Engine::load(&o.model, o.ctx);
    set_loop_cd(&eng, o);
    // One flush holds `chunk` tokens x every (tap, exec) pair; keep that under INK_PROBE_STAGE_MB so the
    // staging buffer does not crowd out weights (a corpus capture trades prefill chunk size for memory).
    let budget = std::env::var("INK_PROBE_STAGE_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(256);
    let max_dim = taps.iter().map(|t| engine::probe_tap_dim(t)).max().unwrap();
    let rows_max = (budget << 20) / (execs.len() * taps.len() * max_dim * 4).max(1);
    // the prefill chunk must stay a multiple of 32 (`INK_CHUNK` asserts it)
    let rows_cap = if want_prefill && !last_only { eng.chunk.min((rows_max / 32 * 32).max(32)) } else { 1 };
    if want_prefill && !last_only {
        assert!(rows_max >= 32, "probe stage budget too small for {} taps x {} execs x {max_dim}", taps.len(), execs.len());
        eng.chunk = eng.chunk.min(rows_cap);
        eprintln!("[probe] prefill capture: mode {mode}, {} rows/chunk (stage {} MiB)", rows_cap,
                  rows_cap * execs.len() * taps.len() * max_dim * 4 >> 20);
    } else if want_prefill && last_only {
        eprintln!("[probe] prefill last_only capture: 1 row/prompt (stage {} MiB)",
                  (execs.len() * taps.len() * max_dim * 4).div_ceil(1 << 20));
    }
    eng.reserve(o.ctx, false);
    eng.ensure_batch(eng.chunk);
    let tk = Tokenizer::load(&eng.g);
    let mut pc_init = engine::ProbeCollector::new(&eng.gpu, taps.clone(), execs.clone(), rows_cap);
    pc_init.last_only = last_only;
    *eng.probe.borrow_mut() = Some(pc_init);
    // `--prompts FILE` captures a corpus in one model load: one row span per line, in file order
    let prompts: Vec<String> = if o.prompts_file.is_empty() {
        vec![o.prompt.clone()]
    } else {
        std::fs::read_to_string(&o.prompts_file).expect("read --prompts")
            .lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_string).collect()
    };
    assert!(!prompts.is_empty(), "probe: no prompts");
    let max_n = if o.n_set { o.n } else { 32 };
    for text in &prompts {
        let text = if o.raw { text.clone() } else { first_turn(o, text) };
        let prompt = tk.encode(&text, true);
        let mut sess = Session::new(&eng, &tk);   // resets KV/conv state for the next sample
        let start = eng.probe.borrow().as_ref().unwrap().n_tokens;
        {
            let mut pb = eng.probe.borrow_mut();
            let p = pb.as_mut().unwrap();
            p.enabled = want_prefill;
            p.last_only = last_only;
            p.begin_step();
        }
        let mut tok = sess.prefill(&prompt);      // `Session::prefill` flushes the probe per chunk
        if want_decode {
            {
                let mut pb = eng.probe.borrow_mut();
                let p = pb.as_mut().unwrap();
                p.enabled = true;
                p.last_only = false;
            }
            for _ in 0..max_n {
                eng.probe.borrow_mut().as_mut().unwrap().begin_step();
                let pos = sess.n_past;
                eng.set_tokens(pos, &[tok]);
                let cb = eng.gpu.cmd();
                eng.encode_step(&cb, pos, true, true);
                cb.commit();
                cb.waitUntilCompleted();
                sess.n_past += 1;
                eng.probe.borrow_mut().as_mut().unwrap().finish_step(&[tok]);
                tok = eng.token_at(pos + 1);
                if tok == tk.eos { break; }
            }
        }
        let end = eng.probe.borrow().as_ref().unwrap().n_tokens;
        eng.probe.borrow_mut().as_mut().unwrap().samples.push((start, end - start));
    }

    save_probe_dir(&eng, &o.model, &mode, &o.out_path, &[]);
}

/// Thin local steering sweep driver: synthesizes a temporary QUALIA02 cartridge from `--dir` + `--execs` + `--alpha`.
fn steer(o: &Opts) {
    if o.steer_dir.is_empty() || o.steer_execs.is_empty() {
        eprintln!("usage: inkling steer -m MODEL --dir d.npy --execs 38,40 --alpha 0.06 [--think-only] [--base-q base.q2] -p PROMPT -n N");
        std::process::exit(2);
    }
    let (shape, flat) = inkling::npy::read_npy_f32(&o.steer_dir).expect("read --dir .npy");
    let execs: Vec<usize> = o.steer_execs.split(',').filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse::<usize>().expect("exec index")).collect();
    let mut qf = if !o.base_q.is_empty() {
        inkling::qualia::QualiaFile::load(&o.base_q).expect("load --base-q")
    } else {
        inkling::qualia::QualiaFile::default()
    };
    let flags = if o.steer_think_only { inkling::qualia::BIAS_FLAG_THINK_ONLY } else { 0 };
    for &ex in &execs {
        assert!(ex < inkling::qualia::N_EXEC, "exec {ex} >= 48");
        let (layer, pass) = inkling::qualia::exec_to_layer_pass(ex);
        let vec = if shape == [engine::E] {
            flat.clone()
        } else if shape == [inkling::qualia::N_EXEC, engine::E] {
            flat[ex * engine::E..(ex + 1) * engine::E].to_vec()
        } else {
            panic!("--dir shape must be [{}] or [48, {}], got {shape:?}", engine::E, engine::E);
        };
        qf.biases.push(inkling::qualia::BiasEdit {
            layer: layer as u8,
            pass_mask: 1u8 << pass,
            target: inkling::qualia::BiasTarget::PostFfn,
            flags,
            gate_id: inkling::qualia::NO_GATE,
            scale: o.steer_alpha,
            data: vec,
        });
    }
    let tmp = std::env::temp_dir().join(format!("inkling_steer_{}.q2", std::process::id()));
    qf.save(&tmp).expect("write temp QUALIA02");
    let mut o2 = Opts {
        model: o.model.clone(), prompt: o.prompt.clone(), n: o.n, ctx: o.ctx, raw: o.raw,
        effort: o.effort.clone(), reference: o.reference.clone(), quiet: o.quiet, stop: o.stop,
        system: o.system.clone(), temp: o.temp, top_p: o.top_p, top_k: o.top_k, seed: o.seed,
        hide_thinking: o.hide_thinking, n_set: o.n_set, batch: o.batch.clone(),
        prompts_file: o.prompts_file.clone(), independent: o.independent, port: o.port,
        temp_set: o.temp_set, loop_cd: o.loop_cd, loop_cd_pass: o.loop_cd_pass,
        kv_cache_save: o.kv_cache_save.clone(), kv_cache_load: o.kv_cache_load.clone(),
        swa_replay: o.swa_replay, kv_cache_exact: o.kv_cache_exact, scr_repair: o.scr_repair,
        scr_max_spans: o.scr_max_spans, spec_draft: o.spec_draft, spec_loop: o.spec_loop,
        spec_loop_n: o.spec_loop_n, dspark_path: o.dspark_path.clone(), dspark_n: o.dspark_n,
        qualia_path: tmp.to_string_lossy().into_owned(), mmproj: o.mmproj.clone(),
        logits_dump: o.logits_dump.clone(), logits_k: o.logits_k,
        images: o.images.clone(), cpu_offload: o.cpu_offload, embd_override: o.embd_override.clone(),
        scores: false, probe_spec: String::new(), special: o.special,
        min_tokens: o.min_tokens, min_chars: o.min_chars, steer_dir: String::new(),
        steer_execs: String::new(), steer_alpha: o.steer_alpha, steer_think_only: o.steer_think_only,
        base_q: String::new(), ikv_paths: o.ikv_paths.clone(), out_path: o.out_path.clone(), pack_list: o.pack_list.clone(),
        bos_sink: o.bos_sink, no_swa_seam: o.no_swa_seam, ikv_squads: o.ikv_squads, chunk_reuse: o.chunk_reuse, stitch_pad: o.stitch_pad, host_cache_mib: o.host_cache_mib, prefill_fast: o.prefill_fast,
        swarm_agents: o.swarm_agents, swarm_steps: o.swarm_steps, swarm_inject: o.swarm_inject.clone(),
        swarm_aperture: o.swarm_aperture.clone(), swarm_k: o.swarm_k, swarm_gain: o.swarm_gain,
        wa_path: o.wa_path.clone(), swarm_control: o.swarm_control, swarm_threads: o.swarm_threads,
        swarm_rho: o.swarm_rho, swarm_vocab: o.swarm_vocab, swarm_holdout: o.swarm_holdout, swarm_no_bus: o.swarm_no_bus,
        swarm_mode: o.swarm_mode.clone(), swarm_select: o.swarm_select.clone(), bus_mode: o.bus_mode.clone(),
        no_relbias: o.no_relbias, text_summary: o.text_summary, bus_publish: o.bus_publish.clone(), bus_compare: o.bus_compare, agent_context: o.agent_context.clone(), swarm_chat: o.swarm_chat,
        reader_prompt: o.reader_prompt.clone(), soft_topk: o.soft_topk, soft_temp: o.soft_temp,
        soft_target: o.soft_target, blend: o.blend,
        reader_prompt_file: o.reader_prompt_file.clone(), context_file: o.context_file.clone(),
        assistant_prefix: o.assistant_prefix.clone(),
    };
    if !o2.temp_set { o2.temp = 0.0; }
    run(&o2);
    let _ = std::fs::remove_file(&tmp);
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
    // INK_SPECPROBE_T="4,5" restricts the widths (isolated per-width kernel profiles under rocprofv3)
    let widths: Vec<usize> = match std::env::var("INK_SPECPROBE_T") {
        Ok(s) => s.split(',').map(|w| w.trim().parse().expect("INK_SPECPROBE_T width")).filter(|&w| (2..=8).contains(&w)).collect(),
        Err(_) => (2..=8).collect(),
    };
    for &t in &widths {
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
        "loopkv-sweep" => loopkv_sweep(&o),
        "kv-atlas" => kv_atlas(&o),
        "debug" => debug(&o),
        "routes" => routes(&o),
        "mmproj-encode" => mmproj_encode(&o),
        "probe" => probe(&o),
        "steer" => steer(&o),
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
        "kmoepfq" => {
            // the quantized expert GEMMs alone, on the real routing of the prompt's last layer
            let eng = Engine::load(&o.model, o.ctx);
            eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);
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
        "kvscreen" => {
            let eng = Engine::load(&o.model, o.ctx);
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
        "info" => { let eng = Engine::load(&o.model, o.ctx); eng.info(); }
        "gate" => run_gate(&o),
        "run" => run(&o),
        "chat" => chat(&o),
        "bench" => bench(&o),
        "batch-paged" => run_batch_paged(&o),
        "serve-paged" => run_serve_paged_cli(&o),
        "pack-ikv" => run_pack_ikv(&o),
        "inspect-ikv" => run_inspect_ikv(&o),
        "swarm-fit" => { run_swarm_fit(&o); }
        "swarm-rollout" => { run_swarm_rollout(&o); }
        "swarm" => { run_swarm(&o); }
        "swarm-gain" => { run_swarm_gain(&o); }
        _ => println!("{USAGE}"),
    }
}


// ======================================================================== latent agent swarms

fn swarm_load(o: &Opts, streams: usize) -> Engine {
    let kv8 = engine::KV8.load(std::sync::atomic::Ordering::Relaxed);
    let eng = Engine::load_with_opts(&o.model, LoadOpts {
        max_ctx: o.ctx,
        kv8,
        streams,
        page_budget: Some(PageBudget::from_env()),
        ..Default::default()
    });
    if o.no_relbias { eng.zero_rel_bias(); }
    if !o.qualia_path.is_empty() { eng.apply_qualia(&o.qualia_path); }
    eng
}

fn swarm_inject(o: &Opts) -> inkling::swarm::Inject {
    if o.swarm_inject.is_empty() { return inkling::swarm::Inject::NormTok; }
    inkling::swarm::Inject::parse(&o.swarm_inject)
        .unwrap_or_else(|| { eprintln!("unknown --inject '{}' (norm|hidden|raw)", o.swarm_inject); std::process::exit(2) })
}

fn swarm_aperture(o: &Opts) -> inkling::swarm::Aperture {
    inkling::swarm::Aperture::parse(&o.swarm_aperture)
        .unwrap_or_else(|| { eprintln!("unknown --aperture '{}' (near|far)", o.swarm_aperture); std::process::exit(2) })
}

fn swarm_wa(o: &Opts) -> Option<inkling::swarm::Wa> {
    if o.wa_path.is_empty() { return None; }
    Some(inkling::swarm::Wa::load(std::path::Path::new(&o.wa_path))
        .unwrap_or_else(|e| { eprintln!("load W_a {}: {e}", o.wa_path); std::process::exit(1) }))
}

fn swarm_agent_mode(o: &Opts) -> inkling::swarm::AgentMode {
    inkling::swarm::AgentMode::parse(&o.swarm_mode)
        .unwrap_or_else(|| { eprintln!("unknown --agent-mode '{}' (latent|text)", o.swarm_mode); std::process::exit(2) })
}

fn swarm_cfg(o: &Opts, n: usize, eng: &Engine) -> inkling::swarm::SwarmCfg {
    inkling::swarm::SwarmCfg {
        agents: n, steps: o.swarm_steps, page_align: true, pad_token: eng.pad_token(),
        aperture: swarm_aperture(o), inject: swarm_inject(o), agent_mode: swarm_agent_mode(o), novelty_k: o.swarm_k,
        gain: o.swarm_gain, publish: inkling::swarm::Publish::Share,
    }
}

fn run_swarm_fit(o: &Opts) {
    let g = inkling::gguf::Gguf::open(&o.model).expect("open gguf");
    let vocab = if o.swarm_vocab > 0 { o.swarm_vocab } else { g.u("inkling2_loop.vocab_size_unpadded") as usize };
    let tin = g.tensor("token_embd.weight");
    let tout = g.tensor("output.weight");
    println!("[swarm-fit] W_in {} {:?}, W_out {} {:?}, {vocab} rows, rho_rel {}, threads {}, holdout {}",
             tin.name, tin.ne, tout.name, tout.ne, o.swarm_rho, o.swarm_threads, o.swarm_holdout);
    let d = tin.ne[0] as usize;
    let t0 = std::time::Instant::now();
    let win = inkling::swarm::fit::dequant_rows(&g, tin, vocab);
    let wout = inkling::swarm::fit::dequant_rows(&g, tout, vocab);
    println!("[swarm-fit] dequantized {} rows per matrix in {:.1}s", vocab, t0.elapsed().as_secs_f64());
    // optional held-out rows: fit on v % holdout != 0, report on v % holdout == 0
    let held: Vec<usize> = if o.swarm_holdout > 1 { (0..vocab).step_by(o.swarm_holdout).collect() } else { (0..vocab.min(16)).collect() };
    let (win_fit, wout_fit, n_fit) = if o.swarm_holdout > 1 {
        let keep: Vec<usize> = (0..vocab).filter(|v| v % o.swarm_holdout != 0).collect();
        let mut wf = Vec::with_capacity(keep.len() * d);
        let mut of = Vec::with_capacity(keep.len() * d);
        for &v in &keep { wf.extend_from_slice(&win[v * d..(v + 1) * d]); of.extend_from_slice(&wout[v * d..(v + 1) * d]); }
        (wf, of, keep.len())
    } else { (win.clone(), wout.clone(), vocab) };
    let t1 = std::time::Instant::now();
    let wa = inkling::swarm::fit::fit_from_rows(&win_fit, &wout_fit, n_fit, d, o.swarm_rho, o.swarm_threads);
    println!("[swarm-fit] fitted in {:.1}s: d {}, gamma {:.6}, rho {:.6e}, fit rows {}", t1.elapsed().as_secs_f64(),
             wa.d, wa.gamma, wa.rho, n_fit);
    let mut cos: Vec<f32> = held.iter().map(|&v| wa.reproduce_cos(&wout[v * d..(v + 1) * d], &win[v * d..(v + 1) * d])).collect();
    let mean = cos.iter().sum::<f32>() / cos.len() as f32;
    cos.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("[swarm-fit] cos(W_a W_out[v], W_in[v]) on {} rows: mean {:.6}, min {:.6}, p1 {:.6}, max {:.6}",
             cos.len(), mean, cos[0], cos[cos.len() / 100], cos[cos.len() - 1]);
    let first: Vec<String> = held.iter().take(8).map(|&v| format!("{:.4}", wa.reproduce_cos(&wout[v * d..(v + 1) * d], &win[v * d..(v + 1) * d]))).collect();
    println!("[swarm-fit] first 8 held-out cos: {}", first.join(" "));
    let out = if o.out_path.is_empty() { "wa.bin".to_string() } else { o.out_path.clone() };
    wa.save(std::path::Path::new(&out)).expect("save W_a");
    println!("[swarm-fit] wrote {out} ({} MiB)", (24 + wa.w.len() * 4) / (1 << 20));
}

fn drift(h: &[Vec<f32>]) -> Vec<f32> {
    (1..h.len()).map(|t| h[t].iter().zip(&h[t - 1]).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt()).collect()
}

fn run_swarm_rollout(o: &Opts) {
    let eng = swarm_load(o, 1);
    let tk = Tokenizer::load(&eng.g);
    let wa = swarm_wa(o);
    let toks = tk.encode(&o.prompt, true);
    println!("[rollout] prompt {} tokens, {} latent steps", toks.len(), o.swarm_steps);
    let arms: Vec<inkling::swarm::Inject> = if o.swarm_inject.is_empty() {
        vec![inkling::swarm::Inject::NormTok, inkling::swarm::Inject::Hidden, inkling::swarm::Inject::Raw]
    } else { vec![swarm_inject(o)] };
    assert!(!arms.contains(&inkling::swarm::Inject::Soft), "swarm-rollout does not drive the soft arm; use swarm");
    if wa.is_none() && arms.iter().any(|a| *a != inkling::swarm::Inject::Hidden) {
        eprintln!("[rollout] the norm/raw arms need --wa PATH (run `inkling swarm-fit` first)");
        std::process::exit(2);
    }
    let norm_w = eng.tok_norm_weights();
    let eps = 1e-6;
    let mut all: Vec<(inkling::swarm::Inject, inkling::swarm::AgentTrace)> = Vec::new();
    for &arm in &arms {
        eng.reset_stream(0);
        let cfg = inkling::swarm::SwarmCfg { agents: 1, steps: o.swarm_steps, page_align: false, pad_token: eng.pad_token(),
                                             inject: arm, agent_mode: inkling::swarm::AgentMode::Latent, novelty_k: 0, gain: 1,
                                             aperture: inkling::swarm::Aperture::Near, publish: inkling::swarm::Publish::Share };
        let t0 = std::time::Instant::now();
        let h0 = inkling::swarm::prefill_agents(&eng, std::slice::from_ref(&toks), eng.chunk);
        let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;
        let mut tr = inkling::swarm::AgentTrace::new(0, &toks, o.swarm_steps, h0[0].clone(), eng.pad_token());
        let t1 = std::time::Instant::now();
        inkling::swarm::run_latent(&eng, std::slice::from_mut(&mut tr), &[toks.len()], wa.as_ref(), &cfg, &norm_w, eps, true);
        let ms = t1.elapsed().as_secs_f64() * 1e3;
        let dr = drift(&tr.hidden);
        println!("[rollout] arm {:<9} prefill {:.0} ms, {} steps in {:.0} ms ({:.1} ms/step)",
                 arm.label(), prefill_ms, o.swarm_steps, ms, ms / o.swarm_steps as f64);
        println!("step   drift   entropy  argmax  text");
        for t in 0..o.swarm_steps {
            if t < 4 || t + 4 >= o.swarm_steps || t % 8 == 0 {
                println!("{:4} {:8.4} {:8.4} {:7}  {:?}", t, dr[t], tr.entropy[t], tr.argmax[t],
                         String::from_utf8_lossy(&tk.decode_bytes(tr.argmax[t])));
            }
        }
        let mean_drift: f32 = dr.iter().sum::<f32>() / dr.len() as f32;
        let mut distinct = std::collections::BTreeSet::new();
        for &a in &tr.argmax { distinct.insert(a); }
        println!("[rollout] arm {:<9} mean drift {:.4}, mean entropy {:.4} (uniform {:.4}), distinct argmax {} of {}",
                 arm.label(), mean_drift, tr.entropy.iter().sum::<f32>() / tr.entropy.len() as f32,
                 (eng.n_vocab as f32).ln(), distinct.len(), o.swarm_steps);
        all.push((arm, tr));
    }
    for a in 0..all.len() {
        for b in a + 1..all.len() {
            let (pa, pb) = (&all[a].1.probs, &all[b].1.probs);
            let n = pa.len().min(pb.len());
            let mean: f32 = (0..n).map(|t| inkling::swarm::kld(&pa[t], &pb[t])).sum::<f32>() / n as f32;
            let head: f32 = (0..n.min(8)).map(|t| inkling::swarm::kld(&pa[t], &pb[t])).sum::<f32>() / n.min(8) as f32;
            let tail0 = n.saturating_sub(8);
            let tail: f32 = (tail0..n).map(|t| inkling::swarm::kld(&pa[t], &pb[t])).sum::<f32>() / (n - tail0).max(1) as f32;
            println!("[rollout] KLD({} || {}) mean {:.4} first8 {:.4} last8 {:.4}",
                     all[a].0.label(), all[b].0.label(), mean, head, tail);
        }
    }
}

struct ReaderOut { tokens: Vec<u32>, text: String, logits: Vec<f32>, prefill_ms: f64, decode_ms: f64 }

fn swarm_reader(eng: &Engine, tk: &Tokenizer, reader: usize, instr: &[u32], p0: usize, min_kpos: usize, ntok: usize) -> ReaderOut {
    let t0 = std::time::Instant::now();
    let probe_start = eng.probe.borrow_mut().as_mut().map(|p| {
        p.enabled = true;
        p.last_only = true;
        p.begin_step();
        p.n_tokens
    });
    inkling::swarm::reader_prefill(eng, reader, instr, p0, min_kpos);
    if let Some(start) = probe_start {
        let mut pb = eng.probe.borrow_mut();
        let p = pb.as_mut().unwrap();
        p.enabled = false;
        let end = p.n_tokens;
        p.samples.push((start, end - start));
    }
    let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;
    let logits = eng.logits().to_vec();
    let pos = p0 + instr.len();
    let t1 = std::time::Instant::now();
    let tokens = inkling::swarm::reader_decode(eng, reader, pos, ntok);
    let decode_ms = t1.elapsed().as_secs_f64() * 1e3;
    let text: String = tokens.iter().map(|&t| String::from_utf8_lossy(&tk.decode_bytes(t)).into_owned()).collect();
    ReaderOut { tokens, text, logits, prefill_ms, decode_ms }
}

fn swarm_focus(i: usize) -> &'static str {
    const F: [&str; 8] = [
        "Work it out arithmetically, checking every intermediate value.",
        "Restate the problem formally, then solve the equations one by one.",
        "Look for a closed form or invariant before computing.",
        "Estimate the magnitude first, then compute the exact value.",
        "Try the smallest cases, then generalise.",
        "Consider the edge cases and rule them out.",
        "Search for a known identity that applies here.",
        "Solve it twice by different routes and compare.",
    ];
    F[i % F.len()]
}

fn run_swarm(o: &Opts) -> Vec<ReaderOut> { run_swarm_inner(o, false) }
fn run_swarm_gain(o: &Opts) -> Vec<ReaderOut> { run_swarm_inner(o, true) }

fn run_swarm_inner(o: &Opts, gain_sweep: bool) -> Vec<ReaderOut> {
    let n = o.swarm_agents.max(1);
    let reader = n;
    let eng = swarm_load(o, n + 1);
    let tk = Tokenizer::load(&eng.g);
    let wa = swarm_wa(o);
    let mut cfg = swarm_cfg(o, n, &eng);
    let arm = cfg.inject;
    if cfg.agent_mode == inkling::swarm::AgentMode::Latent
        && wa.is_none() && arm != inkling::swarm::Inject::Hidden && arm != inkling::swarm::Inject::Soft {
        eprintln!("[swarm] the {} injection arm needs --wa PATH (`inkling swarm-fit`)", arm.label());
        std::process::exit(2);
    }
    let k = if o.swarm_k == 0 || o.swarm_k >= n { n } else { o.swarm_k };
    cfg.novelty_k = k;
    println!("[swarm] {n} agents, {} steps, mode {}, inject {}, aperture {:?}, novelty keep {k}/{n}, gain {}, bus {}, ctx {}",
             o.swarm_steps, cfg.agent_mode.label(), arm.label(), cfg.aperture, o.swarm_gain, o.bus_mode, o.ctx);

    let chat = |s: &str| if o.swarm_chat { inkling::serve::format_chat_prompt("", &o.effort, s) } else { s.to_string() };
    let context_text = if o.context_file.is_empty() { o.agent_context.clone() }
        else { std::fs::read_to_string(&o.context_file).expect("read --context-file") };
    let prompts: Vec<Vec<u32>> = (0..n).map(|i| {
        let text = chat(&format!("{}\n\n{}\n\n{}", context_text, o.prompt, swarm_focus(i))) + &o.assistant_prefix;
        inkling::swarm::aligned(&tk.encode(&text, true), o.swarm_steps, true, cfg.pad_token)
    }).collect();
    let t0 = std::time::Instant::now();
    let (h0, seed_logits) = inkling::swarm::prefill_agents_seed(&eng, &prompts, eng.chunk,
                                                                cfg.inject == inkling::swarm::Inject::Soft);
    let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;
    let prompt_toks: usize = prompts.iter().map(|p| p.len()).sum();
    let mut traces: Vec<inkling::swarm::AgentTrace> = (0..n).map(|i|
        inkling::swarm::AgentTrace::new(i, &prompts[i], o.swarm_steps, h0[i].clone(), cfg.pad_token)).collect();
    let plens: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
    let norm_w = eng.tok_norm_weights();
    let t1 = std::time::Instant::now();
    match cfg.agent_mode {
        inkling::swarm::AgentMode::Latent => {
            if cfg.inject == inkling::swarm::Inject::Soft {
                let scfg = inkling::swarm::latent::SoftCfg {
                    top_k: o.soft_topk, temp: o.soft_temp, target_norm: o.soft_target, ridge_blend: o.blend,
                };
                inkling::swarm::run_latent_soft(&eng, &mut traces, &plens, &seed_logits, &cfg, &norm_w,
                                                1e-6, false, &scfg, wa.as_ref());
                if wa.is_some() == false && o.blend > 0.0 {
                    eprintln!("[swarm] --blend needs --wa");
                    std::process::exit(2);
                }
            } else {
                inkling::swarm::run_latent(&eng, &mut traces, &plens, wa.as_ref(), &cfg, &norm_w, 1e-6, false);
            }
        }
        inkling::swarm::AgentMode::Text => {
            inkling::swarm::run_text_agents(&eng, &mut traces, &plens, o.swarm_steps);
        }
    }
    let latent_ms = t1.elapsed().as_secs_f64() * 1e3;
    let steps_total = n * o.swarm_steps;
    println!("[swarm] agent prefill {} tok in {:.0} ms ({:.1} tok/s); {} {:.0} ms ({:.1} ms/step, {:.2} steps/s)",
             prompt_toks, prefill_ms, prompt_toks as f64 / (prefill_ms / 1e3).max(1e-9),
             cfg.agent_mode.label(), latent_ms, latent_ms / steps_total as f64,
             steps_total as f64 / (latent_ms / 1e3).max(1e-9));
    for a in &traces {
        println!("[swarm]   agent {}: {} + {} = {} tokens ({} pages), h drift {:.3}",
                 a.stream, a.prompt_len, o.swarm_steps, a.n_past, a.n_past / 32,
                 { let d = drift(&a.hidden); d.iter().sum::<f32>() / d.len() as f32 });
    }
    let means: Vec<Vec<f32>> = traces.iter().map(|a| a.mean_hidden()).collect();
    let last: Vec<Vec<f32>> = traces.iter().map(|a| a.hidden.last().cloned().unwrap_or_else(|| a.hidden[0].clone())).collect();
    let method = inkling::swarm::novelty::Select::parse(&o.swarm_select)
        .unwrap_or_else(|| { eprintln!("unknown --select '{}' (fps|random|last|mean|kmeans)", o.swarm_select); std::process::exit(2) });
    let keep = inkling::swarm::novelty::select_by(&means, &last, k, method, 0xC0FFEE ^ n as u64);
    let all_idx: Vec<usize> = (0..n).collect();
    println!("[swarm] selection {} keep {:?} (mean pairwise cosine diversity {:.4} vs all {:.4})",
             method.label(), keep, inkling::swarm::novelty::diversity(&means, &keep), inkling::swarm::novelty::diversity(&means, &all_idx));
    {
        let pg = eng.paged.borrow();
        if let Some(p) = pg.as_ref() {
            println!("[swarm] pages: swa live {} free {}; full live {} free {}",
                     p.swa.pages.live(), p.swa.pages.free_count(), p.full.pages.live(), p.full.pages.free_count());
        }
    }

    let panel = if o.text_summary {
        if cfg.agent_mode != inkling::swarm::AgentMode::Text {
            eprintln!("[swarm] --text-summary needs --agent-mode text");
            std::process::exit(2);
        }
        let texts: Vec<String> = keep.iter().map(|&j| {
            traces[j].text.iter().map(|&t| String::from_utf8_lossy(&tk.decode_bytes(t)).into_owned()).collect::<String>()
        }).collect();
        format!("\n\nIndependent solutions:\n{}", texts.join("\n---\n"))
    } else { String::new() };
    let instr_text = if !o.reader_prompt_file.is_empty() {
        std::fs::read_to_string(&o.reader_prompt_file).expect("read --reader-prompt-file")
    } else if !o.reader_prompt.is_empty() {
        o.reader_prompt.clone()
    } else {
        format!("{}{}\n\nA panel of {} independent agents has each reasoned about this problem.\nGive the final answer only:", o.prompt, panel, keep.len())
    };
    let instr = tk.encode(&(chat(&instr_text) + &o.assistant_prefix), true);
    let probe_active = !o.probe_spec.is_empty() && !o.out_path.is_empty();
    let mut probe_labels: Vec<String> = Vec::new();
    if probe_active {
        let (taps, execs, _, _) = parse_probe_spec(&o.probe_spec);
        let mut pc = engine::ProbeCollector::new(&eng.gpu, taps, execs, 1);
        pc.enabled = false;
        pc.last_only = true;
        *eng.probe.borrow_mut() = Some(pc);
    }
    let mut outs = Vec::new();

    // control: the same reader instruction, no bus
    eng.reset_stream(reader);
    let ctrl = swarm_reader(&eng, &tk, reader, &instr, 0, 0, o.n);
    if probe_active { probe_labels.push("control".into()); }
    let ctrl_hit = if o.reference.is_empty() { String::new() }
        else { format!(" score {}", if ctrl.text.contains(&o.reference) { "HIT" } else { "MISS" }) };
    println!("[swarm] control (no bus): {:.0} ms prefill, {:.0} ms / {} tok = {:.1} tok/s{}  answer {:?}",
             ctrl.prefill_ms, ctrl.decode_ms, ctrl.tokens.len(),
             ctrl.tokens.len() as f64 / (ctrl.decode_ms / 1e3).max(1e-9), ctrl_hit, ctrl.text.trim());
    eng.reset_stream(reader);

    if o.swarm_no_bus {
        println!("[swarm] --no-bus: agent phase only (control answer above)");
        if !o.out_path.is_empty() { let _ = std::fs::write(&o.out_path, &ctrl.text); }
        return outs;
    }
    if o.bus_mode.eq_ignore_ascii_case("none") {
        println!("[swarm] --bus-mode none: control only");
        if !o.out_path.is_empty() { let _ = std::fs::write(&o.out_path, &ctrl.text); }
        return outs;
    }
    let layout = inkling::swarm::BusLayout::parse(&o.bus_mode)
        .unwrap_or_else(|| { eprintln!("unknown --bus-mode '{}' (real|zero|shuffle|header|none)", o.bus_mode); std::process::exit(2) });
    cfg.publish = match o.bus_publish.to_ascii_lowercase().as_str() {
        "share" | "pin" => inkling::swarm::Publish::Share,
        "copy" => inkling::swarm::Publish::Copy,
        other => { eprintln!("unknown --bus-publish '{other}' (share|copy)"); std::process::exit(2); }
    };
    let gains: Vec<usize> = if gain_sweep { vec![1, 2, 4] } else { vec![cfg.gain] };
    let mut reference: Option<Vec<f32>> = None;
    for &g in &gains {
        cfg.gain = g;
        let agents: Vec<inkling::swarm::Source> = keep.iter().map(|&j| traces[j].source()).collect();
        eng.reset_stream(reader);
        let t = std::time::Instant::now();
        let bus = inkling::swarm::bus::publish_layout(&eng, &agents, reader, g, cfg.aperture, cfg.publish, layout);
        let publish_ms = t.elapsed().as_secs_f64() * 1e3;
        // admission check BEFORE any reader read
        inkling::swarm::bus::assert_bus_dense(&eng, reader, bus.pages, cfg.aperture)
            .unwrap_or_else(|e| panic!("[swarm] bus admission: {e}"));
        let p0 = bus.pages * 32;
        let min_kpos = if cfg.aperture == inkling::swarm::Aperture::Far { p0 } else { 0 };
        println!("[swarm] gain {g}: bus {} {} pages ({} tokens), p0 {p0}, publish {:.1} ms", layout.label(), bus.pages, bus.pages * 32, publish_ms);
        let out = swarm_reader(&eng, &tk, reader, &instr, p0, min_kpos, o.n);
        if probe_active { probe_labels.push(format!("{}_g{g}", layout.label())); }
        let dense = inkling::swarm::bus::assert_dense(&eng, reader, p0 + instr.len() - 1, min_kpos);
        println!("[swarm] gain {g}: post-forward dense invariant {:?}", dense);
        if dense.is_err() { panic!("[swarm] dense invariant failed: {:?}", dense); }
        match &reference {
            Some(r) => {
                let mean_abs: f32 = r.iter().zip(&out.logits).map(|(a, b)| (a - b).abs()).sum::<f32>() / r.len() as f32;
                let pl = inkling::swarm::softmax(r, eng.softcap);
                let ql = inkling::swarm::softmax(&out.logits, eng.softcap);
                println!("[swarm] gain {g} vs gain 1: mean |dlogit| {mean_abs:.4}, KLD {:.4}",
                         inkling::swarm::kld(&pl, &ql));
            }
            None => {
                reference = Some(out.logits.clone());
                let pl = inkling::swarm::softmax(&ctrl.logits, eng.softcap);
                let ql = inkling::swarm::softmax(&out.logits, eng.softcap);
                println!("[swarm] bus vs control: KLD {:.4}, ||dlogit||1 {:.2}",
                         inkling::swarm::kld(&pl, &ql),
                         ctrl.logits.iter().zip(&out.logits).map(|(a, b)| (a - b).abs()).sum::<f32>());
            }
        }
        let hit = if o.reference.is_empty() { String::new() }
                  else { format!(" score {}", if out.text.contains(&o.reference) { "HIT" } else { "MISS" }) };
        println!("[swarm] gain {g}: {:.0} ms prefill, {:.0} ms / {} tok = {:.1} tok/s{hit}  answer {:?}",
                 out.prefill_ms, out.decode_ms, out.tokens.len(),
                 out.tokens.len() as f64 / (out.decode_ms / 1e3).max(1e-9), out.text.trim());
        if o.bus_compare && layout == inkling::swarm::BusLayout::Real {
            // content control at the identical page layout: same reader, same positions, zero rows
            let real_logits = out.logits.clone();
            bus.release(&eng);
            eng.reset_stream(reader);
            let zero = inkling::swarm::bus::publish_layout(&eng, &agents, reader, g, cfg.aperture, cfg.publish,
                                                           inkling::swarm::BusLayout::Zero);
            inkling::swarm::bus::assert_bus_dense(&eng, reader, zero.pages, cfg.aperture)
                .unwrap_or_else(|e| panic!("[swarm] zero admission: {e}"));
            let zout = swarm_reader(&eng, &tk, reader, &instr, p0, min_kpos, o.n);
            if probe_active { probe_labels.push(format!("zero_g{g}")); }
            let d = inkling::swarm::kld(&inkling::swarm::softmax(&real_logits, eng.softcap),
                                        &inkling::swarm::softmax(&zout.logits, eng.softcap));
            let pd = zout.tokens.iter().zip(&out.tokens).take_while(|(a, b)| a != b).count();
            println!("[swarm] gain {g}: real vs zero content KLD {d:.4}, answer prefix shared {pd}/{}", out.tokens.len());
            zero.release(&eng);
            eng.reset_stream(reader);
            // re-publish the real bus so the release accounting below is unchanged
            let bus2 = inkling::swarm::bus::publish_layout(&eng, &agents, reader, g, cfg.aperture, cfg.publish, layout);
            let before = eng.paged.borrow().as_ref().unwrap().full.pages.live();
            bus2.release(&eng);
            let after = eng.paged.borrow().as_ref().unwrap().full.pages.live();
            println!("[swarm] gain {g}: release ok, live full pages {before} -> {after}");
            outs.push(out);
            continue;
        }
        let before = eng.paged.borrow().as_ref().unwrap().full.pages.live();
        bus.release(&eng);
        let after = eng.paged.borrow().as_ref().unwrap().full.pages.live();
        println!("[swarm] gain {g}: release ok, live full pages {before} -> {after}");
        if !o.out_path.is_empty() && !gain_sweep && !probe_active {
            let _ = std::fs::write(&o.out_path, &out.text);
        }
        outs.push(out);
    }
    if probe_active {
        save_probe_dir(&eng, &o.model, "prefill", &o.out_path, &probe_labels);
    }
    outs
}

fn paged_batch_size(o: &Opts) -> usize {
    let raw = o.batch.split(',').next().unwrap_or("4").parse::<usize>().unwrap_or(4);
    let clamped = raw.clamp(1, engine::MAX_BATCH);
    if std::env::args().any(|a| a == "-b" || a == "--batch") && raw > engine::MAX_BATCH {
        eprintln!("[inkling] batch-paged/serve-paged: clamping -b {raw} to max_batch={clamped}");
    }
    clamped
}

fn reject_kv_disk_in_paged(cmd: &str) {
    if engine::KV_DISK.load(std::sync::atomic::Ordering::Relaxed) {
        eprintln!("error: --kv-disk is not supported with {cmd} (use --host-cache-mib for Host-RAM KV spill)");
        std::process::exit(2);
    }
}

fn run_batch_paged(o: &Opts) {
    reject_kv_disk_in_paged("batch-paged");
    let streams = paged_batch_size(o);
    let kv8 = engine::KV8.load(std::sync::atomic::Ordering::Relaxed);
    // Reserve VRAM for DSpark weights + draft KV + SpecScratch inside the page-budgeted pool so
    // `serve-paged --dspark` never oversubscribes VRAM while keeping the full model weights budget.
    let extra_reserve_bytes = dspark_reserve_bytes(o, streams);
    let eng = Engine::load_with_opts(&o.model, LoadOpts {
        max_ctx: o.ctx,
        kv8,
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
        .with_stitch_pad(o.stitch_pad)
        .with_chunk_swa_replay(o.swa_replay)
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
            contexts: Vec::new(),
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
                     res.id, res.prompt_tokens, res.cached_tokens, res.tokens.len());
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
    let hot_note = if eng.hot_cache_bytes() > 0 {
        let (hits, misses, pf) = eng.hot_cache_stats();
        let tot = hits + misses;
        if tot > 0 {
            let pct = 100.0 * hits as f64 / tot as f64;
            format!(" | hot-cache {:.0} MiB: {hits}/{tot} ({pct:.1}% hit, {misses} miss, {pf} pf)", eng.hot_cache_bytes() as f64 / 1048576.0)
        } else { String::new() }
    } else { String::new() };
    let ws_note = if let Some((nl, ns, bytes, copies, hits)) = eng.weight_stream_stats() {
        format!(" | wstream {nl}L/{ns}s: {:.1} GiB ({copies} dma, {hits} hit)", bytes as f64 / (1u64 << 30) as f64)
    } else { String::new() };
    let proto_note = {
        let pd = eng.proto_mem_dispatches();
        let sd = eng.subq_dispatches();
        let sb = eng.subq_builds();
        match (pd > 0, sd > 0) {
            (true, true) => format!(" | proto-mem {pd} + subq2 {sd} ({sb} builds)"),
            (true, false) => format!(" | proto-mem {pd} dispatches"),
            (false, true) => format!(" | subq2 {sd} ({sb} builds)"),
            (false, false) => String::new(),
        }
    };
    eprintln!(
        "[inkling batch-paged] {} seqs (peak B={}) | prefill {} tok (+{} cached, {} hits) @ {:.1} tok/s | decode {} tok in {} steps @ {:.1} tok/s ({:.2} ms/step) | wall {:.2?} | pages free SWA {}/{} full {}/{}{}{}{}{}",
        outcomes.len(), st.peak_batch,
        st.prompt_tokens, st.cached_tokens, st.prefix_hits,
        st.prompt_tokens as f64 / st.prompt_time.as_secs_f64().max(1e-9),
        st.gen_tokens, st.decode_steps,
        st.gen_tokens as f64 / st.gen_time.as_secs_f64().max(1e-9),
        st.gen_time.as_secs_f64() * 1e3 / st.decode_steps.max(1) as f64,
        elapsed,
        st.free_swa_pages, st.total_swa_pages, st.free_full_pages, st.total_full_pages,
        cpu_note, hot_note, ws_note, proto_note,
    );
}

fn run_serve_paged_cli(o: &Opts) {
    reject_kv_disk_in_paged("serve-paged");
    let streams = paged_batch_size(o);
    let kv8 = engine::KV8.load(std::sync::atomic::Ordering::Relaxed);
    // Reserve VRAM for DSpark weights + draft KV + SpecScratch inside the page-budgeted pool so
    // `serve-paged --dspark` never oversubscribes VRAM while keeping the full model weights budget.
    let extra_reserve_bytes = dspark_reserve_bytes(o, streams);
    let eng = Engine::load_with_opts(&o.model, LoadOpts {
        max_ctx: o.ctx,
        kv8,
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
        stitch_pad: o.stitch_pad,
        chunk_swa_replay: o.swa_replay,
        host_cache_mib: o.host_cache_mib.unwrap_or(serve::DEFAULT_HOST_CACHE_MIB),
        ikv_paths: o.ikv_paths.clone(),
        cpu_offload: o.cpu_offload,
        spec,
        model_id,
        vision,
    };
    serve::run_serve_paged(&eng, tk, cfg);
}

fn expand_ikv_arg(path: &str, out: &mut Vec<String>) {
    let p = std::path::Path::new(path);
    if !p.is_dir() {
        out.push(path.to_string());
        return;
    }
    fn walk(dir: &std::path::Path, acc: &mut Vec<std::path::PathBuf>) {
        if let Ok(rd) = std::fs::read_dir(dir) {
            let mut entries: Vec<_> = rd.filter_map(Result::ok).map(|e| e.path()).collect();
            entries.sort();
            for e in entries {
                if e.is_dir() {
                    walk(&e, acc);
                } else if e.extension().and_then(|s| s.to_str()) == Some("ikv") {
                    acc.push(e);
                }
            }
        }
    }
    let mut found = Vec::new();
    walk(p, &mut found);
    for f in found {
        out.push(f.to_string_lossy().into_owned());
    }
}

fn run_pack_ikv(o: &Opts) {
    if o.pack_list.is_empty() && o.out_path.is_empty() {
        eprintln!("pack-ikv requires --out PATH or --pack-list FILE");
        std::process::exit(2);
    }
    let kv8 = engine::KV8.load(std::sync::atomic::Ordering::Relaxed);
    let eng = Engine::load_with_opts(&o.model, LoadOpts {
        max_ctx: o.ctx,
        kv8,
        streams: 1,
        page_budget: Some(PageBudget::from_env()),
        ..Default::default()
    });
    set_loop_cd(&eng, o);
    let tk = Tokenizer::load(&eng.g);
    let opts = inkling::ikv::PackOpts {
        bos_sink: o.bos_sink,
        include_seam: !o.no_swa_seam,
        squads: o.ikv_squads,
        ..Default::default()
    };
    if !o.pack_list.is_empty() {
        let list = std::fs::read_to_string(&o.pack_list)
            .unwrap_or_else(|e| { eprintln!("read --pack-list {}: {e}", o.pack_list); std::process::exit(2); });
        let t_all = std::time::Instant::now();
        let (mut ok, mut skip, mut tot_tok, mut tot_bytes) = (0usize, 0usize, 0usize, 0u64);
        for (idx, line) in list.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') { continue; }
            let Some((src, dst)) = line.split_once('\t') else {
                eprintln!("--pack-list line {}: expected `src<TAB>dst`", idx + 1);
                std::process::exit(2);
            };
            let text = match std::fs::read_to_string(src) {
                Ok(s) => s,
                Err(e) => { eprintln!("[pack-ikv] skip {src}: {e}"); skip += 1; continue; }
            };
            let dst_p = std::path::Path::new(dst);
            if let Some(par) = dst_p.parent() { let _ = std::fs::create_dir_all(par); }
            let t0 = std::time::Instant::now();
            match inkling::ikv::pack_ikv(&eng, &tk, &text, src, opts, dst_p) {
                Ok(hdr) => {
                    let bytes = std::fs::metadata(dst_p).map(|m| m.len()).unwrap_or(0);
                    ok += 1;
                    tot_tok += hdr.n_tokens as usize;
                    tot_bytes += bytes;
                    println!(
                        "[pack-ikv {ok}] {dst} ({:.2} MiB, {}/{} tok, {} pg, squads={}, bos={}, {:.2?})",
                        bytes as f64 / 1048576.0, hdr.n_content_tokens, hdr.n_tokens, hdr.n_pages, hdr.n_cold_pages, hdr.bos_stripped, t0.elapsed()
                    );
                }
                Err(e) => {
                    eprintln!("[pack-ikv] skip {src}: {e}");
                    skip += 1;
                }
            }
        }
        println!(
            "[inkling pack-ikv] batch done: {ok} packed, {skip} skipped, {tot_tok} tok, {:.2} MiB in {:.2?}",
            tot_bytes as f64 / 1048576.0, t_all.elapsed()
        );
        return;
    }
    let t0 = std::time::Instant::now();
    let label = if !o.reference.is_empty() { o.reference.as_str() } else { o.out_path.as_str() };
    let hdr = inkling::ikv::pack_ikv(&eng, &tk, &o.prompt, label, opts, std::path::Path::new(&o.out_path))
        .unwrap_or_else(|e| { eprintln!("pack-ikv failed: {e}"); std::process::exit(1); });
    let bytes = std::fs::metadata(&o.out_path).map(|m| m.len()).unwrap_or(0);
    println!(
        "[inkling pack-ikv] wrote {} ({:.2} MiB, v{}, {}/{} tok, {} full pages, {} squad cold pages, {} swa seam pages, desc={} B, bos_stripped={}, mode={}, {:.2?})",
        o.out_path, bytes as f64 / 1048576.0, hdr.version, hdr.n_content_tokens, hdr.n_tokens, hdr.n_pages, hdr.n_cold_pages, hdr.n_swa_pages, hdr.desc_bytes, hdr.bos_stripped, hdr.mode.name(), t0.elapsed()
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
        "path={} version={} mode={} label={:?} content_tokens={} tokens={} pages={} slots={} page_bytes={} flags=0x{:x} squads={} cold_pages={} desc_bytes={} bos_stripped={} swa_pages={} swa_slots={} swa_page_bytes={} cs_bytes={} seam_bytes={} model_fp=0x{:016x} token_hash=0x{:016x} payload_bytes={}",
        target, h.version, h.mode.name(), h.label, h.n_content_tokens, h.n_tokens, h.n_pages, h.n_full, h.page_bytes,
        h.flags, h.has_squads(), h.n_cold_pages, h.desc_bytes, h.bos_stripped, h.n_swa_pages, h.n_swa_slots, h.swa_page_bytes, h.cs_bytes, h.seam_bytes(),
        h.model_fp, h.token_hash, h.payload_bytes()
    );
}
