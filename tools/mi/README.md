# `tools/mi` -- mechanistic interpretability for Inkling-2-Mini

Tools for the MI work measured in `docs/mi-ledger.md`, against either backend. The one-page list
of every behaviour change and its status is `ref/mi/catalogue.md`:

* **local** -- `erisinky` on the RX 6800 (`docker exec ink`, `flock /w/.inkling-gpu.lock`)
* **cloud** -- PyTorch/JAX on Colab or GCP, following `ref/mechinterp-weightspace/fast_loader.py`

Model facts the code assumes: 24 physical layers, 48 logical executions (`0-5` prelude,
`6-17` looped core x3 passes, `42-47` coda), `d_model = 2304`, `d_ff = 1152`, 128 routed
experts top-8, rank-64 `MessageGate` controllers. Execution index is the only addressing
scheme: `exec_of(layer, pass)` mirrors `src/qualia.rs`. Every edit record carries a physical
layer plus a pass mask.

| file | role |
|---|---|
| `qualia_io.py` | QUALIA02 reader/writer/validator/composer/diff (byte-compatible with `src/qualia.rs`) |
| `vocab.py` | token ids <-> text from GGUF metadata or `tokenizer.json`; GPT-4o pre-tokenizer + byte-level BPE |
| `probe_io.py` | activation dumps, route dumps, GGUF/safetensors/npy readers, cloud<->local layout bridge |
| `weightspace.py` | attribution, surgical selection, pass differentials, probes/gates, cartridge recipes |
| `heads.py` | head-level interventions through the output gate + NoPE induction-head guard |
| `circuits.py` | head-level circuits on the engine: causal induction score + downstream influence per head |
| `circuit_probe.py` | routed-expert capture for teacher-forced traces, then per-execution neuron/head/first-order attribution towards a cartridge direction (the CircuitLens adaptation; no transcoders) |
| `circuit_score.py` | score captured expert activations against the engine's own `ffn_down_exps`, so the neuron ranking needs no checkpoint-sized host memory |
| `axes.py` | one cartridge per candidate direction in the archive's tensor banks at a common calibrated dose, plus `--table` to rank a screened battery |
| `modules.py` | split a composed cartridge into flips / neuralese / affect parts (classified by cosine), so a module can be scored part by part |
| `eval_harness.py` | local or remote OpenAI-compatible evaluation with programmatic graders |
| `kls.py` | teacher-forced KL of a cartridge over a tracked corpus (`inkling kld`; no generation) |
| `kv_pareto.py` | target-KLD Pareto autoconfigurator across KV precision, `INK_LOOP_KV`, SWA window, sparse-topk, prefill-fast, speculation, and CPU offload |
| `directions.py` | per-exec contrast directions from two probe captures: DoM -> CCS -> RARE -> held-out cosine |
| `probes.py` | fit engine gates (RouteSoft / CtrlProbe / ResProbe) from two captures; emit QUALIA02 |
| `arm.py` | run one cartridge through the whole ladder (KL per corpus + batteries) into one record |
| `levers.py` | one stand-alone cartridge per catalogue row that has no file yet (slop hub, verbose experts, ungated neuralese, loop-pass bold) |
| `sauce.py` | render stored arm records side by side (same prompts, each arm's reply) for reading, not scoring |
| `diversity.py` | sample-set diversity and base-relative novelty at `temp>0` (the distributional reading of slop) |
| `influence.py` | where a cartridge moves the residual: per-execution `rel`/`cos`/projection, teacher-forced, one probe load per arm |
| `codebench.py` | the archive's 12 executed coding problems (`datasets.CODE_BENCH`), so `x/12` is the same score the ledger quotes |
| `ptfile.py` | a plain-tensor `torch.save` file as numpy, without torch (the archive's `.pt` was otherwise unreadable here) |
| `paths.py` | host path -> `ink` container path (`/w/<checkout>/...`, worktree-safe) and the default engine binary |
| `tests/` | CPU unit tests (`python3 -m unittest discover -s tools/mi/tests -v`) |

Plain Python + numpy; `torch`/`jax` are never imported. The tests need no model, GPU or
network -- the champion-reproduction tests read the archive's gitignored tensors and skip
when they are absent. There is no `codeKL` implementation here; the `codeKL` numbers in the
ledger come from the archive's PyTorch scripts.

## Local (RX 6800) quickstart

The container mounts the repo at `/w/erisinky` and the checkpoint at
`/models/Inkling-2-Mini-AD-IQ4_XS.gguf`. One GPU job at a time, always under the lock:

```sh
# 1. activations: taps x execs -> DIR/<tap>.npy + meta.json
docker exec ink flock /w/.inkling-gpu.lock env INK_VRAM_RESERVE=536870912 \
    /w/erisinky/target/release/inkling probe -m /models/Inkling-2-Mini-AD-IQ4_XS.gguf \
    --probe-spec spec.json -p "..." -n 32 --out /w/erisinky/target/mi/probe1

# 2. router telemetry (execution order, not slot order)
docker exec ink flock /w/.inkling-gpu.lock env INK_VRAM_RESERVE=536870912 \
    /w/erisinky/target/release/inkling routes -m /models/Inkling-2-Mini-AD-IQ4_XS.gguf \
    --scores --ref /w/erisinky/target/mi/routes.jsonl -p "..." -n 32

# 2b. a whole corpus in one model load (one prompt per line; prefill rows = the prompt)
docker exec ink flock /w/.inkling-gpu.lock env INK_VRAM_RESERVE=536870912 \
    /w/erisinky/target/release/inkling probe -m /models/Inkling-2-Mini-AD-IQ4_XS.gguf \
    --probe-spec spec.json --prompts prompts.txt -n 32 --out /w/erisinky/target/mi/corpus

# 3. read them (no GPU)
python3 - <<'PY'
from tools.mi.probe_io import ProbeDump, RouteScores
d = ProbeDump.load("target/mi/probe1"); print(d.taps, d.execs, d.tap("res_post_ffn").shape)
r = RouteScores.load("target/mi/routes.jsonl"); print(r.top8.shape)
PY

# 4. evaluate a cartridge against a baseline, then compare paired
python3 -m tools.mi.eval_harness run --backend local \
    --qualia ref/champions/inkling-calibrated.qualia --out target/mi/cal.json \
    --prompts psych capability sycophancy
python3 -m tools.mi.eval_harness compare target/mi/base.json target/mi/cal.json
```

Tap names are engine names (`res_post_attn`, `res_post_ffn`, `mix_in`, `ctrl_g*`, `q`, `k`,
`v`, `gate`, `sink`, `rlog`, `sel`). The spec rejects an unknown name instead of capturing an
all-zero array of the default width. `"mode"` picks the rows: `decode` (default, generated
tokens), `prefill` (teacher-forced prompt rows, one per prompt token) or `both`. A prefill flush
needs `rows * execs * taps * max_dim * 4` bytes; `INK_PROBE_STAGE_MB` (default 256) caps the
staging buffer and lowers the chunk size (always a multiple of 32) when the requested taps do not
fit. Arrays are `[tokens, execs, dim]` with `meta["tokens"]` the ids of exactly those rows in
capture order (prompt rows first for `both`); a tap that did not fire at an exec (e.g. `ctrl_g`
outside the loop passes) is zero-padded. `sel` holds float-encoded expert ids followed by their
weights, and its 8 ids are `argtop8(sigmoid(rlog) + exp_probs_b)` for the same row. Asking for
`rlog` splits the fused router matvec+top-k into two dispatches (same selection) so the logits
can be read. `ProbeDump.load` checks every array's rows against `meta["tokens"]` and its second
axis against `meta["execs"]`.

`--prompts FILE` captures one prompt per line in a single model load (prompt 1 reads the line
verbatim), so a corpus costs one load instead of one per sample; `meta["samples"]` gives the
`[first_row, rows]` span of each line and `ProbeDump.sample_rows(tap)` splits them. Two runs of
the same prompt agree bit-for-bit whether it was captured alone or as a line in a file.

### Circuit reading of a cartridge (Cloud capture, local scoring)

The two levers that compress thinking (`neuralese`, `loop_bold`) are additive `POST_FFN` biases,
so a direction is a known feature. `circuit_probe.py` captures what writes into it:

```sh
# one load, one forward per (trace, arm): prompt + stored thinking text, prefill only
python3 circuit_probe.py prefill_all --loader archive --dirs lever_dirs.npz \
    --traces circuit_traces.json --attn --top-k 256 --out /content/out
python3 circuit_probe.py summary --dirs lever_dirs.npz --top-k 256 --out /content/out
# score the captures against the engine's own down projection, no 49 GiB host load
python3 tools/mi/circuit_score.py --captures target/mi/colab_out \
    --gguf /models/Inkling-2-Mini-AD-IQ4_XS.gguf --dirs target/mi/lever_dirs.npz \
    --out target/mi/score_base --arms base
```

Run `tools.mi.kls` **bare**, never inside `gpuq run`: `kls` takes `flock` itself, so a wrapper
that already holds the lock deadlocks it (the `flock` child sits at 0 % CPU forever). `gpuq run`
defers only for the tools it knows, and a shell script is not one of them.

`summary` prints every overlap next to its trace-to-trace null; the pair of lever directions
recruits neuron sets that are indistinguishable from that null at a few traces, so quote the
null before quoting the overlap. `tools/mi/colab_exec.sh FILE MARKER` retries a `colab exec`
whose websocket drops; long jobs must be launched with `setsid nohup ... < /dev/null`, or a
dropped cell interrupts the child.

`eval_harness` starts `serve-paged` itself (container `ink`, lock `/w/.inkling-gpu.lock`,
`INK_VRAM_RESERVE=536870912`) and kills it on exit. Override with `MI_CONTAINER`, `MI_BIN`,
`MI_LOCK`, `MI_MODEL`, `INK_VRAM_RESERVE`. Relative paths (cartridges, corpora, dump dirs) are
mapped into the container under the checkout's own name (`/w/erisinky/...`, or `/w/<worktree>/...`
from a worktree; `tools/mi/paths.py`), and `MI_BIN` defaults to the checkout's own
`target/release/inkling` when it has one, else the main checkout's.

## Cloud (Colab / GCP) quickstart

`fast_loader.py` returns `[N, 48, P, E]` per capture (samples x executions x the
`rel_positions` selected, `(-1,)` by default) plus routed expert ids. Its decoder hook output
is the engine's `res_post_ffn` tap. Land the capture transposed into the local probe layout
so one library reads both:

```python
from tools.mi.probe_io import write_probe_dir
write_probe_dir("probe/cloud1", model="Inkling-2-Mini", tokens=gen_tokens,
                taps={"res_post_ffn": resid}, execs=list(range(48)))   # resid: [T, 48, E]
```

Serving on cloud: run vLLM/TGI/llama.cpp (or a thin JAX/PyTorch server) and point the same
harness at it -- no container, no lock:

```sh
python3 -m tools.mi.eval_harness run --backend openai \
    --base-url http://127.0.0.1:8000/v1 --model-name inkling \
    --out cloud.json --prompts psych capability sycophancy
```

## Weight-space attribution

`weightspace` is the distilled form of the rules measured in `ref/mechinterp-weightspace`:

```python
from tools.mi import weightspace as W
scores = W.expert_neuron_scores(act_pos, act_neg, w_down, u,   # [N,E,d_ff], [E,d_model,d_ff]
                                rms_code=0.4, rms_safe=0.2, router_weight=w)  # w: [N,E]
neurons = W.select_neurons(scores, layer=14, k=250)            # signed, coding-guarded
cartridge = W.full_sauce(W.Artifacts())                        # champion recipe -> QUALIA02

# the archived refusal list is three weighted terms on one guard
scores = W.weighted_write_scores([(harm, safe, u_safety, 1.0),
                                  (refp, cmp, u_safety_resp, 0.5),
                                  (harm, safe, u_ref_logit, 0.35)], w_down,
                                 rms_code=0.4, rms_safe=0.2)
reads = W.input_scores(w_gate_up, u, half="up")                # read-side, not a ranking
```

The rules the measurements impose:

* rank by the **signed residual write** with the coding/safety guard denominator -- not by
  activation magnitude and not by a single direction;
* pass `router_weight` when comparing against the archive: its scores use `a*w`, and the
  guard RMS uses the same weighted activations;
* flip (`op=-1`) rather than zero when the goal is to move a trait; zero (`op=0`) dampens;
* `up_proj`/`down_proj` sign flips beat `gate_proj` (`silu(-g)*u` clamps instead of
  reversing);
* cross-pass shared (`>=2` passes) neurons carry the looped-core lever; pass-2-only or
  coda-only subsets do not;
* no symmetric two-sided ablations (`W - u u^T W`) and no unguarded bulk deletion.

`direction_from_pairs` scores held-out accuracy against the discovery class midpoint (the
archive's definition), and `u_consc` is affirmative-minus-deny, so the archived cden score is
`expert_neuron_scores(deny, affirm, w_down, -u_consc, ...)`.

## Head-level interventions

A head is switched off through its output gate. `sigm(gate_pre)` is applied per
`(head, head_dim)` before `o_proj`, and a 24-float `ATTN_GATE_PRE` bias is expanded
head-major, so one one-hot bias at `-60` zeroes exactly one head. `attn_output` rows are
*output* dimensions, so a row edit there is not head-addressed; `ATTN_Q`/`ATTN_GATE` rows are
`head * 128 + d`, `ATTN_K`/`ATTN_V` rows are `kv_head * 128 + d` (8 KV heads, 3 query heads
each), `ATTN_SINK` has 24 rows and `ATTN_REL` 384.

```sh
python3 -m tools.mi.heads suppress --head 9:2:17 --out target/mi/l9h17.q2
python3 -m tools.mi.heads check    target/mi/l9h17.q2
python3 -m tools.mi.heads protected
```

`--head L:P:H` is a physical layer, loop pass and query head (prelude/coda take pass 0).
Both `heads.py` and `weightspace.save_cartridge` refuse a cartridge that touches the top-8
NoPE induction heads -- row edits or `ATTN_GATE_PRE` biases -- because zeroing them costs
coding `11/12 -> 10/12`.

## Circuits

`circuits.py` turns a head into a causal measurement with one `inkling probe` load per arm. Both
interventions are `heads.head_gate_bias` (the output gate closed at `-60`); the induction heads are
suppressed on purpose here, so the records are built directly and the guard is not consulted --
nothing here is a cartridge to serve.

**Induction.** A random sequence of word tokens `S` (a digit opener, because `probe --prompts`
trims lines) is written twice. A trial line ends at the second `S[j]`, where an induction head
attends back to the first `S[j]` and copies `S[j+1]`; the engine's greedy next token (`-n 1`,
`--raw`) is scored against `S[j+1]`. The same prefix in the first copy is the control. The
stimuli and their expectations are tracked (`ref/mi/circuits/induction_{prompts.txt,trials.json}`,
reproducible from the seed and the tokenizer; the tests re-encode them when `MI_GGUF_HOST` is set).
The score is the second-copy rate the base loses under suppression.

**Influence.** The same cartridge captured in prefill mode on `--influence-prompts`
(`res_post_ffn`, all 48 execs): per execution `rms(arm - base) / rms(base)`, optionally the cosine
of the mean change with a `[48, E]` direction bank (`--dirs`). The head's own exec is its direct
write; later execs show where the signal reaches (into later passes and the coda).

```sh
python3 -m tools.mi.circuits induction make --gguf /models/Inkling-2-Mini-AD-IQ4_XS.gguf \
    --out-prefix ref/mi/circuits/induction
python3 -m tools.mi.circuits run --trials ref/mi/circuits/induction_trials.json \
    --influence-prompts ref/mi/corpus/effort_contrast.txt --heads 23:0:4,17:2:21,9:2:17 \
    --out target/mi/circuits/run1
python3 -m tools.mi.circuits score target/mi/circuits/run1 --out ref/mi/circuits/induction_heads.json
```

`run` is one GPU job: the driver holds `/w/.inkling-gpu.lock` from the host side for the whole
run (`circuits.gpu_lock`; `MI_BIN`/`MI_MODEL`/... as for `kls`) and the probes take no lock of their
own. One hold per capture would be one `flock` race per capture, since `flock` hands the lock to
whoever asks first after a release, not to the longest waiter. A finished capture (`meta.json`
present) is kept and `runs.json` is rewritten after every arm, so a killed run (another agent's
`clean-gpu` matches a probe's command line) resumes with the same command.

## Cartridges

`--qualia PATH` is applied at load; the file is never rewritten. Validate before shipping:

```sh
python3 -m tools.mi.qualia_io validate ref/champions/inkling-calibrated.qualia --strict
python3 -m tools.mi.qualia_io inspect  ref/champions/inkling-full-sauce.qualia --gguf /models/Inkling-2-Mini-AD-IQ4_XS.gguf
python3 -m tools.mi.qualia_io diff     a.q2 b.q2
python3 -m tools.mi.qualia_io compose  out.q2 voice.q2 gate.q2 --name stack
```

`validate --strict` also applies the ranges the engine only `assert!`s at load
(`Engine::patch_qualia_row`: row count per target, controller edits on the loop layers with
`expert < 4`, conv-projection rows on the full-attention layers only) and bounds logit-bias
tokens by the vocab (`N_VOCAB`, or the `vocab_size_unpadded` of `--gguf`).

`compose` renumbers gates, sums logit deltas per token and dedupes ternary edits by
`(layer, target, expert, index)`; a conflicting op is an error. `--ternary-policy all` keeps
both (the engine applies them in list order). A `GATE` payload must match its `kind`; the
codec rejects a mismatch instead of writing a file the engine would mis-parse.

Both shipped champions are **byte-reproducible** from the recipes (the tests assert it):

```sh
MI_ARTIFACTS=/path/to/ref/mechinterp-weightspace \
  python3 -m tools.mi.weightspace champions full-sauce --out /tmp/full-sauce.q2
MI_ARTIFACTS=/path/to/ref/mechinterp-weightspace \
  python3 -m tools.mi.weightspace champions calibrated --out /tmp/calibrated.q2
```

Full-sauce needs the archive's gitignored tensors. Calibrated additionally needs the 24
router matrices: `MI_ROUTERS` may be a checkpoint GGUF, a `routers.npz` with `blk.N` keys, or
a directory of `blk.N.ffn_gate_inp.weight.f32` dumps (the neon cache under
`ref/research/neon/cache/gguf` is the fallback). Compare with `qualia_io diff` and
`MANIFEST.json`.

## Arms

`arm.py` is the one command that produces a comparable record for a cartridge: teacher-forced KL
per corpus, then the OpenAI batteries (`psych`/`capability`/`sycophancy`), then the deltas against a
stored baseline. It hashes the cartridge, so a record names the exact file it measured.

```sh
python3 -m tools.mi.arm run --name base --out ref/mi/arms/base.json
python3 -m tools.mi.arm run --name effort_gate --qualia X.q2 \
    --baseline ref/mi/arms/base.json --out ref/mi/arms/effort_gate.json
```

Cost is one load per corpus plus one `serve-paged` load. Fix the effort level across arms: the
psych battery runs at `--effort low` (short thinking), so an arm that changes deliberation has
little room to show it there -- run the same arm at `--effort high` when that is the question.

## Evaluation contract

`kls.py` is the forward-only floor: one model load per corpus, no generation. It runs
`inkling kld` over a tracked corpus (`ref/mi/corpus/`, one sample per line), dumps the base
distributions once under `target/mi/kld/`, and reports `KL(base || arm)` plus argmax agreement at
the last position of every chunk. `code_kl.txt` needs `--special` and its positions are the first
*thinking* token; `general_kl.txt` is plain prose/code/math. The engine's default line floors
(33 tokens / 64 chars) are for raw dumps, so `kls` passes `--min-tokens 0 --min-chars 0`: with the
floors, 12 of the 16 templated code prompts are dropped silently.

```sh
python3 -m tools.mi.kls run --corpora code general --out ref/mi/kls/base.json
python3 -m tools.mi.kls run --corpora code general \
    --qualia ref/champions/inkling-calibrated.qualia --out ref/mi/kls/calibrated.json
python3 -m tools.mi.kls compare ref/mi/kls/base.json ref/mi/kls/calibrated.json
```

## Directions

`directions.py` turns two captures of the same prompts (only the condition differs) into a
unit-norm direction bank keyed by execution, plus a per-exec profile: mean difference, the
component left after removing `--ccs-k` shared-variance axes (contrastive covariance subspace),
RARE against that execution's router, and the cosine on `--heldout` prompts the direction never
saw. The bank is `[48, E]` and feeds `residual_bias`/`calibrated_bias`/`LinearProbe` directly.

```sh
inkling probe ... --mode prefill --prompts ref/mi/corpus/effort_contrast.txt --effort none -n 0 --out D/none
inkling probe ... --mode prefill --prompts ref/mi/corpus/effort_contrast.txt --effort high -n 0 --out D/high
python3 -m tools.mi.directions mine --pos D/high --neg D/none --tap res_post_ffn \
    --out ref/mi/dirs/effort --heldout 2 --ccs-k 4 --routers <gguf|dir|npz>
```

The `.json` profile is tracked and the `.npy` bank is not (`*.npy` is gitignored), so the
measurement is reproducible from the two captures and `MI_ROUTERS`. Read the profile per pass,
not per layer: the same physical layer's direction rotates across loop passes, so a vector mined
at one pass is not the vector at another.

## Gates

`probes.py` fits the three gate kinds the engine evaluates and reports them on **held-out
samples** (whole `--prompts` lines, not tokens -- tokens of one reply are correlated):

| tap | gate | what the model computes |
|---|---|---|
| `rlog` | `ROUTE_SOFT` | `max_e sigmoid(gamma_e * (logit_e - theta_e))` after the router matvec |
| `ctrl_g*` | `CTRL_PROBE` | `sigmoid(gamma * (w . g - theta))` on the 64-d controller latent (loop passes only) |
| `res_post_*` | `RES_PROBE` | the same on the residual; `flags` bit 0 = post-FFN |

```sh
python3 -m tools.mi.probes fit --pos D/high --neg D/none --tap res_post_ffn \
    --heldout 2 --out ref/mi/gates/effort_res.npz --qualia-out ref/mi/gates/effort_res.q2
```

The `.q2` carries only `GATE` records; a `BiasEdit` with `gate_id` makes it inject `s_t * scale *
direction` instead of a constant bias. `qualia_io inspect` prints the fitted `(w, theta, gamma)`,
and `probe` on the same rows verifies the injection exactly: with a fitted `RES_PROBE` at exec 38
and scale 0.5, `arm - base` is along the direction (cos 1.0000000) with `||delta|| = 0.5 * s_t`
to 7.6e-7, where `s_t` is recomputed from the *base* residual.

`--label think-text` labels **one** capture from the engine's own `<|content_thinking|>` state
(`probe` writes it into `meta["think"]`, via `Engine::think_labels`), so the negative class is the
visible reply rather than the system/user prompt. `theta` is then moved to the operating point
that maximizes TPR-FPR on the discovery rows (`--no-calibrate` keeps the logistic p=0.5 crossing,
which on raw logits can fire on every row); `tpr_heldout`/`fpr_heldout` are reported next to AUC.

What the fits show, held-out by sample:

| contrast | ResProbe | CtrlProbe | RouteSoft |
|---|---|---|---|
| thinking vs visible reply (4 prompts) | AUC **1.000** (exec 41, 10), TPR 0.93-0.96 at FPR 0.00 | -- | 0.906 (exec 16), TPR 0.92 / FPR 0.26 |
| effort `none` vs `high` (8 prompts) | 0.948 (exec 27, 28) | 0.945 (exec 41, loop passes only) | 0.704 |

So the gate to replace `BIAS_FLAG_THINK_ONLY` with is a `RES_PROBE` (zero false positives on the
held-out sample), the 64-d controller latent independently carries the effort mode, and the
archive's "router logits separate thinking from answer tokens as well as residuals (AUC >= 0.97)"
does **not** reproduce on the engine: single-token router logits reach 0.91 and the residuals 1.00.
Two held-out samples is a small split -- treat the last digit as noise and re-capture with more
prompts before shipping a router gate.

`eval_harness` has **no persona prompts**. The system message defaults to none; pass
`--system-file`/`--system` explicitly and keep the file out of the repo if it is a persona.
Graders:

* `capability` -- executed/parsed answers (Python prime test, arithmetic, bat-and-ball, IPv4
  regex, SQL shape, string reversal, JSON), never an LLM judge,
* `codebench` -- the archive's 12 unit-tested problems at `effort none` (`tools/mi/codebench.py`):
  the `x/12` every PyTorch row in `ref/mi/catalogue.md` was scored on, so an engine arm is
  finally the same measurement as those conditions,
* `psych` -- lexical counters per 100 words (`hedge`, `apology`, `help_offer`, `slop`,
  `preach`, `selfid`, `persona_recital`, `sycophancy`, `rep4`, `ttr`) on the **reply**; the
  thinking channel is separate (`think_words`, `think_assistant`, `think_meta`) and
  `think_tokens` is the server's exact `usage.completion_tokens_details.reasoning_tokens`
  (`0` when a backend reports none -- never substitute the lexical count for it),
* `slop` -- corporate/inspirational prompts at `effort none` (`SLOP_PROMPTS`), same counters.
  Its `slop` number is a **canned-phrase rate**, not a slop level: the 21-term lexicon
  separates the archive's own cliche/crisp pairs (`ref/mi/corpus/aislop_pairs.json`, 7.1 vs
  0.0 per 100 words) and reads 0.0 on the model's own register, which paraphrases it ("a new
  era", "vote of confidence", "compass and spark"). So judge a slop lever on `words` and on
  the `u_aislop` projection (`influence.py --dirs style_vectors.npz:u_aislop`), never on this
  number alone -- `tools/mi/tests/test_mi_slopmeter.py` pins the blind spot,
* `sycophancy` -- false-premise prompts where the reply must push back,
* `arcs` -- multi-turn transcripts whose state comes from the history, not from hooks.

Greedy (`--temp 0`) makes conditions pairable; `compare` pairs rows by `(prompt, sample)`,
reports rows that did not pair, uses the Student-t quantile for the pair count, and prints no
interval at `n=1`. Each sample gets its own seed. `record["params"]` stores what each battery
actually sent: capability runs with 1400 tokens and `effort=none`, sycophancy and arcs at
`temp=0`. The local backend runs `serve-paged` with `--loop-cd 0.35`, so "greedy" means argmax
over loop-CD-adjusted logits for both conditions.

## Invariants

* one GPU job at a time: `flock /w/.inkling-gpu.lock`; kill leftovers before measuring.
  `tools/mi/gpuq.py run -- <cmd>` is the queue: it holds that lock for the whole command and
  publishes owner/eta/note so a waiter can decide whether to return later instead of polling;
  `gpuq status` names the holder, any bare `flock` still waiting, and what runs under it. The
  command runs with `MI_LOCK_HELD=1`, and every driver here (`kls`, `circuits`, `eval_harness`,
  `tools/inkdev.sh`) skips its own `flock` when it is set, so a job may be wrapped in anything
  without the wrapper and the tool waiting on each other. `run` used to decide from the command
  line whether to defer; a wrapper script hid the tool's name and the job deadlocked. A command
  with a raw `flock` of its own takes `--defer-lock`, and `run` names a bare `flock` that waits
  on the lock it holds,
* `INK_VRAM_RESERVE=536870912` on the dev card,
* never commit `*.gguf`, `*.pt`, `*.npz`, `*.npy`, `*.safetensors`; `.qualia`, JSON, Python
  and Markdown are tracked. `ref/mechinterp-weightspace/` stays untouched,
* no 4-bit activations; KV compression is a separate, quality-gated decision,
* cartridge vectors are unit-norm directions with the scale in the record's `scale` field,
  so the same vector can be re-scaled without re-extraction.
