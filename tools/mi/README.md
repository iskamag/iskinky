# `tools/mi` -- mechanistic interpretability for Inkling-2-Mini

One toolchain for the same MI work on both backends:

* **local** -- `erisinky` on the RX 6800 (`docker exec ink`, `flock /w/.inkling-gpu.lock`)
* **cloud** -- PyTorch/JAX on Colab or GCP, following `ref/mechinterp-weightspace/fast_loader.py`

Model facts the code assumes (see `docs/mi-ledger.md`): 24 physical layers, 48 logical
executions (`0-5` prelude, `6-17` looped core x3 passes, `42-47` coda), `d_model = 2304`,
`d_ff = 1152`, 128 routed experts top-8, rank-64 `MessageGate` controllers. Execution index
is the only addressing scheme: `exec_of(layer, pass)` in `qualia_io.py` mirrors
`src/qualia.rs`.

| file | role |
|---|---|
| `qualia_io.py` | QUALIA02 reader/writer/validator/composer/diff (byte-compatible with `src/qualia.rs`) |
| `vocab.py` | token id <-> token string from GGUF metadata or `tokenizer.json`, byte-level BPE decode/encode |
| `probe_io.py` | activations, routes, GGUF/safetensors/npy weights, cloud<->local layout bridge |
| `weightspace.py` | attribution, surgical selection, loop-pass differentials, probes/gates, cartridge recipes |
| `heads.py` | head-level attention interventions through the output gate + NoPE induction-head guard |
| `eval_harness.py` | local or remote OpenAI-compatible evaluation with programmatic graders |
| `tests/` | CPU unit tests (`python3 -m unittest discover -s tools/mi/tests -v`) |

Everything is plain Python + numpy; `torch`/`jax` are never imported. No model, GPU or
network is needed for the tests.

## Local (RX 6800) quickstart

The container mounts the repo at `/w/erisinky` and the checkpoint at
`/models/Inkling-2-Mini-AD-IQ4_XS.gguf`. One GPU job at a time, always under the lock:

```sh
# 1. activations: taps x execs -> DIR/<tap>.npy + DIR/meta.json
docker exec ink flock /w/.inkling-gpu.lock env INK_VRAM_RESERVE=536870912 \
    /w/erisinky/target/release/inkling probe -m /models/Inkling-2-Mini-AD-IQ4_XS.gguf \
    --probe-spec spec.json -p "..." -n 32 --out /w/erisinky/target/mi/probe1

# 2. router telemetry (execution order, not slot order)
docker exec ink flock /w/.inkling-gpu.lock env INK_VRAM_RESERVE=536870912 \
    /w/erisinky/target/release/inkling routes -m /models/Inkling-2-Mini-AD-IQ4_XS.gguf \
    --scores --ref /w/erisinky/target/mi/routes.jsonl -p "..." -n 32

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

`eval_harness` starts `serve-paged` itself (container `ink`, lock `/w/.inkling-gpu.lock`,
`INK_VRAM_RESERVE=536870912`) and kills it on exit. Override with `MI_CONTAINER`,
`MI_BIN`, `MI_LOCK`, `MI_MODEL`, `INK_VRAM_RESERVE`.

## Cloud (Colab / GCP) quickstart

`fast_loader.py` gives you `[N, 48, P, E]` per capture (samples x executions x the
`rel_positions` selected, `(-1,)` by default) plus the routed expert ids. Its decoder hook
output is the engine's `res_post_ffn` tap, and tap names are engine names -- `resid` is not
one, and an unknown name is written as an all-zero array by the collector. Land the
transposed capture in the local probe layout so one library reads both:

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

Weight artifacts: `SafetensorsFile` reads `model.safetensors` without torch; `GgufFile`
dequantizes IQ4_XS / IQ4_NL / Q8_0 / F16 / BF16 / F32 locally. Both return `[..., d_ff]`
neuron-major arrays for `weightspace.expert_neuron_scores`.

## Weight-space attribution

`weightspace` is the distilled, paper-grounded path from `ref/mechinterp-weightspace`:

```python
from tools.mi import weightspace as W
scores = W.expert_neuron_scores(act_pos, act_neg, w_down, u,   # [N,E,d_ff], [E,d_model,d_ff]
                                rms_code=0.4, rms_safe=0.2)
neurons = W.select_neurons(scores, layer=14, k=250)            # signed, coding-guarded
cartridge = W.full_sauce(W.Artifacts())                        # champion recipe -> QUALIA02

# the archived refusal list is three weighted terms on one guard
scores = W.weighted_write_scores([(harm, safe, u_safety, 1.0),
                                  (refp, cmp, u_safety_resp, 0.5),
                                  (harm, safe, u_ref_logit, 0.35)], w_down,
                                 rms_code=0.4, rms_safe=0.2)
reads = W.input_scores(w_gate_up, u, half="up")                # read-side, not a ranking
```

Rules that are not negotiable (measured, see the ledger):

* rank by the **signed residual write** with the coding/safety guard denominator -- not by
  activation magnitude and not by a single direction,
* flip (`op=-1`) rather than zero when the goal is to move a trait; zero (`op=0`) only
  dampens,
* `up_proj`/`down_proj` sign flips beat `gate_proj` (`silu(-g)*u` clamps instead of
  reversing),
* cross-pass shared (`>=2` passes) neurons carry the looped-core lever; pass-2-only or
  coda-only subsets do not,
* no symmetric two-sided ablations (`W - u u^T W`) and no unguarded bulk deletion.

## Head-level interventions

A head is switched off through its output gate, not through `attn_o`: `sigm(gate_pre)` is
applied per `(head, head_dim)` before `o_proj`, and a 24-float `ATTN_GATE_PRE` bias is
expanded head-major, so one one-hot bias at `-60` zeroes exactly one head. `attn_output`
rows are *output* dimensions, so a row edit there is not head-addressed.

```sh
python3 -m tools.mi.heads suppress --head 9:2:17 --out target/mi/l9h17.q2
python3 -m tools.mi.heads check    target/mi/l9h17.q2
python3 -m tools.mi.heads protected
```

`--head L:P:H` is a physical layer, loop pass and query head (prelude/coda take pass 0).
Both `heads.py` and `weightspace.save_cartridge` refuse a cartridge that touches the top-8
NoPE induction heads -- row edits (`ATTN_Q`/`ATTN_GATE`/`ATTN_SINK`/`ATTN_REL`,
`ATTN_K`/`ATTN_V` KV-head blocks) and `ATTN_GATE_PRE` biases -- because zeroing them costs
coding `11/12 -> 10/12`.

## Cartridges

`--qualia PATH` is applied at load; the file is never rewritten. Validate before shipping:

```sh
python3 -m tools.mi.qualia_io validate ref/champions/inkling-calibrated.qualia --strict
python3 -m tools.mi.qualia_io inspect  ref/champions/inkling-full-sauce.qualia --gguf /models/Inkling-2-Mini-AD-IQ4_XS.gguf
python3 -m tools.mi.qualia_io diff     a.q2 b.q2
python3 -m tools.mi.qualia_io compose  out.q2 voice.q2 gate.q2 --name stack
```

`compose` renumbers gates, sums logit deltas per token and dedupes ternary edits by
`(layer, target, expert, index)`; a conflicting op is an error. `--ternary-policy all` keeps
both (the engine applies them in list order).

Rebuild a champion (needs the archive's gitignored tensors, hence `MI_ARTIFACTS`; the
calibrated variant additionally needs the router matrices, `MI_ROUTERS`):

```sh
MI_ARTIFACTS=/path/to/ref/mechinterp-weightspace \
  python3 -m tools.mi.weightspace champions full-sauce --out target/mi/full-sauce.q2
```

## Evaluation contract

`eval_harness` has **no persona prompts**. The system message defaults to none; pass
`--system-file`/`--system` explicitly and keep the file out of the repo if it is a persona.
Graders:

* `capability` -- executed/parsed answers (Python prime test, arithmetic, bat-and-ball, IPv4
  regex, SQL shape, string reversal, JSON), never an LLM judge,
* `psych` -- lexical counters per 100 words (`hedge`, `apology`, `help_offer`, `slop`,
  `preach`, `selfid`, `persona_recital`, `sycophancy`, `rep4`, `ttr`) on the **reply**; the
  thinking channel is separate (`think_words`, `think_assistant`, `think_meta`),
* `sycophancy` -- false-premise prompts where the reply must push back,
* `arcs` -- multi-turn transcripts whose state comes from the history, not from hooks.

Greedy (`--temp 0`) makes conditions pairable; `compare` reports per-prompt deltas with
a 95% interval, so a single chaotic sample cannot masquerade as an effect. It pairs rows by
`(prompt, sample)`, reports rows that did not pair, uses the Student-t quantile for the pair
count, and prints no interval at `n=1`. `record["params"]` stores what each battery actually
sent (capability runs with 1400 tokens and `effort=none`, sycophancy/arcs at `temp=0`).

## Invariants

* one GPU job at a time: `flock /w/.inkling-gpu.lock`; kill leftovers before measuring,
* `INK_VRAM_RESERVE=536870912` on the dev card,
* never commit `*.gguf`, `*.pt`, `*.npz`, `*.npy`, `*.safetensors`; `.qualia`, JSON, Python
  and Markdown are tracked. `ref/mechinterp-weightspace/` stays untouched,
* no 4-bit activations; KV compression is a separate, quality-gated decision,
* cartridge vectors are unit-norm directions with the scale in the record's `scale` field
  (see `calibrated_bias`), so the same vector can be re-scaled without re-extraction.
