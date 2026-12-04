# Backprop-free latent steps: what survives, what cannot, and what to test instead

Worktree `latent-wt` (`feat/latent-step`, based on `9e3a292`), checkpoint
`Inkling-2-Mini-AD-IQ4_XS.gguf`, no engine edits, no gradients. All numbers below are measured;
the drivers and artifacts are in `latent-wt/tools/latentstep/` (`src/main.rs`, `fit.py`,
`analyze.py`, `art/`).

## 0. TL;DR

| claim | evidence |
|---|---|
| The paper's static map and every one-step-embedding map collapse over 32 steps | 8 held-out passages, 32 steps: teacher **1.285 NLL / 62.1 %**; best map **7.42 / 11.7 %**; pure ridge **7.72 / 8.9 %** |
| **Soft embedding** (the model's own next-token distribution mixed in `token_embd`) is the only backprop-free step that stays *non-degenerate* | **8.43 NLL / 13.3 % / 16.1 distinct argmax / 3 of 8 tail collapses**, vs ridge 3.8 distinct and 7 of 8 |
| The target is a *draw*, not a function of the state: no map (linear or not) can track it | the best possible predictor (the conditional mean) is only **0.751 cos** from the sampled next embedding (median 0.827, p10 0.373, 30 % of positions < 0.6), and `E‖y−μ‖/E‖y‖ = 0.52` |
| The ceiling is not a tap/space/circuit problem | `fout`, `res_post_ffn[41]`, `res_post_ffn[47]` (= pre-`output_mix` `cur`), `mix_in[41]`, `mix_in[47]` all give held-out 0.513–0.516 cos to the hard target and 0.845–0.855 to the soft target. The mixture and the `output_norm` rescale lose nothing |
| DAgger / on-policy refit does not fix compounding error | 4 rounds converge after round 1 (in-sample cos on visited states 0.526 → 0.528, flat), rollout 7.82 vs 7.72 |
| Text anchors / short bursts do not help | burst 2: 11.31 NLL; burst 8: 8.31; pure latent 8.43; burst 1 == greedy text 15.04 |
| The mechanism ceiling is a property of *exact continuation*, not of the injection | the model's own greedy text continuation (no latent step at all) scores **15.04 NLL / 10.1 %** on the same targets |

The constructive result: **soft embedding, `top-k = 256`, `T = 2`, mixture in the normed
(`token_embd_norm`) space, rescaled to the mean `tnorm` row norm (44.98)**. Blending 50 % of it
with the trajectory ridge (`blend_hard_a50`) gives the best 32-step NLL (7.42) and keeps
8 distinct argmax; pure soft embedding gives the best accuracy and the only low-collapse
trajectories. The recipe for part 2 is in §7.

The swarm/agentic evaluation was **started on the wrong task class** (a one-shot word problem) and
that measurement is discarded. Task calibration is done: two code-repair tasks are one-shot-able
by the naked model (1/1 and 2/2 pass@1) and are disqualified; circle packing 26 has real headroom
(one-shot: 0/4 raw-valid, best 0.939 vs a 1.0 target, mean 0.235). §8 records the calibration and
the matched-compute agentic experiment that follows.

## 1. Protocol

- **Eval corpus**: 8 held-out passages written for this experiment (6 prose/technical paragraphs
  ~140 tokens, one code-algorithm paragraph, one math paragraph) in
  `tools/latentstep/data/eval_passages.txt`; none is in the calibration corpus. Prompt = first
  `2/3` of the passage rounded down to 32 tokens (or `len − 33` if shorter), 32 latent steps; the
  latent step at position `p` is scored against the true token at `p+1`.
- **Calibration corpus**: 18 passages in `data/train_passages.txt` (the 24 passages from the
  previous analysis, minus the 6 held out for the map fit), teacher-forced capture of `fout`,
  token ids and the top-32 next-token distribution per position: 1,107 positions, one model load.
- Metrics: next-token NLL/accuracy against the teacher continuation, distribution entropy,
  number of distinct argmax tokens over the 32 steps, mean injection cosine to the true
  post-`token_embd_norm` embedding, "tail collapse" = passages whose argmax is frozen for the
  last ≥ 8 steps, and `self_nll` = the NLL of the arm's own guessed token sequence under the
  ordinary text path (a degeneracy detector that is independent of the teacher).
- One GPU job at a time under `flock /w/.inkling-gpu.lock`; `INK_VRAM_RESERVE=536870912`;
  `INK_PAGED_KV=1`.

Reproduce: `tools/latentstep/run.sh` wraps the driver in the container under the lock.

## 2. The main table (8 held-out passages, 32 autonomous steps)

Teacher ceiling = injecting the exact next token every step. `p1/p4` are prefix NLL/acc over the
first 1/4 scored steps. `distinct` and `tail` are per-passage means/counts.

| arm | 32-step NLL | acc | entropy | distinct argmax | inj cos | tail collapse | p1 nll/acc | p4 nll/acc | self_nll |
|---|---|---|---|---|---|---|---|---|---|
| teacher | **1.285** | **62.1 %** | 1.32 | 26.1 | 1.000 | 0/8 | 0.41 / 87.5 % | 0.93 / 68.8 % | 4.80 |
| greedy **text** (no latent) | 15.04 | 10.1 % | 1.48 | 27.9 | 0.345 | 0/8 | 3.54 / 62.5 % | 5.68 / 43.8 % | 0.66 |
| `Hidden` (`fout` verbatim) | 9.28 | 1.6 % | 6.93 | 4.0 | 0.019 | 4/8 | 13.7 / 0 % | 10.2 / 0 % | 3.40 |
| `Hidden` normalised (`unit(fout)·44.98`) | 9.25 | 2.0 % | 6.91 | 4.4 | 0.018 | 3/8 | 13.6 / 0 % | 10.1 / 0 % | 3.40 |
| diagonal algebra (`fout·tok_norm/output_norm`) | 11.03 | 0.8 % | 8.01 | 5.4 | 0.248 | 5/8 | 6.98 / 0 % | 8.90 / 3 % | 4.86 |
| fitted diagonal | 11.03 | 1.2 % | 8.02 | 4.6 | 0.359 | 6/8 | 6.42 / 0 % | 8.42 / 0 % | 3.86 |
| trajectory ridge (hard target) | 7.72 | 8.9 % | 4.42 | 3.8 | 0.483 | 7/8 | 5.28 / 12.5 % | 5.76 / 15.6 % | 1.78 |
| DAgger refit (4 rounds) | 7.82 | 4.0 % | 4.65 | 4.5 | 0.498 | 6/8 | 5.39 / 0 % | 5.74 / 3 % | 2.77 |
| ridge → soft target T=1 | 7.69 | 7.7 % | 3.85 | 4.6 | 0.482 | 6/8 | 6.78 / 25 % | 5.29 / 19 % | — |
| ridge → soft target T=4 | 7.75 | 3.6 % | 4.69 | 4.0 | 0.500 | 7/8 | 5.68 / 12.5 % | 5.76 / 12 % | — |
| **soft embedding k=256 T=2** | 8.43 | **13.3 %** | 2.75 | **16.1** | **0.524** | **3/8** | **2.22 / 62.5 %** | **4.31 / 46.9 %** | 3.16 |
| soft embedding k=64 T=2 | 9.80 | 12.5 % | 2.51 | 20.8 | 0.501 | 1/8 | 2.43 / 62.5 % | 4.94 / 43.8 % | 3.89 |
| soft embedding k=256 T=1.5 | 9.86 | 13.3 % | 2.47 | 21.6 | 0.502 | 2/8 | 3.16 / 62.5 % | 4.77 / 43.8 % | — |
| soft embedding k=256 T=2.5 | 8.52 | 8.5 % | 3.13 | 11.1 | 0.512 | 6/8 | 5.50 / 37.5 % | 6.66 / 25 % | — |
| **blend 50 % ridge + 50 % soft(k=256,T=2)** | **7.42** | 11.7 % | 3.75 | 8.0 | 0.522 | 5/8 | 3.22 / 50 % | 4.09 / 37.5 % | 2.82 |
| k=1 soft (== greedy text) | 15.12 | 10.1 % | 1.48 | 27.8 | 0.344 | 0/8 | 3.50 / 62.5 % | 5.68 / 43.8 % | — |
| `paper W_a` NormTok (prev. run) | 8.66 | 0 % | 3.65 | 1 | — | — | — | — | — |

Readings:

- **Soft embedding is the only non-degenerate latent step.** It is the argmax-token path with a
  temperature-2, top-256 blur; `k=1` reproduces greedy text exactly (same NLL to 3 decimals),
  which validates the implementation. Raising `k`/`T` monotonically improves the 32-step NLL
  from 15.0 to 8.4 and the first-step NLL from 3.5 to 2.2 while keeping the trajectory diverse.
- **The ridge wins NLL only by degenerating.** 3.8 distinct argmax tokens, 7 of 8 passages frozen
  in the tail. It is a mean-seeking fixed point, the same failure the earlier report saw at 32
  steps, now measured per passage.
- **The blend is the best of both**: 7.42 NLL and 11.7 % acc with 8 distinct tokens.
- No arm is close to 1.285. Even the model's own greedy continuation is 15.0.

## 3. Why no static map can work (the class result)

On the held-out calibration positions, compute the model's own next-token distribution `p` (top-32
of the captured full distribution; 1.36 nats mean entropy, a lower bound) and the conditional mean
`μ = Σ p_v · tnorm(v)`, then compare with the sampled next token's embedding `y`:

| quantity (held out, 294 positions) | value |
|---|---|
| mean `cos(y, μ)` T=1 | **0.751** (median 0.827, p10 0.373, 30.4 % of positions < 0.6, 53.8 % > 0.8) |
| mean `cos(y, μ)` T=2 / T=4 | 0.728 / 0.662 |
| `E‖y − μ‖ / E‖y‖` (T=1) | **0.520** |
| corr(`cos(y,μ)`, entropy) | −0.58 (T=1), −0.74 (T=2) |
| `cos(y, μ)` low-entropy half / high-entropy half | 0.865 / 0.639 |
| ridge fit `fout → μ` held-out cos (T=2) | **0.855** (train 0.885) |
| ridge fit `fout → y` held-out cos | 0.510 |
| a **perfect** predictor can therefore score at most | `cos(y, μ) ≈ 0.75`, and 30 % of steps < 0.6 |

`y` is a *sample* from `p(·|state)`, so no function of the state can predict it better than `μ` in
L2; the residual is the model's own next-token uncertainty and the corpus has 1.36+ nats of it.
The map does about as well as its target permits: 0.855 cos to `μ`, which lands at 0.51 cos to `y`.

That is the whole static-map story, and it is independent of the projection family: the ridge is
the L2 optimum; Procrustes/low-rank/`Hidden`/the paper's `W_a` can only do worse. It also explains
the tap result and the failure of DAgger: more data cannot remove sampling noise.

The consequence for a 32-step rollout is stronger than "the cos is not high enough": the optimal
static output is a *blurred* embedding that the next block reads as an average token, so the error
is systematic, not the independent noise the earlier oracle-noise curve assumed. Every map arm
converges to the model's average continuation within ~10 steps (3.8–4.6 distinct argmax tokens).

**Class result**: any deterministic state→point-in-embedding-space latent step (linear or not,
any tap, any target) cannot hold a 32-step teacher-continuation rollout, because (a) the target is
a draw with 0.52 relative conditional norm, and (b) the best deterministic output (`μ`) is still
0.25 off and biased. The only escapes are (i) keep a distribution instead of a point (soft
embedding — which stays diverse but still diverges textually), (ii) use the true continuation
(teacher forcing), or (iii) train a *multi-step* objective that changes what the state encodes
(backprop), which is precisely what the paper's map does not do.

## 4. Tap / space / algebra sweep (mechinterp track)

Prefill probe capture (`inkling probe`) of `res_post_ffn` and `mix_in` at execs 41 (last looped
pass) and 47 (coda), 1,125 rows, one load; ridge fit on the same split as the `fout` fit:

| source | held-out cos → hard target | held-out cos → soft target (T=2) |
|---|---|---|
| `fout` (output_mix + output_norm) | 0.510 | 0.855 |
| `res_post_ffn[41]` | 0.516 | 0.853 |
| `res_post_ffn[47]` (= `cur` into `output_mix`) | 0.514 | 0.847 |
| `mix_in[41]` | 0.516 | 0.845 |
| `mix_in[47]` | 0.516 | 0.849 |

`output_mix` is a softmax-weighted sum of block-boundary states, and `output_norm` is an
elementwise positive rescale; neither loses linearly accessible information about the next input
embedding. **No residual tap at the last pass/coda is better than `fout`.**

Algebra (zero-shot, no fit):

| map | 32-step NLL | acc | inj cos |
|---|---|---|---|
| `fout / output_norm` (per-dim) | 11.03 | 0.8 % | 0.248 |
| `unit(fout)·√E·tok_norm` | 9.25 | 2.0 % | 0.018 |
| fitted diagonal | 11.03 | 1.2 % | 0.359 |
| full ridge | 7.72 | 8.9 % | 0.483 |

The `Hidden`-arm scale hypothesis is dead: normalising `fout` to an embedding-scale norm changes
nothing (cos 0.018 — `fout` lives in the **output** geometry, not input geometry). The per-dim
`tok_norm/output_norm` algebra is a diagonal map, and its 0.248 inj-cos is below the fitted
diagonal (0.359), which is below the full ridge (0.483). Sparse coding / cone projection
(`snap` to the nearest row among the distribution's top-256) gives 11.00 NLL / 3.6 % — worse than
soft embedding, which *is* the natural convex-combination code in the same dictionary; OMP/NNLS
variants are a reweighting of the same atoms and cannot beat the conditional-mean bound.

## 5. DAgger, multi-step targets, bursts

- **DAgger** (`dagger` subcommand): round 0 ridge → run on-policy rollouts on the 18 calibration
  passages (128 usable positions/round), relabel each visited `fout` with the teacher's next
  embedding, refit λ=4. In-sample cos on the visited states: 0.526 (round 1) → 0.528 (round 2) →
  0.528 (round 3); rollout 7.82 vs 7.72. **Flat.** Off-policy states are where the map is
  ambiguous (their true next token is no longer a function of the state), so the extra data cannot
  help.
- **Multi-step target** (`fit.py --mode kstep --k 2/4`): held-out cos 0.499 / 0.492, no better
  than the 1-step hard target (0.510). Predicting further ahead is not easier.
- **Soft target** (`fit.py --mode soft`): held-out cos 0.78 (T=1) / 0.855 (T=2) / 0.908 (T=4) —
  the model's conditional mean is very linearly accessible — but the rollout is no better
  (7.69/7.75), because the rollout's evaluation is against the sampled token, not the mean.
- **Bursts** (k latent steps, then a real argmax token; `burst=`): 2 → 11.31 NLL / 10.9 %, 8 →
  8.31 / 12.5 %, pure latent → 8.43 / 13.3 %. Text anchors add diversity but cost NLL; they never
  beat more latent steps. Recomputed with `burst=1` reproducing greedy text exactly.

## 6. The 2-agent latent swarm run (mechanism demo, wrong task class)

`latentstep swarm`: 3 streams, both agents prefilled, 32 soft-embedding latent steps in one
batched dispatch (1.3 s for 2 agents), page-aligned caches published into a reader stream
(6 pages = 192 tokens), reader answers.

```
[swarm] 2 agents x 32 soft latent steps (top256, T2) in 1.3s
[swarm] agent 0: 6 distinct argmax, text "       . :            4       "
[swarm] agent 1: 7 distinct argmax, text "      ..          1 3S5S5S5S5S5S5S      "
[swarm] bus 6 pages (192 tok), p0 192
[swarm] control (no bus): "Expert's answer  3*2*7=42 eggs in a week.  Answer: 42 eggs."
[swarm] reader (2-agent bus): "Expert's answer  3*2*7=42 eggs in a week.  Answer: 42 eggs"
```

The bus mechanism works (batch, publish, reader prefill over the bus, dense invariant passes; the
reader's logits with and without the bus agree on this prompt). The **task was worthless**: the
word problem is one-shot (`3*2*7=42`), the reader answers it with or without the bus, and the
agents' latent argmax degenerates into whitespace. This is exactly the methodological error the
user flagged and it is discarded, not counted as a result. §8 replaces it.

## 7. Recipe for part 2

Best backprop-free latent step, if a latent step is kept:

```
p   = softmax(softcap(logits) / 2.0)            # full vocab, the model's own next-token distribution
idx = top-256 of p
w   = p[idx] / sum(p[idx])
e   = sum_v w_v * RMSNorm_{token_embd_norm}(token_embd[v])   # mixture in the injection space
e  *= 44.98 / ||e||                             # mean norm of a post-tok_norm embedding row
inject e at the next position via step_batch_latent (or k_embed_override)
```

- T=2, top-256 is the measured optimum for 32 steps (8.43 NLL / 13.3 % / 16.1 distinct); T=1.5 is
  the best accuracy/NLL compromise for short horizons (first step 2.22 NLL, 62.5 %).
- If a map is used, blend 50 %: `e = normalize(0.5*unit(e_soft) + 0.5*unit(W_traj·fout))`,
  `W_traj` = uncentred ridge `fout → tnorm(next)`, λ = 4·tr(XᵀX)/N, fit on paired rollouts.
  Gives the best 32-step NLL (7.42) but 5/8 tail collapses.
- Do **not** use: the paper's `W_a`, `Hidden`, `fout·tok_norm/output_norm`, nearest-row snap,
  `fout` as the injection, soft-target maps alone, or DAgger. None beat the above.
- A GPU-side `k_soft_embed` (top-k + weighted gather + RMSNorm + rescale) is **not needed** for
  research throughput: the whole 8-passage × 32-step × 12-arm table runs in 4.5 min. If a served
  latent path needs it, the host-side cost measured here is ~43 ms/step vs 15 ms for the decode
  step (≈2.9×), i.e. worth a kernel only at production scale.

## 8. Methodology correction and task calibration

The swarm/agentic claim is about multi-step acting with observation→action→feedback on a task with
**headroom**, so the task must be calibrated before any latent comparison. The word-problem swarm
in §6 is discarded (the naked model one-shots it; no headroom). Three deterministic tasks were
built and the naked model calibrated on them; all GPU work under the lock, `serve-paged --kv4
--cpu-offload -b 4 --effort low`, `nobs --run -u --bench` as the agent.

### 8.1 Calibration table (naked model, no latent step)

| task | scoring | one-shot result | headroom? |
|---|---|---|---|
| `task/repo` — `calc.py` with 6 failing assertions in 5 functions, run `python3 -m unittest -q`, edit only `calc.py` | all tests pass | **1/1 pass@1** (9 model calls, 2.9k completion / 81k total tokens, 69 s) | **no**, disqualify |
| `task/repo_hard` — same shape plus a performance test: `count_inversions` on 12k elements must run < 1.5 s (current O(n²) = 3.1 s) | tests pass | **2/2 pass@1** (~2.5 min each) | **no**, disqualify |
| circle packing n=26 (SwarmEvolve `benchmarks/problems/circle_packing_26`, target 2.635) | `sum_radii / 2.635`, exact evaluator | 4 samples, T=0.8, 5000 tok: **0/4** programs define `run_packing`; **1/4** produces a complete `construct_packing` (wrapped with the benchmark's fixed `run_packing` scaffolding it scores **0.9386**, sum 2.473); mean over 4 = 0.235, best-of-4 = 0.939 | **yes**: 3/4 fail to finish a program, the best is 6 % below the target, and the spread is large |

Calibration command:

```sh
# program-search task: 4 independent one-shot samples, one load
flock /home/iskam/src/vibe/newinky/.inkling-gpu.lock docker exec -w /w/latent-wt/tools/latentstep ink   env INK_VRAM_RESERVE=536870912 /w/latent-wt/target/release/inkling batch-paged   -m /models/Inkling-2-Mini-AD-IQ4_XS.gguf -c 8192 -b 4 --prompts art/cal/prompts_cp4.txt   -n 5000 --temp 0.8 --seed 11 --effort none > art/cal/cp_batch4_n5000.txt
uv run --python 3.12 --with numpy --with scipy python score_cp.py art/cal/cp_batch4_n5000.txt
# code agent: one server + nobs runs, all inside the lock
flock /home/iskam/src/vibe/newinky/.inkling-gpu.lock env TASK_DIR=.../task/repo_hard \
  tools/latentstep/agent_bench.sh hard 2
```

The two code-repair tasks are disqualified by the user's own rule (one-shot ≈ 100 % > 60 %): a
latent bus cannot show anything on a task the naked agent solves. The circle-packing search is the
right shape (deterministic score, no one-shot solve, high variance) and is the task the latent
experiment must use.

### 8.2 The experiment that follows

A **program-search agentic loop**, matched compute, ≥3 seeds:

1. **naked greedy** — one shot per iteration, keep the best score.
2. **text CoT** — the same, with the full task.md guidance (this is what the calibration ran).
3. **independent samples** — K = 4 one-shot samples, keep the best.
4. **text agents + text summarizer** — K agents each produce an analysis + candidate; a summarizer
   reads the K texts (plus the current best program) and writes the next candidate.
5. **latent agents + bus** — K soft-embedding latent agents run N steps on the task + their focus
   (+ the current best program), their page-aligned caches are published into the reader
   (`latentstep swarm`, already working), the reader writes the candidate; apply, evaluate.
6. **bus ablations** — reader with no bus (control), shuffled agent order, an unrelated agent
   prompt. If the score does not move, the channel is decorative.

Budget: the same number of model calls and generated tokens per arm; score = best `sum_radii`;
report score, spread over seeds, calls and tokens. Only `latentstep swarm` needs the task prompt
plumbed in (`--problem` already exists) and a code-block extractor (same as `score_cp.py`).

**Not run**: the lock was taken by another GPU job immediately after the calibration, so arms 1–6
above are specified but unmeasured. The mechanism results in §§2–5 do not depend on them.

## 9. Files and exact commands

```
tools/latentstep/src/main.rs    cap / roll / dagger / swarm driver (no engine edits)
tools/latentstep/fit.py         closed-form fits (hard/soft/kstep/diag, tap sources)
tools/latentstep/analyze.py     conditional-mean / entropy ceiling analysis
tools/latentstep/mk_algebra.py  zero-shot diagonal WAV1 files
tools/latentstep/score_cp.py    extract + score a generated circle-packing program (real evaluator)
tools/latentstep/agent_bench.sh code-agent benchmark (server + nobs under one flock)
tools/latentstep/task/repo      code-repair task (6 failing assertions)
tools/latentstep/task/repo_hard code-repair task with a performance test
tools/latentstep/data/          train + eval passages, line-per-passage probe corpora
tools/latentstep/art/           captures, WAV1 maps, roll TSVs, calibration outputs, logs
```

```sh
# build
docker exec ink sh -c 'cd /w/latent-wt/tools/latentstep && CARGO_TARGET_DIR=/w/latent-wt/target cargo build --release'
# teacher-forced capture (one load)
tools/latentstep/run.sh cap --prompts data/train_lines.txt --lines 1 --out art/cap_train.bin
# probe taps for the tap sweep (one load)
docker exec -w /w/latent-wt/tools/latentstep ink flock /w/.inkling-gpu.lock \
  env INK_VRAM_RESERVE=536870912 /w/latent-wt/target/release/inkling probe \
  -m /models/Inkling-2-Mini-AD-IQ4_XS.gguf --probe-spec art/probe_spec.json \
  --prompts data/train_lines.txt -n 1 --raw --out art/probe_train
# fits (host, no GPU)
uv run --python 3.12 --with numpy python fit.py --model /home/iskam/AI/Inkling-2-Mini-AD-IQ4_XS.gguf \
  --mode hard --lambda 4 --out art/fit_hard.wav
# 32-step table
tools/latentstep/run.sh roll --steps 32 --spec spec_final.txt --selfnll 1 --out art/final32.txt
# DAgger (one load, 4 rounds)
tools/latentstep/run.sh dagger --w art/fit_hard.wav --rounds 4 --lambda 4 --out art/dagger.wav
# 2-agent bus demo
tools/latentstep/run.sh swarm --steps 32 --n 24
# task calibration: code agent and program search
flock /home/iskam/src/vibe/newinky/.inkling-gpu.lock env TASK_DIR=$PWD/tools/latentstep/task/repo_hard \
  tools/latentstep/agent_bench.sh hard 2
uv run --python 3.12 --with numpy --with scipy python score_cp.py art/cal/cp_batch4_n5000.txt
```

## 10. Caveats

- 8 held-out passages (one model checkpoint, English prose/code/math); the ordering is stable
  across the sweeps but the absolute NLL is corpus-dependent. The conditional-mean ceiling uses
  294 held-out positions and a top-32 truncation of the distribution (a *lower* bound on the true
  entropy, so the 0.751 cos bound is if anything optimistic).
- `self_nll` is the NLL of the arm's own argmax sequence under the text path; a constant-token
  loop also scores low, so it is only meaningful together with `distinct`.
- The latentstep `roll` reads prefill logits/hidden **before** `reserve`/`ensure_batch` (which
  reallocate the activation arena); an early version read them after and silently injected
  garbage — the oracle arm (`inj_cos` 1.0, teacher-identical NLL) is the guard.
- The probe capture uses `--raw` line-per-passage prompts; the `cap` corpus uses the same
  `--lines 1` texts, and the token counts agree row-for-row (1,125 probe rows = 1,107 `cap`
  positions + 18 last tokens) so the per-tap alignment is exact.
