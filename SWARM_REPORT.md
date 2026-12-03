# Latent agent swarms (SwarmEvolve) — audit, rebuild, staged measurement

Status: **GPU-blocked**. The feature is implemented, its correctness gates are green, and the
short-context performance milestone is measured. A long-context (≈4K-token streams) run spun the
GPU for >7 min; it was killed and the card then stopped completing even a known-good 2-step
rollout. No ring-reset message was visible, but no further GPU job was attempted. Sections 7–8
list the exact blocker and the smallest next step.

Branch `feat/latent-swarm` in `/w/swarm-wt` (host `/home/iskam/src/vibe/newinky/swarm-wt`).

## 0. Commits and files

| commit | subject |
|---|---|
| `a5c17b5` | `feat(swarm): latent agent swarms -- batched latent step, safe page bus, verified W_a` |
| `02e161d` | `fix(swarm): seed agent prompts, tolerate partial packed-prefill chunks, fix E3 harness` |

`a5c17b5`'s body was truncated by a heredoc mishap after "fits the papers"; the E1 numbers it
should have carried are in `02e161d` and below.

Files (all in the worktree):

- `src/swarm/mod.rs` — `SwarmCfg`, packed agent prefill (`prefill_agents`), lockstep batched latent
  phase (`run_latent`), reader prefill/decode, diagnostics.
- `src/swarm/bus.rs` — `publish`/`release`/`assert_bus_dense`/`assert_dense`; near/far aperture,
  share/copy publish, gain duplication.
- `src/swarm/fit.rs` — `Wa` (load/save `WAV1`, `matvec`, `latent_vec`, `reproduce_cos`), tiled
  multithreaded Gram fit (f32 block inner, f64 Gram/ridge/Cholesky/solve), non-GPU.
- `src/swarm/latent.rs` — the three injection arms and the RMSNorm used by the engine.
- `src/swarm/novelty.rs` — eqs. 4–5 (mean hidden, centre, unitise, seed closest to mean, greedy
  max-min cosine FPS), with a brute-force reference test.
- `src/engine/batch.rs` — `BatchStepCfg`, `encode_step_batch_opts`, `step_batch_latent`,
  `batch_hidden_slot`, `batch_inject` (hidden-only batched decode + latent embed override).
- `src/engine/prefill.rs` — `prefill_packed_hidden` (h_0 per packed segment).
- `src/engine/kv.rs` — `tok_norm` byte-offset fix, hidden accessors, copy-page helpers.
- `src/engine/mod.rs` — `latent_buf` scratch.
- `src/main.rs` — `swarm-fit`, `swarm-rollout`, `swarm`, `swarm-gain`.
- `tests/swarm_core.rs` — E3 GPU gates.
- `tools/fit_wa.py` — independent f64 precompute (uv + OpenBLAS NumPy), reads the GGUF Q8_0 rows
  and writes the exact `WAV1` the engine loads.
- `.gitignore` — `wa.bin`, `ref/research/` (artifact not committed).

`SWARM_REPORT.md` is intentionally uncommitted. No generated kernel was touched; no hand-written
kernel was changed.

## 1. Reproduction

```bash
# build + CPU tests
CARGO_TARGET_DIR=/w/erisinky/target tools/inkdev.sh build
CARGO_TARGET_DIR=/w/erisinky/target tools/inkdev.sh unit

# independent W_a precompute (host; OpenBLAS wheel)
uv run --python 3.12 --with numpy python tools/fit_wa.py \
  --model /home/iskam/AI/Inkling-2-Mini-AD-IQ4_XS.gguf \
  --vocab 200058 --holdout 50 --rho-rel 1e-4 --out wa.bin --json /tmp/wa_full.json

# E3 gates (each under flock via inkdev)
tools/inkdev.sh test swarm_core --paged -- share_equals_copy
tools/inkdev.sh test swarm_core --paged -- aperture_translation_invariance
tools/inkdev.sh test swarm_core --paged -- near_bus_maps_only_the_visible_window

# E2
flock /w/.inkling-gpu.lock inkling swarm-rollout -m $MODEL -c 2048 \
  -p "A farmer has 3 chickens ..." --steps 32 --wa wa.bin

# E5 (short-prompt b=8, 4K, kv4)
flock /w/.inkling-gpu.lock inkling swarm -m $MODEL -c 4096 --kv4 \
  --agents 8 --steps 32 --wa wa.bin --inject hidden --aperture near -n 16 \
  -p "A farmer has 3 chickens ..."
```

Every GPU command used `flock /w/.inkling-gpu.lock` and `INK_VRAM_RESERVE=536870912`;
`rocm-smi --showpids` / `--showmeminfo vram` were checked before and after.

## 2. Independent W_a verification (E1)

Paper eq. 2 row form: `W_a = W_in^T W_out (W_out^T W_out + rho I)^-1`, `d=2304`, `V=200058`.
Rows are vocabulary entries, so the least-squares row map is `M = (Y^T Y+rho I)^-1 Y^T X` and
`W_a = M^T`; `e = W_a h`. The GGUF has `token_embd.weight` (W_in) and `output.weight` (W_out) as
**Q8_0** `[2304, 201024]`; both are **untied** (same-row cos 0.0216).

| fit | held-out `cos(W_a·W_out[v], W_in[v])` | γ | rho | residual |‖W_out A − W_in‖/‖W_in‖|
|---|---|---|---|---|---|
| draft `wa.bin` | mean **0.138**, min -0.042 | 48.001362 | 8.68e-3 | 17.79 | **REJECT** |
| fresh full fit (uv/OpenBLAS, f64, holdout every 50th) | mean **0.5831**, min **-0.0401**, p1 **0.0164**, max 0.8889 | **48.001360** | **8.5098e-03** | **0.800** | accepted artifact |
| fresh 20k fit (Rust, same holdout) | mean 0.5051, min 0.0344, p1 0.1365 | 48.001453 | 8.5074e-04 | 0.7695 | matches Python |

- Independent cross-check: Rust `swarm-fit --vocab 20000 --holdout 50` vs the Python f64 optimum on
  the **same 20k rows** → flattened cos **1.000000**, relative error **5.2e-12**. The Rust
  orientation/Gram/ridge/Cholesky is now correct (the draft's was not).
- The full fit runs in **26.6 s** through the uv/OpenBLAS path; `cos(W_a·W_out[v], W_out[v])` =
  0.036, so this is a genuine output→input map, not a self-map.
- 4k-row 80/20 optimum: holdout cos 0.262. The full fit's 0.583 is therefore a real (if modest)
  ceiling, not a 4k-row overfit, but the linear map is **weak** on this checkpoint: the paper's
  `W_a` explains roughly a third of the input-embedding variance, and ~20 % of rows have cos < 0.02.

Decision: **Hidden (`fout`) is the primary injection arm** (needs no fit); NormTok and Raw are the
paper-faithful/naive comparisons. The engine only loads `WAV1`; `tools/fit_wa.py` is the precompute
and the Rust fit is an optional, validated fallback (the old raw-hipBLAS path was deleted).

Injection space: `k_embed_override` writes verbatim, replacing `RMSNorm_{tok_norm}(embd)`. Since
RMSNorm cancels a global scale, the Raw and NormTok arms differ only by the learned per-channel
weight (and the norm), and Hidden is a different norm family entirely. All three were measured.

## 3. E0 — checkout health

`tools/inkdev.sh build` green; `tools/inkdev.sh unit` **104 passed, 0 failed, 1 ignored**. The
swarm unit tests (fit orientation/ridge/threads, novelty FPS vs brute force, RMSNorm) pass.
No gate was run because no core math or hand-written kernel was changed (`AGENTS.md` scope: unit +
targeted suite).

## 4. E2 — one agent, latent rollout, three arms

Prompt: "A farmer has 3 chickens and each lays 2 eggs a day …" (24 tokens, fp16, `-c 2048`),
32 latent steps. Uniform entropy ln(200058) = 12.2064.

| arm | mean drift | mean entropy | distinct argmax |
|---|---|---|---|
| norm_tok (paper-faithful) | 16.28 | 4.94 | 3 / 32 |
| **hidden (`fout`)** | **12.79** | **6.24** | 2 / 32 |
| raw (γ·unit, no norm) | 27.36 | 5.28 | 3 / 32 |

KLD (nats, same step index): `norm_tok‖hidden` **2.34** (first8 2.41 / last8 2.12),
`norm_tok‖raw` **4.89**, `hidden‖raw` **3.23**. Falsifier check: no collapse — drift stays >2.8
after 32 steps and entropy is far below uniform; the trajectory settles on the model's dominant
format token (`68014`, `"\n\n"`), which is a decode-mode collapse of the base checkpoint, not a
vector collapse (hidden states keep moving). 4-step smoke: 25.1 ms/step for one stream through the batched path (fp16); the same path amortises to 3.4 ms/step at b=8.

## 5. E3 — bus correctness (all green)

All under flock, fp16, `-c 1024/2048`, KFD/VRAM checked before/after.

1. **share ≡ copy**: the same page mapped with `PageTable::share_page` and copied with
   `k_page_copy` into a reader-allocated page gives **byte-identical 200058 logits**, identical
   48-slot K/V rows at positions `p0`, `p0+23`, `p0+47`, and an identical decode step; releasing
   both returns live full pages to the baseline.
2. **translation invariance**: the same 128-token prompt prefilled at `p0=0` and at `p0=64` (bus =
   the stream's own first 64 rows, near aperture, conv state restored) gives **bit-identical
   200058 logits** and **4 positions × 48 slots bit-identical**. This confirms the NoPE placement
   model: `d = pos−p` is unchanged and τ≡1 below the 8192 log-scale floor.
3. **near-bus window bound**: a 36-page agent cache publishes 36 full pages and only the last
   **32** sliding-window pages (the part the reader's first query can see); the admission check
   passes and release is refcount-balanced. Mapping all 36 into the 33-entry SWA table was the
   draft's wrap bug.

The reader's density walk (`assert_bus_dense`) runs **before** its first forward; the post-forward
`assert_dense` re-walks the full range and the actual SWA window and returned `Ok(())` on every bus
run (including b=8). A hole would have been an out-of-bounds GPU address, not a wrong logit.

## 6. E5 — batched agents (short prompts), b = 1 / 4 / 8

`-c 4096 --kv4`, near bus, 8 agents × (prompt + 32 steps) = 96 tokens each, reader 16 greedy
tokens, Hidden arm. Host is a 6-core Ryzen 5 3600 (12 threads).

| b | latent ms/step | latent steps/s | agent prefill | reader control | reader + bus | bus pages / p0 | bus-vs-control KLD | heap |
|---|---|---|---|---|---|---|---|---|
| 1 | 15.3 | 65 | 730 tok/s | 70.5 tok/s | 68.6 tok/s | 3 / 96 | 0.0756 | |
| 4 | 4.7 | 211.7 | 1450 tok/s | 69.5 tok/s | 65.0 tok/s | 12 / 384 | 0.0670 | |
| 8 | **3.4** | **298.0** | 1559.6 tok/s | 69.3 tok/s | 63.5 tok/s | 24 / 768 | **0.0727** | 310 SWA (775 MiB) + 2304 full (612 MiB) budget; actual live 24+24 pages |

The b=8 run is one batched decode per latent step for all 8 streams; the only per-step host traffic
is 8 × 2304 f32 hidden vectors (no 200k-logit readback). All 8 agents have distinct trajectories
(mean h drift 20.2–23.7, h_0 pairwise cos 0.9991–0.9999 because the focus prompt is a small part of
the input); novelty kept all 8 (K=8 of 8). The bus changes the answer text and the logits but the
first-token KLD is small (0.073); this is a "works and is fast" result, not an accuracy win.

`--kv8` and the 8K attempt: **not measured** (see blocker). E6 (gain R = 1/2/4, near vs far) was
**not run** (blocker).

## 7. Blocker: long-context GPU spin

Command: `swarm -c 8192 --kv4 --agents 8 --steps 32 --novelty-k 1 -p <3022-word prompt>` (≈4K-token
agent prompts; 9 streams). It printed the paged budget (1389 MiB → 250 SWA / 2877 full pages) and
then produced no output for **>7 min**: host process ~83 % of one core, `gpu_busy_percent` 99,
`mem_busy_percent` 0, power ~41 W. That signature is a tight compute spin, not bandwidth work.
It was killed (SIGTERM/SIGKILL); the process went D→Z, then KFD emptied and VRAM returned to the
117 MB baseline. A subsequent, previously 3-second `swarm-rollout --steps 2` **also failed to
complete** (70 % CPU, GPU 99 %, 1.5 min), so the card is wedged; no further job was attempted and
the 8K command was not retried.

Likely trigger (unconfirmed): the packed paged prefill with a segment crossing `swin=1024`, in
`k_attn_b_h_tile_t` (`src/hip_attn.hip:113`). Its key loop
`for (uint kc = kstart; kc <= plast; kc += AT_NK)` is unbounded if `nq==0`
(`plast = pfirst + nq - 1` underflows to `UINT_MAX`). The packed prefill builds `nq` per qtile in
`build_qtiles` (`src/engine/prefill.rs`), and the Wide-16/`qtiles8` selection depends on
`total_t>16 && any_swa_wrap`; a zero/incorrect `nq` there would produce exactly this spin. This
needs a GPU reset and a bounded isolation ladder before it can be confirmed or fixed; it is not
safe to guess-and-patch a kernel without a repro.

No ring-reset message was visible from inside the container (no dmesg access), and `rocm-smi
--showpids`/VRAM recovered on their own, but `gpu_busy_percent` stayed 99 % with no KFD process,
which is the usual stuck-compute-queue signature. **Do not run more GPU jobs on this card until it
is reset.**

## 8. Bug list — draft vs rebuild

Fixed (all verified in code, most exercised by E1/E2/E3/E5):

1. `Engine::tok_norm_weights` read at `tok_norm*4` (byte offset ×4) → read past the 2304-float norm
   vector. Now `tok_norm` bytes.
2. Near bus mapped every agent page into the 33-entry SWA table with no bound; `share_page` then
   released/wrapped entries. Now only the last `SWA_PAGES-1 = 32` visible logical pages are mapped;
   `assert_bus_dense` rejects a hole.
3. `assert_dense` ran after `reader_prefill`; the first forward could already read an `INVALID`
   (u32::MAX) entry = OOB GPU address. Admission is now `assert_bus_dense` **before** the reader's
   first forward; the post-forward walk is a second, non-load-bearing check.
4. `release` panicked when the reader had already retired a bus page (the SWA table drops entries
   as the window advances). Now it skips pages whose mapping no longer holds the published pid
   (their reference was already dropped by `prepare`).
5. `run_agent` ran one 1-token prefill per agent per step and read back 200k logits every step to
   print entropy. Replaced by `step_batch_latent`: one batched decode for all agents, hidden-only
   `fout` output, logits only under `--probe`.
6. Sequential agent prefill → packed batched prefill with `prefill_packed_hidden`; h_0 is captured
   per segment.
7. **New bug found during E5**: `prefill_agents` never wrote the prompts into `TOKS`, so every agent
   embedded token 0 and all h_0 were identical. Fixed with `set_tokens_on` before prefill; measured
   distinct agents afterwards.
8. `prefill_packed_hidden` asserted a completing segment exists; a chunk of only partial pieces
   panicked. Such chunks now use plain `prefill_packed`.
9. CPU `fit_from_rows` ignored `--threads` and accumulated the Gram one scalar outer product per
   vocabulary row (≈10 TB of traffic, 11 min, and f32 precision loss). Replaced by a tiled
   (128×128 f64 tile, parallel over tiles) fit; the accepted full fit is the uv/OpenBLAS
   `tools/fit_wa.py`.
10. `fit_gpu.rs` used raw `hipMalloc`/hipBLAS outside the engine's allocation and was the untrusted
    path behind the bad `wa.bin`. Deleted.
11. `Wa::row_cosine` compared `W_a y` to `y`, not to `x`; the diagnostic was wrong even for a good
    fit. Replaced by `reproduce_cos(y, x)` and held-out reporting.
12. The draft's E3 test compared live pages without resetting the baseline reader (false leak) and
    fed >chunk prompts to an unchunked prefill helper; both fixed.

Not changed (documented behaviour): 8/48 layer-execution visibility of the far bus; partial pages
cannot be masked (agents are page-aligned by padding); reader decode is single-stream `step_on`
(no `--spec-lookup` yet).

## 9. Kernel changes and validation

**None.** No `src/hip_*.hip` or generated `kernels.hip` edit was needed: the bus is a page-table
edit, the latent step rides the existing batched decode, and the injection uses the existing
embedding-override/`k_copy_f32` primitives. Consequently no `harness`, `gate`, or `check-all` run
was required; the targeted `swarm_core` suite and `unit` cover the changed paths.

## 10. Remaining gaps and smallest next step

1. **GPU reset, then isolate the spin.** Smallest next step after the card is healthy: one agent,
   ~2K-token prompt, no bus, `-c 8192`, `timeout 120`, under flock. If clean, 2 agents, then 8;
   then a 1-agent ~4K prompt with a tiny bus; then the original 8×~4K shape. If it spins, capture
   `rocprofv3 --kernel-trace` / `gdb -p` on the host thread and read the kernel/PC. Prime suspect:
   `nq==0`/`plast` underflow in `k_attn_b_h_tile_t`, possibly specific to the packed `qtiles8`
   (Wide-16 + `any_swa_wrap`) selection.
2. **E6**: bus gain R = 1/2/4 and near vs far, short prompts (proven path).
3. **E4 on real states with K<N**: run 8 agents with `--novelty-k 4` and compare kept vs random
   diversity (the code and unit reference are in place; the current runs used K=N or K=1).
4. **`--kv8` E5** and a **scoring** run (pass `--ref` an expected answer) to report KLD/score
   rather than only logit distance.
5. **Reader throughput**: wire `--spec-lookup` / measure a batched reader; current reader is
   single-stream (~65 tok/s).
6. **Prompt padding semantics**: page alignment pads with token 199999; publishing only the latent
   tail (or padding with the last real token) would remove that noise.
7. **W_a quality**: 0.583 held-out cos is weak; if the latent channel is pursued, a trajectory-fitted
   map (fit `h_t → h_{t+1}` residuals on real rollouts) is the principled fix, with `Hidden` as the
   zero-shot baseline.
