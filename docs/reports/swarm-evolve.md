# Latent agent swarms (SwarmEvolve) — audit, rebuild, staged measurement

Status: **implemented and measured through E6 at b=8 with ~4K-token streams.** All E3 correctness
gates are bit-exact; the original 8-agent × ~4K shape that appeared to hang was traced to a
page-pool sizing/retirement bug (not a kernel loop) and now completes in 32.5 s. No generated or
hand-written kernel was changed. `wa.bin` is not committed (`.gitignore`); `tools/fit_wa.py` is the
precompute.

Branch `feat/latent-swarm` in `/w/swarm-wt` (host `/home/iskam/src/vibe/newinky/swarm-wt`).

## 0. Commits and files

| commit | subject |
|---|---|
| `a5c17b5` | `feat(swarm): latent agent swarms -- batched latent step, safe page bus, verified W_a` |
| `02e161d` | `fix(swarm): seed agent prompts, tolerate partial packed-prefill chunks, fix E3 harness` |
| `9e3a292` | `fix(paged): reserve the SWA window floor for every stream and retire idle streams` |

`a5c17b5`'s body was truncated by a heredoc mishap after "fits the papers"; the E1 numbers are in
`02e161d`/`9e3a292` and below.

Files (worktree):

- `src/swarm/mod.rs` — `SwarmCfg`, `prefill_agents` (packed batched prefill, h_0 per segment),
  `run_latent` (lockstep batched latent steps), reader prefill/decode, metrics.
- `src/swarm/bus.rs` — `publish`/`release`/`assert_bus_dense`/`assert_dense`; near/far, share/copy,
  gain duplication, page alignment checks.
- `src/swarm/fit.rs` — `Wa` (`WAV1` load/save, `matvec`, `latent_vec`, `reproduce_cos`), tiled
  multithreaded f64 Gram fit (non-GPU).
- `src/swarm/latent.rs` — the three injection arms + the engine's RMSNorm.
- `src/swarm/novelty.rs` — eqs. 4–5, brute-force reference test.
- `src/engine/batch.rs` — `BatchStepCfg`, `encode_step_batch_opts`, `step_batch_latent`,
  `batch_hidden_slot`, `batch_inject` (hidden-only batched decode + latent input).
- `src/engine/prefill.rs` — `prefill_packed_hidden`; SWA floor/retirement fixes.
- `src/engine/kv.rs` — `tok_norm` byte-offset fix, hidden accessors, page copy helpers.
- `src/engine/mod.rs` — `latent_buf`, SWA `swa_min` floor.
- `src/main.rs` — `swarm-fit`, `swarm-rollout`, `swarm`, `swarm-gain`, `--no-bus`.
- `tests/swarm_core.rs` — E3 gates.
- `tools/fit_wa.py` — uv + OpenBLAS f64 precompute, writes `WAV1`.
- `.gitignore` — `wa.bin`, `ref/research/`.

`SWARM_REPORT.md` is uncommitted.

## 1. Reproduction

```bash
CARGO_TARGET_DIR=/w/erisinky/target tools/inkdev.sh build
CARGO_TARGET_DIR=/w/erisinky/target tools/inkdev.sh unit

# independent W_a precompute (host; the NumPy wheel bundles OpenBLAS)
uv run --python 3.12 --with numpy python tools/fit_wa.py \
  --model /home/iskam/AI/Inkling-2-Mini-AD-IQ4_XS.gguf \
  --vocab 200058 --holdout 50 --rho-rel 1e-4 --out wa.bin --json /tmp/wa_full.json

# E3 (under flock via inkdev)
tools/inkdev.sh test swarm_core --paged

# E2 / E5 / E6 / E4 (direct, under flock; INK_VRAM_RESERVE=536870912)
flock /w/.inkling-gpu.lock inkling swarm-rollout -m $MODEL -c 2048 -p "..." --steps 32 --wa wa.bin
flock /w/.inkling-gpu.lock inkling swarm -m $MODEL -c 4096 --kv4 --agents 8 --steps 32 \
  --wa wa.bin --inject hidden --aperture near -n 16 -p "A farmer has 3 chickens ..."
flock /w/.inkling-gpu.lock inkling swarm-gain ... --aperture near|far
```

Every GPU command used `flock /w/.inkling-gpu.lock` and `INK_VRAM_RESERVE=536870912`; KFD PIDs,
VRAM and package power were checked before/after. (`rocm-smi --showuse` always reports 99 % on this
box and is not a health signal.)

## 2. Independent W_a verification (E1)

Paper eq. 2 row form: `W_a = W_in^T W_out (W_out^T W_out + rho I)^-1`, `d=2304`, `V=200058`.
With rows as vocabulary entries, the least-squares row map is `M = (Y^T Y+rho I)^-1 Y^T X` and
`W_a = M^T`; `e = W_a h`. `token_embd.weight` and `output.weight` are **Q8_0** `[2304, 201024]` and
**untied** (same-row cos 0.0216).

| fit | held-out `cos(W_a·W_out[v], W_in[v])` | γ | rho | residual |‖W_out A−W_in‖/‖W_in‖|
|---|---|---|---|---|---|
| draft `wa.bin` | mean **0.138**, min -0.042 | 48.001362 | 8.68e-3 | 17.79 | **REJECT** |
| fresh full fit (uv/OpenBLAS f64, holdout every 50th) | mean **0.5831**, min **-0.0401**, p1 **0.0164**, max 0.8889 | **48.001360** | **8.5098e-03** | **0.800** | accepted |
| fresh 20k fit (Rust, same holdout) | mean 0.5051, min 0.0344, p1 0.1365 | 48.001453 | 8.5074e-04 | 0.7695 | matches Python |

- Rust vs Python on the **same 20k rows**: flattened cos **1.000000**, relative error **5.2e-12**.
  The Rust orientation/Gram/ridge/Cholesky is correct now; the draft's was not.
- Full fit: **26.6 s** through uv/OpenBLAS. `cos(W_a·W_out[v], W_out[v])` = 0.036 (not a self-map).
- 4k-row 80/20 optimum: holdout cos 0.262. The full fit's 0.583 is a real but **modest** ceiling;
  ≈20 % of rows are below 0.02. **Hidden (`fout`) is the primary arm**; NormTok/Raw are the
  paper-faithful/naive comparisons. The engine only loads `WAV1`; the raw-hipBLAS fit path is gone.

Injection space: `k_embed_override` writes verbatim, replacing `RMSNorm_{tok_norm}(embd)`. RMSNorm
cancels a global scale, so Raw vs NormTok differ by the learned weight/norm, and Hidden is a
different norm family. All three were measured (E2).

## 3. E0 — checkout health

`tools/inkdev.sh build` green; `unit` **104 passed, 0 failed, 1 ignored**. `paged_core
prefill_bitexact` (1000/4096 tok) reports max abs diff 0e0 and 0/73728 rows differ. No gate was
needed: no core math or hand-written kernel changed.

## 4. E2 — one agent, 32 latent steps, three arms

Prompt 24 tokens, fp16, `-c 2048`. Uniform entropy ln(200058) = 12.2064.

| arm | mean drift | mean entropy | distinct argmax |
|---|---|---|---|
| norm_tok (paper-faithful) | 16.28 | 4.94 | 3 / 32 |
| **hidden (`fout`)** | **12.79** | **6.24** | 2 / 32 |
| raw (γ·unit, no norm) | 27.36 | 5.28 | 3 / 32 |

KLD (nats): `norm_tok‖hidden` **2.34** (first8 2.41/last8 2.12), `norm_tok‖raw` **4.89**,
`hidden‖raw` **3.23**. No vector collapse: drift stays >2.8 after 32 steps, entropy far below
uniform. The trajectory settles on the model's dominant format token (`68014`, `"\n\n"`) — a
decode-mode collapse of the base checkpoint, not a hidden-state collapse. 4-step smoke: 25.1 ms/step
for one stream through the batched path.

## 5. E3 — bus correctness (bit-exact, all green after the paged fix)

fp16, `-c 1024/2048`, under flock.

1. **share ≡ copy**: `PageTable::share_page` vs `k_page_copy` give **byte-identical 200058 logits**,
   identical 48-slot K/V rows at `p0`, `p0+23`, `p0+47`, and an identical decode step; release
   returns live pages to baseline.
2. **translation invariance**: the same prompt at `p0=0` and `p0=64` (near bus = the stream's own
   first 64 rows, conv state restored) gives **bit-identical 200058 logits** and **4 positions ×
   48 slots bit-identical**. Confirms NoPE placement (`d=pos−p` unchanged; τ≡1 below 8192).
3. **near-window bound**: a 36-page agent cache publishes 36 full pages and only the last **32**
   sliding-window pages; admission passes, release is refcount-balanced.

`assert_bus_dense` runs **before** the reader's first forward; the post-forward `assert_dense`
re-walks the full range and the actual SWA window and returned `Ok(())` on every bus run
(including b=8 and the 8×3.8K run). A hole would be an out-of-bounds GPU address, not a wrong logit.

## 6. E4 / E5 / E6 — novelty, batching, gain and aperture

### E4 — novelty on real hidden states

8 agents, 32 steps, `--novelty-k 4`: keep **[3, 5, 1, 2]** (seed closest to the swarm mean, then
greedy max-min cosine FPS). Mean pairwise cosine diversity of the kept set **1.1605** vs
**1.1409** for all 8 (the kept subset is slightly more diverse; the agents are already fairly
spread). The unit test checks FPS equal to a brute-force max-min reference and better than random
on synthetic clusters.

### E5 — batched agents

Short-prompt sweep: `-c 4096 --kv4`, near bus, 8 agents × (prompt+32) = 96 tokens, reader 16 tokens.

| b | latent ms/step | steps/s | agent prefill | reader control | reader + bus | bus pages / p0 | bus-vs-control KLD |
|---|---|---|---|---|---|---|---|
| 1 | 15.3 | 65 | 730 tok/s | 70.5 tok/s | 68.6 tok/s | 3 / 96 | 0.0756 |
| 4 | 4.7 | 211.7 | 1450 tok/s | 69.5 tok/s | 65.0 tok/s | 12 / 384 | 0.0670 |
| 8 | **3.4** | **298.0** | 1559.6 tok/s | 69.3 tok/s | 63.5 tok/s | 24 / 768 | **0.0727** |
| 8 (`--kv8`) | 3.3 | 298.7 | 1535 tok/s | 70.1 tok/s | 65.0 tok/s | 24 / 768 | 0.1121 |

Long-context (the original shape, `-c 8192 --kv4 --agents 8 --novelty-k 1`, prompt 3022 words):

- agents: **8 × 3776 tokens**, prefilled **30,208 tok in 20.4 s (1479 tok/s)**;
- latent phase **4.2 ms/step, 240 steps/s** (8 streams batched per step);
- novelty keeps **[4]** (closest to the mean);
- bus **119 pages / 3808 tokens**, `p0 = 3808`, reader own ~3776 tokens (≈7.6 K total);
- reader: control 58.4 tok/s, bus 62.3 tok/s; **bus-vs-control KLD 0.0653**;
- live pages: **294 SWA (735 MiB) + 952 full (253 MiB) ≈ 0.97 GiB** on a **1389 MiB** budget
  (313 SWA + 2284 full); release balanced; dense invariant `Ok(())`.
- Isolation ladder before it (each <120 s, all clean): 1 agent × 1920 tok; 2 × 1920; 8 × 1920
  (15,360 tok prefill at 1625 tok/s, 3.9 ms/step, 255 steps/s); 1 × 3776 + bus at p0=3808.

So **b=8 with ~3.8K-token streams and a ~7.6K reader is ~0.97 GiB of pages and completes in
32.5 s end to end** — the user's "8 streams × 4K ≈ 0.9 GiB" claim is confirmed.

Tight-budget path: `INK_PAGE_MIB=800` at the same b=8 shape allocates 313 SWA + 65 full pages and
**fails cleanly in 7 s** (`paged KV pool exhausted: no free page id`), no hang. The full-attention
pool cannot hold the agent caches at that budget; multi-stream `--kv-disk` is single-stream-only and
is not wired here, so the clean error is the intended behaviour.

### E6 — bus gain and aperture (b=4, short prompts, `-c 4096 --kv4`)

| aperture | gain 1 vs control KLD | gain 2 vs 1 | gain 4 vs 1 | answer at gain 4 |
|---|---|---|---|---|
| near | 0.0670 | 0.0065 | 0.0271 | changes |
| far | 0.0966 | 0.0143 | 0.0285 | changes |

Page duplication (the gain) costs no memory (the same pid mapped at consecutive logical pages) and
moves the output, so the bus is readable and merely out-shouted at gain 1, not unreadable. Far is
content-only (sliding-window slots never read it) and reaches only the **8 full-slot executions**
(`L5, L11×3, L17×3, L23` of 48); its KLD is larger at the first token because the bus is not in the
window. Near reaches all 48 executions while the bus is inside the reader's first 1024 positions.

## 7. Root cause of the long-context "hang"

First diagnosis was wrong: `rocm-smi --showuse` always says 99 % on this box, and a cold page cache
made a model load sit in `filemap_fault` for minutes (the GGUF is 14 GB; a 2-step rollout took >200 s
once the cache was evicted). The real long-context problem was the **SWA page pool**:

- the budget passed `swa_min = swa_tbl` (one stream's window), so 9 streams at 8K got **250** SWA
  pages although the concurrency floor is `33·streams + chunk/32 = 313`;
- each 512-token packed-prefill chunk then hit the "retire before allocating" path, which retired
  only the streams **in that call**, leaving the seven idle agents holding prefill-wide
  (33+16-page) tables. The original 8×~4K run churned there for >7 min (host 83 % of one core in
  page bookkeeping / driver sync, power ~41 W).

Fix (`9e3a292`, Rust only): `swa_min` includes the floor (load fails with a clear message if the
budget cannot meet it), and both prefill paths retire **every** idle stream below its current
window floor before the free-pool check. The exact original shape then completes in 32.5 s (E5).
No kernel loop, no unsigned underflow was found in `at_stage`/`qtiles8`; the fix is validated by
`prefill_bitexact`, `swarm_core`, and the ladder.

## 8. Bug list — draft vs rebuild

1. `tok_norm_weights` read at `tok_norm*4` (byte offset ×4) → out of bounds. Fixed.
2. Near bus mapped every agent page into the 33-entry SWA table with no bound. Fixed: only the
   last 32 visible logical pages; `assert_bus_dense` rejects a bus page the reader's table does not map.
3. `assert_dense` ran **after** the reader prefill; the first forward could read an `INVALID`
   (u32::MAX) entry = OOB GPU address. Admission now runs before the first forward.
4. `release` panicked when the reader had already retired a bus page; now skips pages whose mapping
   no longer holds the published pid.
5. One 1-token prefill per agent per step + 200k-logit readback. Replaced by `step_batch_latent`
   (one batched decode for all agents, hidden-only; logits only under `--probe`).
6. Sequential agent prefill → packed batched prefill with per-segment h_0 capture.
7. **Found in E5**: `prefill_agents` never wrote prompts to `TOKS`; all agents embedded token 0 and
   had identical h_0. Fixed and re-measured (distinct agents).
8. `prefill_packed_hidden` asserted a completing segment; partial-only chunks now use
   `prefill_packed`.
9. CPU `fit_from_rows` ignored `--threads` and streamed a scalar Gram (~10 TB traffic, 11 min).
   Replaced by a tiled 128×128 f64 fit; the accepted full fit is the uv/OpenBLAS tool.
10. `fit_gpu.rs` (raw `hipMalloc`/hipBLAS, outside accounting) deleted.
11. `row_cosine` compared `W_a y` to `y`, not `x`; replaced by `reproduce_cos(y,x)`.
12. E3 harness: false page leak (baseline reader not reset), unchunked >chunk prefill helper.
13. **Page pool under-provisioning / partial retirement** (section 7): the long-context failure.

Not changed: 8/48 layer-execution visibility of the far bus; partial pages cannot be masked (agents
are page-aligned by padding); reader decode is single-stream `step_on` (no `--spec-lookup` yet).

## 9. Kernel changes and validation

**None.** No `src/hip_*.hip` or generated `kernels.hip` edit: the bus is a page-table edit, the
latent step rides the existing batched decode, injection uses the embedding-override/copy
primitives, and the long-context fix is host-side page management. No `harness`, `gate`, or
`check-all` is required; the changed paths are covered by `unit`, `swarm_core` (3/3), and
`paged_core prefill_bitexact` (bit-identical at 1K/4K, 0/73728 rows differ).

## 10. Remaining gaps and smallest next step

1. **Accuracy/score**: all runs report KLD and answer text. The next smallest step is one scored
   task (pass `--ref` an expected answer) with b=8, K=4, near vs no-bus, to turn "the bus changes
   the distribution" into "the bus helps/hurts the answer".
2. **`W_a` is weak** (held-out cos 0.583). If the latent channel is pursued, fit a trajectory map
   (`h_t → h_{t+1}` residuals on real rollouts) and compare against Hidden as the baseline.
3. **Reader throughput** is single-stream ~65 tok/s; wire `--spec-lookup` (the paper's summarizer
   uses prompt-lookup speculative sampling) and measure.
4. **K<N at scale**: E4 was measured at 8 agents/K=4; the 4K run used K=1. A K=4 run at 8×2K fits
   and would test the bus with multiple agents at long context (bus = 4×61 = 244 pages, p0=7808;
   reader needs ~11.6K, so `-c 12288`).
5. **Prompt padding** inserts token 199999 to page-align; publishing only the latent tail or padding
   with the last real token would remove that semantic noise.
6. **Full-bus sizing**: reading all 8 agents' 4K caches would need a 32K reader context (1024 full
   pages, 273 MiB at kv4) — VRAM fits, but `max_ctx` and the O(n²) reader prefill make K=N at 4K
   the next scaling question.
