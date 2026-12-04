# ContextBus + peer-bus swarm: measured report

Branch `feat/context-bus` (based on `feat/latent-swarm` @ `9e3a292`), worktree `swarm-wt`.
Stage A is committed (`e917d9d`); this report and `SWARM_REPORT.md` are uncommitted.
Every GPU job ran under `flock /w/.inkling-gpu.lock` with `INK_VRAM_RESERVE=536870912`.
No `rocm-smi --showuse` was used as a health signal.

The honest summary: **the bus is a working, dense, refcounted page-table primitive with a clean
peer API; the swarm's latent channel remains weak; the agentic peer attempt transfers its partial
program but the clean content effect is small (+2/39 over a zero-page control), and the first big
"bus wins" number was an oracle leak and is invalidated.** Details below, with the invalid arms
marked.

---

## 1. Stage A — one shared `ContextBus` (commit `e917d9d`)

`src/context_bus.rs` is now the single bus. Nothing else holds page-table logic.

| item | API |
|---|---|
| handle | `Needle(u64)` |
| entry | `BusEntry { needle, sender, length, header_page, body_pages, refcount, closed, ttl, provenance, summary }` |
| registry | `ContextBus::{new,get,live,stats,tick}` |
| publish | `publish`, `publish_mode(Pin / Copy / Zero / Header)`, closed page-aligned range, dense source, pins or privately copies pages |
| attach | `attach`, `attach_ordered` (shuffled control), validates needle/closed/gain/page bound, `assert_attached_dense` before reads |
| lifetime | `detach` (skips pages the reader retired/COW'd), `release` (refuses while attached), `expire(ttl)` |
| provenance | `provenance_key(needle, marker, provenance)` = 4 cache-key tokens; same text + different needle cannot alias a prefix |
| notice | `BusEntry::notice().text()` = sender, token length, needle, short summary |
| peer facade | `PeerBus::{publish_context, attach_peer_context, detach, stats}` |
| serving | `PagedBatchEngine::{publish_context, release_peer, peer_stats}`, `POST /context/publish`, `POST /context/release`, `GET /context/stats`, per-request `peer_needle` / `peer_gain` / `peer_marker` |

Publisher COW is the existing page-table refcount (`prepare_prefill_cow*`), so a write into a
shared tail page allocates and copies. Attachment at a serving request is at the request's turn
boundary (position 0, full-attention only = far aperture). The request prompt is prefixed with
`bus_len` provenance tokens, so `req.prompt` index == logical position and prefix-cache keys carry
the needle.

Validation (all green):
- `unit`: 107 passed.
- `test swarm_core --paged`: 3/3 bit-exact (`share≡copy`, translation invariance, near-window bound).
- `test context_bus --paged`: two-session attach, notice text, unknown needle and
  release-while-attached refused, live pages 0→0; attach KLD vs no-bus 14.72 at the same layout
  (notice-only 11.57).
- `test context_bus_serve --paged`: publish→attach→detach→release twice + no-bus control,
  `attached_entries` 0 after each turn, live pages 0→0.
- Swarm refactor: `swarm/bus.rs` is only aperture/layout over `ContextBus`; E3 unchanged.

---

## 2. Stage B — research matrix on the swarm

### 2.1 Bus causality (text agents, 4 agents × 16 steps, ctx 2048, kv4, far unless noted)

Same reader positions in every content arm (only the page rows differ). `KLD` is the reader's
next-token distribution.

| arm | KLD vs no-bus | real-vs-zero content KLD | answer prefix shared |
|---|---|---|---|
| real (near) | 0.1212 | 0.1827 | 0/24 |
| real (far) | 0.1516 | 0.1564 | 0/24 |
| zero pages (far) | 0.0145 | — | — |
| shuffled pages (far) | 0.1287 | — | — |
| real header only, zero body (far) | 0.0398 | — | — |
| no bus | 0 | — | — |

Reading: content moves the distribution well beyond the page-layout/zero arm; a zero-page bus still
moves it 0.0145 (position/format effect), a header alone 0.0398, full content 0.15. Permuting the
pages keeps 85 % of the effect (0.129), as expected if the channel is content-driven. Pin vs copy is
already proven bit-identical by E3; the copy CLI arm hung under kv4 and was abandoned (E3 covers it).

### 2.2 NoPE / learned relative bias (8 text agents × 64 steps, ctx 8192)

KLD bus-vs-control (confounded by rel-bias changing the control itself; read across rows only):

| aperture | rel-bias | gain 1 | gain 2 | gain 4 |
|---|---|---|---|---|
| near | on | 0.0895 | 0.1019 | 0.1649 |
| near | off | 1.0087 | 1.0169 | 1.0898 |
| far | on | 0.0876 | 0.0781 | 0.0764 |
| far | off | 0.3435 | 0.3538 | 0.3802 |

- Near uptake grows with gain (0.0895→0.1649); far is flat (0.0876→0.0764). Gain duplicates pages
  at consecutive logical positions, so near (inside the reader's 1024 window) can be out-shouted,
  far cannot.
- `--no-relbias` works (verified directly: near g1 0.1573 on vs 1.0827 off at ctx 4096). It shifts
  the reader's own distribution far more than the bus, so this table is not a clean uptake measure;
  a clean rel-bias test needs real-vs-zero inside each rel-bias setting (only done at one cell:
  far real-vs-zero 0.1564 with bias on).
- At p0 = 1024 the far arm's first query sits exactly at d = 1024, so rel-bias is already clipped;
  shorter far buses (p0 < 1024) are not content-only. This is the main confound in the matrix.
- Per-slot attention uptake was not measured: no probe tap was wired into the swarm driver.

### 2.3 Selection (8 text agents, K=4, 16 steps, far, one seed)

| method | kept | diversity | KLD vs control | real-vs-zero | score (ref 35) |
|---|---|---|---|---|---|
| FPS (paper novelty) | [4,1,3,2] | 1.1985 | 0.1307 | 0.1334 | MISS |
| random | [1,2,3,7] | 1.1718 | 0.1372 | 0.1453 | HIT |
| last hidden | [4,1,3,2] | 1.1985 | 0.1307 | 0.1334 | MISS |
| closest-to-mean | [4,6,2,0] | 1.0900 | 0.1337 | 0.1216 | MISS |
| k-means++ | [4,7,1,6] | 1.1682 | 0.2367 | 0.2556 | MISS (answer prefix 24/24) |

FPS maximizes diversity but does not beat random on this task; k-means moves the distribution most
but not the greedy answer. `last` ties FPS because the agents' mean and final hidden states rank the
same way here. n=1 per cell: directional only.

### 2.4 Text vs latent (8 agents, ctx 2048, far, 32 reader tokens)

| steps | agent mode | agent phase | steps/s | score (ref 35) |
|---|---|---|---|---|
| 1 | Hidden | 27 ms | 300.4 | MISS |
| 2 | text | 55 ms | 288.9 | MISS |
| 2 | trajectory ridge | 119 ms | 134.0 | MISS |
| 2 | Hidden | 53 ms | 299.8 | MISS |
| 4 | text | 110 ms | 291.9 | MISS |
| 4 | **trajectory ridge** | 231 ms | 138.6 | **HIT** |
| 4 | Hidden | 106 ms | 300.9 | MISS |
| 32 | text | 886 ms | 289.0 | MISS |
| 32 | trajectory ridge | 1920 ms | 133.3 | MISS |
| 32 | Hidden | 856 ms | 298.9 | MISS |

- Text mode and Hidden are the same batched decode speed (~3.4 ms/step at b=8); the trajectory ridge
  is ~2.3× slower (host matvec) and does not beat text at any horizon. Four steps was the only arm
  that hit the answer.
- Reader throughput is ~65 tok/s for every arm.
- **Soft embedding** (latent-step agent's best arm: top-256, T=2, mix in `token_embd_norm` space,
  rescale 44.98, optional 50 % ridge blend) is implemented (`Inject::Soft`,
  `Engine::token_embd_row`, `run_latent_soft`, `--inject soft --soft-topk --soft-temp --blend`) and
  smoke-tested (4 agents × 8 steps: dense invariant `Ok(())`, bus publishes 4 pages, 4.9 s wall).
  It was not run on a non-degenerate task before the time ran out; that is the main missing latent
  measurement.

### 2.5 Agentic scored task (`nyx` Rust evaluator)

Task: implement `pub fn eval(src:&str,x:i64)->Result<i64,Err>` for a small expression language.
Reader sees only `spec.md` (token grammar, API); 3 visible smoke tests; 38–39 hidden semantic tests
(floor division/remainder, nonstandard precedence, right-assoc `^`, wrapping overflow,
short-circuit, gcd magnitudes, parse offsets) are copied in only at scoring. Agent loop: native
OpenAI `tool_calls` with one `run_shell` tool, `temperature=1.0`, `max_tokens=8192`, 16K→32K ctx.

Calibration (no bus):

| run | score | turns | tokens | wall |
|---|---|---|---|---|
| naked, 8 turns, max 2048, ctx 16K, temp 0.2 | 0/38 | 8 | 26.8k | 57 s |
| naked, 8 turns, max 8192, ctx 16K, temp 1.0 | 0/38 | 8 | 32.8k | 95 s |
| naked, 8 turns, max 8192, ctx 32K, temp 1.0 (grammar leak, old task) | 16/39 | 8 | 86.4k | 131 s |
| naked, 8 turns, max 8192, ctx 32K, temp 1.0 (flat grammar) | **16/39 (41 %)** | 8 | 43.0k | 131 s |
| publisher attempt, 10 turns, no bus | **27/39 (69 %)** | 10 | 57.2k | 252 s |

So the task has headroom at the 8-turn budget but not at 10 turns; 8/12/16-turn calibration is
incomplete.

**Invalid oracle arms (do not use).** The first bus matrix published `memo.md + reference.rs` as the
context. The reader then reproduced the reference (similarity to oracle 0.877; 39/39). That is a
copy detector firing, not a research result:

| arm (oracle bus) | score | tokens | wall |
|---|---|---|---|
| real (reference in bus) | 39/39 | 18.5k | 59 s |
| zero | 24/39 | 62.7k | 134 s |
| header only | 24/39 | 63.5k | 127 s |
| shuffled lines | 29/39 | 24.7k | 68 s |

**Clean peer-attempt arms.** Publisher = one no-bus agent run (seed 7, 10 turns, 27/39) whose own
transcript + final partial code (4,320 bus tokens, no memo/reference) is published. Reader turns=6,
temp 1, seed 1:

| arm | score | turns | tokens | comp | wall | copy of peer code | copy of oracle |
|---|---|---|---|---|---|---|---|
| peer content | **27/39** | 6 | 22.8k | 2.5k | 56 s | **0.934** | 0.459 |
| zero pages (same layout) | 25/39 | 6 | 49.0k | 3.7k | 86 s | — | — |
| header only (first page real) | 25/39 | 6 | 48.0k | 3.4k | 80 s | — | — |
| shuffled lines (same tokens) | 25/39 | 6 | 46.3k | 2.8k | 68 s | — | — |
| no bus (8 turns, unmatched) | 16/39 | 8 | 43.0k | 5.9k | 131 s | — | — |

Clean reading: the reader copies 93 % of the peer's partial implementation, so the bus does carry
the peer's *work* — but the peer attempt is itself 27/39, so the content gain over the zero-page
control is only +2/39 (5 %), and most of the apparent gain over the no-bus run is the extra context
layout/notice, not the content. The oracle-free bus is therefore a weak but real channel on this
task; the strong 39/39 result was leakage.

---

## 3. Bugs found and fixed during the matrix

1. `swarm/bus.rs` near aperture mapped full-attention pids into the SWA page class. Fixed: map the
   source's SWA pid for the same logical page (`source_swa_pid`). E3 green again.
2. `--no-relbias` wrote the table at `rel_bias*4`; `Layer::rel_bias` is already a byte offset into
   `pb`. Fixed (write at `rel_bias`).
3. `PublishMode::Header` skipped source validation and indexed an empty pid list. Fixed: only `Zero`
   skips the source.
4. Harness double-appended every turn, doubling reported token counts. Fixed (numbers above are
   post-fix for the peer arms; oracle-arm tokens are post-fix).
5. Hidden test `case_34` hardcoded `x=0` for an `x=3` expected value. Fixed; the real oracle arm
   then scored 39/39, confirming the detector.
6. The model sometimes emits `{"action":"run_shell",...}` as content instead of a native tool call;
   added a balanced-JSON fallback. Native tool calls work normally.
7. The server held `flock` for its whole lifetime, starving queued agents. Added
   `tools/bus_task/run_eval.sh`: one flock for the batch, server started under it, `trap` kills the
   server on exit, arms run sequentially.

Open system points:
- `cpu_moe` was **not exercised**: with 14.8 GiB of weights free, the loader reported
  `0 of 24 layers with their expert FFN on the CPU (mode HostTiered)`; only pinned-host experts
  would use it. The earlier `--cpu-offload` runs use the GPU expert path. The user's bugcheck request
  is unfulfilled.
- b=2 was chosen for 32K; the pool math at b=2 was 4096 full pages (1088 MiB) + 114 SWA (285 MiB)
  out of 1457 MiB. b=4 at 32K needs the same 4096 full pages (4×1024) + ~140 SWA ≈ 1438 MiB, so it
  should just fit, but it was not verified (lock contention). Concurrency does not affect the
  sequential single-request eval, only KV reservation; still, the user is right that it should be
  proven rather than assumed.
- Near aperture is not wired into serving (needs SWA-class bus pages); only the swarm driver uses
  near. Serving attaches far, full-attention only.

---

## 4. Repro

```bash
# Stage A tests
tools/inkdev.sh unit
tools/inkdev.sh test swarm_core --paged
tools/inkdev.sh test context_bus --paged
tools/inkdev.sh test context_bus_serve --paged

# Swarm matrix (examples)
flock /w/.inkling-gpu.lock ./target/release/inkling swarm -m $MODEL -c 2048 --kv4 \
  --agent-mode text --agents 4 --steps 16 --bus-mode real --bus-compare --aperture far \
  -n 24 -p "..." --ref 35
# rel-bias / gain:
... --aperture near|far --gain 1|2|4 [--no-relbias]
# selection: --select fps|random|last|mean|kmeans --novelty-k 4
# latent: --agent-mode latent --inject soft|hidden --wa traj_raw.bin --soft-topk 256 --soft-temp 2

# Agentic peer-bus eval (queues on the lock, always stops the server)
SEEDS="1 2 3" TURNS=6 MAXTOK=8192 B=2 tools/bus_task/run_eval.sh /tmp/bus-eval
```

---

## 5. Smallest next step

1. Run `tools/bus_task/run_eval.sh` once at `B=4 CTX=32768` to prove the page math, then 3 seeds of
   the clean peer arms with a matched 6-turn no-bus/notice-only baseline. The content effect is
   +2/39 at one seed; 3 seeds decide whether it is real.
2. Publish a stronger peer attempt (10 turns, 27/39) and a *second* peer attempt from a different
   seed; if the reader's score tracks the peer's score, the bus is an attempt-transfer channel, not
   a reasoning channel.
3. Only then re-run text-vs-latent (soft embedding) on the same task with the same 6-turn/8K budget.
   Judge latent on score, not NLL.
4. `cpu_moe` correctness/throughput check under `INK_CPU_MOE=first4` on a short run, then b=8 at
   16K/32K if it frees enough VRAM.
