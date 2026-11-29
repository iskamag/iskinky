# Review: `iq4-kernels` (tip `9f2d47a`, base `rocm@80dab0d`) -- cleanliness and claim audit

Reviewer branch: **`iq4-review`**, six commits on top of `9f2d47a` (docs, build hygiene, dead code,
tests -- no kernel and no throughput change). Nothing rebased, merged or rewritten.

**Verdict: merge-ready**, with three corrections now in `docs/iq4-xs-kernels.md` and two conditions
(do not regenerate `src/kernels.hip`; treat "chunk 2048 is worse" as retracted). No blocker found that
requires touching code or history. The three claims that failed are all prose-level: they misstate a
measured number, they do not describe broken code, and the numbers behind them are corrected in place.

## What was actually run

Every measurement below: fresh `git clone -b iq4-kernels`, `cargo build --release` (exit 0) inside the
`inkling-rocm` image, GPU serialised with `flock /tmp/inkling-gpu.lock`, `-e INK_VRAM_RESERVE=1073741824`,
`--network=host --device=/dev/kfd --device=/dev/dri`, `~/AI` mounted as `/models`. Another agent held the
lock for stretches; its runs were never killed, and its contention explains two outliers I saw and then
re-ran (see "contention" below).

### Reproduced (with the number I got)

| claim | as written | mine | command |
|---|---|---|---|
| 4 greedy gates, both parity modes | match `ref/iq4xs-gate.md` char for char | 4 of 4 identical; `INK_CHECK=1` clean | `inkling run -p "Say hello in French." -n 24 -c 1024 --greedy --effort none` and `-p "The capital of France is" -n 16 ...` with/without `INK_STRICT_PARITY=1` |
| prefill, 110 tok, chunk 256 | 271.9 | **271.9** (404.5 ms), 272.1, 272.2 | `INK_CHUNK=256 inkling bench ... -n 32 -c 2048 --effort none` |
| prefill, 878 tok, chunk 512 | 398.7 | **398.7** (2202.2 ms), 398.4, 395.4 | `INK_CHUNK=512 ...` |
| prefill, 878 tok, chunk 1024 | 430.0 | 444.1, 444.1, 444.2 | `INK_CHUNK=1024 ...` |
| prefill, 878 tok, chunk 256 | 328.0 | 335.1, 335.3, 335.5 | `INK_CHUNK=256 ...` |
| decode, 110 tok | 64.0-64.2 | 64.11, 64.13, 64.19 | same bench, `decode` column |
| decode, `INK_DN_I8=1` | 66.0 | 66.08, 66.13 | `INK_DN_I8=1 ...` |
| zero host tier | 0.00 GiB pinned, 0 tensors over PCIe, 24/24 layers on GPU | `tier: 14.033 GiB device, 0.000 GiB pinned host, 0 of 704 tensors over PCIe`; `CPU MoE: 0 of 24 layers` | `inkling info -m ... -c 1024` |
| type census | Q8_0 178 / IQ4_NL 24 / IQ4_XS 24 / F32 478 tensors | identical, 1.556 / 4.271 / 8.068 / 0.137 GiB | same |
| raw continuation, top-1 logit | ` Paris`, `152717` @ 46.8682 | identical | `--raw -n 1` with `INK_DUMP_LOGITS=1` |
| Q4_K_M baseline | 104.5 prefill / 50.0 decode | 103.0, 104.3 (92.5 outlier) / 51.0, 51.3 (36.2) | same bench, other model |
| harness `hip/gemmtest/iq4test.hip` | table of 10 kernels | **`ALL OK`**, 13/13 checks within tolerance (12 before I added the 4-row fp32 case) | build+run commands in the doc |
| `54538c3..9bdb861` do not build | flagged by the author | `54538c3`, `49e04b5`, `9bdb861` all exit 101, 11 x `error[E0063]: missing field ty in initializer of engine::EmbedArgs`; `3aa6b2a`, `9f2d47a` build | `cargo build --release` at each rev |
| build warnings | not stated | 20 lib warnings, byte-identical set to `rocm@80dab0d` (diffed the two build logs); the build script's one diagnostic (`unused variable: hip`) is gone, leaving only its intentional `warning: inkling@0.1.0: building HIP kernels for gfx1030` banner | both builds |

### Did not reproduce -- the valuable part

1. **Decode "60.6-60.9 under `INK_STRICT_PARITY=1`"** (in the paragraph that starts "64.0-64.2 tok/s on
   the 110-token prompt"): on that same command strict is **58.40 / 58.51 / 58.53**. The 60.6-60.9 range
   is real, but it is the *24-token gate* command (`run -p "Say hello in French." -n 24`), which decodes
   from a shorter K/V: I measured 60.9 / 60.9 / 60.7 there. Two different commands, quoted as one. Fixed
   in the doc; the ~9% cost of strict is unchanged and correct in both.

2. **`INK_DN_I8=1` "flips token 15 of the `The capital of France is` gate"** -- the reason the flag is
   opt-in. It does not reproduce on `9f2d47a`. Both gates are **byte-identical** with and without the
   flag, at `-n 16` and at `-n 40`, on both prompts (diffed the full stdout). The mechanism is real -- the
   harness measures 3.25e-3 activation error for the int8 dot -- but the gate does not flip, at least not
   with this routing. The flag is still worth +2.0 tok/s (64.1 -> 66.1), so the *default* should not be
   changed on the strength of one review run either: the doc now says the flip is unreproduced rather
   than asserting it, and leaves the exact dot as the default. This is the author's call, not mine, and I
   changed no behaviour.

3. **"Prefill at chunk 2048 is not better than 1024"** (387.8 vs 430.0): **wrong, and backwards**.
   878 tok / chunk 2048 measures 444.7 / 444.8 / 444.8 and chunk 1024 measures 444.1 / 444.1 / 444.2. On
   an 878-token prompt both issue a *single* `min(n - p0, chunk)` dispatch, so they cannot differ by
   kernel geometry; the 387.8 was a contaminated run, and the conclusion drawn from it ("above the prompt
   length only the arena/scratch sizes change" -- which is true, and argues they must measure the same)
   was inverted. Struck from the doc.

Those three moved the two headline numbers *up* (chunk 1024 430.0 -> 444.1) and one *down* (strict
decode 60.9 -> 58.5). The claims a merge decision rests on -- the gates, the zero host tier, the census,
271.9 prefill -- are exact.

### Two claims that were not so much wrong as unfalsifiable

* **"4.1x prefill at 878 tokens / chunk 1024"** divided the new file's 878-token number by the old file's
  **110-token** number. Measured like for like, the Q4_K_M file does 226.5 / 227.9 tok/s at 878 tokens /
  chunk 1024, so the real ratio is **1.95x** (and 2.6x at 110 tokens). Still a large win; now checkable.
* **the microbench table's `k_moe_down 4 rows/wave, fp32 x = 224 GB/s`** row did not exist in the harness.
  224 is the *8* rows/wave fp32 number; 4 rows/wave fp32 is **299 GB/s**. The table therefore compared 449
  (4 rows, int8) with 224 (8 rows, fp32) and called the difference the cost of the flag; like for like it
  is 428-465 vs 299-300, ~1.45x. I added the missing `test_moe_down(20, 4, 1)` case so the claim is
  testable, and relabelled `fp32-x (strict)` to `fp32-x (exact)` since the 4-row fp32 case is not strict.

## What I fixed (commits on `iq4-review`)

    68336b6  info: drop the type_block/n_vocab dead-code suppressors, print the model size in GiB
    ac055a8  build: drop the unused `hip` binding (the one build-script warning)
    0a496c1  iq4test: cover the 4-rows/wave fp32-activation down dot, and label the two paths correctly
    28ed899  docs: correct the IQ4_XS handover where it did not survive re-measurement ...
    1d02283  docs: spell out every INK_MV_NR failure mode
    7b31c30  docs: review of the IQ4_XS branch -- what reproduced, what did not, and the conditions
    90cb938  docs: correct the commit list and the harness check count in the review note
    5ed0675  docs: mark the two sections the review did not re-run, and fix the heading spacing
    55411a8  docs: disclose the one unlocked load in the review note's contention section

* `Engine::info()` had `let _ = (type_block, self.n_vocab);` to silence an unused import, and printed the
  model size through `{}` on a byte count (`model 15.079901152 (704 tensors, ...)`). Now `model 14.04 GiB,
  704 tensors`, no suppressors, no new warnings.
* `build.rs` bound `src/kernels.hip` to a `Path` it never used -- the only build-script warning in the
  build, and pre-existing on `rocm`, not introduced by this branch.
* `docs/iq4-xs-kernels.md`: the three retractions above, plus the things a next agent actually needs and
  the doc did not have -- a copy-pasteable build/run recipe (the `docker run ...` it had could not be run),
  the real `inkling info` transcript (the one it had was a paraphrase: `census:` / `every layer:` are not
  lines the command prints, and the two `[inkling]` VRAM lines come from the loader), the accepted values
  and failure modes of `INK_MV_NR`, `INK_DN_I8`, `INK_CHUNK`, how to build and run the harness (and that
  it needs the device and `LD_LIBRARY_PATH`, and exits nonzero on mismatch), that `INK_PF_DEQ` is a
  proposal nothing reads, and a closing table of claim -> re-run -> verdict.

## Conditions, not blockers

1. **`src/kernels.hip` is generated and this branch hand-edited it.** I ran `python3 hip/gen.py` on a copy
   of the tip: it removes 70 lines (the `EmbedArgs.ty`/`MoeArgs.gu_type` fields, `iq4_lut16`,
   `deq16_iq4nl`, `deq16_iq4xs`, the Q8_0 arm of `k_embed`). `rocm@80dab0d`'s `kernels.hip` was
   byte-identical to a fresh `gen.py` run, so this is new. It fails loudly (the build stops on
   `a.gu_type`), not silently -- but "do not regenerate the kernels" is now a merge condition, or the
   three pieces move to the `.metal` sources.
2. **`git bisect` will hit a build break**: `54538c3`, `49e04b5` and `9bdb861` do not build (verified, all
   exit 101 with the same 11 missing-field errors). Documented; not rewritten, per the brief.
3. **`XQ_MAX 4096` in `k_mv`** (`src/hip_dec.hip`) is a hard bound on `K` for any Q8_0 segment -- this
   model's largest is 3072, but `Engine::load_with` does not check it, so a future Q8_0 model with
   `K > 4096` would write past two `__shared__` arrays. Latent, not current; flagged for whoever adds the
   next model file.
4. **`INK_MV_NR` with a value other than 1/2/4/8** silently leaves rows uncomputed (`INK_MV_NR=3` uses the
   `<2>` instantiation with 3-row stepping, so every third row gets a zero dot and then a normal epilogue)
   and `INK_MV_NR=0` divides by zero. It is a dev knob and the doc now says so; a one-line `assert!(matches!(v, 1|2|4|8))` in
   `src/engine.rs` would close it, but that is a code change and outside this brief.

## Left alone on purpose

* **Kernels and throughput.** No engine `.hip` touched (only the test harness `hip/gemmtest/iq4test.hip`),
  no launch geometry, no default changed. The prefill GEMM belongs to the agent on `prefill-gemm`.
* **`INK_DUMP_TOKENS=1` dumps only the first token** on the greedy path (`src/session.rs`: the pipelined
  loop never prints). Pre-existing on `rocm`, unrelated to this branch, and fixing it is a code change --
  but it is why a reviewer cannot diff this branch's token streams directly, and it is documented in
  `ROCM.md` as a parity tool, so it should be fixed by whoever owns that file.
* **`INK_CPU_MOE_CHECK`, `INK_NO_HGEMM`, `INK_NO_TENSOR`** are named in `ROCM.md`/`README.md` and do not
  exist in the code (and vice versa). Pre-existing doc drift on other files, untouched by this branch.
* **The prefill `INK_SKIP` breakdown, the dequant/FMA probe builds, the rocprofv3 decode profile, and
  "zero host tier is worth ~2.9 ms/token".** Unverified here (they need probe builds or a profiler), and
  none of them bears on whether this branch is mergeable. The doc marks them as not re-run rather than
  restating them.
* **`host`** -- an 8 KiB committed ELF binary in the repo root. Pre-existing on `rocm`, present in
  `80dab0d`, so not this branch's doing; the brief's scope is the branch diff.

## Tree scope (item 5 of the brief)

`git diff rocm...iq4-kernels --stat` = 13 files, 1028 insertions, 35 deletions:

    .gitignore 1 | build.rs 3 | docs/iq4-xs-kernels.md 210 | hip/gemmtest/iq4test.hip 457 |
    ref/iq4xs-gate.md 34 | src/batch.rs 3 | src/engine.rs 90 | src/gguf.rs 6 | src/hip_dec.hip 177 |
    src/kernels.hip 72 | src/kv256k.rs 5 | src/main.rs 2 | src/offload.rs 3

I read every hunk. All 13 belong to this work: the `EmbedArgs.ty` / `MoeArgs.gu_type` plumbing explains
`batch.rs`/`kv256k.rs`/`offload.rs`/`main.rs`, the type table explains `gguf.rs`, the `.gitignore` line is
`hip/gemmtest/iq4`, and `ref/iq4xs-gate.md` is the new reference. Nothing from another checkout was swept
in, and `rocm` has only moved one commit since `80dab0d` (`13dbc24`, `hip/ggufinfo.py`), which does not
intersect: the stat is identical against both bases. No debug prints, no committed binaries, no
timing-only path outside an env flag, no stale generated file; `build.rs`'s `rerun-if-changed` covers
exactly the five inputs of the include graph (verified against the `#include` lines, not the comment).

## Contention, and why I quote three runs -- plus one slip of mine

Two runs in this audit came out 10-30% slow and did not repeat: prefill 878/chunk 512 at 311.9 (then
398.4 / 398.7), prefill 878/chunk 1024 at 407.8 / 412.0 (then 444.1 x3), decode with `INK_DN_I8` at 49.8
(then 66.1 / 68.8), Q4_K_M at 92.5 and 36.2. Same command, same build, minutes apart, with the lock held
but another agent's job queued or running between my runs -- the lock serialises the card, not the
machine's page cache or its other CPU work. Every "does not reproduce" above was re-run three times
before it was written down; every number a reader might act on has a range, not a single run.

**One slip of mine, disclosed:** at 22:14Z I ran one `cargo build` + `inkling info` (a 14 GiB VRAM load)
*without* `flock`, to check a formatting change. It exited 0 and no run of mine was affected, but if the
other agent had a benchmark on the card in that window, that run of theirs is suspect. If you are reading
this because a number from that minute looks wrong: that is why. Everything in the tables above is from a
locked run before or after it.
