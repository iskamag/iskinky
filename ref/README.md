# Reference outputs used for parity checks

Both engines read `LMStudio-Inkling-2-Mini-Q4_K_M.gguf` (the file erisinky targets: arch `inkling2_loop`,
gu=Q4_K, dn=Q8_0, output=Q6_K).

## 24-token greedy parity (chat template applied, reasoning effort none)

Prompt `Say hello in French.`, greedy, 24 tokens, both engines produce identically:

    The user asks to say hello in French. Need answer likely "Bonjour". Need final concise. Ensure

  ours:      INK_STRICT_PARITY=1 ./target/release/inkling run -m .../LMStudio-Inkling-2-Mini-Q4_K_M.gguf \
                 -p "Say hello in French." -n 24 -c 1024 --greedy --effort none
  llama.cpp: llama-cli -m .../LMStudio-Inkling-2-Mini-Q4_K_M.gguf -p "Say hello in French." -n 24 \
                 --temp 0 --no-warmup -c 1024 -ngl 20 -st --reasoning-effort none
             (built with -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1030; it needs -ngl 20 because the 16.3 GiB
              file does not fit the 16 GiB card fully: -ngl 99 fails with a 16.4 GiB allocation error)

## Raw continuation (no chat template)

Prompt `The capital of France is`, greedy: both start ` Paris.` (ours: 16 tokens ` Paris.\n\nA. Proper noun\nB. Common noun\nC.`).

## Top-1 logit check

`INK_DUMP_LOGITS=1` prints the first step's top-8 logits; for `The capital of France is` the top token is
152717 = `ĠParis` (raw logit 46.42, softcapped by the sampler).

## Status of these claims

Both checks above were re-verified on commit `12d5b14` (2026-11-29 18:40Z), which fixes two host-side bugs of
mine from `0568b36` that broke *both* output paths without touching a kernel:

* `logits()` cleared the buffer's dirty flag before asking for the range copy, so the sampler saw stale
  logits on every step (sampling produced `<|message_system|>` / `TheTheThe...`);
* `token_at()` read the base of the host shadow instead of index `i`, so `--greedy` always returned
  `toks[0]` (the prompt's first token, "The").

Lesson for bench work here: check *both* output paths. Greedy exercises `token_at`, sampling exercises
`logits()`; a regression in either one leaves the other looking healthy.


## Two decode configurations (`src/hip_dec.hip`)

The hand-written decode kernels come in two lane decompositions, chosen at run time:

| | `k_mv` rows/wave | `k_moe_down` rows/wave | decode (bench, chunk 2048) |
|---|---|---|---|
| default | 2 for the short per-layer segments, 8 for `lm_head` | 4 | **53 tok/s** |
| `INK_STRICT_PARITY=1` | 8 everywhere | 8 | 47 tok/s |

They compute the same sums; only the fp32 reassociation of a 2304-term dot product differs (~1e-7 on a
logit), and over a 24-token greedy chain that is enough to move one token. So `INK_STRICT_PARITY=1` is
what the token-identical gate above is run with, and the default mode's checks are:

* the first-step logits of a raw continuation are identical in both modes:
  `INK_DUMP_LOGITS=1 ./target/release/inkling run -m <gguf> -p "The capital of France is" -n 1 --raw --greedy --effort none`
  -> `[logits] ... top8 152717:46.4224 ...` (152717 = `ĠParis`, raw logit 46.42);
* a standard-sampling run is coherent, e.g. `-p "Say hello in French." -n 24 --temp 1.0 --top-p 0.95 --top-k 64`
  -> a French greeting ("... Bonjour ...").

`hip/gemmtest/dec.hip` compares every decode kernel against the translated Metal versions on random data
(all five weight types, max abs 3.8e-5 on `|ref|max`~100) and prints their GB/s.
