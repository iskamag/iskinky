# Reference outputs for `Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf`

Second reference file (AtomicChat, 14.04 GiB, arch `inkling2_loop`, 704 tensors, same tensor names as the
Q4_K_M file). Weighting: `ffn_gate_up_exps` = IQ4_XS (type 23), `ffn_down_exps` = IQ4_NL (type 20), every
dense linear incl. `token_embd`/`output` = Q8_0 (type 8), everything else F32.
Check any GGUF with `python3 hip/ggufinfo.py <file> [--verify] [--quiet]`.

It FITS: 14.04 GiB on a 16 GiB card, so llama.cpp runs it fully offloaded (`-ngl 99` works; the Q4_K_M file
needs `-ngl 20`).

## 24-token greedy, chat template, reasoning effort none

Prompt `Say hello in French.`, greedy, 24 tokens. llama.cpp (HIP, `-ngl 99`, all layers on the GPU):

    The user asks to say hello in French. Need answer concise. French greeting: "Bonjour" (

llama.cpp reported 64.9 tok/s prompt / 36.8 tok/s generation on this run (a second run of the 16-token gate
below: 69.4 / 40.7).

    llama-cli -m /models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf -p "Say hello in French." -n 24 \
        --temp 0 --no-warmup -c 1024 -ngl 99 -st --reasoning-effort none

## 16-token greedy, chat template, reasoning effort none

Prompt `The capital of France is`, 16 tokens:

    The user asks a simple factual question: "The capital of France

Both runs: `inkling-rocm` image, `-e LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/core-10.0/lib`,
`--network=host --device=/dev/kfd --device=/dev/dri`, model dir mounted as `/models`. Add `--log-disable
-co off --no-display-prompt --simple-io` to keep the text clean.

The uncensored/abliterated finetune answers differently from the Q4_K_M base model, so the Q4_K_M gate text
in `ref/README.md` is NOT the expected output here; compare against the two above.
