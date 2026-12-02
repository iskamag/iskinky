# Reference outputs for `Inkling-2-Mini-AD-IQ4_XS.gguf` (clean base)

Primary active reference file (`AtomicChat/Inkling-2-Mini-GGUF`, unmodified `thinkingmachines/Inkling-2-Mini`,
13.97 GiB, arch `inkling2_loop`, 704 tensors). Weighting: `ffn_gate_up_exps` = IQ4_XS (type 23),
`ffn_down_exps` = IQ4_NL (type 20), dense linears / `token_embd` / `output` / `loop_*_ctrl_*` = Q8_0 (type 8),
norms/convs/router = F32. Fits 100% in 16 GiB VRAM with zero host tiering (`0` tensors over PCIe).
Check any GGUF with `python3 hip/ggufinfo.py <file> [--verify] [--quiet]`.

Run all 4 checks (`default` + `strict` × 2 prompts) in **one** 14 GiB model load via `./tools/inkdev.sh gate`.

## 24-token greedy, chat template, reasoning effort none (`--loop-cd 0`)

Prompt `Say hello in French.`, greedy, 24 tokens (identical in both `default` and `INK_STRICT_PARITY=1`):

    The user asks to say hello in French. This is a simple translation/language request. Need answer likely "

## 16-token greedy, chat template, reasoning effort none (`--loop-cd 0`)

Prompt `The capital of France is`, greedy, 16 tokens (identical in both `default` and `INK_STRICT_PARITY=1`):

    The user asks a simple factual question: "The capital of France

---

# Historical reference: `Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf`

Kept for reproducing older baselines (`INK_MODEL=/models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf ./tools/inkdev.sh gate`).

* 24-token (`Say hello in French.`):
  `The user asks to say hello in French. Need answer concise. French greeting: "Bonjour" (`
* 16-token (`The capital of France is`):
  `The user asks a simple factual question: "The capital of France`
