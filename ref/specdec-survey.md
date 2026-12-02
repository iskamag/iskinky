# Speculative Decoding Survey & DSpark Blueprint for Inkling-2-Mini on RX 6800 (`erisinky`)

Target hardware & baseline:
- **GPU:** AMD RX 6800 (`gfx1030`, 30 WGP / 60 CU, 512 GB/s GDDR6, 16,368 MiB VRAM).
- **Target model:** `Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf` — `inkling2_loop`, 26.4B total / ~3.4B active MoE (128 experts, `top_k = 8`, no shared expert), 24 physical layers (`0–5` prelude + `6–17` × 3 passes + `18–23` tail = 48 logical layer visits, 40 SWA-1024 + 8 full-attention slots, NoPE + 16-dim relative bias + 4-tap short-convs), `E = 2304`, `vocab_padded = 201024`, `vocab_unpadded = 200058`, `softcap = 30.0`.
- **VRAM budget:** 14,377 MiB (14.04 GiB) weights + 512 MiB `INK_VRAM_RESERVE` + ~320 MiB 65K `--kv4` target KV (272 MiB 8 full KV4 + 40 MiB 40 SWA KV8 + slack) + ~150 MiB arena/scratch ≈ **15,359 MiB used → ~1,009 MiB free VRAM**.
- **Measured `erisinky` baseline (commit `6b66b09`, `B=1` pipelined, `--kv4`, 65K ctx):**
  - `--loop-cd 0.35` (default): **62.6 tok/s** (`16.22 ms/step`)
  - `--loop-cd 0`: **70.9 tok/s** (`14.33 ms/step`)
- **Measured `erisinky` verify cost (commit `21605c1`, `verify_batch_on`, `--loop-cd 0.35`):**
  - `T = 2`: **30.71 ms**, `T = 3`: **35.46 ms**, `T = 4`: **40.99 ms** (`~4.8–5.5 ms` marginal per extra verify token; currently capped at `MVB_NT = SPEC_MAX_T = 4`, and `k_moe_down_b` is NOT expert-grouped yet!).

---

## 1. Directly Importable Artifacts for Inkling-2-Mini

| Artifact | HuggingFace Repo / File | Size | Params / Arch | Notes |
|---|---|---|---|---|
| **Native `DSpark` drafter** *(Winner)* | [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) → `dspark-Inkling-2-Mini-Q8_0.gguf` (origin: `mtp.safetensors` inside [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)) | **503.9 MB** (`468.46 MiB` tensors; verified local at `/home/iskam/AI/dspark-Inkling-2-Mini-Q8_0.gguf`) | **368M** (`dflash` 3-layer + RNN Markov head, block 8, borrows target `token_embd` & `output.weight`) | Official Thinking Machines speculator; supported in vLLM (`--speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'`), SGLang, and `llama.cpp` ([PR #32218](https://github.com/ggml-org/llama.cpp/pull/32218), local `llamacpp/src/models/dspark.cpp`). |
| **Community `DFlash 2` drafter** | [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) & GGUF [`magnitudedev/Inkling-2-Mini-DFlash2-GGUF`](https://huggingface.co/magnitudedev/Inkling-2-Mini-DFlash2-GGUF) (`Inkling-2-Mini-DFlash2-BF16.gguf`) | **~990 MB** BF16 (~300–500 MB community Q4/Q8 quants) | **495M** (5 SWA layers + 2-tap dynamic convs + low-rank top-K lattice selector, block 8) | Parallel block-diffusion drafter; supported in local `llamacpp/src/models/dflash2.cpp`. Larger & slightly lower reported `tau` (~2.9–3.1 on SPEED-bench) than native DSpark (~3.8–4.4+). |
| **Sibling small models** | *None* | — | — | Inkling-2 family is `Inkling-2-Mini` (26.4B/3.4B) and larger `Inkling-2-Small`; no Nano/Tiny sibling exists sharing the 200,058-token vocab. |
| **Vision `mmproj` GGUF** | [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) → `mmproj-F16.gguf` (`mmproj-F32.gguf` ~1.27 GB; community Q8_0 ~346 MB) | **639.3 MB** (F16, local at `/home/iskam/AI/mmproj-Inkling-2-Mini-F16.gguf`) | `inkling2v` multimodal projector | Ready for separate vision wiring (`--mmproj`). |

---

## 2. State-of-the-Art Speculative Decoding Survey (2025–2026)

### A. Native Block + Semi-Autoregressive Drafters: **DSpark** & **DFlash / DFlash 2** & **EAGLE-3**
- **DSpark** (DeepSeek / Thinking Machines; vLLM, SGLang [#30261/#30344](https://github.com/sgl-project/sglang), `llama.cpp` [PR #25173](https://github.com/ggml-org/llama.cpp/pull/25173) & [PR #32218](https://github.com/ggml-org/llama.cpp/pull/32218)): Combines a tiny **3-layer non-causal block-diffusion backbone** (predicts hidden states for all 7 future slots in **1 forward pass**, conditioned on target multi-depth hidden states injected into a tiny 3-layer KV cache) with a **rank-256 GRU-style RNN Markov head** that chains token dependencies across the 7 slots. Solves pure block-diffusion's tail coherence decay without sequential transformer passes. Reports **mean acceptance length `tau ≈ 3.8–4.4`** on general coding/math/chat (and up to **5.5–6.45** on structured JSON/tool-calls/agentic loops), giving **2.3–3.2×** speedup on dense-verify-friendly GPUs.
- **DFlash** ([arXiv:2602.06036](https://arxiv.org/abs/2602.06036), Feb 2026) & **DFlash 2** (`incoai/Inkling-2-Mini-DFlash2`, local `llamacpp/src/models/dflash2.cpp`): Pure parallel 1-pass block diffusion using target KV injection. DFlash 2 adds **2-tap dynamic input/output convolutions** inside every layer and a **top-K candidate lattice selector** (low-rank bilinear transition scorer `prev × gate × next` over top-K candidates per slot, avoiding DSpark's `markov_w2` 200k-vocab matvec per slot). However, for Inkling-2-Mini specifically, DFlash 2 is larger (5 layers / 495M vs DSpark's 3 layers / 368M), needs BF16 (~990 MB) or re-quantization, and reports lower mean `tau` (~2.9–3.1 on SPEED-bench) than Thinking Machines' native DSpark.
- **EAGLE-3** ([arXiv:2503.01840](https://arxiv.org/abs/2503.01840), Mar 2025): Multi-layer feature fusion + direct token prediction via training-time test. No pre-trained Inkling-2-Mini checkpoint exists, and EAGLE-3 drafts sequentially (`K` transformer passes vs DSpark's 1 backbone pass). Training one from scratch is unnecessary when official DSpark weights already exist.

### B. Looped-Transformer Self-Speculation (2025–2026)
- **LoopSpec** ([arXiv:2609.17184](https://arxiv.org/abs/2609.17184)), **LoopAhead** ([arXiv:2610.21594](https://arxiv.org/abs/2610.21594)), **LoopSkim** ([arXiv:2611.19896](https://arxiv.org/abs/2611.19896)), **PackLoop** ([arXiv:2611.30205](https://arxiv.org/abs/2611.30205)), **LoopCache** (Nov 2026), **WaveFront Decoding**: Extract drafts from early loop passes (e.g. pass 0 or pass 1) and pipeline verification across passes.
- **Why it loses badly on Inkling-2-Mini (RX 6800):**
  1. **Already empirically refuted locally (`inkling specprobe`, commit `21605c1`):** Pass-0 vs Pass-2 argmax agreement is only **59.4% on prose** (dropping to **51.6% under `--loop-cd 0.35`**) because layer 17 pass 2 activates ~32 pass-2-exclusive experts that never fire in passes 0–1 (`docs/research.md`). Even Pass-1 agreement is only **68.8% / 59.4%** (`tau ≈ 2.2–2.5`).
  2. **Terrible draft latency:** Even a 1-pass draft must run 6 prelude + 12 loop + 6 tail = **24 MoE layer visits + `lm_head`** (~7–8 ms **per single draft token** → ~22–24 ms for 3 draft tokens!), whereas DSpark drafts **all 7 tokens in ~4.0–4.5 ms total** with dramatically higher acceptance.

### C. MoE Self-Speculation & Verification-Cost Control (2025–2026)
- **The MoE Speculative Decoding Dilemma:** Verifying `T` tokens in parallel activates the **union** of `top_k = 8` experts per token across 128 experts — growing from 8 experts at `T=1` to ~26 at `T=4` and ~43 at `T=8`. On bandwidth-bound single-GPU RX 6800, this inflates `T_verify(T)` rapidly (`~16.2 ms → 41.0 ms at T=4 → ~58.5 ms at T=8` unless `k_moe_down_b` is expert-grouped).
- Key 2025–2026 papers:
  - **MoE-Spec** (Feb 2026): Enforces a verification-time expert capacity budget (lossy unless paired with exact fallback — NOT suitable for lossless verify, though informative).
  - **Cascade** (Jun 2025): Utility-driven adaptive draft length `K` — dynamically shrinks or disables `K` when `tau / (T_draft + T_verify(K+1))` falls below `1 / T_decode(1)`. **Directly applicable to `erisinky`!**
  - **DraftExpert** (Jul 2026) & **S2-MoE** (Aug 2026): Self-distilled resident draft expert / top-1 pruning for offloaded edge MoEs. Unnecessary here because all 14.04 GiB weights are already VRAM-resident and DSpark already exists.
  - **SP-MoE** (late 2025): Prefetching experts from host RAM (not needed for fully resident IQ4_XS).

### D. Training-Free Retrieval / Suffix Drafters (Zero VRAM, Composable Stage-1)
- **SuffixDecoding** ([arXiv:2411.04975](https://arxiv.org/abs/2411.04975), NeurIPS Spotlight): Dynamic CPU suffix tree over prompt + cross-turn history/tool outputs with acceptance-probability-calibrated draft length (up to 5.3× on agentic SWE-bench/code editing).
- **SAM-Decoding** ([arXiv:2411.10666](https://arxiv.org/abs/2411.10666)): `O(1)` amortized longest-suffix match via Suffix Automaton (dynamic prompt SAM + optional static corpus SAM).
- **Prompt Lookup / REST** ([arXiv:2304.04487](https://arxiv.org/abs/2304.04487), [arXiv:2311.08252](https://arxiv.org/abs/2311.08252)) & `llama.cpp`'s `ngram-mod` / `ngram-map-k4v` (`llamacpp/common/speculative.cpp`).
- **Role in `erisinky`:** We already ship basic `--spec-lookup` (+32.6% on code-echo). Upgrading `--spec-lookup` to a **CPU Suffix Automaton / Suffix Tree** (with cross-turn history) and chaining it **in front of DSpark** (just like `llama.cpp`'s proposer chain: hit → 0 ms draft; miss → fall through to DSpark) gives the best of both worlds for agentic/coding workloads at **0 MiB VRAM**.

---

## 3. Exact `DSpark` Implementation Blueprint for `erisinky`

Verified 100% against `/home/iskam/AI/dspark-Inkling-2-Mini-Q8_0.gguf` (`--verify OK`), `llamacpp/src/models/{dflash.cpp,dspark.cpp,inkling2-loop.cpp}`, `llamacpp/src/llama-kv-cache.cpp`, and `llamacpp/common/speculative.cpp`.

### 3.1 Exact GGUF Metadata & Tensor Census (`dspark-Inkling-2-Mini-Q8_0.gguf`)
- **Metadata:**
  - `general.architecture = "dflash"`, `general.size_label = "368M"`
  - `dflash.block_count = 3`, `dflash.block_size = 8` (1 anchor + 7 draft slots)
  - `dflash.embedding_length = 2304`, `dflash.feed_forward_length = 9216`
  - `dflash.attention.head_count = 24`, `dflash.attention.head_count_kv = 8`, `key_length = value_length = 128`
  - `dflash.attention.layer_norm_rms_epsilon = 1e-6`
  - `dflash.attention.sliding_window = 1025`, `sliding_window_pattern = [True, False, True]` (layers 0 & 2 SWA-1025, layer 1 Full!)
  - `dflash.rope.dimension_count = 128`, `dflash.rope.freq_base = 1000000.0` → **RoPE type = `LLAMA_ROPE_TYPE_NEOX`** (`llama-model.cpp:3933`: half-split pairs `(i, i + 64)`, NOT interleaved!)
  - `dflash.final_logit_softcapping = 30.0` (applied **after** adding Markov bias!)
  - `dflash.target_layers = [5, 23, 41, 48]`
  - `dflash.has_markov_context = True`, `dflash.has_confidence_head = False`, `dflash.sample_from_anchor = False`
- **All 58 tensors (`468.46 MiB` total data, 0 tail):**
  - **Shared / borrowed from target model (0 extra VRAM):**
    - `target.token_embd.weight` (`Q8_0 [2304, 201024]`, 469.31 MiB) — anchor row lookup only
    - `target.output.weight` (`Q8_0 [2304, 201024]`, 469.31 MiB) — base logits for draft slots `1..K`, sliced to `200058` unpadded rows
  - **Global / Markov RNN head (10 tensors, `203.10 MiB`):**
    - `token_embd_norm.weight` (`F32 [2304]`), `output_norm.weight` (`F32 [2304]`)
    - `mask_embd.weight` (`F32 [2304, 7]`, 0.015 MiB) — learned embeddings for draft slots `1..7`
    - `markov_ctx_mix.weight` (`F32 [4]`), `markov_ctx_norm.weight` (`F32 [2304]`)
    - `joint_proj.weight` (`BF16 [5120, 768]`, 7.50 MiB), `joint_proj.bias` (`F32 [768]`)
    - `markov_w1.weight` (`BF16 [256, 200058]`, **97.69 MiB**) — *pure 1-row embedding lookup (512 B/step)! Can optionally stay in pinned Host RAM to save 97.7 MiB VRAM!*
    - `markov_w2.weight` (`BF16 [256, 200058]`, **97.69 MiB**), `markov_w2.bias` (`F32 [200058]`, 0.19 MiB) — *re-quantizing `markov_w2` to Q8_0 on load halves both its VRAM (**51.9 MiB**) and its 7-step bandwidth (**-47%**)!*
  - **Per-layer × 3 (16 tensors/layer = 48 tensors, `88.45 MiB/layer`, `265.36 MiB` total):**
    - Context KV projection: `ctx_mix.weight` (`F32 [4]`), `ctx_norm.weight` (`F32 [2304]`), `attn_k_ctx.weight` (`Q8_0 [2304, 1024]`, 2.39 MiB), `attn_v_ctx.weight` (`Q8_0 [2304, 1024]`, 2.39 MiB), `attn_k_ctx_norm.weight` (`F32 [128]`).
    - Self-attention: `attn_norm.weight` (`F32 [2304]`), `attn_q.weight` (`Q8_0 [2304, 3072]`, 7.17 MiB), `attn_k.weight` (`Q8_0 [2304, 1024]`, 2.39 MiB), `attn_v.weight` (`Q8_0 [2304, 1024]`, 2.39 MiB), `attn_output.weight` (`Q8_0 [3072, 2304]`, 7.17 MiB), `attn_q_norm.weight` (`F32 [128]`), `attn_k_norm.weight` (`F32 [128]`).
    - SwiGLU FFN: `ffn_norm.weight` (`F32 [2304]`), `ffn_gate.weight` (`Q8_0 [2304, 9216]`, 21.52 MiB), `ffn_up.weight` (`Q8_0 [2304, 9216]`, 21.52 MiB), `ffn_down.weight` (`Q8_0 [9216, 2304]`, 21.52 MiB).

### 3.2 Exact Target Feature Tap Points (`dflash.target_layers = [5, 23, 41, 48]`)
From `llamacpp/src/models/inkling2-loop.cpp:85–122` and `inkling2.cpp:440–445`, target features are indexed by **logical layer visit** (execution order, NOT KV slot id!):

| Tap idx | Target visit | Exact tensor in `erisinky` (`engine.rs`) |
|---|---|---|
| `t = 0` | `visit = 5` | Running partial residual `cur` **entering** prelude physical layer `5` (= output of layer `4`, BEFORE layer `5`'s `attn_res` `mix()`!). |
| `t = 1` | `visit = 23` | Running partial residual `cur` **entering** loop pass `1`, physical layer `11` (`6 + 12 + (11 - 6) = 23`, = output of pass-1 layer `10`, BEFORE layer `11`'s `mix()`!). |
| `t = 2` | `visit = 41` | Running partial residual `cur` **entering** loop pass `2`, physical layer `17` (`6 + 24 + (17 - 6) = 41`, = output of pass-2 layer `16`, BEFORE layer `17`'s `mix()`!). |
| `t = 3` | `visit = 48` | Final `output_norm(mix(blocks, layer23_out, output_res_query))` immediately **before** `lm_head` (`output.weight`). |

> **Trap to avoid:** Do NOT capture post-`mix()` inputs for visits 5/23/41 — `inkling2-loop.cpp:107` sets `res->t_layer_inp[visit++] = cur` *before* calling `build_layer()` (where `mix()` happens). All 4 taps are `[2304]` f32 vectors per token (`36 KiB/token` temporary staging buffer during prefill/verify).

### 3.3 Pass 1 — Target Context Injection (`build_inject_ctx_mix`)
Runs after every target **prefill chunk** and after every **committed verify acceptance** (ONLY on the `acc` accepted positions `p` — never on rejected tokens!):

1. Let $T(p) = [t_0(p), t_1(p), t_2(p), t_3(p)] \in \mathbb{R}^{4 \times 2304}$ be the 4 captured target taps at position $p$.
2. **Markov RNN context vector** (only needed for the latest committed position `pos0 - 1`, kept in a tiny ring of `block_size + 1 = 9` vectors = 81 KiB/seq):
   $$f_{\text{rnn}}(p) = \text{RMSNorm}\!\left(\sum_{k=0}^{3} w^{\text{mctx}}_k \, t_k(p),\ \epsilon\!=\!10^{-6}\right) \odot \gamma^{\text{mctx}}$$
3. **Per-layer KV cache injection** for $l \in \{0, 1, 2\}$:
   $$c_l(p) = \text{RMSNorm}\!\left(\sum_{k=0}^{3} w^{\text{ctx}}_{l,k} \, t_k(p),\ 10^{-6}\right) \odot \gamma^{\text{ctx}}_l$$
   $$K^{\text{ctx}}_l(p) = \text{RoPE}_{\text{NEOX}}\!\Big(\text{RMSNorm}_{\text{head}}\big(W^{K,\text{ctx}}_l c_l(p),\ \gamma^{K,\text{ctx}}_l\big),\ p\Big) \in \mathbb{R}^{8 \times 128}$$
   $$V^{\text{ctx}}_l(p) = W^{V,\text{ctx}}_l c_l(p) \in \mathbb{R}^{8 \times 128} \quad (\text{no norm, no RoPE})$$
   Store $(K^{\text{ctx}}_l(p), V^{\text{ctx}}_l(p))$ into DSpark's persistent KV cache at position $p$:
   - **Layers 0 & 2:** SWA ring of length `1025` (fixed `2 × 1025 × 2 × 8 × 128 × 2 B = 8.0 MiB` fp16, or `4.0 MiB` kv8).
   - **Layer 1:** Full-attention KV (`65536 × 2 × 8 × 128 × 1 B = 128 MiB` in KV8, or `256 MiB` in fp16).

### 3.4 Pass 2 — DSpark Block Draft (`B = K + 1 <= 8` tokens at `pos0 .. pos0 + K`)
Given anchor token `id_last` (the last token emitted by the target, to be fed at `pos0`) and `f_rnn = f_rnn(pos0 - 1)`:

1. **Input block $X^{(0)} \in \mathbb{R}^{B \times 2304}$** (`dspark.cpp:193–224`):
   - Slot `s = 0`: $X^{(0)}_0 = \text{RMSNorm}(\text{target.token\_embd}[\text{id\_last}],\ 10^{-6}) \odot \text{dspark.token\_embd\_norm}$
   - Slots `s = 1..K`: $X^{(0)}_s = \text{dspark.mask\_embd}[s - 1]$ *(raw F32, NO norm!)*
2. **3 Transformer layers** ($l = 0, 1, 2$, `dflash.cpp:457–556`):
   - $u = \text{RMSNorm}(X^{(l)}, 10^{-6}) \odot \gamma^{\text{attn}}_l$
   - $Q = \text{RoPE}_{\text{NEOX}}(\text{RMSNorm}_{\text{head}}(W^Q_l u, \gamma^Q_l),\ \text{pos}_0 + s)$ (`24 × 128`)
   - $K^{\text{blk}} = \text{RoPE}_{\text{NEOX}}(\text{RMSNorm}_{\text{head}}(W^K_l u, \gamma^K_l),\ \text{pos}_0 + s)$ (`8 × 128`)
   - $V^{\text{blk}} = W^V_l u$ (`8 × 128`)
   - **Non-causal block attention** (`scale = 1 / sqrt(128)`, GQA 3:1):
     - Every block query $s \in \{0..K\}$ attends to `[persistent KV[p_min .. pos0 - 1] || ephemeral block KV[0 .. K]]` with **bidirectional (non-causal) visibility across all `B` block tokens**.
     - **SWA `block_uniform = true`** (`dspark.cpp:482`, `llama-kv-cache.cpp:1747`): on layers `0` and `2`, ALL $B$ queries share the **anchor's** SWA lower bound $p_{\min} = \max(0,\ \text{pos}_0 - 1024)$ (window `1025`), plus all $B$ block keys. On layer `1` (full), $p_{\min} = 0$.
     - **Zero draft KV rollback:** Keep $(K^{\text{blk}}, V^{\text{blk}})$ in a tiny scratch buffer; NEVER commit them to DSpark's persistent KV cache!
   - $Y = X^{(l)} + W^O_l \cdot \text{AttnOut}$
   - $v = \text{RMSNorm}(Y, 10^{-6}) \odot \gamma^{\text{ffn}}_l$
   - $X^{(l+1)} = Y + W^{\text{down}}_l \big(\text{SiLU}(W^{\text{gate}}_l v) \odot (W^{\text{up}}_l v)\big)$
3. **Final norm + shared target `lm_head` (ONLY slots `s = 1..K`, skip slot 0!):**
   - $H_s = \text{RMSNorm}(X^{(3)}_s, 10^{-6}) \odot \text{dspark.output\_norm}$
   - $\text{base}_s = \text{target.output.weight}[0..200058] \cdot H_s \quad \forall s \in \{1..K\}$ *(NO softcap yet!)*
4. **RNN Markov Head Rollout** (`dspark.cpp:348–426`, `rank R = 256`):
   - Init: `prev = id_last`, $h_0 = \mathbf{0} \in \mathbb{R}^{256}$.
   - For $i = 1 \dots K$:
     $$e_{\text{prev}} = W^{\text{mk1}}[\text{prev}] \in \mathbb{R}^{256}$$
     $$z = W^{\text{joint}} \cdot \big[\, h_{i-1};\ e_{\text{prev}};\ H_i;\ f_{\text{rnn}} \,\big] + b^{\text{joint}} \in \mathbb{R}^{768} \quad (\text{concat width } 256+256+2304+2304 = 5120)$$
     Split $z = (z_g, z_c, z_m)$ into three 256-d chunks:
     $$g = \sigma(z_g), \quad c = \tanh(z_c), \quad h_i = g \odot h_{i-1} + (1 - g) \odot c, \quad m_i = \tanh(z_m)$$
     $$\text{bias}_i = W^{\text{mk2}} m_i + b^{\text{mk2}} \in \mathbb{R}^{200058}$$
     $$\ell_i = 30.0 \cdot \tanh\!\left(\frac{\text{base}_i + \text{bias}_i}{30.0}\right)$$
   - **Token draw & lossless verification:**
     - **Greedy (`temp == 0`):** `prev = argmax(l_i)`; target verifies exact greedy prefix match.
     - **Probabilistic (`temp > 0`):** take top-64 of `l_i` sorted descending, $q_i = \text{softmax}(\text{top64}(\ell_i) / T)$, draw `prev ~ q_i` with a deterministic draft RNG stream, pass `(prev, q_i)` to lossless rejection sampling (`min(1, p_target(x) / q_i(x))`, residual resampling `norm(max(0, p_target - q_i))` on first rejection).
     - **Optional entropy/prob early-exit (`p_min`):** Since `has_confidence_head = false`, we can cheaply check `max(softmax(top64(l_i))) < p_min` on GPU/CPU to truncate low-confidence tail drafts and save MoE verify experts!

### 3.5 Interaction with `--loop-cd 0.35` & Multi-Turn / Prefix Caching
- **`--loop-cd 0.35`:** DSpark remains **100% lossless** (target verify computes the contrasted distribution). Because DSpark was distilled from uncontrasted Inkling-2-Mini (`--loop-cd 0`), expect ~5–8% lower `tau` under `--loop-cd 0.35` vs `--loop-cd 0` — measure both in interleaved A/B.
- **Prefix / Chunk Cache (`ChunkCache` / `.ikv`):** On a prefix-cache hit where target prefill was skipped, DSpark's 3-layer KV cache won't have the cached prefix's injected K/V yet. Two clean options: (a) store DSpark's tiny KV pages (~128 MiB max at 65K) alongside target prefix entries, or (b) gracefully fall back to suffix/lookup-only until enough recent tokens are injected (layers 0 & 2 only need a 1025-token window!).

---

## 4. RX 6800 (`gfx1030`) Hardware Math & Candidate Comparison

### Bandwidth & Latency Budget on RX 6800 (512 GB/s)
- **DSpark draft latency (`K = 4..7`):**
  - Context inject (`~4` accepted tok): `14.3 MiB` weights → **~0.15 ms**
  - 3-layer block forward (`B = K+1` tokens, 1 read of `265.4 MiB` Q8_0): **~1.2–1.5 ms**
  - Shared `target.output.weight` (`469.3 MiB` Q8_0, 1 read for `K` slots): **~1.2–1.5 ms**
  - Markov RNN (`K` steps): `K × 105.2 MiB` BF16 → **~1.1 ms (`K=4`) / ~1.9 ms (`K=7`)**; or with **on-load Q8_0 re-quant of `markov_w2`** (`K × 59.4 MiB`): **~0.65 ms (`K=4`) / ~1.1 ms (`K=7`)**.
  - **Total `T_draft`:** **~3.4–4.0 ms (`K=4`)** to **~4.2–4.8 ms (`K=7`)** (Q8_0 `w2`).
- **Target `verify_batch` latency (`T = K+1` tokens) — THE KEY LEVER:**
  - **Current `erisinky` (`verify_batch_on`, `k_moe_down_b` ungrouped, `MVB_NT=4` extrapolated to 8):**
    `T=4: 41.0 ms`, `T=5: ~46.0 ms`, `T=6: ~50.5 ms`, `T=8: ~58.5 ms`.
  - **With expert-grouped `k_moe_down_b` + `MVB_NT=8` (projected):**
    Grouping `k_moe_down_b` by expert (matching `k_moe_gu_b` via `k_moe_tiles_dec_b`) eliminates redundant IQ4_NL expert loads (`32→~24` at `T=4`, `64→~43` at `T=8`, saving ~1.5 GiB = ~3–4 ms at `T=8`) and removing `B=1` batched overhead (~4–5 ms) brings projected `T_verify`: **`T=5: ~34–38 ms`, `T=6: ~38–42 ms`, `T=8: ~44–49 ms`**.

### Ranked Candidate Comparison Table (RX 6800 16 GiB, alongside 14.04 GiB IQ4_XS + 65K `--kv4`)

| Rank | Candidate | Extra VRAM (Weights + 65K KV) | Draft Cost (ms / block) | Realistic Mean `tau` (Chat / Code / Agent) | Net tok/s — Current Verify (`--loop-cd 0.35` base: 62.6) | Net tok/s — Grouped-Down Verify (`T<=8`, base: 62.6 / 70.9) | Complexity in `erisinky` |
|---|---|---|---|---|---|---|---|
| **#1** | **Native `DSpark` (3L + RNN Markov)** (`dspark-Inkling-2-Mini-Q8_0.gguf`, `markov_w1` host / `w2` Q8_0 opt) | **~460–605 MiB** *(fits cleanly in 1,009 MiB free!)* | **3.5–4.8 ms** (for all `K=4..7` tokens) | **3.6–4.0** (chat/math) / **4.5–5.2** (code) / **5.5–6.4** (JSON/agent) | **66–91 tok/s** (`1.06–1.45×`; use `K=4..5` on chat, `K=7` on code) | **85–135+ tok/s** (**`1.36–2.15×`** vs 62.6; **`1.3–2.0×`** vs 70.9!) | **Medium** (~700–900 LOC Rust + 3–4 small HIP kernels; reuses `verify_batch_on` + `k_spec_cs_restore` + target `token_embd`/`output.weight`) |
| **#2** | **Verify-path Optimization (`MVB_NT=8` + expert-grouped `k_moe_down_b`) + Adaptive `K` (Cascade)** | **+5 MiB** (`spec_hist` `4→8`) | 0 ms | Multiplier for #1 & #3 | Prerequisite | **Cuts `T_verify(5..8)` by ~20–25%** — essential to unlock >1.5× with DSpark on MoE! | **Low–Medium** (~250 LOC in `hip_dec.hip`, `hip_spec.hip`, `engine.rs`) |
| **#3** | **Suffix Automaton / SuffixDecoding (Stage-1 before DSpark)** | **0 MiB VRAM** (~5–20 MiB Host RAM) | **< 0.05 ms** | **1.15** (chat) / **2.2–4.5** (code edit / agentic / tool loops) | **65–105 tok/s** on code/agent (0 gain on fresh prose) | **90–145 tok/s** on code/agent when chained before DSpark! | **Low** (~200 LOC pure Rust CPU SAM/suffix tree replacing/upgrading `specdec.rs`) |
| **#4** | **Community `DFlash 2`** (`incoai/Inkling-2-Mini-DFlash2` Q8/Q4) | **~450–650 MiB** (Q4/Q8; BF16 ~1.1 GiB too tight!) | **~2.8–3.8 ms** (5L + dyn conv + top-K lattice, no `w2` matvec) | **2.9–3.1** (general) / **~3.8–4.2** (code) | **60–75 tok/s** (`0.96–1.20×`) | **72–100 tok/s** (`1.15–1.60×`) | **Medium–High** (needs dynamic conv + lattice kernels + re-quantizing BF16 GGUF; worse `tau` than native DSpark) |
| **#5** | **Early-Pass Loop Self-Speculation** (LoopSpec / pass-0 or pass-1) | **0 MiB** | **~18–24 ms** (for 3 tokens!) | **2.0–2.4** (prose, measured 51–59% argmax) / **3.5** (code) | **35–55 tok/s** (**slower than baseline** on prose!) | **45–65 tok/s** (**net loss on general text**) | **Medium** — **Rejected** on Inkling-2-Mini due to layer-17 pass-2 divergence & high per-draft-token cost. |

---

## 5. Concrete Recommended Execution Plan for `erisinky`

1. **Step 1 — Upgrade Verify Engine for `T <= 8` MoE Efficiency (prerequisite for high speedup):**
   - Raise `MVB_NT` & `SPEC_MAX_T` from `4` → `8` (`hip_dec.hip`, `hip_spec.hip`, `specdec.rs`).
   - Add **expert-grouped `k_moe_down_b`** reusing `k_moe_tiles_dec_b` (eliminates duplicate IQ4_NL expert reads across the verify block) and benchmark `verify_batch_on` for `T = 1..8` via `inkling specprobe`.
2. **Step 2 — Implement Native `DSpark` (`--draft-dspark <path.gguf>`):**
   - Load `dspark-Inkling-2-Mini-Q8_0.gguf` (optionally keeping `markov_w1` in pinned host RAM and/or re-quantizing `markov_w2` BF16→Q8_0 on load to cut VRAM from `468 → 325 MiB` and speed up the 7-step Markov loop by ~40%).
   - Tap `[5, 23, 41, 48]` inside `encode_prefill_ex` / `layer_prefill_packed` / `verify_batch_on` / `encode_step_cx`.
   - Implement `DsparkEngine` (3-layer Q8_0 RoPE-NEOX transformer, SWA-1025/Full-KV8 cache, ephemeral non-causal block attention with `block_uniform`, shared target `token_embd`/`output.weight`, and 7-step RNN Markov head with greedy + top-64 probabilistic rejection sampling).
   - Add **Cascade-style adaptive `K ∈ [3..7]`** (plus optional `p_min` early truncation) so chat doesn't overpay MoE verification on low-acceptance tails while code/JSON gets full `K = 7`.
   - Verify **bit-exact parity** on the IQ4_XS gate (`--greedy`), lossless distribution under sampling, and interleaved 3-pair A/B on prose + coding + `nobs-e2e` agentic workloads (testing both `--loop-cd 0.35` and `--loop-cd 0`).
3. **Step 3 — Chain CPU Suffix Automaton (`SAM-Decoding` / `SuffixDecoding`) Ahead of DSpark:**
   - Upgrade `--spec-lookup` to a fast Rust Suffix Automaton with cross-turn prompt+output indexing; run it as Stage 1 (0 ms draft cost on exact code/tool repetitions) falling through to DSpark on misses.

---

## References
- Thinking Machines Lab — Inkling-2-Mini: <https://huggingface.co/thinkingmachines/Inkling-2-Mini>
- Unsloth Inkling-2-Mini GGUF (`dspark-Inkling-2-Mini-Q8_0.gguf`, `mmproj-F16.gguf`): <https://huggingface.co/unsloth/Inkling-2-Mini-GGUF>
- Inco AI / Magnitude DFlash 2 for Inkling-2-Mini: <https://huggingface.co/incoai/Inkling-2-Mini-DFlash2>, <https://huggingface.co/magnitudedev/Inkling-2-Mini-DFlash2-GGUF>
- `llama.cpp` DSpark & Inkling-2-Mini PRs & local reference code: [PR #25173](https://github.com/ggml-org/llama.cpp/pull/25173), [PR #32218](https://github.com/ggml-org/llama.cpp/pull/32218), [PR #32704](https://github.com/ggml-org/llama.cpp/pull/32704); local `llamacpp/src/models/{dflash.cpp,dspark.cpp,dflash2.cpp,inkling2-loop.cpp}`, `llamacpp/common/speculative.cpp`.
- DFlash: *Block Diffusion for Flash Speculative Decoding* — <https://arxiv.org/abs/2602.06036>
- EAGLE-3: *Scaling up Inference Acceleration of LLMs via Training-Time Test* — <https://arxiv.org/abs/2503.01840>
- SuffixDecoding: *Extreme Speculative Decoding for Emerging AI Applications* — <https://arxiv.org/abs/2411.04975>
- SAM-Decoding: *Speculative Decoding via Suffix Automaton* — <https://arxiv.org/abs/2411.10666>
- Looped Transformer Speculation: LoopSpec (<https://arxiv.org/abs/2609.17184>), LoopAhead (<https://arxiv.org/abs/2610.21594>), LoopSkim (<https://arxiv.org/abs/2611.19896>), PackLoop (<https://arxiv.org/abs/2611.30205>).
- MoE Speculative Decoding: MoE-Spec (Feb 2026), Cascade (Jun 2025), DraftExpert (Jul 2026), S2-MoE (Aug 2026), SP-MoE (late 2025).
