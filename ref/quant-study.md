# Inkling-2-Mini quantization catalogue — summary

**2026-11-29 · quant-study.** No GPU runs, no model downloads: GGUF headers read by HTTP range request,
everything else from the publishers' cards. Nothing under `erisinky/` touched.

## 0. Coverage

| what | count |
|---|---|
| HF repos whose name mentions an Inkling (30 query terms) | **482** |
| … that are Inkling-**2-Mini** (the 26.4B model we run) | **282** |
| … quants of the **base model** (declared `base_model: thinkingmachines/Inkling-2-Mini`) | **64 repos** |
| … quants of a **finetune** (different weights — §3c) | **~100 repos** |
| GGUF files whose header I actually parsed (full type histogram + per-tensor mix) | **128** |
| `.strata` packs | 3 (+ vision) |
| other runtime formats (MLX / EXL3 / AWQ / GPTQ / JANG / q4nx / .ninfer / Litert) | 31 |

Excluded by name, and they must not be confused with our model: *Inkling-2-Small*, *Inkling* (the 975B
flagship), *Inkling-Small*, *Inkling-0.6B*, LoRA/adapter repos, draft-only repos (DFlash2/dspark), and repos
with no weights.

## 1. The quality yardstick: this model has a KLD floor of ~0.0085

`drofn` ran the null test that makes every other KLD table readable [D]: the **lossless** GGUF (NVFP4 experts
0–19, BF16 elsewhere), weights untouched, scored against itself with only a runtime change:

| only change | KLD | top-1 |
|---|---:|---:|
| batch `-b 512` → `-b 256` | 0.0085 | 97.1 % |
| KV f16 → q8_0 | 0.0085 | 97.1 % |
| flash-attention off | 0.0085 | 97.1 % |

and, lowering one group at a time *in* that lossless file: output→Q8_0 **0.00001**, experts of blocks 20–23→4
bit **0.00075**, attention of blocks 18–23→Q8_0 **0.0005**, attention of blocks 0–5→Q8_0 **0.0086**,
attention of blocks 6–17 (the loop)→Q8_0 **0.0076**, token embedding→Q8_0 **0.0085**, all at once **0.0093**.

**So: a file at KLD ≈0.008–0.0093 or top-1 ≈97 % is indistinguishable from the original**; only changes before
or inside the loop move the output, and they do not add. Every published table below lands in 0.008–0.011
except the 3-bit-and-below files. Our current file's quality is therefore *not* the problem; its 16.27 GiB
size is.

## 2. What "ideal" means: keep the native codes

The checkpoint ships quantized (`quant_algo: NVFP4`): experts of blocks 0–19 NVFP4 (20.384B weights, E2M1 +
E4M3/16 + one F32 per expert), blocks 20–23 MXFP8 (4.077B), trunk BF16 (1.609B) [A][D][E][F][G].
GGUF **type 40** stores those codes *and* their E4M3 block scales verbatim, with the per-expert F32 factor as
a companion `*.scale` tensor (llama.cpp `conversion/inkling2.py`, `_repack_nvfp4_rows`) — so 20 of the 24
expert layers of a "NVFP4 preserved" GGUF are bit-exact to the checkpoint.

Measured cost of *not* doing it — layer 0 `ffn_gate_up_exps`, all 128 experts × first 4 rows = 1,179,648
weights, native codes from `unsloth/…UD-IQ4_XS.gguf` + its sidecar, dequantised with `gguf-py`'s
`NVFP4.dequantize_blocks`, compared with the same rows in our `LMStudio-Q4_K_M`:

| representation of the same weights | RMS(err)/RMS(w) |
|---|---:|
| native NVFP4 codes (as stored) | **0 %** |
| Q8_0 round-trip of them | 0.58 % |
| our Q4_K_M (second 4.5-bit rounding) | **7.04 %** (per-expert median 7.03 %, max 7.21 %) |

A k-quant therefore throws the native codes away and re-rounds them at the same budget — 7 % RMS that no
k-quant recovers. That is exactly what the "NVFP4 preserved" family avoids; the reason it does not show up in
KLD is §1.

## 3. Catalogue

### 3a. GGUF files, base model — every file I read, sorted by size

`bpw` = bytes·8/params from the file itself. `tier` = GiB above the 14.53 GiB measured weight budget;
`PCIe` = MB/token that implies (8 of 128 experts × tiered layers, measured 111 MB/tok at 1.74 GiB);
`max ctx` = context that still leaves zero tier with 32 KiB/token fp16 KV.

| file | GiB | bpw | experts gate_up / down | attn q,k,o / v | emb | out | needs (new types) | tier GiB | PCIe MB/tok | max ctx |
|---|---:|---:|---|---|---|---|---|---:|---:|---:|
| `Inkling-2-Mini-Pocket-8GB-GGUF/Inkling-2-Mini-Pocket-96x.gguf` | 5.70 | 2.45 | L0-4=IQ1_S,L5=IQ2_XXS,L6=IQ1_S,L7-8=IQ2_XXS,L9=IQ2_XS,L10=IQ2_XXS,L11=IQ2_XS,L12-14=IQ2_XXS,L15=IQ2_XS,L16=IQ2_S,L17-18=IQ2_XXS,L19=IQ2_XS,L20=IQ2_S,L21-22=IQ2_XXS,L23=IQ2_XS / L0-8=Q2_0,L9=NVFP4,L10-23=Q2_0 | Q8_0/Q4_K/Q5_K/Q6_K/IQ3_XXS,Q8_0/Q4_K/Q5_K/Q6_K,Q8_0/Q5_K/Q6_K / Q8_0/Q5_K/Q6_K | IQ4_XS | IQ4_XS | IQ2_XXS,IQ2_XS,IQ3_XXS,IQ1_S,IQ2_S,IQ4_XS,NVFP4,Q2_0 | 0.00 | 0 | 284k |
| `Inkling-2-Mini-8GB-GGUF/Inkling-2-Mini-8GB-64K.gguf` | 6.17 | 2.03 | L0-14=IQ1_S,L15-16=IQ2_XXS,L17-18=IQ1_S,L19=IQ2_XXS,L20-23=IQ1_S / L0-23=Q2_0 | Q4_K,Q4_K,Q4_K / Q4_K | IQ4_XS | IQ4_XS | IQ2_XXS,IQ1_S,IQ4_XS,Q2_0 | 0.00 | 0 | 269k |
| `Inkling-2-Mini-Bonsai-QAT-GGUF/Inkling-2-Mini-Bonsai-QAT-bonsai_6g1-step60.gguf` | 6.19 | 2.04 | L0-5=Q1_0,L6-17=Q2_0,L18-23=Q1_0 / L0-5=Q1_0,L6-17=Q2_0,L18-23=Q1_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q4_K | Q6_K | Q1_0,Q2_0 | 0.00 | 0 | 268k |
| `Inkling-2-Mini-Bonsai-QAT-GGUF/Inkling-2-Mini-Bonsai-QAT-bonsai_6g1-step75.gguf` | 6.19 | 2.04 | L0-5=Q1_0,L6-17=Q2_0,L18-23=Q1_0 / L0-5=Q1_0,L6-17=Q2_0,L18-23=Q1_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q4_K | Q6_K | Q1_0,Q2_0 | 0.00 | 0 | 268k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-VQ64-dense-q4.gguf` | 6.23 | 0.29 | L0-23=44 / L0-23=44 | Q4_0,Q4_0,Q4_0 / Q4_0 | Q4_K | Q4_0 | 44 | 0.00 | 0 | 267k |
| `Inkling-2-Mini-ik-llama-GGUF/Inkling-2-Mini-ik_llama-IQ1_KT.gguf` | 6.32 | 0.35 | L0-23=158 / L0-23=158 | Q8_0,Q8_0,Q8_0 / Q8_0 | 145 | Q5_K | 145,158 | 0.00 | 0 | 264k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-AD-IQ1_S.gguf` | 6.41 | 2.11 | L0-23=IQ1_S / L0-23=Q2_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q4_K | Q6_K | IQ1_S,Q2_0 | 0.00 | 0 | 261k |
| `Inkling-2-Mini-8GB-GGUF/Inkling-2-Mini-8GB-48K.gguf` | 6.48 | 2.13 | L0-12=IQ1_S,L13-23=IQ2_XXS / L0-23=Q2_0 | Q4_K,Q4_K,Q4_K / Q4_K | IQ4_XS | IQ4_XS | IQ2_XXS,IQ1_S,IQ4_XS,Q2_0 | 0.00 | 0 | 259k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-AD-IQ1_M.gguf` | 6.76 | 2.23 | L0-23=IQ1_M / L0-23=Q2_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q4_K | Q6_K | IQ1_M,Q2_0 | 0.00 | 0 | 250k |
| `Inkling-2-Mini-8GB-GGUF/Inkling-2-Mini-8GB-32K.gguf` | 6.82 | 2.24 | L0-8=IQ1_S,L9-14=IQ2_XXS,L15-23=IQ2_XS / L0-23=Q2_0 | Q4_K,Q4_K,Q4_K / Q4_K | IQ4_XS | IQ4_XS | IQ2_XXS,IQ2_XS,IQ1_S,IQ4_XS,Q2_0 | 0.00 | 0 | 248k |
| `Inkling-2-Mini-Pi-GGUF/Inkling-2-Mini-Mobile-K7-Chat.gguf` | 6.83 | 2.25 | L0-5=IQ1_S,L6-17=IQ2_XXS,L18-23=IQ1_S / L0-4=Q2_0,L5=NVFP4,L6-14=Q2_0,L15-17=NVFP4,L18-23=Q2_0 | Q4_0,Q4_0,Q4_0 / Q4_0 | Q4_K | Q4_0 | IQ2_XXS,IQ1_S,NVFP4,Q2_0 | 0.00 | 0 | 248k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-AD-IQ2_XXS-Q2-dense-q4.gguf` | 6.94 | 2.28 | L0-23=IQ2_XXS / L0-23=Q2_0 | Q4_0,Q4_0,Q4_0 / Q4_0 | Q4_K | Q4_0 | IQ2_XXS,Q2_0 | 0.00 | 0 | 244k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ1_S.gguf` | 7.23 | 2.38 | L0-4=IQ1_S,L5=IQ2_XXS,L6=IQ1_S,L7-8=IQ2_XXS,L9=IQ2_XS,L10=IQ2_XXS,L11=IQ2_XS,L12-14=IQ2_XXS,L15=IQ2_XS,L16=IQ2_S,L17-18=IQ2_XXS,L19=IQ2_XS,L20=IQ2_S,L21-22=IQ2_XXS,L23=IQ2_XS / L0-8=Q2_0,L9=IQ4_NL,L10-23=Q2_0 | Q8_0/Q4_K/Q5_K/Q6_K/IQ3_XXS,Q8_0/Q4_K/Q5_K/Q6_K,Q8_0/Q5_K/Q6_K / Q8_0/Q5_K/Q6_K | IQ4_XS | IQ4_XS | IQ2_XXS,IQ2_XS,IQ3_XXS,IQ1_S,IQ4_NL,IQ2_S,IQ4_XS,Q2_0 | 0.00 | 0 | 235k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-KLX-IQ1_S.gguf` | 7.23 | 2.38 | L0-4=IQ1_S,L5=IQ2_XXS,L6=IQ1_S,L7-8=IQ2_XXS,L9=IQ2_XS,L10=IQ2_XXS,L11=IQ2_XS,L12-14=IQ2_XXS,L15=IQ2_XS,L16=IQ2_S,L17-18=IQ2_XXS,L19=IQ2_XS,L20=IQ2_S,L21-22=IQ2_XXS,L23=IQ2_XS / L0-8=Q2_0,L9=NVFP4,L10-23=Q2_0 | Q8_0/Q4_K/Q5_K/Q6_K/IQ3_XXS,Q8_0/Q4_K/Q5_K/Q6_K,Q8_0/Q5_K/Q6_K / Q8_0/Q5_K/Q6_K | IQ4_XS | IQ4_XS | IQ2_XXS,IQ2_XS,IQ3_XXS,IQ1_S,IQ2_S,IQ4_XS,NVFP4,Q2_0 | 0.00 | 0 | 235k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-AD-IQ2_XXS-Q2.gguf` | 7.36 | 2.42 | L0-23=IQ2_XXS / L0-23=Q2_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q4_K | Q6_K | IQ2_XXS,Q2_0 | 0.00 | 0 | 231k |
| `AH-Inkling-2-Mini/AH-Inkling-2-Mini-IQ2_M.gguf` | 7.40 | 0.36 | L0-5=116,L6-17=117,L18-23=116 / L0-23=116 | Q4_0,Q4_0,Q4_0 / Q4_0 | Q8_0 | Q4_0 | 116,117 | 0.00 | 0 | 229k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ1_M.gguf` | 7.47 | 2.46 | L0-4=IQ1_S,L5=IQ2_XXS,L6=IQ1_S,L7-8=IQ2_XXS,L9=IQ2_XS,L10=IQ2_XXS,L11=IQ2_XS,L12-14=IQ2_XXS,L15=IQ2_XS,L16=IQ2_S,L17=IQ2_XS,L18=IQ2_XXS,L19-21=IQ2_S,L22=IQ2_XXS,L23=IQ2_XS / L0-8=Q2_0,L9=IQ4_NL,L10=Q2_0,L11=IQ4_NL,L12-16=Q2_0,L17=IQ4_NL,L18-23=Q2_0 | Q8_0/Q4_K/Q5_K/Q6_K/IQ3_XXS,Q8_0/Q4_K/Q5_K/Q6_K,Q8_0/Q5_K/Q6_K / Q8_0/Q5_K/Q6_K | IQ4_XS | IQ4_XS | IQ2_XXS,IQ2_XS,IQ3_XXS,IQ1_S,IQ4_NL,IQ2_S,IQ4_XS,Q2_0 | 0.00 | 0 | 227k |
| `Inkling-2-Mini-ik-llama-GGUF/Inkling-2-Mini-ik_llama-IQ2_KT.gguf` | 7.64 | 0.35 | L0=138,L1-23=153 / L0-2=155,L3-23=153 | Q8_0,Q8_0,Q8_0 / Q8_0 | 153 | Q5_K | 138,153,155 | 0.00 | 0 | 222k |
| `Inkling-2-Mini-GSQ-RCO-GGUF/Inkling-2-Mini-GSQ-RCO-IQ2_XS.gguf` | 7.89 | 2.60 | L0-9=IQ2_XXS,L10-11=IQ2_XS,L12=IQ2_XXS,L13-14=IQ2_XS,L15=IQ2_XXS,L16=IQ2_S,L17=IQ2_XS,L18=IQ2_XXS,L19-20=IQ2_XS,L21=IQ2_XXS,L22=IQ2_XS,L23=IQ2_S / L0-8=Q2_0,L9=NVFP4,L10-15=Q2_0,L16-17=NVFP4,L18-20=Q2_0,L21=IQ4_NL,L22-23=Q2_0 | Q8_0/Q6_K,Q8_0/Q6_K,Q8_0 / Q8_0 | Q4_K | Q5_K | IQ2_XXS,IQ2_XS,IQ4_NL,IQ2_S,NVFP4,Q2_0 | 0.00 | 0 | 214k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ2_XXS.gguf` | 7.90 | 2.60 | L0-4=IQ1_S,L5=IQ2_XXS,L6=IQ1_S,L7-8=IQ2_XXS,L9-11=IQ2_XS,L12-14=IQ2_XXS,L15=IQ2_XS,L16=IQ2_S,L17=IQ2_XS,L18=IQ2_XXS,L19-21=IQ2_S,L22=IQ2_XS,L23=IQ2_S / L0-4=Q2_0,L5=IQ4_NL,L6-7=Q2_0,L8-9=IQ4_NL,L10=Q2_0,L11=IQ4_NL,L12-16=Q2_0,L17-19=IQ4_NL,L20-23=Q2_0 | Q8_0/Q4_K/Q5_K/Q6_K/IQ3_XXS,Q8_0/Q4_K/Q5_K/Q6_K,Q8_0/Q5_K/Q6_K / Q8_0/Q5_K/Q6_K | IQ4_XS | IQ4_XS | IQ2_XXS,IQ2_XS,IQ3_XXS,IQ1_S,IQ4_NL,IQ2_S,IQ4_XS,Q2_0 | 0.00 | 0 | 213k |
| `Inkling-2-Mini-AP-GGUF/Inkling-2-Mini-AP-IQ2_XXS.gguf` | 7.90 | 2.60 | L0-4=IQ1_S,L5=IQ2_XXS,L6=IQ1_S,L7-8=IQ2_XXS,L9-11=IQ2_XS,L12-14=IQ2_XXS,L15=IQ2_XS,L16=IQ2_S,L17=IQ2_XS,L18=IQ2_XXS,L19-21=IQ2_S,L22=IQ2_XS,L23=IQ2_S / L0-4=Q2_0,L5=NVFP4,L6-7=Q2_0,L8-9=NVFP4,L10=Q2_0,L11=NVFP4,L12-16=Q2_0,L17-19=NVFP4,L20-23=Q2_0 | Q8_0/Q4_K/Q5_K/Q6_K/IQ3_XXS,Q8_0/Q4_K/Q5_K/Q6_K,Q8_0/Q5_K/Q6_K / Q8_0/Q5_K/Q6_K | IQ4_XS | IQ4_XS | IQ2_XXS,IQ2_XS,IQ3_XXS,IQ1_S,IQ2_S,IQ4_XS,NVFP4,Q2_0 | 0.00 | 0 | 213k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-KLX-IQ2_XXS.gguf` | 7.90 | 2.60 | L0-4=IQ1_S,L5=IQ2_XXS,L6=IQ1_S,L7-8=IQ2_XXS,L9-11=IQ2_XS,L12-14=IQ2_XXS,L15=IQ2_XS,L16=IQ2_S,L17=IQ2_XS,L18=IQ2_XXS,L19-21=IQ2_S,L22=IQ2_XS,L23=IQ2_S / L0-4=Q2_0,L5=NVFP4,L6-7=Q2_0,L8-9=NVFP4,L10=Q2_0,L11=NVFP4,L12-16=Q2_0,L17-19=NVFP4,L20-23=Q2_0 | Q8_0/Q4_K/Q5_K/Q6_K/IQ3_XXS,Q8_0/Q4_K/Q5_K/Q6_K,Q8_0/Q5_K/Q6_K / Q8_0/Q5_K/Q6_K | IQ4_XS | IQ4_XS | IQ2_XXS,IQ2_XS,IQ3_XXS,IQ1_S,IQ2_S,IQ4_XS,NVFP4,Q2_0 | 0.00 | 0 | 213k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-AD-IQ2_M.gguf` | 8.07 | 2.66 | L0-23=IQ2_XXS / L0-2=Q2_0,L3-5=IQ4_NL,L6-14=Q2_0,L15-19=IQ4_NL,L20-23=Q2_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q4_K | Q6_K | IQ2_XXS,IQ4_NL,Q2_0 | 0.00 | 0 | 208k |
| `Inkling-2-Mini-Metal-GGUF/Inkling-2-Mini-Metal-8.9G-IQ2_XXS.gguf` | 8.32 | 2.74 | L0-3=IQ1_S,L4-8=IQ2_XXS,L9-11=IQ2_XS,L12=IQ2_XXS,L13=IQ2_S,L14=IQ2_XXS,L15=IQ2_XS,L16=IQ2_S,L17=IQ2_XS,L18-19=IQ2_S,L20=IQ3_XXS,L21=IQ2_S,L22=IQ2_XS,L23=IQ3_XXS / L0-4=Q2_0,L5=IQ4_NL,L6-7=Q2_0,L8-9=IQ4_NL,L10=Q2_0,L11=IQ4_NL,L12=Q2_0,L13=IQ4_NL,L14-16=Q2_0,L17-19=IQ4_NL,L20=Q2_0,L21=IQ4_NL,L22-23=Q2_0 | Q8_0/Q4_K/Q5_K/Q6_K/IQ3_XXS,Q8_0/Q4_K/Q5_K/Q6_K,Q8_0/Q5_K/Q6_K / Q8_0/Q5_K/Q6_K | IQ4_XS | IQ4_XS | IQ2_XXS,IQ2_XS,IQ3_XXS,IQ1_S,IQ4_NL,IQ2_S,IQ4_XS,Q2_0 | 0.00 | 0 | 200k |
| `Inkling-2-Mini-Metal-GGUF/Inkling-2-Mini-Metal-8.9G.gguf` | 8.32 | 2.74 | L0-3=IQ1_S,L4-8=IQ2_XXS,L9-11=IQ2_XS,L12=IQ2_XXS,L13=IQ2_S,L14=IQ2_XXS,L15=IQ2_XS,L16=IQ2_S,L17=IQ2_XS,L18-19=IQ2_S,L20=IQ3_XXS,L21=IQ2_S,L22=IQ2_XS,L23=IQ3_XXS / L0-4=Q2_0,L5=IQ4_NL,L6-7=Q2_0,L8-9=IQ4_NL,L10=Q2_0,L11=IQ4_NL,L12=Q2_0,L13=IQ4_NL,L14-16=Q2_0,L17-19=IQ4_NL,L20=Q2_0,L21=IQ4_NL,L22-23=Q2_0 | Q8_0/Q4_K/Q5_K/Q6_K/IQ3_XXS,Q8_0/Q4_K/Q5_K/Q6_K,Q8_0/Q5_K/Q6_K / Q8_0/Q5_K/Q6_K | IQ4_XS | IQ4_XS | IQ2_XXS,IQ2_XS,IQ3_XXS,IQ1_S,IQ4_NL,IQ2_S,IQ4_XS,Q2_0 | 0.00 | 0 | 200k |
| `Inkling-2-Mini-GSQ-RCO-GGUF/Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf` | 8.36 | 2.75 | L0-6=IQ1_S,L7=IQ2_XXS,L8=IQ2_XS,L9=IQ2_XXS,L10=IQ2_S,L11=IQ2_XS,L12=IQ1_M,L13-14=IQ2_XXS,L15-16=IQ2_XS,L17=IQ2_S,L18=IQ2_XXS,L19=IQ2_S,L20-21=IQ1_M,L22-23=IQ2_XS / L0-7=Q2_0,L8-11=IQ4_NL,L12-13=Q2_0,L14-17=IQ4_NL,L18-21=Q2_0,L22=IQ4_NL,L23=Q2_0 | Q4_K/Q5_K/IQ4_XS,Q4_K/Q5_K/Q6_K/IQ4_XS,Q4_K/Q5_K/Q6_K/IQ4_XS / Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS | BF16 | IQ4_XS | IQ2_XXS,IQ2_XS,IQ1_S,IQ4_NL,IQ2_S,IQ4_XS,IQ1_M,Q2_0 | 0.00 | 0 | 199k |
| `Inkling-2-Mini-ik-llama-GGUF/Inkling-2-Mini-ik_llama-IQ2_KS.gguf` | 8.38 | 0.35 | L0-23=145 / L0-23=154 | Q8_0,Q8_0,Q8_0 / Q8_0 | 145 | Q5_K | 145,154 | 0.00 | 0 | 198k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q2_K.gguf` | 8.51 | 2.80 | L0-4=IQ1_S,L5=IQ2_XXS,L6=IQ1_S,L7=IQ2_XXS,L8=IQ2_XS,L9=IQ2_S,L10=IQ2_XS,L11=IQ2_S,L12-14=IQ2_XXS,L15-23=IQ2_S / L0-4=Q2_0,L5=IQ4_NL,L6=Q2_0,L7-11=IQ4_NL,L12-14=Q2_0,L15-19=IQ4_NL,L20=39,L21-23=Q2_0 | Q8_0/Q4_K/Q5_K/Q6_K/IQ3_XXS,Q8_0/Q4_K/Q5_K/Q6_K,Q8_0/Q5_K/Q6_K / Q8_0/Q5_K/Q6_K | IQ4_XS | Q4_K | IQ2_XXS,IQ2_XS,IQ3_XXS,IQ1_S,IQ4_NL,IQ2_S,IQ4_XS,39,Q2_0 | 0.00 | 0 | 194k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-KLX-Q2_K.gguf` | 8.51 | 2.80 | L0-4=IQ1_S,L5=IQ2_XXS,L6=IQ1_S,L7=IQ2_XXS,L8=IQ2_XS,L9=IQ2_S,L10=IQ2_XS,L11=IQ2_S,L12-14=IQ2_XXS,L15-23=IQ2_S / L0-4=Q2_0,L5=NVFP4,L6=Q2_0,L7-11=NVFP4,L12-14=Q2_0,L15-19=NVFP4,L20=39,L21-23=Q2_0 | Q8_0/Q4_K/Q5_K/Q6_K/IQ3_XXS,Q8_0/Q4_K/Q5_K/Q6_K,Q8_0/Q5_K/Q6_K / Q8_0/Q5_K/Q6_K | IQ4_XS | Q4_K | IQ2_XXS,IQ2_XS,IQ3_XXS,IQ1_S,IQ2_S,IQ4_XS,39,NVFP4,Q2_0 | 0.00 | 0 | 194k |
| `Inkling-2-Mini-GSQ-RCO-GGUF/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf` | 9.12 | 3.00 | L0-3=IQ1_S,L4=IQ1_M,L5=IQ1_S,L6-8=IQ2_XXS,L9=IQ2_XS,L10=IQ2_S,L11=IQ2_XS,L12=IQ1_M,L13=IQ2_S,L14=IQ2_XS,L15=IQ2_S,L16=IQ3_XXS,L17=IQ2_S,L18-19=IQ2_XXS,L20-23=IQ2_S / L0-6=Q2_0,L7-11=IQ4_NL,L12=Q2_0,L13-18=IQ4_NL,L19-20=Q2_0,L21-22=IQ4_NL,L23=Q2_0 | Q4_K/Q5_K/Q6_K/IQ4_XS,Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS,Q4_K/Q5_K/Q6_K/IQ4_XS / Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS | BF16 | Q5_K | IQ2_XXS,IQ2_XS,IQ3_XXS,IQ1_S,IQ4_NL,IQ2_S,IQ4_XS,IQ1_M,Q2_0 | 0.00 | 0 | 174k |
| `Inkling-2-Mini-Uncensored-Q2-3090-GGUF/Inkling-2-Mini-Uncensored-Q2K-Q2_0.gguf` | 9.26 | 3.05 | L0-19=Q2_K,L20-23=IQ4_NL / L0-19=Q2_0,L20-23=IQ4_NL | IQ4_NL,IQ4_NL,IQ4_NL / IQ4_NL | Q8_0 | IQ4_NL | Q2_K,IQ4_NL,Q2_0 | 0.00 | 0 | 170k |
| `Inkling-2-Mini-yukij_quant-GGUF/Inkling-2-Mini-yukij_quant-12GB-IQ2_S.gguf` | 9.56 | 2.85 | L0-5=IQ2_XS,L6-19=IQ2_S,L20-23=IQ3_XXS / L0-5=IQ2_XS,L6-19=IQ2_S,L20-23=IQ3_XXS | Q6_K,Q6_K,Q8_0 / Q6_K | Q6_K | Q6_K | IQ2_XS,IQ3_XXS,IQ2_S | 0.00 | 0 | 160k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ2_XXS.gguf` | 9.61 | 3.16 | L0-4=IQ2_XS,L5-23=IQ2_XXS / L0-23=IQ4_NL | Q5_K,Q5_K/Q6_K,Q5_K/Q6_K / Q6_K | Q8_0 | Q5_K | IQ2_XXS,IQ2_XS,IQ4_NL,IQ4_XS | 0.00 | 0 | 159k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-AD-IQ2_XXS.gguf` | 9.71 | 3.20 | L0-23=IQ2_XXS / L0-23=IQ4_NL | Q8_0,Q8_0,Q8_0 / Q8_0 | Q6_K | Q8_0 | IQ2_XXS,IQ4_NL | 0.00 | 0 | 155k |
| `Inkling-2-Mini-GSQ-RCO-GGUF/Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf` | 9.88 | 3.25 | L0-2=IQ1_S,L3-6=IQ2_XXS,L7-8=IQ2_XS,L9=IQ3_S,L10=IQ2_S,L11=IQ2_XS,L12=IQ3_XXS,L13=IQ2_XXS,L14-15=IQ2_S,L16=IQ3_XXS,L17=IQ2_S,L18=IQ2_XXS,L19-20=IQ2_XS,L21=IQ2_S,L22=IQ2_XS,L23=IQ2_S / L0-5=Q2_0,L6-23=IQ4_NL | Q4_K/Q5_K/Q6_K/IQ4_XS,Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS,Q4_K/Q5_K/Q6_K/IQ4_XS / Q8_0/Q5_K/Q6_K | BF16 | Q5_K | IQ2_XXS,IQ2_XS,IQ3_XXS,IQ1_S,IQ4_NL,IQ3_S,IQ2_S,IQ4_XS,Q2_0 | 0.00 | 0 | 150k |
| `Inkling-2-Mini-ik-llama-GGUF/Inkling-2-Mini-ik_llama-IQ3_KT.gguf` | 10.24 | 0.42 | L0-23=154 / L0-23=154 | Q8_0,Q8_0,Q8_0 / Q8_0 | IQ3_S | Q5_K | IQ3_S,154 | 0.00 | 0 | 139k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ2_S.gguf` | 10.31 | 3.39 | L0-4=IQ2_S,L5-23=IQ2_XS / L0-23=IQ4_NL | Q5_K/Q6_K,Q6_K,Q8_0/Q6_K / Q8_0 | Q8_0 | Q8_0 | IQ2_XS,IQ4_NL,IQ2_S | 0.00 | 0 | 136k |
| `Inkling-2-Mini-GSQ-RCO-GGUF/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` | 10.64 | 3.50 | L0-2=IQ1_S,L3-5=IQ2_XXS,L6=IQ2_S,L7=IQ2_XXS,L8=IQ3_XXS,L9-10=IQ3_S,L11=IQ3_XXS,L12=IQ2_XS,L13=IQ3_XXS,L14=IQ2_XS,L15=IQ3_S,L16=IQ2_S,L17=IQ3_XXS,L18-19=IQ2_XXS,L20=IQ3_XXS,L21=IQ3_S,L22=IQ3_XXS,L23=IQ2_S / L0-1=Q2_0,L2=IQ4_NL,L3=Q2_0,L4-23=IQ4_NL | Q4_K/Q5_K/Q6_K/IQ4_XS,Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS,Q8_0/Q4_K/Q5_K/Q6_K / Q8_0/Q4_K/Q5_K/Q6_K | BF16 | Q5_K | IQ2_XXS,IQ2_XS,IQ3_XXS,IQ1_S,IQ4_NL,IQ3_S,IQ2_S,IQ4_XS,Q2_0 | 0.00 | 0 | 126k |
| `Inkling-2-Mini-Metal-GGUF/Inkling-2-Mini-Metal-IQ3_XXS.gguf` | 10.72 | 3.53 | L0-5=IQ2_XXS,L6-11=IQ2_S,L12-23=IQ3_XXS / L0-23=IQ4_NL | Q6_K,Q6_K,Q6_K / Q6_K | Q6_K | Q6_K | IQ2_XXS,IQ3_XXS,IQ4_NL,IQ2_S | 0.00 | 0 | 123k |
| `Inkling-2-Mini-Metal-GGUF/Inkling-2-Mini-Metal.gguf` | 10.72 | 3.53 | L0-5=IQ2_XXS,L6-11=IQ2_S,L12-23=IQ3_XXS / L0-23=IQ4_NL | Q6_K,Q6_K,Q6_K / Q6_K | Q6_K | Q6_K | IQ2_XXS,IQ3_XXS,IQ4_NL,IQ2_S | 0.00 | 0 | 123k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-AD-IQ2_S.gguf` | 10.76 | 3.54 | L0-23=IQ2_S / L0-23=IQ4_NL | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | IQ4_NL,IQ2_S | 0.00 | 0 | 122k |
| `Inkling-2-Mini-Metal-GGUF/Inkling-2-Mini-Metal-11.6G-IQ3_XXS.gguf` | 10.77 | 3.55 | L0=IQ2_XXS,L1-3=IQ2_S,L4=IQ2_XS,L5-8=IQ2_S,L9-11=IQ3_XXS,L12=IQ2_S,L13-17=IQ3_XXS,L18=IQ2_S,L19-23=IQ3_XXS / L0-23=IQ4_NL | Q6_K,Q6_K,Q6_K / Q6_K | Q4_K | Q5_K | IQ2_XXS,IQ2_XS,IQ3_XXS,IQ4_NL,IQ2_S | 0.00 | 0 | 121k |
| `Inkling-2-Mini-Metal-GGUF/Inkling-2-Mini-Metal-refined.gguf` | 10.77 | 3.55 | L0=IQ2_XXS,L1-3=IQ2_S,L4=IQ2_XS,L5-8=IQ2_S,L9-11=IQ3_XXS,L12=IQ2_S,L13-17=IQ3_XXS,L18=IQ2_S,L19-23=IQ3_XXS / L0-23=IQ4_NL | Q6_K,Q6_K,Q6_K / Q6_K | Q4_K | Q5_K | IQ2_XXS,IQ2_XS,IQ3_XXS,IQ4_NL,IQ2_S | 0.00 | 0 | 121k |
| `Inkling-2-Mini-Metal-GGUF/Inkling-2-Mini-Metal-refined2-IQ3_XXS.gguf` | 10.77 | 3.55 | L0=IQ2_XXS,L1-3=IQ2_S,L4=IQ2_XS,L5-8=IQ2_S,L9-11=IQ3_XXS,L12=IQ2_S,L13-17=IQ3_XXS,L18=IQ2_S,L19-23=IQ3_XXS / L0-23=IQ4_NL | Q6_K,Q6_K,Q6_K / Q6_K | Q4_K | Q5_K | IQ2_XXS,IQ2_XS,IQ3_XXS,IQ4_NL,IQ2_S | 0.00 | 0 | 121k |
| `Inkling-2-Mini-Metal-GGUF/Inkling-2-Mini-Metal-refined2.gguf` | 10.77 | 3.55 | L0=IQ2_XXS,L1-3=IQ2_S,L4=IQ2_XS,L5-8=IQ2_S,L9-11=IQ3_XXS,L12=IQ2_S,L13-17=IQ3_XXS,L18=IQ2_S,L19-23=IQ3_XXS / L0-23=IQ4_NL | Q6_K,Q6_K,Q6_K / Q6_K | Q4_K | Q5_K | IQ2_XXS,IQ2_XS,IQ3_XXS,IQ4_NL,IQ2_S | 0.00 | 0 | 121k |
| `Inkling-2-Mini-GSQ-RCO-GGUF/Inkling-2-Mini-GSQ-RCO-IQ3_XS.gguf` | 10.85 | 3.57 | L0=IQ2_XXS,L1-3=IQ2_S,L4=IQ2_XS,L5-8=IQ2_S,L9-11=IQ3_XXS,L12=IQ2_S,L13-17=IQ3_XXS,L18=IQ2_S,L19-23=IQ3_XXS / L0-19=NVFP4,L20-23=IQ4_NL | Q8_0/Q6_K,Q8_0/Q6_K,Q8_0 / Q8_0 | Q4_K | Q5_K | IQ2_XXS,IQ2_XS,IQ3_XXS,IQ4_NL,IQ2_S,NVFP4 | 0.00 | 0 | 119k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ3_XXS.gguf` | 10.86 | 3.58 | L0=IQ2_XXS,L1-3=IQ2_S,L4=IQ2_XS,L5-8=IQ2_S,L9-11=IQ3_XXS,L12=IQ2_S,L13-17=IQ3_XXS,L18=IQ2_S,L19-23=IQ3_XXS / L0-23=IQ4_NL | Q8_0/Q4_K/Q5_K/Q6_K,Q8_0/Q5_K/Q6_K,Q8_0/Q6_K / Q8_0/Q6_K | Q4_K | Q5_K | IQ2_XXS,IQ2_XS,IQ3_XXS,IQ4_NL,IQ2_S | 0.00 | 0 | 119k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q2_K.gguf` | 11.06 | 3.64 | L0-3=Q3_K,L4-23=Q2_K / L0-23=Q4_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q5_K | Q2_K,Q3_K | 0.00 | 0 | 112k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ2_M.gguf` | 11.12 | 3.66 | L0-3=IQ3_S,L4-23=IQ2_S / L0-23=IQ4_NL | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | IQ4_NL,IQ3_S,IQ2_S | 0.00 | 0 | 110k |
| `Inkling-2-Mini-ik-llama-GGUF/Inkling-2-Mini-ik_llama-IQ3_KS.gguf` | 11.15 | 0.35 | L0-23=156 / L0-23=155 | Q8_0,Q8_0,Q8_0 / Q8_0 | 156 | Q5_K | 155,156 | 0.00 | 0 | 110k |
| `Inkling-2-Mini-ATX-SmallCard-GGUF/Inkling-2-Mini-ATX-8GB-10GB-3.7bpw.gguf` | 11.37 | 0.54 | L0-19=116,L20-23=117 / L0-10=116,L11-23=117 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | 116,117 | 0.00 | 0 | 102k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-AD-IQ3_XXS.gguf` | 11.71 | 3.86 | L0-23=IQ3_XXS / L0-23=IQ4_NL | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | IQ3_XXS,IQ4_NL | 0.00 | 0 | 91k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ3_XXS.gguf` | 12.39 | 4.08 | L0-4=IQ3_S,L5-23=IQ3_XXS / L0-2=Q5_0,L3-4=IQ4_NL,L5=Q5_0,L6-7=IQ4_NL,L8=Q5_0,L9-10=IQ4_NL,L11=Q5_0,L12-13=IQ4_NL,L14=Q5_0,L15-16=IQ4_NL,L17=Q5_0,L18-19=IQ4_NL,L20-23=Q5_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | IQ3_XXS,IQ4_NL,IQ3_S | 0.00 | 0 | 70k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-AD-IQ3_S.gguf` | 12.42 | 4.09 | L0-23=IQ3_S / L0-23=IQ4_NL | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | IQ4_NL,IQ3_S | 0.00 | 0 | 69k |
| `Inkling-2-Mini-16GB-GGUF/Inkling-2-Mini-16GB-128K.gguf` | 12.51 | 4.12 | L0-7=IQ2_S,L8-17=NVFP4,L18-19=IQ3_XXS,L20-21=IQ4_XS,L22-23=IQ3_S / L0-19=NVFP4,L20-23=IQ4_NL | Q6_K,Q6_K,Q6_K / Q6_K | Q6_K | Q6_K | IQ3_XXS,IQ4_NL,IQ3_S,IQ2_S,IQ4_XS,NVFP4 | 0.00 | 0 | 66k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q3_K_S.gguf` | 12.51 | 4.12 | L0-23=Q3_K / L0-23=Q4_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | Q3_K | 0.00 | 0 | 66k |
| `Inkling-2-Mini-ATX-SmallCard-GGUF/Inkling-2-Mini-ATX-12GB-4.2bpw.gguf` | 12.61 | 3.01 | L0-4=116,L5-11=NVFP4,L12=116,L13-17=NVFP4,L18-23=116 / L0-19=NVFP4,L20-23=116 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q5_K | Q5_K | NVFP4,116 | 0.00 | 0 | 63k |
| `Inkling-2-Mini-GSQ-RCO-GGUF/Inkling-2-Mini-GSQ-RCO-IQ4_XS.gguf` | 12.65 | 4.16 | L0-6=IQ3_XXS,L7-8=NVFP4,L9=IQ3_XXS,L10-17=NVFP4,L18-19=IQ3_XXS,L20-23=IQ3_S / L0-19=NVFP4,L20-23=IQ4_NL | Q8_0/Q6_K,Q8_0/Q6_K,Q8_0 / Q8_0 | Q5_K | Q5_K | IQ3_XXS,IQ4_NL,IQ3_S,NVFP4 | 0.00 | 0 | 62k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q3_K_M.gguf` | 12.70 | 4.18 | L0=IQ2_XS,L1-3=IQ2_S,L4=IQ3_XXS,L5-11=IQ4_NL,L12=IQ3_XXS,L13-17=IQ4_NL,L18=IQ3_XXS,L19=Q3_K,L20-21=IQ3_S,L22-23=IQ3_XXS / L0-23=IQ4_NL | Q8_0/Q4_K/Q5_K/Q6_K,Q8_0/Q4_K/Q5_K/Q6_K,Q8_0/Q6_K / Q8_0/Q6_K | Q5_K | Q5_K | Q3_K,IQ2_XS,IQ3_XXS,IQ4_NL,IQ3_S,IQ2_S | 0.00 | 0 | 60k |
| `Inkling-2-Mini-AP-GGUF/Inkling-2-Mini-AP-Q3_K_XL.gguf` | 12.70 | 4.18 | L0=IQ2_XS,L1-3=IQ2_S,L4=IQ3_XXS,L5-11=NVFP4,L12=IQ3_XXS,L13-17=NVFP4,L18=IQ3_XXS,L19=Q3_K,L20-21=IQ3_S,L22-23=IQ3_XXS / L0-19=NVFP4,L20-23=IQ4_NL | Q8_0/Q4_K/Q5_K/Q6_K,Q8_0/Q4_K/Q5_K/Q6_K,Q8_0/Q6_K / Q8_0/Q6_K | Q5_K | Q5_K | Q3_K,IQ2_XS,IQ3_XXS,IQ4_NL,IQ3_S,IQ2_S,NVFP4 | 0.00 | 0 | 60k |
| `Inkling-2-Mini-ik-llama-GGUF/Inkling-2-Mini-ik_llama-IQ4_KT.gguf` | 12.80 | 0.37 | L0-23=155 / L0-23=155 | Q8_0,Q8_0,Q8_0 / Q8_0 | 155 | Q6_K | 155 | 0.00 | 0 | 56k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ3_XS.gguf` | 12.82 | 4.22 | L0-23=IQ3_S / L0-2=Q5_0,L3-4=IQ4_NL,L5=Q5_0,L6-7=IQ4_NL,L8=Q5_0,L9-10=IQ4_NL,L11=Q5_0,L12-13=IQ4_NL,L14=Q5_0,L15-16=IQ4_NL,L17=Q5_0,L18-19=IQ4_NL,L20-23=Q5_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q5_K | IQ4_NL,IQ3_S | 0.00 | 0 | 56k |
| `Inkling-2-Mini-NVFP4-GGUF/inkling-2-mini-iq2_xs-nvfp4.gguf` | 12.88 | 4.24 | L0-19=NVFP4,L20-23=IQ2_XXS / L0-19=NVFP4,L20-23=IQ4_NL | IQ3_XXS,IQ3_XXS,IQ3_XXS / IQ3_XXS | IQ4_XS | IQ4_XS | IQ2_XXS,IQ3_XXS,IQ4_NL,IQ4_XS,NVFP4 | 0.00 | 0 | 54k |
| `Inkling-2-Mini-yukij_quant-GGUF/Inkling-2-Mini-yukij_quant-16GB-NVFP4.gguf` | 12.90 | 4.25 | L0-5=IQ3_XXS,L6-17=NVFP4,L18-19=IQ3_S,L20-23=IQ3_XXS / L0-19=NVFP4,L20-23=IQ4_NL | Q6_K,Q6_K,Q8_0 / Q6_K | Q6_K | Q6_K | IQ3_XXS,IQ4_NL,IQ3_S,NVFP4 | 0.00 | 0 | 53k |
| `Inkling-2-Mini-16GB-GGUF/Inkling-2-Mini-16GB-96K.gguf` | 13.01 | 4.28 | L0-7=IQ3_XXS,L8-17=NVFP4,L18-19=IQ3_S,L20-23=IQ4_XS / L0-19=NVFP4,L20-23=IQ4_NL | Q6_K,Q6_K,Q6_K / Q6_K | Q6_K | Q6_K | IQ3_XXS,IQ4_NL,IQ3_S,IQ4_XS,NVFP4 | 0.00 | 0 | 50k |
| `Inkling-2-Mini-ATX-GGUF/Inkling-2-Mini-ATX-AI4-4.4bpw.gguf` | 13.39 | 0.54 | L0-23=117 / L0-23=117 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | 117 | 0.00 | 0 | 38k |
| `Inkling-2-Mini-ik-llama-GGUF/Inkling-2-Mini-ik_llama-IQ4_KS.gguf` | 13.53 | 0.37 | L0-23=144 / L0-23=345 | Q8_0,Q8_0,Q8_0 / Q8_0 | 144 | Q6_K | 144,345 | 0.00 | 0 | 33k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q3_K_M.gguf` | 13.56 | 4.46 | L0-2=Q5_K,L3=Q4_K,L4-23=Q3_K / L0-2=Q5_0,L3-4=Q4_0,L5=Q5_0,L6-7=Q4_0,L8=Q5_0,L9-10=Q4_0,L11=Q5_0,L12-13=Q4_0,L14=Q5_0,L15-16=Q4_0,L17=Q5_0,L18-19=Q4_0,L20-23=Q5_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | Q3_K | 0.00 | 0 | 32k |
| `Inkling-2-Mini-MXFP4/Inkling-2-Mini-MXFP4.gguf` | 13.75 | 4.53 | L0-23=39 / L0-23=39 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | 39 | 0.00 | 0 | 26k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-AD-IQ4_XS.gguf` | 13.97 | 4.60 | L0-23=IQ4_XS / L0-23=IQ4_NL | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | IQ4_NL,IQ4_XS | 0.00 | 0 | 19k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_0.gguf` | 14.03 | 4.62 | L0-23=Q4_0 / L0-2=3,L3-23=Q4_0 | Q4_0/Q6_K,Q8_0,Q4_0 / Q8_0 | Q4_0 | Q6_K | 3 | 0.00 | 0 | 17k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ4_XS.gguf` | 14.05 | 4.63 | L0-23=IQ4_XS / L0-23=IQ4_NL | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | IQ4_NL,IQ4_XS | 0.00 | 0 | 17k |
| `Inkling-2-Mini-IQ4_NL-GGUF/Inkling-2-Mini-IQ4_NL.gguf` | 14.08 | 4.63 | L0-23=IQ4_NL / L0-2=Q5_1,L3-23=IQ4_NL | IQ4_NL,IQ4_NL,IQ4_NL / IQ4_NL | IQ4_NL | Q6_K | Q5_1,IQ4_NL | 0.00 | 0 | 16k |
| `Inkling-2-Mini-16GB-GGUF/Inkling-2-Mini-16GB-64K.gguf` | 14.09 | 4.64 | L0-19=NVFP4,L20-23=IQ4_XS / L0-19=NVFP4,L20-23=IQ4_NL | Q6_K,Q6_K,Q6_K / Q6_K | Q6_K | Q6_K | IQ4_NL,IQ4_XS,NVFP4 | 0.00 | 0 | 15k |
| `Inkling-2-Mini-NVFP4-GGUF/inkling-2-mini-nvfp4.gguf` | 14.11 | 4.65 | L0-23=NVFP4 / L0-23=NVFP4 | NVFP4,NVFP4,NVFP4 / NVFP4 | Q8_0 | Q6_K | NVFP4 | 0.00 | 0 | 15k |
| `Inkling-2-Mini-NVFP4-GGUF/inkling-2-mini-q4_k-nvfp4.gguf` | 14.11 | 4.65 | L0-23=NVFP4 / L0-23=NVFP4 | Q4_K,Q4_K,Q4_K / Q4_K | Q8_0 | Q6_K | NVFP4 | 0.00 | 0 | 15k |
| `Inkling-2-Mini-NVFP4-GGUF/inkling-2-mini-q4_k-nvfp4-v2.gguf` | 14.17 | 4.66 | L0-19=NVFP4,L20-23=Q4_K / L0-19=NVFP4,L20-23=Q5_0 | Q4_K,Q4_K,Q4_K / Q4_K | Q6_K | Q6_K | NVFP4 | 0.00 | 0 | 13k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ3_M.gguf` | 14.21 | 4.68 | L0-2=Q5_K,L3-8=Q4_K,L9-23=IQ3_S / L0-2=Q5_1,L3-4=IQ4_NL,L5=Q5_1,L6-7=IQ4_NL,L8=Q5_1,L9-10=IQ4_NL,L11=Q5_1,L12-13=IQ4_NL,L14=Q5_1,L15-16=IQ4_NL,L17=Q5_1,L18-19=IQ4_NL,L20-23=Q5_1 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | Q5_1,IQ4_NL,IQ3_S | 0.00 | 0 | 11k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q3_K_L.gguf` | 14.21 | 4.68 | L0-2=Q5_K,L3-8=Q4_K,L9-23=Q3_K / L0-2=Q5_1,L3-4=Q4_0,L5=Q5_1,L6-7=Q4_0,L8=Q5_1,L9-10=Q4_0,L11=Q5_1,L12-13=Q4_0,L14=Q5_1,L15-16=Q4_0,L17=Q5_1,L18-19=Q4_0,L20-23=Q5_1 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | Q5_1,Q3_K | 0.00 | 0 | 11k |
| `Inkling-2-Mini-OBLITERATED/Inkling-2-Mini-OBLITERATED-v2e-IQ4_NL.gguf` | 14.25 | 4.69 | L0-23=IQ4_NL / L0-5=Q5_1,L6-23=IQ4_NL | IQ4_NL,IQ4_NL,IQ4_NL / IQ4_NL | IQ4_NL | Q6_K | Q5_1,IQ4_NL | 0.00 | 0 | 10k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ4_XS.gguf` | 14.60 | 4.81 | L0-7=Q4_K,L8=Q5_K,L9-23=Q4_K / L0-23=IQ4_NL | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | IQ4_NL | 0.07 | 4 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ4_NL.gguf` | 15.00 | 4.94 | L0=Q6_K,L1-4=Q5_K,L5-23=IQ4_NL / L0-23=IQ4_NL | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | IQ4_NL | 0.47 | 30 | 0k |
| `Inkling-2-Mini-NVFP4-GGUF/inkling-2-mini-fp8-nvfp4-q2_k.gguf` | 15.31 | 5.04 | L0-19=NVFP4,L20-23=F8_E4M3 / L0-19=NVFP4,L20-23=F8_E4M3 | Q2_K,Q2_K,Q2_K / Q2_K | Q4_K | Q4_K | Q2_K,NVFP4,F8_E4M3 | 0.78 | 50 | 0k |
| `Inkling-2-Mini-AMD-GGUF/Inkling-2-Mini-h6-lbf16-UD-Q4_K_M.gguf` | 15.31 | 5.04 | L0-19=NVFP4,L20-23=Q5_K / L0-19=NVFP4,L20-23=Q8_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q6_K | NVFP4 | 0.78 | 50 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-AD-Q4_K.gguf` | 15.39 | 5.07 | L0-23=Q4_K / L0-23=Q5_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | none | 0.86 | 55 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_1.gguf` | 15.45 | 5.09 | L0-23=3 / L0-23=3 | 3/Q6_K,Q8_0,3 / Q8_0 | 3 | Q6_K | 3 | 0.92 | 59 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf` | 15.47 | 5.09 | L0-5=Q4_K,L6-17=Q5_K,L18-23=Q4_K / L0-23=IQ4_NL | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | IQ4_NL | 0.94 | 60 | 0k |
| `Inkling-2-Mini-NVFP4-GGUF/inkling-2-mini-fp8-nvfp4-q3_k.gguf` | 15.48 | 5.10 | L0-19=NVFP4,L20-23=F8_E4M3 / L0-19=NVFP4,L20-23=F8_E4M3 | Q3_K,Q3_K,Q3_K / Q3_K | Q6_K | Q4_K | Q3_K,NVFP4,F8_E4M3 | 0.95 | 61 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_S.gguf` | 15.71 | 5.17 | L0-23=Q4_K / L0-2=Q5_1,L3-4=Q5_0,L5=Q5_1,L6-7=Q5_0,L8=Q5_1,L9-10=Q5_0,L11=Q5_1,L12-13=Q5_0,L14=Q5_1,L15-16=Q5_0,L17=Q5_1,L18-19=Q5_0,L20-23=Q5_1 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | Q5_1 | 1.18 | 75 | 0k |
| `Inkling-2-Mini-NVFP4-GGUF/inkling-2-mini-fp8-nvfp4-q4_k.gguf` | 15.77 | 5.19 | L0-19=NVFP4,L20-23=F8_E4M3 / L0-19=NVFP4,L20-23=F8_E4M3 | Q4_K,Q4_K,Q4_K / Q4_K | Q8_0 | Q6_K | NVFP4,F8_E4M3 | 1.24 | 79 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf` | 16.19 | 5.33 | L0-23=Q4_K / L0-5=Q8_0,L6-7=Q5_0,L8=Q8_0,L9-10=Q5_0,L11=Q8_0,L12-13=Q5_0,L14=Q8_0,L15-16=Q5_0,L17=Q8_0,L18-19=Q5_0,L20=Q8_0,L21-22=Q5_0,L23=Q8_0 | Q4_K,Q4_K,Q4_K / Q4_K/Q6_K | Q4_K | Q6_K | none | 1.66 | 106 | 0k |
| `Inkling-2-Mini-GGUF/inkling-2-mini-q4_k_m.gguf` | 16.28 | 5.36 | L0-23=Q4_K / L0-5=Q8_0,L6-7=Q5_0,L8=Q8_0,L9-10=Q5_0,L11=Q8_0,L12-13=Q5_0,L14=Q8_0,L15-16=Q5_0,L17=Q8_0,L18-19=Q5_0,L20=Q8_0,L21-22=Q5_0,L23=Q8_0 | Q4_K,Q4_K,Q4_K / Q4_K/Q6_K | Q4_K | Q6_K | none | 1.75 | 111 | 0k |
| `Inkling-2-Mini-ATX-GGUF/Inkling-2-Mini-ATX-NVFP4Q8-5.4bpw.gguf` | 16.35 | 5.38 | L0-19=NVFP4,L20-23=Q8_0 / L0-19=NVFP4,L20-23=Q8_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | NVFP4 | 1.82 | 116 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ4_NL.gguf` | 16.42 | 5.41 | L0-19=IQ4_NL,L20-23=Q8_0 / L0-19=IQ4_NL,L20-23=Q8_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | IQ4_NL | 1.89 | 120 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-NVFP4.gguf` | 16.42 | 5.41 | L0-19=NVFP4,L20-23=Q8_0 / L0-19=NVFP4,L20-23=Q8_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | NVFP4 | 1.89 | 120 | 0k |
| `Inkling-2-Mini-NVFP4-GGUF/Inkling-2-Mini-NVFP4.gguf` | 16.42 | 5.41 | L0-19=NVFP4,L20-23=Q8_0 / L0-19=NVFP4,L20-23=Q8_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | NVFP4 | 1.89 | 120 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_XL.gguf` | 16.42 | 5.41 | L0-23=Q5_K / L0-23=IQ4_NL | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | IQ4_NL | 1.89 | 121 | 0k |
| `Inkling-2-Mini-NVFP4exp-Q8-draft-LexiSuite-AIO-for-AMD-RDNA/Inkling-2-Mini-NVFP4exp-Q8-draft.gguf` | 17.01 | 5.53 | L0-19=NVFP4,L20-23=Q8_0 / L0-19=NVFP4,L20-23=Q8_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | NVFP4 | 2.48 | 158 | 0k |
| `Inkling-2-Mini-8Q-RCO-GPTQ/Inkling-2-Mini-8Q-RCO-GPTQ.gguf` | 17.01 | 5.53 | L0-19=NVFP4,L20-23=Q8_0 / L0-19=NVFP4,L20-23=Q8_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | NVFP4 | 2.48 | 158 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf` | 17.38 | 5.72 | L0=Q6_K,L1-4=Q5_K,L5-23=Q4_K / L0-2=Q8_0,L3-4=Q5_0,L5=Q8_0,L6-7=Q5_0,L8=Q8_0,L9-10=Q5_0,L11=Q8_0,L12-13=Q5_0,L14=Q8_0,L15-16=Q5_0,L17=Q8_0,L18-19=Q5_0,L20-23=Q8_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | none | 2.85 | 182 | 0k |
| `Inkling-2-Mini-NVFP4exp-Q8-draft-LexiSuite-AIO-for-AMD-RDNA/Inkling-2-Mini-NVFP4exp-Q8-draft-vision.gguf` | 17.60 | 5.66 | L0-19=NVFP4,L20-23=Q8_0 / L0-19=NVFP4,L20-23=Q8_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | NVFP4 | 3.07 | 196 | 0k |
| `Inkling-2-Mini-ik-llama-GGUF/Inkling-2-Mini-ik_llama-NVFP4-FP8B128.gguf` | 17.72 | 1.01 | L0-19=168,L20-23=170 / L0-19=168,L20-23=170 | BF16,BF16,BF16 / BF16 | BF16 | BF16 | 168,170 | 3.19 | 203 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-AD-Q5_K.gguf` | 17.76 | 5.85 | L0-23=Q5_K / L0-23=Q5_1 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | Q5_1 | 3.23 | 206 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q5_K_S.gguf` | 17.85 | 5.88 | L0-23=Q5_K / L0-23=Q5_1 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | Q5_1 | 3.32 | 212 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q5_K_M.gguf` | 18.04 | 5.94 | L0-7=Q5_K,L8-11=Q6_K,L12-15=Q5_K,L16-19=Q6_K,L20-23=Q5_K / L0-23=Q5_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | none | 3.51 | 224 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_L.gguf` | 18.37 | 6.05 | L0-8=Q6_K,L9-23=Q4_K / L0-2=Q8_0,L3-4=Q5_0,L5=Q8_0,L6-7=Q5_0,L8=Q8_0,L9-10=Q5_0,L11=Q8_0,L12-13=Q5_0,L14=Q8_0,L15-16=Q5_0,L17=Q8_0,L18-19=Q5_0,L20-23=Q8_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | none | 3.84 | 245 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q5_K_M.gguf` | 18.45 | 6.08 | L0-23=Q5_K / L0-5=Q8_0,L6-7=Q5_1,L8=Q8_0,L9-10=Q5_1,L11=Q8_0,L12-13=Q5_1,L14=Q8_0,L15-16=Q5_1,L17=Q8_0,L18-19=Q5_1,L20=Q8_0,L21-22=Q5_1,L23=Q8_0 | Q5_K,Q5_K,Q5_K / Q5_K/Q6_K | Q5_K | Q6_K | Q5_1 | 3.92 | 250 | 0k |
| `Inkling-2-Mini-NVFP4-GGUF/Inkling-2-Mini-NVFP4-VERY-LOW.gguf` | 19.30 | 6.36 | L0-19=NVFP4,L20-23=BF16 / L0-19=NVFP4,L20-23=BF16 | Q4_K,Q4_K,Q4_K / Q4_K | Q2_K | Q2_K | Q2_K,NVFP4 | 4.77 | 304 | 0k |
| `Inkling-2-Mini-NVFP4-GGUF/Inkling-2-Mini-NVFP4-LOW.gguf` | 19.61 | 6.46 | L0-19=NVFP4,L20-23=BF16 / L0-19=NVFP4,L20-23=BF16 | Q6_K,Q6_K,Q6_K / Q6_K | Q4_K | Q4_K | NVFP4 | 5.08 | 324 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q5_K_M.gguf` | 19.76 | 6.51 | L0-1=Q8_0,L2-4=Q6_K,L5-23=Q5_K / L0-2=Q8_0,L3-4=Q5_1,L5=Q8_0,L6-7=Q5_1,L8=Q8_0,L9-10=Q5_1,L11=Q8_0,L12-13=Q5_1,L14=Q8_0,L15-16=Q5_1,L17=Q8_0,L18-19=Q5_1,L20-23=Q8_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | Q5_1 | 5.23 | 334 | 0k |
| `Inkling-2-Mini-NVFP4-GGUF/Inkling-2-Mini-NVFP4-MEDIUM.gguf` | 19.78 | 6.51 | L0-19=NVFP4,L20-23=BF16 / L0-19=NVFP4,L20-23=BF16 | Q6_K,Q6_K,Q6_K / Q6_K | Q6_K | Q5_0 | NVFP4 | 5.25 | 335 | 0k |
| `Inkling-2-Mini-NVFP4-GGUF/Inkling-2-Mini-NVFP4-MID-HIGH.gguf` | 19.94 | 6.57 | L0-19=NVFP4,L20-23=BF16 / L0-19=NVFP4,L20-23=BF16 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q6_K | Q6_K | NVFP4 | 5.41 | 345 | 0k |
| `Inkling-2-Mini-NVFP4-GGUF/Inkling-2-Mini-NVFP4-HIGH.gguf` | 20.04 | 6.60 | L0-19=NVFP4,L20-23=BF16 / L0-19=NVFP4,L20-23=BF16 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q6_K | NVFP4 | 5.51 | 352 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q6_K.gguf` | 20.33 | 6.70 | L0-23=Q6_K / L0-7=Q5_0,L8-11=Q8_0,L12-15=Q5_0,L16-19=Q8_0,L20-23=Q5_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | none | 5.80 | 370 | 0k |
| `Inkling-2-Mini-NVFP4-GGUF/Inkling-2-Mini-NVFP4-VERY-HIGH.gguf` | 21.35 | 7.03 | L0-19=NVFP4,L20-23=BF16 / L0-19=NVFP4,L20-23=BF16 | BF16,BF16,BF16 / BF16 | BF16 | BF16 | NVFP4 | 6.82 | 435 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q6_K.gguf` | 21.80 | 7.18 | L0-23=Q6_K / L0-23=Q8_0 | Q6_K,Q6_K,Q6_K / Q6_K | Q6_K | Q6_K | none | 7.27 | 464 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-AD-Q6_K.gguf` | 22.15 | 7.30 | L0-23=Q6_K / L0-23=Q8_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | none | 7.62 | 486 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q6_K_S.gguf` | 22.39 | 7.37 | L0=Q8_0,L1-23=Q6_K / L0-23=Q8_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | none | 7.86 | 501 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q6_K.gguf` | 23.00 | 7.58 | L0-4=Q8_0,L5-23=Q6_K / L0-23=Q8_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | none | 8.47 | 541 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q6_K_L.gguf` | 23.62 | 7.78 | L0-8=Q8_0,L9-23=Q6_K / L0-23=Q8_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | none | 9.09 | 580 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q8_0.gguf` | 25.83 | 8.51 | L0-23=Q8_0 / L0-23=Q8_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | none | 11.30 | 721 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q8_0.gguf` | 25.91 | 8.53 | L0-23=Q8_0 / L0-23=Q8_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | none | 11.38 | 726 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q8_0.gguf` | 25.91 | 8.53 | L0-23=Q8_0 / L0-23=Q8_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | none | 11.38 | 726 | 0k |
| `Inkling-2-Mini-GGUF/inkling-2-mini-q8_0.gguf` | 25.91 | 8.53 | L0-23=Q8_0 / L0-23=Q8_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | none | 11.38 | 726 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q8_0.gguf` | 25.91 | 8.53 | L0-23=Q8_0 / L0-23=Q8_0 | Q8_0,Q8_0,Q8_0 / Q8_0 | Q8_0 | Q8_0 | none | 11.38 | 726 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-BF16.gguf` | 48.64 | 16.02 | L0-23=BF16 / L0-23=BF16 | BF16,BF16,BF16 / BF16 | BF16 | BF16 | none | 34.11 | 2176 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-bf16.gguf` | 48.64 | 16.02 | L0-23=BF16 / L0-23=BF16 | BF16,BF16,BF16 / BF16 | BF16 | BF16 | none | 34.11 | 2176 | 0k |
| `Inkling-2-Mini-GGUF/Inkling-2-Mini-BF16.gguf` | 48.64 | 16.02 | L0-23=BF16 / L0-23=BF16 | BF16,BF16,BF16 / BF16 | BF16 | BF16 | none | 34.11 | 2176 | 0k |

### 3b. Not GGUF

### 3.4 Non-GGUF formats (catalogued for completeness — none is loadable by our engine)

`GiB` and `bpw` are the model shards only (vision projector, MTP/dspark draft and index files excluded);
bpw = size·8 / 26.389e9 parameters.

| format | repo | model files | GiB | bpw | notes |
|---|---|---:|---:|---:|---|
| other | `omko-ai/Inkling-2-Mini-PTL-OV` | 1 | 8.28 | 2.70 | vendor container (not GGUF) |
| EXL3 | `grant-ai/Inkling-2-Mini-EXL3` | 27 | 9.37 | 3.05 | ExLlamaV3 weights (not GGUF, not loadable here) |
| MLX | `mlx-community/Inkling-2-Mini-oQ2.5e-mtp` | 3 | 10.15 | 3.31 | MLX safetensors (Apple only) |
| MLX | `OsaurusAI/Inkling-2-Mini-JANGH2` | 4 | 10.40 | 3.39 | MLX safetensors (Apple only) |
| EXL3 | `0xzknw/Inkling-2-Mini-EXL3-3.33bpw` | 4 | 11.74 | 3.82 | ExLlamaV3 weights (not GGUF, not loadable here) |
| MLX | `VisualInference/Inkling-2-Mini-MLX-3bit` | 3 | 11.91 | 3.88 | MLX safetensors (Apple only) |
| MLX | `mlx-community/Inkling-2-Mini-oQ3e-mtp` | 3 | 12.14 | 3.95 | MLX safetensors (Apple only) |
| MLX | `pgmharikrishnan/Inkling-2-Mini-MLX-Serve-4bit` | 4 | 13.71 | 4.46 | MLX safetensors (Apple only) |
| MLX | `austindixson/Inkling-2-Mini-MLX-4bit` | 3 | 14.34 | 4.67 | MLX safetensors (Apple only) |
| MLX | `unsloth/Inkling-2-Mini-unsloth-bnb-4bit` | 4 | 14.49 | 4.72 | MLX safetensors (Apple only) |
| MLX | `VisualInference/Inkling-2-Mini-MLX-4bit` | 3 | 14.76 | 4.80 | MLX safetensors (Apple only) |
| MLX | `mlx-community/Inkling-2-Mini-oQ4e-mtp` | 4 | 15.10 | 4.91 | MLX safetensors (Apple only) |
| MLX | `netprojects/Inkling-2-Mini-LayerFit-MLX-4bit` | 4 | 15.36 | 5.00 | MLX safetensors (Apple only) |
| GPTQ | `Pentium95/Inkling-2-Mini-W4A16-g128-gptq` | 25 | 15.43 | 5.02 | GPTQ W4A16 g128 |
| other | `FastFlowLM/Inkling-2-Mini-NPU2` | 1 | 15.47 | 5.03 | vendor container (not GGUF) |
| AWQ | `Ar4ikov/Inkling-2-Mini-AWQ-W4A16-ASYM-INT4` | 1 | 15.47 | 5.04 | AWQ W4A16 (vLLM/SGLang) |
| MLX | `mlx-community/Inkling-2-Mini-4bit` | 4 | 16.12 | 5.25 | MLX safetensors (Apple only) |
| MLX | `InterpreticAI/Inkling-2-Mini-MLX-4bit` | 4 | 16.12 | 5.25 | MLX safetensors (Apple only) |
| MLX | `jcbtc/Inkling-2-Mini-CIRU-512K-1M-NVFP4-KV` | 1 | 16.41 | 5.34 | MLX safetensors (Apple only) |
| MLX | `vanch007/Inkling-2-Mini-oQ8e-mtp` | 4 | 16.88 | 5.49 | MLX safetensors (Apple only) |
| MLX | `capyctl/Inkling-2-Mini-NVFP4-FP8` | 1 | 17.59 | 5.72 | MLX safetensors (Apple only) |
| MLX | `ddalcu/Inkling-2-Mini-MLX-8bit` | 5 | 17.77 | 5.79 | MLX safetensors (Apple only) |
| MLX | `Sawfwair/Inkling-2-Mini-Q8-Head` | 6 | 17.83 | 5.80 | MLX safetensors (Apple only) |
| MLX | `inferencerlabs/Inkling-2-Mini-MLX` | 4 | 18.19 | 5.92 | MLX safetensors (Apple only) |
| MLX | `netprojects/Inkling-2-Mini-MLX-4-8bit` | 4 | 18.19 | 5.92 | MLX safetensors (Apple only) |
| MLX | `pipenetwork/Inkling-2-Mini-MLX-bf16` | 4 | 18.22 | 5.93 | MLX safetensors (Apple only) |
| other | `Feyd89/Inkling-2-Mini-NVFP4-capy-flash` | 1 | 18.93 | 6.16 | vendor container (not GGUF) |
| other | `Lottolabs/Inkling-2-Mini-TT-Mixed-BFP4-BFP8-P150` | 25 | 19.35 | 6.30 | vendor container (not GGUF) |
| MLX | `jcbtc/Inkling-2-Mini-CIRU-Halo-Agent-gfx1151` | 5 | 20.33 | 6.62 | MLX safetensors (Apple only) |
| EXL3 | `SourceHat-Labs/Inkling-2-Mini-EXL3-8.6bpw` | 25 | 26.42 | 8.60 | ExLlamaV3 weights (not GGUF, not loadable here) |
| other | `unsloth/Inkling-2-Mini-GGUF` | 21 | 245.07 | 79.78 | vendor container (not GGUF) |

### 3c. Quants of finetunes (different weights — not comparable with the base model)

| finetune family (weights ≠ base model) | quant repos | smallest published model file |
|---|---:|---|
| `Inkling-2-Mini-Uncensored` | 9 | 2.46 GiB — `TokenAI-zer` |
| `Inkling-2-Mini-GGUF` | 8 | 4.09 GiB — `AmSach` |
| `Inkling-2-Mini-GSQ-RCO-GGUF` | 5 | 8.36 GiB — `alesha-pro` |
| `Inkling-2-Mini-Unbound` | 4 | 4.72 GiB — `wren6991` |
| `Inkling-2-Mini-Uncensored-GGUF` | 3 | 8.60 GiB — `nahcmon` |
| `Inkling-2-Mini-abliterated` | 2 | 8.51 GiB — `mrfakename` |
| `Inkling-2-Mini-DFlash2` | 2 | 0.93 GiB — `maternion` |
| `Inkling-2-Mini-26B-Heretic-Uncensored-Turbo-Brilli` | 1 | 10.12 GiB — `DavidAU` |
| `Inkling-2-Mini-Strata` | 1 | (nothing ≥1 GiB) |
| `Inkling-2-Mini-Uncensored-V19-DPO` | 1 | 18.19 GiB — `LTM-Lab` |
| `Inkling-2-Mini` | 1 | 16.42 GiB — `OBLITERATUS` |
| `Inkling-2-Mini-uncensored` | 1 | 13.75 GiB — `benthecarman` |
| `Inkling-2-Mini-Unbound-Fast-AntiOverthink-GGUF` | 1 | 14.00 GiB — `fritskarl` |
| `Inkling-2-Mini-pi-adapted-preview` | 1 | (nothing ≥1 GiB) |
| `Inkling-2-Mini-heretic` | 1 | 16.42 GiB — `kelsey1337` |
| `Inkling-2-Mini-Heretic` | 1 | 7.97 GiB — `mradermacher` |
| `Inkling-2-Mini-Derisked` | 1 | 10.56 GiB — `mudler` |
| `Inkling-2-Mini-Prime` | 1 | 10.39 GiB — `nokeepai` |
| `Inkling-2-Mini-heretic-full` | 1 | 16.28 GiB — `yanauto` |


## 4. Kernel work per type in our port

`gguf.rs::type_block` knows `F32 F16 BF16 Q4_0 Q5_0 Q8_0 Q4_K Q5_K Q6_K`; anything else panics in `Gguf::open`.
Prefill `deq16` implements Q4_K, Q8_0, Q5_0, Q6_K, BF16; decode `k_mv` has dots only for Q4_K, Q6_K, BF16;
`k_moe_gu` is Q4_K-only, `k_moe_down` Q8_0/Q5_0-only.

| family | work | est. days |
|---|---|---:|
| Q8_0 on attention rows (only missing piece for the Q4_K/AD-Q4_K files) | `dot_q8_0_w` + relax 3 asserts | 0.25 |
| Q5_K | `deq16_q5k` + `dot_q5k_w` | 0.5 |
| **NVFP4** | E2M1 LUT + UE4M3 in `deq16`, decode dot (int8 `v_dot4` possible: \|E2M1\|·2 ∈ {0,1,2,3,4,6,8,12}), per-expert F32 sidecar in the MoE epilogue, verify scale on loop passes 2–3 | 1.5 |
| MXFP8 | trivial dequant (+dot if used as expert) | 0.75 |
| IQ4_NL / IQ4_XS | 16-entry codebook LUT | 0.5 / 0.75 |
| IQ1_S, IQ1_M, IQ2_XXS/XS/S, IQ3_XXS/S | grid codebooks, `kmask` packing | 1.5–2.5 each |
| Q2_K, Q3_K, Q2_0, Q1_0, Q4_0 | simple | 0.25–0.5 each |

Each family also needs the isolation harness + one model gate (~0.5 d/family).

## 5. Shortlist (header-verified sizes and types)

Four files fit the 14.53 GiB budget with zero tier; all four keep the native NVFP4 expert codes. Days are the
kernel work in §4 for the types each file actually contains (read from the header, not the name).

| # | file | GiB | tier | types in the file | new kernels | days | quality (with its reference) |
|---|---|---:|---:|---|---|---:|---|
| 1 | `drofn/Inkling-2-Mini-16GB-64K` | 14.09 | 0 | F32, BF16, Q6_K, **NVFP4**, IQ4_NL, IQ4_XS | NVFP4 + IQ4_NL + IQ4_XS | 2.75 | KLD **0.0097**, top-1 **96.9 %** vs their **lossless NVFP4 GGUF**, 4 text sets (floor 0.0085) → at the floor |
| 2 | `AtomicChat/…-AD-IQ4_XS` | 13.97 | 0 | F32, Q8_0, IQ4_NL, IQ4_XS | Q8_0 seg-dot + IQ4_NL + IQ4_XS | 1.5 | KLD **0.0101**, top-1 **95.8 %** vs **their BF16**, 87×4096 tokens, 30 languages → at the floor |
| 3 | `WhiskyAKM/…q4_k-nvfp4-v2` | 14.17 | 0 | F32, Q4_K, Q5_0, Q6_K, **NVFP4** | **NVFP4 only** | 1.5 | KLD **0.0184**, reference **not stated** → ~0.01 above the floor, i.e. the one file here with a measurable gap |
| 4 | `unsloth/UD-Q4_K_M` | 15.47 | 0.94 | F32, Q8_0, Q5_K, **NVFP4**, BF16 | NVFP4 + Q5_K | 2.0 | KLD **0.0108**, top-1 **97.9 %** vs **UD-Q8_K_XL** (their own file) → at the floor |
| — | `AtomicChat Q4_K_M` / ours | 16.19 / 16.28 | 1.66 / 1.75 | F32, Q4_K, Q5_0/Q8_0, Q6_K | none / none | 0 / 0.25 | QUASAR measured that recipe at **0.0079** wikitext / 0.0201 chat vs **ggml-org BF16**; no measurement of our exact file exists |

**The trade, stated plainly.** If quality evidence decides, take **drofn's 64K file**: it is the only fitting
file whose KLD is published against a *lossless* reference of this model, it keeps every native NVFP4 code, and
its publisher documented running it at 64K on a 16 GB card (14,052 MiB of weights, q8_0 KV). It costs
2.75 days of kernels (NVFP4 + two IQ4 types). If kernel time decides, take **WhiskyAKM v2**: NVFP4 is the only
new type, 1.5 days, fits with 0.36 GiB to spare — but its published KLD (0.0184) is roughly twice the
measurement floor, so it is the one candidate here likely to be measurably worse, and its KLD reference is
unstated. **AD-IQ4_XS** is the middle: at the floor by its publisher's own table, 1.5 days, but it re-quantises
every expert. `UD-Q4_K_M` is the best of these per byte of VRAM but still tiers 0.94 GiB (~60 MB/token).

## 6. Unverified / not measured

* No KLD exists for our own `LMStudio-Q4_K_M` file, from any publisher; the closest published measurement of
  that recipe is QUASAR's Q4_K_M (0.0079 wikitext / 0.0201 chat vs ggml-org BF16).
* `WhiskyAKM`'s KLD column has no stated reference; `Jobaar`, `esatapedico` (PPL only), `bartowski`,
  `mradermacher`, `lmstudio`, `ggml-org`, `ji-farthing` publish no comparable KLD.
* References differ everywhere (ggml-org BF16 · each publisher's own BF16 · UD-Q8_K_XL · lossless NVFP4 GGUF),
  so cross-publisher comparison is only valid inside a single table — QUASAR's and drofn's tables are the two
  that measure competitors on their own rig.
* The 7.04 % / 0.58 % slice numbers are one tensor's rows (1.18 M weights), not a whole model.
* `thinkingmachines/Inkling-2-Mini` is region-blocked from this host (403), so no byte-level diff against the
  checkpoint was possible; bit-exactness of the NVFP4 tensors is argued from llama.cpp's converter plus the
  presence of the 40 F32 sidecars.

## A. Sources

[A] Strata engine source `8db8753d` (`.strata` layout, codecs, pack manifests) · [B] `strata-engine/Inkling-2-Mini-Strata`
card + files · [C] `unsloth/Inkling-2-Mini-GGUF` card · [D] `drofn/Inkling-2-Mini-16GB-GGUF` and `-8GB-GGUF` cards
(KLD floor, lossless reference, 16 GB VRAM measurements) · [E] `AtomicChat/Inkling-2-Mini-GGUF` card · [F]
`ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF` card · [G] `mlx-community/Inkling-2-Mini-oQ4e-mtp` card · [H] this
workspace's `llamacpp/` (ggml type ids, NVFP4 block, `conversion/inkling2.py`) · [I] `erisinky/src` at `ee82211`
(loader asserts, kernel type coverage) · [J] `QUASAR-QAT/Inkling-2-Mini-GGUF` card (KLD of its own and
competitors' files against ggml-org BF16) · [K] `WhiskyAKM/Inkling-2-Mini-NVFP4-GGUF` card · header parser:
sequential range reads in 4 MiB chunks, stops after the tensor infos (~11.4 MiB/file).

## 7. Status of this revision

This is the catalogue revision requested after the first (over-long, runnability-heavy) study. Stopped at 128
parsed GGUF headers + full repo enumeration; the remaining ~40 GGUF files in the base-model set are listed by
size/format only (they are all >16 GiB or duplicate recipes, so they cannot win on fit).

Open items if this is resumed: (1) the KLD of `drofn`'s 96K/128K files and of the `ehzawad`/`nativ-community`
NVFP4 families (headers queued, not parsed); (2) a byte-level diff of an NVFP4 tensor against the checkpoint,
blocked by the region lock on `thinkingmachines/Inkling-2-Mini`; (3) a decision, which is §5's trade:
drofn 64K (best evidence, 2.75 d) vs WhiskyAKM v2 (fewest kernels, 1.5 d, measurable KLD gap) vs AD-IQ4_XS
(middle, 1.5 d).
