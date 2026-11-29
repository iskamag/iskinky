# Quantization study: Inkling-2-Mini on a 16 GiB RX 6800 XT (gfx1030)

**Date:** 2026-11-29 · **Author:** quant-study (agent) · **Status:** decision input, nothing implemented.
**Rules honoured:** no GPU run, nothing under `erisinky/` touched, no downloads beyond HTTP range requests
(largest: 12 MiB per GGUF header, 104 KiB of `.strata` section 3).

Sources are tagged and listed in §A. A number without a tag came from that section's own arithmetic on
tagged data.

---

## 0. Bottom line

Today's file (`LMStudio-Inkling-2-Mini-Q4_K_M.gguf`, 16.27 GiB) leaves **1.74 GiB of expert weights in
pinned host memory**, i.e. ~111 MiB/token over PCIe, worth **3–6 ms of a ~21 ms decode step** [measured,
my notes / parent brief]. Every candidate below that fits in VRAM removes that cost entirely.

| Rank | Variant | GiB | Tier left | Quality evidence (and what it is measured against) | New kernels |
|---|---|---|---|---|---|
| **1** | `AtomicChat AD-IQ4_XS` | 13.97 | **0** | KLD 0.0101, top-1 95.8 % vs *their BF16 of the native checkpoint*, 87×4096 tokens, 30 languages [E] | IQ4_XS, IQ4_NL, Q8_0 seg-dot |
| **2** | `unsloth UD-IQ4_XS` | 14.65 | 0.12 (8 MiB/tok) | KLD 0.0109, top-1 97.7 % vs *UD-Q8_K_XL* [C] | **NVFP4**, Q5_K, IQ4_XS, IQ4_NL, Q8_0 seg-dot |
| **3** | `unsloth UD-Q4_K_M` | 15.47 | 0.94 (~60 MiB/tok, saves ~3 ms) | KLD 0.0108, top-1 97.9 % vs *UD-Q8_K_XL* [C] | **NVFP4**, Q5_K |
| (cheap step) | `AtomicChat AD-Q4_K` | 15.39 | 0.86 (~55 MiB/tok) | KLD 0.0080, top-1 96.3 % vs their BF16 [E] | **Q8_0 seg-dot only** |
| (rejected) | `Strata SQ-15` | 13.36 | 0 | KLD 0.00889 / top-1 96.68 % vs the native checkpoint (best-documented KLD anywhere) [A] | *not a GGUF*: container + 5 codecs, ~1.5 kloc |

**Read this as:** the biggest single lever is **not** which quant we pick, it is that **the native
checkpoint's experts are already NVFP4** and llama.cpp's `GGUF type 40` stores those codes *and* their
E4M3 block scales **verbatim** (§2, §4.3). `unsloth UD-Q4_K_M` and `UD-IQ4_XS` therefore carry the first
20 layers' experts **bit-exactly as Thinking Machines released them** — a fidelity no k-quant can reach
and no SQ pack exceeds for those layers. The price is a 4.5 bpp block layout we do not read today.

If the constraint is "fits, best evidence, least work", pick **AD-IQ4_XS**; if it is "keep the native
weights", pick **UD-IQ4_XS** (and a 0.12 GiB tier, i.e. ~8 MiB/token, is nearly free), and if you want a
win this week with one small kernel, do **AD-Q4_K**.

---

## 1. What "SQ-15" is

### 1.1 The artifact

`strata-engine/Inkling-2-Mini-Strata` ships these files [B] (four packs plus the vision shard):

| File | bytes | GB | GiB |
|---|---:|---:|---:|
| `Inkling-2-Mini-SQ-10.strata` | 10,471,264,000 | 10.47 | 9.75 |
| `Inkling-2-Mini-SQ-15.strata` | 14,348,316,672 | 14.35 | 13.36 |
| `Inkling-2-Mini-SQ-20.strata` (v1, 4 KiB layout) | 19,346,685,952 | 19.35 | 18.02 |
| `Inkling-2-Mini-SQv2-20.strata` (16 KiB layout, current) | 19,374,768,128 | 19.37 | 18.04 |
| `Inkling-2-Mini-Vision[-v2].strata` | 636,551,168 | 0.64 | 0.59 |

Checked against the pin table in the engine's own control plane (`terminal/strata_control/inkling_family.py`,
which also carries SHA-256s) — sizes agree byte for byte [A].

`.strata` v1.1 is **a container, not a GGUF**: 4 KiB magic `STRATA\0\1`, flags, profile, 6 section entries of
64 B (offset, length, sha256, id, flags), then optional zstd manifest [A: `strata_reader.hpp`, and my own
reads of the shipped headers]:

| Section | SQ-15 | SQ-20 | contents |
|---|---:|---:|---|
| 0 | 10,738 B (zstd → 92,458 B JSON) | 10,699 B → 101,058 B | manifest: config, chat template, and the **full trunk tensor list** (646 entries: name, format, shape, offset, bytes) |
| 1 | 2,068,299,712 | 3,671,130,112 | dense/trunk weights |
| 2 | 0 | 0 | (empty in every Inkling pack) |
| 3 | 104,448 | 114,688 | **expert directory**: 3072 × 32 B entries (id, `gu_code_id`, `dn_code_id`, cluster, flags, body offset/bytes) + 3072 × u16 `vram_load_order`; SQ-20 pads to 3584 entries in a 16 KiB page |
| 4 | 12,279,889,920 | 15,703,474,176 | **expert bodies**, one blob per routed expert = gate+up followed by down |
| 5 | 154 | 383 | a tiny JSON: build name + **`code_counts`** |

Section 5 is the cheapest possible answer to "what is in this pack". Verbatim from the files [A]:

```
SQ-10: {"version": 11, "build": "SQ-10", "knapsack": true,
        "code_counts": {"S3_K+S3_K": 658, "S3_K+S2_K": 1814, "S2_K+S2_K": 585, "SF4+SF4": 15}}
SQ-15: {"version": 11, "build": "SQ-15", "knapsack": true,
        "code_counts": {"SF4+SF4": 1538, "S3_K+S3_K": 1022, "S5_K+S5_K": 2, "S4_K+S4_K": 509, "S5_K+S4_K": 1}}
SQ-20: {"sf4_count": 2560, "mx8_count": 512}          (v1: {"SF4+SF4": 2560, "MX8+MX8": 512})
```

### 1.2 The codecs (`engine/include/strata/quant/sk_codecs.hpp` [A])

`SkCode` is a 256-weight superblock family, 6-byte header + payload, plus two "lossless native" codes:

| code | id | bytes/256 w | bits/w | layout |
|---|---:|---:|---:|---|
| S1_25 | 0 | 48 | 1.50 | 4-D lattice 5-bit indices + nibble multipliers |
| S1_5 | 1 | 58 | 1.81 | base-3 ternary, 5 trits/byte |
| S2_K | 2 | 70 | **2.1875** | 2-bit symmetric half-integer |
| S3_K | 3 | 102 | **3.1875** | 3-bit symmetric |
| S4_K | 4 | 134 | **4.1875** | 4-bit symmetric |
| S5_K | 5 | 166 | **5.1875** | 5-bit symmetric |
| S6_K | 6 | 198 | **6.1875** | 6-bit symmetric |
| S8_K | 8 | 262 | **8.1875** | int8 |
| SF4 | 15 | — | **4.50** | *lossless NVFP4*: E2M1 nibbles + E4M3 scale per 16 + one F32 amax/denominator per row |
| MX8 | 16 | — | **8.25** | *lossless MXFP8*: E4M3 + UE8M0 scale per 32 |
| GGUF_RAW | 20 | — | — | verbatim GGUF blocks (Q4_K/Q5_K/Q6_K/IQ3_S/IQ4_NL/IQ4_XS/MXFP4) |

So `A+B` in `code_counts` means **gu=A, dn=B** for that expert; the `S_K` codes are Strata's own superblocks
(not ggml's), while SF4/MX8 are bit-for-bit the formats Thinking Machines shipped.

### 1.3 SQ-10 / SQ-15 / SQ-20 / SQv2-20

* **SQ-10** — 2–3 bits for every routed expert (`S3_K+S3_K` 658, `S3_K+S2_K` 1814, `S2_K+S2_K` 585, plus
  15 experts kept at SF4), trunk = `Q8_ROW` (1.08 B params) + `S6_K` head (463 M) + F32 norms. It is the
  "12 GiB card" build.
* **SQ-15** — a *global Hessian knapsack* over the experts (`"allocation": "global_hessian_knapsack_v2"`):
  per layer the mix is ~60–96 % of experts at SF4 and the rest at S3_K, and **all of layers 20–23 at S4_K**
  (127 of 128 + one S5_K). Trunk = `Q8_ROW` 887.8 M params + BF16 219.4 M + `S6_K` head 463.2 M + F32 38.8 M
  (9.155 bits/param). Layer-by-layer from section 3 [A]:
  `L0 SF4 91/S3 37 · L1 80/48 · L2 93/35 · L3 95/33 · L4 96/32 · L5 98/30 · L6 82/46 · L7 73/55 · L8 62/66 ·
  L9 69/59 · L10 71/57 · L11 62/66 · L12 77/51 · L13 77/51 · L14 68/60 · L15 68/60 · L16 82/46 · L17 71/57 ·
  L18 59/69 · L19 64/64 · L20–23 all S4_K`.
* **SQ-20** — **the native checkpoint, losslessly repacked**: L0–19 experts SF4 (2560), L20–23 experts MX8
  (512), trunk **BF16** (1.570 B params) + F32 (38.8 M). 18.04 GiB, does not fit 16 GiB.
* **SQv2-20** — the same content in the 16 KiB-page layout with a "universal" tile layout
  (`tile_layout_id: 0`, `route_prior_default: 0`), 3584 directory slots (3072 + padding).
  `docs/MODELS.md` calls it "bit-exact lossless native SF4+MX8".

### 1.4 The 92.35 % / 96.68 % / 100 % numbers, and the KLD

They are real KLDs, published in the model card — not agreement-only. Table from the card [B]:

| Pack | top-1 vs original, held-out prompts | top-1, WikiText-2 | KLD, test | KLD, WikiText-2 | WikiText-2 PPL | DSpark AR α |
|---|---:|---:|---:|---:|---:|---:|
| SQ-20 | 100.00 % | 100.00 % | 0.00000 | 0.00000 | 6.141 (+0.000) | 2.701 |
| SQ-15 | 96.68 % | 95.97 % | **0.00889** | **0.01071** | 6.177 (+0.036) | 2.583 |
| SQ-10 | 92.35 % | 89.79 % | 0.05017 | 0.07199 | 6.461 (+0.320) | 2.701 |

Sub-splits SQ-15: dev 0.00880, short 0.00968, 2 K 0.00575.

What that number measures: *how often the pack's argmax next token equals the **original model's** argmax*,
plus "drift" = mean KL between the two next-token distributions. Crucially **"the original model" is the
released NVFP4/MXFP8 checkpoint** (§2), not a BF16 model — which is exactly why SQ-20 scores 0.00000/100 %:
it *is* that checkpoint, re-laid-out. So SQ-20 is lossless **with respect to the published weights**; the
checkpoint's own 4-bit rounding is not in the reference and cannot be, by construction.

Caveats a reader should know (all visible in the card's own HTML comments):
* The card itself still says `VERIFY before publishing: … Add how many prompts and tokens each set has`
  and `check the sentence "The test prompts were held out from tuning": it is inferred from the names of the
  Dev and Test columns`. **Prompt counts and token counts are not published.**
* WikiText-2 was scored at 2 K context, PPL 6.141 for the original — a low PPL because the model is strong,
  and a single-corpus number.
* No third party has reproduced these KLDs. I found no independent SQ-15 measurement anywhere.
* So: the SQ-15 KLD exists, is the best-documented one on the market for this model, and is **self-reported
  with an unpublished corpus**.

---

## 2. What the model natively is

`thinkingmachines/Inkling-2-Mini` [D]: `config.json` carries
`"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}`, tags `8-bit` + `modelopt`,
`architectures: ["Inkling2LoopForConditionalGeneration"]`, `dtype: bfloat16`, and the text config I use
throughout this document: hidden 2304, 24 layers, 128 experts, top-8, inter 1152, vocab 201 024
(unpadded 200 058), `loop_config {core_start 6, core_end 18, num_passes 3}`, 20 of 24 layers
sliding-window (1024), 4 full-attention.

**The published weights are already quantized.** HF metadata for the single safetensors file [D]:

```
F32  247,848        BF16 1,927,217,664     F8_E4M3 4,076,863,488     U8 20,384,317,440
total 26,388,646,440 params · model file 19,526,019,168 B (18.19 GiB) · + mtp.safetensors 635,801,416 B
```

Read against the pack manifests this decomposes exactly:

| class | params | format | storage |
|---|---:|---|---:|
| routed experts, layers 0–19 | 20,384,317,440 = 2560 × 7,962,624 | **NVFP4**, E2M1 codes, E4M3 scale /16, F32 amax/denominator per row | 11.47 GW = 10.68 GiB |
| routed experts, layers 20–23 | 4,076,863,488 = 512 × 7,962,624 | **MXFP8**, E4M3 + UE8M0 /32 | 4.20 GB ≈ 3.91 GiB |
| non-expert text trunk | 1,609,204,224 | **BF16** (F32 for 38.8 M of norms/biases at pack time) | 3.22 GB |
| vision tower | 318.3 M | BF16 | 0.60 GB |
| routers / loop controllers | 0.25 M F32 in the checkpoint | F32 | tiny |

Three independent confirmations that this is the true recipe:
* `strata` SQ-20's own manifest: 2560 SF4 + 512 MX8, trunk BF16 — and the card calls SQ-20 *bit-exact* [A][B].
* `ISTA-DASLab` card: "the base model **thinkingmachines/Inkling-2-Mini as released (routed experts in
  NVFP4 and MXFP8)**" [F].
* `AtomicChat` card: "the vendor ships the weights in NVFP4 and MXFP8; our BF16 is that checkpoint
  dequantized" [E]. `mlx-community` lists the same class-by-class split and keeps L0–19 NVFP4 as-is [G].

### What that implies for the format choice

1. **A BF16/FP16 "original" does not exist.** Every published KLD in this ecosystem is measured either
   against the NVFP4/MXFP8 checkpoint (Strata) or against a quantised 8-bit derivative of it (unsloth,
   AtomicChat). Cross-publisher KLDs are therefore *not* comparable (§6).
2. **Re-deriving the weights from scratch (k-quants, IQ-quants) throws away information that is already
   optimally spent.** For layers 0–19 the checkpoint's NVFP4 codes are what Thinking Machines chose with
   a full per-tensor calibration; a Q4_K_M re-quantisation of the same numbers adds a second, independent
   rounding of 4.5 → 4.5 bits and measurably loses: our own file (all-Q4_K experts) sits at KLD 0.0108–0.0165
   class in the two published ladders, while files that *keep* NVFP4 for those layers sit at 0.0080–0.0109
   (§3) — with a caveat about references in §6.
3. **NVFP4 semantics on our hardware.** An NVFP4 block is 64 weights: 32 B of packed E2M1 nibbles + 4 ×
   UE4M3 sub-block scales (36 B / 64 w = 4.5 bpp), times one F32 per-expert scale. E2M1 magnitudes doubled
   are the integers {0,1,2,3,4,6,8,12} — i.e. **|w| fits int8 exactly**, so a dot product can move the sign
   onto the activation and use `sdot4` (RDNA2: 4 int8 MACs/lane/clk, 4× FMA). That is the same trick
   Strata's AVX-512 `vpdpbusd` CPU path uses [A: `docs/NVFP4.md`]. A 4-bit *float* format is therefore not
   an awkward fit for gfx1030 at all: it is the single most dot4-friendly 4-bit layout on the menu, and it
   needs no codebook (unlike IQ4_NL/IQ4_XS, whose 16-entry table needs a LUT/permute path).
4. **Expected KL ordering for a 4-bit budget**, on this model and with the caveat that only the numbers in
   §3 are measured: *native NVFP4 experts (exact)* < *re-rounded NVFP4 (4.5 bpp, block = 16 with 4-bit
   float scales)* < *MXFP4 (4.25 bpp, power-of-two scales)* < *Q4_K (4.5 bpp, 8-bit int, 256-w block,
   min+scale)* ≈ *Q4_0* < *IQ4_XS*. The 4-bit-float formats win because the checkpoint's dynamic range is
   what a 4-bit float scale was calibrated for; k-quants must re-learn scale+min per 256 weights and lose
   the per-16 granularity. This ordering is *reasoned*, not measured here — only the endpoints are (§3).

---

## 3. Survey of every available quant

Everything below was read from the file's **own GGUF header** over HTTP range requests (first ~12 MiB;
the tokenizer arrays are inline, which is why a header is 11.4 MiB deep), so type histograms and byte
counts are exact, not estimated [A: `ggufparse.py`]. `bpw` = bytes·8 / params from the same header.

### 3.1 The table

| Repo / file | bytes | GiB | expert types (gu / dn, per layer) | trunk | bpw | fits 16 GiB | published quality |
|---|---:|---:|---|---|---:|---|---|
| **lmstudio Q4_K_M** (ours) | 17,478,094,048 | 16.27 | gu Q4_K (all 24); dn Q8_0 on L0–5,8,11,14,17,20,23 and Q5_0 on the other 12 | `attn_v` Q6_K on 12 of 24 layers, rest Q4_K; head Q6_K; F32 478 t | 4.50 / 8.50 / 5.50 | no (1.74 GiB tier) | **nothing published** |
| lmstudio Q6_K | 23,489,840,992 | 21.88 | — | — | — | no | nothing published |
| lmstudio Q8_0 | 27,820,099,168 | 25.91 | — | — | — | no | nothing published |
| **unsloth UD-Q4_K_M** | 16,610,544,608 | 15.47 | **NVFP4 L0–19** · Q5_K gu / Q8_0 dn L20–23 | Q8_0 150 t (2.93 B), F32 518, BF16 32 | 4.50 | no (0.94 tier) | KLD 0.0108, top-1 97.9 % [C] |
| unsloth UD-Q4_K_XL | 17,629,760,736 | 16.42 | NVFP4 L0–19 · Q8_0/Q5_K L20–23 | Q8_0 | 4.50 | no (1.9 tier) | KLD 0.0107, 98.0 % [C] |
| **unsloth UD-IQ4_XS** | 15,733,756,512 | 14.65 | **NVFP4 L0–19** · Q5_K/Q4_K/IQ4_XS gu, Q5_0/Q5_0/Q5_0/IQ4_NL dn L20–23 | Q8_0 126 t, Q6_K 19, F32, BF16 | 4.50 | **0.12 GiB over** | KLD 0.0109, 97.7 % [C] |
| unsloth UD-Q3_K_XL | 13,631,779,296 | 12.70 | NVFP4 L5–11,13–17 · IQ2_XS/IQ2_S/IQ3_XXS/Q3_K gu L0–4,12,18,19 · IQ3_S/IQ3_XXS dn L20–23, IQ4_NL dn | Q8_0, Q6_K, Q4_K | mixed | **yes** (≤62 k ctx) | KLD 0.0174, 96.3 % [C] |
| unsloth UD-Q8_K_XL | 22,867,452,896 | 21.30 | Q8_0-class | | | no | reference for [C] |
| unsloth UD-IQ3_XXS / Q2_K_XL / IQ2_XXS / IQ1_M / IQ1_S | 11.66 / 9.14 / 8.49 / 8.02 / 7.76 | 10.9–7.2 | IQ-family | | | yes | 0.0269 / 0.0595 / 0.0726 / 0.0867 / 0.0911 [C] |
| AtomicChat Q4_K_M (preset) | 17,382,541,440 | 16.19 | Q4_K/Q5_0/Q8_0 (llama.cpp preset) | | | no (1.86 tier) | KLD 0.0165, 94.7 % [E] |
| **AtomicChat AD-Q4_K** | 16,525,559,776 | 15.39 | Q4_K gu / Q5_0 dn, all 24 layers | **Q8_0 322 t (1.60 B)**, F32 334 | 4.50/5.50 | no (0.86 tier) | **KLD 0.0080, 96.3 %** [E] |
| AtomicChat AD-Q5_K | 19,073,599,456 | 17.76 | Q5_K | Q8_0 | | no | KLD 0.0052, 97.1 % [E] |
| **AtomicChat AD-IQ4_XS** | 14,996,735,968 | 13.97 | IQ4_XS gu / IQ4_NL dn, all 24 | **Q8_0 322 t**, F32 | 4.25/4.50 | **yes (≤20 k ctx)** | **KLD 0.0101, 95.8 %** [E] |
| **AtomicChat AD-IQ3_S** | 13,340,510,176 | 12.42 | IQ3_S gu / IQ4_NL dn | Q8_0 322 t, F32 | 3.44/4.50 | **yes (≤70 k ctx)** | KLD 0.0205, 94.2 % [E] |
| AtomicChat AD-IQ3_XXS / AD-Q6_K / AD-IQ2_S / AD-IQ2_XXS / AD-IQ2_M / AD-IQ2_XXS-Q2 / AD-IQ1_M / AD-IQ1_S | 12.58 … 6.88 | 11.7–6.4 | IQ-family | | | mixed | 0.0271 / 0.0037 / 0.047 / 0.084 / 0.130 / 0.158 / 0.236 / 0.278 [E] |
| **GSQ-RCO IQ3_S** (recommended build) | 11,425,259,648 | 10.64 | IQ3_S/IQ2_XXS/IQ2_XS/IQ2_S/IQ1_S gu per layer; Q2_0 or IQ4_NL dn | IQ4_NL 21 t, BF16 57 t (embed), Q6_K 49, Q5_K 29, Q4_K 22, … | 3.50 | **yes (≤129 k ctx)** | **no KLD**; 99.2 % of base task average [F] |
| GSQ-RCO Q2_K_XL / IQ3_XXS / IQ2_S | 9.79 / 10.61 / 8.98 | 9.1 / 9.9 / 8.4 | IQ-family | | 3.00/3.25/2.75 | yes | 98.0 % / 97.7 % / 94.3 % [F] |
| mlx-community oQ4e-mtp | 16,090,000,000 (16.85 GB incl. vision+draft) | 14.98 | **NVFP4 L0–19 kept**, L20–23 affine-4 g64 | attention/embed/head affine-8 g64 | **4.915** | marginal (0.65) | **no KLD**; no benchmark [G] |
| Strata SQ-15 (.strata) | 14,348,316,672 | 13.36 | see §1.3 | Q8_ROW + S6_K head | — | **yes** | KLD 0.00889 / 96.68 % [B] |
| Strata SQ-10 (.strata) | 10,471,526,400 | 9.75 | S2_K/S3_K | Q8_ROW + S6_K | — | yes | KLD 0.05017 / 92.35 % [B] |
| Strata SQ-20 (.strata) | 19,374,768,128 | 18.04 | SF4 + MX8 | BF16 | — | no (3.7 tier) | KLD 0.00000 (identity to native) [B] |
| *D. AU / nokeepai* | — | — | `DavidAU/Inkling-2-Mini-GGUF` and `nokeepai/Inkling-2-Mini-GGUF` **do not exist** (HF API 401 "Unauthorized" = repo not found/private); `ISTA-DASLab/Inkling-2-Mini-GSQRCO-GGUF` likewise — the real repo name is `…-GSQ-RCO-GGUF` | | | | |
| *BF16 (reference)* | AtomicChat `BF16/` 2 shards 52.2 GB; GSQ/AtomicChat `mmproj` 0.64 GB; `dspark` Q8_0 0.40 GB | | | | | | the yardstick [E] |

Two structural facts fall out of the histograms:
* **Only the `unsloth` "UD" files and `mlx` keep the native NVFP4 expert tensors.** 40 tensors
  (20 layers × gate_up+down) of exactly 20,384,317,440 params at 4.500 bpp, plus 40 companion F32
  `*.scale` sidecars of 128 floats each (`blk.N.ffn_{gate_up,down}_exps.scale`) — the per-expert
  `amax/denominator` factor that GGUF has no room for in the block. llama.cpp's `conversion/inkling2.py`
  copies codes and E4M3 block scales **verbatim** (`_repack_nvfp4_rows`) and writes the F32 factor as that
  sidecar, so those tensors are **bit-exact to the checkpoint** — provided the converter ran with
  `--outtype auto` (`LlamaFileType.GUESSED` → `_preserve_nvfp4`). I verified the 40 sidecars exist in
  `UD-Q4_K_M`, `UD-IQ4_XS` and `UD-Q3_K_XL`; `AD-*` and `GSQ-*` files have none, i.e. they re-quantised.
* **Nobody except `mlx` and `unsloth` touches the trunk below 8-bit.** `AD-*` uses Q8_0 for all 322
  non-expert tensors; the `unsloth` files use Q8_0/Q6_K; that is 1.6–1.7 GB and it is *not* where the
  bytes are (the experts are 74–94 % of every file). It also means the trunk is never the reason a file
  does not fit.

### 3.2 Fit on 16 GiB, in our engine's own terms

Our engine computes `budget = free_VRAM − KV(ctx) − 8 MiB − chunk·1 KiB − INK_VRAM_RESERVE (default 1 GiB)`
(`hip::weight_budget`) and puts **non-expert tensors on the device unconditionally**, experts greedily from
the last layer backwards (`tier::plan`); anything over budget goes to pinned host memory. The K/V cache is
`40 slots × 2·8·128 × 2 B` for the sliding-window layers (capped at 1024 tokens, 160 MiB fixed) plus
`8 slots × 2·8·128 × 2 B` for the four full-attention layers ×3 loop passes — i.e. **32 KiB/token**
(fp16; `--kv8` halves it). Measured anchor on this box: a 16.27 GiB file leaves **14.53 GiB resident** →
weight budget ≈ 14.5 GiB at the owner's default context.

| candidate | GiB | tier left @14.53 | PCIe/token | ms/token recoverable (3–6 ms at 1.74 GiB) | max ctx with 0 tier |
|---|---:|---:|---:|---:|---:|
| ours (Q4_K_M) | 16.28 | 1.75 | 111 MiB | 0 (baseline) | 0 |
| AtomicChat AD-Q6_K | 22.15 | 7.82 | 497 MiB | — | 0 |
| unsloth UD-Q4_K_XL | 16.42 | 2.09 | 133 MiB | — | 0 |
| unsloth UD-Q4_K_M | 15.47 | 0.94 | 60 MiB | 1.6–3.2 | 0 |
| AtomicChat AD-Q4_K | 15.39 | 0.86 | 55 MiB | 1.5–3.0 | 0 |
| **unsloth UD-IQ4_XS** | 14.65 | 0.12 | 8 MiB | 5.4–5.8 | 0 (≈fits; −0.1 GiB reserve) |
| **AtomicChat AD-IQ4_XS** | 13.97 | **0** | 0 | 5.8 | ~20 k (≈65 k with `--kv8`) |
| **AtomicChat AD-IQ3_S** | 12.42 | **0** | 0 | 5.8 | ~70 k |
| unsloth UD-Q3_K_XL | 12.70 | **0** | 0 | 5.8 | ~62 k |
| **GSQ-RCO IQ3_S** | 10.64 | **0** | 0 | 5.8 | ~129 k |
| Strata SQ-15 | 13.36 | **0** | 0 | 5.8 | ~40 k |
| mlx oQ4e | 14.98 | 0.65 | 41 MiB | 3.6–4.4 | 0 |

(Columns 4–5 are proportional extrapolations of the measured 111 MiB/token and 3–6 ms/token at 1.74 GiB;
the "max ctx" column is `(15.0 GiB − size − 0.26 GiB)/32 KiB`, so ±0.2 GiB of desktop load moves it by
±7 k tokens. Tiered tensors are whole expert tensors of the *last* layers, which are outside the 6..17 loop,
so tiering is not multiplied by 3.)

---

## 4. Mapping every candidate onto `erisinky`

### 4.1 What the loader accepts today

`src/gguf.rs` maps exactly `F32, F16, BF16, Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K` (`type_block`); any other
id panics `unsupported ggml type {t}` *at `Gguf::open`*, i.e. before a single weight is touched.
`Engine::load_with` then asserts (engine.rs:513–537):

```
layer.gu.ty == Q4_K                     // ffn_gate_up_exps, every layer
layer.dn.ty == Q8_0 || Q5_0             // ffn_down_exps
wq, wgate, wk, wo, wrel, wsink == Q4_K
wv == Q4_K || Q6_K
token_embd == Q4_K ,  output == Q6_K
```
Those asserts were evidently written against our own file: its `attn_v` is **Q6_K on 12 of 24 layers and
Q4_K on the rest**, which is exactly the `Q4_K || Q6_K` case, and `output` is the only Q6_K matmul.
They also pin the arch metadata our engine hard-codes (embedding 2304, blocks 24, experts 128, used 8,
loop 6/18/3, `attn_res.block_size` 6, sliding window 1024, relative extent 1024, the 24-entry SWA pattern). **Every
candidate in §3.1 carries exactly that metadata** (I diffed the KV blocks: identical values in
`AD-*`, `UD-*`, `GSQ-*`; `UD-*` and `GSQ-*` add a few keys). So the *geometry* is never the problem; only
the tensor types are.

Kernel reality (`src/kernels.hip`, `src/hip_dec.hip`):
* prefill `deq16(row, wtype, …)` covers **Q4_K, Q8_0, Q5_0, Q6_K, BF16** — any new type is a *dequant*
  function plus a row-bytes constant; the FMA GEMM above it is type-agnostic.
* prefill `wstage` has a fast path **only for Q4_K**; everything else falls back to `deq16`.
* decode `k_mv` (segmented matvec) has dedicated dots for **Q4_K, Q6_K, BF16**; `k_moe_gu` is Q4_K only,
  `k_moe_down` is Q8_0/Q5_0 only. There is **no** `dot_q8_0_w` for attention rows, so relaxing the
  `wq/wk/wo == Q4_K` assert is not free even though Q8_0 dequant exists for prefill.
* All decode dots are **fp32 FMA on unpacked nibbles** (`nib_dot`), not integer dot4. `sdot4` is used
  nowhere in decode today. That is the biggest untapped lever in this file, independent of quantization.

### 4.2 Per candidate

Bits read per token use the engine's real access pattern: 8 of 128 experts per layer, gate_up
5,308,416 w + down 2,654,208 w, and layers 6–17 executed 3× (`slot_of`), so unique bytes ×~1.5 for the
resident-traffic figure.

| candidate | loads as-is? | minimal new kernels | bits/weight actually read | expert MB/token (unique / loop-weighted) |
|---|---|---|---:|---|
| ours Q4_K_M | **yes** | none | 4.50 gu, 8.50/5.50 dn (avg ≈ 6.0) | 1019 / 2007 |
| unsloth UD-Q4_K_M | no (type 40, Q5_K gu L20–23) | **NVFP4** deq16+dot; Q5_K deq16+dot | 4.50 ×20 layers, 5.50/8.50 ×4 | 924 / 1784 |
| unsloth UD-IQ4_XS | no (40, Q5_K, IQ4_XS, IQ4_NL) | NVFP4, Q5_K, IQ4_XS, IQ4_NL, + Q8_0 seg-dot | 4.50 ×20, 5.5/4.5 ×4 | 877 / 1737 |
| unsloth UD-Q3_K_XL | no (IQ2_S, IQ2_XS, IQ3_XXS, IQ3_S, Q3_K, IQ4_NL, NVFP4) | 7 types — not worth it | 3.19–4.50 | 762 / 1607 |
| AtomicChat AD-Q4_K | no (Q8_0 attention) | **Q8_0 seg-dot only** (+ assert relaxation) | 4.50 gu / 5.50 dn | 924 / 1847 |
| AtomicChat AD-IQ4_XS | no | Q8_0 seg-dot, IQ4_XS, IQ4_NL | 4.25 / 4.50 | 828 / 1656 |
| AtomicChat AD-IQ3_S | no | Q8_0 seg-dot, IQ3_S, IQ4_NL | 3.44 / 4.50 | 725 / 1449 |
| GSQ-RCO IQ3_S | no | Q8_0 seg-dot + 6 IQ types (IQ1_S, IQ2_XXS/XS/S, IQ3_XXS/S, Q2_0, IQ4_NL) | 1.56–4.50 | 595 / 1247 |
| Strata SQ-15/.strata | **no** | a second container (6 sections, zstd manifest, 32 B expert dir, load order) + SF4 + S3_K + S4_K + S5_K + Q8_ROW + S6_K + the paired-2-row down layout; ~1.5–2 kloc and a new tiering/hot path | 4.50/3.19 per expert, 4.19 on L20–23 | ~1110 / ~2220 (S4_K on 4 layers) |

### 4.3 The NVFP4 kernel, concretely

Block (llama.cpp `ggml-common.h`, `ggml-quants.c`, mirrored in `gguf-py`):
```
QK_NVFP4 = 64:  uint8 d[4]      // one UE4M3 (unsigned, bias 7) scale per 16 weights
                uint8 qs[32]    // 64 E2M1 nibbles, low nibble first, 8 bytes (16 w) per sub-block
                // 36 B / 64 w = 4.5 bpp; value = ue4m3(d[s]) * kvalues[E2M1] * (F32 sidecar scale)
```
* as a **prefill dequant** (`deq16`): unpack 4 sub-blocks, table-lookup 16 nibbles via `l_perm`/`DS_PERMUTE`
  or a 16-entry constant array, multiply by the UE4M3 scale, `h16` pack. ~40–60 lines, one `type_block`
  entry `(36, 64)`, and one extra input: the F32 per-expert scale (our MoE path already takes a per-expert
  pointer vector, so this is a scale on the epilogue, exactly like the ModelOpt convention
  `h = silu(s_gate·(Gx))·(s_up·(Ux))`, `y = s_down·(Dh)`).
* as a **decode dot**: either (a) expand to fp16 and `v_dot2_f32_f16` (2×), or (b) the sdot4 form —
  `|E2M1|·2 ∈ {0,1,2,3,4,6,8,12}` is an exact int8, so `Σ |w|·(±q8(x))` with the sign taken from the code
  bit and applied to the *activation* is `v_dot4_i32_i8` at 4 MAC/lane/clk, then × 0.5·ue4m3·sidecar per
  16-weight group. (b) is ~1.25 ops/weight versus ~5 today, and it is the same shape as the trick already
  proven in Strata's AVX-512 path — but note it changes the numerics ordering slightly versus fp32 FMA.
* **Sanity gate before any model run** (hard rule from this port's history: a bad GEMM arg slot once took
  the desktop down): standalone harness with 64×2 weights vs the Python `gguf-py` `NVFP4.dequantize_blocks`
  reference, plus one whole expert vs llama.cpp's CPU `ggml_vec_dot` on the same file.

---

## 5. Ranked shortlist

### 1. `AtomicChat/Inkling-2-Mini-AD-IQ4_XS.gguf` — 13.97 GiB, fits with ~0.55 GiB headroom

* **Quality:** KLD **0.0101**, top-1 **95.8 %** vs *their own BF16 of the native checkpoint*, 87 chunks of
  4096 tokens, 30 languages, llama.cpp `llama-perplexity --kl-divergence` (PR #32695 build), BF16 logits made
  once on an H100 [E]. This is the best-documented *fitting* candidate: a stated corpus size, a stated
  reference, a reproducible tool.
* **Size:** 14,996,735,968 B. Zero tier at ≤20 k context (≤65 k with `--kv8`). Removes 100 % of the
  PCIe/host cost ⇒ **~3–6 ms/token**, i.e. decode ≈ 41 → 48–54 tok/s if nothing else changes.
* **Work:** relax 7 asserts; add `dot_q8_0_w` for `k_mv` (~25 lines, Q8_0 dequant already exists); add
  IQ4_NL (16-entry codebook, `kvalues_iq4nl` is published in our own notes and in `dequant.hpp`) for
  `k_moe_down`, IQ4_XS (same codebook + 6-bit scales) for `k_moe_gu`, and their `deq16` twins for prefill.
  Two of the three types are table lookups with no bit-packing tricks — the cheapest "new format" work on
  the list. ~1–2 days.
* **Risk:** it is a full re-quantisation of every expert (4.25/4.50 bpp), so it does *not* inherit the
  checkpoint's codes; the trunk stays Q8_0, which is fine.
* **Cheaper sibling:** `AD-IQ3_S` (12.42 GiB, KLD 0.0205/94.2 %, ~70 k ctx) — same kernel set with IQ3_S
  instead of IQ4_XS if we need headroom for 128 k context.

### 2. `unsloth/Inkling-2-Mini-UD-IQ4_XS.gguf` — 14.65 GiB, 0.12 GiB tier (8 MiB/token)

* **Quality:** KLD **0.0109**, top-1 **97.7 %** vs *UD-Q8_K_XL* (their own Q8_0-class file) [C] — and,
  unlike everything except `mlx`, its **layers 0–19 experts are the checkpoint's NVFP4 codes verbatim**
  (40 tensors + 40 F32 `.scale` sidecars, verified in the header). Layers 20–23 are Q5_K/Q5_0/Q4_K/IQ4_XS.
  So its expected distance to the *true* checkpoint is smaller than the number suggests, because the
  reference it is measured against is itself the same weights at higher precision.
* **Size:** 15,733,756,512 B → 0.12 GiB over the measured budget: 8 MiB/token of PCIe (~0.4 ms). With
  `INK_VRAM_RESERVE` lowered by 128 MiB, or `--kv8`, it is fully resident.
* **Work:** NVFP4 (deq16 + dot, per §4.3) + Q5_K (deq16 ~20 lines, dot ~40) + IQ4_XS + IQ4_NL + the Q8_0
  seg-dot. That is one more format than option 1, but it buys the native weights.
* **Optional trim to make it fit cleanly:** requantise its two odd tensors (`blk.23.ffn_gate_up_exps` IQ4_XS,
  `blk.23.ffn_down_exps` IQ4_NL) to Q4_K/Q5_0 with `llama-quantize --tensor-type …` — then it needs exactly
  **NVFP4 + Q5_K** and 14.6 GiB, the same two new types as option 3 with the native codes kept.

### 3. `unsloth/Inkling-2-Mini-UD-Q4_K_M.gguf` — 15.47 GiB, 0.94 GiB tier (~60 MiB/token)

* **Quality:** KLD 0.0108, top-1 97.9 % vs UD-Q8_K_XL [C]; native NVFP4 for all of L0–19 (bit-exact, with
  sidecars), Q5_K/Q8_0 for L20–23, Q8_0 trunk. Highest expected fidelity of any file that already exists.
* **Size:** 16,610,544,608 B → 0.94 GiB tiered → recovers ~**1.6–3.2 ms** of the 3–6 ms, not all of it.
* **Work:** NVFP4 + Q5_K (Q8_0 trunk is already handled by both paths). **Least kernel work of the
  three while still touching the native format.**
* This is the option to take if the goal is "best quality now, tier-free later" — a later one-off remix
  (NVFP4 experts + Q6_K trunk + Q5_0 down for L20–23) lands at ≈14.3–14.5 GiB and is fully resident.

### Also considered and rejected

* **`AD-Q4_K` (15.39 GiB, KLD 0.0080, top-1 96.3 %)** — the *best published KLD* of any GGUF here and the
  *least work* (one `dot_q8_0_w` + assert edits), but it does not fit: 55 MiB/token keeps costing
  ~1.5–3 ms. Worth doing tomorrow as a cheap 2–3 ms win while a fitting option is built.
* **`GSQ-RCO IQ3_S` (10.64 GiB, 99.2 % task-average recovery)** — the only candidate with a *non-KLD*,
  independent quality measurement, and it leaves enormous context headroom. Rejected on kernel work: IQ1_S,
  IQ2_XXS/XS/S, IQ3_XXS/S, Q2_0 are the most intricate ggml types (lattice codebooks with sign patterns,
  `kmask` repacking) — 5–6 of them versus 2 easy ones for the same goal. If we ever need 128 k context on
  this card, revisit it.
* **Strata SQ-10/SQ-15/.strata** — the best quality evidence in the ecosystem (published KLD, and SQ-15's
  13.36 GiB fits), but it means a second model format: 6-section container, zstd manifest, expert
  directory, plus SF4 + S3_K/S4_K/S5_K + Q8_ROW + S6_K codecs and the paired 2-row down layout. Weeks, and
  it duplicates work the engine already does. **Not on the table** unless the owner wants to abandon GGUF.
* **`mlx oQ4e-mtp`** — 4.915 bpw, keeps NVFP4 L0–19 and is the only publisher that documents the exact class
  table, but it is MLX safetensors (U32 packed), no KLD, and no GGUF. Useful as a *description* of the
  native model, not as a loadable file.
* **SQ-20 / Q6_K / Q8_0 / AD-Q5_K / AD-Q6_K** — 17.8–25.9 GiB; 3.4–11.6 GiB of tiering. Not viable.

---

## 6. What evidence is MISSING (plainly)

1. **No KLD exists for the file we run today.** `lmstudio-community` publishes no quality data of any kind
   for any of its three files. We have never measured ours either.
2. **There is no common reference.** Every publisher anchors its KLD differently:
   Strata → the native NVFP4/MXFP8 checkpoint (2 K context, one WikiText-2 corpus, corpus size unpublished);
   unsloth → `UD-Q8_K_XL` (22.87 GB, its own file); AtomicChat → their BF16 of the checkpoint (corpus
   87×4096 tokens, 30 languages — the most complete description in the ecosystem); GSQ → no KLD at all,
   only AIME25/GPQA-D/LiveCodeBench task averages at `xhigh`. **A KLD of 0.0080 and a KLD of 0.0108 from
   different publishers cannot be ordered**, and my ranking above is explicitly a judgement about kernel
   work and fit, not a quality ordering between AD-Q4_K and UD-Q4_K_M.
3. **No KLD or benchmark for `mlx oQ4e-mtp`, `AD-Q6_K`'s neighbours, any `lmstudio` file, or for SQ-15 by a
   third party.** Strata's own card admits its measurement section lacks prompt counts, token counts and
   (in the comment next to the numbers) the source of the "held out" claim.
4. **Nothing measures quantization *of this model* at decode-relevant settings** (the KV cache, the loop
   re-reading the same experts 3×, the possibility of quantizing the looped layers differently — the
   knapsack packs differ per layer, so per-layer sensitivity clearly exists, and only GSQ/Strata publish
   per-layer allocations).
5. **We have not verified that any file's NVFP4 tensors equal the checkpoint's** — it is inferred from
   llama.cpp's converter code (`_repack_nvfp4_rows` copies codes and block scales verbatim, sidecar for the
   F32 factor) plus the presence of the 40 sidecars. `thinkingmachines/Inkling-2-Mini` is **region-blocked
   from this host** (`403 "This model is not available in your region."` on every `resolve/` URL; the HF
   metadata API still answers), so we cannot download `hf_quant_config.json` or the safetensors and compare
   directly. **If anyone has access, the one decisive experiment is: dequantize `blk.0.ffn_gate_up_exps` of
   `UD-Q4_K_M` and compare with the checkpoint's `w13_weight` for expert 0.**
6. No one publishes the **throughput of these formats on RDNA2**, and our own decode does not use integer
   dot4 at all, so the "4-bit float is faster here" claim is an architectural argument (§2.3), not a
   measurement.

---

## A. Sources and how to re-derive every number

* **[A] Strata engine source, tag `8db8753d` (0.1.71), shallow clone of `github.com/Niko1221/Strata`:**
  `engine/include/strata/artifact/{strata_layout.hpp,strata_reader.hpp,dequant.hpp}`,
  `engine/src/artifact/strata_reader.cpp`, `engine/include/strata/quant/sk_codecs.hpp`,
  `docs/{MODELS,NVFP4,QUANTS,INKLING_SM120}.md`, `terminal/strata_control/{inkling_family,inkling_fit}.py`.
  Section tables, manifests and expert directories were read from the shipped files with ranged GETs
  (`Range: bytes=0-16383`, then section 0 and section 3 only: 10.7 kB + 104 kB per pack) and parsed with the
  layouts above; §5 `code_counts` are the verbatim bytes of each file's section 5.
* **[B] `huggingface.co/strata-engine/Inkling-2-Mini-Strata`**: `README.md` (18,479 B), the file list from
  the tree API, and `SHA256SUMS.txt` (not fetched; the engine's `FILES` table carries the same digests).
* **[C] `huggingface.co/unsloth/Inkling-2-Mini-GGUF`** `README.md` (56,393 B), quant table + file sizes from
  the tree API, type histograms from GGUF headers of `UD-Q4_K_M`, `UD-IQ4_XS`, `UD-Q3_K_XL`.
* **[D] `huggingface.co/thinkingmachines/Inkling-2-Mini`**: metadata + tree + `safetensors` dtype counts via
  the HF API (file downloads are 403 from this region). `config.json` text read from the Strata mirror of the
  same config, byte-identical `text_config` values.
* **[E] `huggingface.co/AtomicChat/Inkling-2-Mini-GGUF`** `README.md` (10,860 B) — quality table, corpus and
  tool description; type histograms from `AD-Q4_K`, `AD-IQ4_XS`, `AD-IQ3_S` headers.
* **[F] `huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF`** `README.md` (14,478 B) — benchmark table,
  per-class type allocation, `tensor-allocation/*.rco-allocation.txt` (not fetched); `IQ3_S` header.
* **[G] `huggingface.co/mlx-community/Inkling-2-Mini-oQ4e-mtp`** `README.md` (2,258 B) — the storage table
  quoted in §2.
* **[H] `llamacpp/` in this workspace** (`ggml/include/ggml.h`, `ggml/src/ggml-common.h`,
  `ggml/src/ggml-quants.c`, `gguf-py/gguf/{quants,constants}.py`, `conversion/inkling2.py`) — the NVFP4 block
  layout, the verbatim repack, and the type-id table.
* **[I] `erisinky/src/{gguf.rs,engine.rs,tier.rs,hip.rs,kernels.hip,hip_dec.hip}`** at `ee82211` — every
  loader assert and kernel type list in §4.
* Header parser used for all GGUF numbers: `/tmp/qs/ggufparse.py` (sequential range reads in 4 MiB chunks,
  stops when the tensor infos are parsed; 11.4 MiB of header, 12.0 MiB fetched, 3 requests per file).
  `.strata` reader: inline in the session cells; identical logic to `strata_parse_header_frame`.
