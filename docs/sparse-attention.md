# Sparse Attention: Platonic E8 Lattice + Modular GPU `e-means` Parametric Memory (`ProtoMem`)

Design and architecture for training-free, composable, subquadratic-ready paged sparse full-attention
on `inkling2_loop` (NoPE, 40 SWA slots + 8 full-attention slots across 4 physical layers
`L05, L11×3, L17×3, L23`, 4-tap dynamic `k_conv`, `attn_q_clip`, learned dynamic `attn_sink_proj`
and `attn_gate`).

Performance numbers live in commit messages, not here. This document records stable mathematical
identities, memory layouts, numerical invariants, and feature-composability contracts.

---

## 1. Why Naive Quest Collapsed on Inkling-2-Mini

Four structural failure modes were isolated on 40K `--kivi72` needle-in-a-haystack evaluation:

1. **Single-head tyranny (global `max_g` across all 24 heads):** Reducing 8 KV groups into one shared
   top-`K` page list allows a single loud query head per layer to consume nearly all `K` slots,
   starving the remaining 23 heads.
2. **Quest L1 axis-aligned bounding-box bloat:** `q·k_mid + ∑_d |q_d|·(k_rng_d / 2)` scales with L1
   width across 128 dimensions, so the fake box radius swamps the real inner product and biases
   selection toward high-variance filler regions rather than sharp needle keys.
3. **Hard 4096-page (128K) LDS cap:** Holding `sc[4096]` in workgroup LDS prevents scaling past 128K.
4. **Tail truncation bias on diffuse heads:** Pure top-`K` drops unselected tokens entirely, biasing
   the softmax denominator and output vectors on diffuse/aggregation heads and distorting
   long-context entropy.
5. **Coarse sparse prefill scoring:** Scoring only the final token of a 64-token prefill sub-block
   blinds intermediate tokens in the sub-block to distant needles.

---

## 2. Core Decomposition: `Softmax = Linear Bulk + Sparse Spikes`

For any NoPE full-attention head (`rel_bias == 0` for `d >= 1024`), exact attention over `N` far
keys decomposes into two complementary components:

1. **High-resolution skip connection (Dirac needle zoom):** Selects the small top-`K` set of pages
   carrying extreme inner-product spikes (`q·k > T`) per KV group and evaluates exact attention over
   their full quantized `K, V` rows (`fp16` / `kv8` / `kivi64` / `kivi72`).
2. **Modular `O(1)` `e-means` Parametric Memory (`ProtoMem`):** Compresses the unselected far bulk
   into `K = 64` weighted virtual KV prototypes `(μ_k, μ_v, log n_c)` per `(full_slot, kv_group)`
   evaluated in fp32 max-shifted online softmax (in both `k_proto_eval_b` for decode and
   `at_proto_fold` in the prefill tile), folding one exact synthetic `(l_bg, v_bg)` entry directly
   into the FlashAttention softmax accumulator alongside any mounted `.ipm` modules.

This preserves both exact verbatim recall (via the sparse skip) and diffuse/global context fidelity
(via the `O(1)` linear bottleneck) without modifying model weights or training for far recall.

---

## 3. Page Descriptors: 4 × Sub-8 Platonic E8 + Haar Lattice (`96 B` / head-page)

### 3.1 Geometry and Codebook-Assisted Haar Structure
Keys in `inkling2_loop` are temporally smoothed by a 4-tap dynamic `k_conv` and norm-clipped by
`QK_CLIP` (`||k_t|| ≈ 22.63`), concentrating a 32-token page's structure into 4 × 8-token sub-page
means `s_0, s_1, s_2, s_3` (`s_m = (1/8) ∑_{t=8m..8m+7} k_t`), transformed via an orthogonal
4-point Haar basis:
- Page mean: `k_bar = (s_0 + s_1 + s_2 + s_3) / 4`
- Half-page slope: `d_half = ((s_2 + s_3) - (s_0 + s_1)) / 4`
- Quarter slopes: `d_lo = (s_1 - s_0) / 2`, `d_hi = (s_3 - s_2) / 2`
- Intra-sub-8 RMS spread: `r_m = sqrt((1/128) · (1/8) ∑_{t=8m..8m+7} ||k_t - s_m||²)`

To keep every physical page's descriptor **100% position-free and stream-independent** (zero
per-sequence `k_dc` dependency, preserving zero-copy sharing across prefix caches, `.ikv`
cartridges, SCR, and multi-agent swarms), we subtract only the model-universal frozen ProtoMem cone
mean `mu_K` and nearest unit centroid `cb_sc · CB[cb_idx]` from `k_bar` (preserving 100% of the
4-tap `k_conv` temporal smoothness in `d_half, d_lo, d_hi`; degrading cleanly to `mu_K = 0, cb_sc = 0`
when no frozen `.pcb` codebook is loaded). Each 128D residual vector is rotated in-register by an
8-point Walsh-Hadamard butterfly (`H_8` on each of the 16 disjoint 8D blocks — 24 add/subs, zero
cross-lane shuffles) and quantized onto the **240 minimal roots of the `E8` lattice** (optimal 8D
sphere packing; 112 integer roots `(±1, ±1, 0^6)` + 128 even-parity half-integer roots `(±½)^8`,
all of equal norm `√2`):

- **Encoding (`O(1)` analytical Conway–Sloane snap):** For each 8D block, compare the best `D8`
  integer root (top-2 magnitudes) against the best even-parity half-integer root (flip sign of
  weakest coordinate if parity is odd); pick the larger dot product. One stage packs 16 root
  indices (`0..239`, `16 B`) plus one shared `f16` optimal projection scale `alpha = (res · r) / 32`
  (`2 B`) = `18 B` per stage.
- **Exact 96-byte layout (`768 B` per slot-page; `6 KiB`/page across all 8 full slots, 16-byte
  aligned for coalesced `uint4` loads):**
  - `k_bar` residual (`k_bar - mu_K - cb_sc · CB[cb_idx]`): **2 residual `E8` stages** (`36 B`) +
    frozen codebook index/scale `(cb_idx, cb_sc)` (`3 B`).
  - `d_half`, `d_lo`, `d_hi`: **1 `E8` stage each** (`3 × 18 B = 54 B`).
  - `spr[3]`: **4 × 6-bit** quantized intra-sub-8 RMS spreads `r_0..r_3` (step `0.05`, range
    `[0, 3.15]`, `3 B`).
    ```text
    struct PageE8Desc {
        uint8_t  kb_idx[2][16];  // 32 B: 2 residual E8 stages for H8(k_bar - mu_K - cb_sc * CB[cb_idx])
        uint8_t  dh_idx[16];     // 16 B: 1 E8 stage for H8(((s2+s3) - (s0+s1)) / 4)
        uint8_t  dl_idx[16];     // 16 B: 1 E8 stage for H8((s1 - s0) / 2)
        uint8_t  dr_idx[16];     // 16 B: 1 E8 stage for H8((s3 - s2) / 2)
        uint16_t kb_sc[2];       //  4 B: fp16 stage scales for k_bar residual
        uint16_t dh_sc;          //  2 B: fp16 stage scale for d_half
        uint16_t dl_sc;          //  2 B: fp16 stage scale for d_lo
        uint16_t dr_sc;          //  2 B: fp16 stage scale for d_hi
        uint16_t cb_sc;          //  2 B: fp16 projection scale along CB[cb_idx] (0 if no frozen CB)
        uint8_t  cb_idx;         //  1 B: nearest frozen ProtoMem centroid (0..63)
        uint8_t  spr[3];         //  3 B: 4 x 6-bit intra-sub-8 RMS spread r_s (step 0.05)
    };                           // 96 B/hd-pg (768 B/slot-pg; 6 KiB/page across all 8 full slots)
    ```
- **Scoring (Zero-Multiply LDS LUT Decode):** Once per query head `h` in KV group `g`, precompute
  `mu_dot[h] = q_h · mu_K`, `cb_dot[h][0..63] = q_h · CB[0..63]`, `||q_h||`, apply `H_8` to `q_h`,
  and build `LUT[h][16][240]` = exact `q_block · root_i` (`fp16`). Scoring a page is purely 5 × 16
  byte-indexed LUT gathers + adds, 1 `cb_dot` lookup, and a 4-way sub-8 max (`γ = 0.85`, `β = 0.20`):
  ```text
  kb_dot = mu_dot[h] + cb_sc · cb_dot[h][cb_idx] + ∑_{s=0..1} kb_sc[s] · (∑_{b=0..15} LUT[h][b][kb_idx[s][b]])
  dh_dot = γ · dh_sc · ∑_b LUT[h][b][dh_idx[b]]
  dl_dot = γ · dl_sc · ∑_b LUT[h][b][dl_idx[b]]
  dr_dot = γ · dr_sc · ∑_b LUT[h][b][dr_idx[b]]
  score(q_h, page) = kb_dot + max( -dh_dot - dl_dot + β·||q_h||·r_0,
                                   -dh_dot + dl_dot + β·||q_h||·r_1,
                                   +dh_dot - dr_dot + β·||q_h||·r_2,
                                   +dh_dot + dr_dot + β·||q_h||·r_3 )
  ```
- **Provenance:** a `.ikv` stores the GPU summarizer's own `PageE8Desc` records (`DESC[pid]` read
  back after the pack prefill), never a host re-encoding; mounting copies them into `SparseState`
  and skips GPU summarization losslessly. The host has no second implementation to drift from.
- **Format universality:** `PageE8Desc` is computed directly in original key space across all formats
  (`fp16`, `kv8`, `kivi64`, and `kivi72`). Every physical page `phys_pg` owns its immutable `PageE8Desc`; prefix sharing,
  COW, `.ikv` mounts, `--kv-host`, `--kv-disk`, SCR, and manual forgetting require zero descriptor
  re-encoding.

---

## 4. Per-KV-Group Wave32 Round-Robin Top-K + Cross-Layer Ballot Carry

1. **Per-KV-Group Independent Selection (`SEL[NKV][n_sel]`):** Each KV group `g ∈ [0..7]` selects
   its own independent `n_sel = n_sinks + k_pick + n_recent` logical page list, eliminating
   cross-group head starvation. Attention kernels (`k_attn_paged_*_sparse_d`, listed batch decode,
   and sparse prefill) already map `blockIdx.y = g` and simply index `SEL + g * sel_stride`.
2. **Round-Robin across the 3 GQA Query Heads (`h = 0, 1, 2`):** Within KV group `g`, wave32 `g`
   tracks the top candidates of each of its 3 query heads independently and interleaves them in
   round-robin order (`h0[0], h1[0], h2[0], h0[1], ...`, deduplicated) so one loud query head
   within a GQA group cannot starve its 2 siblings.
3. **No 4096-Page LDS Cap:** Streaming per-wave top-`K` heaps (in registers / compact per-wave LDS
   of size `3 * K_max`) remove the `sc[4096]` LDS bottleneck, scaling cleanly past 128K to multi-M
   contexts in a single pass.
4. **Cross-Layer Ballot Carry:** Earlier full-attention slots (starting with `L05/P0`, which sees
   post-5-SWA contextualized keys) emit their top `B_carry` (`2..4`) highest-z-score page IDs per
   request into a tiny scratchpad; downstream slots in the loop (`L11/P0..P2`, `L17/P0..P2`,
   `L23/P0`) inject those carried page IDs into their candidate/guaranteed set so multi-layer
   retrieval scales with `max_layer` SNR instead of `min_layer` SNR. Seats are keyed by
   `(list_slot, slot, g)` and gated by a per-chunk/step generation, so a batched launch's requests
   (and a prefill's sub-blocks, which share `seq` and `slot`) never overwrite each other and a reader
   only sees slots that have already executed in its generation. Ballot z-scores are computed on the
   pure directional score (excluding query-independent `β·||q_h||·r_s` spread) so high-spread
   distractors cannot hijack cross-layer carry. Because a carried page spends one of the `top_k`
   slots across an entire 16-token prefill sub-block, cross-layer carry is on by default for decode
   and off by default during sparse prefill (`INK_SPARSE_BALLOT_PREFILL=1` opts in for A/B).
5. **8-Token Mean-Q Sparse Prefill Sub-Blocks:** Sparse prefill scores at 8-token sub-block
   granularity (matching the 4-tap convolution smear horizon and QT=8 full-attention tiles while
   keeping all 40 SWA layers on QT=16), averaging the sub-block's query vectors in registers inside
   `k_e8_score_select_b` (`q_len = sb1 - sb0`) and using the exact final token (`q_len = 1`) on
   the prompt's final logits-producing sub-block.
6. **Prefill selection is position-based and reproducible:** each full-attention sub-block scores the
   pages older than *its own* last token (`(pos / 32 + 1) - recent`, clamped to the sink pages), never
   the enclosing chunk's start. The chunk's newly complete pages are summarized per slot into `DESC`
   after K/V prep and before that layer's selection. Every input to selection is a pure
   function of the token prefix, and the selector's score reduction and CSR moments are deterministic
   (fixed per-warp partials; `i64` fixed-point bucket sums, not an atomic-order float sum). The stored
   K/V is therefore a pure function of the token prefix: two identical prefills (and an `.ikv` packed
   from one vs a fresh prefill, including after a stream reset) write byte-identical pages. Chunking
   the same prompt differently only changes fp reduction order, not the read set. This is what makes
   an `.ikv` mount lossless: nothing in the cartridge depends on how the pack happened to chunk the
   document.

---

## 5. Modular GPU `e-means` Parametric Memory (`ProtoMem`, `src/proto_mem.rs`)

### 5.1 Weighted NoPE KV Atoms & Exact Online-Softmax Collapse
Beyond `d = 1024`, `inkling2_loop` full attention is strictly position-invariant NoPE with a dynamic
per-query zero-value attention sink `attn_sink_proj`. Any far memory — a raw token, a consolidated
prototype, a turn, or a mounted codebase cartridge — is the same mathematical object: a set of
weighted NoPE KV atoms `{(μ_k, μ_v, log n_c)}`.

For `K = 64` `e-means` prototypes per `(full_slot, kv_group)` (plus any mounted external `.ipm`
`ProtoModule` atoms), `k_proto_eval_b` computes the fp32 max-shifted log-sum-exp:
```text
logit_c = min(q · μ_{k,c}, T_cut) + log(n_c * eff_ratio) - sink[h]
Z_param = ∑_c exp(logit_c),     v_bg = (∑_c exp(logit_c) · μ_{v,c}) / Z_param
l_bg    = log Z_param
```
and folds `(l_bg, v_bg)` into every attention kernel through the same exact online-softmax identity.
The evaluator reads a normalized fp16 atom (`ProtoAtomFull`: `mu_k`, `mu_v`, `var_k`, exact count,
784 B/cluster) that `k_proto_atoms` refreshes from the i64 state after every accumulate, so the state
traffic per query is 50 KB/head instead of the accumulator's 98 KB; the formula is unchanged,
and `INK_PROTO_ATOMS=0` keeps the exact-state path for A/B.

Cadence. Decode (`k_proto_eval_b`) evaluates once per query and hands the result to every attention
kernel as a `SteinTok`. A listed sparse prefill tile evaluates the same formula **in the tile, once
per query row** (`at_proto_fold`, fp32, from the atoms): each row uses its own query, `tau` and sink,
so no `SteinTok` is written or read for prefill and the fold cannot leak one row's far field into
another's. The mounted `.ipm` atoms are evaluated in the same pass. `INK_SPARSE_PREFILL_FOLD=0`
disables the prefill fold for A/B only (it truncates the softmax denominator).

Mass model. In prefill the fold claims the sub-block's dropped candidate mass,
`(candidates - selected) * 32`, clamped to the prototype state's own `M_tot`: the accumulator is
advanced at chunk boundaries, so the fold never invents mass for pages it has not seen, and the
state it reads lags the chunk's own pages by one chunk. The state reset is eager
(`Engine::reset_stream`), because prefill chunk 1 has no `summarize` call and would otherwise fold
the previous sequence's prototypes. A finer `PROTO_K` remains the other structural knob.

Key properties:
- **Convex-hull numerical stability:** No `128×128` cross-covariance matrix, no `var_k = E[k²] - E[k]²`
  subtraction, no quadratic `0.5 qᵀΣq` blowup, and no `erfc` / Mills-ratio singularities. `v_bg`
  is a convex combination of real model `V` averages and cannot extrapolate off-manifold or produce
  `NaN`/`Inf`.
- **1M-horizon mass cap (`PROTO_MASS_CAP = 1,048,576`):** Caps effective total consolidated mass
  `min(M_bg, PROTO_MASS_CAP)` while preserving exact cluster proportions `n_c / M_tot` so `log(n_c)`
  at `> 1M` tokens never overpowers `attn_sink_proj`.
- **Pure `k = 0` mode (`INK_PROTO_ONLY=1`):** Sets `top_k = 0` on far candidate pages (`T_cut = +∞`)
  so the model attends solely to `[sinks | recent | K = 64 ProtoMem]` in strictly `O(1)` memory and
  compute.

### 5.2 Shared Frozen Codebook, Exact 32-bit Abelian Forgetting & GC
1. **Offline `e-means v2` shared codebook (`ref/inkling2-proto-cb.pcb`, `1.02 MiB` FP16):**
   - Trained once offline (`tools/fit_proto_codebook.py`) via `e-means v2` with `k = 2` cost-based
     revival on a balanced shuffled mix of Inkling-2-Mini code + prose/LaTeX keys (`CB[n_slots][NKV][65][128]`),
     auto-loaded at engine init (zero cold-start bias, globally Abelian across sessions).
   - `INK_PROTO_CB=<path>` overrides the file; `INK_PROTO_CB=0` (or absent file / custom geometry)
     falls back cleanly to on-GPU `k_proto_fit_codebook`.
2. **Exact 32-bit Abelian accumulators in pinned host RAM (`ProtoHeadState`, `98,576 B/head`):**
   - `M_tot: u32`, `cnt[64]: u32`, `sum_k[64][128]: i32` (`S_k = 64`), `sum_k2[64][128]: u32`
     (`S_k2 = 16`), `sum_v[64][128]: i32` (`S_v = 128`) — sized to the hard `QK_CLIP` and `V`
     RMSNorm ceilings (>1M tokens per cluster).
   - Lives in zero-copy pinned host RAM (0 B VRAM); `k_proto_atoms` refreshes the compact VRAM
     `ProtoAtomFull` table (storing `M_tot` on atom 0) after every accumulate, so neither
     `at_proto_fold` nor `k_proto_eval_b` touches host RAM on the hot path.
   - Because `CB` is frozen, `c*(k_t) = argmin_c ‖k_t - CB[c]‖²` is a pure function of `k_t`:
     `k_proto_accum_pages(sign = +1)` and `k_proto_accum_pages(sign = -1)` satisfy `(A + B) - B == A`
     bit-for-bit (`0.00e+00` drift) under arbitrary non-prefix turn-boundary `forget()`.
   - **GC safety:** `PageFreelist` (`src/paged.rs`) uses a refcounted FIFO freelist with monotonic
     `gen[pid]`. `stein_tracked[seq]` records the exact `(pid, gen)` set summed into `ProtoHeadState`;
     unmapped pages whose `gen` is unchanged subtract in `O(|Δ|)`, while any already-recycled `pid`
     triggers an automatic clean `reset_first = 1` rebuild over surviving pages.

### 5.3 Portable `.ipm` Cartridges & Scale-Invariant Consolidation (Zero Hierarchy Depth)
- **`ProtoModule` (`src/proto_mem.rs`, `.ipm` v1):** Normalizes `ProtoHeadState` into `ProtoAtom`
  (`528 B` FP16 `mu_k[128]`, `mu_v[128]`, `f64 count`; `~2.06 MiB` total for `K = 64` across all 8
  full slots × 8 KV heads).
- **Zero-copy mounting (`Engine::mount_proto_module` / `INK_PROTO_MOUNT`):** Mounts one or more
  concatenated `.ipm` cartridges directly into GPU memory for reading by `k_proto_eval_b` alongside
  active working KV (even on fresh short prompts with zero far KV pages), and unmounts in `O(1)` via
  `Engine::unmount_proto_modules()`.
- **Scale-invariant consolidation (`ProtoModule::consolidate`):** Because mass-weighted `e-means`
  over weighted `ProtoAtom`s is closed under composition, arbitrarily many modules consolidate back
  into a fixed `K = 64` budget with zero hierarchy depth stacking.
- **Generalization to sublinear persistent persona memory:** See
  [sublinear-memory.md](sublinear-memory.md) for the fixed-distortion adaptive `ε`-net extension
  (reusing the same NoPE weighted-measure `+ln(w_m)` softmax and Platonic E8 indexing with per-head
  heterogeneous atom budgets and sink-margin-gated retention).

---

## 6. Measured and Rejected Designs (Preserved in Git History)
- **CPU-backed Tier-2 Radix-64 IVF tree (`src/sparse_tree.rs`, preserved in commit `2f328d5`):**
  Functional on batched 40K NIH, but downloading E8 descriptors GPU→CPU, clustering per-stream, and
  stacking fixed hierarchy levels added prefill/decode overhead without solving parametric memory.
  Replaced by GPU-native `ProtoMem` + on-demand modular `.ikv` / `.ipm` mounting.
- **`C = 1` global `128×128` Truncated-Stein (`sum_vk` + `var_k` + Mills ratio):** Replaced by
  `K = 64` 0th-order `ProtoMem`, which eliminates matrix/variance/Mills numerical fragility while
  improving attention fidelity across both diffuse and sharp heads.
- **`B = 1` balanced 50/50 KD-tree repacking & hard interior eviction:** Rejected due to boilerplate
  super-concentration, cross-layer ballot misalignment, and sharp-head needle degradation.
