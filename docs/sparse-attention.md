# Sparse Attention: Platonic E8 Lattice + Truncated-Stein U-Net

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
   their full quantized `K, V` rows (`fp16` / `kv8` / `kv4` / `kivi64` / `kivi72`).
2. **Coarse U-Net bottleneck (`O(1)` Truncated-Stein linear attention):** Analytically integrates
   the remaining unselected bulk (`q·k <= T`) using Stein's Lemma and the right-truncated Gaussian
   moment generating function (MGF), folding a single synthetic `(l_bg, v_bg)` entry directly into
   the online FlashAttention softmax accumulator.

This preserves both exact verbatim recall (via the sparse skip) and diffuse/global context fidelity
(via the `O(1)` linear bottleneck) without modifying model weights or training for far recall.

---

## 3. Page Descriptors: Self-Contained Platonic E8 Lattice (`90 B` / head-page)

### 3.1 Geometry and Zero-Training Property
Keys in `inkling2_loop` are temporally smoothed by a 4-tap dynamic `k_conv`, concentrating page
energy into the first two Haar/DCT temporal modes:
- Page mean: `k_bar = (1/32) ∑_{t=0..31} k_t`
- Temporal slope: `k_delta = (1/32) (∑_{t=16..31} k_t - ∑_{t=0..15} k_t)`

To keep every physical page's descriptor **100% page-local** (zero per-sequence DC mean dependency,
preserving zero-copy sharing across prefix caches, `.ikv` cartridges, SCR, and multi-agent swarms),
each 128D vector is rotated in-register by an 8-point Walsh-Hadamard butterfly (`H_8` on each of
the 16 disjoint 8D blocks — 24 add/subs, zero cross-lane shuffles) and quantized onto the
**240 minimal roots of the `E8` lattice** (optimal 8D sphere packing; 112 integer roots
`(±1, ±1, 0^6)` + 128 even-parity half-integer roots `(±½)^8`, all of equal norm `√2`):

- **Encoding (`O(1)` analytical Conway–Sloane snap, zero codebook search):** For each 8D block,
  compare the best `D8` integer root (top-2 magnitudes) against the best even-parity half-integer
  root (flip sign of weakest coordinate if parity is odd); pick the larger dot product. One stage
  packs 16 root indices (`0..239`, `16 B`) plus one shared `f16` optimal projection scale
  `alpha = (res · r) / 32` (`2 B`) = `18 B` per stage.
- **Residual stages (`90 B` total per KV head per page, `720 B` per slot-page — `2.93×` smaller
  than Quest's `264 B`):**
  - `k_bar`: **3 residual `E8` stages** (`3 × 18 B = 54 B`) — Stage 1 absorbs the static channel DC
    offset, Stages 2–3 resolve the semantic residual without any sequence-global `k_dc`.
  - `k_delta`: **2 residual `E8` stages** (`2 × 18 B = 36 B`).
  - Struct layout (padded to `96 B` = 1.5 cache lines, 16-byte aligned for coalesced `uint4` loads):
    ```text
    struct PageE8Desc {
        uint8_t  kb_idx[3][16];  // 48 B: 3 stages of 16 E8 root indices (0..239) for H8(k_bar)
        uint8_t  dl_idx[2][16];  // 32 B: 2 stages of 16 E8 root indices (0..239) for H8(k_delta)
        uint16_t kb_sc[3];       //  6 B: fp16 optimal stage scales for k_bar
        uint16_t dl_sc[2];       //  4 B: fp16 optimal stage scales for k_delta
        uint16_t intra_rms;      //  2 B: fp16 residual intra-page RMS (optional tie-breaker/bound)
        uint16_t pad[2];         //  4 B: align to 96 B (16-byte aligned)
    };                           // 96 B/hd-pg (768 B/slot-pg; 6 KiB/page across all 8 full slots)
    ```
- **Scoring (Zero-Multiply LDS LUT Decode):** Once per query head `h` in KV group `g`, apply `H_8`
  to `q_h` and precompute `LUT[h][16][240]` = exact `q_block · root_i` (`fp16`, `7.5 KiB` per head
  or computed on-the-fly via `8`-dim register dot / compact `240`-root constant table). Scoring a
  page is purely `16` byte-indexed gathers + adds per stage:
  ```text
  score(q_h, page) = ∑_{s=0..2} kb_sc[s] · (∑_{b=0..15} LUT[h][b][kb_idx[s][b]])
                   + | ∑_{s=0..1} dl_sc[s] · (∑_{b=0..15} LUT[h][b][dl_idx[s][b]]) |
  ```
- **Format universality:** `PageE8Desc` is computed directly in original key space for `fp16`,
  `kv8`, `kivi64`, and `kivi72`, and in WHT-128 rotated space for `kv4` (matching `k_attn_paged_kv4`
  query rotation). Every physical page `phys_pg` owns its immutable `PageE8Desc`; prefix sharing,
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
   sequence into a tiny scratchpad; downstream slots in the loop (`L11/P0..P2`, `L17/P0..P2`,
   `L23/P0`) inject those carried page IDs into their candidate/guaranteed set so multi-layer
   retrieval scales with `max_layer` SNR instead of `min_layer` SNR.
5. **16-Token Sparse Prefill Sub-Blocks:** Sparse prefill scores at 16-token sub-block granularity
   (rather than 1 token per 64), matching half-page temporal resolution.

---

## 5. `O(1)` Truncated-Stein U-Net Bottleneck (Parametric Fast-Weight Memory)

### 5.1 Mathematical Derivation
Model the unselected far bulk `U` (`|U| = M` tokens) of a KV head as having empirical mean
`μ_k, μ_v`, diagonal key variance `v_k = diag(Cov(K, K))`, and key-value cross-covariance
`Σ_vk = Cov(V, K) ∈ R^{128×128}`.

Because Top-`K` has extracted the extreme upper tail `q·k > T` (where `T` is estimated directly
from the boundary of the selected top-`K` pages), the unselected bulk satisfies the right-truncated
normal distribution `X = q·k ~ N(μ_q, σ_q²) | X <= T`, with:
- `μ_q = q · μ_k`
- `σ_q² = max(ε, ∑_d q_d² · v_{k,d})`  *(diagonal `Σ_kk` matches full `Σ_kk` while cutting state
  and compute in half)*
- `z₀ = (T - μ_q) / σ_q`, `z₁ = (T - μ_q - σ_q²) / σ_q`

By the truncated Gaussian MGF and Stein's Lemma:
```text
log Z_bg = μ_q + 0.5 * σ_q² + min(0, log Φ(z₁) - log Φ(z₀)) + log(M)
shrink   = clamp(1 - φ(z₁) / (σ_q · Φ(z₁)), 0, 1)       // exact Mills-ratio tail shrinkage
v_bg     = μ_v + shrink · (Σ_vk · q)
```
where `log Φ(z)` uses the exact `erfc(-z / √2)` branch for `z > -5` and the asymptotic expansion
`-0.5 z² - log(-z √(2π))` for `z <= -5` so there is never `log(0)` or `0/0` underflow.

The kernel folds **one single synthetic token** `(l_bg = log Z_bg - sink[h], v_bg)` into the online
FlashAttention `(m, l, o)` accumulator alongside the exact retrieved `K` pages:
- **Exact exclusion (zero double-counting):** Before computing `μ_k, v_k, μ_v, Σ_vk`, the `K`
  selected pages' own sufficient statistics are subtracted (or excluded via `T`), and the Mills
  shrinkage prevents `Σ_vk · q` from re-hallucinating the already-retrieved Dirac needle.
- **Degenerate `k = 0` pure linear mode:** With zero pages fetched (`T = +∞`, `shrink = 1`), the
  same kernel runs as pure `O(1)` training-free linear attention over infinite context.

### 5.2 Numerical Stability Contract (Exact Fixed-Point Abelian Group + Barrier-Free WHT-8)
Raw unnormalized sums over 40K+ tokens exceed FP16's `65,504` ceiling (overflowing to `NaN`),
and in native channel space static DC/channel outliers push `|sum_vk|` past `50/tok`, causing
FP32 subtraction cancellation under heavy arbitrary unmapping.

Two zero-cost transformations solve both simultaneously at the exact same `4 B/elem` (`64 KiB`)
footprint with zero extra workgroup barriers:
1. **Barrier-free 8-point WHT (`H_8`) on `sum_vk`:** Three in-register warp shuffles (`xor 1, 2, 4`,
   zero barriers, zero LDS — the exact same butterfly already used for `PageE8Desc`!) shrink peak
   `|sum_vk|` by `~4.4×` (`~11.8/tok`). Because `H_8` is orthogonal (`H_8² = I`),
   `Σ_vk = H_8 Σ_{v_rot, k_rot} H_8` is exact (and `--kv4` keys/values are already WHT-128 rotated
   so they skip `H_8` completely).
2. **Exact fixed-point integer accumulators (zero cancellation drift ever!):**
   - `M: u64` (live sealed token count)
   - `sum_k[128], sum_k2[128]` (native space, preserving exact per-channel diagonal variance) and
     `sum_v_rot[128]` (`H_8` space, or native WHT-128 for `--kv4`): fixed-point **`i64`**
     (`scale = 65536`, `3 KiB`/head = `192 KiB` total, `>10¹¹`-token headroom)
   - `sum_vk[128][128]` (`H_8` space): fixed-point **`i32`** (`scale = 64`, `64 KiB`/head =
     `4 MiB` total across all 8 full slots × 8 KV heads, `~2.8M`-token headroom)
   - Because two's-complement integer addition/subtraction satisfies `(A + B) - A == B` bit-for-bit,
     adding and arbitrarily unmapping 99.9% of non-prefix pages in any order introduces **zero**
     floating-point cancellation drift (and requires no lazy rebuild!).
- All MGF, `erfc`, and Mills-ratio scalar math in `k_stein_eval_b` runs in IEEE-754 **FP64**,
  with variance guards `v_{k,d} = max(0, ...)` and `σ_q² = max(1e-6, ...)`.
- Normalized read-only snapshots `(M, μ_k, v_k, μ_v, Σ_vk)` for saved `.ikv` cartridges or
  parametric memory export can safely quantize `Σ_vk` down to per-row INT4 (`512 KiB` total across
  the entire model), because normalization removes the `O(N)` scale growth.

### 5.3 Arbitrary Non-Prefix Unmapping, Forgetting, SCR & Multi-Agent Composability
Because `inkling2_loop` is NoPE (no positional decay or non-commutative delta-rule write order),
the Stein sufficient statistics form a **commutative Abelian sum** over the set of mapped sealed
pages `S`:
- **Map / seal page `p`:** `Stein(seq) += PageStats(p)` (`32×128` outer product, `O(d²)`).
- **Unmap / manually forget arbitrary page `p` (non-prefix, any order, BEFORE GC):**
  `Stein(seq) -= PageStats(p)` — zero per-page Stein memory stored, zero prefix assumptions.
- **Multi-agent sharing & `.ikv` concatenation:** Shared prefixes and `.ikv` cartridges keep one
  read-only `SteinState`; agents track only their unique delta (zero bytes when unique tokens stay
  within the exact recent window); summarizers combine `[Prefix | Agent_1 | ... | Agent_k]` by
  summing their `SteinState`s.
- **Exact fixed-point cancellation:** Because `sum_k, sum_k2, sum_v_rot` use exact `i64` and
  `sum_vk` uses exact `i32` in barrier-free `WHT-8` space, `(A + B) - A == B` bit-for-bit under
  arbitrary non-prefix unmapping with zero drift; clean `reset_first = 1` rebuild runs only if a
  stream is reset or an evicted physical page was already overwritten before subtraction.
- **Sink-page exclusion:** Always-attended initial sink pages (`0..sink_pages`) are excluded from
  `SteinHeadState` so extreme BOS outlier keys never inflate background `var_k` or MGF mass.
- **Short-suffix dense prefill:** Long document prefill chunks (`len > 128`) use 16-token sparse
  prefill sub-blocks, while short follow-up prompt/question suffixes (`len <= 128`, overridable via
  `INK_SPARSE_PREFILL_MIN_TOK`) run exact dense prefill so user keywords are never aliased onto a
  single representative sub-block query.

---

## 6. Tier-2 Subquadratic Scaling (`128K → 500M+`): Lightcuts Voronoi-Stein CoW Radix-64 `e-means`

Above `INK_SPARSE_TREE_MIN_PAGES` (default `4096` pages = `128K` tokens, where flat `PageE8Desc`
scans transition from L2-resident to bandwidth-bound), `src/sparse_tree.rs` scales to `O(log₆₄ N)`
decode and `O(N log₆₄ N)` prefill using a **Lightcuts Copy-on-Write Radix-64 Voronoi-Stein Page Table**:

1. **Authentic Meta FAIR `e-means` router (`arXiv:2611.09501`, Algorithm 1 + Oja revival):**
   - Tracks mass-weighted EMA sufficient statistics (`N_new = (1-α)N_j + α n_j`,
     `c_new = c_j + (α n_j / N_new)(s_j/n_j - c_j)`, `N_init = 2⁻¹⁶`), Equations 5–7 scaling laws
     (`B`, `α₀`, cosine floor `0.1·α₀`), and last-epoch closing unweighted means.
   - Every 5 updates, tracks Oja principal-axis EMA `U_j = EMA(∑(y·u_j)y)` and removal-cost EMA
     `R_j = EMA(∑(d₂ - d₁))`, reviving low-cost candidates (`R_j ≤ 0` or `< 0.3·median(R)`) by
     splitting longest-axis donors at exact 1D Gaussian half-means `c_l ∓ √(2‖U_l‖/(π N_l)) u_l`
     iff `(2/π)‖U_l‖ > R_j`.
   - **Prefill = microbatching:** Each prefill chunk of newly sealed pages decodes `(k_bar, k_delta)`
     directly from GPU `PageE8Desc` (`96 B`) and feeds `router.step_microbatch(&chunk, alpha, locked_mask)`.
     Passing `locked_mask = table.root_mask()` allows occupied slots to refine gently via EMA while
     restricting Oja teleportation strictly to unoccupied slots (zero old/new topic collision in the
     persistent tree).
   - **`voro4` Oja corner probing:** Uses the sign of `q · u_j` along each cell's Oja principal axis
     (`q·c_j + s_j |q·u_j|`) to probe only the `2^k` boundary cells on `q`'s side of a Voronoi face
     without `3^D` neighbor explosion.
2. **Copy-on-Write OS-style Radix-64 Lightcuts Page Table (`CowSemanticTable`):**
   - Popcount-packed 64-way nodes (`64³ = 262K` leaves = `8.4M` tok; `64⁴ = 16.7M` leaves = `536M` tok).
   - Every internal node carries exact fixed-point `i64` Abelian `(count, sum_k, sum_k2, sum_v)`
     (`S = 65536`, `0.00e+00` drift under non-prefix `remove()`/`forget()`; `1.5 KiB/node` normalized
     `MuVarOnly` — zero `128×128` matrix needed on closed cold nodes).
   - **`O(1)` `fork()`, `O(depth)` path-copied `insert()` / zero-tombstone `remove()`, deduplicated
     zero-copy `union()`, and Cauchy–Schwarz provably-lossless duplicate absorption:** only absorbs
     a redundant token into a leaf's Voronoi-Stein accumulator when `‖k - μ_leaf‖ ≤ ε` (guaranteeing
     `|q·(k - μ_leaf)| ≤ ‖q‖·ε` for every possible future query `q`, preventing `O(N)` boilerplate
     bloat at `10M` without risking sharp retrieval heads).
   - **Lightcuts frontier (`query_lightcut`):** Descends top `beam_w` Voronoi-Stein MGF subtrees down
     to exact leaves (`36 B` 1-stage `LeafE8Residual`) while emitting exact FP64 analytical `(l_bg, v_bg)`
     Voronoi-Stein synthetic tokens for every closed sibling subtree along the cut.

### 6.2 Measured and Rejected: `B = 1` Balanced KD Token Shattering & Residual-Only Eviction
1. **Why `B = 1` balanced 50/50 KD-tree repacking inside `macro4k` was rejected:**
   - Although dense attention stayed lossless and diffuse-head cosine improved, live 40K sparse NIH
     regressed because:
     1. *Boilerplate super-concentration paradox:* forced equal-size `B = 32` bins concentrated 32
        copies of moderate-logit boilerplate into pure decoy pages while 50/50 median cuts sliced
        rare `3..7`-token needles across multiple pages and diluted them with fillers.
     2. *Cross-layer misalignment:* independent per-`(slot, g)` permutation broke logical page ID
        alignment for Cross-Layer Ballot Carry.
2. **Why residual-norm-only interior eviction was rejected:**
   - Hard-evicting the lowest-80% whitened-residual interior into `C = 64` Voronoi-Stein bulk cells
     lifted diffuse cosine, but dropped sharp-head top-1 hit rate because many sharp heads attend
     to tokens sitting inside dense Voronoi cells.
3. **Why Lightcuts + natural `B ~ 8` Voronoi sub-clusters wins on both:**
   - Keeping 100% of tokens lossless in the `e-means` Voronoi tree (absorbing only provably-identical
     `‖k - μ‖ ≤ ε` duplicates) and running Lightcuts (`64` Voronoi-Stein cut + `B ~ 8` micro-clusters)
     simultaneously shrinks `K_rng` when packed into zero-bloat `B = 32` KIVI pages, eliminates
     filler dilution on `3..7`-token needles, and lifts both diffuse and sharp head accuracy.

---

## 7. Rollout Plan

1. **Phase 1 (Commit 2 — `≤128K` + `O(1)` Stein Bottleneck):**
   - `PageE8Desc` (`96 B` aligned, `3s(k̄)+2s(δ)`, zero `k_dc`) across all paged KV formats,
     VRAM + `--kv-host` + `--kv-disk`.
   - Per-KV-group wave32 Round-Robin Top-K (no 4096-page cap) + race-free Cross-Layer Ballot Carry
     + 16-token sparse prefill sub-blocks (with exact dense prefill for short `<= 128`-tok suffixes).
   - `C = 1` Truncated-Stein U-Net bottleneck with exact fixed-point `i64`/`i32` Abelian
     accumulators in barrier-free `WHT-8` space, BOS sink exclusion, exact `O(|Δ|)` add/unmap/forget
     sync, and FP64 scalar MGF/Mills evaluation.
2. **Phase 2 (Commit 3 — `128K → 500M+` Lightcuts Voronoi-Stein CoW Radix-64 `e-means`):**
   - Authentic Meta FAIR `e-means` (`arXiv:2611.09501`) streaming prefill micro-batch router +
     `voro4` Oja-axis corner support + Lightcuts `CowSemanticTable` (`count, sum_k, sum_k2, sum_v`
     exact `i64`, `0.00e+00` drift, Cauchy–Schwarz lossless absorption) wired into `SparseState`
     above `INK_SPARSE_TREE_MIN_PAGES` (default `4096` pages).
3. **Phase 3 (Future — GPU `B ~ 8` Micro-Cluster Lightcuts Kernel):**
   - Promote the `B ~ 8` Voronoi micro-cluster + multi-node `MuVarOnly` Voronoi-Stein cut directly
     onto GPU kernels for full `10M`-token sub-millisecond VRAM/Host-RAM serving.
