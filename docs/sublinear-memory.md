# Sublinear Memory for Persistent Multi-Tenant Agents

Design note for sublinear-memory, full-context-stability persistent agents on `inkling2_loop`
running concurrently with stateless workers on a single frozen-weight `serve-paged` engine.

Related docs: [sparse-attention.md](sparse-attention.md) (`ProtoMem` / Platonic E8),
[paged-kv.md](paged-kv.md) (refcounted paged KV & GC), [research.md](research.md) (model
architecture facts).

---

## 1. Problem Statement and Architectural Ground Truth

Goal: give a long-running persistent agent (e.g., an autonomous social/coding agent roaming
over months and millions of tokens) the **behavioral and persona stability of full long context**
without paying multi-gigabyte `O(T)` verbatim KV storage, under three hard production constraints:

1. **Multi-tenant concurrency:** The persistent agent shares one frozen-weight `serve-paged`
   instance with concurrent stateless workers. Global weight/bias steering (`.qualia`) affects
   every sequence in the batch and cannot hold per-agent identity; all persistent state must be
   **strictly per-sequence**.
2. **External verbatim recall:** Raw logs, posts, threads, and files live on cheap disk/APIs and
   are read on demand via tools. Internal memory does not need to store verbatim random bitstrings
   (UUIDs, raw JSON dumps) — it needs to preserve the associative manifold of identity, habits,
   relationships, and recurring themes.
3. **Sublinear memory growth (`O(T^β)`, `β < 1`), not `O(1)` collapse and not `O(T)` hoarding:**
   - Verbatim `kivi72` full-attention KV costs `8 slots × 36 KiB / 32 tok = 9 KiB/tok`
     (`~9 GiB` per `1M` tokens).
   - Fixed-capacity `K = 64` `ProtoMem` (`2.06 MiB`, `O(1)`) is ideal as a bounded background tail
     complementing sparse top-$k$ pages, but fixing $K = 64$ forces representation blur once
     distinct associative modes exceed 64 per head.

### Why full-context stability lives exclusively in the 8 NoPE full-attention slots

In `inkling2_loop` ([research.md](research.md)):
- **40 of 48 executions** are sliding-window attention (`W = 1024`) plus a 3-tap causal conv seam.
  Even in a verbatim `1M`-token full-context run, these 40 slots **never** read past `t - 1024`.
- **Only 8 of 48 executions** (`L05`, `L11` passes 0/1/2, `L17` passes 0/1/2, `L23`) attend beyond
  `1024` tokens.
- All 8 full-attention slots have `rope.dimension_count = 0` (**pure NoPE**), flat relative bias
  past `d >= 1024`, query-side scalar `log_scale`, and a learned per-head zero-value sink threshold
  `s_h(q) = W_sink x`:

$$O_h(q) = \frac{\sum_{i=1}^{T} \exp\bigl(q^\top k_i - s_h(q)\bigr)\, v_i}{1 + \sum_{i=1}^{T} \exp\bigl(q^\top k_i - s_h(q)\bigr)}$$

Consequently, matching full-context behavior beyond `1024` tokens requires **only** reproducing the
attention operator $O_h(q)$ of those 8 pure-NoPE slots (64 `(slot, kv_head)` streams total).

---

## 2. Weighted-Measure Unification: Fixed-Distortion vs Fixed-Capacity

Because past keys carry no positional encoding, the long-range state of head `(slot, h)` is a
**weighted empirical measure** $\mu_h = \sum_{m=1}^{M_h} w_m\, \delta_{(k_m, v_m)}$ with positive
weights $w_m > 0$:

$$O_h(q; \mu_h) = \frac{\sum_{m=1}^{M_h} \exp\bigl(q^\top k_m + \ln w_m - s_h(q)\bigr)\, v_m}{1 + \sum_{m=1}^{M_h} \exp\bigl(q^\top k_m + \ln w_m - s_h(q)\bigr)}$$

Every memory regime in `erisinky` is a special case of this single operator, parameterized by the
key-space merge tolerance $\varepsilon$:

| Regime | Merge rule | Memory $M_h(T)$ | Role |
|---|---|---|---|
| **Verbatim (`PagedKv`)** | $\varepsilon = 0$ (no merging, 32-tok pages) | $O(T)$ | Working context, exact codebase `.ikv` cartridges, verbatim needle retrieval |
| **Sublinear Coreset (Adaptive `e-means` $\varepsilon$-net)** | Fixed distortion $\varepsilon > 0$, adaptive $M_h(T)$ per head | $O(N_{\text{cov}}(\varepsilon, T))$ (sublinear covering number) | Persistent multi-tenant agents: full-context persona stability without multi-GiB KV |
| **Constant Tail (`ProtoMem` / `.ipm`)** | Fixed capacity $K = 64$ per head | $O(1)$ (`2.06 MiB` total) | Unselected-tail compensation past `T_cut` and portable ambient cartridges |

### Why softmax linearity in $V$ + directional cosine + a `V`-split guard is the true geometry

Consider merging two atoms $(k_1, v_1, w_1)$ and $(k_2, v_2, w_2)$ into one weighted atom
$(\bar{k}, \bar{v}, \bar{w})$ with $\bar{w} = w_1 + w_2$,
$\bar{k} = \frac{w_1 k_1 + w_2 k_2}{\bar{w}}$, $\bar{v} = \frac{w_1 v_1 + w_2 v_2}{\bar{w}}$:

1. **Exactness when $k_1 = k_2$ (regardless of $v_1, v_2$):**
   $$w_1 e^{q^\top k} v_1 + w_2 e^{q^\top k} v_2 = (w_1 + w_2)\, e^{q^\top k}\, \bar{v}$$
   Because softmax is **linear in $V$** and nonlinear only in $K$, two past tokens with identical
   keys are indistinguishable to every possible future query $q$; full-context attention already
   outputs their exact mass-weighted average $\bar{v}$. Merging them incurs **zero error**.
2. **Bounded error under directional cosine + `V`-cosine split guard (`cos_k >= τ_k`, `cos_v >= τ_v`):**
   Empirical NumPy measurements on real `inkling2_loop` `kivi72` KV vectors (`probe_sublinear_priors.py`,
   all 8 full slots, 96 real query heads, pure `k = 0` with zero verbatim far KV) established four
   concrete structural priors:
   - **`+ln(w_m)` multiplicity weighting is mandatory:** dropping `+ln(w_m)` triples relative L2
     attention error (`0.1125 → 0.3312` at `cos_k >= 0.85`).
   - **Directional cosine beats Euclidean norm gating, and key norm is uncorrelated with sharp
     attention (`r = -0.042`):** sharp retrieval is directional in `K`, not norm-driven.
   - **A lightweight `V`-cosine split guard (`cos_v >= 0.50`) dominates:** when `cos_k` is tight
     (`>= 0.85`), rejecting merges whose values diverge (`cos_v < 0.50`) prevents queries aligned
     with `k_1 - k_2` from mixing opposing values, cutting relative L2 error by `~23%`
     (`ALL cos = 0.9949`, `SHARP cos = 0.9929` with zero verbatim far KV) for `~1.22×` atom count.
   - **Drop isotropic `0.5 ||q||² σ_k²` variance corrections:** real key clusters are anisotropic,
     so isotropic dispersion slightly degrades accuracy (`relL2 0.1125 → 0.1198`). Plain 0th-order
     `qᵀ μ_k + ln(w_m)` is both simpler and strictly inside the convex hull of real `V` vectors.
3. **Strong sublinear scaling and per-slot heterogeneity on recurring distributions:**
   On recurring prose (`39K` tokens), online cosine `ε`-net growth obeys a strongly sublinear
   covering law $M_h(T) \propto T^\beta$ (`β ≈ 0.24` at `cos_k >= 0.72` / `35.8×` compression,
   `β ≈ 0.33` at `cos_k >= 0.80` / `12.3×`, `β ≈ 0.40` at `cos_k >= 0.85` / `6.3×`), with a
   `~21×` spread across heads (`L05/P0` nearly saturates at `β ≈ 0.04`, `L11/P0` and `L17/P0`
   sit around `β ≈ 0.16–0.18`, while deep refined passes `L11/P2` and `L23` sit at `β ≈ 0.57`).
   By contrast, diverse multi-file OS source code (`Mezzano`, 71 distinct Lisp files) stays
   near-linear at tight thresholds (`β ≈ 0.88` at `cos_k >= 0.85`), confirming that verbatim
   codebases belong in per-file mounted `.ikv` cartridges while sublinear coresets belong to
   recurring persistent persona/conversational trajectories.

---

## 3. Weight Dynamics Over Long Horizons ($T \to \infty$)

Naive raw counts ($w_m = n_m$, $\sum_m w_m = T$) fail at multi-month horizons even when $M_h(T)$
stays small. Four weight invariants keep the NoPE softmax calibrated indefinitely:

### 3.1 Steady-state mass horizon & recency decay (`w_m *= γ`)
On periodic consolidation (e.g., once per session/day, every $\Delta T$ ingested tokens), scale
existing atom weights by $\gamma \in (0, 1)$:
$$w_m \leftarrow \gamma\, w_m, \qquad W_{\text{eff}} = \sum_{m=1}^{M_h} w_m \le W_{\max} = \frac{\Delta T}{1 - \gamma}$$
- **Stability of deep habits:** Recurring persona attractors are revisited every cycle
  ($w_m \leftarrow \gamma w_m + \Delta n_m$), converging to a high, stable equilibrium weight.
- **Plasticity without ossification:** Transient topics fade smoothly instead of being frozen
  forever behind millions of older counts.
- **Optional pinned anchor:** Because weighted measures are additive ($\mu_h = \mu_{\text{anchor}} + \mu_{\text{life}}$),
  a small immutable anchor set can keep fixed weights alongside the decaying lifetime measure.

### 3.2 `log_scale` anchored to effective mass $W_{\text{eff}}$, not raw age $T$
Inkling-2-Mini scales full-attention queries by `1 + α · ln(max(pos, floor))` to counteract entropy
growth with context length. If `pos` increments to $10^7$ while total retained mass is capped at
$W_{\max} \sim 64\text{K}..256\text{K}$, `log_scale(pos)` over-sharpens queries relative to the
denominator $1 + \sum_m w_m \exp(q^\top k_m - s_h(q))$. Anchoring `log_scale` to effective mass
$W_{\text{eff}}$ (plus active working tokens) makes the attention temperature and sink balance
**time-translation invariant** across arbitrary lifetimes.

### 3.3 Ephemeral scratchpad discipline (`forget()` before consolidation)
An agent's raw tool outputs (Bluesky feeds, thread JSON, search dumps, compiler logs) are
ephemeral perception, not self-state. Evicting tool-read spans via `forget()` after the agent acts
ensures:
- Third-party voices do not outvote the agent's own distribution in $\mu_h$.
- Memory is spent only on the agent's own trajectory and salient interactions, while raw archives
  remain queryable verbatim via external tools.

### 3.4 Protecting rare high-leverage memories (`attn_sink_proj` margin vs frequency)
There is a structural tension between the dense statistical backbone (high $w_m$ recurring modes)
and rare, low-mass, sharp defining memories ($w_m \approx 1$, e.g., a formative event or a specific
person's dynamic). Empirical measurement on `inkling2_loop` sharp queries confirms this is not a
corner case: **~43% of sharp attention mass (up to ~69% at p90) lands on rare atoms (`w_m <= 3`),
~49% on medium atoms (`3 < w_m < 50`), and only ~8% on high-frequency dense atoms (`w_m >= 50`)**:
- **Never prune by raw count $w_m$ alone:** frequency pruning destroys nearly half of sharp
  associative attention while keeping high-frequency filler.
- **Gate retention by peak observed sink margin:** track one scalar per atom during live decode,
  $$a_m = \max_{t} \bigl(q_t^\top k_m + \ln w_m - s_h(q_t)\bigr)$$
  (decayed gently with age). Atoms with $a_m \gg 0$ actively beat the dynamic sink `attn_sink_proj`
  and stay sharp as dedicated atoms; atoms with $a_m \ll 0$ contribute negligible attention mass and
  either merge with their closest neighbor under relaxed $\varepsilon$ or fold smoothly into the
  `K = 64` `ProtoMem` statistical tail so total mass is conserved rather than hard-dropped.

---

## 4. Storage, Indexing, and Engine Integration

An adaptive `e-means` coreset composes directly with `erisinky`'s existing primitives:

1. **Per-head heterogeneous sizing:** Each of the 64 `(slot, kv_head)` streams maintains its own
   atom count $M_h(T)$ according to its intrinsic entropy (stereotyped heads stay at a few hundred
   atoms; rich associative heads grow as needed).
2. **Online admission via Platonic E8:** Reuse the `96 B` Platonic E8 key descriptor
   ([sparse-attention.md](sparse-attention.md)) for both online nearest-atom lookup during
   consolidation (avoiding $O(M_h)$ brute-force scans) and decode-time top-$k$ atom retrieval.
3. **Unified decode path:** During decode, each full-attention head attends over:
   `[active SWA/recent working KV | top-k retrieved coreset atoms (with ln w_m bias) | K=64 ProtoMem tail]`
   via the exact same online-softmax merge already wired into `k_attn_paged_*`.
4. **Compact footprint:** Storing atoms in 4-bit KIVI-style quantized `(k, v)` plus FP16 `(ln w_m, a_m)`
   uses roughly the same bytes per atom as a single `kivi72` token (~`144 B` per `(slot, head)`
   atom, or `~9 KiB` across all 8 full slots if every head kept an atom). When redundancy folds
   `1M+` raw tokens into `16K–64K` distinct atoms across heads, per-sequence memory stays in the
   hundreds of MiB (and grows sublinearly with novel concepts) instead of multi-GiB linear KV.
5. **Portable persistence:** Extends `.ipm` (`ProtoModule` in `src/proto_mem.rs`) from fixed
   `K = 64` atoms per head to variable `M_h` atoms per head plus per-atom `(ln w_m, a_m)` metadata,
   keeping zero-copy mount/unmount per sequence on `serve-paged`.

---

## 5. Remaining Validation Gates Before Kernel Implementation

Sections 2–3 already incorporate NumPy priors on `inkling2_loop` `kivi72` dumps for covering-number
exponents, `+ln(w_m)` necessity, directional cosine + `V`-cosine merge guards, and rare-atom sharp
attention share. Three end-to-end questions remain before writing GPU coreset kernels:

1. **Multi-turn persona trace measurement:** Measure $M_h(T)$ and downstream logit KLD on a real
   multi-day conversational/agent persona transcript (after ephemeral tool-output `forget()`), not
   only prose haystack and OS code.
2. **Sink & `log_scale(W_eff)` invariance:** Verify KLD stability under simulated `1M+` virtual
   tokens with recency decay $\gamma$ and steady-state mass cap $W_{\max}$ vs unnormalized counts.
3. **Behavioral stability A/B:** Compare multi-turn persona consistency (voice, stated preferences,
   cross-turn recall of habits) of an adaptive `ε`-net coreset + ephemeral tool eviction against
   full-context verbatim KV and against fixed `K = 64` `ProtoMem`-only (`INK_PROTO_ONLY=1`).
