# Loop K/V sharing (`INK_LOOP_KV`)

Status: opt-in (`per_loop` is the default and unchanged). Works across dense and paged single-stream
prefill/decode, packed multi-sequence prefill, batched multi-stream decode (including shared-PID
full-attention decode), speculative verify/rollback, `--sparse-topk`, `--kv4` (hybrid WHT-KV4 full +
KV8 SWA), and `--cpu-offload` (demote/CPU-decode/promote). Dense `--kv-disk` remains refused (use
`INK_PAGED_KV=1` with `--kv-disk`).

The loop block (layers 6-17) runs three times, and `per_loop` gives every execution its own K/V
slot: 48 rows (40 sliding-window, 8 full-attention). `INK_LOOP_KV` accepts uniform pass-sharing
modes, named per-layer presets (`l02r`, `l02f`, `no_swa`), or explicit per-layer specs
(`mode@lo-hi,layer;...`).

### Per-layer K/V geometry & the L16-L17 phase transition

1-load `inkling probe` (`k`, `v` across all 36 loop executions) and 1-load `inkling loopkv-sweep`
(both chunked prefill and real single-token decode with `--loop-cd 0.35`) reveal a sharp split inside
the 12-layer loop block:

- **L06-L15 (loop body):** Pass 1's K/V is much closer to **Pass 2** (`cosK(1,2) = 0.82-0.90`,
  `cosV(1,2) = 0.73-0.89`) than to Pass 0 (`cosK(0,1) = 0.46-0.83`). Sharing Pass 1 with Pass 2
  (`p12`: Pass 1 reads Pass 2 as an early reader) cuts per-layer decode KLD by ~40-50% over `l02`
  while eliminating late-reader backup/restore. On single-cache SWA layers, **Pass 1 (`mid`)** sits
  between Pass 0 and Pass 2 and cuts decode KLD by >50% over `last` (Pass 2).
- **L16-L17 (loop-exit divergence boundary):** Pass 2 diverges sharply from Pass 0/1 (matching the
  pass-2-exclusive experts at L17 in `docs/research.md`), so `p12` / `mid` KLD spikes 2-4x on L16
  and L17. Keeping L16 on `l02` (Pass 1 reads Pass 0) and L11/L17 on `per_loop` (or L17 on `l02`
  for zero Pass-1 KV) eliminates almost the entire error spike.

| `INK_LOOP_KV` | per-layer policy (`L06..L17`) | K/V rows | late readers | notes |
|---|---|---|---|---|
| `per_loop` (default) | all `per_loop` `(0,1,2)` | 48 (40 SWA + 8 full) | 0 | bit-exact baseline |
| `l02f` (preset) | `p12@6-10,12-15;l02@16;per_loop@11,17` | 38 (30 + 8) | 1 (`L16`) | lowest KLD (-25% SWA, all 8 full kept) |
| `l02r` (preset) | `p12@6-15;l02@16,17` | 36 (30 + 6) | 2 (`L16,L17`) | 0 Pass-1 KV; strictly beats uniform `l02` |
| `no_swa` (preset) | `mid@6-10,12-15;l02@16;per_loop@11,17` | 29 (21 + 8) | 10 (`mid` P2 + `L16`) | -47.5% SWA, all 8 full kept; beats `l02` |
| `l02` | all `(0,0,2)` (P1 reads P0) | 36 (30 + 6) | 12 | uniform 2-cache, 0 Pass-1 KV |
| `p12` | all `(0,2,2)` (P1 reads P2) | 36 (30 + 6) | 0 | uniform early reader (L16-L17 spike) |
| `l12` | all `(1,1,2)` (P0 reads P1) | 36 (30 + 6) | 0 | uniform early reader |
| `l01` | all `(0,1,1)` (P2 reads P1) | 36 (30 + 6) | 12 | uniform late reader |
| `mid` | all `(1,1,1)` (P0,P2 read P1) | 24 (20 + 4) | 12 (P2) | uniform 1-cache (Pass 1 owner) |
| `last` | all `(2,2,2)` (P0,P1 read P2) | 24 (20 + 4) | 0 | HF `last_loop` shape |
| `first` | all `(0,0,0)` (P1,P2 read P0) | 24 (20 + 4) | 24 (P1,P2) | ablation baseline |

## Semantics

A cache has one **owner** pass; only the owner writes K/V rows. Every other pass of the loop is a
**reader**:

- for positions before the current prefill chunk it reads the owner's rows;
- for positions inside the current chunk it uses its **own** K/V (the kernel computes the current
  key/value and uses it for the diagonal, it just does not persist it).

This is the HF `last_loop` shape. It is deliberately chunk-dependent: the tokens of the current
chunk are always the reader's own, so a 512-token prefill and a token-by-token decode do not have to
agree at the chunk boundary. Compare modes at the same chunk size.

Everything that is not K/V stays per execution: the 3-tap conv state, `.qualia` slots, probe taps
and the speculation snapshots all keep the 48 execution-slot ids. Only the K/V row set is compacted:
a reader's execution slot aliases its owner's `(kind, row)` in `slot_kind`, so `kv_slot`,
`paged_geometry`, the page pools and the disk tier see one row, while `cs_off` stays per pass.

## Implementation

- `src/engine/mod.rs`: `LoopKv`, `kv_slot_layout` (compacts the rows and marks readers), the
  distinct `kv_n_swa`/`kv_n_full` counts used by the buffers and page pools, and `swa_ring`.
- Prefill (`layer_b`): a reader's K/V prep writes the chunk into the activation scratch
  (`b.sk`/`b.sv`) instead of the cache (for `--kv4`, 68-byte WHT-KV4 rows: 16 `uint` nibble words +
  1 `float` scale). Dense full-attention and paged layers (`ROWS_PAGED` and `ROWS_KV4`) switch the
  attention source per key at `AttnBArgs::p0_2` (`src/hip_attn.hip` / `src/hip_kv4.hip`) for both
  contiguous and listed page sets; the paged preps write the local rows with `PagedPrepArgs.flags`
  bit 1 (`k_kvprep_paged_b`, `k_kvprep_kv4_b`). Dense sliding-window readers keep the existing
  history+chunk scratch and skip the ring write-back.
- `l02` is the one mode where a reader runs **after** its owner in a prefill chunk. The owner's chunk
  is already in the dense sliding-window ring, so the ring keeps one chunk of slack
  (`Engine::swa_ring = EXT + chunk`) and the history copy still sees the intact window. `l12` and
  `last` read before the owner writes and need no slack. Paged layers need none either: the page
  table already holds window plus chunk pages.
- Decode: a reader keeps the kernel's normal "write the current row" path, so it gets its own
  diagonal; `l02` saves the owner's row at `pos` before the reader pass and restores it after
  (`loop_kv_row_bak`, dispatching `k_loopcd_kv4_paged` for `--kv4` full slots). For `l12`/`last`
  the owner runs later and overwrites the reader's transient row.
- Batched decode and packed prefill use the same transient-write rule. Batched `l02` saves one
  24-entry group per stream (`loop_kv_row_bak` with a per-stream backup group); packed `l02` saves
  the owner's chunk rows through `k_loopkv_bak_packed` / `k_loopkv_bak_kv4_packed` (the kernel maps
  the packed token index to `(seq, pos)` with the prefill's META) and restores them after the reader
  pass. The packed backup is sized to the largest packed batch seen (`packed_kv_bak`).
- Verification: a late reader writes its block's K/V rows into a per-token scratch bound at slot 6
  (fp16/kv8 or 68-byte WHT-KV4); paged attention (`k_loopkv_attn[_listed]_b` and
  `k_loopkv_attn_kv4[_listed]_b`) reads them only for its own diagonal, leaving the owner's rows at
  earlier positions in the block intact.
- CPU demotion/promotion (`--cpu-offload`): `CpuModel` carries `kv_writes` and `loop_kv`, and
  `CpuStreamState` stores the compacted `(n_swa, n_full)` pages. On reader slots (`!kv_writes[slot]`)
  and `--loop-cd` contrast tails, `attn_group_avx2` encodes the current token's diagonal into local
  stack buffers without mutating `pages_map`, so zero backup/restore is needed on CPU across fp16,
  `--kv8`, and `--kv4`.
- Memory: dense buffers and paged page blocks are sized by the distinct row counts. `l02`'s ring
  slack applies to the 30 SWA rows only; in paged mode `l02` and `l12` have the same footprint.
  `Engine::model_fingerprint` folds `loop_kv` when non-default so `l02` and `l12` disk caches (both
  30 SWA + 6 full) never alias.

## Scope

Implemented and validated: dense and paged single-stream prefill and decode, batched decode
(including shared-PID full-attention decode), packed prefill, fp16 / `--kv8` / `--kv4`, paged
`--kv-disk`, `--sparse-topk`, speculative verify with rollback (fp16 / `--kv8` / `--kv4`), and
`--cpu-offload` demotion/promotion.

Refused with a panic:

- dense `--kv-disk`: the tier assumes a one-window SWA ring. Use `INK_PAGED_KV=1` with the disk tier.
- `--spec-loop` probes: `l2t` runs under any loop-KV mode (pass 2 owns its rows);
  `loop0_to_loop2` is allowed for `l02` and `per_loop` only, because pass 0 must own its rows.

## Checks

- `tools/inkdev.sh unit`: `kv_slot_layouts_share_rows_without_sharing_state` covers the row counts,
  aliasing and owner flags.
- `tools/inkdev.sh test paged_core -- --ignored loop_kv`: fp16 (`l02`, `last`) and `--kv4`
  (`l02`, `l12`, `last`) — one-chunk parity vs `per_loop`, dense vs paged prefill, bit-identical
  single-stream paged vs packed prefill + cached KV rows + B=1 decode, and B=2 shared-prefix
  batched decode parity.
- `specdec_exact` with `INK_LOOP_KV=l02`: multi-token verify, rollback, mixed blocks, and
  `--spec-loop` exactness on both `--kv8` and `--kv4`.
- `tools/inkdev.sh test serve_e2e -- cpu_offload_promote`: GPU -> CPU -> GPU round-trip KLD/argmax
  parity and scheduler demote/promote under `per_loop`, `l02`, and `last` with `--kv4`.
- With the mode env set, the existing `prefill_bitexact` suite runs the same dense-vs-paged
  comparison across chunk sizes and prompt lengths (it is what caught the ring-wrap bug).
- `gate` (no env) must still pass in both parity modes: `per_loop` is untouched.
- Quality & per-layer ablation: `inkling loopkv-sweep -f <corpus> [-c 4096] [--kv4|--fp16-kv]`
  sweeps arbitrary per-layer plans in one model load (set `INK_SWEEP_DECODE=32` for teacher-forced
  real decode with `--loop-cd`, `INK_SWEEP_PLANS="p1|p2"` for custom sets, `--ref P` to compare
  `--kv4` end-to-end against `fp16 per_loop`). Use corpus lines longer than the prefill chunk so
  readers actually attend to cached history.
