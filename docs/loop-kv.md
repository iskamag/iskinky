# Loop K/V sharing (`INK_LOOP_KV`)

Status: experimental, opt-in. Works on the dense and paged single-stream paths, batched multi-stream
decode and packed multi-sequence prefill. The verification plumbing exists but currently segfaults;
`--kv4`, dense `--kv-disk`, CPU demotion and the `--spec-loop` probes are not implemented yet.
`per_loop` is the default and unchanged. The exact remaining work is in `HANDOFF-loop-kv.md`.

The loop block (layers 6-17) runs three times, and `per_loop` gives every execution its own K/V
slot: 48 rows (40 sliding-window, 8 full-attention). The idea here is the one from
[transformers#51161](https://github.com/huggingface/transformers/pull/51161) (`last_loop`), but with
the option to keep an intermediate pass's cache as well. Routing dumps show pass 2 is almost
uncorrelated with passes 0/1, while passes 0 and 1 are close, so keeping pass 0 (or pass 1) and pass
2 should cost less quality than keeping only the last pass.

| `INK_LOOP_KV` | caches kept | K/V rows | reader passes |
|---|---|---|---|
| `per_loop` (default) | pass 0, 1, 2 | 48 (40 SWA + 8 full) | none |
| `l02` | pass 0 and 2 | 36 (30 + 6) | pass 1 reads pass 0 |
| `l12` | pass 1 and 2 | 36 (30 + 6) | pass 0 reads pass 1 |
| `last` | pass 2 | 24 (20 + 4) | passes 0 and 1 read pass 2 |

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
  (`b.sk`/`b.sv`) instead of the cache. Dense full-attention and paged layers switch the attention
  source per key at `AttnBArgs::p0_2` (`at_stage_t` in `src/hip_attn.hip`); the paged prep writes the
  local rows with `PagedPrepArgs.flags` bit 1 (`k_kvprep_paged_b`). Dense sliding-window readers keep
  the existing history+chunk scratch and skip the ring write-back.
- `l02` is the one mode where a reader runs **after** its owner in a prefill chunk. The owner's chunk
  is already in the dense sliding-window ring, so the ring keeps one chunk of slack
  (`Engine::swa_ring = EXT + chunk`) and the history copy still sees the intact window. `l12` and
  `last` read before the owner writes and need no slack. Paged layers need none either: the page
  table already holds window plus chunk pages.
- Decode: a reader keeps the kernel's normal "write the current row" path, so it gets its own
  diagonal; `l02` saves the owner's row at `pos` before the reader pass and restores it after
  (`loop_kv_row_bak`). For `l12`/`last` the owner runs later and overwrites the reader's transient row.
- Batched decode and packed prefill use the same transient-write rule. Batched `l02` saves one
  24-entry group per stream (`loop_kv_row_bak` with a per-stream backup group); packed `l02` saves
  the owner's chunk rows through `k_loopkv_bak_packed` (the kernel maps the packed token index to
  `(seq, pos)` with the prefill's META) and restores them after the reader pass. The packed backup is
  sized to the largest packed batch seen (`packed_kv_bak`).
- Verification (WIP, currently segfaults in `specdec_exact`): a reader's packed K/V prep writes the
  owner's slots; `l02` saves/restores the owner's row for the verification block around the prep
  (`k_loopkv_bak_spans`). The dual-tail contrast is disabled for loop sharing; tail layers are not
  readers, so that disable can probably be removed (see the handoff).
- Memory: dense buffers and paged page blocks are sized by the distinct row counts. `l02`'s ring
  slack applies to the 30 SWA rows only; in paged mode `l02` and `l12` have the same footprint.

## Scope

Implemented and validated: dense and paged single-stream prefill and decode, batched decode, packed
prefill, fp16 and `--kv8`, paged `--kv-disk`, `--sparse-topk` (same reader/writer routing; not
separately measured yet). Verification plumbing is present but broken.

Refused with a panic:

- `--kv4`: full-attention rows are WHT-KV4 packed per page/slot; the local scratch path has no KV4
  row format.
- dense `--kv-disk`: the tier assumes a one-window SWA ring. Use `INK_PAGED_KV=1` with the disk tier.
- the `--spec-loop` / `l2t` dev probes: they are built around pass 2's physical slots.
- CPU demotion/promotion (`--cpu-offload`): the AVX2 decoder still assumes one K/V row per
  execution.

## Checks

- `tools/inkdev.sh unit`: `kv_slot_layouts_share_rows_without_sharing_state` covers the row counts,
  aliasing and owner flags.
- `tools/inkdev.sh test paged_core -- --ignored loop_kv`: a one-chunk prompt is bit-identical to
  `per_loop`; dense/paged prefill is bit-identical at a 512-token chunk; and packed prefill plus one
  batched decode step is bit-identical to single-stream paged prefill/decode with the same chunk
  boundaries. Runs for `l02` and `last`.
- `specdec_exact` with `INK_LOOP_KV=l02`: multi-token verify keeps the reader's row for its own
  diagonal and the owner's rows for earlier tokens in the block (a per-block scratch beside the
  pool), so verify and rollback match serial decode in the fp16/kv8 paths. `--kv4` is still refused.
- With the mode env set, the existing `prefill_bitexact` suite runs the same dense-vs-paged
  comparison across chunk sizes and prompt lengths (it is what caught the ring-wrap bug).
- `gate` (no env) must still pass in both parity modes: `per_loop` is untouched.
- Quality: `inkling kld -f <corpus> -c 4096 --ref <base>` with and without `INK_LOOP_KV`; use corpus
  lines longer than the prefill chunk so the readers actually see history.
