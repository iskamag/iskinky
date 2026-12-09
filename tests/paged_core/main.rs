//! Consolidated paged KV core integration suite (`tests/paged_core/`):
//! - `streams_snap_batch`: 1 shared 4-stream paged Engine verifying interleaved multi-stream
//!   isolation, snapshot/restore across SWA retirement boundaries, and 4-stream batched decode
//!   bit-exactness (plain + `--loop-cd` identity & default contrast).
//! - `bitexact`: dense vs paged single-stream decode bit-exactness (subprocess-isolated).
//! - `prefill_bitexact`: dense vs paged prefill bit-exactness (subprocess-isolated).
//! - `loop_kv`: `INK_LOOP_KV` reader passes are invariant to prefill chunking (subprocess-isolated).
//! - `e8_desc`: baked `.ikv` `PageE8Desc` records == GPU page summary, mount == raw prefill logits,
//!   and sparse-decode KLD vs exact attention.
//! - `prefill_page_set`: the prefill's page-set reader: identity list == contiguous range (single and
//!   packed), `forget` leaves pages unmapped and the next prefill reads the set.
//! - `batch_page_set`: the batched decode's page-set reader: a stream whose context no longer covers
//!   its position range (after `forget`) reads the pages that exist beside a contiguous stream, and
//!   `--sparse-topk` selection is bit-identical to the serial decode.
//!
//! Run all:    `./tools/inkdev.sh test paged_core --paged`
//! Run subset: `./tools/inkdev.sh test paged_core --paged -- streams_snap_batch`

mod batch_page_set;
mod bitexact;
mod e8_desc;
mod fold_ab;
mod fold_attn_ab;
mod fold_oracle;
mod loop_kv;
mod prefill_bitexact;
mod prefill_page_set;
mod streams_snap_batch;

/// Pin the reference kernel geometry for a bit-exact single-vs-batched comparison, restoring the
/// previous mode on drop. The default batched kernels are faster per-shape variants, so they are
/// not bit-identical to the single-stream path (the repo validates bit-exactness under
/// `INK_STRICT_PARITY=1`). Run the suite with `--test-threads=1` (as `tools/inkdev.sh` does).
pub(crate) struct StrictParity(bool);

impl StrictParity {
    pub(crate) fn on() -> Self {
        let prev = inkling::engine::strict_parity();
        inkling::engine::set_strict_parity(true);
        StrictParity(prev)
    }
}

impl Drop for StrictParity {
    fn drop(&mut self) {
        inkling::engine::set_strict_parity(self.0);
    }
}
