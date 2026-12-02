//! Consolidated paged KV core integration suite (`tests/paged_core/`):
//! - `streams_snap_batch`: 1 shared 4-stream paged Engine verifying interleaved multi-stream
//!   isolation, snapshot/restore across SWA retirement boundaries, and 4-stream batched decode
//!   bit-exactness (plain + `--loop-cd` identity & default contrast).
//! - `bitexact`: dense vs paged single-stream decode bit-exactness (subprocess-isolated).
//! - `prefill_bitexact`: dense vs paged prefill bit-exactness (subprocess-isolated).
//!
//! Run all:    `./tools/inkdev.sh test paged_core --paged`
//! Run subset: `./tools/inkdev.sh test paged_core --paged -- streams_snap_batch`

mod bitexact;
mod prefill_bitexact;
mod streams_snap_batch;
