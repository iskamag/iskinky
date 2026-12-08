//! Consolidated disk-tier, KV persistence/replay, and sparse KIVI disk suite (`tests/disk_tier_e2e/`).
//!
//! Run subset:
//!   ./tools/inkdev.sh test disk_tier_e2e -- dense_disk
//!   ./tools/inkdev.sh test disk_tier_e2e -- paged_disk
//!   ./tools/inkdev.sh test disk_tier_e2e -- kvcache_replay
//!   ./tools/inkdev.sh test disk_tier_e2e -- kivi_sparse

mod dense_disk;
mod kivi_sparse;
mod kvcache_replay;
mod paged_disk;

/// `--loop-cd 1e-30` folds `z0 - 1e-30 * z1`: an fp32 no-op for normal logits, but a logit that is
/// exactly `0` comes back as `-1e-30 * z1`. Identity checks against alpha 0 therefore bound the
/// difference by this epsilon instead of comparing bits.
pub(crate) const CD_ALPHA_FLOOR_EPS: f32 = 1e-20;
