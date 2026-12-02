//! Consolidated disk-tier, KV persistence/replay, and sparse KV4 disk suite (`tests/disk_tier_e2e/`).
//!
//! Run subset:
//!   ./tools/inkdev.sh test disk_tier_e2e -- dense_disk
//!   ./tools/inkdev.sh test disk_tier_e2e -- paged_disk
//!   ./tools/inkdev.sh test disk_tier_e2e -- kvcache_replay
//!   ./tools/inkdev.sh test disk_tier_e2e -- kv4_sparse

mod dense_disk;
mod kv4_sparse;
mod kvcache_replay;
mod paged_disk;
