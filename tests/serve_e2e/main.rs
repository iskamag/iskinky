//! Consolidated serving, vision, SCR, `.ikv`/swarm cache, and CPU-offload suite (`tests/serve_e2e/`).
//!
//! Run subset (recommended, 1 engine per test):
//!   ./tools/inkdev.sh test serve_e2e -- production_stack
//!   ./tools/inkdev.sh test serve_e2e -- paged_serve_kv4
//!   ./tools/inkdev.sh test serve_e2e -- vision_scr_paged
//!   ./tools/inkdev.sh test serve_e2e -- scr_reloc
//!   ./tools/inkdev.sh test serve_e2e -- ikv_swarm_cache
//!   ./tools/inkdev.sh test serve_e2e -- paged_serve
//!   ./tools/inkdev.sh test serve_e2e -- cpu_offload_promote

mod cpu_offload_promote;
mod ikv_swarm_cache;
mod paged_serve;
mod paged_serve_kv4;
mod production_stack;
mod scr_reloc;
mod vision_scr_paged;

/// Pin the reference kernel geometry for a bit-exact cross-path comparison, restoring the previous
/// mode on drop. The default decode kernels are faster per-shape variants, so they already move
/// greedy tokens relative to the reference geometry (the repo validates bit-exactness under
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
