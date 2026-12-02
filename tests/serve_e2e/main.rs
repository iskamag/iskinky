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
