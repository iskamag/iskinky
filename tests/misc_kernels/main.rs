//! Consolidated auxiliary kernel, CPU MoE, KV8 quality, and devtools suite (`tests/misc_kernels/`).
//!
//! Run subset:
//!   ./tools/inkdev.sh test misc_kernels -- cpu_moe_iq4
//!   ./tools/inkdev.sh test misc_kernels -- devtools_kv
//!   ./tools/inkdev.sh test misc_kernels -- kv8_quality
//!   ./tools/inkdev.sh test misc_kernels -- kvrec_kernel
//!   ./tools/inkdev.sh test misc_kernels -- dual_so

mod cpu_moe_iq4;
mod devtools_kv;
mod dual_so;
mod kv8_quality;
mod kvrec_kernel;
