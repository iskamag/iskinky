//! One process, two kernel shared objects: the fp16 build and the `-DKV8` build export the same
//! symbol names, so a suite that loads an engine per test opens the second library while the first
//! is still mapped. Both must be opened `RTLD_LOCAL`: the HIP fatbin registration symbols are
//! global, and a `RTLD_GLOBAL` second load binds its constructor to the first library's segments,
//! leaving its own code objects unregistered (`hipGetFuncBySymbol` -> `invalid device function`).
//!
//!   cargo test --release --test misc_kernels -- --ignored --nocapture dual_so

use inkling::hip::{kernels_manifest, Gpu};

#[test]
#[ignore]
fn fp16_and_kv8_libraries_resolve_in_one_process() {
    // Constructor resolves every kernel of the manifest, so opening both is most of the check; the
    // explicit lookups after it cover names a second `pso` call would hit from the cache.
    let fp16 = Gpu::new("", kernels_manifest());
    let kv8 = Gpu::new_kv8("", kernels_manifest(), true);
    let mut n = 0usize;
    for name in ["k_embed", "k_attn", "k_mv_vhead_b", "k_loopcd_kv"] {
        fp16.pso(name);
        kv8.pso(name);
        n += 1;
    }
    println!("[dual_so] fp16 + kv8 libraries resolved side by side ({n} kernels re-checked)");
}
