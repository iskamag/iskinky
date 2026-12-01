//! Compile the HIP kernels (generated from the Metal sources by hip/gen.py) into shared objects and
//! hand their paths to the binary, which resolves the kernels with hipGetFuncBySymbol.
//!
//! Two .so's come from the same translation unit: the default fp16 K/V cache and, with `-DKV8`, the
//! 8-bit cache (`--kv8`). The engine picks one at load; the fp16 build is unchanged.
use std::process::Command;

fn build_kernels(so: &str, kv8: bool) {
    let arch = std::env::var("INK_GPU_ARCH").unwrap_or_else(|_| "gfx1030".into());
    let mut cmd = Command::new(std::env::var("HIPCC").unwrap_or_else(|_| "hipcc".into()));
    cmd.arg(format!("--offload-arch={arch}"))
        .args(["-O3", "-shared", "-fPIC", "-I", "hip", "-I", "/opt/rocm/include"]);
    if kv8 { cmd.arg("-DKV8"); }
    cmd.args(["-L", "/opt/rocm/lib", "-lrocblas", "-Wl,-rpath,/opt/rocm/lib"])
        .arg("src/hip_prefill.hip").args(["-o", so]);
    println!("cargo:warning=building HIP kernels for {arch}{}", if kv8 { " (kv8)" } else { "" });
    let st = cmd.status().expect("hipcc not found (set HIPCC or run inside the rocm image)");
    assert!(st.success(), "hipcc failed to build the kernels");
}

fn main() {
    println!("cargo:rerun-if-changed=src/kernels.hip");
    println!("cargo:rerun-if-changed=hip/msl_compat.h");
    println!("cargo:rerun-if-changed=src/hip_gemm.hip");
    // hip_dec.hip is #included by the generated kernels.hip: without this line, editing only
    // hip_dec.hip leaves the stale .so in place and the change silently does nothing.
    println!("cargo:rerun-if-changed=src/hip_dec.hip");
    // same for the hand-written prefill attention (k_attn_b -> k_attn_b_h), see hip/gen.py hook_attn
    println!("cargo:rerun-if-changed=src/hip_attn.hip");
    // paged K/V kernels (k_attn_paged_d, ingest), included by src/hip_gemm.hip
    println!("cargo:rerun-if-changed=src/hip_paged.hip");
    // multi-stream serving kernels (packed prefill + GPU sampling), included by src/hip_paged.hip
    println!("cargo:rerun-if-changed=src/hip_serve.hip");
    // hybrid WHT-KV4 full-attention + Quest paged sparse kernels, included by src/hip_paged.hip
    println!("cargo:rerun-if-changed=src/hip_kv4.hip");
    println!("cargo:rerun-if-changed=src/hip_spec.hip");
    println!("cargo:rerun-if-changed=src/hip_dspark.hip");
    println!("cargo:rerun-if-changed=src/stb_image.h");
    println!("cargo:rerun-if-changed=src/stb_image_wrap.c");
    // hip_prefill.hip is the translation unit actually compiled; without this line an edit to it (and to
    // anything the other .hip files do not include) leaves a stale .so that silently does nothing.
    println!("cargo:rerun-if-changed=src/hip_prefill.hip");
    let out = std::env::var("OUT_DIR").unwrap();
    // Compile tiny zero-dependency stb_image wrapper for multimodal PNG/JPEG/BMP/GIF decoding on CPU.
    let stbi_obj = format!("{out}/stb_image_wrap.o");
    let stbi_lib = format!("{out}/libstb_image_wrap.a");
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".into());
    let st = Command::new(&cc)
        .args(["-O3", "-fPIC", "-c", "src/stb_image_wrap.c", "-o", &stbi_obj])
        .status()
        .expect("cc not found to compile stb_image_wrap.c");
    assert!(st.success(), "cc failed on stb_image_wrap.c");
    let st = Command::new("ar")
        .args(["rcs", &stbi_lib, &stbi_obj])
        .status()
        .expect("ar not found");
    assert!(st.success(), "ar failed on libstb_image_wrap.a");
    println!("cargo:rustc-link-search=native={out}");
    println!("cargo:rustc-link-lib=static=stb_image_wrap");
    let so = format!("{out}/libinkling_kernels.so");
    let so8 = format!("{out}/libinkling_kernels_kv8.so");
    build_kernels(&so, false);
    build_kernels(&so8, true);
    println!("cargo:rustc-env=INK_KERNELS_SO={so}");
    println!("cargo:rustc-env=INK_KERNELS_KV8_SO={so8}");
    // link the HIP runtime and load it at run time without LD_LIBRARY_PATH gymnastics
    println!("cargo:rustc-link-search=native=/opt/rocm/lib");
    println!("cargo:rustc-link-lib=dylib=rocblas");
    println!("cargo:rustc-link-arg=-Wl,-rpath,/opt/rocm/lib");
}
