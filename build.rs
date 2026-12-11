//! Compile the HIP kernels (generated from the Metal sources by hip/gen.py) into shared objects and
//! hand their paths to the binary, which resolves the kernels with hipGetFuncBySymbol.
//!
//! Two .so's come from the same translation unit: the default fp16 K/V cache and, with `-DKV8`, the
//! 8-bit cache (`--kv8`). The engine picks one at load; the fp16 build is unchanged.
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::process::Command;

const HIP_INPUTS: &[&str] = &[
    "src/kernels.hip",
    "hip/msl_compat.h",
    "src/hip_gemm.hip",
    "src/hip_dec.hip",
    "src/hip_attn.hip",
    "src/hip_paged.hip",
    "src/hip_serve.hip",
    "src/hip_stats.hip",
    "src/hip_kivi.hip",
    "src/hip_e8.hip",
    "src/hip_spec.hip",
    "src/hip_dspark.hip",
    "src/hip_prefill.hip",
];

fn hip_inputs_hash(arch: &str) -> u64 {
    let mut h = DefaultHasher::new();
    arch.hash(&mut h);
    for p in HIP_INPUTS {
        p.hash(&mut h);
        if let Ok(bytes) = std::fs::read(p) {
            bytes.hash(&mut h);
        }
    }
    h.finish()
}

fn build_kernels(so: &str, kv8: bool, arch: &str, rocm: &str) {
    let rocm_inc = format!("{rocm}/include");
    let rocm_lib = format!("{rocm}/lib");
    let rpath = format!("-Wl,-rpath,{rocm_lib}");
    let mut cmd = Command::new(std::env::var("HIPCC").unwrap_or_else(|_| "hipcc".into()));
    cmd.arg(format!("--offload-arch={arch}"))
        .args(["-O3", "-shared", "-fPIC", "-I", "hip", "-I", &rocm_inc]);
    if kv8 { cmd.arg("-DKV8"); }
    cmd.args(["-L", &rocm_lib, "-lrocblas", &rpath])
        .arg("src/hip_prefill.hip").args(["-o", so]);
    println!("cargo:warning=building HIP kernels for {arch}{}", if kv8 { " (kv8)" } else { "" });
    let st = cmd.status().expect("hipcc not found (set HIPCC or run inside the rocm image)");
    assert!(st.success(), "hipcc failed to build the kernels");
}

fn main() {
    for p in HIP_INPUTS {
        println!("cargo:rerun-if-changed={p}");
    }
    println!("cargo:rerun-if-changed=src/stb_image.h");
    println!("cargo:rerun-if-changed=src/stb_image_wrap.c");
    println!("cargo:rerun-if-env-changed=INK_GPU_ARCH");
    println!("cargo:rerun-if-env-changed=HIPCC");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    let rocm = std::env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into());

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

    // Content-addressed cache under target/hip_cache so `build`, `test --lib`, and `test --test *`
    // share the exact same compiled `.so`s without redundant 30s hipcc invocations!
    let arch = std::env::var("INK_GPU_ARCH").unwrap_or_else(|_| "gfx1030".into());
    let hash = hip_inputs_hash(&arch);
    let cache_dir = std::env::var_os("CARGO_TARGET_DIR")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            Path::new(&out)
                .ancestors()
                .find(|p| p.file_name().and_then(|n| n.to_str()) == Some("target"))
                .map(|p| p.to_path_buf())
        })
        .unwrap_or_else(|| Path::new(&out).to_path_buf())
        .join("hip_cache");
    let _ = std::fs::create_dir_all(&cache_dir);
    let so = cache_dir.join(format!("libinkling_kernels_{arch}_{hash:016x}.so"));
    let so8 = cache_dir.join(format!("libinkling_kernels_kv8_{arch}_{hash:016x}.so"));
    let so_s = so.to_string_lossy().into_owned();
    let so8_s = so8.to_string_lossy().into_owned();

    let need_fp16 = !so.exists();
    let need_kv8 = !so8.exists();
    if need_fp16 && need_kv8 {
        let so_tmp = format!("{so_s}.tmp.{}", std::process::id());
        let so8_tmp = format!("{so8_s}.tmp.{}", std::process::id());
        let a1 = arch.clone();
        let a2 = arch.clone();
        let r1 = rocm.clone();
        let r2 = rocm.clone();
        let t1 = std::thread::spawn(move || build_kernels(&so_tmp, false, &a1, &r1));
        let t2 = std::thread::spawn(move || build_kernels(&so8_tmp, true, &a2, &r2));
        t1.join().expect("fp16 hipcc panicked");
        t2.join().expect("kv8 hipcc panicked");
        std::fs::rename(format!("{so_s}.tmp.{}", std::process::id()), &so).unwrap();
        std::fs::rename(format!("{so8_s}.tmp.{}", std::process::id()), &so8).unwrap();
    } else {
        if need_fp16 {
            let tmp = format!("{so_s}.tmp.{}", std::process::id());
            build_kernels(&tmp, false, &arch, &rocm);
            std::fs::rename(&tmp, &so).unwrap();
        }
        if need_kv8 {
            let tmp = format!("{so8_s}.tmp.{}", std::process::id());
            build_kernels(&tmp, true, &arch, &rocm);
            std::fs::rename(&tmp, &so8).unwrap();
        }
    }
    println!("cargo:rustc-env=INK_KERNELS_SO={so_s}");
    println!("cargo:rustc-env=INK_KERNELS_KV8_SO={so8_s}");
    // link the HIP runtime and load it at run time without LD_LIBRARY_PATH gymnastics
    println!("cargo:rustc-link-search=native={rocm}/lib");
    println!("cargo:rustc-link-lib=dylib=rocblas");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{rocm}/lib");
}
