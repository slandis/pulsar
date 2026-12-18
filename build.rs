//! Compiles the HIP kernels for gfx900 and links the HIP runtime.
//! HIPCC (default: hipcc) and VEGA_ARCH (default: gfx900) can be set in the environment.
use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-env-changed=HIPCC");
    println!("cargo:rerun-if-env-changed=VEGA_ARCH");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join("engine.co");
    let hipcc = env::var("HIPCC").unwrap_or_else(|_| "hipcc".into());
    let arch = env::var("VEGA_ARCH").unwrap_or_else(|_| "gfx900".into());
    let st = Command::new(&hipcc)
        .args(["--genco", "-O3", "-std=c++17", "-ffp-contract=fast"])
        .arg(format!("--offload-arch={arch}"))
        .arg("kernels/engine.hip")
        .arg("-o")
        .arg(&out)
        .status()
        .unwrap_or_else(|e| panic!("cannot run {hipcc}: {e} (install hipcc, or set HIPCC)"));
    assert!(st.success(), "{hipcc} could not compile kernels/engine.hip");
    for d in ["/opt/rocm/lib", "/usr/lib/x86_64-linux-gnu"] {
        if std::path::Path::new(d).join("libamdhip64.so").exists() {
            println!("cargo:rustc-link-search=native={d}");
        }
    }
    println!("cargo:rustc-link-lib=dylib=amdhip64");
}
