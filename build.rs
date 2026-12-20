//! Compiles the HIP kernels for gfx900 and links the HIP runtime.
//! HIPCC (default: hipcc) and PULSAR_ARCH (default: gfx900) can be set in the environment.
use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-env-changed=HIPCC");
    println!("cargo:rerun-if-env-changed=PULSAR_ARCH");
    let dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let hipcc = env::var("HIPCC").unwrap_or_else(|_| "hipcc".into());
    let arch = env::var("PULSAR_ARCH").unwrap_or_else(|_| "gfx900".into());
    // once for each model's sizes (kernels/common.h), side by side
    let jobs = [("engine.co", None), ("engine_flash.co", Some("-DFLASH"))].map(|(out, define)| {
        Command::new(&hipcc)
            .args(["--genco", "-O3", "-std=c++17", "-ffp-contract=fast"])
            .arg(format!("--offload-arch={arch}"))
            .args(define)
            .arg("kernels/engine.hip")
            .arg("-o")
            .arg(dir.join(out))
            .spawn()
            .unwrap_or_else(|e| panic!("cannot run {hipcc}: {e} (install hipcc, or set HIPCC)"))
    });
    for mut j in jobs {
        assert!(j.wait().expect("waiting for hipcc").success(), "{hipcc} could not compile kernels/engine.hip");
    }
    for d in ["/opt/rocm/lib", "/usr/lib/x86_64-linux-gnu"] {
        if std::path::Path::new(d).join("libamdhip64.so").exists() {
            println!("cargo:rustc-link-search=native={d}");
        }
    }
    println!("cargo:rustc-link-lib=dylib=amdhip64");
}
