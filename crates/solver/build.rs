use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-env-changed=CARGO_CFG_TARGET_OS");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    let bridge = "src/preflop/joint_allin/metal_bridge.m";
    let shader = "src/preflop/joint_allin/paired.metal";
    println!("cargo:rerun-if-changed={bridge}");
    println!("cargo:rerun-if-changed={shader}");

    let obj = out.join("joint_allin_metal.o");
    let status = Command::new("xcrun")
        .args(["clang", "-O3", "-fobjc-arc", "-c", bridge, "-o"])
        .arg(&obj)
        .status()
        .expect("macOS Command Line Tools (xcrun clang) required to build Metal bridge");
    assert!(status.success(), "xcrun clang failed compiling {bridge}");

    let lib = out.join("libjoint_allin_metal.a");
    let status = Command::new("ar")
        .arg("rcs")
        .arg(&lib)
        .arg(&obj)
        .status()
        .expect("ar required to archive Metal bridge");
    assert!(status.success(), "ar failed archiving {}", lib.display());

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=joint_allin_metal");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
}
