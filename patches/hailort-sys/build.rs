//! Build script for `hailort-sys`.
//!
//! 1. Tells the linker how to find `libhailort.so` (via pkg-config first, then
//!    standard install paths).
//! 2. Runs `bindgen` against the vendored HailoRT 4.23 C headers in
//!    `headers/hailo/hailort.h` to produce `bindings.rs` in `OUT_DIR`.
//!
//! Vendoring the headers makes the build reproducible across machines and
//! eliminates the hand-rolled struct-layout failure mode that previously
//! caused segfaults inside `libhailort.so` when our struct offsets diverged
//! from the real ones.

use std::env;
use std::path::PathBuf;

fn main() {
    // --- Linking ------------------------------------------------------------
    // Try pkg-config first. If hailort provides a .pc file this handles
    // include paths, link flags, and rpath automatically.
    if pkg_config::probe_library("hailort").is_err() {
        // Fall back to the standard installation paths used by the Hailo .deb
        // package on Raspberry Pi OS / Ubuntu.
        println!("cargo:rustc-link-search=/usr/lib");
        println!("cargo:rustc-link-search=/usr/local/lib");
        println!("cargo:rustc-link-lib=hailort");
    }

    // --- Bindgen ------------------------------------------------------------
    let header = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("headers")
        .join("hailo")
        .join("hailort.h");
    println!("cargo:rerun-if-changed={}", header.display());
    println!(
        "cargo:rerun-if-changed={}",
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("headers")
            .join("hailo")
            .join("platform.h")
            .display()
    );

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let bindings = bindgen::Builder::default()
        .header(header.to_string_lossy())
        .clang_arg("-I")
        .clang_arg(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("headers")
                .to_string_lossy()
                .into_owned(),
        )
        // Allowlist the entire HailoRT C surface area.
        .allowlist_function("hailo_.*")
        .allowlist_type("hailo_.*")
        .allowlist_var("HAILO_.*")
        .allowlist_var("MAX_NUMBER_OF_PLANES")
        .allowlist_var("NUMBER_OF_PLANES_NV12_NV21")
        .allowlist_var("NUMBER_OF_PLANES_I420")
        // Use Rust-style enums for type aliases (so unknown values from C
        // don't trigger UB).
        // Use plain consts so existing call-sites keep working (they reference
        // the constants as free items, not as module-qualified values).
        .default_enum_style(bindgen::EnumVariation::Consts)
        // Layout assertions act as a safety net.
        .layout_tests(true)
        .derive_default(false)
        .derive_debug(true)
        .derive_copy(true)
        .prepend_enum_name(false)
        .generate()
        .expect("bindgen failed to generate HailoRT bindings");

    bindings
        .write_to_file(out_dir.join("bindings.rs"))
        .expect("failed to write bindings.rs");
}
