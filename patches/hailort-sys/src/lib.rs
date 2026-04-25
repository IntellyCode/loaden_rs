//! Raw FFI bindings to the HailoRT runtime library.
//!
//! These bindings are produced by `bindgen` from the vendored HailoRT 4.23
//! C header in `headers/hailo/hailort.h` (a verbatim copy of the upstream
//! `<hailo/hailort.h>` shipped with HailoRT 4.23 from the
//! [hailo-ai/hailort](https://github.com/hailo-ai/hailort) project).
//!
//! Generating the bindings at build time eliminates the hand-rolled
//! struct-layout failure mode that previously caused segfaults inside
//! `libhailort.so` when our hand-encoded struct offsets diverged from the
//! real ones.
//!
//! # Safety
//! Every `extern "C"` function declared in [`ffi`] is `unsafe`. Callers must
//! uphold all invariants described in the upstream C API documentation:
//! <https://hailo.ai/developer-zone/>
//!
//! # Linking
//! The `build.rs` script tries `pkg-config` first, then falls back to
//! searching `/usr/lib` and `/usr/local/lib` for `libhailort.so`.
//!
//! # Module layout
//! All C declarations live at the crate root (the bindgen output). The
//! [`constants`], [`enums`], [`ffi`], [`handles`], [`status`], and [`types`]
//! sub-modules re-export the same items under their original logical
//! groupings, preserving the public path layout used by older callers
//! (e.g. `hailort_sys::types::hailo_configure_params_t`).

#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals)]
#![allow(dead_code)]
#![allow(clippy::all)]

// Bindgen output: every public C declaration lives at the crate root.
include!(concat!(env!("OUT_DIR"), "/bindings.rs"));

// Compatibility shims: re-export everything under the original sub-module
// paths so existing callers (`hailort_sys::types::...`,
// `hailort_sys::ffi::...`, etc.) keep compiling without changes.
pub mod constants {
    pub use crate::*;
}
pub mod enums {
    pub use crate::*;
}
pub mod ffi {
    pub use crate::*;
}
pub mod handles {
    pub use crate::*;
}
pub mod status {
    pub use crate::*;
}
pub mod types {
    pub use crate::*;
}
