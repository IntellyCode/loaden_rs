//! Vision inference layer — ONNX Runtime backend (simulate mode) plus Hailo 8 NPU backend (real hardware on Linux).
//!
//! The ONNX backend works on any CPU-capable host and is compiled when the `simulate` feature is
//! active (the default).  Real hardware mode (`--no-default-features` on Linux) compiles in
//! `HailoInferenceModel` and `BatchedHailoInferenceModel` which use the `hailort-sys` FFI crate
//! to drive a Hailo 8 accelerator through the installed `libhailort.so`.

mod base;
#[cfg(feature = "simulate")]
mod batched_onnx;
#[cfg(feature = "simulate")]
mod onnx;

#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
mod hailo;
#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
mod batched_hailo;

pub use self::base::{InferenceError, InferenceModel};
#[cfg(feature = "simulate")]
pub use self::batched_onnx::BatchedOnnxInferenceModel;
#[cfg(feature = "simulate")]
pub use self::onnx::OnnxInferenceModel;

#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
pub use self::hailo::HailoInferenceModel;
#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
pub use self::batched_hailo::BatchedHailoInferenceModel;
