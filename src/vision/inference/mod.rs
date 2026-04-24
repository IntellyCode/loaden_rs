//! Vision inference layer — portable ONNX Runtime backend plus optional Hailo 8 NPU backend.
//!
//! The ONNX backend works on any CPU-capable host.  The `hardware-hailo` feature adds
//! `HailoInferenceModel` and `BatchedHailoInferenceModel` which use the `hailort-sys`
//! FFI crate to drive a Hailo 8 accelerator through the installed `libhailort.so`.

mod base;
mod batched_onnx;
mod onnx;

#[cfg(feature = "hardware-hailo")]
mod hailo;
#[cfg(feature = "hardware-hailo")]
mod batched_hailo;

pub use self::base::{InferenceError, InferenceModel};
pub use self::batched_onnx::BatchedOnnxInferenceModel;
pub use self::onnx::OnnxInferenceModel;

#[cfg(feature = "hardware-hailo")]
pub use self::hailo::HailoInferenceModel;
#[cfg(feature = "hardware-hailo")]
pub use self::batched_hailo::BatchedHailoInferenceModel;
