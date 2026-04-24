//! Vision inference layer — portable ONNX Runtime backend.
//!
//! Replaces the Hailo 8 accelerator-specific implementation from
//! `robot/vision/inference/` with a CPU-capable ONNX Runtime backend using the
//! [`ort`] crate.  A feature-gated Hailo provider could be added in a future PR
//! (see `src/hardware/modules/hailo.rs` for the existing `VDevice` / `FakeVDevice`
//! stubs) — those stubs are intentionally untouched and are not wired into the
//! vision pipeline at this time.

mod base;
mod batched_onnx;
mod onnx;

pub use self::base::{InferenceError, InferenceModel};
pub use self::batched_onnx::BatchedOnnxInferenceModel;
pub use self::onnx::OnnxInferenceModel;
