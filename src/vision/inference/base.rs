use ndarray::{Array, IxDyn};
use thiserror::Error;

/// Errors that can occur during inference.
#[derive(Debug, Error)]
pub enum InferenceError {
    #[cfg(feature = "simulate")]
    #[error("ORT error: {0}")]
    OrtError(#[from] ort::Error),
    #[error("Invalid input shape: {0}")]
    InvalidShape(String),
    #[error("Model is closed")]
    Closed,
    /// HailoRT non-success status code (maps to `hailo_status` C enum).
    #[cfg(all(not(feature = "simulate"), target_os = "linux"))]
    #[error("HailoRT status {0}")]
    Hailo(i32),
}

/// Base trait for all inference models.
///
/// Mirrors Python's `InferenceModel` abstract base class from `robot/vision/inference/base.py`.
/// Input tensors are always `u8` (raw pixel data); outputs are `f32` (logits, embeddings, etc.).
pub trait InferenceModel {
    /// Run inference on an input tensor of any shape and return raw model outputs.
    ///
    /// # Errors
    /// Returns [`InferenceError`] if inference fails or the model has been closed.
    fn infer(&mut self, input: &Array<u8, IxDyn>) -> Result<Array<f32, IxDyn>, InferenceError>;

    /// Release model resources.  Subsequent calls to `infer` return `Err(InferenceError::Closed)`.
    fn close(&mut self);
}
