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
    /// Maps to `hailo_status` C enum.
    #[cfg(all(not(feature = "simulate"), target_os = "linux"))]
    #[error("HailoRT status {0}")]
    Hailo(i32),
}

/// Base trait for all inference models; mirrors Python's `InferenceModel` ABC.
pub trait InferenceModel {
    /// Run inference on a `u8` input tensor; returns `f32` model outputs.
    ///
    /// # Errors
    /// Returns [`InferenceError`] if inference fails or the model has been closed.
    fn infer(&mut self, input: &Array<u8, IxDyn>) -> Result<Array<f32, IxDyn>, InferenceError>;

    /// Run inference on a raw byte slice, bypassing any intermediate `Array` wrapper.
    ///
    /// The default implementation wraps `input` into an `Array` and delegates to `infer`.
    /// Hailo and other hardware implementations override this to skip the copy.
    ///
    /// # Errors
    /// Returns [`InferenceError`] if inference fails or the model has been closed.
    fn infer_bytes(&mut self, input: &[u8], input_shape: &[usize]) -> Result<Array<f32, IxDyn>, InferenceError> {
        let arr = Array::from_shape_vec(IxDyn(input_shape), input.to_vec())
            .map_err(|e| InferenceError::InvalidShape(e.to_string()))?;
        self.infer(&arr)
    }

    /// Release model resources. Subsequent `infer` calls return `Err(InferenceError::Closed)`.
    fn close(&mut self);
}
