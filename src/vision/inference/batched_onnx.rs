use std::path::Path;

use ndarray::{Array, Axis, IxDyn};

use super::base::{InferenceError, InferenceModel};
use super::onnx::OnnxInferenceModel;

/// A batched ONNX inference model for `ReID` / `OSNet`-style models.
///
/// Mirrors `BatchedHailoInferenceModel` from `robot/vision/inference/osnet.py` but uses
/// `OnnxInferenceModel` as its backend instead of Hailo bindings.
///
/// The Python version pre-allocates `MAX_BINDINGS` (8) Hailo-specific binding objects and
/// processes crops in fixed-size chunks that fit within those bindings.  With ONNX Runtime
/// the same chunked approach is used: if the number of crops `N` exceeds `max_batch`, the
/// input is processed in successive sub-batches whose results are concatenated before
/// returning.  This keeps peak memory predictable on constrained hardware.
///
/// # Input shape
///
/// Expected: `(N, H, W, C)` — a batch of `N` crops, each `H × W` pixels with `C` channels.
///
/// # Output shape
///
/// Determined by the underlying ONNX model; typically `(N, embedding_dim)` for `ReID`.
pub struct BatchedOnnxInferenceModel {
    inner: OnnxInferenceModel,
    max_batch: usize,
}

impl BatchedOnnxInferenceModel {
    /// Load an ONNX model from `onnx_path` for batched inference.
    ///
    /// `max_batch` controls the maximum number of crops sent to the model in a single
    /// forward pass.  The Python reference uses 8 (`MAX_BINDINGS`); callers may raise or
    /// lower this based on available memory.
    ///
    /// # Errors
    /// Returns [`InferenceError::InvalidShape`] if `max_batch` is zero.
    /// Returns [`InferenceError`] if the ONNX file cannot be loaded.
    pub fn new(onnx_path: &Path, max_batch: usize) -> Result<Self, InferenceError> {
        if max_batch == 0 {
            return Err(InferenceError::InvalidShape(
                "max_batch must be greater than zero".into(),
            ));
        }
        let inner = OnnxInferenceModel::new(onnx_path)?;
        Ok(Self { inner, max_batch })
    }
}

impl InferenceModel for BatchedOnnxInferenceModel {
    /// Run inference on `N` crops.
    ///
    /// `input` must have shape `(N, H, W, C)` (dynamic dimensions).  If `N > max_batch`,
    /// the input is processed in successive chunks of up to `max_batch` crops and the
    /// results are concatenated along axis 0.
    fn infer(&mut self, input: &Array<u8, IxDyn>) -> Result<Array<f32, IxDyn>, InferenceError> {
        let ndim = input.ndim();
        if ndim < 2 {
            return Err(InferenceError::InvalidShape(format!(
                "batched input must have at least 2 dimensions, got {ndim}"
            )));
        }

        let n_crops = input.shape()[0];

        if n_crops <= self.max_batch {
            // Fast path: single forward pass.
            return self.inner.infer(input);
        }

        // Chunked path: process `max_batch` crops at a time and concatenate outputs.
        let mut chunks: Vec<Array<f32, IxDyn>> = Vec::new();

        let mut start = 0;
        while start < n_crops {
            let end = (start + self.max_batch).min(n_crops);
            let chunk = input.slice_axis(Axis(0), ndarray::Slice::from(start..end));
            let chunk_owned = chunk.to_owned().into_dyn();
            let chunk_out = self.inner.infer(&chunk_owned)?;
            chunks.push(chunk_out);
            start = end;
        }

        // Concatenate along the batch axis.
        let views: Vec<_> = chunks.iter().map(ndarray::ArrayBase::view).collect();
        ndarray::concatenate(Axis(0), &views)
            .map_err(|e| InferenceError::InvalidShape(e.to_string()))
    }

    fn close(&mut self) {
        self.inner.close();
    }
}
