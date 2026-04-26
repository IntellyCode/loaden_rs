use std::path::Path;

use ndarray::{Array, Axis, IxDyn};

use super::base::{InferenceError, InferenceModel};
use super::onnx::OnnxInferenceModel;

/// Batched ONNX inference for ReID / OSNet-style models.
///
/// Input: `(N, H, W, C)`. Output: `(N, embedding_dim)`.
/// If `N > max_batch`, the input is processed in successive sub-batches and concatenated.
pub struct BatchedOnnxInferenceModel {
    inner: OnnxInferenceModel,
    max_batch: usize,
}

impl BatchedOnnxInferenceModel {
    /// Load an ONNX model for batched inference with a given `max_batch` size.
    ///
    /// # Errors
    /// `InferenceError::InvalidShape` if `max_batch == 0`; `InferenceError` if ONNX load fails.
    pub fn new(onnx_path: &Path, max_batch: usize) -> Result<Self, InferenceError> {
        if max_batch == 0 {
            return Err(InferenceError::InvalidShape("max_batch must be greater than zero".into()));
        }
        Ok(Self { inner: OnnxInferenceModel::new(onnx_path)?, max_batch })
    }
}

impl InferenceModel for BatchedOnnxInferenceModel {
    /// Run inference on `N` crops; if `N > max_batch`, processed in chunks concatenated on axis 0.
    fn infer(&mut self, input: &Array<u8, IxDyn>) -> Result<Array<f32, IxDyn>, InferenceError> {
        if input.ndim() < 2 {
            return Err(InferenceError::InvalidShape(format!(
                "batched input must have at least 2 dimensions, got {}",
                input.ndim()
            )));
        }

        let n_crops = input.shape()[0];
        if n_crops <= self.max_batch {
            return self.inner.infer(input);
        }

        let mut chunks: Vec<Array<f32, IxDyn>> = Vec::new();
        let mut start = 0;
        while start < n_crops {
            let end = (start + self.max_batch).min(n_crops);
            let chunk_owned = input.slice_axis(Axis(0), ndarray::Slice::from(start..end)).to_owned().into_dyn();
            chunks.push(self.inner.infer(&chunk_owned)?);
            start = end;
        }

        let views: Vec<_> = chunks.iter().map(ndarray::ArrayBase::view).collect();
        ndarray::concatenate(Axis(0), &views)
            .map_err(|e| InferenceError::InvalidShape(e.to_string()))
    }

    fn close(&mut self) { self.inner.close(); }
}
