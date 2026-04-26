//! Hailo 8 NPU batched inference — processes crops in chunks of ≤ `MAX_BINDINGS` (8).
#![cfg(all(not(feature = "simulate"), target_os = "linux"))]
#![allow(unsafe_code)]

use std::path::Path;
use std::sync::Arc;

use ndarray::{Array, Axis, IxDyn};

use crate::hardware::HardwareContext;

use hailort_sys::ffi::{hailo_vstream_read_raw_buffer, hailo_vstream_write_raw_buffer};

use super::base::{InferenceError, InferenceModel};
use super::hailo::{check, is_nms_order, HailoInferenceModel};

/// Mirrors `MAX_BINDINGS = 8` from `robot/vision/inference/osnet.py`.
const MAX_BINDINGS: usize = 8;

/// Batched Hailo 8 NPU inference for ReID / OSNet-style models.
///
/// Input: `(N, H, W, C)`. Output: `(N, <model output dims>)`.
/// Crops processed in chunks of ≤ `MAX_BINDINGS`; pre-allocated scratch buffers avoid hot-path allocation.
pub struct BatchedHailoInferenceModel {
    inner: HailoInferenceModel,
    input_scratch: Vec<u8>,
    output_scratch: Vec<u8>,
    frame_bytes: usize,
    result_bytes: usize,
    result_elems: usize,
    single_output_shape: Vec<usize>,
}

// SAFETY: Same reasoning as HailoInferenceModel — all access via &mut self.
unsafe impl Send for BatchedHailoInferenceModel {}

impl BatchedHailoInferenceModel {
    /// Load a Hailo 8 model and pre-allocate `MAX_BINDINGS` buffer pairs.
    ///
    /// # Errors
    /// `InferenceError::Hailo(code)` on HailoRT failure; `InferenceError::InvalidShape` for NMS HEFs.
    pub fn new(
        hef_path: &Path,
        hw: Arc<HardwareContext>,
        timeout_ms: u32,
    ) -> Result<Self, InferenceError> {
        let inner = HailoInferenceModel::new(hef_path, hw, timeout_ms)?;

        if is_nms_order(inner.output_order) {
            return Err(InferenceError::InvalidShape(
                "BatchedHailoInferenceModel does not support NMS-formatted HEFs".into(),
            ));
        }

        let frame_bytes = inner.input_buffer.len();
        let result_bytes = inner.output_buffer.len();
        let result_elems = inner.output_elems;
        let single_output_shape = inner.output_shape.clone();

        Ok(Self {
            inner,
            input_scratch: vec![0u8; MAX_BINDINGS * frame_bytes],
            output_scratch: vec![0u8; MAX_BINDINGS * result_bytes],
            frame_bytes,
            result_bytes,
            result_elems,
            single_output_shape,
        })
    }
}

impl InferenceModel for BatchedHailoInferenceModel {
    /// Run inference on `N` crops (`input` shape `(N, H, W, C)`), processed in chunks of ≤ `MAX_BINDINGS`.
    fn infer(&mut self, input: &Array<u8, IxDyn>) -> Result<Array<f32, IxDyn>, InferenceError> {
        if self.inner.closed { return Err(InferenceError::Closed); }

        if input.ndim() < 2 {
            return Err(InferenceError::InvalidShape(format!(
                "batched input needs ≥ 2 dimensions, got {}",
                input.ndim()
            )));
        }

        let n_crops = input.shape()[0];
        let mut all_outputs: Vec<Array<f32, IxDyn>> = Vec::new();

        let mut start = 0usize;
        while start < n_crops {
            let end = (start + MAX_BINDINGS).min(n_crops);
            let chunk_size = end - start;

            for i in 0..chunk_size {
                let crop = input.slice_axis(Axis(0), ndarray::Slice::from((start + i)..(start + i + 1)));
                let flat: Vec<u8> = crop.iter().copied().collect();
                if flat.len() != self.frame_bytes {
                    return Err(InferenceError::InvalidShape(format!(
                        "crop {} has {} bytes, model expects {}",
                        start + i, flat.len(), self.frame_bytes
                    )));
                }
                let dst = i * self.frame_bytes;
                self.input_scratch[dst..dst + self.frame_bytes].copy_from_slice(&flat);
            }

            for i in 0..chunk_size {
                let in_start = i * self.frame_bytes;
                let out_start = i * self.result_bytes;
                // SAFETY: inner.input_vstream is live; slice covers frame_bytes of initialised scratch.
                unsafe {
                    check(hailo_vstream_write_raw_buffer(
                        self.inner.input_vstream,
                        self.input_scratch[in_start..].as_ptr().cast(),
                        self.frame_bytes,
                    ))?;
                }
                // SAFETY: inner.output_vstream is live; slice covers result_bytes of allocated scratch.
                unsafe {
                    check(hailo_vstream_read_raw_buffer(
                        self.inner.output_vstream,
                        self.output_scratch[out_start..].as_mut_ptr().cast(),
                        self.result_bytes,
                    ))?;
                }
            }

            for i in 0..chunk_size {
                let out_start = i * self.result_bytes;
                let bytes = &self.output_scratch[out_start..out_start + self.result_bytes];
                let f32_data: Vec<f32> = bytes
                    .chunks_exact(std::mem::size_of::<f32>())
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                debug_assert_eq!(f32_data.len(), self.result_elems);
                let arr = Array::from_shape_vec(IxDyn(&self.single_output_shape), f32_data)
                    .map_err(|e| InferenceError::InvalidShape(e.to_string()))?;
                all_outputs.push(arr.insert_axis(Axis(0)));
            }

            start = end;
        }

        if all_outputs.is_empty() {
            let mut empty_shape = vec![0usize];
            empty_shape.extend_from_slice(&self.single_output_shape);
            return Ok(Array::from_shape_vec(IxDyn(&empty_shape), vec![])
                .map_err(|e| InferenceError::InvalidShape(e.to_string()))?);
        }

        let views: Vec<_> = all_outputs.iter().map(ndarray::ArrayBase::view).collect();
        ndarray::concatenate(Axis(0), &views)
            .map_err(|e| InferenceError::InvalidShape(e.to_string()))
    }

    fn close(&mut self) { self.inner.close(); }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_bindings_is_eight() {
        assert_eq!(MAX_BINDINGS, 8);
    }
}
