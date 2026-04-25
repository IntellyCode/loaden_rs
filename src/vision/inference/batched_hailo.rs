//! Hailo 8 NPU-backed batched inference model.
//!
//! Mirrors `BatchedHailoInferenceModel` from `robot/vision/inference/osnet.py`.
//!
//! Pre-allocates `MAX_BINDINGS` (8) independent input+output buffer pairs and
//! processes crops in chunks of ≤ 8 using the low-level vstream API.  Each
//! chunk drives the same single input/output vstream pair sequentially — this
//! matches the Python model which calls `configured.run([bindings...])` in one
//! synchronous call for each chunk.

#![cfg(all(not(feature = "simulate"), target_os = "linux"))]
#![allow(unsafe_code)]

use std::path::Path;
use std::sync::Arc;

use ndarray::{Array, Axis, IxDyn};

use crate::hardware::HardwareContext;

use hailort_sys::{
    ffi::{hailo_vstream_read_raw_buffer, hailo_vstream_write_raw_buffer},
    status::HAILO_SUCCESS,
};

use super::base::{InferenceError, InferenceModel};
use super::hailo::HailoInferenceModel;

/// Maximum number of crops processed per `hailo_run_infer`-equivalent call.
///
/// Mirrors `MAX_BINDINGS = 8` in `robot/vision/inference/osnet.py`.
const MAX_BINDINGS: usize = 8;

/// Convert a `hailo_status` code to `InferenceError::Hailo` if not success.
#[inline]
fn check(status: hailort_sys::status::hailo_status) -> Result<(), InferenceError> {
    if status == HAILO_SUCCESS {
        Ok(())
    } else {
        #[allow(clippy::cast_possible_truncation)]
        Err(InferenceError::Hailo(status as i32))
    }
}

/// Batched Hailo 8 NPU inference for `ReID` / OSNet-style models.
///
/// Input shape: `(N, H, W, C)` — a batch of `N` crops.
/// Output shape: `(N, <model output dims>)`.
///
/// Crops are processed in groups of ≤ `MAX_BINDINGS` (8).  Pre-allocated
/// input/output buffers avoid repeated allocation inside the hot path.
pub struct BatchedHailoInferenceModel {
    inner: HailoInferenceModel,
    /// Pre-allocated input scratch area: `MAX_BINDINGS` × frame_bytes.
    input_scratch: Vec<u8>,
    /// Pre-allocated output scratch area: `MAX_BINDINGS` × output_bytes.
    output_scratch: Vec<u8>,
    /// Number of bytes per single input frame.
    frame_bytes: usize,
    /// Number of bytes per single output result (output_elems * 4).
    result_bytes: usize,
    /// Number of f32 elements per single output result.
    result_elems: usize,
    /// Output shape for one result (excluding batch dim).
    single_output_shape: Vec<usize>,
}

// SAFETY: Same reasoning as HailoInferenceModel — the inner HailoInferenceModel
// is Send, and all access to the raw vstream pointers inside it goes through
// &mut self, which prevents data races.
unsafe impl Send for BatchedHailoInferenceModel {}

impl BatchedHailoInferenceModel {
    /// Load a Hailo 8 model from `hef_path` and pre-allocate `MAX_BINDINGS` buffer pairs.
    ///
    /// # Errors
    /// Returns `InferenceError::Hailo(code)` on HailoRT failure.
    /// Returns `InferenceError::InvalidShape` if the HEF has no usable vstreams.
    pub fn new(
        hef_path: &Path,
        hw: Arc<HardwareContext>,
        timeout_ms: u32,
    ) -> Result<Self, InferenceError> {
        use hailort_sys::enums::{
            HAILO_FORMAT_ORDER_HAILO_NMS, HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS,
            HAILO_FORMAT_ORDER_HAILO_NMS_BY_SCORE, HAILO_FORMAT_ORDER_HAILO_NMS_WITH_BYTE_MASK,
        };

        let inner = HailoInferenceModel::new(hef_path, hw, timeout_ms)?;

        // Batched mode assumes a fixed-size float32 NHWC output (e.g. an OSNet
        // embedding vector); NMS-formatted outputs would have a variable
        // record-count layout that this batched path does not understand.
        let order = inner.output_order;
        if order == HAILO_FORMAT_ORDER_HAILO_NMS
            || order == HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS
            || order == HAILO_FORMAT_ORDER_HAILO_NMS_BY_SCORE
            || order == HAILO_FORMAT_ORDER_HAILO_NMS_WITH_BYTE_MASK
        {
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
    /// Run inference on `N` crops.
    ///
    /// `input` must have shape `(N, H, W, C)`.  Crops are processed in chunks
    /// of ≤ `MAX_BINDINGS` and results are concatenated along axis 0.
    ///
    /// # Errors
    /// Returns `InferenceError::Closed` if the model has been closed.
    /// Returns `InferenceError::InvalidShape` if `input` has fewer than 2 dims.
    fn infer(&mut self, input: &Array<u8, IxDyn>) -> Result<Array<f32, IxDyn>, InferenceError> {
        if self.inner.closed {
            return Err(InferenceError::Closed);
        }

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

            // --- Fill input scratch for this chunk ---
            for i in 0..chunk_size {
                let crop = input.slice_axis(Axis(0), ndarray::Slice::from((start + i)..(start + i + 1)));
                let flat: Vec<u8> = crop.iter().copied().collect();
                if flat.len() != self.frame_bytes {
                    return Err(InferenceError::InvalidShape(format!(
                        "crop {} has {} bytes, model expects {}",
                        start + i,
                        flat.len(),
                        self.frame_bytes
                    )));
                }
                let dst_start = i * self.frame_bytes;
                self.input_scratch[dst_start..dst_start + self.frame_bytes]
                    .copy_from_slice(&flat);
            }

            // --- Write + Read each crop sequentially through the vstream ---
            // This matches the Python `configured.run([binding_0, binding_1, ...])` call
            // which submits all bindings in one synchronous pipeline pass.
            for i in 0..chunk_size {
                let in_start = i * self.frame_bytes;
                let out_start = i * self.result_bytes;

                unsafe {
                    // SAFETY: `inner.input_vstream` is live; slice covers exactly
                    // `frame_bytes` bytes of fully initialised scratch memory.
                    check(hailo_vstream_write_raw_buffer(
                        self.inner.input_vstream,
                        self.input_scratch[in_start..].as_ptr().cast(),
                        self.frame_bytes,
                    ))?;
                }

                unsafe {
                    // SAFETY: `inner.output_vstream` is live; slice covers exactly
                    // `result_bytes` bytes of allocated scratch memory.
                    check(hailo_vstream_read_raw_buffer(
                        self.inner.output_vstream,
                        self.output_scratch[out_start..].as_mut_ptr().cast(),
                        self.result_bytes,
                    ))?;
                }
            }

            // --- Decode output bytes for this chunk ---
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
                // Add a leading batch dimension so we can concatenate later.
                let arr = arr.insert_axis(Axis(0));
                all_outputs.push(arr);
            }

            start = end;
        }

        if all_outputs.is_empty() {
            // N == 0: return empty array with correct shape.
            let mut empty_shape = vec![0usize];
            empty_shape.extend_from_slice(&self.single_output_shape);
            return Ok(Array::from_shape_vec(IxDyn(&empty_shape), vec![])
                .map_err(|e| InferenceError::InvalidShape(e.to_string()))?);
        }

        let views: Vec<_> = all_outputs
            .iter()
            .map(ndarray::ArrayBase::view)
            .collect();
        ndarray::concatenate(Axis(0), &views)
            .map_err(|e| InferenceError::InvalidShape(e.to_string()))
    }

    fn close(&mut self) {
        self.inner.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// MAX_BINDINGS value matches Python constant.
    #[test]
    fn max_bindings_is_eight() {
        assert_eq!(MAX_BINDINGS, 8);
    }
}
