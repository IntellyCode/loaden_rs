//! Hailo 8 NPU batched inference — processes crops in chunks of ≤ `MAX_BINDINGS` (8).
#![cfg(all(not(feature = "simulate"), target_os = "linux"))]
#![allow(unsafe_code)]

use std::path::Path;
use std::sync::Arc;

use ndarray::{Array, Axis, IxDyn};

use crate::hardware::HardwareContext;

use hailort_sys::{
    enums::{HAILO_FORMAT_TYPE_FLOAT32, HAILO_FORMAT_TYPE_UINT8},
    ffi::{hailo_vstream_read_raw_buffer, hailo_vstream_write_raw_buffer},
};

use super::base::{InferenceError, InferenceModel};
use super::hailo::{check, is_nms_order, HailoInferenceModel};

/// Mirrors `MAX_BINDINGS = 8` from `robot/vision/inference/osnet.py`.
const MAX_BINDINGS: usize = 8;

/// Batched Hailo 8 NPU inference for ReID / OSNet-style models.
pub struct BatchedHailoInferenceModel {
    inner: HailoInferenceModel,
    input_scratch: Vec<u8>,
    output_scratch: Vec<u8>,
    /// Persistent f32 decode buffer — capacity `MAX_BINDINGS * result_elems`, reused each call.
    output_buf: Vec<f32>,
    frame_bytes: usize,
    result_bytes: usize,
    result_elems: usize,
    single_output_shape: Vec<usize>,
    output_dtype: hailort_sys::enums::hailo_format_type_t,
}

// SAFETY: Same reasoning as HailoInferenceModel — all access via &mut self.
unsafe impl Send for BatchedHailoInferenceModel {}

impl BatchedHailoInferenceModel {
    /// Load a Hailo 8 model and pre-allocate `MAX_BINDINGS` buffer pairs (f32 output).
    pub fn new(
        hef_path: &Path,
        hw: Arc<HardwareContext>,
        timeout_ms: u32,
    ) -> Result<Self, InferenceError> {
        Self::new_with_dtype(hef_path, hw, timeout_ms, HAILO_FORMAT_TYPE_FLOAT32)
    }

    /// Load a Hailo 8 model with uint8 output (OSNet HEF with baked-in normalization).
    pub fn new_uint8(
        hef_path: &Path,
        hw: Arc<HardwareContext>,
        timeout_ms: u32,
    ) -> Result<Self, InferenceError> {
        Self::new_with_dtype(hef_path, hw, timeout_ms, HAILO_FORMAT_TYPE_UINT8)
    }

    fn new_with_dtype(
        hef_path: &Path,
        hw: Arc<HardwareContext>,
        timeout_ms: u32,
        dtype: hailort_sys::enums::hailo_format_type_t,
    ) -> Result<Self, InferenceError> {
        let inner = HailoInferenceModel::new_with_dtype(hef_path, hw, timeout_ms, dtype)?;

        if is_nms_order(inner.output_order) {
            return Err(InferenceError::InvalidShape(
                "BatchedHailoInferenceModel does not support NMS-formatted HEFs".into(),
            ));
        }

        let frame_bytes = inner.input_buffer.len();
        let result_bytes = inner.output_buffer.len();
        let result_elems = inner.output_elems;
        let single_output_shape = inner.output_shape.clone();
        let output_dtype = inner.output_dtype;

        Ok(Self {
            inner,
            input_scratch: vec![0u8; MAX_BINDINGS * frame_bytes],
            output_scratch: vec![0u8; MAX_BINDINGS * result_bytes],
            output_buf: Vec::with_capacity(MAX_BINDINGS * result_elems),
            frame_bytes,
            result_bytes,
            result_elems,
            single_output_shape,
            output_dtype,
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

        if n_crops == 0 {
            let mut empty_shape = vec![0usize];
            empty_shape.extend_from_slice(&self.single_output_shape);
            return Ok(Array::from_shape_vec(IxDyn(&empty_shape), vec![])
                .map_err(|e| InferenceError::InvalidShape(e.to_string()))?);
        }

        // Detect contiguity once; ReIDPreprocessor always produces row-major contiguous arrays.
        let contiguous_src = input.as_slice();

        // Validate total byte count on the fast path before entering any loop.
        if let Some(src) = contiguous_src {
            if src.len() != n_crops * self.frame_bytes {
                return Err(InferenceError::InvalidShape(format!(
                    "contiguous input has {} bytes, expected {}",
                    src.len(),
                    n_crops * self.frame_bytes
                )));
            }
        }

        // Preallocate the decode output buffer for all crops upfront.
        self.output_buf.clear();
        self.output_buf.reserve(n_crops * self.result_elems);

        let mut start = 0usize;
        while start < n_crops {
            let end = (start + MAX_BINDINGS).min(n_crops);
            let chunk_size = end - start;

            // --- Write inputs ---
            if let Some(src) = contiguous_src {
                // Fast path: array is contiguous — write directly from source, skip input_scratch.
                for i in 0..chunk_size {
                    let in_start = (start + i) * self.frame_bytes;
                    // SAFETY: inner.input_vstream is live; slice covers frame_bytes of contiguous src.
                    unsafe {
                        check(hailo_vstream_write_raw_buffer(
                            self.inner.input_vstream,
                            src[in_start..].as_ptr().cast(),
                            self.frame_bytes,
                        ))?;
                    }
                }
            } else {
                // Fallback: non-contiguous — copy each crop into input_scratch, then write.
                for i in 0..chunk_size {
                    let crop = input.slice_axis(Axis(0), ndarray::Slice::from((start + i)..(start + i + 1)));
                    let dst = i * self.frame_bytes;
                    let scratch = &mut self.input_scratch[dst..dst + self.frame_bytes];
                    let mut written = 0usize;
                    for &byte in crop.iter() {
                        scratch[written] = byte;
                        written += 1;
                    }
                    if written != self.frame_bytes {
                        return Err(InferenceError::InvalidShape(format!(
                            "crop {} has {} bytes, model expects {}",
                            start + i, written, self.frame_bytes
                        )));
                    }
                }
                for i in 0..chunk_size {
                    let in_start = i * self.frame_bytes;
                    // SAFETY: inner.input_vstream is live; slice covers frame_bytes of initialised scratch.
                    unsafe {
                        check(hailo_vstream_write_raw_buffer(
                            self.inner.input_vstream,
                            self.input_scratch[in_start..].as_ptr().cast(),
                            self.frame_bytes,
                        ))?;
                    }
                }
            }

            // --- Read outputs ---
            for i in 0..chunk_size {
                let out_start = i * self.result_bytes;
                // SAFETY: inner.output_vstream is live; slice covers result_bytes of allocated scratch.
                unsafe {
                    check(hailo_vstream_read_raw_buffer(
                        self.inner.output_vstream,
                        self.output_scratch[out_start..].as_mut_ptr().cast(),
                        self.result_bytes,
                    ))?;
                }
            }

            // --- Decode outputs into persistent output_buf ---
            for i in 0..chunk_size {
                let out_start = i * self.result_bytes;
                let bytes = &self.output_scratch[out_start..out_start + self.result_bytes];
                if self.output_dtype == HAILO_FORMAT_TYPE_UINT8 {
                    for &b in bytes {
                        self.output_buf.push(f32::from(b));
                    }
                } else {
                    for chunk in bytes.chunks_exact(std::mem::size_of::<f32>()) {
                        self.output_buf.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                    }
                }
            }

            start = end;
        }

        debug_assert_eq!(self.output_buf.len(), n_crops * self.result_elems);

        // Build the combined array directly from the flat decode buffer — no intermediate Vecs, no concatenate.
        let mut combined_shape = vec![n_crops];
        combined_shape.extend_from_slice(&self.single_output_shape);
        Array::from_shape_vec(
            IxDyn(&combined_shape),
            std::mem::take(&mut self.output_buf),
        )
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
