use std::path::Path;

use ndarray::{Array, IxDyn};
use ort::{session::Session, value::Tensor};

use super::base::{InferenceError, InferenceModel};

/// A portable ONNX-backed inference model, replacing the Hailo-specific implementation.
///
/// Mirrors the structure of `HailoInferenceModel` from `robot/vision/inference/hailo.py` but
/// uses ONNX Runtime (via the `ort` crate) so it works on any CPU-capable host without
/// requiring a Hailo 8 accelerator.
///
/// Input tensors are expected to contain `u8` pixel values (e.g., `(H, W, C)` or `(N, H, W, C)`).
/// They are cast to `f32` before being handed to the ONNX graph because most vision models
/// normalise internally or expect float inputs at the ONNX level.
///
/// Outputs are always returned as `f32` dynamic arrays.  Callers (YOLO post-processor,
/// `ReID` gallery, etc.) are responsible for interpreting the raw logit/embedding data.
pub struct OnnxInferenceModel {
    session: Session,
    input_name: String,
    output_name: String,
    closed: bool,
}

impl OnnxInferenceModel {
    /// Load an ONNX model from `onnx_path` and prepare it for inference.
    ///
    /// The session is created with default execution providers (CPU).  GPU / `TensorRT`
    /// providers can be enabled later via a feature-gated `with_execution_providers` call.
    ///
    /// # Errors
    /// Returns [`InferenceError`] if the ONNX session cannot be created or the model
    /// has no inputs or outputs.
    pub fn new(onnx_path: &Path) -> Result<Self, InferenceError> {
        let session = Session::builder()?.commit_from_file(onnx_path)?;

        let input_name = session
            .inputs()
            .first()
            .ok_or_else(|| InferenceError::InvalidShape("model has no inputs".into()))?
            .name()
            .to_owned();

        let output_name = session
            .outputs()
            .first()
            .ok_or_else(|| InferenceError::InvalidShape("model has no outputs".into()))?
            .name()
            .to_owned();

        Ok(Self {
            session,
            input_name,
            output_name,
            closed: false,
        })
    }
}

impl InferenceModel for OnnxInferenceModel {
    fn infer(&mut self, input: &Array<u8, IxDyn>) -> Result<Array<f32, IxDyn>, InferenceError> {
        if self.closed {
            return Err(InferenceError::Closed);
        }

        // Cast u8 → f32 (most ONNX vision models expect float inputs).
        let float_input: Array<f32, IxDyn> = input.mapv(f32::from);

        // Build an ort Tensor from the ndarray by using its raw shape + data.
        let shape: Vec<usize> = float_input.shape().to_vec();
        let data: Vec<f32> = float_input
            .as_standard_layout()
            .into_owned()
            .into_raw_vec_and_offset()
            .0;
        let tensor = Tensor::<f32>::from_array((shape, data))?;

        // Run inference.  The inputs! macro returns a Vec directly (no Result).
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => tensor])?;

        // Extract the first (and only) output as a flat (shape, slice) pair.
        let output_value = &outputs[self.output_name.as_str()];
        let (shape_ref, data_slice) = output_value.try_extract_tensor::<f32>()?;

        // Reconstruct an ndarray from the raw shape and data slice.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // ONNX shape dimensions are non-negative and bounded by memory available
        let out_shape: Vec<usize> = shape_ref.iter().map(|&d| d as usize).collect();
        let out_array = Array::from_shape_vec(IxDyn(&out_shape), data_slice.to_vec())
            .map_err(|e| InferenceError::InvalidShape(e.to_string()))?;

        Ok(out_array)
    }

    fn close(&mut self) {
        self.closed = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infer_on_closed_model_returns_closed_error() {
        // We cannot easily construct a full OnnxInferenceModel without an actual ONNX file,
        // so we use a thin wrapper that exposes the same closed-state logic.
        struct Stub {
            closed: bool,
        }
        impl InferenceModel for Stub {
            fn infer(
                &mut self,
                _input: &Array<u8, IxDyn>,
            ) -> Result<Array<f32, IxDyn>, InferenceError> {
                if self.closed {
                    return Err(InferenceError::Closed);
                }
                unimplemented!()
            }
            fn close(&mut self) {
                self.closed = true;
            }
        }

        let mut stub = Stub { closed: false };
        stub.close();
        let dummy = Array::from_shape_vec(IxDyn(&[1_usize]), vec![0u8]).unwrap();
        assert!(matches!(stub.infer(&dummy), Err(InferenceError::Closed)));
    }
}
