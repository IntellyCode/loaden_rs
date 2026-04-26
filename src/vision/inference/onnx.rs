use std::path::Path;

use ndarray::{Array, IxDyn};
use ort::{session::Session, value::Tensor};

use super::base::{InferenceError, InferenceModel};

/// ONNX Runtime-backed inference model (CPU-portable, no Hailo accelerator needed).
///
/// Input tensors are `u8` pixel values; they are cast to `f32` before the ONNX graph.
pub struct OnnxInferenceModel {
    session: Session,
    input_name: String,
    output_name: String,
    closed: bool,
}

impl OnnxInferenceModel {
    /// Load an ONNX model from `onnx_path` with default (CPU) execution providers.
    ///
    /// # Errors
    /// Returns [`InferenceError`] if the ONNX session cannot be created or the model has no I/O.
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

        Ok(Self { session, input_name, output_name, closed: false })
    }
}

impl InferenceModel for OnnxInferenceModel {
    fn infer(&mut self, input: &Array<u8, IxDyn>) -> Result<Array<f32, IxDyn>, InferenceError> {
        if self.closed { return Err(InferenceError::Closed); }

        let float_input: Array<f32, IxDyn> = input.mapv(f32::from);
        let shape: Vec<usize> = float_input.shape().to_vec();
        let data: Vec<f32> = float_input.as_standard_layout().into_owned().into_raw_vec_and_offset().0;
        let tensor = Tensor::<f32>::from_array((shape, data))?;
        let outputs = self.session.run(ort::inputs![self.input_name.as_str() => tensor])?;

        let output_value = &outputs[self.output_name.as_str()];
        let (shape_ref, data_slice) = output_value.try_extract_tensor::<f32>()?;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let out_shape: Vec<usize> = shape_ref.iter().map(|&d| d as usize).collect();
        Array::from_shape_vec(IxDyn(&out_shape), data_slice.to_vec())
            .map_err(|e| InferenceError::InvalidShape(e.to_string()))
    }

    fn close(&mut self) { self.closed = true; }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infer_on_closed_model_returns_closed_error() {
        struct Stub { closed: bool }
        impl InferenceModel for Stub {
            fn infer(&mut self, _: &Array<u8, IxDyn>) -> Result<Array<f32, IxDyn>, InferenceError> {
                if self.closed { return Err(InferenceError::Closed); }
                unimplemented!()
            }
            fn close(&mut self) { self.closed = true; }
        }

        let mut stub = Stub { closed: false };
        stub.close();
        let dummy = Array::from_shape_vec(IxDyn(&[1_usize]), vec![0u8]).unwrap();
        assert!(matches!(stub.infer(&dummy), Err(InferenceError::Closed)));
    }
}
