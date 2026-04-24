use ndarray::Array2;

/// A depth (or colour) frame backed by a 2-D ndarray.
///
/// Mirrors the `NumpyFrame` duck-type used throughout the Python codebase.
#[derive(Debug, Clone)]
pub struct NumpyFrame {
    data: Array2<f32>,
}

impl NumpyFrame {
    pub fn new(data: Array2<f32>) -> Self {
        Self { data }
    }

    pub fn get_data(&self) -> &Array2<f32> {
        &self.data
    }
}
