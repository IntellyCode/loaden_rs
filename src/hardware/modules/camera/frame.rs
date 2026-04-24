use ndarray::{Array2, Array3};

/// A depth (or colour) frame backed by a 2-D ndarray.
///
/// Mirrors the `NumpyFrame` duck-type used throughout the Python codebase.
/// Used by `HistogramGuider` and `VisionProcessor` for f32 depth data.
#[derive(Debug, Clone)]
pub struct NumpyFrame {
    data: Array2<f32>,
}

impl NumpyFrame {
    #[must_use]
    pub fn new(data: Array2<f32>) -> Self {
        Self { data }
    }

    #[must_use]
    pub fn get_data(&self) -> &Array2<f32> {
        &self.data
    }
}

// ---------------------------------------------------------------------------
// ColorFrame / DepthFrame — concrete camera output types
//
// NOTE: These are deliberately non-generic to keep the landing simple.
// A future refactor could unify them into `NumpyFrame<T>` (generic over the
// element type and array dimensionality), but that would require updating
// HistogramGuider, VisionProcessor, and all depth-analyzer impls.
// ---------------------------------------------------------------------------

/// An RGB colour frame: shape `(height, width, 3)`, element type `u8`.
///
/// Mirrors the colour half of `Camera.read()` in the Python reference.
#[derive(Debug, Clone)]
pub struct ColorFrame {
    pub data: Array3<u8>,
}

impl ColorFrame {
    /// Build a `ColorFrame` from a `(height, width, 3)` array.
    #[must_use]
    pub fn new(data: Array3<u8>) -> Self {
        Self { data }
    }
}

/// A depth frame: shape `(height, width)`, element type `u16` (mm units, like `RealSense`).
///
/// When depth data is needed as `f32` (e.g. for `NumpyFrame`-based paths),
/// convert at the boundary with `depth_frame.data.mapv(|v| v as f32)`.
#[derive(Debug, Clone)]
pub struct DepthFrame {
    pub data: Array2<u16>,
}

impl DepthFrame {
    /// Build a `DepthFrame` from a `(height, width)` array.
    #[must_use]
    pub fn new(data: Array2<u16>) -> Self {
        Self { data }
    }

    /// Convert to a `NumpyFrame` (f32) for use with depth analyzers and guiders.
    pub fn to_numpy_frame(&self) -> NumpyFrame {
        NumpyFrame::new(self.data.mapv(f32::from))
    }
}
