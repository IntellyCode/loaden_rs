use ndarray::{Array2, Array3};

/// An RGB colour frame: shape `(height, width, 3)`, element type `u8`.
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

/// A depth frame: shape `(height, width)`, element type `u16` (mm units).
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
}
