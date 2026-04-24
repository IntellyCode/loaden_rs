use ndarray::Array2;

use crate::core::{CameraPoint, FramePoint};

/// Abstract interface for depth extraction strategies.
///
/// Mirrors Python's `DepthAnalyzer` ABC.
pub trait DepthAnalyzer {
    /// Analyse a rectangular section of a depth frame and return a camera
    /// point whose `depth` component is in **metres**.
    ///
    /// * `depth` – 2-D array of depth values in millimetres (f32).
    /// * `fp1`   – top-left corner of the region of interest.
    /// * `fp2`   – bottom-right corner of the region of interest.
    fn extract_depth(
        &self,
        depth: &Array2<f32>,
        fp1: FramePoint,
        fp2: FramePoint,
    ) -> CameraPoint;
}
