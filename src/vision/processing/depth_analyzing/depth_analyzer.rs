use ndarray::Array2;

use crate::core::{CameraPoint, FramePoint};

/// Abstract interface for depth extraction strategies.
pub trait DepthAnalyzer {
    /// Analyse a rectangular region of a depth frame; returns depth in metres.
    fn extract_depth(
        &self,
        depth: &Array2<f32>,
        fp1: FramePoint,
        fp2: FramePoint,
    ) -> CameraPoint;
}
