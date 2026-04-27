use ndarray::Array2;

use crate::core::{CameraPoint, FramePoint};

/// Abstract interface for depth extraction strategies.
pub trait DepthAnalyzer {
    /// Analyse a rectangular region of a u16 depth frame (mm); returns depth in metres.
    fn extract_depth(
        &self,
        depth: &Array2<u16>,
        fp1: FramePoint,
        fp2: FramePoint,
    ) -> CameraPoint;
}
