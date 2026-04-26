//! Depth at the midpoint pixel; i32→usize and usize→f64 casts safe within ≤4K pixel bounds.
#![allow(clippy::cast_precision_loss, clippy::cast_sign_loss)]

use ndarray::Array2;
use crate::core::{CameraPoint, FramePoint};
use super::depth_analyzer::DepthAnalyzer;

/// Returns the depth at the midpoint of the bounding rectangle.
pub struct DepthFromMidPoint;

impl DepthAnalyzer for DepthFromMidPoint {
    fn extract_depth(&self, depth: &Array2<f32>, fp1: FramePoint, fp2: FramePoint) -> CameraPoint {
        let mid_y = i32::midpoint(fp1.y, fp2.y) as usize;
        let mid_x = i32::midpoint(fp1.x, fp2.x) as usize;
        CameraPoint { x: mid_x as f64, y: mid_y as f64, depth: f64::from(depth[[mid_y, mid_x]]) / 1000.0 }
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;
    use super::*;

    fn depth() -> Array2<f32> {
        array![
            [0.0, 1000.0, 2000.0, 3000.0, 4000.0],
            [1000.0, 2000.0, 3000.0, 4000.0, 5000.0],
            [2000.0, 3000.0, 4000.0, 5000.0, 6000.0],
            [3000.0, 4000.0, 5000.0, 6000.0, 7000.0],
            [4000.0, 5000.0, 6000.0, 7000.0, 8000.0],
        ]
    }
    fn fp(x: i32, y: i32) -> FramePoint { FramePoint { x, y } }
    fn cp(x: f64, y: f64, d: f64) -> CameraPoint { CameraPoint { x, y, depth: d } }

    #[test]
    fn test_depth_from_mid_point_returns_single_pixel() {
        assert_eq!(DepthFromMidPoint.extract_depth(&depth(), fp(2, 2), fp(2, 2)), cp(2.0, 2.0, 4.0));
    }

    #[test]
    fn test_depth_from_mid_point_returns_center_square_midpoint() {
        assert_eq!(DepthFromMidPoint.extract_depth(&depth(), fp(1, 1), fp(3, 3)), cp(2.0, 2.0, 4.0));
    }

    #[test]
    fn test_depth_from_mid_point_returns_edge_rectangle_midpoint() {
        assert_eq!(DepthFromMidPoint.extract_depth(&depth(), fp(2, 0), fp(4, 2)), cp(3.0, 1.0, 4.0));
    }

    #[test]
    fn test_depth_from_mid_point_returns_full_frame_midpoint() {
        assert_eq!(DepthFromMidPoint.extract_depth(&depth(), fp(0, 0), fp(4, 4)), cp(2.0, 2.0, 4.0));
    }
}
