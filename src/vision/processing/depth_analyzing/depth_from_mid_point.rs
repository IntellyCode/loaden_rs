//! Depth at the midpoint pixel; i32→usize and usize→f64 casts safe within ≤4K pixel bounds.
#![allow(clippy::cast_precision_loss, clippy::cast_sign_loss)]

use ndarray::Array2;
use crate::core::{CameraPoint, FramePoint};
use super::depth_analyzer::DepthAnalyzer;

/// Returns the depth at the midpoint of the bounding rectangle.
pub struct DepthFromMidPoint;

impl DepthAnalyzer for DepthFromMidPoint {
    fn extract_depth(&self, depth: &Array2<u16>, fp1: FramePoint, fp2: FramePoint) -> CameraPoint {
        let (h, w) = (depth.shape()[0] as i32, depth.shape()[1] as i32);
        let x1 = fp1.x.clamp(0, w - 1);
        let x2 = fp2.x.clamp(0, w - 1);
        let y1 = fp1.y.clamp(0, h - 1);
        let y2 = fp2.y.clamp(0, h - 1);
        let (x1, x2) = (x1.min(x2), x1.max(x2));
        let (y1, y2) = (y1.min(y2), y1.max(y2));
        let mid_y = i32::midpoint(y1, y2) as usize;
        let mid_x = i32::midpoint(x1, x2) as usize;
        CameraPoint { x: mid_x as f64, y: mid_y as f64, depth: f64::from(depth[[mid_y, mid_x]]) / 1000.0 }
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;
    use super::*;

    fn depth() -> Array2<u16> {
        array![
            [0u16, 1000, 2000, 3000, 4000],
            [1000, 2000, 3000, 4000, 5000],
            [2000, 3000, 4000, 5000, 6000],
            [3000, 4000, 5000, 6000, 7000],
            [4000, 5000, 6000, 7000, 8000],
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

    #[test]
    fn test_depth_from_mid_point_does_not_panic_when_bbox_exceeds_frame_bounds() {
        let d = array![
            [1000u16, 2000, 3000],
            [4000,    5000, 6000],
            [7000,    8000, 9000],
        ];
        // fp2 way past the 3×3 frame — must clamp, not panic
        let result = DepthFromMidPoint.extract_depth(&d, fp(0, 0), fp(10000, 10000));
        assert!(result.depth > 0.0, "expected non-zero depth from clamped midpoint");
    }
}
