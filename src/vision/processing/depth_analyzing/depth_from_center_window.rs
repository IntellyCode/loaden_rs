//! Depth as mean of non-zero pixels in a centre sub-window; i32/usize casts safe within ≤4K bounds.
#![allow(
    clippy::cast_possible_truncation, clippy::cast_precision_loss,
    clippy::cast_sign_loss, clippy::cast_possible_wrap,
)]

use ndarray::Array2;
use crate::core::{CameraPoint, FramePoint};
use super::depth_analyzer::DepthAnalyzer;

/// Extracts depth as the mean of non-zero pixels inside a centre sub-window.
pub struct DepthFromCenterWindow {
    pub width_ratio: f64,
    pub height_ratio: f64,
}

impl DepthFromCenterWindow {
    #[must_use]
    pub fn new(width_ratio: f64, height_ratio: f64) -> Self { Self { width_ratio, height_ratio } }
}

impl DepthAnalyzer for DepthFromCenterWindow {
    fn extract_depth(&self, depth: &Array2<u16>, fp1: FramePoint, fp2: FramePoint) -> CameraPoint {
        let (h, w) = (depth.shape()[0] as i32, depth.shape()[1] as i32);
        let bx1 = fp1.x.clamp(0, w - 1);
        let bx2 = fp2.x.clamp(0, w - 1);
        let by1 = fp1.y.clamp(0, h - 1);
        let by2 = fp2.y.clamp(0, h - 1);
        let (bx1, bx2) = (bx1.min(bx2), bx1.max(bx2));
        let (by1, by2) = (by1.min(by2), by1.max(by2));
        let center_x = i32::midpoint(bx1, bx2);
        let center_y = i32::midpoint(by1, by2);
        let width = f64::from(bx2 - bx1 + 1);
        let height = f64::from(by2 - by1 + 1);
        let win_w = ((width * self.width_ratio) as i32).max(1);
        let win_h = ((height * self.height_ratio) as i32).max(1);
        let x1 = (center_x - win_w / 2).max(bx1) as usize;
        let y1 = (center_y - win_h / 2).max(by1) as usize;
        let x2 = (x1 as i32 + win_w - 1).min(bx2) as usize;
        let y2 = (y1 as i32 + win_h - 1).min(by2) as usize;
        let window = depth.slice(ndarray::s![y1..=y2, x1..=x2]);
        let valid: Vec<f64> = window.iter().copied().filter(|&v| v != 0).map(f64::from).collect();
        let z = if valid.is_empty() { 0.0 }
                else { valid.iter().sum::<f64>() / valid.len() as f64 / 1000.0 };
        CameraPoint { x: f64::from(center_x), y: f64::from(center_y), depth: z }
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;
    use super::*;

    fn fp(x: i32, y: i32) -> FramePoint { FramePoint { x, y } }
    fn cp(x: f64, y: f64, depth: f64) -> CameraPoint { CameraPoint { x, y, depth } }

    #[test]
    fn test_depth_from_center_window_returns_mean_of_valid_center_pixels() {
        let center = DepthFromCenterWindow::new(0.5, 0.2);
        let depth = array![
            [0u16, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 2000, 4000, 6000, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ];
        assert_eq!(center.extract_depth(&depth, fp(0, 0), fp(4, 4)), cp(2.0, 2.0, 3.0));
    }

    #[test]
    fn test_depth_from_center_window_returns_zero_when_center_window_has_no_valid_depth() {
        let center = DepthFromCenterWindow::new(0.5, 0.2);
        let zeros = Array2::<u16>::zeros((5, 5));
        assert_eq!(center.extract_depth(&zeros, fp(0, 0), fp(4, 4)), cp(2.0, 2.0, 0.0));
    }

    #[test]
    fn test_depth_from_center_window_ignored_from_original_depth() {
        let _ = array![
            [0u16, 1000, 2000, 3000, 4000],
            [1000, 2000, 3000, 4000, 5000],
            [2000, 3000, 4000, 5000, 6000],
            [3000, 4000, 5000, 6000, 7000],
            [4000, 5000, 6000, 7000, 8000],
        ];
    }

    #[test]
    fn test_depth_from_center_window_does_not_panic_when_bbox_exceeds_frame_bounds() {
        let center = DepthFromCenterWindow::new(0.5, 0.5);
        let d = ndarray::array![
            [1000u16, 2000, 3000],
            [4000,    5000, 6000],
            [7000,    8000, 9000],
        ];
        // fp2 way past the 3×3 frame — must clamp, not panic
        let result = center.extract_depth(&d, fp(0, 0), fp(10000, 10000));
        assert!(result.depth > 0.0, "expected non-zero depth from clamped center window");
    }
}
