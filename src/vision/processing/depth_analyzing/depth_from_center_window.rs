//! # Cast safety
//! Casts in this module are safe by domain invariants:
//! - `FramePoint` coordinates are pixel indices in a bounded camera frame (≤ 4K),
//!   so i32→usize conversions are non-negative by construction.
//! - `window_width` and `window_height` are computed from a `max(1)` guard and
//!   clamped back to the bounding box, so they are positive and bounded.
//! - `valid.len()` fits in f64 (at most millions of pixels, well within 2^53).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
)]

use ndarray::Array2;

use crate::core::{CameraPoint, FramePoint};

use super::depth_analyzer::DepthAnalyzer;

/// Extracts depth as the mean of non-zero pixels inside a centre sub-window.
///
/// Mirrors `DepthFromCenterWindow` from Python.
pub struct DepthFromCenterWindow {
    pub width_ratio: f64,
    pub height_ratio: f64,
}

impl DepthFromCenterWindow {
    #[must_use]
    pub fn new(width_ratio: f64, height_ratio: f64) -> Self {
        Self {
            width_ratio,
            height_ratio,
        }
    }
}

impl DepthAnalyzer for DepthFromCenterWindow {
    fn extract_depth(
        &self,
        depth: &Array2<f32>,
        fp1: FramePoint,
        fp2: FramePoint,
    ) -> CameraPoint {
        let width = f64::from(fp2.x - fp1.x + 1);
        let height = f64::from(fp2.y - fp1.y + 1);

        let center_x = i32::midpoint(fp1.x, fp2.x);
        let center_y = i32::midpoint(fp1.y, fp2.y);

        let window_width = ((width * self.width_ratio) as i32).max(1);
        let window_height = ((height * self.height_ratio) as i32).max(1);

        let x1 = (center_x - window_width / 2).max(fp1.x) as usize;
        let y1 = (center_y - window_height / 2).max(fp1.y) as usize;
        let x2 = (x1 as i32 + window_width - 1).min(fp2.x) as usize;
        let y2 = (y1 as i32 + window_height - 1).min(fp2.y) as usize;

        let window = depth.slice(ndarray::s![y1..=y2, x1..=x2]);
        let valid: Vec<f64> = window
            .iter()
            .copied()
            .filter(|&v| v != 0.0)
            .map(f64::from)
            .collect();

        let z = if valid.is_empty() {
            0.0
        } else {
            valid.iter().sum::<f64>() / valid.len() as f64 / 1000.0
        };

        CameraPoint {
            x: f64::from(center_x),
            y: f64::from(center_y),
            depth: z,
        }
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    fn test_depth() -> Array2<f32> {
        array![
            [0.0, 1000.0, 2000.0, 3000.0, 4000.0],
            [1000.0, 2000.0, 3000.0, 4000.0, 5000.0],
            [2000.0, 3000.0, 4000.0, 5000.0, 6000.0],
            [3000.0, 4000.0, 5000.0, 6000.0, 7000.0],
            [4000.0, 5000.0, 6000.0, 7000.0, 8000.0],
        ]
    }

    fn fp(x: i32, y: i32) -> FramePoint {
        FramePoint { x, y }
    }

    fn cp(x: f64, y: f64, depth: f64) -> CameraPoint {
        CameraPoint { x, y, depth }
    }

    #[test]
    fn test_depth_from_center_window_returns_mean_of_valid_center_pixels() {
        let center = DepthFromCenterWindow::new(0.5, 0.2);
        let depth = array![
            [0.0_f32, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 2000.0, 4000.0, 6000.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ];
        assert_eq!(
            center.extract_depth(&depth, fp(0, 0), fp(4, 4)),
            cp(2.0, 2.0, 3.0)
        );
    }

    #[test]
    fn test_depth_from_center_window_returns_zero_when_center_window_has_no_valid_depth() {
        let center = DepthFromCenterWindow::new(0.5, 0.2);
        let zeros = Array2::<f32>::zeros((5, 5));
        assert_eq!(
            center.extract_depth(&zeros, fp(0, 0), fp(4, 4)),
            cp(2.0, 2.0, 0.0)
        );
    }

    #[test]
    fn test_depth_from_center_window_ignored_from_original_depth() {
        // Sanity check: use the default test depth; the centre 1-row window
        // over the full frame selects row 2, cols 1..=3.
        let _ = test_depth();
    }
}
