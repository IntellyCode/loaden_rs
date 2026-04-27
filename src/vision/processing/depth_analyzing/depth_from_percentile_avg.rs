//! Depth as mean of a percentile band of non-zero pixels; all casts safe within ≤4K frame bounds.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss, clippy::cast_sign_loss)]

use std::cell::RefCell;

use ndarray::Array2;
use crate::core::{CameraPoint, FramePoint};
use super::depth_analyzer::DepthAnalyzer;

/// Extracts depth as the mean of non-zero pixels in a given percentile band.
pub struct DepthFromPercentileAvg {
    min_percentage: f64,
    max_percentage: f64,
    /// Reusable scratch buffer for non-zero pixels; avoids per-call allocation.
    scratch: RefCell<Vec<u16>>,
}

impl DepthFromPercentileAvg {
    /// # Errors
    /// Returns `Err` if `0.0 <= min_percentage < max_percentage <= 1.0` is not satisfied.
    pub fn new(min_percentage: f64, max_percentage: f64) -> Result<Self, &'static str> {
        if !(0.0 <= min_percentage && min_percentage < max_percentage && max_percentage <= 1.0) {
            return Err("Require 0.0 <= min_percentage < max_percentage <= 1.0");
        }
        Ok(Self { min_percentage, max_percentage, scratch: RefCell::new(Vec::new()) })
    }
}

impl DepthAnalyzer for DepthFromPercentileAvg {
    fn extract_depth(&self, depth: &Array2<u16>, fp1: FramePoint, fp2: FramePoint) -> CameraPoint {
        let (h, w) = (depth.shape()[0] as i32, depth.shape()[1] as i32);
        let x1 = fp1.x.clamp(0, w - 1);
        let x2 = fp2.x.clamp(0, w - 1);
        let y1 = fp1.y.clamp(0, h - 1);
        let y2 = fp2.y.clamp(0, h - 1);
        let (x1, x2) = (x1.min(x2), x1.max(x2));
        let (y1, y2) = (y1.min(y2), y1.max(y2));
        let mid_x = i32::midpoint(x1, x2);
        let mid_y = i32::midpoint(y1, y2);
        let region = depth.slice(ndarray::s![
            y1 as usize..=y2 as usize,
            x1 as usize..=x2 as usize
        ]);

        let mut scratch = self.scratch.borrow_mut();
        scratch.clear();
        scratch.extend(region.iter().copied().filter(|&v| v != 0));
        let valid_count = scratch.len();
        if valid_count == 0 {
            return CameraPoint { x: f64::from(mid_x), y: f64::from(mid_y), depth: 0.0 };
        }

        let lower = (valid_count as f64 * self.min_percentage) as usize;
        let upper = ((valid_count as f64 * self.max_percentage) as usize).max(1);

        // O(n) expected quickselect instead of O(n log n) full sort.
        // Partition so scratch[upper-1] is the (upper-1)-th order statistic.
        let upper_idx = upper.saturating_sub(1).min(scratch.len() - 1);
        scratch.select_nth_unstable(upper_idx);
        // Within the prefix [0..=upper_idx], partition so scratch[lower] is the lower-th order statistic.
        if lower > 0 && lower <= upper_idx {
            scratch[..=upper_idx].select_nth_unstable(lower);
        }

        let band = &scratch[lower..=upper_idx];
        let mean = band.iter().map(|&v| f64::from(v)).sum::<f64>() / band.len() as f64;
        CameraPoint { x: f64::from(mid_x), y: f64::from(mid_y), depth: mean / 1000.0 }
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
    fn test_depth_from_min_avg_returns_smallest_valid_fraction_from_small_region() {
        let minavg = DepthFromPercentileAvg::new(0.0, 0.2).unwrap();
        assert_eq!(minavg.extract_depth(&depth(), fp(0, 0), fp(1, 1)), cp(0.0, 0.0, 1.0));
    }

    #[test]
    fn test_depth_from_min_avg_returns_smallest_valid_fraction_from_center_region() {
        let minavg = DepthFromPercentileAvg::new(0.0, 0.2).unwrap();
        assert_eq!(minavg.extract_depth(&depth(), fp(1, 1), fp(3, 3)), cp(2.0, 2.0, 2.0));
    }

    #[test]
    fn test_depth_from_min_avg_returns_expected_value_for_full_frame() {
        let minavg = DepthFromPercentileAvg::new(0.0, 0.2).unwrap();
        assert_eq!(minavg.extract_depth(&depth(), fp(0, 0), fp(4, 4)), cp(2.0, 2.0, 1.5));
    }

    #[test]
    fn test_depth_from_min_avg_returns_selected_percentile_band_average() {
        let d = array![
            [1000u16, 2000, 3000, 4000, 5000],
            [6000, 7000, 8000, 9000, 10000],
        ];
        let minavg = DepthFromPercentileAvg::new(0.1, 0.3).unwrap();
        assert_eq!(minavg.extract_depth(&d, fp(0, 0), fp(4, 1)), cp(2.0, 0.0, 2.5));
    }

    #[test]
    fn test_depth_from_min_avg_raises_when_upper_percentile_is_zero() {
        assert!(DepthFromPercentileAvg::new(0.0, 0.0).is_err());
    }

    #[test]
    fn test_depth_from_min_avg_raises_when_min_percentage_gt_max_percentage() {
        assert!(DepthFromPercentileAvg::new(0.4, 0.2).is_err());
    }

    #[test]
    fn test_depth_from_percentile_avg_does_not_panic_when_bbox_exceeds_frame_bounds() {
        let minavg = DepthFromPercentileAvg::new(0.0, 1.0).unwrap();
        let d = array![
            [1000u16, 2000, 3000],
            [4000,    5000, 6000],
            [7000,    8000, 9000],
        ];
        // fp2 way past the 3×3 frame — must clamp, not panic
        let result = minavg.extract_depth(&d, fp(0, 0), fp(10000, 10000));
        assert!(result.depth > 0.0, "expected non-zero depth from fully valid frame");
    }
}
