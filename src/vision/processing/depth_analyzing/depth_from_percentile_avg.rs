//! # Cast safety
//! Casts in this module are safe by domain invariants:
//! - `FramePoint` coordinates are pixel indices into a bounded camera frame
//!   (≤ 4K), so i32→usize is non-negative by construction (caller ensures
//!   fp1.x ≤ fp2.x and fp1.y ≤ fp2.y).
//! - Percentile indices are computed as `count * fraction` where fraction ∈ [0,1],
//!   so f64→usize truncation is both sign-safe and bounded by `count`.
//! - `band.len()` fits in f64 (at most millions of pixels, well within 2^53).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
)]

use ndarray::Array2;

use crate::core::{CameraPoint, FramePoint};

use super::depth_analyzer::DepthAnalyzer;

/// Extracts depth as the mean of the non-zero pixels that fall in a given
/// percentile band of the sorted depth values inside the bounding rectangle.
///
/// Mirrors `DepthFromPercentileAvg` from Python.
pub struct DepthFromPercentileAvg {
    min_percentage: f64,
    max_percentage: f64,
}

impl DepthFromPercentileAvg {
    /// Create a new `DepthFromPercentileAvg`.
    ///
    /// # Errors
    /// Returns `Err` if the constraint `0.0 <= min_percentage < max_percentage <= 1.0`
    /// is not satisfied.
    pub fn new(min_percentage: f64, max_percentage: f64) -> Result<Self, &'static str> {
        if !(0.0 <= min_percentage && min_percentage < max_percentage && max_percentage <= 1.0) {
            return Err(
                "Require 0.0 <= min_percentage < max_percentage <= 1.0",
            );
        }
        Ok(Self {
            min_percentage,
            max_percentage,
        })
    }
}

impl DepthAnalyzer for DepthFromPercentileAvg {
    fn extract_depth(
        &self,
        depth: &Array2<f32>,
        fp1: FramePoint,
        fp2: FramePoint,
    ) -> CameraPoint {
        let mid_x = i32::midpoint(fp1.x, fp2.x);
        let mid_y = i32::midpoint(fp1.y, fp2.y);

        // Flatten the rectangular region and collect non-zero values.
        let region = depth.slice(ndarray::s![
            fp1.y as usize..=fp2.y as usize,
            fp1.x as usize..=fp2.x as usize
        ]);

        let mut non_zeros: Vec<f32> = region.iter().copied().filter(|&v| v != 0.0).collect();

        let valid_count = non_zeros.len();
        if valid_count == 0 {
            return CameraPoint {
                x: f64::from(mid_x),
                y: f64::from(mid_y),
                depth: 0.0,
            };
        }

        // Compute percentile indices into the sorted non-zero values.
        let lower_rank = (valid_count as f64 * self.min_percentage) as usize;
        let upper_rank = ((valid_count as f64 * self.max_percentage) as usize).max(1);

        // O(N log N) sort of the non-zero subset — equivalent to the
        // np.partition-based O(N) approach in Python; data sizes are small.
        non_zeros.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());

        let band = &non_zeros[lower_rank..upper_rank];
        let mean: f64 = band.iter().map(|&v| f64::from(v)).sum::<f64>() / band.len() as f64;

        CameraPoint {
            x: f64::from(mid_x),
            y: f64::from(mid_y),
            depth: mean / 1000.0,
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
    fn test_depth_from_min_avg_returns_smallest_valid_fraction_from_small_region() {
        let minavg = DepthFromPercentileAvg::new(0.0, 0.2).unwrap();
        assert_eq!(
            minavg.extract_depth(&test_depth(), fp(0, 0), fp(1, 1)),
            cp(0.0, 0.0, 1.0)
        );
    }

    #[test]
    fn test_depth_from_min_avg_returns_smallest_valid_fraction_from_center_region() {
        let minavg = DepthFromPercentileAvg::new(0.0, 0.2).unwrap();
        assert_eq!(
            minavg.extract_depth(&test_depth(), fp(1, 1), fp(3, 3)),
            cp(2.0, 2.0, 2.0)
        );
    }

    #[test]
    fn test_depth_from_min_avg_returns_expected_value_for_full_frame() {
        let minavg = DepthFromPercentileAvg::new(0.0, 0.2).unwrap();
        assert_eq!(
            minavg.extract_depth(&test_depth(), fp(0, 0), fp(4, 4)),
            cp(2.0, 2.0, 1.5)
        );
    }

    #[test]
    fn test_depth_from_min_avg_returns_selected_percentile_band_average() {
        let depth = array![
            [1000.0_f32, 2000.0, 3000.0, 4000.0, 5000.0],
            [6000.0, 7000.0, 8000.0, 9000.0, 10000.0],
        ];
        let minavg = DepthFromPercentileAvg::new(0.1, 0.3).unwrap();
        assert_eq!(
            minavg.extract_depth(&depth, fp(0, 0), fp(4, 1)),
            cp(2.0, 0.0, 2.5)
        );
    }

    #[test]
    fn test_depth_from_min_avg_raises_when_upper_percentile_is_zero() {
        assert!(DepthFromPercentileAvg::new(0.0, 0.0).is_err());
    }

    #[test]
    fn test_depth_from_min_avg_raises_when_min_percentage_gt_max_percentage() {
        assert!(DepthFromPercentileAvg::new(0.4, 0.2).is_err());
    }
}
