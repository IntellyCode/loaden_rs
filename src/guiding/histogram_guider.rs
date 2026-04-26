//! # Cast safety
//! All casts in this module are safe by domain invariants:
//! - `intrinsics.height` and `intrinsics.width` are camera frame dimensions,
//!   always ≤ 1080p, so u32→f32, u32→usize, and f32→usize (after clamping)
//!   are all lossless.
//! - `depth_bin_boundaries` values are derived from pixel-column indices clamped
//!   to `[0, intrinsics.width]`, so the i32→usize cast is sign-safe.
//! - Test helper casts involve small hard-coded constants.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
)]

use ndarray::{Array1, s};

use crate::core::{GuidePoint, MovingEntity};
use crate::hardware::{Intrinsics, NumpyFrame};

use super::Guider;

/// Configuration parameters for [`HistogramGuider`].
#[derive(Debug, Clone, Copy)]
pub struct HistogramGuiderParams {
    pub depth_bins: usize,
    pub top_trim_percent: f32,
    pub bottom_trim_percent: f32,
    pub empty_bin_epsilon: f32,
}

/// Guide target selection based on a depth histogram.
pub struct HistogramGuider {
    pub params: HistogramGuiderParams,
    pub intrinsics: Intrinsics,
    pub top_trim: usize,
    pub bottom_trim: usize,
    /// Length `depth_bins + 1` – x-column boundaries for each bin.
    pub depth_bin_boundaries: Array1<i32>,
    /// Normalisation denominator for each bin (pixels in bin × trimmed height).
    pub bin_counts: Array1<f32>,
    /// Current normalised histogram (one value per bin).
    pub depth_histogram: Array1<f32>,
    pub min_bin: Option<usize>,
    pub default_bin: Option<usize>,
}

impl HistogramGuider {
    #[must_use]
    pub fn new(params: HistogramGuiderParams, intrinsics: Intrinsics) -> Self {
        let top_trim = (intrinsics.height as f32 * params.top_trim_percent) as usize;
        let bottom_trim = (intrinsics.height as f32 * params.bottom_trim_percent) as usize;

        // Compute half HFOV and linspace boundary angles, then project to pixel columns.
        let half_hfov = (intrinsics.width as f32 / (2.0 * intrinsics.fx)).atan();
        let n = params.depth_bins + 1;
        let mut depth_bin_boundaries = Array1::<i32>::zeros(n);
        for i in 0..n {
            // linspace(-half_hfov, half_hfov, n)[i]
            let t = if n == 1 {
                0.0_f32
            } else {
                -half_hfov + (2.0 * half_hfov) * (i as f32 / (n - 1) as f32)
            };
            let px = intrinsics.fx * t.tan() + intrinsics.ppx;
            depth_bin_boundaries[i] = px as i32;
        }

        // Clip to [0, intrinsics.width].
        let width_i = intrinsics.width as i32;
        for v in &mut depth_bin_boundaries {
            *v = (*v).max(0).min(width_i);
        }

        // Compute normalisation counts (column-width × trimmed height).
        let trimmed_height = (intrinsics.height as usize - top_trim - bottom_trim) as f32;
        let mut bin_counts = Array1::<f32>::zeros(params.depth_bins);
        for i in 0..params.depth_bins {
            bin_counts[i] =
                (depth_bin_boundaries[i + 1] - depth_bin_boundaries[i]) as f32 * trimmed_height;
        }

        let depth_histogram = Array1::<f32>::zeros(params.depth_bins);

        Self {
            params,
            intrinsics,
            top_trim,
            bottom_trim,
            depth_bin_boundaries,
            bin_counts,
            depth_histogram,
            min_bin: None,
            default_bin: None,
        }
    }

    /// Update the depth histogram for obstacle avoidance.
    ///
    /// Mirrors `np.add.reduceat(depth_trimmed, boundaries[:-1], axis=1).sum(axis=0)`:
    /// for each row, accumulate column-band sums; then sum across rows.
    pub fn update_histogram(&mut self, depth_frame: &NumpyFrame, half_depth: f32) {
        let data = depth_frame.get_data();
        let h = self.intrinsics.height as usize;
        let row_end = h - self.bottom_trim;
        let n_bins = self.params.depth_bins;

        let mut sums = Array1::<f32>::zeros(n_bins);

        for row in self.top_trim..row_end {
            let row_view = data.slice(s![row, ..]);
            for bin in 0..n_bins {
                let col_start = self.depth_bin_boundaries[bin] as usize;
                let col_end = self.depth_bin_boundaries[bin + 1] as usize;
                for col in col_start..col_end {
                    let v = row_view[col];
                    let contrib = if v >= half_depth { 0.0 } else { half_depth - v };
                    sums[bin] += contrib;
                }
            }
        }

        // Divide by max(bin_counts, 1).
        for bin in 0..n_bins {
            sums[bin] /= self.bin_counts[bin].max(1.0);
        }

        // Subtract the minimum so the emptiest bin is 0.
        let min_val = sums.iter().copied().fold(f32::INFINITY, f32::min);
        let min_val = if min_val.is_infinite() { 0.0 } else { min_val };
        for v in &mut sums {
            *v -= min_val;
        }

        self.depth_histogram = sums;
    }

    /// Select the nearest empty guide bin around the straight path.
    ///
    /// Mirrors Python's `np.searchsorted(boundaries, x, "right") - 1` clamped
    /// to 0, then `np.flatnonzero` + argmin with last-wins tie-break.
    ///
    /// # Panics
    /// Panics if `empty_bins` is empty (i.e., no histogram bins are below the
    /// occupancy threshold).
    pub fn update_min_bin(&mut self, x_human: i32) {
        // searchsorted(boundaries, x_human, "right") - 1, clamped to 0.
        // "right" means the insertion point is after any equal values.
        let boundaries = &self.depth_bin_boundaries;
        // Search in boundaries[1..-1] (all except last element) as Python does.
        let n_full = boundaries.len(); // depth_bins + 1
        let search_slice = boundaries.slice(s![1..n_full - 1]);
        // Count elements in search_slice that are <= x_human (right-side insert).
        let pos = search_slice.iter().filter(|&&b| b <= x_human).count();
        let straight_bin = pos; // already 0-based bin index, already >= 0
        self.default_bin = Some(straight_bin);

        // Collect indices where histogram < epsilon.
        let epsilon = self.params.empty_bin_epsilon;
        let n_bins = self.params.depth_bins;
        let empty_bins: Vec<usize> = (0..n_bins)
            .filter(|&i| self.depth_histogram[i] < epsilon)
            .collect();

        if empty_bins.is_empty() {
            self.min_bin = Some(straight_bin);
            return;
        }

        // Find minimum offset; pick last (highest index) when tied.
        let min_offset = empty_bins
            .iter()
            .map(|&i| (i as isize - straight_bin as isize).unsigned_abs())
            .min()
            .unwrap();

        let chosen = empty_bins
            .iter()
            .copied()
            .rfind(|&i| (i as isize - straight_bin as isize).unsigned_abs() == min_offset)
            .unwrap();

        self.min_bin = Some(chosen);
    }
}

impl Guider for HistogramGuider {
    fn point(
        &mut self,
        moving_entity: &MovingEntity,
        _x1: usize,
        _x2: usize,
        depth_frame: &NumpyFrame,
    ) -> GuidePoint {
        let half_depth = moving_entity.point.depth as f32 / 2.0;
        self.update_histogram(depth_frame, half_depth);
        self.update_min_bin(moving_entity.point.x as i32);

        let bin = self.min_bin.unwrap_or(0);
        let x = f64::from(self.depth_bin_boundaries[bin] + self.depth_bin_boundaries[bin + 1]) / 2.0;
        let y = f64::from(self.intrinsics.height) / 2.0;

        GuidePoint {
            point: crate::core::CameraPoint {
                x,
                y,
                depth: f64::from(half_depth),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;
    use ndarray::{array, Array2, s};

    use super::*;
    use crate::core::{CameraPoint, GuidePoint, MovingEntity};
    use crate::hardware::{DistortionModel, Intrinsics, NumpyFrame};

    fn default_params() -> HistogramGuiderParams {
        HistogramGuiderParams {
            depth_bins: 3,
            top_trim_percent: 0.0,
            bottom_trim_percent: 0.0,
            empty_bin_epsilon: 0.5,
        }
    }

    /// Mirrors Python's `_FakeIntrinsics(width, height)`:
    /// fx=width, fy=width, ppx=width/2, ppy=height/2.
    fn fake_intrinsics(width: u32, height: u32) -> Intrinsics {
        Intrinsics {
            width,
            height,
            fx: width as f32,
            fy: width as f32,
            ppx: width as f32 / 2.0,
            ppy: height as f32 / 2.0,
            coeffs: [0.0; 5],
            model: DistortionModel::None,
        }
    }

    fn default_guider() -> HistogramGuider {
        HistogramGuider::new(default_params(), fake_intrinsics(30, 10))
    }

    // -----------------------------------------------------------------------
    // test_update_min_bin_returns_nearest_empty_bin
    // -----------------------------------------------------------------------
    #[test]
    fn test_update_min_bin_returns_nearest_empty_bin() {
        let mut guider = default_guider();
        guider.depth_bin_boundaries = array![0, 10, 20, 30];
        guider.depth_histogram = array![1.0_f32, 1.0, 0.0];

        guider.update_min_bin(15);

        assert_eq!(guider.default_bin, Some(1));
        assert_eq!(guider.min_bin, Some(2));
    }

    // -----------------------------------------------------------------------
    // test_update_min_bin_keeps_leftmost_bin_when_human_is_left_of_frame
    // -----------------------------------------------------------------------
    #[test]
    fn test_update_min_bin_keeps_leftmost_bin_when_human_is_left_of_frame() {
        let mut guider = default_guider();
        guider.depth_bin_boundaries = array![0, 10, 20, 30];
        guider.depth_histogram = array![0.0_f32, 1.0, 1.0];

        guider.update_min_bin(-5);

        assert_eq!(guider.default_bin, Some(0));
        assert_eq!(guider.min_bin, Some(0));
    }

    // -----------------------------------------------------------------------
    // test_update_min_bin_keeps_straight_bin_when_no_empty_bins_at_all
    // -----------------------------------------------------------------------
    #[test]
    fn test_update_min_bin_keeps_straight_bin_when_no_empty_bins_at_all() {
        let mut guider = default_guider();
        guider.depth_bin_boundaries = array![0, 10, 20, 30];
        guider.depth_histogram = array![1.0_f32, 1.0, 1.0];

        guider.update_min_bin(15);

        assert_eq!(guider.default_bin, Some(1));
        assert_eq!(guider.min_bin, Some(1));
    }

    // -----------------------------------------------------------------------
    // test_point_returns_half_depth_and_center_y
    // -----------------------------------------------------------------------
    #[test]
    fn test_point_returns_half_depth_and_center_y() {
        let intrinsics = fake_intrinsics(6, 4);
        let mut guider = HistogramGuider::new(default_params(), intrinsics);
        let depth_frame = NumpyFrame::new(Array2::ones((4, 6)));
        let entity = MovingEntity {
            point: CameraPoint { x: 3.0, y: 2.0, depth: 4.0 },
            track_id: 1,
        };

        let guide_point = guider.point(&entity, 0, 0, &depth_frame);

        assert_abs_diff_eq!(guide_point.point.depth, 2.0, epsilon = 1e-9);
        assert_abs_diff_eq!(guide_point.point.y, 2.0, epsilon = 1e-9);
        assert!(guide_point.point.x >= 0.0 && guide_point.point.x <= f64::from(intrinsics.width));
    }

    // -----------------------------------------------------------------------
    // test_point_keeps_straight_bin_for_current_histogram_policy
    // -----------------------------------------------------------------------
    #[test]
    fn test_point_keeps_straight_bin_for_current_histogram_policy() {
        let intrinsics = fake_intrinsics(30, 10);
        let mut guider = HistogramGuider::new(default_params(), intrinsics);
        guider.top_trim = 0;
        guider.bottom_trim = 0;
        guider.depth_bin_boundaries = array![0, 10, 20, 30];
        guider.bin_counts = array![100.0_f32, 100.0, 100.0];

        // depth[:, 0:10] = 1.0, depth[:, 10:20] = 2.0, depth[:, 20:30] = 1.0
        let mut depth = Array2::<f32>::ones((10, 30));
        depth.slice_mut(s![.., 10..20]).fill(2.0);
        let depth_frame = NumpyFrame::new(depth);
        let entity = MovingEntity {
            point: CameraPoint { x: 15.0, y: 5.0, depth: 4.0 },
            track_id: 2,
        };

        let guide_point = guider.point(&entity, 0, 0, &depth_frame);

        assert_eq!(guider.default_bin, Some(1));
        assert_eq!(guider.min_bin, Some(1));
        assert_eq!(
            guide_point,
            GuidePoint {
                point: CameraPoint { x: 15.0, y: 5.0, depth: 2.0 }
            }
        );
    }
}
