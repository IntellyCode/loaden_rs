// Cast safety: all camera-derived values ≤ 1080p; depth bin boundaries clamped to [0, width].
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
    /// x-column boundaries for each bin (length `depth_bins + 1`).
    pub depth_bin_boundaries: Array1<i32>,
    /// Normalisation denominator per bin (pixels × trimmed height).
    pub bin_counts: Array1<f32>,
    pub depth_histogram: Array1<f32>,
    pub min_bin: Option<usize>,
    pub default_bin: Option<usize>,
}

impl HistogramGuider {
    #[must_use]
    pub fn new(params: HistogramGuiderParams, intrinsics: Intrinsics) -> Self {
        let top_trim = (intrinsics.height as f32 * params.top_trim_percent) as usize;
        let bottom_trim = (intrinsics.height as f32 * params.bottom_trim_percent) as usize;

        let half_hfov = (intrinsics.width as f32 / (2.0 * intrinsics.fx)).atan();
        let n = params.depth_bins + 1;
        let width_i = intrinsics.width as i32;
        let depth_bin_boundaries = Array1::from_shape_fn(n, |i| {
            let t = if n == 1 { 0.0_f32 }
                else { -half_hfov + (2.0 * half_hfov) * (i as f32 / (n - 1) as f32) };
            (intrinsics.fx * t.tan() + intrinsics.ppx) as i32
        }).mapv(|v: i32| v.max(0).min(width_i));

        let trimmed_height = (intrinsics.height as usize - top_trim - bottom_trim) as f32;
        let bin_counts = Array1::from_shape_fn(params.depth_bins, |i| {
            (depth_bin_boundaries[i + 1] - depth_bin_boundaries[i]) as f32 * trimmed_height
        });

        Self {
            params,
            intrinsics,
            top_trim,
            bottom_trim,
            depth_bin_boundaries,
            bin_counts,
            depth_histogram: Array1::<f32>::zeros(params.depth_bins),
            min_bin: None,
            default_bin: None,
        }
    }

    /// Update the depth histogram.
    ///
    /// Mirrors `np.add.reduceat(depth_trimmed, boundaries[:-1], axis=1).sum(axis=0)`.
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
                sums[bin] += row_view.slice(s![col_start..col_end])
                    .iter()
                    .map(|&v| if v >= half_depth { 0.0 } else { half_depth - v })
                    .sum::<f32>();
            }
        }

        for (s, &c) in sums.iter_mut().zip(self.bin_counts.iter()) {
            *s /= c.max(1.0);
        }
        let min_val = sums.iter().copied().fold(f32::INFINITY, f32::min);
        let min_val = if min_val.is_infinite() { 0.0 } else { min_val };
        sums.mapv_inplace(|v| v - min_val);
        self.depth_histogram = sums;
    }

    /// Select the nearest empty guide bin around the straight path.
    ///
    /// Mirrors Python's `np.searchsorted(boundaries, x, "right") - 1` clamped to 0,
    /// then `np.flatnonzero` + argmin with last-wins tie-break.
    pub fn update_min_bin(&mut self, x_human: i32) {
        let boundaries = &self.depth_bin_boundaries;
        let n_full = boundaries.len();
        let search_slice = boundaries.slice(s![1..n_full - 1]);
        let straight_bin = search_slice.iter().filter(|&&b| b <= x_human).count();
        self.default_bin = Some(straight_bin);

        let epsilon = self.params.empty_bin_epsilon;
        let n_bins = self.params.depth_bins;
        let empty_bins: Vec<usize> = (0..n_bins)
            .filter(|&i| self.depth_histogram[i] < epsilon)
            .collect();

        if empty_bins.is_empty() {
            self.min_bin = Some(straight_bin);
            return;
        }

        let min_offset = empty_bins.iter()
            .map(|&i| (i as isize - straight_bin as isize).unsigned_abs())
            .min()
            .unwrap();
        let chosen = empty_bins.iter().copied()
            .rfind(|&i| (i as isize - straight_bin as isize).unsigned_abs() == min_offset)
            .unwrap();
        self.min_bin = Some(chosen);
    }
}

impl Guider for HistogramGuider {
    fn point(&mut self, moving_entity: &MovingEntity, _x1: usize, _x2: usize, depth_frame: &NumpyFrame) -> GuidePoint {
        let half_depth = moving_entity.point.depth as f32 / 2.0;
        self.update_histogram(depth_frame, half_depth);
        self.update_min_bin(moving_entity.point.x as i32);
        let bin = self.min_bin.unwrap_or(0);
        GuidePoint {
            point: crate::core::CameraPoint {
                x: f64::from(self.depth_bin_boundaries[bin] + self.depth_bin_boundaries[bin + 1]) / 2.0,
                y: f64::from(self.intrinsics.height) / 2.0,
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

    /// Mirrors Python's `_FakeIntrinsics(width, height)`: fx=width, fy=width, ppx=width/2, ppy=height/2.
    fn fake_intrinsics(width: u32, height: u32) -> Intrinsics {
        Intrinsics {
            width, height,
            fx: width as f32, fy: width as f32,
            ppx: width as f32 / 2.0, ppy: height as f32 / 2.0,
            coeffs: [0.0; 5],
            model: DistortionModel::None,
        }
    }

    fn default_guider() -> HistogramGuider {
        HistogramGuider::new(default_params(), fake_intrinsics(30, 10))
    }

    #[test]
    fn test_update_min_bin_returns_nearest_empty_bin() {
        let mut guider = default_guider();
        guider.depth_bin_boundaries = array![0, 10, 20, 30];
        guider.depth_histogram = array![1.0_f32, 1.0, 0.0];
        guider.update_min_bin(15);
        assert_eq!(guider.default_bin, Some(1));
        assert_eq!(guider.min_bin, Some(2));
    }

    #[test]
    fn test_update_min_bin_keeps_leftmost_bin_when_human_is_left_of_frame() {
        let mut guider = default_guider();
        guider.depth_bin_boundaries = array![0, 10, 20, 30];
        guider.depth_histogram = array![0.0_f32, 1.0, 1.0];
        guider.update_min_bin(-5);
        assert_eq!(guider.default_bin, Some(0));
        assert_eq!(guider.min_bin, Some(0));
    }

    #[test]
    fn test_update_min_bin_keeps_straight_bin_when_no_empty_bins_at_all() {
        let mut guider = default_guider();
        guider.depth_bin_boundaries = array![0, 10, 20, 30];
        guider.depth_histogram = array![1.0_f32, 1.0, 1.0];
        guider.update_min_bin(15);
        assert_eq!(guider.default_bin, Some(1));
        assert_eq!(guider.min_bin, Some(1));
    }

    #[test]
    fn test_point_returns_half_depth_and_center_y() {
        let intrinsics = fake_intrinsics(6, 4);
        let mut guider = HistogramGuider::new(default_params(), intrinsics);
        let depth_frame = NumpyFrame::new(Array2::ones((4, 6)));
        let entity = MovingEntity { point: CameraPoint { x: 3.0, y: 2.0, depth: 4.0 }, track_id: 1 };
        let guide_point = guider.point(&entity, 0, 0, &depth_frame);
        assert_abs_diff_eq!(guide_point.point.depth, 2.0, epsilon = 1e-9);
        assert_abs_diff_eq!(guide_point.point.y, 2.0, epsilon = 1e-9);
        assert!(guide_point.point.x >= 0.0 && guide_point.point.x <= f64::from(intrinsics.width));
    }

    #[test]
    fn test_point_keeps_straight_bin_for_current_histogram_policy() {
        let intrinsics = fake_intrinsics(30, 10);
        let mut guider = HistogramGuider::new(default_params(), intrinsics);
        guider.top_trim = 0;
        guider.bottom_trim = 0;
        guider.depth_bin_boundaries = array![0, 10, 20, 30];
        guider.bin_counts = array![100.0_f32, 100.0, 100.0];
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
        assert_eq!(guide_point, GuidePoint {
            point: CameraPoint { x: 15.0, y: 5.0, depth: 2.0 }
        });
    }
}
