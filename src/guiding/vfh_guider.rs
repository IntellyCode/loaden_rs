//! # VFH Guider
//!
//! Guide target selection using the VFH (Vector Field Histogram) pipeline
//! backed by the pre-compiled `vfh_histogram_kernel` and `vfh_cost_kernel`
//! functions from `vfh_kernel.rs`.
//!
//! This is a direct port of `robot/guiding/vfh_guider.py` (git-branch
//! `tests/vfh-kernel-optimized`, the authoritative version).
//!
//! # Cast safety
//! All casts in this module are safe by domain invariants:
//! - Image dimensions ≤ 1080p, so all `usize`/`u32`/`f32` conversions are lossless.
//! - Depth values from `NumpyFrame` (f32, mm) are clamped to `[0, 65535]` before
//!   `as u16` cast.
//! - `bin_count` is derived from `180/angular_resolution_deg`, always ≤ 360.
//! - EMA alpha from config is validated to be in `(0, 1]`.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
)]

use ndarray::{Array1, Array2, s};

use crate::config::VfhGuiderSchema;
use crate::core::{CameraPoint, GuidePoint, MovingEntity};
use crate::guiding::vfh_kernel::{vfh_cost_kernel, vfh_histogram_kernel};
use crate::hardware::{Intrinsics, NumpyFrame};
use crate::utils::exp_moving_avg::EmaScalar;

use super::Guider;

// ---------------------------------------------------------------------------
// VfhGuiderParams
// ---------------------------------------------------------------------------

/// Configuration parameters for [`VfhGuider`].
///
/// Mirrors `VfhGuiderParams` / `VfhGuiderSchema` from the Python branch.
#[derive(Debug, Clone, Copy)]
pub struct VfhGuiderParams {
    pub angular_resolution_deg: f64,
    pub top_trim_percent: f64,
    pub bottom_trim_percent: f64,
    pub robot_width_meters: f64,
    pub risk_horizon_meters: f64,
    pub guide_angle_smoothing: f64,
    /// Maximum depth (metres) at which a human-bbox pixel is masked from the
    /// obstacle histogram.  Corresponds to `masked_max_distance` in the Python
    /// git-branch config.
    pub masked_max_distance: f64,
}

impl From<VfhGuiderSchema> for VfhGuiderParams {
    fn from(s: VfhGuiderSchema) -> Self {
        Self {
            angular_resolution_deg: s.angular_resolution_deg,
            top_trim_percent: s.top_trim_percent,
            bottom_trim_percent: s.bottom_trim_percent,
            robot_width_meters: s.robot_width_meters,
            risk_horizon_meters: s.risk_horizon_meters,
            guide_angle_smoothing: s.guide_angle_smoothing,
            masked_max_distance: s.masked_max_distance,
        }
    }
}

// ---------------------------------------------------------------------------
// VfhGuider
// ---------------------------------------------------------------------------

/// Guide target selection using the VFH pipeline.
///
/// Pre-allocates all working buffers in [`VfhGuider::new`] to avoid
/// per-frame allocation.  Implements [`Guider`].
pub struct VfhGuider {
    // ---- params & intrinsics ----
    pub params: VfhGuiderParams,
    pub intrinsics: Intrinsics,

    // ---- trimmed image dims ----
    pub trimmed_height: usize,
    pub width: usize,

    // ---- derived scalars (computed once) ----
    pub half_hfov: f32,
    pub bin_count: usize,
    pub real_angular_res_rad: f32,
    pub inv_real_angular_res_rad: f32,
    pub exponent_scalar: f32,
    pub top_trim: usize,
    pub bottom_trim: usize,

    // ---- lookup arrays ----
    /// Horizontal angle of each pixel column (width elements, f32).
    pub horizontal_angles_lookup: Array1<f32>,
    /// w·cos(x)·cos(y) table; shape `(trimmed_height, width)`.
    pub wcosxcosy_lookup: Array2<f32>,
    /// Valid-pixel mask; shape `(trimmed_height, width)` — kept for visualiser.
    pub valid_pixel_mask: Array2<bool>,

    // ---- histogram accumulators (size bin_count + 1) ----
    pub histogram_accum_view: Array1<f32>,
    pub contribution_counts_accum_view: Array1<i32>,

    // ---- histogram views (size bin_count) ----
    pub histogram: Array1<f32>,
    pub contribution_counts: Array1<i32>,

    // ---- usable-range view (size bin_count - 6) ----
    pub histogram_usable_view: Array1<f32>,

    // ---- cost-pass buffers ----
    /// Per-usable-bin unsafe mask (hysteresis state).
    pub unsafe_bin_mask: Array1<bool>,
    /// Cost output buffer for cost kernel.
    pub hist_buffer2_f32: Array1<f32>,

    // ---- angle boundaries ----
    /// linspace(-half_hfov, half_hfov, bin_count + 1)
    pub angle_boundaries: Array1<f32>,
    /// angle_boundaries[3..-4] — left boundaries for usable bins.
    pub left_angle_boundaries: Array1<f32>,
    /// angle_boundaries[4..-3] — right boundaries for usable bins.
    pub right_angle_boundaries: Array1<f32>,
    /// Pixel-column projection of angle_boundaries (for visualiser).
    pub pixel_boundaries: Array1<i32>,

    // ---- threshold / hysteresis (updated each frame) ----
    pub threshold: f64,
    pub hyst_offset: f64,

    // ---- guide angle EMA ----
    pub guide_angle: EmaScalar,

    // ---- previous smoothed angle (prev_angle in Python) ----
    prev_angle: f64,
}

impl VfhGuider {
    // -----------------------------------------------------------------------
    // Class-level constants (Python class attributes)
    // -----------------------------------------------------------------------

    /// Epsilon added to robot_width_meters before computing expansion angles.
    pub const ROBOT_WIDTH_EPSILON: f64 = 0.01;
    /// Decay rate scalar: `exponent_scalar = -1 / (HORIZON_DECAY_SCALAR * horizon_m * 1000)`.
    pub const HORIZON_DECAY_SCALAR: f64 = 0.10;
    /// Fraction of spread added to min_avg to derive the unsafe threshold.
    pub const MARK_BIN_THRESH_PRCNT: f64 = 0.10;
    /// Fraction of spread used as the hysteresis offset around the threshold.
    pub const MARK_BIN_HYST_PRCNT: f64 = 0.04;
    /// Cost-function weight for the goal-angle term.
    pub const CFUNC_GOAL_W: f64 = 5.0;
    /// Cost-function weight for the previous-angle continuity term.
    pub const CFUNC_PREV_W: f64 = 3.0;

    // -----------------------------------------------------------------------
    // Constructor
    // -----------------------------------------------------------------------

    /// Build a `VfhGuider` from params and camera intrinsics.
    ///
    /// Pre-allocates all working buffers and computes lookup tables.
    ///
    /// # Panics
    /// Panics if `bin_count < 7` (cannot form a usable view of size `bin_count - 6`)
    /// or if `guide_angle_smoothing` is not in `(0, 1]`.
    #[must_use]
    pub fn new(params: VfhGuiderParams, intrinsics: &Intrinsics, height: usize, width: usize) -> Self {
        let top_trim = (height as f64 * params.top_trim_percent) as usize;
        let bottom_trim = (height as f64 * params.bottom_trim_percent) as usize;
        let trimmed_height = height.saturating_sub(top_trim + bottom_trim);

        // Derived scalars — mirror Python __init__
        let half_hfov = (width as f32 / (2.0 * intrinsics.fx)).atan();
        let bin_count = (2.0 * half_hfov.to_degrees() as f64 / params.angular_resolution_deg).round() as usize;
        let bin_count = bin_count.max(7); // need at least bin_count-6 ≥ 1 usable bins
        let real_angular_res_rad = 2.0 * half_hfov / bin_count as f32;
        let inv_real_angular_res_rad = 1.0 / real_angular_res_rad;
        let exponent_scalar = (-1.0 / (Self::HORIZON_DECAY_SCALAR * params.risk_horizon_meters * 1000.0)) as f32;

        // Allocate histogram buffers
        let histogram_accum_view = Array1::<f32>::zeros(bin_count + 1);
        let contribution_counts_accum_view = Array1::<i32>::zeros(bin_count + 1);
        let histogram = Array1::<f32>::zeros(bin_count);
        let contribution_counts = Array1::<i32>::zeros(bin_count);
        let usable_len = bin_count - 6;
        let histogram_usable_view = Array1::<f32>::zeros(usable_len);

        // Cost-pass buffers
        let unsafe_bin_mask = Array1::<bool>::from_elem(usable_len, false);
        let hist_buffer2_f32 = Array1::<f32>::zeros(usable_len);

        // Angle boundaries: linspace(-half_hfov, half_hfov, bin_count + 1)
        let n_bounds = bin_count + 1;
        let angle_boundaries = Array1::from_shape_fn(n_bounds, |i| {
            if n_bounds == 1 {
                0.0_f32
            } else {
                -half_hfov + 2.0 * half_hfov * (i as f32 / (n_bounds - 1) as f32)
            }
        });

        // left = angle_boundaries[3..-4], right = angle_boundaries[4..-3]
        // These are the boundaries of the usable bins.
        let left_angle_boundaries = angle_boundaries.slice(s![3..n_bounds - 4]).to_owned();
        let right_angle_boundaries = angle_boundaries.slice(s![4..n_bounds - 3]).to_owned();

        // Pixel boundaries: fx * tan(angle) + ppx, clamped to [0, width]
        let fx = intrinsics.fx;
        let ppx = intrinsics.ppx;
        let width_i = width as i32;
        let mut pixel_boundaries = Array1::<i32>::from_shape_fn(n_bounds, |i| {
            (fx * angle_boundaries[i].tan() + ppx) as i32
        });
        pixel_boundaries[0] = pixel_boundaries[0].max(0);
        pixel_boundaries[n_bounds - 1] = pixel_boundaries[n_bounds - 1].min(width_i);

        // Lookup tables (filled by _compute_lookups)
        let horizontal_angles_lookup = Array1::<f32>::zeros(width);
        let wcosxcosy_lookup = Array2::<f32>::zeros((trimmed_height, width));
        let valid_pixel_mask = Array2::<bool>::from_elem((trimmed_height, width), false);

        // EMA
        let guide_angle = EmaScalar::new(params.guide_angle_smoothing, 0.0)
            .expect("guide_angle_smoothing must be in (0, 1]");

        let mut guider = Self {
            params,
            intrinsics: *intrinsics,
            trimmed_height,
            width,
            half_hfov,
            bin_count,
            real_angular_res_rad,
            inv_real_angular_res_rad,
            exponent_scalar,
            top_trim,
            bottom_trim,
            horizontal_angles_lookup,
            wcosxcosy_lookup,
            valid_pixel_mask,
            histogram_accum_view,
            contribution_counts_accum_view,
            histogram,
            contribution_counts,
            histogram_usable_view,
            unsafe_bin_mask,
            hist_buffer2_f32,
            angle_boundaries,
            left_angle_boundaries,
            right_angle_boundaries,
            pixel_boundaries,
            threshold: 0.0,
            hyst_offset: 0.0,
            guide_angle,
            prev_angle: 0.0,
        };

        guider._compute_lookups();
        guider
    }

    // -----------------------------------------------------------------------
    // Lookup table computation
    // -----------------------------------------------------------------------

    /// Populate `horizontal_angles_lookup` and `wcosxcosy_lookup`.
    ///
    /// Port of Python `_compute_lookups()`:
    /// ```python
    /// cosx = fx / sqrt(fx² + (x - ppx)²)
    /// cosy = fy / sqrt(fy² + (y - ppy)²)
    /// wcosxcosy = cosx * cosy * (robot_width + epsilon) * 1000 / 2
    /// horizontal_angles = arctan((x - ppx) / fx) + half_hfov
    /// ```
    fn _compute_lookups(&mut self) {
        let fx = self.intrinsics.fx;
        let fy = self.intrinsics.fy;
        let ppx = self.intrinsics.ppx;
        let ppy = self.intrinsics.ppy;
        let half_w_mm = ((self.params.robot_width_meters + Self::ROBOT_WIDTH_EPSILON) * 1000.0 / 2.0) as f32;
        let half_hfov = self.half_hfov;

        // horizontal_angles_lookup[col] = arctan((col - ppx) / fx) + half_hfov
        for col in 0..self.width {
            let dx = col as f32 - ppx;
            self.horizontal_angles_lookup[col] = (dx / fx).atan() + half_hfov;
        }

        // wcosxcosy_lookup[row, col] = cosx(col) * cosy(row) * half_w_mm
        let height = self.trimmed_height;
        let width = self.width;
        for row in 0..height {
            let dy = row as f32 - ppy;
            let cosy = fy / (fy * fy + dy * dy).sqrt();
            for col in 0..width {
                let dx = col as f32 - ppx;
                let cosx = fx / (fx * fx + dx * dx).sqrt();
                self.wcosxcosy_lookup[(row, col)] = cosx * cosy * half_w_mm;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Public API
    // -----------------------------------------------------------------------

    /// Update the guide-angle EMA from a `MovingEntity` without running the full
    /// pipeline.  Used as a fallback when depth data is unavailable.
    ///
    /// Mirrors Python `update_angle(moving_entity)`.
    pub fn update_angle(&mut self, moving_entity: &MovingEntity) {
        let goal_h_angle = ((moving_entity.point.x - f64::from(self.intrinsics.ppx))
            / f64::from(self.intrinsics.fx))
            .atan();
        self.guide_angle.update(goal_h_angle);
    }

    /// Run the full VFH pipeline and return a `GuidePoint`.
    ///
    /// * `x1`, `x2` — left/right pixel columns of the human bounding box (used
    ///   for obstacle masking via `masked_max_distance`).
    ///
    /// Mirrors Python `point(moving_entity, x1, x2, depth_frame)`.
    pub fn point(
        &mut self,
        moving_entity: &MovingEntity,
        x1: usize,
        x2: usize,
        depth_frame: &NumpyFrame,
    ) -> GuidePoint {
        let h = self.intrinsics.height as usize;

        // 1. Trim and convert depth frame to u16 (mm).
        //    NumpyFrame stores f32 (already in mm from DepthFrame::to_numpy_frame).
        let depth_f32 = depth_frame.get_data();
        let row_start = self.top_trim;
        let row_end = h - self.bottom_trim;
        // Build a trimmed u16 view — clamp f32 values to [0, 65535].
        let trimmed_height = row_end - row_start;
        let width = self.width;

        // Use ndarray to slice and cast to u16.
        let depth_trimmed: Array2<u16> = {
            let slice = depth_f32.slice(s![row_start..row_end, ..]);
            Array2::from_shape_fn((trimmed_height, width), |(r, c)| {
                let v = slice[(r, c)];
                if v <= 0.0 { 0u16 } else if v >= 65535.0 { 65535u16 } else { v as u16 }
            })
        };

        // 2. Compute bbox columns (Python: left_col = max(0, min(x1, x2))).
        let left_col = x1.min(x2);
        let right_col = x1.max(x2).min(width.saturating_sub(1));

        // 3. mask_threshold_mm — from git-branch: masked_max_distance * 1000
        let mask_threshold_mm = (self.params.masked_max_distance * 1000.0) as f32;

        // 4. goal_depth_mm
        let goal_depth_mm = (moving_entity.point.depth * 1000.0) as f32;

        // 5. Call histogram kernel.
        let (min_avg, _max_avg, spread) = vfh_histogram_kernel(
            &depth_trimmed.view(),
            &self.horizontal_angles_lookup.view(),
            &self.wcosxcosy_lookup.view(),
            &mut self.valid_pixel_mask.view_mut(),
            self.exponent_scalar,
            self.inv_real_angular_res_rad,
            self.bin_count,
            goal_depth_mm,
            left_col,
            right_col,
            mask_threshold_mm,
            &mut self.histogram_accum_view.view_mut(),
            &mut self.contribution_counts_accum_view.view_mut(),
            &mut self.histogram.view_mut(),
            &mut self.contribution_counts.view_mut(),
            &mut self.histogram_usable_view.view_mut(),
            self.params.risk_horizon_meters as f32,
        );

        // 6. Update threshold / hyst_offset.
        self.hyst_offset = Self::MARK_BIN_HYST_PRCNT * spread;
        self.threshold = min_avg + Self::MARK_BIN_THRESH_PRCNT * spread;

        // 7. goal_h_angle = atan2(entity.x - ppx, fx)  [Python uses atan2(dx, fx)]
        let goal_h_angle = ((moving_entity.point.x - f64::from(self.intrinsics.ppx))
            / f64::from(self.intrinsics.fx))
            .atan();

        // 8. Call cost kernel.
        let angle = vfh_cost_kernel(
            goal_h_angle,
            self.prev_angle,
            &self.left_angle_boundaries.view(),
            &self.right_angle_boundaries.view(),
            Self::CFUNC_GOAL_W,
            Self::CFUNC_PREV_W,
            self.threshold,
            self.hyst_offset,
            &self.histogram_usable_view.view(),
            &mut self.unsafe_bin_mask.view_mut(),
            &mut self.hist_buffer2_f32.view_mut(),
        );

        // 9. Update EMA and prev_angle.
        self.guide_angle.update(angle);
        self.prev_angle = self.guide_angle.as_f64();

        // 10. Convert guide angle to pixel-space GuidePoint.
        //     Python: x = width/2 + tan(guide_angle) * fx
        let smoothed = self.guide_angle.as_f64();
        let guide_x = f64::from(self.intrinsics.width) / 2.0
            + smoothed.tan() * f64::from(self.intrinsics.fx);
        let guide_y = f64::from(self.intrinsics.height) / 2.0;
        let half_goal_depth = moving_entity.point.depth / 2.0;

        GuidePoint {
            point: CameraPoint {
                x: guide_x,
                y: guide_y,
                depth: half_goal_depth,
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Guider trait impl
// ---------------------------------------------------------------------------

impl Guider for VfhGuider {
    fn point(
        &mut self,
        moving_entity: &MovingEntity,
        x1: usize,
        x2: usize,
        depth_frame: &NumpyFrame,
    ) -> GuidePoint {
        self.point(moving_entity, x1, x2, depth_frame)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;
    use ndarray::Array2;

    use super::*;
    use crate::core::{CameraPoint, MovingEntity};
    use crate::hardware::{DistortionModel, Intrinsics, NumpyFrame};

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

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

    fn default_params() -> VfhGuiderParams {
        VfhGuiderParams {
            angular_resolution_deg: 5.0,
            top_trim_percent: 0.0,
            bottom_trim_percent: 0.0,
            robot_width_meters: 0.3,
            risk_horizon_meters: 1.0,
            guide_angle_smoothing: 1.0, // alpha=1 → no smoothing (instant)
            masked_max_distance: 0.7,
        }
    }

    fn make_guider(width: u32, height: u32) -> VfhGuider {
        let intrinsics = fake_intrinsics(width, height);
        VfhGuider::new(default_params(), &intrinsics, height as usize, width as usize)
    }

    // -----------------------------------------------------------------------
    // test_vfh_guider_tracks_moving_entity (port of test_vfh_guider.py)
    //
    // Creates a flat 2m depth field and moves an entity from left to right.
    // The guide point x should increase monotonically.
    // -----------------------------------------------------------------------
    #[test]
    fn test_vfh_guider_tracks_moving_entity() {
        let width: u32 = 64;
        let height: u32 = 48;
        let mut guider = make_guider(width, height);

        // Flat depth frame: all pixels at 2000 mm (2 m).
        let depth_data = Array2::<f32>::from_elem((height as usize, width as usize), 2000.0_f32);
        let depth_frame = NumpyFrame::new(depth_data);

        let ppy = height as f64 / 2.0;

        // Move entity from left (x=0) to right (x=width-1) in 8 steps.
        let mut results: Vec<f64> = Vec::new();
        let n_steps = 8usize;
        for i in 0..n_steps {
            let x = (width as f64 - 1.0) * (i as f64) / (n_steps - 1) as f64;
            let entity = MovingEntity {
                point: CameraPoint { x, y: ppy, depth: 2.0 },
                track_id: 1,
            };
            let x1 = (x as usize).saturating_sub(3);
            let x2 = (x as usize + 3).min(width as usize - 1);
            let gp = guider.point(&entity, x1, x2, &depth_frame);
            results.push(gp.point.x);
        }

        // Assert monotonic non-decrease.
        for window in results.windows(2) {
            assert!(
                window[0] <= window[1],
                "Guide points not monotonic: {results:?}",
            );
        }
    }

    // -----------------------------------------------------------------------
    // test_vfh_guider_integration (port of test_vfh_numba_equivalence.py
    // integration flavor)
    //
    // Runs point() on a known input and asserts the result is in a sensible
    // range and that repeated calls are deterministic.
    // -----------------------------------------------------------------------
    #[test]
    fn test_vfh_guider_integration_deterministic() {
        let width: u32 = 32;
        let height: u32 = 24;
        let intrinsics = fake_intrinsics(width, height);
        let params = VfhGuiderParams {
            angular_resolution_deg: 10.0,
            top_trim_percent: 0.0,
            bottom_trim_percent: 0.0,
            robot_width_meters: 0.4,
            risk_horizon_meters: 2.0,
            guide_angle_smoothing: 1.0, // no smoothing for determinism
            masked_max_distance: 1.0,
        };

        let mut guider = VfhGuider::new(params, &intrinsics, height as usize, width as usize);

        // Obstacle in left half (cols 0-15), clear on right (cols 16-31).
        let mut depth = Array2::<f32>::from_elem((height as usize, width as usize), 1500.0_f32);
        for row in 0..height as usize {
            for col in 0..16 {
                depth[(row, col)] = 300.0;
            }
        }
        let depth_frame = NumpyFrame::new(depth);

        // Entity is at the centre.
        let entity = MovingEntity {
            point: CameraPoint {
                x: f64::from(width) / 2.0,
                y: f64::from(height) / 2.0,
                depth: 1.5,
            },
            track_id: 1,
        };

        // First call.
        let gp1 = guider.point(&entity, 14, 18, &depth_frame);

        // Reset state and call again — should be identical.
        let mut guider2 = VfhGuider::new(params, &intrinsics, height as usize, width as usize);
        let gp2 = guider2.point(&entity, 14, 18, &depth_frame);

        assert_abs_diff_eq!(gp1.point.x, gp2.point.x, epsilon = 1e-6);
        assert_abs_diff_eq!(gp1.point.y, gp2.point.y, epsilon = 1e-6);
        assert_abs_diff_eq!(gp1.point.depth, gp2.point.depth, epsilon = 1e-9);

        // y should be frame-centre.
        assert_abs_diff_eq!(gp1.point.y, f64::from(height) / 2.0, epsilon = 1e-9);

        // depth should be half of entity depth.
        assert_abs_diff_eq!(gp1.point.depth, 0.75, epsilon = 1e-9);

        // Guide x should be within [0, width].
        assert!(
            gp1.point.x >= 0.0 && gp1.point.x <= f64::from(width),
            "guide_x {} out of frame [0, {}]",
            gp1.point.x,
            width
        );
    }

    // -----------------------------------------------------------------------
    // test_vfh_guider_update_angle
    //
    // update_angle should move EMA toward the entity's horizontal angle.
    // -----------------------------------------------------------------------
    #[test]
    fn test_vfh_guider_update_angle() {
        let mut guider = make_guider(64, 48);

        // Entity far right of principal point → positive goal angle.
        let entity = MovingEntity {
            point: CameraPoint { x: 60.0, y: 24.0, depth: 1.5 },
            track_id: 1,
        };
        let before = guider.guide_angle.as_f64();
        guider.update_angle(&entity);
        let after = guider.guide_angle.as_f64();

        // With alpha=1.0, EMA jumps directly to goal.
        let ppx = 64.0_f64 / 2.0;
        let fx = 64.0_f64;
        let expected = ((60.0_f64 - ppx) / fx).atan();
        assert_abs_diff_eq!(after, expected, epsilon = 1e-6);
        // Changed from initial value.
        assert!((before - after).abs() > 1e-9 || before == expected);
    }

    // -----------------------------------------------------------------------
    // test_vfh_guider_from_schema
    //
    // VfhGuiderParams::from(VfhGuiderSchema) should round-trip.
    // -----------------------------------------------------------------------
    #[test]
    fn test_vfh_guider_from_schema() {
        use crate::config::VfhGuiderSchema;

        let schema = VfhGuiderSchema {
            angular_resolution_deg: 2.0,
            top_trim_percent: 0.2,
            bottom_trim_percent: 0.1,
            robot_width_meters: 0.45,
            risk_horizon_meters: 1.5,
            guide_angle_smoothing: 0.9,
            masked_max_distance: 0.7,
        };

        let params = VfhGuiderParams::from(schema.clone());
        assert_abs_diff_eq!(params.angular_resolution_deg, schema.angular_resolution_deg, epsilon = 1e-12);
        assert_abs_diff_eq!(params.top_trim_percent, schema.top_trim_percent, epsilon = 1e-12);
        assert_abs_diff_eq!(params.masked_max_distance, schema.masked_max_distance, epsilon = 1e-12);
    }
}
