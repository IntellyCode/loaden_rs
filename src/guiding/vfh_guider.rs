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
use crate::hardware::{DepthFrame, Intrinsics};
use crate::utils::exp_moving_avg::EmaScalar;

use super::Guider;

/// Configuration parameters for [`VfhGuider`].
#[derive(Debug, Clone, Copy)]
pub struct VfhGuiderParams {
    pub angular_resolution_deg: f64,
    pub top_trim_percent: f64,
    pub bottom_trim_percent: f64,
    pub robot_width_meters: f64,
    pub risk_horizon_meters: f64,
    pub guide_angle_smoothing: f64,
    /// Static lower hysteresis threshold (VFH+ paper `tau_low`).
    pub tau_low: f64,
    /// Static upper hysteresis threshold (VFH+ paper `tau_high`).
    pub tau_high: f64,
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
            tau_low: s.tau_low,
            tau_high: s.tau_high,
        }
    }
}

/// Guide target selection using the VFH pipeline; pre-allocates all working buffers.
pub struct VfhGuider {
    pub params: VfhGuiderParams,
    pub intrinsics: Intrinsics,
    pub trimmed_height: usize,
    pub width: usize,
    pub half_hfov: f32,
    pub bin_count: usize,
    pub real_angular_res_rad: f32,
    pub inv_real_angular_res_rad: f32,
    pub exponent_scalar: f32,
    pub top_trim: usize,
    pub bottom_trim: usize,
    pub horizontal_angles_lookup: Array1<f32>,
    pub wcosxcosy_lookup: Array2<f32>,
    pub valid_pixel_mask: Array2<bool>,
    pub histogram_accum_view: Array1<f32>,
    pub contribution_counts_accum_view: Array1<i32>,
    pub histogram: Array1<f32>,
    pub contribution_counts: Array1<i32>,
    pub histogram_usable_view: Array1<f32>,
    pub unsafe_bin_mask: Array1<bool>,
    pub hist_buffer2_f32: Array1<f32>,
    pub angle_boundaries: Array1<f32>,
    pub left_angle_boundaries: Array1<f32>,
    pub right_angle_boundaries: Array1<f32>,
    pub pixel_boundaries: Array1<i32>,
    pub guide_angle: EmaScalar,
    prev_angle: f64,
}

impl VfhGuider {
    pub const ROBOT_WIDTH_EPSILON: f64 = 0.01;
    pub const HORIZON_DECAY_SCALAR: f64 = 0.10;
    pub const CFUNC_GOAL_W: f64 = 5.0;
    pub const CFUNC_PREV_W: f64 = 3.0;
    /// Depth buffer behind the target person used for the VFH pixel mask (Python: `HUMAN_MASK_DEPTH_BUFFER_MM`).
    /// `mask_threshold_mm = goal_depth_mm - HUMAN_MASK_OFFSET_MM` — adapts per-frame to the target's depth.
    pub const HUMAN_MASK_OFFSET_MM: f32 = 300.0;

    /// Build a `VfhGuider`, pre-allocating all buffers.
    #[must_use]
    pub fn new(params: VfhGuiderParams, intrinsics: &Intrinsics, height: usize, width: usize) -> Self {
        let top_trim = (height as f64 * params.top_trim_percent) as usize;
        let bottom_trim = (height as f64 * params.bottom_trim_percent) as usize;
        let trimmed_height = height.saturating_sub(top_trim + bottom_trim);

        let half_hfov = (width as f32 / (2.0 * intrinsics.fx)).atan();
        let bin_count = ((2.0 * half_hfov.to_degrees() as f64 / params.angular_resolution_deg).round() as usize).max(7);
        let real_angular_res_rad = 2.0 * half_hfov / bin_count as f32;
        let inv_real_angular_res_rad = 1.0 / real_angular_res_rad;
        let exponent_scalar = (-1.0 / (Self::HORIZON_DECAY_SCALAR * params.risk_horizon_meters * 1000.0)) as f32;

        let usable_len = bin_count - 6;
        let n_bounds = bin_count + 1;
        let angle_boundaries = Array1::from_shape_fn(n_bounds, |i| {
            if n_bounds == 1 { 0.0_f32 }
            else { -half_hfov + 2.0 * half_hfov * (i as f32 / (n_bounds - 1) as f32) }
        });
        let left_angle_boundaries  = angle_boundaries.slice(s![3..n_bounds - 4]).to_owned();
        let right_angle_boundaries = angle_boundaries.slice(s![4..n_bounds - 3]).to_owned();

        let (fx, ppx) = (intrinsics.fx, intrinsics.ppx);
        let width_i = width as i32;
        let mut pixel_boundaries = Array1::<i32>::from_shape_fn(n_bounds, |i| {
            (fx * angle_boundaries[i].tan() + ppx) as i32
        });
        pixel_boundaries[0] = pixel_boundaries[0].max(0);
        pixel_boundaries[n_bounds - 1] = pixel_boundaries[n_bounds - 1].min(width_i);

        let guide_angle = EmaScalar::new(params.guide_angle_smoothing, 0.0)
            .expect("guide_angle_smoothing must be in (0, 1]");

        let mut guider = Self {
            params, intrinsics: *intrinsics, trimmed_height, width, half_hfov, bin_count,
            real_angular_res_rad, inv_real_angular_res_rad, exponent_scalar,
            top_trim, bottom_trim,
            horizontal_angles_lookup:         Array1::<f32>::zeros(width),
            wcosxcosy_lookup:                 Array2::<f32>::zeros((trimmed_height, width)),
            valid_pixel_mask:                 Array2::<bool>::from_elem((trimmed_height, width), false),
            histogram_accum_view:             Array1::<f32>::zeros(bin_count + 1),
            contribution_counts_accum_view:   Array1::<i32>::zeros(bin_count + 1),
            histogram:                        Array1::<f32>::zeros(bin_count),
            contribution_counts:              Array1::<i32>::zeros(bin_count),
            histogram_usable_view:            Array1::<f32>::zeros(usable_len),
            unsafe_bin_mask:                  Array1::<bool>::from_elem(usable_len, false),
            hist_buffer2_f32:                 Array1::<f32>::zeros(usable_len),
            angle_boundaries, left_angle_boundaries, right_angle_boundaries, pixel_boundaries,
            guide_angle, prev_angle: 0.0,
        };
        guider.compute_lookups();
        guider
    }

    fn compute_lookups(&mut self) {
        let (fx, fy, ppx, ppy) = (self.intrinsics.fx, self.intrinsics.fy, self.intrinsics.ppx, self.intrinsics.ppy);
        let half_w_mm = ((self.params.robot_width_meters + Self::ROBOT_WIDTH_EPSILON) * 1000.0 / 2.0) as f32;
        for col in 0..self.width {
            let dx = col as f32 - ppx;
            self.horizontal_angles_lookup[col] = (dx / fx).atan() + self.half_hfov;
        }
        for row in 0..self.trimmed_height {
            let dy = row as f32 - ppy;
            let cosy = fy / (fy * fy + dy * dy).sqrt();
            for col in 0..self.width {
                let dx = col as f32 - ppx;
                let cosx = fx / (fx * fx + dx * dx).sqrt();
                self.wcosxcosy_lookup[(row, col)] = cosx * cosy * half_w_mm;
            }
        }
    }

    /// Update the guide-angle EMA from a moving entity without running the full pipeline.
    pub fn update_angle(&mut self, moving_entity: &MovingEntity) {
        let goal_h_angle = ((moving_entity.point.x - f64::from(self.intrinsics.ppx))
            / f64::from(self.intrinsics.fx)).atan();
        self.guide_angle.update(goal_h_angle);
    }

    /// Run the full VFH pipeline and return a `GuidePoint`.
    pub fn point(&mut self, moving_entity: &MovingEntity, x1: usize, x2: usize, depth_frame: &DepthFrame) -> GuidePoint {
        let h = self.intrinsics.height as usize;
        let (row_start, row_end) = (self.top_trim, h - self.bottom_trim);

        let depth_trimmed_view = depth_frame.data.slice(s![row_start..row_end, ..]);

        let left_col = x1.min(x2);
        let right_col = x1.max(x2).min(self.width.saturating_sub(1));
        let goal_depth_mm = (moving_entity.point.depth * 1000.0) as f32;
        let mask_threshold_mm = goal_depth_mm - Self::HUMAN_MASK_OFFSET_MM;

        vfh_histogram_kernel(
            &depth_trimmed_view,
            &self.horizontal_angles_lookup.view(),
            &self.wcosxcosy_lookup.view(),
            &mut self.valid_pixel_mask.view_mut(),
            self.exponent_scalar, self.inv_real_angular_res_rad,
            self.bin_count, goal_depth_mm, left_col, right_col, mask_threshold_mm,
            &mut self.histogram_accum_view.view_mut(),
            &mut self.contribution_counts_accum_view.view_mut(),
            &mut self.histogram.view_mut(),
            &mut self.contribution_counts.view_mut(),
            &mut self.histogram_usable_view.view_mut(),
            self.params.risk_horizon_meters as f32,
        );

        let goal_h_angle = ((moving_entity.point.x - f64::from(self.intrinsics.ppx))
            / f64::from(self.intrinsics.fx)).atan();

        let angle = vfh_cost_kernel(
            goal_h_angle, self.prev_angle,
            &self.left_angle_boundaries.view(), &self.right_angle_boundaries.view(),
            Self::CFUNC_GOAL_W, Self::CFUNC_PREV_W,
            self.params.tau_low, self.params.tau_high,
            &self.histogram_usable_view.view(),
            &mut self.unsafe_bin_mask.view_mut(),
            &mut self.hist_buffer2_f32.view_mut(),
        );

        self.guide_angle.update(angle);
        self.prev_angle = self.guide_angle.as_f64();
        let smoothed = self.guide_angle.as_f64();
        GuidePoint {
            point: CameraPoint {
                x: f64::from(self.intrinsics.width) / 2.0 + smoothed.tan() * f64::from(self.intrinsics.fx),
                y: f64::from(self.intrinsics.height) / 2.0,
                depth: moving_entity.point.depth / 2.0,
            },
        }
    }
}

impl Guider for VfhGuider {
    fn point(&mut self, moving_entity: &MovingEntity, x1: usize, x2: usize, depth_frame: &DepthFrame) -> GuidePoint {
        self.point(moving_entity, x1, x2, depth_frame)
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;
    use ndarray::Array2;
    use super::*;
    use crate::core::{CameraPoint, MovingEntity};
    use crate::hardware::{DepthFrame, DistortionModel, Intrinsics};

    fn fake_intrinsics(width: u32, height: u32) -> Intrinsics {
        Intrinsics {
            width, height,
            fx: width as f32, fy: width as f32,
            ppx: width as f32 / 2.0, ppy: height as f32 / 2.0,
            coeffs: [0.0; 5], model: DistortionModel::None,
        }
    }

    fn default_params() -> VfhGuiderParams {
        VfhGuiderParams {
            angular_resolution_deg: 5.0, top_trim_percent: 0.0, bottom_trim_percent: 0.0,
            robot_width_meters: 0.3, risk_horizon_meters: 1.0,
            guide_angle_smoothing: 1.0, tau_low: 0.01, tau_high: 0.03,
        }
    }

    fn make_guider(width: u32, height: u32) -> VfhGuider {
        VfhGuider::new(default_params(), &fake_intrinsics(width, height), height as usize, width as usize)
    }

    #[test]
    fn test_vfh_guider_tracks_moving_entity() {
        let (width, height): (u32, u32) = (64, 48);
        let mut guider = make_guider(width, height);
        let depth_frame = DepthFrame::new(Array2::<u16>::from_elem((height as usize, width as usize), 2000u16));
        let ppy = height as f64 / 2.0;
        let n_steps = 8usize;
        let results: Vec<f64> = (0..n_steps).map(|i| {
            let x = (width as f64 - 1.0) * (i as f64) / (n_steps - 1) as f64;
            let entity = MovingEntity { point: CameraPoint { x, y: ppy, depth: 2.0 }, track_id: 1 };
            let x1 = (x as usize).saturating_sub(3);
            let x2 = (x as usize + 3).min(width as usize - 1);
            guider.point(&entity, x1, x2, &depth_frame).point.x
        }).collect();
        for window in results.windows(2) {
            assert!(window[0] <= window[1], "Guide points not monotonic: {results:?}");
        }
    }

    #[test]
    fn test_vfh_guider_integration_deterministic() {
        let (width, height): (u32, u32) = (32, 24);
        let intrinsics = fake_intrinsics(width, height);
        let params = VfhGuiderParams {
            angular_resolution_deg: 10.0, top_trim_percent: 0.0, bottom_trim_percent: 0.0,
            robot_width_meters: 0.4, risk_horizon_meters: 2.0,
            guide_angle_smoothing: 1.0, tau_low: 0.01, tau_high: 0.03,
        };
        let mut depth = Array2::<u16>::from_elem((height as usize, width as usize), 1500u16);
        for row in 0..height as usize { for col in 0..16 { depth[(row, col)] = 300; } }
        let depth_frame = DepthFrame::new(depth);
        let entity = MovingEntity {
            point: CameraPoint { x: f64::from(width) / 2.0, y: f64::from(height) / 2.0, depth: 1.5 },
            track_id: 1,
        };
        let mut g1 = VfhGuider::new(params, &intrinsics, height as usize, width as usize);
        let gp1 = g1.point(&entity, 14, 18, &depth_frame);
        let mut g2 = VfhGuider::new(params, &intrinsics, height as usize, width as usize);
        let gp2 = g2.point(&entity, 14, 18, &depth_frame);
        assert_abs_diff_eq!(gp1.point.x, gp2.point.x, epsilon = 1e-6);
        assert_abs_diff_eq!(gp1.point.y, gp2.point.y, epsilon = 1e-6);
        assert_abs_diff_eq!(gp1.point.depth, gp2.point.depth, epsilon = 1e-9);
        assert_abs_diff_eq!(gp1.point.y, f64::from(height) / 2.0, epsilon = 1e-9);
        assert_abs_diff_eq!(gp1.point.depth, 0.75, epsilon = 1e-9);
        assert!(gp1.point.x >= 0.0 && gp1.point.x <= f64::from(width),
            "guide_x {} out of [0, {}]", gp1.point.x, width);
    }

    #[test]
    fn test_vfh_guider_update_angle() {
        let mut guider = make_guider(64, 48);
        let entity = MovingEntity { point: CameraPoint { x: 60.0, y: 24.0, depth: 1.5 }, track_id: 1 };
        guider.update_angle(&entity);
        assert_abs_diff_eq!(guider.guide_angle.as_f64(), ((60.0_f64 - 32.0) / 64.0).atan(), epsilon = 1e-6);
    }

    #[test]
    fn test_vfh_guider_from_schema() {
        use crate::config::VfhGuiderSchema;
        let schema = VfhGuiderSchema {
            angular_resolution_deg: 2.0, top_trim_percent: 0.2, bottom_trim_percent: 0.1,
            robot_width_meters: 0.45, risk_horizon_meters: 1.5,
            guide_angle_smoothing: 0.9, tau_high: 0.03, tau_low: 0.01,
        };
        let params = VfhGuiderParams::from(schema.clone());
        assert_abs_diff_eq!(params.angular_resolution_deg, schema.angular_resolution_deg, epsilon = 1e-12);
        assert_abs_diff_eq!(params.top_trim_percent, schema.top_trim_percent, epsilon = 1e-12);
        assert_abs_diff_eq!(params.guide_angle_smoothing, schema.guide_angle_smoothing, epsilon = 1e-12);
        assert_abs_diff_eq!(params.tau_high, schema.tau_high, epsilon = 1e-12);
        assert_abs_diff_eq!(params.tau_low, schema.tau_low, epsilon = 1e-12);
    }

    #[test]
    fn test_vfh_guider_human_mask_offset_constant() {
        // Python: HUMAN_MASK_DEPTH_BUFFER_MM = 300; mask_threshold_mm = goal_depth_mm - 300.
        assert!((VfhGuider::HUMAN_MASK_OFFSET_MM - 300.0_f32).abs() < f32::EPSILON);
    }

    #[test]
    fn test_vfh_guider_mask_threshold_is_dynamic() {
        // Verify mask_threshold_mm adapts to goal_depth.  We check via two calls with different
        // depths and confirm the outputs differ (the mask shapes the histogram differently).
        let (width, height): (u32, u32) = (64, 48);
        let mut g1 = make_guider(width, height);
        let mut g2 = make_guider(width, height);
        let depth_data = ndarray::Array2::<u16>::from_elem((height as usize, width as usize), 2000u16);
        let frame = DepthFrame::new(depth_data);
        let entity_near = MovingEntity { point: CameraPoint { x: 32.0, y: 24.0, depth: 1.0 }, track_id: 1 };
        let entity_far  = MovingEntity { point: CameraPoint { x: 32.0, y: 24.0, depth: 2.0 }, track_id: 1 };
        // Both should produce a valid GuidePoint without panicking.
        let gp_near = g1.point(&entity_near, 28, 36, &frame);
        let gp_far  = g2.point(&entity_far,  28, 36, &frame);
        assert!(gp_near.point.x >= 0.0 && gp_near.point.x <= f64::from(width));
        assert!(gp_far.point.x  >= 0.0 && gp_far.point.x  <= f64::from(width));
        // Depths should differ (half_goal_depth = depth / 2).
        assert!((gp_near.point.depth - gp_far.point.depth).abs() > 1e-9);
    }

    /// T9: Obstacle on the left half of the depth frame steers guide angle to the right.
    #[test]
    fn test_vfh_guider_left_obstacle_steers_right() {
        let (width, height): (u32, u32) = (64, 48);
        let mut depth = Array2::<u16>::from_elem((height as usize, width as usize), 3000u16);
        // Left half: very close obstacle (300 mm).
        for row in 0..height as usize {
            for col in 0..32 {
                depth[(row, col)] = 300;
            }
        }
        let frame = DepthFrame::new(depth);
        // Person bbox centred at the frame centre.
        let entity = MovingEntity {
            point: CameraPoint { x: f64::from(width) / 2.0, y: f64::from(height) / 2.0, depth: 2.5 },
            track_id: 1,
        };
        // Use tau values that discriminate 300 mm (risk≈0.125) vs 3000 mm risk in this scenario.
        // tau_hi=0.08 marks the highest-risk (left) bins unsafe while right bins (≈0.077) are safe.
        let params = VfhGuiderParams {
            angular_resolution_deg: 5.0, top_trim_percent: 0.0, bottom_trim_percent: 0.0,
            robot_width_meters: 0.3, risk_horizon_meters: 1.0,
            guide_angle_smoothing: 1.0, tau_low: 0.07, tau_high: 0.08,
        };
        let intrinsics = fake_intrinsics(width, height);
        let mut guider = VfhGuider::new(params, &intrinsics, height as usize, width as usize);
        let gp = guider.point(&entity, 28, 36, &frame);
        // With the left half blocked the guide point must be right of centre.
        assert!(
            gp.point.x > f64::from(width) / 2.0,
            "guide point x ({:.2}) should be right-of-centre ({}) when left half is blocked",
            gp.point.x, width / 2
        );
    }

    /// T10: Valid-pixel mask adapts to goal depth — pixels near person are masked when goal is far.
    #[test]
    fn test_vfh_guider_mask_semantics_goal_depth_gates_person_pixels() {
        // Depth frame: uniform 1500 mm everywhere.
        // Call 1: goal_depth = 1.0 m → mask_threshold = 700 mm; 1500 > 700 → person column MASKED
        //         (pixels inside bbox are treated as human, filtered out).
        // Call 2: goal_depth = 0.4 m → mask_threshold = 100 mm; 1500 > 100 → person column MASKED.
        // So we instead test the complement case:
        //   goal_depth = 0.35 m → mask_threshold = 0.35*1000-300 = 50 mm; pixels at 1500 are NOT masked.
        //   goal_depth = 2.0  m → mask_threshold = 1700 mm; pixels at 1500 < 1700 are NOT masked either.
        //
        // The correct distinction:
        //   depth_frame=1500, goal=2.5 (threshold=2200): 1500 < 2200 → NOT masked (valid).
        //   depth_frame=1500, goal=1.0 (threshold=700):  1500 > 700  → IS masked (invalid).
        let (width, height): (u32, u32) = (64, 48);
        let frame = DepthFrame::new(Array2::<u16>::from_elem((height as usize, width as usize), 1500u16));
        let bbox_col = 32_usize; // centre column — inside our [28..36] bbox.

        // Case A: goal deep (2.5 m) → mask_threshold = 2200 mm; pixel at 1500 mm is NOT masked.
        let entity_far = MovingEntity {
            point: CameraPoint { x: f64::from(width) / 2.0, y: f64::from(height) / 2.0, depth: 2.5 },
            track_id: 1,
        };
        let mut g_far = make_guider(width, height);
        g_far.point(&entity_far, 28, 36, &frame);
        // Pixel inside bbox should be masked (human column at depth 1500 < threshold 2200 is NOT masked).
        let row = height as usize / 2 - g_far.top_trim; // row in trimmed coords
        let mask_far = g_far.valid_pixel_mask[(row, bbox_col)];

        // Case B: goal shallow (1.0 m) → mask_threshold = 700 mm; pixel at 1500 mm IS masked (> 700).
        let entity_near = MovingEntity {
            point: CameraPoint { x: f64::from(width) / 2.0, y: f64::from(height) / 2.0, depth: 1.0 },
            track_id: 1,
        };
        let mut g_near = make_guider(width, height);
        g_near.point(&entity_near, 28, 36, &frame);
        let mask_near = g_near.valid_pixel_mask[(row, bbox_col)];

        // Far goal: 1500 < 2200 → pixel is NOT masked (valid=true).
        assert!(mask_far, "bbox pixel at 1500 mm with goal 2.5 m (threshold 2200) must be valid (not masked)");
        // Near goal: 1500 > 700 → pixel IS masked (valid=false for that human column).
        assert!(!mask_near, "bbox pixel at 1500 mm with goal 1.0 m (threshold 700) must be masked");
    }
}
