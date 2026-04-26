//! # Cast safety
//! Casts in this module are safe by domain invariants:
//! - BBox coords from ByteTrack output are pixel indices (≤ 4K), so f32→i32/usize is safe.
//! - `person_id` is a small positive integer; f32→i32 cast is safe.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
)]

use std::cell::RefCell;
use std::collections::HashMap;

use crate::config::VisionProcessorSchema;
use crate::core::{CameraPoint, FramePoint, GuidePoint, MovingEntity};
use crate::guiding::{VfhGuider, VfhGuiderParams};
use crate::hardware::{Intrinsics, NumpyFrame};
use crate::vision::processing::depth_analyzing::{DepthAnalyzer, DepthFromPercentileAvg};
use crate::vision::projection::PointProjector;

use super::DataProcessor;

/// Per-person world-space coordinates for both the tracked human and the
/// obstacle-free guide target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HumanGuideWorldPoints {
    pub x_human: f64,
    pub y_human: f64,
    pub z_human: f64,
    pub x_guide: f64,
    pub y_guide: f64,
    pub z_guide: f64,
}

/// Coordinates vision pipeline: depth extraction → VFH guiding → world projection.
///
/// Mirrors Python's `VisionProcessor(DataProcessor)`.
///
/// # Fallback guard
///
/// When `moving_entity.depth < fallback_depth_meters`, the VFH pipeline is
/// skipped and a zero `GuidePoint` is returned.  The guide-angle EMA is still
/// updated via `VfhGuider::update_angle` so the smoother does not stall.
///
/// # `!Sync` note
///
/// `VisionProcessor` wraps `VfhGuider` in a `RefCell` so that the
/// `DataProcessor<_, _>` trait (which requires `&self`) can drive mutable
/// guider state.  `RefCell` is **not** `Sync`, so `VisionProcessor` is
/// `!Sync`.  Callers that need to share a `VisionProcessor` across threads
/// must wrap it in a `Mutex`.
pub struct VisionProcessor {
    depth_analyzer: DepthFromPercentileAvg,
    guider: RefCell<VfhGuider>,
    projector: PointProjector,
    /// Depth below which the VFH pipeline is bypassed (metres).
    fallback_depth_meters: f64,
    /// Stored for future use if hysteresis is added; mirrors the schema field.
    #[allow(dead_code)]
    guider_fallback_hyst_meters: f64,
    /// Stored; present in schema but not used in current Python process().
    #[allow(dead_code)]
    human_bbox_top_percent: f64,
}

impl VisionProcessor {
    /// Build a `VisionProcessor` from a `VisionProcessorSchema` and camera
    /// intrinsics / frame dimensions.
    ///
    /// # Panics
    ///
    /// Panics if `depth_analyzer_min_percentile >= depth_analuzer_max_percentile`
    /// or if `guide_angle_smoothing` is outside `(0, 1]`.
    #[must_use]
    pub fn new(
        schema: &VisionProcessorSchema,
        intrinsics: Intrinsics,
        height: usize,
        width: usize,
    ) -> Self {
        let depth_analyzer = DepthFromPercentileAvg::new(
            schema.depth_analyzer_min_percentile,
            schema.depth_analuzer_max_percentile,
        )
        .expect("VisionProcessorSchema depth percentile bounds must satisfy 0 ≤ min < max ≤ 1");

        let vfh_params = VfhGuiderParams::from(schema.guider_config.clone());
        let guider = VfhGuider::new(vfh_params, &intrinsics, height, width);

        Self {
            depth_analyzer,
            guider: RefCell::new(guider),
            projector: PointProjector::new(intrinsics),
            fallback_depth_meters: schema.guider_fallback_depth_meters,
            guider_fallback_hyst_meters: schema.guider_fallback_hyst_meters,
            human_bbox_top_percent: schema.human_bbox_top_percent,
        }
    }
}

impl DataProcessor<(&NumpyFrame, &ndarray::Array2<f32>), HashMap<i32, HumanGuideWorldPoints>>
    for VisionProcessor
{
    /// Process one frame: for every track row `[y1, x1, y2, x2, person_id, …]`
    /// extract depth, apply the fallback guard, derive a VFH guide point, and
    /// deproject both to world space.
    ///
    /// Returns a map from `person_id` to the combined world-space result.
    #[allow(clippy::cast_possible_truncation)] // bbox coords and person_id from ByteTrack output are bounded pixel values / small IDs; f32→i32/usize is safe
    fn process(
        &self,
        payload: (&NumpyFrame, &ndarray::Array2<f32>),
    ) -> HashMap<i32, HumanGuideWorldPoints> {
        let (depth_frame, tracks) = payload;
        let depth_data = depth_frame.get_data();
        let mut result = HashMap::new();

        for row in tracks.outer_iter() {
            let y1 = row[0];
            let x1 = row[1];
            let y2 = row[2];
            let x2 = row[3];
            let person_id = row[4] as i32;

            let fp1 = FramePoint { x: x1 as i32, y: y1 as i32 };
            let fp2 = FramePoint { x: x2 as i32, y: y2 as i32 };

            let camera_point: CameraPoint =
                self.depth_analyzer.extract_depth(depth_data, fp1, fp2);

            let moving_entity = MovingEntity::from_camera_point(camera_point, person_id);

            // Fallback guard: if depth is too close / unreliable, skip VFH
            // pipeline and return origin guide point while still updating the
            // guide-angle EMA.  Mirrors Python:
            //   if moving_entity.depth < self.fallback_depth:
            //       guide_point = GuidePoint(0, 0, 0)
            //       self.guider.update_angle(moving_entity)
            //   else:
            //       guide_point = self.guider.point(moving_entity, x1, x2, depth_frame)
            let guide_point = if moving_entity.point.depth < self.fallback_depth_meters {
                self.guider.borrow_mut().update_angle(&moving_entity);
                GuidePoint {
                    point: CameraPoint { x: 0.0, y: 0.0, depth: 0.0 },
                }
            } else {
                let bx1 = x1 as usize;
                let bx2 = x2 as usize;
                self.guider.borrow_mut().point(&moving_entity, bx1, bx2, depth_frame)
            };

            let human_world = self.projector.deproject(moving_entity.as_camera_point());
            let guide_world = self.projector.deproject(guide_point.as_camera_point());

            result.insert(
                person_id,
                HumanGuideWorldPoints {
                    x_human: human_world.x,
                    y_human: human_world.y,
                    z_human: human_world.z,
                    x_guide: guide_world.x,
                    y_guide: guide_world.y,
                    z_guide: guide_world.z,
                },
            );
        }

        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{VfhGuiderSchema, VisionProcessorSchema};
    use crate::hardware::camera::{DistortionModel, Intrinsics};

    fn fake_intrinsics() -> Intrinsics {
        Intrinsics {
            width: 64,
            height: 48,
            fx: 64.0,
            fy: 64.0,
            ppx: 32.0,
            ppy: 24.0,
            coeffs: [0.0; 5],
            model: DistortionModel::None,
        }
    }

    fn test_schema() -> VisionProcessorSchema {
        VisionProcessorSchema {
            human_bbox_top_percent: 0.1,
            depth_analyzer_min_percentile: 0.1,
            depth_analuzer_max_percentile: 0.5,
            guider_fallback_depth_meters: 0.3,
            guider_fallback_hyst_meters: 0.05,
            guider_config: VfhGuiderSchema {
                angular_resolution_deg: 10.0,
                top_trim_percent: 0.0,
                bottom_trim_percent: 0.0,
                robot_width_meters: 0.3,
                risk_horizon_meters: 2.0,
                guide_angle_smoothing: 1.0,
                masked_max_distance: 0.7,
            },
        }
    }

    // -----------------------------------------------------------------------
    // test: empty tracks returns empty map
    // -----------------------------------------------------------------------
    #[test]
    fn test_vision_processor_empty_tracks_returns_empty_map() {
        let intrinsics = fake_intrinsics();
        let schema = test_schema();
        let processor = VisionProcessor::new(&schema, intrinsics, 48, 64);
        let depth_frame = NumpyFrame::new(ndarray::Array2::zeros((48, 64)));
        let tracks = ndarray::Array2::<f32>::zeros((0, 5));
        let result = processor.process((&depth_frame, &tracks));
        assert!(result.is_empty());
    }

    // -----------------------------------------------------------------------
    // test: fallback path — depth below threshold → guide_point origin, EMA updated
    //
    // When `moving_entity.depth < fallback_depth_meters`, the guide world
    // point should be the deprojected origin (x=0, y=0, z=0 depth).
    // -----------------------------------------------------------------------
    #[test]
    fn test_vision_processor_fallback_path_returns_origin_guide() {
        let intrinsics = fake_intrinsics();
        let mut schema = test_schema();
        // Set fallback depth very high so any realistic depth triggers fallback.
        schema.guider_fallback_depth_meters = 100.0;

        let processor = VisionProcessor::new(&schema, intrinsics, 48, 64);

        // Build a depth frame with non-zero values (2000 mm = 2 m).
        let depth_data = ndarray::Array2::<f32>::from_elem((48, 64), 2000.0_f32);
        let depth_frame = NumpyFrame::new(depth_data);

        // Track: y1=10, x1=20, y2=30, x2=40, person_id=1
        let mut tracks = ndarray::Array2::<f32>::zeros((1, 5));
        tracks[[0, 0]] = 10.0; // y1
        tracks[[0, 1]] = 20.0; // x1
        tracks[[0, 2]] = 30.0; // y2
        tracks[[0, 3]] = 40.0; // x2
        tracks[[0, 4]] = 1.0;  // person_id

        let result = processor.process((&depth_frame, &tracks));
        assert_eq!(result.len(), 1);

        let pts = result[&1];
        // Guide world point derived from GuidePoint(0,0,0) → all zeros after
        // deprojection at depth=0.
        assert!((pts.x_guide).abs() < 1e-9, "guide x should be ~0, got {}", pts.x_guide);
        assert!((pts.y_guide).abs() < 1e-9, "guide y should be ~0, got {}", pts.y_guide);
        assert!((pts.z_guide).abs() < 1e-9, "guide z should be ~0, got {}", pts.z_guide);

        // Human world point should be non-zero (entity is at ~2 m depth).
        assert!(pts.z_human > 0.0, "human z_world should be positive, got {}", pts.z_human);
    }

    // -----------------------------------------------------------------------
    // test: non-fallback path — depth above threshold → VfhGuider runs with
    // real bbox columns; guide point is in a reasonable range.
    // -----------------------------------------------------------------------
    #[test]
    fn test_vision_processor_non_fallback_path_uses_vfh_guider() {
        let intrinsics = fake_intrinsics();
        let mut schema = test_schema();
        // Set fallback depth very low so the entity (at ~2 m) is above it.
        schema.guider_fallback_depth_meters = 0.1;

        let processor = VisionProcessor::new(&schema, intrinsics, 48, 64);

        // Depth frame: all 2000 mm (2 m).
        let depth_data = ndarray::Array2::<f32>::from_elem((48, 64), 2000.0_f32);
        let depth_frame = NumpyFrame::new(depth_data);

        // Track: y1=10, x1=20, y2=30, x2=40, person_id=2
        let mut tracks = ndarray::Array2::<f32>::zeros((1, 5));
        tracks[[0, 0]] = 10.0; // y1
        tracks[[0, 1]] = 20.0; // x1
        tracks[[0, 2]] = 30.0; // y2
        tracks[[0, 3]] = 40.0; // x2
        tracks[[0, 4]] = 2.0;  // person_id

        let result = processor.process((&depth_frame, &tracks));
        assert_eq!(result.len(), 1);

        let pts = result[&2];
        // Guide point should be within frame width (≤ 64 pixels → limited world range).
        // Just verify it is finite and non-trivially in a sensible range.
        assert!(pts.x_guide.is_finite(), "guide x_world should be finite");
        assert!(pts.z_guide.is_finite(), "guide z_world should be finite");
        // With depth ~2 m, z_human should be ~2.
        assert!(pts.z_human > 0.5, "human z_world should be substantial, got {}", pts.z_human);
    }

    // -----------------------------------------------------------------------
    // test: two tracks in one frame — independent results per person_id
    // -----------------------------------------------------------------------
    #[test]
    fn test_vision_processor_multiple_tracks() {
        let intrinsics = fake_intrinsics();
        let mut schema = test_schema();
        schema.guider_fallback_depth_meters = 0.1;

        let processor = VisionProcessor::new(&schema, intrinsics, 48, 64);

        let depth_data = ndarray::Array2::<f32>::from_elem((48, 64), 1500.0_f32);
        let depth_frame = NumpyFrame::new(depth_data);

        let mut tracks = ndarray::Array2::<f32>::zeros((2, 5));
        // Person 5: left side of frame
        tracks[[0, 0]] = 5.0;  tracks[[0, 1]] = 5.0;  tracks[[0, 2]] = 20.0; tracks[[0, 3]] = 20.0; tracks[[0, 4]] = 5.0;
        // Person 6: right side of frame
        tracks[[1, 0]] = 5.0;  tracks[[1, 1]] = 40.0; tracks[[1, 2]] = 20.0; tracks[[1, 3]] = 55.0; tracks[[1, 4]] = 6.0;

        let result = processor.process((&depth_frame, &tracks));
        assert_eq!(result.len(), 2);
        assert!(result.contains_key(&5));
        assert!(result.contains_key(&6));
    }
}
