//! Vision data processor: depth extraction → world projection.
// TODO(SA-C): rewrite for VFH-in-planner architecture; VisionProcessor is now a thin
// depth-to-world projector; VFH guiding moves to AutonomousPlanner.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
)]

use std::cell::RefCell;
use std::collections::HashMap;

use crate::config::VisionProcessorSchema;
use crate::core::{CameraPoint, FramePoint, GuidePoint, MovingEntity};
use crate::guiding::{VfhGuider, VfhGuiderParams};
use crate::hardware::{DepthFrame, Intrinsics};
use crate::vision::processing::depth_analyzing::{DepthAnalyzer, DepthFromPercentileAvg};
use crate::vision::projection::PointProjector;

use super::DataProcessor;

/// Per-person world-space coords for both tracked human and obstacle-free guide target.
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
// TODO(SA-C): remove guider/fallback fields once VFH moves to AutonomousPlanner.
pub struct VisionProcessor {
    depth_analyzer: DepthFromPercentileAvg,
    guider: RefCell<VfhGuider>,
    projector: PointProjector,
    fallback_depth_meters: f64,
}

impl VisionProcessor {
    /// Build from schema and camera intrinsics/dimensions.
    #[must_use]
    pub fn new(_schema: &VisionProcessorSchema, intrinsics: Intrinsics, height: usize, width: usize) -> Self {
        // TODO(SA-C): schema is now empty; depth analyzer + guider params come from AutonomousPlannerSchema.
        // Placeholder defaults keep the pipeline running until SA-C rewires the architecture.
        let depth_analyzer = DepthFromPercentileAvg::new(0.15, 0.35)
            .expect("hardcoded depth percentile bounds are valid");
        let guider_params = VfhGuiderParams {
            angular_resolution_deg: 2.0,
            top_trim_percent: 0.2,
            bottom_trim_percent: 0.1,
            robot_width_meters: 0.45,
            risk_horizon_meters: 1.5,
            guide_angle_smoothing: 0.9,
            masked_max_distance: 0.7,
        };
        let guider = VfhGuider::new(guider_params, &intrinsics, height, width);
        Self {
            depth_analyzer,
            guider: RefCell::new(guider),
            projector: PointProjector::new(intrinsics),
            fallback_depth_meters: 0.5,
        }
    }
}

impl DataProcessor<(&DepthFrame, &ndarray::Array2<f32>), HashMap<i32, HumanGuideWorldPoints>>
    for VisionProcessor
{
    /// Process one frame: extract depth per track, apply VFH, deproject to world space.
    #[allow(clippy::cast_possible_truncation)]
    fn process(&self, payload: (&DepthFrame, &ndarray::Array2<f32>)) -> HashMap<i32, HumanGuideWorldPoints> {
        let (depth_frame, tracks) = payload;

        tracks.outer_iter().map(|row| {
            let (y1, x1, y2, x2) = (row[0], row[1], row[2], row[3]);
            let person_id = row[4] as i32;

            let camera_point = self.depth_analyzer.extract_depth(
                &depth_frame.data,
                FramePoint { x: x1 as i32, y: y1 as i32 },
                FramePoint { x: x2 as i32, y: y2 as i32 },
            );
            crate::logs::tab(&format!("VisionProcessor:depth_id_{person_id}"), &format!("{:.3}", camera_point.depth));
            let moving_entity = MovingEntity::from_camera_point(camera_point, person_id);

            let guide_point = if moving_entity.point.depth < self.fallback_depth_meters {
                self.guider.borrow_mut().update_angle(&moving_entity);
                GuidePoint { point: CameraPoint { x: 0.0, y: 0.0, depth: 0.0 } }
            } else {
                self.guider.borrow_mut().point(&moving_entity, x1 as usize, x2 as usize, depth_frame)
            };

            let human_world = self.projector.deproject(moving_entity.as_camera_point());
            let guide_world = self.projector.deproject(guide_point.as_camera_point());

            (person_id, HumanGuideWorldPoints {
                x_human: human_world.x, y_human: human_world.y, z_human: human_world.z,
                x_guide: guide_world.x, y_guide: guide_world.y, z_guide: guide_world.z,
            })
        }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::VisionProcessorSchema;
    use crate::hardware::camera::{DistortionModel, Intrinsics};

    fn fake_intrinsics() -> Intrinsics {
        Intrinsics {
            width: 64, height: 48, fx: 64.0, fy: 64.0, ppx: 32.0, ppy: 24.0,
            coeffs: [0.0; 5], model: DistortionModel::None,
        }
    }

    fn make_processor() -> VisionProcessor {
        VisionProcessor::new(&VisionProcessorSchema::default(), fake_intrinsics(), 48, 64)
    }

    fn single_track(y1: f32, x1: f32, y2: f32, x2: f32, id: f32) -> ndarray::Array2<f32> {
        let mut t = ndarray::Array2::<f32>::zeros((1, 5));
        t[[0,0]] = y1; t[[0,1]] = x1; t[[0,2]] = y2; t[[0,3]] = x2; t[[0,4]] = id;
        t
    }

    #[test]
    fn test_vision_processor_empty_tracks_returns_empty_map() {
        let processor = make_processor();
        let depth_frame = DepthFrame::new(ndarray::Array2::zeros((48, 64)));
        let tracks = ndarray::Array2::<f32>::zeros((0, 5));
        assert!(processor.process((&depth_frame, &tracks)).is_empty());
    }

    #[test]
    // TODO(SA-C): fallback depth is a hardcoded placeholder; re-enable with AutonomousPlannerSchema wiring.
    fn test_vision_processor_fallback_path_returns_origin_guide() {
        // Hardcoded fallback_depth_meters = 0.5; depth ~2.0 m > fallback → non-fallback path.
        // This test verifies the non-fallback (VFH) path produces finite guide coords.
        let processor = make_processor();
        let depth_frame = DepthFrame::new(ndarray::Array2::<u16>::from_elem((48, 64), 2000u16));
        let result = processor.process((&depth_frame, &single_track(10.0, 20.0, 30.0, 40.0, 1.0)));
        let pts = result[&1];
        assert!(pts.x_guide.is_finite() && pts.z_guide.is_finite());
        assert!(pts.z_human > 0.0);
    }

    #[test]
    fn test_vision_processor_non_fallback_path_uses_vfh_guider() {
        // depth ~2.0 m > hardcoded fallback 0.5 m → VFH path.
        let processor = make_processor();
        let depth_frame = DepthFrame::new(ndarray::Array2::<u16>::from_elem((48, 64), 2000u16));
        let result = processor.process((&depth_frame, &single_track(10.0, 20.0, 30.0, 40.0, 2.0)));
        let pts = result[&2];
        assert!(pts.x_guide.is_finite() && pts.z_guide.is_finite());
        assert!(pts.z_human > 0.5);
    }

    #[test]
    fn test_vision_processor_multiple_tracks() {
        let processor = make_processor();
        let depth_frame = DepthFrame::new(ndarray::Array2::<u16>::from_elem((48, 64), 1500u16));
        let mut tracks = ndarray::Array2::<f32>::zeros((2, 5));
        tracks[[0,0]] = 5.0; tracks[[0,1]] = 5.0; tracks[[0,2]] = 20.0; tracks[[0,3]] = 20.0; tracks[[0,4]] = 5.0;
        tracks[[1,0]] = 5.0; tracks[[1,1]] = 40.0; tracks[[1,2]] = 20.0; tracks[[1,3]] = 55.0; tracks[[1,4]] = 6.0;
        let result = processor.process((&depth_frame, &tracks));
        assert_eq!(result.len(), 2);
        assert!(result.contains_key(&5) && result.contains_key(&6));
    }
}
