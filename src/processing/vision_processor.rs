//! Vision data processor: depth → VFH guiding → world projection.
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
///
/// `!Sync` — wraps `VfhGuider` in `RefCell`; callers sharing across threads must use `Mutex`.
pub struct VisionProcessor {
    depth_analyzer: DepthFromPercentileAvg,
    guider: RefCell<VfhGuider>,
    projector: PointProjector,
    fallback_depth_meters: f64,
    #[allow(dead_code)]
    guider_fallback_hyst_meters: f64,
    #[allow(dead_code)]
    human_bbox_top_percent: f64,
}

impl VisionProcessor {
    /// Build from schema and camera intrinsics/dimensions.
    ///
    /// # Panics
    /// Panics if depth percentile bounds or guide smoothing are invalid.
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

        let guider = VfhGuider::new(VfhGuiderParams::from(schema.guider_config.clone()), &intrinsics, height, width);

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
    /// Process one frame: extract depth per track, apply VFH, deproject to world space.
    #[allow(clippy::cast_possible_truncation)]
    fn process(
        &self,
        payload: (&NumpyFrame, &ndarray::Array2<f32>),
    ) -> HashMap<i32, HumanGuideWorldPoints> {
        let (depth_frame, tracks) = payload;
        let depth_data = depth_frame.get_data();

        tracks.outer_iter().map(|row| {
            let (y1, x1, y2, x2) = (row[0], row[1], row[2], row[3]);
            let person_id = row[4] as i32;

            let camera_point = self.depth_analyzer.extract_depth(
                depth_data,
                FramePoint { x: x1 as i32, y: y1 as i32 },
                FramePoint { x: x2 as i32, y: y2 as i32 },
            );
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
                x_human: human_world.x,
                y_human: human_world.y,
                z_human: human_world.z,
                x_guide: guide_world.x,
                y_guide: guide_world.y,
                z_guide: guide_world.z,
            })
        }).collect()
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

    fn make_processor(schema: &VisionProcessorSchema) -> VisionProcessor {
        VisionProcessor::new(schema, fake_intrinsics(), 48, 64)
    }

    #[test]
    fn test_vision_processor_empty_tracks_returns_empty_map() {
        let processor = make_processor(&test_schema());
        let depth_frame = NumpyFrame::new(ndarray::Array2::zeros((48, 64)));
        let tracks = ndarray::Array2::<f32>::zeros((0, 5));
        assert!(processor.process((&depth_frame, &tracks)).is_empty());
    }

    #[test]
    fn test_vision_processor_fallback_path_returns_origin_guide() {
        let mut schema = test_schema();
        schema.guider_fallback_depth_meters = 100.0;
        let processor = make_processor(&schema);

        let depth_frame = NumpyFrame::new(ndarray::Array2::<f32>::from_elem((48, 64), 2000.0_f32));
        let mut tracks = ndarray::Array2::<f32>::zeros((1, 5));
        tracks[[0, 0]] = 10.0; tracks[[0, 1]] = 20.0;
        tracks[[0, 2]] = 30.0; tracks[[0, 3]] = 40.0; tracks[[0, 4]] = 1.0;

        let result = processor.process((&depth_frame, &tracks));
        assert_eq!(result.len(), 1);

        let pts = result[&1];
        assert!((pts.x_guide).abs() < 1e-9, "guide x should be ~0, got {}", pts.x_guide);
        assert!((pts.y_guide).abs() < 1e-9, "guide y should be ~0, got {}", pts.y_guide);
        assert!((pts.z_guide).abs() < 1e-9, "guide z should be ~0, got {}", pts.z_guide);
        assert!(pts.z_human > 0.0, "human z_world should be positive, got {}", pts.z_human);
    }

    #[test]
    fn test_vision_processor_non_fallback_path_uses_vfh_guider() {
        let mut schema = test_schema();
        schema.guider_fallback_depth_meters = 0.1;
        let processor = make_processor(&schema);

        let depth_frame = NumpyFrame::new(ndarray::Array2::<f32>::from_elem((48, 64), 2000.0_f32));
        let mut tracks = ndarray::Array2::<f32>::zeros((1, 5));
        tracks[[0, 0]] = 10.0; tracks[[0, 1]] = 20.0;
        tracks[[0, 2]] = 30.0; tracks[[0, 3]] = 40.0; tracks[[0, 4]] = 2.0;

        let result = processor.process((&depth_frame, &tracks));
        assert_eq!(result.len(), 1);

        let pts = result[&2];
        assert!(pts.x_guide.is_finite(), "guide x_world should be finite");
        assert!(pts.z_guide.is_finite(), "guide z_world should be finite");
        assert!(pts.z_human > 0.5, "human z_world should be substantial, got {}", pts.z_human);
    }

    #[test]
    fn test_vision_processor_multiple_tracks() {
        let mut schema = test_schema();
        schema.guider_fallback_depth_meters = 0.1;
        let processor = make_processor(&schema);

        let depth_frame = NumpyFrame::new(ndarray::Array2::<f32>::from_elem((48, 64), 1500.0_f32));
        let mut tracks = ndarray::Array2::<f32>::zeros((2, 5));
        tracks[[0, 0]] = 5.0;  tracks[[0, 1]] = 5.0;  tracks[[0, 2]] = 20.0; tracks[[0, 3]] = 20.0; tracks[[0, 4]] = 5.0;
        tracks[[1, 0]] = 5.0;  tracks[[1, 1]] = 40.0; tracks[[1, 2]] = 20.0; tracks[[1, 3]] = 55.0; tracks[[1, 4]] = 6.0;

        let result = processor.process((&depth_frame, &tracks));
        assert_eq!(result.len(), 2);
        assert!(result.contains_key(&5));
        assert!(result.contains_key(&6));
    }
}
