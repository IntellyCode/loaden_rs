use std::cell::RefCell;
use std::collections::HashMap;

use crate::core::{CameraPoint, FramePoint, MovingEntity};
use crate::guiding::{Guider, HistogramGuider, HistogramGuiderParams};
use crate::hardware::{Intrinsics, NumpyFrame};
use crate::vision::processing::depth_analyzing::{DepthAnalyzer, DepthFromCenterWindow};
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

/// Coordinates vision pipeline: depth extraction → guiding → world projection.
///
/// Mirrors Python's `VisionProcessor(DataProcessor)`.
///
/// # `!Sync` note
///
/// `VisionProcessor` wraps `HistogramGuider` in a `RefCell` so that the
/// `DataProcessor<_, _>` trait (which requires `&self`) can drive mutable
/// guider state.  `RefCell` is **not** `Sync`, so `VisionProcessor` is
/// `!Sync`.  Callers that need to share a `VisionProcessor` across threads
/// must wrap it in a `Mutex`.
pub struct VisionProcessor {
    depth_analyzer: DepthFromCenterWindow,
    guider: RefCell<HistogramGuider>,
    projector: PointProjector,
}

impl VisionProcessor {
    /// Build a `VisionProcessor` from pre-extracted histogram-guider parameters
    /// and camera intrinsics.
    ///
    /// The caller is responsible for extracting `HistogramGuiderParams` from
    /// `Config`; `VisionProcessor` itself has no `Config` dependency.
    #[must_use]
    pub fn new(processor_params: HistogramGuiderParams, intrinsics: Intrinsics) -> Self {
        Self {
            depth_analyzer: DepthFromCenterWindow::new(0.2, 0.5),
            guider: RefCell::new(HistogramGuider::new(processor_params, intrinsics)),
            projector: PointProjector::new(intrinsics),
        }
    }
}

impl DataProcessor<(&NumpyFrame, &ndarray::Array2<f32>), HashMap<i32, HumanGuideWorldPoints>>
    for VisionProcessor
{
    /// Process one frame: for every track row `[y1, x1, y2, x2, person_id, …]`
    /// extract depth, derive a guide point, and deproject both to world space.
    ///
    /// Returns a map from `person_id` to the combined world-space result.
    #[allow(clippy::cast_possible_truncation)] // bbox coords and person_id from ByteTrack output are bounded pixel values / small IDs; f32→i32 is safe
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

            // TODO(task#19): pass real bbox columns from tracks instead of stub zeros.
            let guide_point = self.guider.borrow_mut().point(&moving_entity, 0, 0, depth_frame);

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
    use crate::hardware::camera::{DistortionModel, Intrinsics};

    fn fake_intrinsics() -> Intrinsics {
        Intrinsics {
            width: 640,
            height: 480,
            fx: 500.0,
            fy: 500.0,
            ppx: 320.0,
            ppy: 240.0,
            coeffs: [0.0; 5],
            model: DistortionModel::None,
        }
    }

    #[test]
    fn test_vision_processor_empty_tracks_returns_empty_map() {
        let params = HistogramGuiderParams {
            depth_bins: 3,
            top_trim_percent: 0.0,
            bottom_trim_percent: 0.0,
            empty_bin_epsilon: 0.5,
        };
        let intrinsics = fake_intrinsics();
        let processor = VisionProcessor::new(params, intrinsics);
        let depth_frame = NumpyFrame::new(ndarray::Array2::zeros((480, 640)));
        let tracks = ndarray::Array2::<f32>::zeros((0, 5));
        let result = processor.process((&depth_frame, &tracks));
        assert!(result.is_empty());
    }
}
