use crate::core::{GuidePoint, MovingEntity};
use crate::hardware::NumpyFrame;

/// Base interface for guide target selection.
pub trait Guider {
    /// Return a guide target in image space given a tracked entity and a depth frame.
    fn point(&mut self, moving_entity: &MovingEntity, depth_frame: &NumpyFrame) -> GuidePoint;
}
