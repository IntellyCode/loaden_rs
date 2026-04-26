use crate::core::{GuidePoint, MovingEntity};
use crate::hardware::NumpyFrame;

/// Base interface for guide target selection.
pub trait Guider {
    /// Return a guide target in image space.
    fn point(
        &mut self,
        moving_entity: &MovingEntity,
        x1: usize,
        x2: usize,
        depth_frame: &NumpyFrame,
    ) -> GuidePoint;
}
