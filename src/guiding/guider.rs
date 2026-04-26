use crate::core::{GuidePoint, MovingEntity};
use crate::hardware::NumpyFrame;

/// Base interface for guide target selection.
pub trait Guider {
    /// Return a guide target in image space given a tracked entity, the human
    /// bounding-box columns `x1`/`x2` (used for obstacle masking), and a depth
    /// frame.
    fn point(
        &mut self,
        moving_entity: &MovingEntity,
        x1: usize,
        x2: usize,
        depth_frame: &NumpyFrame,
    ) -> GuidePoint;
}
