use super::CameraPoint;

/// Tracked entity in image space with depth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MovingEntity {
    pub point: CameraPoint,
    pub track_id: i32,
}
