use super::CameraPoint;

/// Tracked entity in image space with depth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MovingEntity {
    pub point: CameraPoint,
    pub track_id: i32,
}

impl MovingEntity {
    /// Convenience constructor mirroring the Python positional `MovingEntity(x, y, depth, track_id)`.
    #[must_use]
    pub fn from_camera_point(cp: CameraPoint, track_id: i32) -> Self {
        Self { point: cp, track_id }
    }

    /// Return the underlying `CameraPoint`.
    ///
    /// Bridges duck-typed Python callsites that pass a `MovingEntity` wherever a
    /// `CameraPoint` is expected (e.g. `PointProjector::deproject`).
    #[must_use]
    pub fn as_camera_point(&self) -> CameraPoint {
        self.point
    }
}
