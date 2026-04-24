use super::CameraPoint;

/// Guide target in image space with depth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GuidePoint {
    pub point: CameraPoint,
}

impl GuidePoint {
    /// Return the underlying `CameraPoint`.
    ///
    /// Bridges duck-typed Python callsites that pass a `GuidePoint` wherever a
    /// `CameraPoint` is expected (e.g. `PointProjector::deproject`).
    #[must_use]
    pub fn as_camera_point(&self) -> CameraPoint {
        self.point
    }
}
