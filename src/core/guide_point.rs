use super::CameraPoint;

/// Guide target in image space with depth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GuidePoint {
    pub point: CameraPoint,
}

impl GuidePoint {
    /// Return the underlying `CameraPoint`.
    #[must_use]
    pub fn as_camera_point(&self) -> CameraPoint {
        self.point
    }
}
