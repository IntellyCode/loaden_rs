use super::CameraPoint;

/// Guide target in image space with depth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GuidePoint {
    pub point: CameraPoint,
}
