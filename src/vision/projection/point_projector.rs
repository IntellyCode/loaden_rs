use crate::core::{CameraPoint, WorldPoint};
use crate::hardware::{deproject_pixel_to_point, camera::Intrinsics};

pub struct PointProjector {
    pub intrinsics: Intrinsics,
}

impl PointProjector {
    #[must_use]
    pub fn new(intrinsics: Intrinsics) -> Self {
        Self { intrinsics }
    }

    #[must_use]
    #[allow(clippy::cast_possible_truncation)] // CameraPoint coords are pixel positions in a ≤4K frame; f64→f32 truncation is within sub-pixel precision
    pub fn deproject(&self, point: CameraPoint) -> WorldPoint {
        let [x, y, z] = deproject_pixel_to_point(
            &self.intrinsics,
            (point.x as f32, point.y as f32),
            point.depth as f32,
        );
        WorldPoint { x: f64::from(x), y: f64::from(y), z: f64::from(z) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_deproject_principal_point_at_depth_1m_returns_origin_xy() {
        use crate::hardware::camera::{Intrinsics, DistortionModel};
        let intr = Intrinsics {
            width: 640, height: 480, fx: 500.0, fy: 500.0, ppx: 320.0, ppy: 240.0,
            coeffs: [0.0; 5], model: DistortionModel::None,
        };
        let projector = PointProjector::new(intr);
        let point = CameraPoint { x: 320.0, y: 240.0, depth: 1.0 };
        let world = projector.deproject(point);
        assert!((world.x).abs() < 1e-6);
        assert!((world.y).abs() < 1e-6);
        assert!((world.z - 1.0).abs() < 1e-6);
    }
}
