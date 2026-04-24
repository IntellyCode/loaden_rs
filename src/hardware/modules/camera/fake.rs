use ndarray::{Array2, Array3};

use super::frame::{ColorFrame, DepthFrame};
use super::intrinsics::{DistortionModel, Intrinsics};
use super::Camera;

/// Fake camera for simulation mode — returns zeroed frames.
///
/// Mirrors `FakeCamera` from `robot/hardware/modules/camera/fake_camera.py`.
/// Intrinsics mirror the Python `_FakeIntrinsics` helper:
///   fx = fy = width, ppx = width/2, ppy = height/2, no distortion.
pub struct FakeCamera {
    width: u32,
    height: u32,
    fps: u32,
    depth_intrinsics: Intrinsics,
    color_intrinsics: Intrinsics,
    is_setup: bool,
}

impl FakeCamera {
    /// Construct an uninitialised `FakeCamera`. Call [`Camera::setup`] before [`Camera::read`].
    #[must_use]
    pub fn new() -> Self {
        let dummy = Intrinsics {
            width: 0,
            height: 0,
            fx: 0.0,
            fy: 0.0,
            ppx: 0.0,
            ppy: 0.0,
            coeffs: [0.0; 5],
            model: DistortionModel::None,
        };
        Self {
            width: 0,
            height: 0,
            fps: 0,
            depth_intrinsics: dummy,
            color_intrinsics: dummy,
            is_setup: false,
        }
    }
}

impl Default for FakeCamera {
    fn default() -> Self {
        Self::new()
    }
}

impl Camera for FakeCamera {
    fn setup(&mut self, _device: &str, width: u32, height: u32, fps: u32) {
        if self.is_setup {
            return;
        }
        self.width = width;
        self.height = height;
        self.fps = fps;

        // Build fake intrinsics mirroring Python's _FakeIntrinsics.
        // width and height are camera frame dimensions (≤ 4K), so u32→f32 is exact.
        #[allow(clippy::cast_precision_loss)] // camera dimensions ≤ 4K; u32→f32 is exact for all realistic values
        let intrinsics = Intrinsics {
            width,
            height,
            fx: width as f32,
            fy: width as f32,
            ppx: width as f32 / 2.0,
            ppy: height as f32 / 2.0,
            coeffs: [0.0; 5],
            model: DistortionModel::None,
        };
        self.depth_intrinsics = intrinsics;
        self.color_intrinsics = intrinsics;
        self.is_setup = true;
    }

    fn read(&mut self) -> (ColorFrame, DepthFrame) {
        let h = self.height as usize;
        let w = self.width as usize;
        let color = ColorFrame::new(Array3::zeros((h, w, 3)));
        let depth = DepthFrame::new(Array2::zeros((h, w)));
        (color, depth)
    }

    fn depth_intrinsics(&self) -> Intrinsics {
        self.depth_intrinsics
    }

    fn color_intrinsics(&self) -> Intrinsics {
        self.color_intrinsics
    }

    fn close(&mut self) {
        // Nothing to release for a fake camera.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fake_camera_setup_and_read() {
        let mut cam = FakeCamera::new();
        cam.setup("/dev/null", 640, 480, 30);

        let intr = cam.depth_intrinsics();
        assert_eq!(intr.width, 640);
        assert_eq!(intr.height, 480);
        assert!((intr.fx - 640.0).abs() < 1e-3);
        assert!((intr.ppx - 320.0).abs() < 1e-3);

        let (color, depth) = cam.read();
        assert_eq!(color.data.shape(), &[480, 640, 3]);
        assert_eq!(depth.data.shape(), &[480, 640]);
    }

    #[test]
    fn test_fake_camera_setup_idempotent() {
        let mut cam = FakeCamera::new();
        cam.setup("/dev/null", 640, 480, 30);
        cam.setup("/dev/null", 1280, 720, 60); // should be ignored
        assert_eq!(cam.width, 640);
    }
}
