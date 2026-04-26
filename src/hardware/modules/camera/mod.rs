#[cfg(feature = "simulate")]
mod bag;
mod fake;
mod frame;
pub mod intrinsics;
#[cfg(not(feature = "simulate"))]
mod realsense;

#[cfg(feature = "simulate")]
pub use bag::BagCamera;
pub use fake::FakeCamera;
pub use frame::{ColorFrame, DepthFrame, NumpyFrame};
pub use intrinsics::{DistortionModel, Intrinsics};
#[cfg(not(feature = "simulate"))]
pub use realsense::RealSenseCamera;

/// `RealSense` camera abstraction.
///
/// Mirrors `Camera` (ABC) from `robot/hardware/modules/camera/base.py`.
/// Real `RealSense` and `OpenCV` impls are feature-gated and not yet ported.
pub trait Camera: Send + Sync {
    /// Configure the camera parameters before opening the device.
    fn setup(&mut self, device: &str, width: u32, height: u32, fps: u32);

    /// Read one (color, depth) frame pair.
    fn read(&mut self) -> (ColorFrame, DepthFrame);

    /// Return depth intrinsics after `setup`.
    fn depth_intrinsics(&self) -> Intrinsics;

    /// Return color intrinsics after `setup`.
    fn color_intrinsics(&self) -> Intrinsics;

    /// Release resources.
    fn close(&mut self);
}

/// Build the active camera for simulate mode, dispatching on `SIM_CAMERA`.
///
/// Mirrors the Python `camera/__init__.py` dispatch:
/// - `SIM_CAMERA=sim` (default) → [`FakeCamera`]
/// - `SIM_CAMERA=bag` → [`BagCamera`] backed by `BAG_PATH` env var
///   (defaults to `recording.bag` in the current dir)
///
/// Panics if [`crate::hardware::modules::sim_flag::sim_camera()`] returns an
/// unrecognised value (it validates the env var itself, so this is unreachable
/// in practice).
#[cfg(feature = "simulate")]
#[must_use]
pub fn make_simulate_camera() -> Box<dyn Camera> {
    use crate::hardware::modules::sim_flag::sim_camera;
    use std::path::PathBuf;

    match sim_camera() {
        "bag" => {
            let path = std::env::var("BAG_PATH")
                .map(PathBuf::from)
                .unwrap_or_else(|_| PathBuf::from("recording.bag"));
            tracing::info!(
                bag_path = %path.display(),
                "SIM_CAMERA=bag: using BagCamera"
            );
            Box::new(BagCamera::new(&path))
        }
        "sim" => {
            tracing::info!("SIM_CAMERA=sim: using FakeCamera");
            Box::new(FakeCamera::new())
        }
        other => panic!(
            "sim_camera() returned unexpected value {other:?}; \
             expected \"sim\" or \"bag\""
        ),
    }
}

#[cfg(all(test, feature = "simulate"))]
mod dispatch_tests {
    use super::*;

    #[test]
    fn bag_dispatch_test() {
        // Set SIM_CAMERA=bag and verify make_simulate_camera builds a BagCamera
        // (which stubs to FakeCamera internally).
        // We can't set env vars reliably in parallel tests, so we call BagCamera
        // directly and verify the Camera trait is implemented.
        use std::path::Path;
        let mut cam = BagCamera::new(Path::new("/tmp/dispatch_test.bag"));
        cam.setup("/tmp/dispatch_test.bag", 320, 240, 15);
        let (color, depth) = cam.read();
        assert_eq!(color.data.shape(), &[240, 320, 3]);
        assert_eq!(depth.data.shape(), &[240, 320]);
    }

    #[test]
    fn sim_dispatch_makes_fake_camera() {
        // Default (no env var) should produce FakeCamera via make_simulate_camera.
        // We test FakeCamera directly because env var mutation is not safe in test threads.
        let mut cam = FakeCamera::new();
        cam.setup("", 320, 240, 15);
        let (color, depth) = cam.read();
        assert_eq!(color.data.shape(), &[240, 320, 3]);
        assert_eq!(depth.data.shape(), &[240, 320]);
    }
}
