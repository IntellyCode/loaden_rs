//! `BagCamera` — stub that delegates to `FakeCamera` on macOS / simulate builds.
//!
//! Mirrors `BagStreamCamera` from
//! `robot/hardware/modules/camera/bag_camera.py`.
//!
//! ## Approach: stub
//! The `realsense-rust` crate (and the underlying `librealsense2` C library) do
//! not build cleanly on macOS without a full librealsense install, and the
//! simulate feature is the default on macOS.  Replaying `.bag` files requires
//! the same `rs::config::enable_device_from_file` API that lives behind
//! `librealsense2`, so a real implementation would break the macOS default
//! build.  The Pi-only bag-replay path is therefore **stubbed** here: on any
//! simulate build (including macOS) `BagCamera` wraps `FakeCamera` and emits a
//! warning.  A full implementation can replace this stub when building with
//! `--no-default-features` on Linux if bag-replay is needed on real hardware.

use std::path::{Path, PathBuf};

use super::fake::FakeCamera;
use super::frame::{ColorFrame, DepthFrame};
use super::intrinsics::Intrinsics;
use super::Camera;

/// Bag-file replay camera (stub).
///
/// On simulate builds this wraps [`FakeCamera`] and logs a warning.
/// The `path` is stored for diagnostic purposes but is not opened.
///
/// To port the real implementation (Pi / `--no-default-features`):
/// - Gate with `#[cfg(not(feature = "simulate"))]`.
/// - Use `realsense_rust::config::Config::enable_device_from_file`.
/// - Mirror `BagStreamCamera._setup` / `.read` / `.pause` / `.resume`.
pub struct BagCamera {
    path: PathBuf,
    inner: FakeCamera,
}

impl BagCamera {
    /// Create a new `BagCamera` for the given `.bag` file path.
    ///
    /// On simulate builds this constructs a `FakeCamera` internally and
    /// emits a `tracing::warn!`.  The camera must still be configured with
    /// [`Camera::setup`] before calling [`Camera::read`].
    #[must_use]
    pub fn new(path: &Path) -> Self {
        tracing::warn!(
            bag_path = %path.display(),
            "BagCamera not implemented on macOS / simulate builds — \
             falling back to FakeCamera behaviour"
        );
        Self {
            path: path.to_owned(),
            inner: FakeCamera::new(),
        }
    }
}

impl Camera for BagCamera {
    fn setup(&mut self, device: &str, width: u32, height: u32, fps: u32) {
        tracing::debug!(
            bag_path = %self.path.display(),
            "BagCamera::setup delegating to FakeCamera (stub)"
        );
        self.inner.setup(device, width, height, fps);
    }

    fn read(&mut self) -> (ColorFrame, DepthFrame) {
        self.inner.read()
    }

    fn depth_intrinsics(&self) -> Intrinsics {
        self.inner.depth_intrinsics()
    }

    fn color_intrinsics(&self) -> Intrinsics {
        self.inner.color_intrinsics()
    }

    fn close(&mut self) {
        self.inner.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn bag_camera_stub_setup_and_read() {
        let mut cam = BagCamera::new(Path::new("/tmp/test.bag"));
        cam.setup("/tmp/test.bag", 640, 480, 30);

        let intr = cam.depth_intrinsics();
        assert_eq!(intr.width, 640);
        assert_eq!(intr.height, 480);

        let (color, depth) = cam.read();
        assert_eq!(color.data.shape(), &[480, 640, 3]);
        assert_eq!(depth.data.shape(), &[480, 640]);
    }

    #[test]
    fn bag_camera_stub_stores_path() {
        let path = Path::new("/data/recording.bag");
        let cam = BagCamera::new(path);
        assert_eq!(cam.path, path);
    }
}
