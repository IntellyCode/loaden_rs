//! `BagCamera` — delegates to `FakeCamera` on simulate builds.
//!
//! The `.bag` file replay path requires `rs::config::enable_device_from_file` behind
//! `librealsense2`, which does not build cleanly on macOS. This stub wraps `FakeCamera`
//! on simulate builds and emits a warning. A full implementation can replace this when
//! building with `--no-default-features` on Linux if bag-replay is needed.

use std::path::{Path, PathBuf};

use super::fake::FakeCamera;
use super::frame::{ColorFrame, DepthFrame};
use super::intrinsics::Intrinsics;
use super::Camera;

/// Bag-file replay camera (stub).
///
/// On simulate builds wraps [`FakeCamera`] and logs a warning; `path` is stored for
/// diagnostics but not opened.
pub struct BagCamera {
    path: PathBuf,
    inner: FakeCamera,
}

impl BagCamera {
    /// Create a new `BagCamera`. On simulate builds constructs a `FakeCamera` internally.
    #[must_use]
    pub fn new(path: &Path) -> Self {
        tracing::warn!(
            bag_path = %path.display(),
            "BagCamera not implemented on macOS / simulate builds — falling back to FakeCamera"
        );
        Self { path: path.to_owned(), inner: FakeCamera::new() }
    }
}

impl Camera for BagCamera {
    fn setup(&mut self, device: &str, width: u32, height: u32, fps: u32) {
        tracing::debug!(bag_path = %self.path.display(), "BagCamera::setup delegating to FakeCamera");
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
