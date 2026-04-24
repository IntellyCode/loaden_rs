mod fake;
mod frame;
pub mod intrinsics;
#[cfg(feature = "hardware-realsense")]
mod realsense;

pub use fake::FakeCamera;
pub use frame::{ColorFrame, DepthFrame, NumpyFrame};
pub use intrinsics::{DistortionModel, Intrinsics};
#[cfg(feature = "hardware-realsense")]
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
