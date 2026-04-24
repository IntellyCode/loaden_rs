mod fake;
mod frame;
pub mod intrinsics;

pub use fake::FakeCamera;
pub use frame::NumpyFrame;
pub use intrinsics::{DistortionModel, Intrinsics};

/// RealSense camera abstraction.
///
/// Real implementation will be added later.  This stub exists so that
/// `HardwareContext` has a type to refer to.
pub trait Camera: Send + Sync {
    fn close(&mut self);
}
