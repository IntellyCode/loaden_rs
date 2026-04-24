use super::Camera;

/// No-op Camera stub for simulation.
pub struct FakeCamera;

impl Camera for FakeCamera {
    fn close(&mut self) {}
}
