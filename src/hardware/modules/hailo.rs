/// Hailo AI accelerator (`VDevice`) abstraction.
///
/// Real implementation will be added later.  This stub exists so that
/// `HardwareContext` has a type to refer to.
pub trait VDevice: Send + Sync {
    fn close(&mut self);
}

// ---------------------------------------------------------------------------
// Sim impl
// ---------------------------------------------------------------------------

/// No-op `VDevice` stub for simulation.
pub struct FakeVDevice;

impl VDevice for FakeVDevice {
    fn close(&mut self) {}
}
