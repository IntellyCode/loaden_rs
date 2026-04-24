/// ST3215 UART servo driver abstraction.
///
/// Real implementation will be added later.  This stub exists so that
/// `HardwareContext` has a type to refer to.
pub trait St3215: Send + Sync {
    fn close(&mut self);
}

// ---------------------------------------------------------------------------
// Sim impl
// ---------------------------------------------------------------------------

/// No-op ST3215 stub for simulation.
pub struct FakeSt3215;

impl St3215 for FakeSt3215 {
    fn close(&mut self) {}
}
