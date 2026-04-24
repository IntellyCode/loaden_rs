/// ST3215 UART servo driver abstraction.
///
/// Real implementation will be added later.  This stub exists so that
/// `HardwareContext` has a type to refer to.
pub trait St3215: Send + Sync {
    fn close(&mut self);
    /// Move servo `id` to tick position `pos`.  Returns `true` on success.
    fn move_to(&mut self, id: u8, pos: i32) -> bool;
    /// Stop servo `id`.
    fn stop_servo(&mut self, id: u8);
    /// Read current tick position of servo `id`.
    fn read_position(&mut self, id: u8) -> i32;
}

// ---------------------------------------------------------------------------
// Sim impl
// ---------------------------------------------------------------------------

/// Simulated ST3215 driver — tracks the last position written per ID.
pub struct FakeSt3215 {
    /// Last position written by `move_to`.  Exposed for test assertions.
    pub position: i32,
    /// Whether `stop_servo` was called.
    pub stopped: bool,
}

impl FakeSt3215 {
    #[must_use]
    pub fn new() -> Self {
        Self {
            position: 0,
            stopped: false,
        }
    }
}

impl Default for FakeSt3215 {
    fn default() -> Self {
        Self::new()
    }
}

impl St3215 for FakeSt3215 {
    fn close(&mut self) {}

    fn move_to(&mut self, _id: u8, pos: i32) -> bool {
        // Mirror Python _FakeST3215.WritePosition: position % MAX_POSITION (4095)
        const MAX_POSITION: i32 = 4095;
        self.position = pos % MAX_POSITION;
        true
    }

    fn stop_servo(&mut self, _id: u8) {
        self.stopped = true;
    }

    fn read_position(&mut self, _id: u8) -> i32 {
        self.position
    }
}
