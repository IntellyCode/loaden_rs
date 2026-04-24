//! Base-driver–specific instructions.
//!
//! Mirrors `robot/instructions/base_driver/` (rotate, strafe, straight, stop,
//! set_speeds).  Each struct holds the speed field(s) and a private
//! `was_executed` bool that flips to `true` on the first `execute` call.
//!
//! All five instructions implement [`crate::instructions::BaseDriverInstruction`]
//! and target [`crate::instructions::BaseDriverActions`].

use crate::instructions::{BaseDriverActions, BaseDriverInstruction};

// ---------------------------------------------------------------------------
// Rotate
// ---------------------------------------------------------------------------

/// Rotate the robot around its vertical axis at the given speed.
///
/// Mirrors `robot/instructions/base_driver/rotate_instruction.py`.
/// Positive speed → clockwise rotation.
#[derive(Debug)]
pub struct Rotate {
    speed: f64,
    was_executed: bool,
}

impl Rotate {
    #[must_use]
    pub fn new(speed: f64) -> Self {
        Self { speed, was_executed: false }
    }
}

impl BaseDriverInstruction for Rotate {
    fn execute(&mut self, driver: &mut dyn BaseDriverActions) {
        driver.rotate(self.speed);
        self.was_executed = true;
    }

    fn is_done(&self) -> bool {
        self.was_executed
    }

    fn name(&self) -> &'static str {
        "Rotate"
    }
}

// ---------------------------------------------------------------------------
// Strafe
// ---------------------------------------------------------------------------

/// Strafe the robot sideways at the given speed.
///
/// Mirrors `robot/instructions/base_driver/strafe_instruction.py`.
/// Positive speed → strafe right.
#[derive(Debug)]
pub struct Strafe {
    speed: f64,
    was_executed: bool,
}

impl Strafe {
    #[must_use]
    pub fn new(speed: f64) -> Self {
        Self { speed, was_executed: false }
    }
}

impl BaseDriverInstruction for Strafe {
    fn execute(&mut self, driver: &mut dyn BaseDriverActions) {
        driver.strafe(self.speed);
        self.was_executed = true;
    }

    fn is_done(&self) -> bool {
        self.was_executed
    }

    fn name(&self) -> &'static str {
        "Strafe"
    }
}

// ---------------------------------------------------------------------------
// Straight
// ---------------------------------------------------------------------------

/// Move the robot forward or backward at the given speed.
///
/// Mirrors `robot/instructions/base_driver/straight_instruction.py`.
/// Positive speed → forward; negative → backward.
#[derive(Debug)]
pub struct Straight {
    speed: f64,
    was_executed: bool,
}

impl Straight {
    #[must_use]
    pub fn new(speed: f64) -> Self {
        Self { speed, was_executed: false }
    }
}

impl BaseDriverInstruction for Straight {
    fn execute(&mut self, driver: &mut dyn BaseDriverActions) {
        driver.straight(self.speed);
        self.was_executed = true;
    }

    fn is_done(&self) -> bool {
        self.was_executed
    }

    fn name(&self) -> &'static str {
        "Straight"
    }
}

// ---------------------------------------------------------------------------
// Stop
// ---------------------------------------------------------------------------

/// Stop all motors immediately.
///
/// Mirrors `robot/instructions/base_driver/stop_instruction.py`.
#[derive(Debug)]
pub struct Stop {
    was_executed: bool,
}

impl Stop {
    #[must_use]
    pub fn new() -> Self {
        Self { was_executed: false }
    }
}

impl Default for Stop {
    fn default() -> Self {
        Self::new()
    }
}

impl BaseDriverInstruction for Stop {
    fn execute(&mut self, driver: &mut dyn BaseDriverActions) {
        driver.stop_all();
        self.was_executed = true;
    }

    fn is_done(&self) -> bool {
        self.was_executed
    }

    fn name(&self) -> &'static str {
        "Stop"
    }
}

// ---------------------------------------------------------------------------
// SetSpeeds
// ---------------------------------------------------------------------------

/// Set individual wheel speeds by motor position.
///
/// Mirrors `robot/instructions/base_driver/set_speeds_instruction.py`.
/// Python uses a `Dict[str, float]` with keys `fl_motor`, `fr_motor`,
/// `bl_motor`, `br_motor`.  In Rust the four values are individual fields.
#[derive(Debug)]
pub struct SetSpeeds {
    fl: f64,
    fr: f64,
    bl: f64,
    br: f64,
    was_executed: bool,
}

impl SetSpeeds {
    /// Construct with explicit per-motor speeds.
    ///
    /// Parameter names match the Python dict keys:
    /// `fl_motor`, `fr_motor`, `bl_motor`, `br_motor`.
    #[must_use]
    pub fn new(fl: f64, fr: f64, bl: f64, br: f64) -> Self {
        Self { fl, fr, bl, br, was_executed: false }
    }
}

impl BaseDriverInstruction for SetSpeeds {
    fn execute(&mut self, driver: &mut dyn BaseDriverActions) {
        driver.set_speeds(self.fl, self.fr, self.bl, self.br);
        self.was_executed = true;
    }

    fn is_done(&self) -> bool {
        self.was_executed
    }

    fn name(&self) -> &'static str {
        "SetSpeeds"
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instructions::BaseDriverActions;

    // -----------------------------------------------------------------------
    // Test helper: records the last call made to it
    // -----------------------------------------------------------------------
    #[derive(Debug, Default)]
    struct SpyDriver {
        last_call: Option<String>,
    }

    impl BaseDriverActions for SpyDriver {
        fn rotate(&mut self, speed: f64) {
            self.last_call = Some(format!("rotate:{speed}"));
        }
        fn strafe(&mut self, speed: f64) {
            self.last_call = Some(format!("strafe:{speed}"));
        }
        fn straight(&mut self, speed: f64) {
            self.last_call = Some(format!("straight:{speed}"));
        }
        fn stop_all(&mut self) {
            self.last_call = Some("stop_all".to_string());
        }
        fn set_speeds(&mut self, fl: f64, fr: f64, bl: f64, br: f64) {
            self.last_call = Some(format!("set_speeds:{fl},{fr},{bl},{br}"));
        }
    }

    #[test]
    fn test_rotate_calls_driver_and_marks_done() {
        let mut driver = SpyDriver::default();
        let mut instr = Rotate::new(42.0);
        assert!(!instr.is_done());
        instr.execute(&mut driver);
        assert!(instr.is_done());
        assert_eq!(driver.last_call.as_deref(), Some("rotate:42"));
    }

    #[test]
    fn test_strafe_calls_driver_and_marks_done() {
        let mut driver = SpyDriver::default();
        let mut instr = Strafe::new(-30.0);
        instr.execute(&mut driver);
        assert!(instr.is_done());
        assert_eq!(driver.last_call.as_deref(), Some("strafe:-30"));
    }

    #[test]
    fn test_straight_calls_driver_and_marks_done() {
        let mut driver = SpyDriver::default();
        let mut instr = Straight::new(100.0);
        instr.execute(&mut driver);
        assert!(instr.is_done());
        assert_eq!(driver.last_call.as_deref(), Some("straight:100"));
    }

    #[test]
    fn test_stop_calls_driver_and_marks_done() {
        let mut driver = SpyDriver::default();
        let mut instr = Stop::new();
        instr.execute(&mut driver);
        assert!(instr.is_done());
        assert_eq!(driver.last_call.as_deref(), Some("stop_all"));
    }

    #[test]
    fn test_set_speeds_calls_driver_and_marks_done() {
        let mut driver = SpyDriver::default();
        let mut instr = SetSpeeds::new(10.0, 20.0, -10.0, -20.0);
        instr.execute(&mut driver);
        assert!(instr.is_done());
        assert_eq!(
            driver.last_call.as_deref(),
            Some("set_speeds:10,20,-10,-20")
        );
    }
}
