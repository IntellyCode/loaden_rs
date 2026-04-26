//! Base-driver instructions: Rotate, Strafe, Straight, Stop, SetSpeeds.

use crate::instructions::{BaseDriverActions, BaseDriverInstruction};

macro_rules! single_speed_instr {
    ($Name:ident, $method:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(Debug)]
        pub struct $Name { speed: f64, was_executed: bool }

        impl $Name {
            #[must_use]
            pub fn new(speed: f64) -> Self { Self { speed, was_executed: false } }
        }

        impl BaseDriverInstruction for $Name {
            fn execute(&mut self, driver: &mut dyn BaseDriverActions) {
                driver.$method(self.speed);
                self.was_executed = true;
            }
            fn is_done(&self) -> bool { self.was_executed }
            fn name(&self) -> &'static str { stringify!($Name) }
        }
    };
}

single_speed_instr!(Rotate,   rotate,   "Rotate around the vertical axis; positive = clockwise.");
single_speed_instr!(Strafe,   strafe,   "Strafe sideways; positive = right.");
single_speed_instr!(Straight, straight, "Move forward/backward; positive = forward.");

/// Stop all motors immediately.
#[derive(Debug, Default)]
pub struct Stop { was_executed: bool }

impl Stop {
    #[must_use]
    pub fn new() -> Self { Self { was_executed: false } }
}

impl BaseDriverInstruction for Stop {
    fn execute(&mut self, driver: &mut dyn BaseDriverActions) {
        driver.stop_all();
        self.was_executed = true;
    }
    fn is_done(&self) -> bool { self.was_executed }
    fn name(&self) -> &'static str { "Stop" }
}

/// Set individual wheel speeds `(fl, fr, bl, br)`.
#[derive(Debug)]
pub struct SetSpeeds { fl: f64, fr: f64, bl: f64, br: f64, was_executed: bool }

impl SetSpeeds {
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
    fn is_done(&self) -> bool { self.was_executed }
    fn name(&self) -> &'static str { "SetSpeeds" }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instructions::BaseDriverActions;

    #[derive(Debug, Default)]
    struct SpyDriver { last_call: Option<String> }

    impl BaseDriverActions for SpyDriver {
        fn rotate(&mut self, speed: f64)   { self.last_call = Some(format!("rotate:{speed}")); }
        fn strafe(&mut self, speed: f64)   { self.last_call = Some(format!("strafe:{speed}")); }
        fn straight(&mut self, speed: f64) { self.last_call = Some(format!("straight:{speed}")); }
        fn stop_all(&mut self)             { self.last_call = Some("stop_all".to_string()); }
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
        assert_eq!(driver.last_call.as_deref(), Some("set_speeds:10,20,-10,-20"));
    }
}
