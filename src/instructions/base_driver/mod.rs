//! `BaseDriverInstr` enum — stack-allocated replacement for boxed trait objects.

use crate::instructions::BaseDriverActions;

/// Stack-allocated instruction for the mecanum base driver.
#[derive(Debug, Clone, Copy)]
pub enum BaseDriverInstr {
    /// No-op; always reports done.
    Empty,
    /// Stop all motors.
    Stop { done: bool },
    /// Set individual wheel speeds `(fl, fr, bl, br)`.
    SetSpeeds { fl: f64, fr: f64, bl: f64, br: f64, done: bool },
    /// Rotate around the vertical axis; positive = clockwise.
    Rotate { value: f64, done: bool },
    /// Strafe sideways; positive = right.
    Strafe { value: f64, done: bool },
    /// Move forward/backward; positive = forward.
    Straight { value: f64, done: bool },
}

impl BaseDriverInstr {
    /// Short display name for logging.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Empty => "Empty",
            Self::Stop { .. } => "Stop",
            Self::SetSpeeds { .. } => "SetSpeeds",
            Self::Rotate { .. } => "Rotate",
            Self::Strafe { .. } => "Strafe",
            Self::Straight { .. } => "Straight",
        }
    }

    /// Execute the instruction against the driver and mark it done.
    pub fn execute(&mut self, driver: &mut dyn BaseDriverActions) {
        match self {
            Self::Empty => {}
            Self::Stop { done } => { driver.stop_all(); *done = true; }
            Self::SetSpeeds { fl, fr, bl, br, done } => { driver.set_speeds(*fl, *fr, *bl, *br); *done = true; }
            Self::Rotate { value, done } => { driver.rotate(*value); *done = true; }
            Self::Strafe { value, done } => { driver.strafe(*value); *done = true; }
            Self::Straight { value, done } => { driver.straight(*value); *done = true; }
        }
    }

    /// Returns `true` once the instruction has been executed (or for `Empty`, always).
    pub fn is_done(&self) -> bool {
        match self {
            Self::Empty => true,
            Self::Stop { done } | Self::Rotate { done, .. } | Self::Strafe { done, .. }
            | Self::Straight { done, .. } | Self::SetSpeeds { done, .. } => *done,
        }
    }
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
        let mut instr = BaseDriverInstr::Rotate { value: 42.0, done: false };
        assert!(!instr.is_done());
        instr.execute(&mut driver);
        assert!(instr.is_done());
        assert_eq!(driver.last_call.as_deref(), Some("rotate:42"));
    }

    #[test]
    fn test_strafe_calls_driver_and_marks_done() {
        let mut driver = SpyDriver::default();
        let mut instr = BaseDriverInstr::Strafe { value: -30.0, done: false };
        instr.execute(&mut driver);
        assert!(instr.is_done());
        assert_eq!(driver.last_call.as_deref(), Some("strafe:-30"));
    }

    #[test]
    fn test_straight_calls_driver_and_marks_done() {
        let mut driver = SpyDriver::default();
        let mut instr = BaseDriverInstr::Straight { value: 100.0, done: false };
        instr.execute(&mut driver);
        assert!(instr.is_done());
        assert_eq!(driver.last_call.as_deref(), Some("straight:100"));
    }

    #[test]
    fn test_stop_calls_driver_and_marks_done() {
        let mut driver = SpyDriver::default();
        let mut instr = BaseDriverInstr::Stop { done: false };
        instr.execute(&mut driver);
        assert!(instr.is_done());
        assert_eq!(driver.last_call.as_deref(), Some("stop_all"));
    }

    #[test]
    fn test_set_speeds_calls_driver_and_marks_done() {
        let mut driver = SpyDriver::default();
        let mut instr = BaseDriverInstr::SetSpeeds { fl: 10.0, fr: 20.0, bl: -10.0, br: -20.0, done: false };
        instr.execute(&mut driver);
        assert!(instr.is_done());
        assert_eq!(driver.last_call.as_deref(), Some("set_speeds:10,20,-10,-20"));
    }

    #[test]
    fn test_empty_always_done() {
        let instr = BaseDriverInstr::Empty;
        assert!(instr.is_done());
    }
}
