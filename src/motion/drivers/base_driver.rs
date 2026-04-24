//! Four-wheel mecanum base driver.
//!
//! Mirrors `robot/motion/drivers/base_driver.py` and
//! `robot/motion/drivers/driver.py`.
//!
//! # Design
//!
//! The Python `Driver` abstract base class is folded directly into `BaseDriver`
//! because there is only one concrete driver in the runtime path.  The
//! `arm_driver` is deprecated/dead code and is not ported.
//!
//! `BaseDriver` implements [`crate::instructions::BaseDriverActions`] so it can
//! receive typed instructions from the instruction queue without any runtime
//! downcast.
//!
//! # Thread safety
//!
//! `BaseDriver` is not `Sync` and is intended to be owned by a single worker
//! thread (the motion loop).  The instruction queue is `Arc<InstructionQueue>`
//! and is shared, so no locking on the driver side is required.

use std::collections::HashMap;
use std::sync::Arc;

use tracing::{debug, info};

use crate::config::Config;
use crate::hardware::HardwareContext;
use crate::instructions::BaseDriverActions;
use crate::motion::motor::{DCMotor, MotorError, MotorProtocol};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Speed increment per `_update_speed` call.
///
/// Matches `BaseDriver.SPEED_STEP = 3` in Python.
pub const SPEED_STEP: f64 = 3.0;

/// Canonical wheel order.
///
/// Matches `BaseDriver.WHEEL_ORDER` in Python.
pub const WHEEL_ORDER: [&str; 4] = ["fl_motor", "fr_motor", "bl_motor", "br_motor"];

// ---------------------------------------------------------------------------
// BaseDriver
// ---------------------------------------------------------------------------

/// Four-wheel mecanum base driver.
pub struct BaseDriver {
    motors: HashMap<String, DCMotor>,
    current_speeds: HashMap<String, f64>,
}

impl BaseDriver {
    /// Construct a `BaseDriver` by building four `DCMotor` instances from config.
    ///
    /// If `config.busses().dc_pwm_source == "pca"`, sets the PCA frequency
    /// before returning.
    ///
    /// # Errors
    /// Returns [`MotorError`] if any motor cannot be constructed from config.
    pub fn new(
        config: &Config,
        hardware_context: Arc<HardwareContext>,
    ) -> Result<Self, MotorError> {
        let mut motors: HashMap<String, DCMotor> = HashMap::new();
        let mut current_speeds: HashMap<String, f64> = HashMap::new();

        for name in WHEEL_ORDER {
            debug!(motor = name, "Registering motor");
            let motor = DCMotor::new(config, Arc::clone(&hardware_context), name)?;
            motors.insert(name.to_string(), motor);
            current_speeds.insert(name.to_string(), 0.0);
        }

        info!(
            "BaseDriver registered motors: {}",
            WHEEL_ORDER.join(", ")
        );

        // Mirror Python: if dc_pwm_source == "pca", set PCA frequency on init.
        if config.busses().dc_pwm_source == "pca" {
            let freq = f64::from(config.busses().dc_pwm_frequency);
            hardware_context.pca().set_frequency(freq);
        }

        Ok(Self { motors, current_speeds })
    }

    /// Test-only constructor that bypasses hardware init.
    ///
    /// Equivalent to Python's `object.__new__(BaseDriver)` pattern used in
    /// `test_base_driver.py` and `test_smooth_pwm.py`.  Returns a `BaseDriver`
    /// with empty motors and all four wheel speeds initialised to 0.0.
    ///
    /// This lets tests exercise the pure math helpers (`rotate`, `strafe`,
    /// `straight`, `set_speeds`, `clamp_speed`, `update_speed`) without
    /// needing real hardware or config.
    ///
    /// Justified: `DCMotor::new` touches GPIO hardware; skipping it is the only
    /// way to test the arithmetic in isolation, exactly as the Python tests do.
    #[cfg(test)]
    #[must_use]
    pub fn new_bare_for_test() -> Self {
        let mut current_speeds = HashMap::new();
        for name in WHEEL_ORDER {
            current_speeds.insert(name.to_string(), 0.0);
        }
        Self {
            motors: HashMap::new(),
            current_speeds,
        }
    }

    // -----------------------------------------------------------------------
    // Public motion methods (also implement BaseDriverActions)
    // -----------------------------------------------------------------------

    /// Move all wheels at the same speed (forward or backward).
    ///
    /// # Panics
    /// Panics if a wheel name is not registered in the current-speeds map.
    pub fn straight(&mut self, target_speed: f64) {
        for name in WHEEL_ORDER {
            let clamped = self.step_motor(name, target_speed);
            *self.current_speeds.get_mut(name).expect("wheel registered") = clamped;
        }
        self.drive();
    }

    /// Rotate in place: left wheels forward, right wheels backward (or vice
    /// versa).  Positive `target_speed` → clockwise rotation.
    pub fn rotate(&mut self, target_speed: f64) {
        let fl = self.step_motor("fl_motor",  target_speed);
        let fr = self.step_motor("fr_motor", -target_speed);
        let bl = self.step_motor("bl_motor",  target_speed);
        let br = self.step_motor("br_motor", -target_speed);
        self.current_speeds.insert("fl_motor".to_string(), fl);
        self.current_speeds.insert("fr_motor".to_string(), fr);
        self.current_speeds.insert("bl_motor".to_string(), bl);
        self.current_speeds.insert("br_motor".to_string(), br);
        self.drive();
    }

    /// Strafe sideways using the mecanum wheel diagonal pattern.
    /// Positive `target_speed` → strafe right.
    pub fn strafe(&mut self, target_speed: f64) {
        let fl = self.step_motor("fl_motor",  target_speed);
        let fr = self.step_motor("fr_motor", -target_speed);
        let bl = self.step_motor("bl_motor", -target_speed);
        let br = self.step_motor("br_motor",  target_speed);
        self.current_speeds.insert("fl_motor".to_string(), fl);
        self.current_speeds.insert("fr_motor".to_string(), fr);
        self.current_speeds.insert("bl_motor".to_string(), bl);
        self.current_speeds.insert("br_motor".to_string(), br);
        self.drive();
    }

    /// Set individual wheel speeds directly.
    ///
    /// Each speed is ramped and clamped before being applied.
    #[allow(clippy::similar_names)] // fl_s/fr_s/bl_s/br_s are intentional wheel-speed acronyms
    pub fn set_speeds(&mut self, fl: f64, fr: f64, bl: f64, br: f64) {
        let fl_s = self.step_motor("fl_motor", fl);
        let fr_s = self.step_motor("fr_motor", fr);
        let bl_s = self.step_motor("bl_motor", bl);
        let br_s = self.step_motor("br_motor", br);
        self.current_speeds.insert("fl_motor".to_string(), fl_s);
        self.current_speeds.insert("fr_motor".to_string(), fr_s);
        self.current_speeds.insert("bl_motor".to_string(), bl_s);
        self.current_speeds.insert("br_motor".to_string(), br_s);
        self.drive();
    }

    /// Stop all running motors and reset their speeds to 0.
    ///
    /// # Panics
    /// Panics if a wheel name is not registered in the current-speeds map.
    pub fn stop_all(&mut self) {
        for name in WHEEL_ORDER {
            let Some(motor) = self.motors.get_mut(name) else { continue };
            if motor.is_running() {
                motor.stop();
                *self.current_speeds.get_mut(name).expect("wheel registered") = 0.0;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Accessors (used by DriverState / tests)
    // -----------------------------------------------------------------------

    /// Return the last-applied speed for the named motor.
    ///
    /// Returns `None` if the motor name is not registered.
    #[must_use]
    pub fn current_speed(&self, name: &str) -> Option<f64> {
        self.current_speeds.get(name).copied()
    }

    // -----------------------------------------------------------------------
    // Internal helpers — mirrors Python underscore methods
    // -----------------------------------------------------------------------

    /// Ramp and clamp a single motor: one `update_speed` step towards `target`,
    /// then clamp so we don't overshoot.
    ///
    /// Extracted to eliminate the repeated `Self::clamp_speed(self.update_speed(name, t), t)`
    /// pattern that appears once per wheel in `straight`, `rotate`, `strafe`, and `set_speeds`.
    #[inline]
    fn step_motor(&self, name: &str, target: f64) -> f64 {
        Self::clamp_speed(self.update_speed(name, target), target)
    }

    /// Incrementally step `current_speed` towards `target_speed` by at most
    /// `SPEED_STEP`.
    ///
    /// Mirrors `BaseDriver._update_speed`.  If `|delta| < SPEED_STEP` AND
    /// `|target_speed| < SPEED_STEP`, returns `0.0` (snap-to-zero dead zone).
    fn update_speed(&self, motor_name: &str, target_speed: f64) -> f64 {
        let current = *self
            .current_speeds
            .get(motor_name)
            .unwrap_or_else(|| panic!("Motor {motor_name} not registered"));

        let delta = target_speed - current;

        if delta.abs() < SPEED_STEP && target_speed.abs() < SPEED_STEP {
            return 0.0;
        }

        let sign = if delta > 0.0 { 1.0 } else { -1.0 };
        current + sign * SPEED_STEP
    }

    /// Clamp `new_speed` so it does not overshoot `target`.
    ///
    /// Mirrors `BaseDriver._clamp_speed`.
    #[must_use]
    pub fn clamp_speed(new_speed: f64, target: f64) -> f64 {
        if target > 0.0 {
            new_speed.min(target)
        } else if target < 0.0 {
            new_speed.max(target)
        } else {
            new_speed
        }
    }

    /// Apply current speeds to each motor.
    ///
    /// Mirrors `BaseDriver._drive`.  Skips hardware calls when the motor map
    /// is empty (e.g. in test-only instances).
    fn drive(&mut self) {
        for name in WHEEL_ORDER {
            let Some(&value) = self.current_speeds.get(name) else { continue };
            crate::logs::tab(name, &format!("{value:.2}"));
            let Some(motor) = self.motors.get_mut(name) else { continue };
            if motor.is_running() {
                motor.set_speed(value);
            } else {
                motor.start(value);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// BaseDriverActions impl
// ---------------------------------------------------------------------------

impl BaseDriverActions for BaseDriver {
    fn rotate(&mut self, speed: f64) {
        self.rotate(speed);
    }

    fn strafe(&mut self, speed: f64) {
        self.strafe(speed);
    }

    fn straight(&mut self, speed: f64) {
        self.straight(speed);
    }

    fn stop_all(&mut self) {
        self.stop_all();
    }

    fn set_speeds(&mut self, fl: f64, fr: f64, bl: f64, br: f64) {
        self.set_speeds(fl, fr, bl, br);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[allow(clippy::float_cmp)] // motor speed tests compare against exact integer-valued literals (no accumulated FP error)
mod tests {
    use super::*;

    /// Number of steps to ramp from 0 to 100 at `SPEED_STEP` per call.
    ///
    /// Mirrors Python's `STEPS = math.ceil(100 / BaseDriver.SPEED_STEP)`.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // test values are bounded constants; ceil() is non-negative and small
    fn steps() -> usize {
        (100.0_f64 / SPEED_STEP).ceil() as usize
    }

    // -----------------------------------------------------------------------
    // test_base_driver.py ports
    // -----------------------------------------------------------------------

    #[test]
    fn test_rotate_sets_opposite_left_right_speeds() {
        let mut driver = BaseDriver::new_bare_for_test();
        for _ in 0..steps() {
            driver.rotate(100.0);
        }
        assert_eq!(driver.current_speeds["fl_motor"], 100.0);
        assert_eq!(driver.current_speeds["fr_motor"], -100.0);
        assert_eq!(driver.current_speeds["bl_motor"], 100.0);
        assert_eq!(driver.current_speeds["br_motor"], -100.0);
    }

    #[test]
    fn test_strafe_sets_diagonal_speed_pattern() {
        let mut driver = BaseDriver::new_bare_for_test();
        for _ in 0..steps() {
            driver.strafe(100.0);
        }
        assert_eq!(driver.current_speeds["fl_motor"], 100.0);
        assert_eq!(driver.current_speeds["fr_motor"], -100.0);
        assert_eq!(driver.current_speeds["bl_motor"], -100.0);
        assert_eq!(driver.current_speeds["br_motor"], 100.0);
    }

    #[test]
    fn test_set_speeds_applies_per_motor_targets() {
        let mut driver = BaseDriver::new_bare_for_test();
        for _ in 0..steps() {
            driver.set_speeds(100.0, 100.0, -100.0, -100.0);
        }
        assert_eq!(driver.current_speeds["fl_motor"], 100.0);
        assert_eq!(driver.current_speeds["fr_motor"], 100.0);
        assert_eq!(driver.current_speeds["bl_motor"], -100.0);
        assert_eq!(driver.current_speeds["br_motor"], -100.0);
    }

    /// Table-driven test for `clamp_speed` boundary cases.
    ///
    /// Consolidates three near-identical one-liner tests (positive overshoot,
    /// negative overshoot, zero-target pass-through) into a single parameterised case.
    #[test]
    fn test_clamp_speed_boundary_cases() {
        // (new_speed, target, expected)
        let cases: &[(f64, f64, f64)] = &[
            (105.0, 100.0, 100.0),   // positive overshoot → clamped to target
            (-105.0, -100.0, -100.0), // negative overshoot → clamped to target
            (5.0, 0.0, 5.0),          // zero target → value passed through unchanged
        ];
        for &(new_speed, target, expected) in cases {
            assert_eq!(
                BaseDriver::clamp_speed(new_speed, target),
                expected,
                "clamp_speed({new_speed}, {target}) should be {expected}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // test_smooth_pwm.py ports
    // -----------------------------------------------------------------------

    #[test]
    fn test_straight_ramps_to_full_speed() {
        let mut driver = BaseDriver::new_bare_for_test();
        for _ in 0..steps() {
            driver.straight(100.0);
        }
        for name in WHEEL_ORDER {
            assert_eq!(
                driver.current_speeds[name], 100.0,
                "motor {name} should be at 100"
            );
        }
    }

    #[test]
    fn test_straight_ramps_to_zero_from_full_speed() {
        let mut driver = BaseDriver::new_bare_for_test();
        for _ in 0..steps() {
            driver.straight(100.0);
        }
        for _ in 0..steps() {
            driver.straight(0.0);
        }
        for name in WHEEL_ORDER {
            assert_eq!(
                driver.current_speeds[name], 0.0,
                "motor {name} should be at 0"
            );
        }
    }
}
