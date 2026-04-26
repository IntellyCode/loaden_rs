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

use tracing::{debug, info, warn};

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

/// Minimum speed threshold for the stiction-jump logic.
///
/// Matches `BaseDriver.MIN_SPEED_THRESHOLD = 20` in Python new branch.
/// Motors below this speed are in the mechanical dead zone and stall;
/// `update_speed` jumps directly to this threshold instead of creeping through it.
pub const MIN_SPEED_THRESHOLD: f64 = 20.0;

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
    /// PCA9685 PWM channel indices for every motor PWM pin (both rpwm and lpwm
    /// for all four motors).  Collected at construction time so the `Drop` impl
    /// can zero them directly — bypassing the normal `drive()` path — even
    /// during panic unwind when the `DCMotor` instances may be in an undefined
    /// state.
    ///
    /// Only populated when the PWM source is `"pca"`.  Empty for `"gpio"`-backed
    /// motors (GPIO PWM stops automatically when the `PwmPin` is dropped).
    pca_motor_channels: Vec<usize>,
    /// Shared hardware context retained so the `Drop` impl can acquire the PCA
    /// mutex directly.
    hardware_context: Option<Arc<HardwareContext>>,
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

        // Collect PCA channel indices for the Drop safety net.
        // Only relevant when dc_pwm_source == "pca"; left empty for GPIO.
        let mut pca_motor_channels: Vec<usize> = Vec::new();
        let is_pca = config.busses().dc_pwm_source == "pca";

        for name in WHEEL_ORDER {
            debug!(motor = name, "Registering motor");
            let motor = DCMotor::new(config, Arc::clone(&hardware_context), name)?;

            // Record both PWM channel indices so Drop can zero them directly.
            if is_pca {
                if let Some(mc) = config.motors().iter().find(|m| m.name == name) {
                    pca_motor_channels.push(mc.rpwm as usize);
                    pca_motor_channels.push(mc.lpwm as usize);
                }
            }

            motors.insert(name.to_string(), motor);
            current_speeds.insert(name.to_string(), 0.0);
        }

        info!(
            "BaseDriver registered motors: {}",
            WHEEL_ORDER.join(", ")
        );

        // Mirror Python: if dc_pwm_source == "pca", set PCA frequency on init.
        if is_pca {
            let freq = f64::from(config.busses().dc_pwm_frequency);
            hardware_context.pca().set_frequency(freq);
        }

        Ok(Self {
            motors,
            current_speeds,
            pca_motor_channels,
            hardware_context: Some(hardware_context),
        })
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
            pca_motor_channels: Vec::new(),
            hardware_context: None,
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
    /// Mirrors `BaseDriver._update_speed` (Python new branch).  If
    /// `|delta| < SPEED_STEP` AND `|target_speed| < SPEED_STEP`, returns `0.0`
    /// (snap-to-zero dead zone).
    ///
    /// After the step, applies the stiction-jump block: if the stepped speed is
    /// below `MIN_SPEED_THRESHOLD` but the target is at or above it, the speed
    /// jumps directly to `sign * MIN_SPEED_THRESHOLD` so that the motor
    /// accelerates past the mechanical dead zone in one call rather than creeping
    /// through it.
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
        let mut speed = current + sign * SPEED_STEP;

        // Stiction-jump block — mirrors Python new branch `_update_speed` lines 48-52.
        // If the stepped speed is still in the mechanical dead zone...
        if speed.abs() < MIN_SPEED_THRESHOLD {
            if target_speed.abs() < MIN_SPEED_THRESHOLD {
                // Target is also in the dead zone — snap to zero.
                return 0.0;
            }
            // Target is above the threshold — jump to the threshold directly.
            speed = sign * MIN_SPEED_THRESHOLD;
        }

        speed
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
// Drop — last-resort motor zeroing
// ---------------------------------------------------------------------------

impl Drop for BaseDriver {
    /// Zero every motor PWM channel unconditionally.
    ///
    /// This is the "oh-shit" safety net: it fires even when the process is
    /// unwinding from a panic, ensuring that PCA9685 channels do not stay at
    /// whatever duty cycle was last written.
    ///
    /// Implementation notes
    /// --------------------
    /// * The whole body is wrapped in `std::panic::catch_unwind` so this `Drop`
    ///   impl itself can never trigger a double-panic (which would abort the
    ///   process with a confusing error message).
    /// * Rather than calling the normal `stop_all()` path — which goes through
    ///   the `DCMotor` lifecycle machinery and could re-panic if motors are in a
    ///   bad state — we lock the PCA bus directly and write `0` to every
    ///   recorded PWM channel index.
    /// * If the PCA mutex is poisoned we log a warning and skip — we must not
    ///   re-panic from inside `Drop`.
    fn drop(&mut self) {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let Some(hw) = &self.hardware_context else {
                // Test-only instances have no hardware context — nothing to zero.
                return;
            };
            if self.pca_motor_channels.is_empty() {
                // GPIO-backed motors: their PwmPin Drop handles cleanup automatically.
                return;
            }
            match hw.pca.lock() {
                Ok(mut pca) => {
                    for &ch in &self.pca_motor_channels {
                        pca.channel_mut(ch).set_duty_cycle(0);
                    }
                }
                Err(_) => {
                    warn!("BaseDriver drop: pca mutex poisoned — cannot zero motor channels");
                }
            }
        }));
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

    // -----------------------------------------------------------------------
    // test_stiction_jump: target=25 from 0 → first call returns 20 (jump to
    // MIN_SPEED_THRESHOLD), then ramps from 20 toward 25 in SPEED_STEP increments.
    //
    // Mirrors Python new branch `_update_speed` stiction-jump block.
    // -----------------------------------------------------------------------

    #[test]
    fn test_stiction_jump_from_zero_to_target_above_threshold() {
        let driver = BaseDriver::new_bare_for_test();

        // First step: current=0, target=25 → step = 0+3 = 3, but 3 < 20 so jump to 20.
        let first = driver.update_speed("fl_motor", 25.0);
        assert_eq!(
            first, MIN_SPEED_THRESHOLD,
            "first call should jump to MIN_SPEED_THRESHOLD=20, got {first}"
        );

        // Simulate applying the speed and then stepping again.
        // Create a driver with fl_motor at 20, target=25.
        let mut driver2 = BaseDriver::new_bare_for_test();
        // Manually set current speed to 20 by doing enough straight(25) calls
        // (first call gives 20, second call: current=20, delta=5, 20+3=23 < 25 → no jump)
        driver2.straight(25.0); // current becomes clamp(20, 25) = 20
        let fl_after_first = driver2.current_speeds["fl_motor"];
        assert_eq!(fl_after_first, 20.0, "after first straight(25), fl should be 20.0, got {fl_after_first}");

        driver2.straight(25.0); // current=20, delta=5, step=23, 23>=20 so no jump, clamp(23,25)=23
        let fl_after_second = driver2.current_speeds["fl_motor"];
        assert_eq!(fl_after_second, 23.0, "after second straight(25), fl should be 23.0, got {fl_after_second}");

        driver2.straight(25.0); // current=23, delta=2, step=26, clamp(26,25)=25
        let fl_after_third = driver2.current_speeds["fl_motor"];
        assert_eq!(fl_after_third, 25.0, "after third straight(25), fl should be 25.0, got {fl_after_third}");
    }

    /// Verify that target below MIN_SPEED_THRESHOLD (but above SPEED_STEP) snaps to 0.
    #[test]
    fn test_stiction_snap_to_zero_for_target_below_threshold() {
        let driver = BaseDriver::new_bare_for_test();
        // target=10, current=0: step=3, 3 < 20, target=10 < 20 → snap to 0
        let result = driver.update_speed("fl_motor", 10.0);
        assert_eq!(result, 0.0, "target below MIN_SPEED_THRESHOLD should snap to 0, got {result}");
    }
}
