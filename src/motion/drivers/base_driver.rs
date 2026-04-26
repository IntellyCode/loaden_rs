//! Four-wheel mecanum base driver.

use std::collections::HashMap;
use std::sync::Arc;

use tracing::{debug, info, warn};

use crate::config::Config;
use crate::hardware::HardwareContext;
use crate::instructions::BaseDriverActions;
use crate::motion::motor::{DCMotor, MotorError, MotorProtocol};

/// Speed increment per `update_speed` call.
pub const SPEED_STEP: f64 = 3.0;

/// Minimum speed below which motors stall; jump directly here to skip the dead zone.
pub const MIN_SPEED_THRESHOLD: f64 = 20.0;

/// Canonical wheel order.
pub const WHEEL_ORDER: [&str; 4] = ["fl_motor", "fr_motor", "bl_motor", "br_motor"];

/// Four-wheel mecanum base driver.
pub struct BaseDriver {
    motors: HashMap<String, DCMotor>,
    current_speeds: HashMap<String, f64>,
    /// PCA channel indices for the safety-net `Drop` impl; empty for GPIO.
    pca_motor_channels: Vec<usize>,
    hardware_context: Option<Arc<HardwareContext>>,
}

impl BaseDriver {
    /// Construct a `BaseDriver` from config, registering all four motors.
    pub fn new(
        config: &Config,
        hardware_context: Arc<HardwareContext>,
    ) -> Result<Self, MotorError> {
        let is_pca = config.busses().dc_pwm_source == "pca";
        let mut motors = HashMap::new();
        let mut current_speeds = HashMap::new();
        let mut pca_motor_channels = Vec::new();

        for name in WHEEL_ORDER {
            debug!(motor = name, "Registering motor");
            let motor = DCMotor::new(config, Arc::clone(&hardware_context), name)?;
            if is_pca {
                if let Some(mc) = config.motors().iter().find(|m| m.name == name) {
                    pca_motor_channels.push(mc.rpwm as usize);
                    pca_motor_channels.push(mc.lpwm as usize);
                }
            }
            motors.insert(name.to_string(), motor);
            current_speeds.insert(name.to_string(), 0.0);
        }

        info!("BaseDriver registered motors: {}", WHEEL_ORDER.join(", "));

        if is_pca {
            hardware_context.pca().set_frequency(f64::from(config.busses().dc_pwm_frequency));
        }

        Ok(Self { motors, current_speeds, pca_motor_channels, hardware_context: Some(hardware_context) })
    }

    /// Test-only constructor that bypasses hardware init.
    #[cfg(test)]
    #[must_use]
    pub fn new_bare_for_test() -> Self {
        let current_speeds = WHEEL_ORDER.iter().map(|&n| (n.to_string(), 0.0)).collect();
        Self {
            motors: HashMap::new(),
            current_speeds,
            pca_motor_channels: Vec::new(),
            hardware_context: None,
        }
    }

    /// Move all wheels at the same speed.
    pub fn straight(&mut self, target_speed: f64) {
        for name in WHEEL_ORDER {
            let clamped = self.step_motor(name, target_speed);
            *self.current_speeds.get_mut(name).expect("wheel registered") = clamped;
        }
        self.drive();
    }

    /// Rotate in place; positive `target_speed` → clockwise.
    pub fn rotate(&mut self, target_speed: f64) {
        let [fl, fr, bl, br] = [
            self.step_motor("fl_motor",  target_speed),
            self.step_motor("fr_motor", -target_speed),
            self.step_motor("bl_motor",  target_speed),
            self.step_motor("br_motor", -target_speed),
        ];
        self.current_speeds.insert("fl_motor".to_string(), fl);
        self.current_speeds.insert("fr_motor".to_string(), fr);
        self.current_speeds.insert("bl_motor".to_string(), bl);
        self.current_speeds.insert("br_motor".to_string(), br);
        self.drive();
    }

    /// Strafe sideways; positive `target_speed` → strafe right.
    pub fn strafe(&mut self, target_speed: f64) {
        let [fl, fr, bl, br] = [
            self.step_motor("fl_motor",  target_speed),
            self.step_motor("fr_motor", -target_speed),
            self.step_motor("bl_motor", -target_speed),
            self.step_motor("br_motor",  target_speed),
        ];
        self.current_speeds.insert("fl_motor".to_string(), fl);
        self.current_speeds.insert("fr_motor".to_string(), fr);
        self.current_speeds.insert("bl_motor".to_string(), bl);
        self.current_speeds.insert("br_motor".to_string(), br);
        self.drive();
    }

    /// Set individual wheel speeds directly.
    #[allow(clippy::similar_names)]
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
    pub fn stop_all(&mut self) {
        for name in WHEEL_ORDER {
            let Some(motor) = self.motors.get_mut(name) else { continue };
            if motor.is_running() {
                motor.stop();
                *self.current_speeds.get_mut(name).expect("wheel registered") = 0.0;
            }
        }
    }

    /// Return the last-applied speed for the named motor.
    #[must_use]
    pub fn current_speed(&self, name: &str) -> Option<f64> {
        self.current_speeds.get(name).copied()
    }

    #[inline]
    fn step_motor(&self, name: &str, target: f64) -> f64 {
        Self::clamp_speed(self.update_speed(name, target), target)
    }

    fn update_speed(&self, motor_name: &str, target_speed: f64) -> f64 {
        let current = *self.current_speeds
            .get(motor_name)
            .unwrap_or_else(|| panic!("Motor {motor_name} not registered"));

        let delta = target_speed - current;
        if delta.abs() < SPEED_STEP && target_speed.abs() < SPEED_STEP {
            return 0.0;
        }

        let sign = if delta > 0.0 { 1.0 } else { -1.0 };
        let mut speed = current + sign * SPEED_STEP;

        if speed.abs() < MIN_SPEED_THRESHOLD {
            if target_speed.abs() < MIN_SPEED_THRESHOLD {
                return 0.0;
            }
            speed = sign * MIN_SPEED_THRESHOLD;
        }

        speed
    }

    /// Clamp `new_speed` so it does not overshoot `target`.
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

impl Drop for BaseDriver {
    /// Zero every motor PWM channel unconditionally on drop.
    fn drop(&mut self) {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let Some(hw) = &self.hardware_context else { return };
            if self.pca_motor_channels.is_empty() {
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

impl BaseDriverActions for BaseDriver {
    fn rotate(&mut self, speed: f64) { self.rotate(speed); }
    fn strafe(&mut self, speed: f64) { self.strafe(speed); }
    fn straight(&mut self, speed: f64) { self.straight(speed); }
    fn stop_all(&mut self) { self.stop_all(); }
    fn set_speeds(&mut self, fl: f64, fr: f64, bl: f64, br: f64) { self.set_speeds(fl, fr, bl, br); }
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn steps() -> usize {
        (100.0_f64 / SPEED_STEP).ceil() as usize
    }

    #[test]
    fn test_rotate_sets_opposite_left_right_speeds() {
        let mut driver = BaseDriver::new_bare_for_test();
        for _ in 0..steps() { driver.rotate(100.0); }
        assert_eq!(driver.current_speeds["fl_motor"], 100.0);
        assert_eq!(driver.current_speeds["fr_motor"], -100.0);
        assert_eq!(driver.current_speeds["bl_motor"], 100.0);
        assert_eq!(driver.current_speeds["br_motor"], -100.0);
    }

    #[test]
    fn test_strafe_sets_diagonal_speed_pattern() {
        let mut driver = BaseDriver::new_bare_for_test();
        for _ in 0..steps() { driver.strafe(100.0); }
        assert_eq!(driver.current_speeds["fl_motor"], 100.0);
        assert_eq!(driver.current_speeds["fr_motor"], -100.0);
        assert_eq!(driver.current_speeds["bl_motor"], -100.0);
        assert_eq!(driver.current_speeds["br_motor"], 100.0);
    }

    #[test]
    fn test_set_speeds_applies_per_motor_targets() {
        let mut driver = BaseDriver::new_bare_for_test();
        for _ in 0..steps() { driver.set_speeds(100.0, 100.0, -100.0, -100.0); }
        assert_eq!(driver.current_speeds["fl_motor"], 100.0);
        assert_eq!(driver.current_speeds["fr_motor"], 100.0);
        assert_eq!(driver.current_speeds["bl_motor"], -100.0);
        assert_eq!(driver.current_speeds["br_motor"], -100.0);
    }

    #[test]
    fn test_clamp_speed_boundary_cases() {
        let cases: &[(f64, f64, f64)] = &[
            (105.0, 100.0, 100.0),
            (-105.0, -100.0, -100.0),
            (5.0, 0.0, 5.0),
        ];
        for &(new_speed, target, expected) in cases {
            assert_eq!(
                BaseDriver::clamp_speed(new_speed, target),
                expected,
                "clamp_speed({new_speed}, {target}) should be {expected}"
            );
        }
    }

    #[test]
    fn test_straight_ramps_to_full_speed() {
        let mut driver = BaseDriver::new_bare_for_test();
        for _ in 0..steps() { driver.straight(100.0); }
        for name in WHEEL_ORDER {
            assert_eq!(driver.current_speeds[name], 100.0, "motor {name} should be at 100");
        }
    }

    #[test]
    fn test_straight_ramps_to_zero_from_full_speed() {
        let mut driver = BaseDriver::new_bare_for_test();
        for _ in 0..steps() { driver.straight(100.0); }
        for _ in 0..steps() { driver.straight(0.0); }
        for name in WHEEL_ORDER {
            assert_eq!(driver.current_speeds[name], 0.0, "motor {name} should be at 0");
        }
    }

    #[test]
    fn test_stiction_jump_from_zero_to_target_above_threshold() {
        let driver = BaseDriver::new_bare_for_test();
        let first = driver.update_speed("fl_motor", 25.0);
        assert_eq!(first, MIN_SPEED_THRESHOLD, "first call should jump to MIN_SPEED_THRESHOLD=20, got {first}");

        let mut driver2 = BaseDriver::new_bare_for_test();
        driver2.straight(25.0);
        let fl_after_first = driver2.current_speeds["fl_motor"];
        assert_eq!(fl_after_first, 20.0, "after first straight(25), fl should be 20.0, got {fl_after_first}");

        driver2.straight(25.0);
        let fl_after_second = driver2.current_speeds["fl_motor"];
        assert_eq!(fl_after_second, 23.0, "after second straight(25), fl should be 23.0, got {fl_after_second}");

        driver2.straight(25.0);
        let fl_after_third = driver2.current_speeds["fl_motor"];
        assert_eq!(fl_after_third, 25.0, "after third straight(25), fl should be 25.0, got {fl_after_third}");
    }

    #[test]
    fn test_stiction_snap_to_zero_for_target_below_threshold() {
        let driver = BaseDriver::new_bare_for_test();
        let result = driver.update_speed("fl_motor", 10.0);
        assert_eq!(result, 0.0, "target below MIN_SPEED_THRESHOLD should snap to 0, got {result}");
    }
}
