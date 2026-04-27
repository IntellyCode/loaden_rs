//! Four-wheel mecanum base driver.

use std::fmt::Write as FmtWrite;
use std::sync::Arc;

use tracing::{debug, info, warn};

use crate::config::Config;
use crate::hardware::HardwareContext;
use crate::instructions::BaseDriverActions;
use crate::motion::motor::{DCMotor, MotorError, MotorProtocol};

pub const SPEED_STEP: f64 = 3.0;
pub const MIN_SPEED_THRESHOLD: f64 = 20.0;

/// Canonical wheel index for the four-wheel mecanum base.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wheel {
    Fl = 0,
    Fr = 1,
    Bl = 2,
    Br = 3,
}

impl Wheel {
    /// Returns the config-level motor name for this wheel.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Wheel::Fl => "fl_motor",
            Wheel::Fr => "fr_motor",
            Wheel::Bl => "bl_motor",
            Wheel::Br => "br_motor",
        }
    }

    /// Parses a motor name string into a `Wheel`, returns `None` for unknown names.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "fl_motor" => Some(Wheel::Fl),
            "fr_motor" => Some(Wheel::Fr),
            "bl_motor" => Some(Wheel::Bl),
            "br_motor" => Some(Wheel::Br),
            _ => None,
        }
    }
}

/// Iteration order for all four wheels.
pub const WHEEL_ORDER: [Wheel; 4] = [Wheel::Fl, Wheel::Fr, Wheel::Bl, Wheel::Br];

/// Four-wheel mecanum base driver.
pub struct BaseDriver {
    motors: [Option<DCMotor>; 4],
    current_speeds: [f64; 4],
    pca_motor_channels: Vec<usize>,
    hardware_context: Option<Arc<HardwareContext>>,
    /// Scratch buffer for formatting tab values in `drive()`, avoids one heap alloc per wheel per frame.
    tab_buf: String,
}

impl BaseDriver {
    pub fn new(config: &Config, hardware_context: Arc<HardwareContext>) -> Result<Self, MotorError> {
        let is_pca = config.busses().dc_pwm_source == "pca";
        let mut motors: [Option<DCMotor>; 4] = [None, None, None, None];
        let mut pca_motor_channels = Vec::new();

        for wheel in WHEEL_ORDER {
            let name = wheel.name();
            debug!(motor = name, "Registering motor");
            let motor = DCMotor::new(config, Arc::clone(&hardware_context), name)?;
            if is_pca {
                if let Some(mc) = config.motors().iter().find(|m| m.name == name) {
                    pca_motor_channels.push(mc.rpwm as usize);
                    pca_motor_channels.push(mc.lpwm as usize);
                }
            }
            motors[wheel as usize] = Some(motor);
        }
        let names: Vec<&str> = WHEEL_ORDER.iter().map(|w| w.name()).collect();
        info!("BaseDriver registered motors: {}", names.join(", "));
        if is_pca {
            hardware_context.pca().set_frequency(f64::from(config.busses().dc_pwm_frequency));
        }
        Ok(Self {
            motors,
            current_speeds: [0.0; 4],
            pca_motor_channels,
            hardware_context: Some(hardware_context),
            tab_buf: String::with_capacity(8),
        })
    }

    #[cfg(test)]
    #[must_use]
    pub fn new_bare_for_test() -> Self {
        Self {
            motors: [None, None, None, None],
            current_speeds: [0.0; 4],
            pca_motor_channels: Vec::new(),
            hardware_context: None,
            tab_buf: String::with_capacity(8),
        }
    }

    pub fn straight(&mut self, target_speed: f64) {
        for wheel in WHEEL_ORDER {
            let s = self.step_wheel(wheel, target_speed);
            self.current_speeds[wheel as usize] = s;
        }
        self.drive();
    }

    /// Positive `target_speed` → clockwise rotation.
    pub fn rotate(&mut self, target_speed: f64) {
        self.apply_wheel_speeds(target_speed, -target_speed, target_speed, -target_speed);
    }

    /// Positive `target_speed` → strafe right.
    pub fn strafe(&mut self, target_speed: f64) {
        self.apply_wheel_speeds(target_speed, -target_speed, -target_speed, target_speed);
    }

    pub fn set_speeds(&mut self, fl: f64, fr: f64, bl: f64, br: f64) {
        self.apply_wheel_speeds(fl, fr, bl, br);
    }

    fn apply_wheel_speeds(&mut self, fl: f64, fr: f64, bl: f64, br: f64) {
        let targets = [fl, fr, bl, br];
        for wheel in WHEEL_ORDER {
            let s = self.step_wheel(wheel, targets[wheel as usize]);
            self.current_speeds[wheel as usize] = s;
        }
        self.drive();
    }

    pub fn stop_all(&mut self) {
        for wheel in WHEEL_ORDER {
            let idx = wheel as usize;
            let Some(ref mut motor) = self.motors[idx] else { continue };
            if motor.is_running() {
                motor.stop();
                self.current_speeds[idx] = 0.0;
            }
        }
    }

    /// Returns the current speed for the named wheel, or `None` for unknown names.
    #[must_use]
    pub fn current_speed(&self, name: &str) -> Option<f64> {
        Wheel::from_name(name).map(|w| self.current_speeds[w as usize])
    }

    #[inline]
    fn step_wheel(&self, wheel: Wheel, target: f64) -> f64 {
        Self::clamp_speed(self.update_speed(wheel, target), target)
    }

    fn update_speed(&self, wheel: Wheel, target_speed: f64) -> f64 {
        let current = self.current_speeds[wheel as usize];
        let delta = target_speed - current;
        if delta.abs() < SPEED_STEP && target_speed.abs() < SPEED_STEP { return 0.0; }
        let sign = if delta > 0.0 { 1.0 } else { -1.0 };
        let mut speed = current + sign * SPEED_STEP;
        if speed.abs() < MIN_SPEED_THRESHOLD {
            if target_speed.abs() < MIN_SPEED_THRESHOLD { return 0.0; }
            speed = sign * MIN_SPEED_THRESHOLD;
        }
        speed
    }

    #[must_use]
    pub fn clamp_speed(new_speed: f64, target: f64) -> f64 {
        if target > 0.0 { new_speed.min(target) }
        else if target < 0.0 { new_speed.max(target) }
        else { new_speed }
    }

    fn drive(&mut self) {
        for wheel in WHEEL_ORDER {
            let idx = wheel as usize;
            let value = self.current_speeds[idx];
            self.tab_buf.clear();
            let _ = write!(&mut self.tab_buf, "{value:.2}");
            crate::logs::tab(wheel.name(), &self.tab_buf);
            let Some(ref mut motor) = self.motors[idx] else { continue };
            if motor.is_running() { motor.set_speed(value); } else { motor.start(value); }
        }
    }
}

impl Drop for BaseDriver {
    fn drop(&mut self) {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let Some(hw) = &self.hardware_context else { return };
            if self.pca_motor_channels.is_empty() { return; }
            match hw.pca.lock() {
                Ok(mut pca) => {
                    for &ch in &self.pca_motor_channels { pca.channel_mut(ch).set_duty_cycle(0); }
                }
                Err(_) => warn!("BaseDriver drop: pca mutex poisoned — cannot zero motor channels"),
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
    fn steps() -> usize { (100.0_f64 / SPEED_STEP).ceil() as usize }

    #[test]
    fn test_rotate_sets_opposite_left_right_speeds() {
        let mut driver = BaseDriver::new_bare_for_test();
        for _ in 0..steps() { driver.rotate(100.0); }
        assert_eq!(driver.current_speeds[Wheel::Fl as usize],  100.0);
        assert_eq!(driver.current_speeds[Wheel::Fr as usize], -100.0);
        assert_eq!(driver.current_speeds[Wheel::Bl as usize],  100.0);
        assert_eq!(driver.current_speeds[Wheel::Br as usize], -100.0);
    }

    #[test]
    fn test_strafe_sets_diagonal_speed_pattern() {
        let mut driver = BaseDriver::new_bare_for_test();
        for _ in 0..steps() { driver.strafe(100.0); }
        assert_eq!(driver.current_speeds[Wheel::Fl as usize],  100.0);
        assert_eq!(driver.current_speeds[Wheel::Fr as usize], -100.0);
        assert_eq!(driver.current_speeds[Wheel::Bl as usize], -100.0);
        assert_eq!(driver.current_speeds[Wheel::Br as usize],  100.0);
    }

    #[test]
    fn test_set_speeds_applies_per_motor_targets() {
        let mut driver = BaseDriver::new_bare_for_test();
        for _ in 0..steps() { driver.set_speeds(100.0, 100.0, -100.0, -100.0); }
        assert_eq!(driver.current_speeds[Wheel::Fl as usize],  100.0);
        assert_eq!(driver.current_speeds[Wheel::Fr as usize],  100.0);
        assert_eq!(driver.current_speeds[Wheel::Bl as usize], -100.0);
        assert_eq!(driver.current_speeds[Wheel::Br as usize], -100.0);
    }

    #[test]
    fn test_clamp_speed_boundary_cases() {
        for &(new_speed, target, expected) in &[(105.0, 100.0, 100.0), (-105.0, -100.0, -100.0), (5.0, 0.0, 5.0)] {
            assert_eq!(BaseDriver::clamp_speed(new_speed, target), expected,
                "clamp_speed({new_speed}, {target})");
        }
    }

    #[test]
    fn test_straight_ramps_to_full_speed() {
        let mut driver = BaseDriver::new_bare_for_test();
        for _ in 0..steps() { driver.straight(100.0); }
        for wheel in WHEEL_ORDER { assert_eq!(driver.current_speeds[wheel as usize], 100.0); }
    }

    #[test]
    fn test_straight_ramps_to_zero_from_full_speed() {
        let mut driver = BaseDriver::new_bare_for_test();
        for _ in 0..steps() { driver.straight(100.0); }
        for _ in 0..steps() { driver.straight(0.0); }
        for wheel in WHEEL_ORDER { assert_eq!(driver.current_speeds[wheel as usize], 0.0); }
    }

    #[test]
    fn test_stiction_jump_from_zero_to_target_above_threshold() {
        let driver = BaseDriver::new_bare_for_test();
        assert_eq!(driver.update_speed(Wheel::Fl, 25.0), MIN_SPEED_THRESHOLD);
        let mut d = BaseDriver::new_bare_for_test();
        d.straight(25.0); assert_eq!(d.current_speeds[Wheel::Fl as usize], 20.0);
        d.straight(25.0); assert_eq!(d.current_speeds[Wheel::Fl as usize], 23.0);
        d.straight(25.0); assert_eq!(d.current_speeds[Wheel::Fl as usize], 25.0);
    }

    #[test]
    fn test_stiction_snap_to_zero_for_target_below_threshold() {
        let driver = BaseDriver::new_bare_for_test();
        assert_eq!(driver.update_speed(Wheel::Fl, 10.0), 0.0);
    }
}
