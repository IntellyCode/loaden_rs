//! Config-driven PWM servo motor controller.
//!
//! DEPRECATED — currently unused in production but still tested and referenced
//! from the drivers module.  Ported faithfully from
//! `robot/motion/motor/pwm_servo_motor.py`.
//!
//! The lifecycle guard is duplicated inline (same as `DCMotor`) per the
//! orchestrator's preference.

use std::sync::Arc;

use tracing::debug;

use crate::config::Config;
use crate::hardware::HardwareContext;
use crate::motion::motor::base_motor::{lifecycle_start, lifecycle_started, lifecycle_stop, lifecycle_stopped};
use crate::motion::motor::{MotorError, MotorProtocol, PwmPin};

// ---------------------------------------------------------------------------
// PwmServoMotor
// ---------------------------------------------------------------------------

pub struct PwmServoMotor {
    name: String,
    hardware_context: Arc<HardwareContext>,
    running: bool,

    pwm_pin: u32,
    pwm_source: String,
    frequency: u32,
    min_angle: f64,
    max_angle: f64,
    min_pulse: f64,
    max_pulse: f64,

    pwm: Option<PwmPin>,
    setup_complete: bool,
}

impl PwmServoMotor {
    /// Construct a `PwmServoMotor` by resolving servo parameters from
    /// configuration.
    ///
    /// # Errors
    /// Returns [`MotorError::Configuration`] when the servo name is absent
    /// from `config.servos()` or required fields are missing.
    pub fn new(
        config: &Config,
        hardware_context: Arc<HardwareContext>,
        name: &str,
    ) -> Result<Self, MotorError> {
        let servo_cfg = config
            .servos()
            .iter()
            .find(|s| s.name == name)
            .ok_or_else(|| {
                MotorError::Configuration(format!("Servo '{name}' not found in configuration."))
            })?;

        let pwm_pin = servo_cfg.pwm_pin.ok_or_else(|| {
            MotorError::Configuration(format!("Servo '{name}' missing pwm_pin"))
        })?;

        let pwm_source = config
            .busses()
            .servo_pwm_source
            .clone()
            .ok_or_else(|| MotorError::Configuration("servo_pwm_source not set".to_string()))?;

        let frequency = config.busses().servo_pwm_frequency.ok_or_else(|| {
            MotorError::Configuration("servo_pwm_frequency not set".to_string())
        })?;

        let min_angle = servo_cfg.min_angle.ok_or_else(|| {
            MotorError::Configuration(format!("Servo '{name}' missing min_angle"))
        })?;
        let max_angle = servo_cfg.max_angle.ok_or_else(|| {
            MotorError::Configuration(format!("Servo '{name}' missing max_angle"))
        })?;
        let min_pulse = servo_cfg.min_pulse.ok_or_else(|| {
            MotorError::Configuration(format!("Servo '{name}' missing min_pulse"))
        })?;
        let max_pulse = servo_cfg.max_pulse.ok_or_else(|| {
            MotorError::Configuration(format!("Servo '{name}' missing max_pulse"))
        })?;

        debug!(
            servo = name,
            pin = pwm_pin,
            source = pwm_source,
            min_angle,
            max_angle,
            frequency,
            "Servo pins resolved"
        );

        Ok(Self {
            name: name.to_string(),
            hardware_context,
            running: false,
            pwm_pin,
            pwm_source,
            frequency,
            min_angle,
            max_angle,
            min_pulse,
            max_pulse,
            pwm: None,
            setup_complete: false,
        })
    }

    // -----------------------------------------------------------------------
    // Servo-specific public API
    // -----------------------------------------------------------------------

    /// Update the servo angle without going through the lifecycle guard.
    ///
    /// If the motor is not yet running, delegates to `start`.
    pub fn set_angle(&mut self, angle: f64) {
        if !self.running {
            debug!(servo = self.name, "Servo not running; delegating to start");
            self.start(angle);
            return;
        }
        let clamped = self.normalize_angle(angle);
        debug!(servo = self.name, angle = clamped, "Updating servo angle");
        if let Err(e) = self.apply_angle(clamped) {
            tracing::warn!(servo = self.name, error = %e, "apply_angle failed in set_angle");
        }
    }

    // -----------------------------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------------------------

    fn setup_pwm(&mut self) -> Result<(), MotorError> {
        if self.setup_complete {
            return Ok(());
        }
        let pin = PwmPin::new(
            Arc::clone(&self.hardware_context),
            &self.pwm_source,
            self.pwm_pin,
            self.frequency,
            "servo_pca",
        )?;
        pin.start(0.0);
        self.pwm = Some(pin);
        self.setup_complete = true;
        debug!(servo = self.name, "PWM setup complete");
        Ok(())
    }

    fn apply_angle(&self, angle: f64) -> Result<(), MotorError> {
        let pwm = self.pwm.as_ref().ok_or_else(|| {
            MotorError::Configuration("Servo PWM not set up.".to_string())
        })?;
        let duty = self.angle_to_duty(angle);
        pwm.change_duty_cycle(duty);
        debug!(servo = self.name, angle, duty, "Servo driving to angle");
        Ok(())
    }

    fn angle_to_duty(&self, angle: f64) -> f64 {
        let pulse_width = self.min_pulse
            + (angle - self.min_angle) * (self.max_pulse - self.min_pulse)
                / (self.max_angle - self.min_angle);
        let period_us = 1_000_000.0 / f64::from(self.frequency);
        (pulse_width / period_us) * 100.0
    }

    fn normalize_angle(&self, angle: f64) -> f64 {
        if angle < self.min_angle || angle > self.max_angle {
            tracing::warn!(servo = self.name, angle, "Received out-of-range angle");
        }
        angle.max(self.min_angle).min(self.max_angle)
    }

    fn activate(&mut self, angle: f64) -> Result<(), MotorError> {
        let clamped = self.normalize_angle(angle);
        self.setup_pwm()?;
        self.apply_angle(clamped)
    }

    fn deactivate(&mut self) {
        if let Some(pwm) = &self.pwm {
            debug!(servo = self.name, "Servo torque-off");
            pwm.stop();
        }
    }
}

impl MotorProtocol for PwmServoMotor {
    fn name(&self) -> &str {
        &self.name
    }

    fn is_running(&self) -> bool {
        self.running
    }

    fn start(&mut self, angle: f64) {
        debug!(servo = self.name, angle, "Starting servo request");
        if !lifecycle_start(&self.name, &mut self.running) {
            return;
        }
        match self.activate(angle) {
            Ok(()) => lifecycle_started(&self.name),
            Err(e) => {
                tracing::warn!(servo = self.name, error = %e, "Servo activation failed");
                self.running = false;
            }
        }
    }

    fn stop(&mut self) {
        debug!(servo = self.name, "Stopping servo request");
        if !lifecycle_stop(&self.name, &mut self.running) {
            return;
        }
        self.deactivate();
        lifecycle_stopped(&self.name);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{BusSchema, MotorSchema, RobotConfigSchema, ServoSchema};

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // test values are bounded constants; duty_pct ∈ [0,100]; result fits in u16
    fn duty_cycle_for_angle(
        angle: f64,
        frequency: u32,
        min_angle: f64,
        max_angle: f64,
        min_pulse: f64,
        max_pulse: f64,
    ) -> u16 {
        let pulse_width = min_pulse + (angle - min_angle) * (max_pulse - min_pulse) / (max_angle - min_angle);
        let period_us = 1_000_000.0 / f64::from(frequency);
        let duty_pct = (pulse_width / period_us) * 100.0;
        // Convert duty % → PCA9685 16-bit value (same formula as PcaDriver)
        (duty_pct * 65535.0 / 100.0) as u16
    }

    fn make_schema() -> RobotConfigSchema {
        RobotConfigSchema {
            motors: vec![MotorSchema {
                name: "drive_motor".to_string(),
                rpwm: 17,
                lpwm: 27,
                r_en: 22,
                l_en: 23,
                reversed: None,
            }],
            servos: vec![ServoSchema {
                name: "arm_servo".to_string(),
                servo_type: "pwm".to_string(),
                pwm_pin: Some(0),
                min_angle: Some(0.0),
                max_angle: Some(180.0),
                min_pulse: Some(500.0),
                max_pulse: Some(2500.0),
                id: None,
                min_tick: None,
                max_tick: None,
            }],
            busses: BusSchema {
                dc_pwm_frequency: 1000,
                dc_pwm_source: "pca".to_string(),
                servo_pwm_frequency: Some(50),
                servo_pwm_source: Some("pca".to_string()),
            },
            logging: crate::config::LoggingSchema {
                path: None,
                default_level: crate::config::LoggingLevel::Info,
                mode: "default".to_string(),
                module_levels: std::collections::HashMap::new(),
            },
            controller: vec![],
            sleep_time: 0.0,
            sensors: std::collections::HashMap::new(),
            vision: None,
            autonomous_planner: None,
            autonomous_parameters: None,
            motion_controller: None,
        }
    }

    fn make_config() -> Config {
        Config::from_schema(make_schema())
    }

    #[test]
    fn test_servo_start_sets_initial_angle() {
        let config = make_config();
        let hw = Arc::new(HardwareContext::new());

        let mut servo = PwmServoMotor::new(&config, Arc::clone(&hw), "arm_servo").unwrap();
        servo.start(90.0);

        assert!(servo.is_running());

        let expected = duty_cycle_for_angle(90.0, 50, 0.0, 180.0, 500.0, 2500.0);
        let actual = hw.servo_pca().channel_mut(0).duty_cycle();
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_set_angle_clamps_to_bounds() {
        let config = make_config();
        let hw = Arc::new(HardwareContext::new());

        let mut servo = PwmServoMotor::new(&config, Arc::clone(&hw), "arm_servo").unwrap();
        servo.start(0.0);
        servo.set_angle(200.0);

        assert!(servo.is_running());

        let expected = duty_cycle_for_angle(180.0, 50, 0.0, 180.0, 500.0, 2500.0);
        let actual = hw.servo_pca().channel_mut(0).duty_cycle();
        assert_eq!(actual, expected);
    }
}
