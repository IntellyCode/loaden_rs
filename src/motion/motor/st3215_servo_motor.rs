//! Deprecated ST3215 UART servo motor controller.
//!
//! DEPRECATED — retained for legacy compatibility and test coverage.
//! Ported faithfully from `robot/motion/motor/st3215_servo_motor.py`.
//!
//! The lifecycle guard is duplicated inline per the orchestrator's preference.

use std::sync::Arc;

use tracing::debug;

use crate::config::Config;
use crate::hardware::HardwareContext;
use crate::motion::motor::base_motor::{lifecycle_start, lifecycle_started, lifecycle_stop, lifecycle_stopped};
use crate::motion::motor::{MotorError, MotorProtocol};

// ---------------------------------------------------------------------------
// St3215ServoMotor
// ---------------------------------------------------------------------------

pub struct St3215ServoMotor {
    name: String,
    hardware_context: Arc<HardwareContext>,
    running: bool,

    id: u8,
    pub min_angle: f64,
    pub max_angle: f64,
    min_tick: i32,
    max_tick: i32,
}

impl St3215ServoMotor {
    /// Construct a `St3215ServoMotor` by resolving servo parameters from
    /// configuration.
    ///
    /// # Errors
    /// Returns [`MotorError::Configuration`] when the servo name is absent,
    /// the type is not `"uart"`, or required fields are missing.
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

        if servo_cfg.servo_type != "uart" {
            return Err(MotorError::Configuration(format!(
                "Servo '{}' must be configured with type 'uart' for ST3215 control (found {:?}).",
                name, servo_cfg.servo_type
            )));
        }

        let id = servo_cfg.id.ok_or_else(|| {
            MotorError::Configuration(format!("Servo '{name}' missing id"))
        })?;
        let min_angle = servo_cfg.min_angle.ok_or_else(|| {
            MotorError::Configuration(format!("Servo '{name}' missing min_angle"))
        })?;
        let max_angle = servo_cfg.max_angle.ok_or_else(|| {
            MotorError::Configuration(format!("Servo '{name}' missing max_angle"))
        })?;
        let min_tick = servo_cfg.min_tick.ok_or_else(|| {
            MotorError::Configuration(format!("Servo '{name}' missing min_tick"))
        })?;
        let max_tick = servo_cfg.max_tick.ok_or_else(|| {
            MotorError::Configuration(format!("Servo '{name}' missing max_tick"))
        })?;

        Ok(Self {
            name: name.to_string(),
            hardware_context,
            running: false,
            id,
            min_angle,
            max_angle,
            min_tick,
            max_tick,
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
        self.apply_angle(clamped);
    }

    /// Read the current servo angle from the hardware.
    pub fn get_current_angle(&mut self) -> f64 {
        let tick = self.hardware_context.servos().read_position(self.id);
        self.pos_to_angle(tick)
    }

    // -----------------------------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------------------------

    fn normalize_angle(&self, angle: f64) -> f64 {
        if angle < self.min_angle || angle > self.max_angle {
            tracing::warn!(servo = self.name, angle, "Received out-of-range angle");
        }
        angle.max(self.min_angle).min(self.max_angle)
    }

    #[allow(clippy::cast_possible_truncation)] // clamped is in [min_tick, max_tick] after .round(); servo tick range fits in i32
    fn angle_to_pos(&self, angle: f64) -> i32 {
        let tick = (angle - self.min_angle) * f64::from(self.max_tick - self.min_tick)
            / (self.max_angle - self.min_angle)
            + f64::from(self.min_tick);
        let clamped = tick.max(f64::from(self.min_tick)).min(f64::from(self.max_tick));
        clamped.round() as i32
    }

    fn pos_to_angle(&self, tick: i32) -> f64 {
        let clamped = tick.max(self.min_tick).min(self.max_tick);
        f64::from(clamped - self.min_tick) * (self.max_angle - self.min_angle)
            / f64::from(self.max_tick - self.min_tick)
            + self.min_angle
    }

    fn apply_angle(&self, angle: f64) {
        let pos = self.angle_to_pos(angle);
        let ok = self.hardware_context.servos().move_to(self.id, pos);
        if !ok {
            tracing::error!(
                servo = self.name,
                pos,
                "Servo failed to move — possibly invalid ID"
            );
        }
        debug!(servo = self.name, angle, tick = pos, "Servo driving to angle");
    }

    fn activate(&self, angle: f64) {
        let clamped = self.normalize_angle(angle);
        self.apply_angle(clamped);
    }

    fn deactivate(&self) {
        self.hardware_context.servos().stop_servo(self.id);
    }
}

impl MotorProtocol for St3215ServoMotor {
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
        self.activate(angle);
        lifecycle_started(&self.name);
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

    #[allow(clippy::cast_possible_truncation)] // test values are bounded constants; servo tick range fits in i32
    fn tick_for_angle(
        angle: f64,
        min_angle: f64,
        max_angle: f64,
        min_tick: i32,
        max_tick: i32,
    ) -> i32 {
        let tick = (angle - min_angle) * f64::from(max_tick - min_tick)
            / (max_angle - min_angle)
            + f64::from(min_tick);
        tick.round() as i32
    }

    fn make_schema() -> RobotConfigSchema {
        RobotConfigSchema {
            motors: vec![MotorSchema {
                name: "dummy_motor".to_string(),
                rpwm: 0,
                lpwm: 1,
                r_en: 2,
                l_en: 3,
                reversed: None,
            }],
            servos: vec![ServoSchema {
                name: "arm_servo".to_string(),
                servo_type: "uart".to_string(),
                pwm_pin: None,
                min_angle: Some(0.0),
                max_angle: Some(360.0),
                min_pulse: None,
                max_pulse: None,
                id: Some(0),
                min_tick: Some(0),
                max_tick: Some(4095),
            }],
            busses: BusSchema {
                dc_pwm_frequency: 1000,
                dc_pwm_source: "pca".to_string(),
                servo_pwm_frequency: None,
                servo_pwm_source: None,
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

        let mut servo = St3215ServoMotor::new(&config, Arc::clone(&hw), "arm_servo").unwrap();
        servo.start(180.0);

        assert!(servo.is_running());

        let expected = tick_for_angle(180.0, 0.0, 360.0, 0, 4095);
        let actual = hw.servos().read_position(0);
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_set_angle_clamps_to_bounds() {
        let config = make_config();
        let hw = Arc::new(HardwareContext::new());

        let mut servo = St3215ServoMotor::new(&config, Arc::clone(&hw), "arm_servo").unwrap();
        servo.start(0.0);
        servo.set_angle(400.0);

        assert!(servo.is_running());

        // Python test: expected_max % 4095
        let expected_max = tick_for_angle(360.0, 0.0, 360.0, 0, 4095);
        let expected_mod = expected_max % 4095;
        let actual = hw.servos().read_position(0);
        assert_eq!(actual, expected_mod);
    }
}
