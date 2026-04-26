/// Factory function for motor current (Hall-effect) sensors.
///
/// Mirrors `factory/motor_current.py`.  Iterates over `config.motors()[..4]`
/// and builds one `HallCurrentSensor` per motor (channels 0–3).
///
/// Returns `Err(SensorError::TooManyMotors)` when the config contains more
/// than 4 motors — mirroring Python's `ValueError`.
use std::sync::Arc;

use crate::config::Config;
use crate::hardware::HardwareContext;
use crate::hardware::sensors::hall_current_sensor::HallCurrentSensor;

use super::SensorError;

/// Maximum number of motor current channels available.
const MAX_MOTOR_CURRENT_CHANNELS: usize = 4;

/// Build motor current sensors from `config` and `ctx`.
///
/// Creates one `HallCurrentSensor` per motor (up to 4).  Each sensor uses
/// `sensitivity = 0.1`, `zero_voltage = 0.0`, and `gain = Some(2)`.
///
/// # Errors
/// Returns [`SensorError::TooManyMotors`] if `config.motors()` contains more than 4 entries.
pub fn build_motor_current(
    config: &Config,
    ctx: Arc<HardwareContext>,
) -> Result<Vec<HallCurrentSensor>, SensorError> {
    let motors = config.motors();
    if motors.len() > MAX_MOTOR_CURRENT_CHANNELS {
        return Err(SensorError::TooManyMotors {
            count: motors.len(),
            max: MAX_MOTOR_CURRENT_CHANNELS,
        });
    }

    let sensors = motors
        .iter()
        .enumerate()
        .map(|(channel, motor)| {
            #[allow(clippy::cast_possible_truncation)] // channel ≤ 3 (MAX_MOTOR_CURRENT_CHANNELS=4); always fits in u8
            HallCurrentSensor::new(
                Arc::clone(&ctx),
                motor.name.clone(),
                channel as u8,
                0.1,   // sensitivity_v_per_a
                0.0,   // zero_voltage
                Some(2), // gain
            )
        })
        .collect();

    Ok(sensors)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, MotorSchema, RobotConfigSchema};

    fn make_motor(name: &str) -> MotorSchema {
        MotorSchema {
            name: name.to_string(),
            rpwm: 1,
            lpwm: 2,
            r_en: 3,
            l_en: 4,
            reversed: None,
        }
    }

    fn make_config(motors: Vec<MotorSchema>) -> Config {
        use crate::config::{BusSchema, ControllerEntrySchema, LoggingSchema, LoggingLevel};
        let schema = RobotConfigSchema {
            motors,
            busses: BusSchema {
                dc_pwm_frequency: 1000,
                dc_pwm_source: "pca".to_string(),
                servo_pwm_frequency: None,
                servo_pwm_source: None,
            },
            logging: LoggingSchema {
                path: None,
                default_level: LoggingLevel::Info,
                mode: "default".to_string(),
                module_levels: std::collections::HashMap::new(),
            },
            controller: vec![ControllerEntrySchema {
                name: "throttle".to_string(),
                code: "ABS_X".to_string(),
                min: None,
                max: None,
                default: None,
                inverted: false,
            }],
            sleep_time: 0.0,
            recording: false,
            sensors: std::collections::HashMap::new(),
            vision: None,
            autonomous_planner: None,
            autonomous_parameters: None,
            motion_controller: None,
        };
        Config::from_schema(schema)
    }

    #[test]
    fn test_build_motor_current_creates_one_sensor_per_motor() {
        let motors = vec![
            make_motor("m0"),
            make_motor("m1"),
            make_motor("m2"),
            make_motor("m3"),
        ];
        let config = make_config(motors);
        let ctx = Arc::new(HardwareContext::new());
        let sensors = build_motor_current(&config, ctx).expect("should succeed");
        assert_eq!(sensors.len(), 4);
    }

    #[test]
    fn test_build_motor_current_rejects_too_many_motors() {
        let motors = (0..5).map(|i| make_motor(&format!("m{i}"))).collect();
        let config = make_config(motors);
        let ctx = Arc::new(HardwareContext::new());
        let result = build_motor_current(&config, ctx);
        assert!(matches!(result, Err(SensorError::TooManyMotors { .. })));
    }
}
