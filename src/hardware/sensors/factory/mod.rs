/// Sensor factory module.
///
/// Exposes the three factory functions (`build_imu`, `build_microprocessor`,
/// `build_motor_current`), the `build_sensor_group` dispatcher, and the shared
/// `SensorError` type.
mod imu;
mod microprocessor;
mod motor_current;

pub use imu::build_imu;
pub use microprocessor::build_microprocessor;
pub use motor_current::build_motor_current;

use std::sync::Arc;

use thiserror::Error;

use crate::config::Config;
use crate::hardware::HardwareContext;
use crate::hardware::sensors::base_sensor::Sensor;

/// Errors that can occur in sensor factory functions.
#[derive(Debug, Error)]
pub enum SensorError {
    /// More motors configured than current-sensor channels available.
    #[error(
        "motor count {count} exceeds available current-sensor channels (max {max})"
    )]
    TooManyMotors { count: usize, max: usize },

    /// An unknown sensor key was supplied.
    #[error("unknown sensor key '{0}'")]
    UnknownKey(String),
}

/// Build a group of sensors for the given key.
///
/// Mirrors Python's `SENSOR_REGISTRY` dispatch:
/// `factory = get_factory(key); factory(config.data, hardware_context)`.
///
/// In Rust we replace dynamic import resolution with a static `match`.
/// Returns a `Vec<Box<dyn Sensor>>` so all groups have the same erased type.
///
/// # Errors
/// Returns [`SensorError::UnknownKey`] if `key` is not a recognised sensor group, or
/// propagates errors from the underlying factory function.
pub fn build_sensor_group(
    key: &str,
    config: &Config,
    ctx: Arc<HardwareContext>,
) -> Result<Vec<Box<dyn Sensor>>, SensorError> {
    match key {
        "imu" => build_imu(config, ctx)
            .map(|v| v.into_iter().map(|s| Box::new(s) as Box<dyn Sensor>).collect()),
        "microprocessor" => build_microprocessor(config, ctx)
            .map(|v| v.into_iter().map(|s| Box::new(s) as Box<dyn Sensor>).collect()),
        "motor_current" => build_motor_current(config, ctx)
            .map(|v| v.into_iter().map(|s| Box::new(s) as Box<dyn Sensor>).collect()),
        other => Err(SensorError::UnknownKey(other.to_string())),
    }
}
