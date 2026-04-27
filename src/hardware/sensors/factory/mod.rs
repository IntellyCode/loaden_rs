/// Sensor factory module.
mod microprocessor;

pub use microprocessor::build_microprocessor;

use std::sync::Arc;

use thiserror::Error;

use crate::config::Config;
use crate::hardware::HardwareContext;
use crate::hardware::sensors::base_sensor::Sensor;

/// Errors that can occur in sensor factory functions.
#[derive(Debug, Error)]
pub enum SensorError {
    /// An unknown sensor key was supplied.
    #[error("unknown sensor key '{0}'")]
    UnknownKey(String),
}

/// Build a group of sensors for the given key.
///
/// # Errors
/// Returns [`SensorError::UnknownKey`] if `key` is not a recognised sensor group.
pub fn build_sensor_group(
    key: &str,
    config: &Config,
    ctx: Arc<HardwareContext>,
) -> Result<Vec<Box<dyn Sensor>>, SensorError> {
    match key {
        "microprocessor" => build_microprocessor(config, ctx)
            .map(|v| v.into_iter().map(|s| Box::new(s) as Box<dyn Sensor>).collect()),
        other => Err(SensorError::UnknownKey(other.to_string())),
    }
}
