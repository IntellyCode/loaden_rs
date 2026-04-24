/// Sensor factory module.
///
/// Exposes the three factory functions (`build_imu`, `build_microprocessor`,
/// `build_motor_current`) and the shared `SensorError` type.
mod imu;
mod microprocessor;
mod motor_current;

pub use imu::build_imu;
pub use microprocessor::build_microprocessor;
pub use motor_current::build_motor_current;

use thiserror::Error;

/// Errors that can occur in sensor factory functions.
#[derive(Debug, Error)]
pub enum SensorError {
    /// More motors configured than current-sensor channels available.
    #[error(
        "motor count {count} exceeds available current-sensor channels (max {max})"
    )]
    TooManyMotors { count: usize, max: usize },
}
