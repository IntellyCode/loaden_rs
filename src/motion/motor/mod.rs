//! Motor control implementations and shared interfaces.
//!
//! Mirrors `robot/motion/motor/__init__.py`.

mod motor_protocol;
mod base_motor;
mod dc_motor;
mod motor_error;
mod pwm_pin;

pub use motor_protocol::MotorProtocol;
pub use base_motor::{lifecycle_start, lifecycle_started, lifecycle_stop, lifecycle_stopped};
pub use dc_motor::DCMotor;
pub use motor_error::MotorError;
pub use pwm_pin::PwmPin;
