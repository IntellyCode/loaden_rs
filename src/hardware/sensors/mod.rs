pub mod factory;

mod base_sensor;
mod hall_current_sensor;
mod imu;
mod microprocessor;
mod registry;
mod sensor_readings;

pub use base_sensor::Sensor;
pub use hall_current_sensor::HallCurrentSensor;
pub use imu::IMU;
pub use microprocessor::Microprocessor;
pub use registry::{sensor_keys, SENSOR_KEYS};
pub use sensor_readings::SensorReadings;
pub use factory::{build_imu, build_microprocessor, build_motor_current, build_sensor_group, SensorError};
