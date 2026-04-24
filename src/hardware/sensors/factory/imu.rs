/// Factory function for IMU sensors.
///
/// Mirrors `factory/imu.py` — always returns a single `IMU` named `"IMU"`.
use std::sync::Arc;

use crate::config::Config;
use crate::hardware::HardwareContext;
use crate::hardware::sensors::imu::IMU;

use super::SensorError;

/// Build the IMU sensor list from `config` and `ctx`.
///
/// Always returns a `Vec` containing a single `IMU` named `"IMU"`.
///
/// # Errors
/// This function currently never errors; it always returns `Ok`.
pub fn build_imu(
    _config: &Config,
    ctx: Arc<HardwareContext>,
) -> Result<Vec<IMU>, SensorError> {
    Ok(vec![IMU::new(ctx, "IMU")])
}
