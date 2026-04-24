/// IMU sensor backed by a BNO055 9-DOF module.
///
/// Mirrors `IMU` from Python's `robot/hardware/sensors/imu.py`.
///
/// On construction the BNO055 is placed into `IMUPLUS_MODE`.  `read()` returns
/// the current Euler angles (yaw, pitch, roll) as a JSON array `[f64; 3]`.
///
/// # Test note
/// The Python test `test_imu_initialization_and_read` monkeypatches
/// `imu_module.send_gyro` which no longer exists on the reference branch
/// (verified by orchestrator — the test errors on the optimisations branch).
/// That monkeypatch has therefore been dropped entirely; the Rust test only
/// checks the core assertion: `read()` returns a 3-element JSON array of
/// floats (matching the `FakeBno055` Euler stub of `[0.0, 0.0, 0.0]`).
use std::sync::Arc;

use serde_json::{json, Value};
use tracing::debug;

use crate::hardware::HardwareContext;
use crate::hardware::IMUPLUS_MODE;

use super::base_sensor::Sensor;

/// IMU sensor — reads Euler angles from a BNO055 via the shared hardware context.
pub struct IMU {
    ctx: Arc<HardwareContext>,
    name: String,
    /// Operating mode set during construction (always `IMUPLUS_MODE`).
    pub mode: u8,
}

impl IMU {
    /// Construct the IMU sensor and set the BNO055 into `IMUPLUS_MODE`.
    pub fn new(ctx: Arc<HardwareContext>, name: impl Into<String>) -> Self {
        let name = name.into();
        {
            let mut imu = ctx.imu();
            imu.set_mode(IMUPLUS_MODE);
        }
        debug!("Initialized sensor '{}'", name);
        Self {
            ctx,
            name,
            mode: IMUPLUS_MODE,
        }
    }

    /// Return the BNO055 calibration status as a 4-element array
    /// `[sys, gyro, accel, mag]`.
    ///
    /// # Panics
    /// Panics if the imu mutex is poisoned.
    #[must_use]
    pub fn calibration_status(&self) -> [i32; 4] {
        self.ctx.imu().calibration_status()
    }
}

impl Sensor for IMU {
    fn name(&self) -> &str {
        &self.name
    }

    /// Read Euler angles (yaw, pitch, roll) and return them as a JSON array.
    fn read(&self) -> Value {
        let [yaw, pitch, roll] = self.ctx.imu().euler();
        json!([yaw, pitch, roll])
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_imu_initialization_and_read() {
        // NOTE: The Python version of this test monkeypatched `imu_module.send_gyro`
        // which no longer exists on the reference branch (verified by orchestrator).
        // We port only the core assertions: mode is set and read() returns a 3-tuple.
        let ctx = Arc::new(HardwareContext::new());
        let sensor = IMU::new(ctx, "imu_sensor");

        assert_eq!(sensor.mode, IMUPLUS_MODE);

        let reading = sensor.read();
        let arr = reading.as_array().expect("read() must return a JSON array");
        assert_eq!(arr.len(), 3, "read() must return exactly 3 values (yaw/pitch/roll)");
        // FakeBno055 returns [0.0, 0.0, 0.0]
        for v in arr {
            assert_eq!(v.as_f64(), Some(0.0));
        }

        let cal = sensor.calibration_status();
        assert_eq!(cal, [3, 3, 3, 3]);
    }
}
