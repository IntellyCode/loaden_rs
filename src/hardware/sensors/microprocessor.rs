/// Microprocessor sensor — reads CPU load, temperature, and fan speed.
///
/// Mirrors `Microprocessor` from Python's `robot/hardware/sensors/microprocessor.py`.
///
/// Python uses `psutil`; this port uses the `sysinfo` crate.  `read()` returns
/// `{"cpu": f64, "temp": f64, "fan": f64}` as a `serde_json::Value`.
///
/// Fan speed is not universally accessible via `sysinfo` on macOS, so it
/// defaults to `0.0` on platforms without support — matching Python's fallback
/// (`psutil.sensors_fans()` returns `{}` on macOS).
use std::sync::Arc;

use serde_json::{json, Value};
use sysinfo::{Components, System};
use tracing::debug;

use crate::hardware::HardwareContext;

use super::base_sensor::Sensor;

/// Microprocessor sensor — CPU %, temperature (°C), and fan RPM.
pub struct Microprocessor {
    #[allow(dead_code)]
    ctx: Arc<HardwareContext>,
    name: String,
}

impl Microprocessor {
    /// Construct the sensor.  The hardware context is stored but not currently
    /// used by `read()` (all data comes from `sysinfo`).
    pub fn new(ctx: Arc<HardwareContext>, name: impl Into<String>) -> Self {
        let name = name.into();
        debug!("Initialized sensor '{}'", name);
        Self { ctx, name }
    }
}

impl Sensor for Microprocessor {
    fn name(&self) -> &str {
        &self.name
    }

    /// Sample the host system and return `{"cpu": f64, "temp": f64, "fan": f64}`.
    fn read(&self) -> Value {
        // CPU percent — refresh once before reading.
        let mut sys = System::new();
        sys.refresh_cpu_usage();
        let cpu_load = f64::from(sys.global_cpu_info().cpu_usage());

        // Temperature — first sensor component that exposes a temperature, or 0.0.
        let components = Components::new_with_refreshed_list();
        let temp = components
            .iter()
            .next()
            .map(|c| f64::from(c.temperature()))
            .unwrap_or(0.0);

        // Fan speed — sysinfo does not expose fan RPM in its public API;
        // default to 0.0 matching Python's fallback on macOS.
        let fan: f64 = 0.0;

        json!({"cpu": cpu_load, "temp": temp, "fan": fan})
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_microprocessor_read_returns_expected_keys() {
        let ctx = Arc::new(HardwareContext::new());
        let sensor = Microprocessor::new(ctx, "Microprocessor");

        let reading = sensor.read();
        let obj = reading.as_object().expect("read() must return a JSON object");
        assert!(obj.contains_key("cpu"), "must have 'cpu' key");
        assert!(obj.contains_key("temp"), "must have 'temp' key");
        assert!(obj.contains_key("fan"), "must have 'fan' key");

        // All values must be numeric.
        assert!(obj["cpu"].is_number(), "'cpu' must be a number");
        assert!(obj["temp"].is_number(), "'temp' must be a number");
        assert!(obj["fan"].is_number(), "'fan' must be a number");
    }
}
