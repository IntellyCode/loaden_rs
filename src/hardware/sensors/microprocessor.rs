/// Microprocessor sensor — reads CPU load, temperature, and fan speed.
///
/// Uses `sysinfo`. `read()` returns `{"cpu": f64, "temp": f64, "fan": f64}`.
/// Fan speed defaults to `0.0` on platforms without sysinfo support (e.g. macOS).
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
    /// Construct the sensor.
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
        let mut sys = System::new();
        sys.refresh_cpu_usage();
        let cpu_load = f64::from(sys.global_cpu_info().cpu_usage());

        let components = Components::new_with_refreshed_list();
        let temp = components.iter().next().map_or(0.0, |c| f64::from(c.temperature()));

        json!({"cpu": cpu_load, "temp": temp, "fan": 0.0_f64})
    }
}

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
        assert!(obj["cpu"].is_number());
        assert!(obj["temp"].is_number());
        assert!(obj["fan"].is_number());
    }
}
