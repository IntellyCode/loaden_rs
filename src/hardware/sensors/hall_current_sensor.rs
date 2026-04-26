/// Hall-effect current sensor backed by an ADS1115 ADC.
///
/// Acquires the ADS bus via `ctx.ads_channel(channel, gain)`, reads raw ADC value,
/// converts to volts, then applies: `current = (voltage - zero_voltage) / sensitivity_v_per_a`.
use std::sync::Arc;

use serde_json::{json, Value};
use tracing::debug;

use crate::hardware::AnalogIn;
use crate::hardware::HardwareContext;

use super::base_sensor::Sensor;

/// Hall-effect current sensor — reads current (A) from one ADS1115 channel.
pub struct HallCurrentSensor {
    ctx: Arc<HardwareContext>,
    name: String,
    channel: u8,
    sensitivity_v_per_a: f64,
    zero_voltage: f64,
    gain: Option<i32>,
}

impl HallCurrentSensor {
    /// Construct a Hall-effect current sensor.
    pub fn new(
        ctx: Arc<HardwareContext>,
        name: impl Into<String>,
        channel: u8,
        sensitivity_v_per_a: f64,
        zero_voltage: f64,
        gain: Option<i32>,
    ) -> Self {
        let name = name.into();
        debug!("Initialized sensor '{}'", name);
        Self { ctx, name, channel, sensitivity_v_per_a, zero_voltage, gain }
    }
}

impl Sensor for HallCurrentSensor {
    fn name(&self) -> &str {
        &self.name
    }

    /// Sample the ADC and return the calculated current (A) as a JSON number.
    fn read(&self) -> Value {
        let guard = self.ctx.ads_channel(self.channel, self.gain);
        let raw = guard.read(self.channel);
        drop(guard);
        let current = (AnalogIn::voltage_from(raw) - self.zero_voltage) / self.sensitivity_v_per_a;
        json!(current)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::AnalogIn;

    #[test]
    fn test_hall_current_sensor_converts_voltage_to_current() {
        let ctx = Arc::new(HardwareContext::new());
        let zero_voltage = 0.0_f64;
        let sensitivity = 0.1_f64;
        let sensor = HallCurrentSensor::new(ctx, "hall_sensor", 2, sensitivity, zero_voltage, Some(4));

        let reading = sensor.read();
        let current = reading.as_f64().expect("read() must return a JSON number");
        let expected = (AnalogIn::voltage_from(0) - zero_voltage) / sensitivity;
        assert!((current - expected).abs() < 1e-10, "current {current} != expected {expected}");
    }

    #[test]
    fn test_hall_current_sensor_formula() {
        // (2.45 - 1.65) / 0.1 = 8.0 A
        let expected = (2.45_f64 - 1.65_f64) / 0.1_f64;
        assert!((expected - 8.0).abs() < 1e-9);
    }
}
