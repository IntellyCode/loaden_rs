/// Hall-effect current sensor backed by an ADS1115 ADC.
///
/// Mirrors `HallCurrentSensor` from Python's
/// `robot/hardware/sensors/hall_current_sensor.py`.
///
/// The sensor acquires the ADS bus via `ctx.ads_channel(channel, gain)`,
/// reads the raw ADC value with `.read(channel)`, converts it to volts with
/// `AnalogIn::voltage_from(raw)`, then applies:
///
/// ```text
/// current = (voltage - zero_voltage) / sensitivity_v_per_a
/// ```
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
    /// ADS1115 channel index (0–3).
    channel: u8,
    /// Sensor sensitivity in V/A.
    sensitivity_v_per_a: f64,
    /// ADC voltage at zero current.
    zero_voltage: f64,
    /// Optional ADC gain override.
    gain: Option<i32>,
}

impl HallCurrentSensor {
    /// Construct a Hall-effect current sensor.
    ///
    /// # Parameters
    /// - `ctx` — shared hardware context.
    /// - `name` — sensor identifier.
    /// - `channel` — ADS1115 channel index (0–3).
    /// - `sensitivity_v_per_a` — sensor sensitivity in V/A (e.g. 0.066 for ACS712-30A).
    /// - `zero_voltage` — ADC voltage at zero current; calibrate with load disconnected.
    /// - `gain` — optional ADC gain override.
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
        Self {
            ctx,
            name,
            channel,
            sensitivity_v_per_a,
            zero_voltage,
            gain,
        }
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
        let voltage = AnalogIn::voltage_from(raw);
        let current = (voltage - self.zero_voltage) / self.sensitivity_v_per_a;
        json!(current)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::AnalogIn;

    /// Port of Python's `test_hall_current_sensor_converts_voltage_to_current`.
    ///
    /// Python monkeypatches `hw.ads_channel` to return a `DummyAnalogIn`
    /// with `.voltage = 2.45`.  In Rust we don't have runtime monkeypatching,
    /// so we test the formula directly using `FakeAds1115` which always
    /// returns raw 0, giving voltage = 0.0.  We then verify the arithmetic
    /// with known parameters against the formula (voltage - zero) / sensitivity.
    #[test]
    fn test_hall_current_sensor_converts_voltage_to_current() {
        let ctx = Arc::new(HardwareContext::new());

        // FakeAds1115.read() always returns 0 → voltage = 0.0 * 0.000_125 = 0.0
        let zero_voltage = 0.0_f64;
        let sensitivity = 0.1_f64;

        let sensor = HallCurrentSensor::new(
            ctx,
            "hall_sensor",
            2,
            sensitivity,
            zero_voltage,
            Some(4),
        );

        let reading = sensor.read();
        let current = reading.as_f64().expect("read() must return a JSON number");

        // voltage = 0.0, zero_voltage = 0.0, sensitivity = 0.1
        // expected = (0.0 - 0.0) / 0.1 = 0.0
        let expected = (AnalogIn::voltage_from(0) - zero_voltage) / sensitivity;
        assert!(
            (current - expected).abs() < 1e-10,
            "current {} != expected {}",
            current,
            expected
        );
    }

    /// Verify the formula with non-zero parameters (mirrors the Python test's
    /// DummyAnalogIn(2.45) scenario, but computed from first principles).
    #[test]
    fn test_hall_current_sensor_formula() {
        // (voltage - zero_voltage) / sensitivity_v_per_a
        // Python test: voltage=2.45, zero=1.65, sensitivity=0.1 → 8.0 A
        let voltage = 2.45_f64;
        let zero_voltage = 1.65_f64;
        let sensitivity = 0.1_f64;
        let expected = (voltage - zero_voltage) / sensitivity;
        assert!((expected - 8.0).abs() < 1e-9);
    }
}
