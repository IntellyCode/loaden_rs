//! `SensorOperation` — concrete `OutputOperation` that polls sensor groups.
//!
//! Mirrors `robot/parallel/sensor_operation.py`.
//!
//! # Design
//!
//! - Holds `sensor_groups: HashMap<String, Vec<Box<dyn Sensor>>>` built at
//!   construction time from `config.sensors()` via `build_sensor_group`.
//! - `run_loop` iterates every sensor, collects readings into a `SensorReadings`
//!   struct, writes to context, and always returns `true` (runs indefinitely).
//! - Context is an `Arc<Context<SensorReadings>>` so callers can read snapshots.
//!
//! # Python mapping
//!
//! Python uses `get_factory(key)` + dynamic import.  In Rust `build_sensor_group`
//! in `src/hardware/sensors/factory/mod.rs` provides the equivalent static dispatch.

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::Value;
use tracing::{debug, info, warn};

use crate::config::Config;
use crate::hardware::Sensor;
use crate::hardware::build_sensor_group;
use crate::hardware::SensorReadings;
use crate::hardware::HardwareContext;
use crate::parallel::context::Context;
use crate::parallel::operation::Operation;

/// Polls sensor groups and publishes a `SensorReadings` snapshot to context.
pub struct SensorOperation {
    sensor_groups: HashMap<String, Vec<Box<dyn Sensor>>>,
    /// Shared context handle — callers read the latest readings from here.
    pub context: Arc<Context<SensorReadings>>,
}

impl SensorOperation {
    /// Construct a `SensorOperation` from config and hardware context.
    ///
    /// Enabled sensors are those where `config.sensors()[key] == true`.
    /// Unknown keys are logged and skipped rather than panicking.
    pub fn new(config: &Config, ctx: Arc<HardwareContext>) -> Self {
        info!("SensorOperation: initializing sensor groups");
        let mut sensor_groups: HashMap<String, Vec<Box<dyn Sensor>>> = HashMap::new();

        for (key, &enabled) in config.sensors() {
            if !enabled {
                debug!(key = %key, "Sensor disabled in config; skipping");
                continue;
            }
            match build_sensor_group(key, config, Arc::clone(&ctx)) {
                Ok(sensors) => {
                    info!(key = %key, count = sensors.len(), "Built sensor group");
                    sensor_groups.insert(key.clone(), sensors);
                }
                Err(e) => {
                    warn!(key = %key, error = %e, "Failed to build sensor group; skipping");
                }
            }
        }

        info!("SensorOperation initialized");
        Self {
            sensor_groups,
            context: Arc::new(Context::new()),
        }
    }

    /// Construct with an explicit pre-built sensor map (for testing).
    #[must_use]
    pub fn with_sensor_groups(sensor_groups: HashMap<String, Vec<Box<dyn Sensor>>>) -> Self {
        Self {
            sensor_groups,
            context: Arc::new(Context::new()),
        }
    }

    /// Return a clone of the context handle.
    #[must_use]
    pub fn context_handle(&self) -> Arc<Context<SensorReadings>> {
        Arc::clone(&self.context)
    }

    /// Run one poll iteration.
    ///
    /// Returns `(continue_running, readings)` — always `true` (runs forever).
    fn poll(&self) -> (bool, SensorReadings) {
        let mut new_readings = SensorReadings::new();
        for (group_name, sensors) in &self.sensor_groups {
            let mut group_values: HashMap<String, Value> = HashMap::new();
            for sensor in sensors {
                let value = sensor.read();
                debug!(group = %group_name, sensor = %sensor.name(), "Sensor read");
                group_values.insert(sensor.name().to_string(), value);
            }
            new_readings.set_group(group_name, group_values);
        }
        (true, new_readings)
    }
}

// ---------------------------------------------------------------------------
// Operation impl
// ---------------------------------------------------------------------------

impl Operation for SensorOperation {
    fn run_loop(&mut self) -> bool {
        let (cont, readings) = self.poll();
        self.context.write(readings);
        cont
    }

    fn name(&self) -> &'static str {
        "SensorOperation"
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};
    use std::collections::HashMap;
    use crate::utils::data::Data;

    // -----------------------------------------------------------------------
    // Fake sensor for testing
    // -----------------------------------------------------------------------

    struct FakeSensor {
        sensor_name: String,
        read_count: std::sync::atomic::AtomicU32,
    }

    impl FakeSensor {
        fn new(name: &str) -> Self {
            Self {
                sensor_name: name.to_string(),
                read_count: std::sync::atomic::AtomicU32::new(0),
            }
        }
    }

    impl Sensor for FakeSensor {
        fn name(&self) -> &str {
            &self.sensor_name
        }

        fn read(&self) -> Value {
            self.read_count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            json!(42.0)
        }
    }

    /// Mirrors `test_sensor_operation_reads_and_stores`:
    /// after one `run_loop()`, context holds a `SensorReadings` with the fake
    /// sensor's value under its group + sensor name.
    #[test]
    fn test_sensor_operation_reads_and_stores() {
        let mut groups: HashMap<String, Vec<Box<dyn Sensor>>> = HashMap::new();
        groups.insert(
            "fake_sensor".to_string(),
            vec![Box::new(FakeSensor::new("fl_motor"))],
        );

        let mut op = SensorOperation::with_sensor_groups(groups);

        // One run_loop call should write readings to context.
        op.run_loop();

        let readings = op.context.read().expect("context should be written");
        let data = readings.get_data();
        assert_eq!(
            data["fake_sensor"]["fl_motor"],
            json!(42.0),
            "expected 42.0 for fake_sensor.fl_motor"
        );
    }

    /// Sensor is polled on each `run_loop` call (`read_count` increments).
    #[test]
    fn test_sensor_operation_polls_every_iteration() {
        use std::sync::Arc as StdArc;
        use std::sync::atomic::{AtomicU32, Ordering};

        struct CountingSensor {
            name: String,
            count: StdArc<AtomicU32>,
        }

        impl Sensor for CountingSensor {
            fn name(&self) -> &str {
                &self.name
            }
            fn read(&self) -> Value {
                self.count.fetch_add(1, Ordering::Relaxed);
                json!(0.0)
            }
        }

        let counter = StdArc::new(AtomicU32::new(0));
        let sensor = CountingSensor {
            name: "s".to_string(),
            count: StdArc::clone(&counter),
        };

        let mut groups: HashMap<String, Vec<Box<dyn Sensor>>> = HashMap::new();
        groups.insert("g".to_string(), vec![Box::new(sensor)]);

        let mut op = SensorOperation::with_sensor_groups(groups);

        op.run_loop();
        op.run_loop();
        op.run_loop();

        assert_eq!(counter.load(Ordering::Relaxed), 3, "sensor should be polled 3 times");
    }
}
