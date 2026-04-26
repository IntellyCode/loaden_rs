//! Polls sensor groups and publishes `SensorReadings` to context.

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
    /// Shared context handle.
    pub context: Arc<Context<SensorReadings>>,
}

impl SensorOperation {
    /// Construct from config; enabled sensors are those where `config.sensors()[key] == true`.
    pub fn new(config: &Config, ctx: Arc<HardwareContext>) -> Self {
        info!("SensorOperation: initializing sensor groups");
        let sensor_groups = config.sensors()
            .iter()
            .filter(|(_, &enabled)| enabled)
            .filter_map(|(key, _)| {
                match build_sensor_group(key, config, Arc::clone(&ctx)) {
                    Ok(sensors) => {
                        info!(key = %key, count = sensors.len(), "Built sensor group");
                        Some((key.clone(), sensors))
                    }
                    Err(e) => {
                        warn!(key = %key, error = %e, "Failed to build sensor group; skipping");
                        None
                    }
                }
            })
            .collect();

        info!("SensorOperation initialized");
        Self { sensor_groups, context: Arc::new(Context::new()) }
    }

    /// Construct with an explicit pre-built sensor map (for testing).
    #[must_use]
    pub fn with_sensor_groups(sensor_groups: HashMap<String, Vec<Box<dyn Sensor>>>) -> Self {
        Self { sensor_groups, context: Arc::new(Context::new()) }
    }

    /// Return a clone of the context handle.
    #[must_use]
    pub fn context_handle(&self) -> Arc<Context<SensorReadings>> {
        Arc::clone(&self.context)
    }

    fn poll(&self) -> SensorReadings {
        let mut readings = SensorReadings::new();
        for (group_name, sensors) in &self.sensor_groups {
            let group_values: HashMap<String, Value> = sensors.iter()
                .map(|sensor| {
                    debug!(group = %group_name, sensor = %sensor.name(), "Sensor read");
                    (sensor.name().to_string(), sensor.read())
                })
                .collect();
            readings.set_group(group_name, group_values);
        }
        readings
    }
}

impl Operation for SensorOperation {
    fn run_loop(&mut self) -> bool {
        let readings = self.poll();
        self.context.write(readings);
        true
    }

    fn name(&self) -> &'static str {
        "SensorOperation"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};
    use std::collections::HashMap;
    use crate::utils::data::Data;

    struct FakeSensor {
        sensor_name: String,
        read_count: std::sync::atomic::AtomicU32,
    }

    impl FakeSensor {
        fn new(name: &str) -> Self {
            Self { sensor_name: name.to_string(), read_count: std::sync::atomic::AtomicU32::new(0) }
        }
    }

    impl Sensor for FakeSensor {
        fn name(&self) -> &str { &self.sensor_name }
        fn read(&self) -> Value {
            self.read_count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            json!(42.0)
        }
    }

    fn make_op_with_fake() -> SensorOperation {
        let mut groups: HashMap<String, Vec<Box<dyn Sensor>>> = HashMap::new();
        groups.insert("fake_sensor".to_string(), vec![Box::new(FakeSensor::new("fl_motor"))]);
        SensorOperation::with_sensor_groups(groups)
    }

    #[test]
    fn test_sensor_operation_reads_and_stores() {
        let mut op = make_op_with_fake();
        op.run_loop();

        let readings = op.context.read().expect("context should be written");
        assert_eq!(readings.get_data()["fake_sensor"]["fl_motor"], json!(42.0));
    }

    #[test]
    fn test_sensor_operation_polls_every_iteration() {
        use std::sync::Arc as StdArc;
        use std::sync::atomic::{AtomicU32, Ordering};

        struct CountingSensor { name: String, count: StdArc<AtomicU32> }
        impl Sensor for CountingSensor {
            fn name(&self) -> &str { &self.name }
            fn read(&self) -> Value {
                self.count.fetch_add(1, Ordering::Relaxed);
                json!(0.0)
            }
        }

        let counter = StdArc::new(AtomicU32::new(0));
        let mut groups: HashMap<String, Vec<Box<dyn Sensor>>> = HashMap::new();
        groups.insert("g".to_string(), vec![Box::new(CountingSensor { name: "s".to_string(), count: StdArc::clone(&counter) })]);

        let mut op = SensorOperation::with_sensor_groups(groups);
        op.run_loop();
        op.run_loop();
        op.run_loop();

        assert_eq!(counter.load(Ordering::Relaxed), 3);
    }
}
