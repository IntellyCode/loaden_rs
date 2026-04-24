use std::collections::HashMap;

use serde_json::Value;

use crate::utils::data::Data;

/// Holds the latest readings for each sensor group.
///
/// Each group is a named bucket (e.g. `"imu"`) containing a flat map of
/// field name → JSON value, mirroring Python's `SensorReadings`.
#[derive(Debug, Clone)]
pub struct SensorReadings {
    readings: HashMap<String, HashMap<String, Value>>,
}

impl SensorReadings {
    /// Create an empty `SensorReadings`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            readings: HashMap::new(),
        }
    }

    /// Create a `SensorReadings` pre-populated with `readings`.
    #[must_use]
    pub fn with_readings(readings: HashMap<String, HashMap<String, Value>>) -> Self {
        Self { readings }
    }

    /// Replace (or insert) the entire reading group named `group`.
    pub fn set_group(&mut self, group: &str, values: HashMap<String, Value>) {
        self.readings.insert(group.to_string(), values);
    }
}

impl Default for SensorReadings {
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for SensorReadings {
    fn eq(&self, other: &Self) -> bool {
        self.readings == other.readings
    }
}

impl Data for SensorReadings {
    /// Return the nested readings map as a `serde_json::Value`.
    fn get_data(&self) -> Value {
        // Convert HashMap<String, HashMap<String, Value>> → serde_json::Value::Object
        let outer: serde_json::Map<String, Value> = self
            .readings
            .iter()
            .map(|(group_key, inner_map)| {
                let inner_obj: serde_json::Map<String, Value> = inner_map
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                (group_key.clone(), Value::Object(inner_obj))
            })
            .collect();
        Value::Object(outer)
    }
}
