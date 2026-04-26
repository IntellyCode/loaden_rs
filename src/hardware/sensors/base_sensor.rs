/// Common interface for all sensors.
use serde_json::Value;

pub trait Sensor: Send + Sync {
    /// Unique sensor identifier used in readings and logs.
    fn name(&self) -> &str;

    /// Fetch a fresh sensor value and return it as a JSON value.
    fn read(&self) -> Value;
}
