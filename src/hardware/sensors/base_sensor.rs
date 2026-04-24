/// Common interface for all sensors.
///
/// Mirrors `BaseSensor` from Python.  Each sensor implementation stores a
/// shared `Arc<HardwareContext>` and a name, and exposes `read()` which
/// returns the latest measurement as a `serde_json::Value`.
///
/// Using `serde_json::Value` for the return type (rather than a custom enum)
/// matches the `Data::get_data()` pattern already used throughout the codebase
/// and keeps the trait object-safe without type-parameter gymnastics.
use serde_json::Value;

pub trait Sensor: Send + Sync {
    /// Unique sensor identifier used in readings and logs.
    fn name(&self) -> &str;

    /// Fetch a fresh sensor value and return it as a JSON value.
    fn read(&self) -> Value;
}
