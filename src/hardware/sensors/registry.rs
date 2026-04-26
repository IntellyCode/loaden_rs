use std::collections::HashSet;

/// The fixed set of supported sensor keys.
pub const SENSOR_KEYS: &[&str] = &["motor_current", "microprocessor"];

/// Return the set of supported sensor keys.
#[must_use]
pub fn sensor_keys() -> HashSet<&'static str> {
    SENSOR_KEYS.iter().copied().collect()
}
