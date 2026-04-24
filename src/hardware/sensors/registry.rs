use std::collections::HashSet;

/// The fixed set of supported sensor keys.
///
/// In Python, these were held in a `SENSOR_REGISTRY` dict mapping keys to
/// importlib-resolved factory paths.  In Rust, dynamic import resolution is not
/// available; the factory functions are wired explicitly by other modules.  We
/// therefore expose the set of valid keys only.
pub const SENSOR_KEYS: &[&str] = &["motor_current", "imu", "microprocessor"];

/// Return the set of supported sensor keys.
#[must_use]
pub fn sensor_keys() -> HashSet<&'static str> {
    SENSOR_KEYS.iter().copied().collect()
}
