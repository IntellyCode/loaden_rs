/// Lightweight channel descriptor for an ADS1115 input.
///
/// Unlike the previous design, `AnalogIn` no longer owns an `Ads1115`.
/// The caller is responsible for acquiring the ADS bus (via `HardwareContext`)
/// and passing a raw integer value to the conversion helpers.
///
/// This matches how the Python `AnalogIn` is used inside `HardwareContext`:
/// the single shared ADS instance is locked by the context manager, and
/// each `AnalogIn` object merely wraps a channel index.
pub struct AnalogIn {
    /// ADS1115 channel index (0-based).
    pub channel: u8,
}

impl AnalogIn {
    #[must_use]
    pub fn new(channel: u8) -> Self {
        Self { channel }
    }

    /// Convert a raw ADS1115 integer reading to volts.
    ///
    /// Uses the same 0.000 125 V/LSB factor as the Python stub.
    #[must_use]
    pub fn voltage_from(raw: i32) -> f64 {
        f64::from(raw) * 0.000_125
    }
}
