/// Lightweight channel descriptor for an ADS1115 input.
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
    #[must_use]
    pub fn voltage_from(raw: i32) -> f64 {
        f64::from(raw) * 0.000_125
    }
}
