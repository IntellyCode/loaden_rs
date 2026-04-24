// ---------------------------------------------------------------------------
// Trait
// ---------------------------------------------------------------------------

/// ADS1115 16-bit ADC abstraction.
pub trait Ads1115: Send + Sync {
    fn gain(&self) -> i32;
    fn set_gain(&mut self, gain: i32);
    fn bits(&self) -> u8;
    /// Read the raw integer value from `channel` (0-based).
    fn read(&self, channel: u8) -> i32;
}

// ---------------------------------------------------------------------------
// Sim impl
// ---------------------------------------------------------------------------

/// No-op ADS1115 for simulation.  `read` always returns 0.
pub struct FakeAds1115 {
    gain: i32,
    bits: u8,
}

impl FakeAds1115 {
    #[must_use]
    pub fn new() -> Self {
        Self { gain: 1, bits: 16 }
    }
}

impl Default for FakeAds1115 {
    fn default() -> Self {
        Self::new()
    }
}

impl Ads1115 for FakeAds1115 {
    fn gain(&self) -> i32 {
        self.gain
    }

    fn set_gain(&mut self, gain: i32) {
        self.gain = gain;
    }

    fn bits(&self) -> u8 {
        self.bits
    }

    fn read(&self, _channel: u8) -> i32 {
        0
    }
}
