use super::ads::Ads1115;

/// Mirrors `adafruit_ads1x15.analog_in.AnalogIn`.
///
/// Holds a reference to any `Ads1115` implementation and a channel index.
/// `voltage()` converts the raw integer value using the same 0.000125 factor
/// the Python stub uses.
pub struct AnalogIn<A: Ads1115> {
    ads: A,
    channel: u8,
}

impl<A: Ads1115> AnalogIn<A> {
    pub fn new(ads: A, positive_pin: u8) -> Self {
        Self {
            ads,
            channel: positive_pin,
        }
    }

    pub fn value(&self) -> i32 {
        self.ads.read(self.channel)
    }

    pub fn voltage(&self) -> f64 {
        self.value() as f64 * 0.000_125
    }
}
