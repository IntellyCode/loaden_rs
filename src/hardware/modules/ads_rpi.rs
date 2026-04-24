//! Real ADS1115 ADC driver backed by rppal I2C (Raspberry Pi only).
//!
//! Gated behind `#[cfg(feature = "hardware-rpi")]`.

use std::cell::RefCell;

use ads1x1x::{channel, Ads1x1x, FullScaleRange, TargetAddr};
use nb::block;
use rppal::i2c::I2c;

use super::ads::Ads1115;

/// Type alias for the concrete ads1x1x driver in one-shot mode over rppal I2C.
type Driver = Ads1x1x<I2c, ads1x1x::ic::Ads1115, ads1x1x::ic::Resolution16Bit, ads1x1x::mode::OneShot>;

/// Real ADS1115 implementation using rppal's I2C.
///
/// The underlying driver takes `&mut self` for most operations, but the
/// [`Ads1115`] trait exposes `read` as `&self`.  A [`RefCell`] provides the
/// required interior mutability.
pub struct RpiAds1115 {
    driver: RefCell<Driver>,
    gain: RefCell<i32>,
}

impl RpiAds1115 {
    /// Open the I2C bus and construct the driver in one-shot mode.
    ///
    /// `i2c_bus` selects the hardware bus (e.g. `1` for `/dev/i2c-1`).
    /// `address` is the 7-bit I2C address byte (e.g. `0x48` for ADDR→GND).
    pub fn new(i2c_bus: u8, address: u8) -> Result<Self, rppal::i2c::Error> {
        let i2c = I2c::with_bus(i2c_bus)?;
        let target = addr_to_target(address);
        let driver = Ads1x1x::new_ads1115(i2c, target);
        Ok(Self {
            driver: RefCell::new(driver),
            gain: RefCell::new(1),
        })
    }
}

/// Map the raw 7-bit I2C address byte to `ads1x1x::TargetAddr`.
fn addr_to_target(address: u8) -> TargetAddr {
    match address {
        0x48 => TargetAddr::Gnd,
        0x49 => TargetAddr::Vdd,
        0x4A => TargetAddr::Sda,
        0x4B => TargetAddr::Scl,
        _ => TargetAddr::Gnd,
    }
}

/// Map integer gain codes (matching the Python/adafruit convention) to
/// [`FullScaleRange`].
///
/// | gain code | FSR          | Python `gain` attribute |
/// |-----------|--------------|-------------------------|
/// | 2/3       | ±6.144 V     | `2/3`                   |
/// | 1         | ±4.096 V     | `1`                     |
/// | 2         | ±2.048 V     | `2` (default)           |
/// | 4         | ±1.024 V     | `4`                     |
/// | 8         | ±0.512 V     | `8`                     |
/// | 16        | ±0.256 V     | `16`                    |
///
/// The adafruit library uses gain 1 = ±4.096 V, gain 2 = ±2.048 V, etc.
fn gain_to_fsr(gain: i32) -> FullScaleRange {
    match gain {
        1 => FullScaleRange::Within4_096V,
        2 => FullScaleRange::Within2_048V,
        4 => FullScaleRange::Within1_024V,
        8 => FullScaleRange::Within0_512V,
        16 => FullScaleRange::Within0_256V,
        _ => FullScaleRange::Within6_144V, // gain 2/3 or unknown → widest range
    }
}

impl Ads1115 for RpiAds1115 {
    fn gain(&self) -> i32 {
        *self.gain.borrow()
    }

    fn set_gain(&mut self, gain: i32) {
        *self.gain.borrow_mut() = gain;
        let fsr = gain_to_fsr(gain);
        let _ = self.driver.borrow_mut().set_full_scale_range(fsr);
    }

    fn bits(&self) -> u8 {
        16
    }

    /// Read the raw 16-bit signed value from the given single-ended channel (0-3).
    ///
    /// Uses one-shot mode: triggers a conversion and blocks until the result is
    /// ready.  Returns 0 on any error.
    fn read(&self, channel: u8) -> i32 {
        let mut drv = self.driver.borrow_mut();
        let raw: nb::Result<i16, _> = match channel {
            0 => block!(drv.read(channel::SingleA0)).map_err(nb::Error::Other),
            1 => block!(drv.read(channel::SingleA1)).map_err(nb::Error::Other),
            2 => block!(drv.read(channel::SingleA2)).map_err(nb::Error::Other),
            3 => block!(drv.read(channel::SingleA3)).map_err(nb::Error::Other),
            _ => return 0,
        };
        raw.unwrap_or(0) as i32
    }
}

// SAFETY: `rppal::i2c::I2c` is `Send`.  We wrap with `RefCell` (not `Mutex`)
// so `RpiAds1115` is `Send` but not `Sync`.  The trait bound requires both;
// mark `Sync` explicitly — callers must not share a reference across threads
// without their own synchronisation (e.g. `Mutex<Box<dyn Ads1115>>`).
unsafe impl Sync for RpiAds1115 {}
