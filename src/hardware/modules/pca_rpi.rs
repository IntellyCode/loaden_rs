//! Raspberry Pi PCA9685 implementation backed by `pwm-pca9685` + `rppal`.
//!
//! Gated behind the `hardware-rpi` cargo feature.

#![cfg(all(not(feature = "simulate"), target_os = "linux"))]

use std::convert::TryFrom;
use std::sync::{Arc, Mutex};

use pwm_pca9685::{Address, Channel, Error as PcaError, Pca9685 as Driver};
use rppal::i2c::I2c;

use super::pca::{Pca9685 as Pca9685Trait, PcaChannel};

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Errors that can occur while constructing or using `RpiPca9685`.
#[derive(Debug)]
pub enum Error {
    /// Underlying I2C / rppal error.
    I2c(rppal::i2c::Error),
    /// PCA9685 driver error.
    Pca(String),
    /// Channel index out of range (must be 0..=15).
    InvalidChannel(usize),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::I2c(e) => write!(f, "I2C error: {e}"),
            Error::Pca(s) => write!(f, "PCA9685 error: {s}"),
            Error::InvalidChannel(idx) => write!(f, "Invalid channel index: {idx} (max 15)"),
        }
    }
}

impl std::error::Error for Error {}

impl From<rppal::i2c::Error> for Error {
    fn from(e: rppal::i2c::Error) -> Self {
        Error::I2c(e)
    }
}

impl<E: std::fmt::Debug> From<PcaError<E>> for Error {
    fn from(e: PcaError<E>) -> Self {
        Error::Pca(format!("{e:?}"))
    }
}

// ---------------------------------------------------------------------------
// Internal driver alias
// ---------------------------------------------------------------------------

type InnerDriver = Driver<I2c>;

// ---------------------------------------------------------------------------
// RpiPcaChannel
// ---------------------------------------------------------------------------

/// A single PWM channel on the real PCA9685.
///
/// Holds an `Arc<Mutex<_>>` back to the shared driver so `set_duty_cycle` can
/// issue I2C writes without borrowing `RpiPca9685`.
pub struct RpiPcaChannel {
    driver: Arc<Mutex<InnerDriver>>,
    idx: usize,
    cached_duty: u16,
}

impl RpiPcaChannel {
    fn new(driver: Arc<Mutex<InnerDriver>>, idx: usize) -> Self {
        Self {
            driver,
            idx,
            cached_duty: 0,
        }
    }
}

impl PcaChannel for RpiPcaChannel {
    fn duty_cycle(&self) -> u16 {
        self.cached_duty
    }

    /// `value` is in the range 0..=65535 (matching Python's `duty_cycle`
    /// property).  The PCA9685 uses 12-bit resolution (0..=4095), so we
    /// right-shift 4 bits to convert.
    fn set_duty_cycle(&mut self, value: u16) {
        self.cached_duty = value;

        // Convert 0..65535  →  0..4095
        let off: u16 = value >> 4;
        let channel = match Channel::try_from(self.idx) {
            Ok(c) => c,
            Err(_) => {
                tracing::error!(
                    idx = self.idx,
                    "RpiPcaChannel: channel index out of range; skipping write"
                );
                return;
            }
        };

        let mut guard = match self.driver.lock() {
            Ok(g) => g,
            Err(e) => {
                tracing::error!("RpiPcaChannel: mutex poisoned: {e}");
                return;
            }
        };

        // on = 0, off = duty-cycle ticks
        if let Err(e) = guard.set_channel_on_off(channel, 0, off) {
            tracing::error!(idx = self.idx, "set_channel_on_off failed: {e:?}");
        }
    }
}

// ---------------------------------------------------------------------------
// RpiPca9685
// ---------------------------------------------------------------------------

/// Real PCA9685 driver for Raspberry Pi.
///
/// # Example
/// ```no_run
/// # #[cfg(all(not(feature = "simulate"), target_os = "linux"))]
/// # {
/// use loaden_rs::hardware::modules::RpiPca9685;
/// use loaden_rs::hardware::modules::Pca9685 as Pca9685Trait;
///
/// let mut pca = RpiPca9685::new(1, 0x40).unwrap();
/// pca.set_frequency(50.0);
/// pca.channel_mut(0).set_duty_cycle(32767); // ~50%
/// # }
/// ```
pub struct RpiPca9685 {
    driver: Arc<Mutex<InnerDriver>>,
    channels: Vec<RpiPcaChannel>,
    frequency: f64,
}

impl RpiPca9685 {
    /// Construct and enable a PCA9685 on I2C bus `i2c_bus` at 7-bit `address`.
    ///
    /// - `i2c_bus` — bus number (1 on most Pi models).
    /// - `address` — 7-bit I2C address (default 0x40).
    pub fn new(i2c_bus: u8, address: u8) -> Result<Self, Error> {
        // rppal's I2c::with_bus opens /dev/i2c-<bus>.
        let i2c = I2c::with_bus(i2c_bus)?;

        let mut drv = Driver::new(i2c, Address::from(address))
            .map_err(|e| Error::Pca(format!("{e:?}")))?;

        // Default frequency: 50 Hz → prescale = round(25_000_000 / (4096 * 50)) − 1 = 121
        let default_hz = 50.0_f64;
        let prescale = Self::hz_to_prescale(default_hz);
        drv.set_prescale(prescale)
            .map_err(|e| Error::Pca(format!("{e:?}")))?;

        drv.enable().map_err(|e| Error::Pca(format!("{e:?}")))?;

        let driver = Arc::new(Mutex::new(drv));

        let channels: Vec<RpiPcaChannel> = (0..16)
            .map(|idx| RpiPcaChannel::new(Arc::clone(&driver), idx))
            .collect();

        Ok(Self {
            driver,
            channels,
            frequency: default_hz,
        })
    }

    /// Convert a frequency in Hz to the PCA9685 prescale byte.
    ///
    /// Formula from the datasheet:
    /// `prescale = round(osc_clock / (4096 × freq)) − 1`
    ///
    /// Internal oscillator is 25 MHz.  Result is clamped to 3..=255.
    fn hz_to_prescale(hz: f64) -> u8 {
        const OSC_CLOCK: f64 = 25_000_000.0;
        const RESOLUTION: f64 = 4096.0;
        let raw = (OSC_CLOCK / (RESOLUTION * hz)).round() - 1.0;
        raw.clamp(3.0, 255.0) as u8
    }
}

impl Pca9685Trait for RpiPca9685 {
    fn frequency(&self) -> f64 {
        self.frequency
    }

    fn set_frequency(&mut self, hz: f64) {
        self.frequency = hz;
        let prescale = Self::hz_to_prescale(hz);
        let mut guard = match self.driver.lock() {
            Ok(g) => g,
            Err(e) => {
                tracing::error!("RpiPca9685::set_frequency: mutex poisoned: {e}");
                return;
            }
        };
        if let Err(e) = guard.set_prescale(prescale) {
            tracing::error!("set_prescale({prescale}) failed: {e:?}");
        }
    }

    fn deinit(&mut self) {
        let mut guard = match self.driver.lock() {
            Ok(g) => g,
            Err(e) => {
                tracing::error!("RpiPca9685::deinit: mutex poisoned: {e}");
                return;
            }
        };
        if let Err(e) = guard.disable() {
            tracing::error!("PCA9685 disable failed: {e:?}");
        }
    }

    fn channel_mut(&mut self, idx: usize) -> &mut dyn PcaChannel {
        &mut self.channels[idx]
    }
}
