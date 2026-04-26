//! Raspberry Pi PCA9685 implementation backed by `pwm-pca9685` + `rppal`.

#![cfg(all(not(feature = "simulate"), target_os = "linux"))]

use std::sync::{Arc, Mutex};

use pwm_pca9685::{Address, Channel, Error as PcaError, Pca9685 as Driver};
use rppal::i2c::I2c;

use super::pca::{Pca9685 as Pca9685Trait, PcaChannel};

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

type InnerDriver = Driver<I2c>;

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
        Self { driver, idx, cached_duty: 0 }
    }
}

impl PcaChannel for RpiPcaChannel {
    fn duty_cycle(&self) -> u16 {
        self.cached_duty
    }

    /// `value` is 0..=65535; PCA9685 uses 12-bit (0..=4095), so right-shift 4 bits.
    fn set_duty_cycle(&mut self, value: u16) {
        self.cached_duty = value;
        let off: u16 = value >> 4;
        let channel = match Channel::try_from(self.idx) {
            Ok(c) => c,
            Err(_) => {
                tracing::error!(idx = self.idx, "RpiPcaChannel: channel index out of range");
                return;
            }
        };
        if let Ok(mut guard) = self.driver.lock() {
            if let Err(e) = guard.set_channel_on_off(channel, 0, off) {
                tracing::error!(idx = self.idx, "set_channel_on_off failed: {e:?}");
            }
        } else {
            tracing::error!("RpiPcaChannel: mutex poisoned");
        }
    }
}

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
    pub fn new(i2c_bus: u8, address: u8) -> Result<Self, Error> {
        let i2c = I2c::with_bus(i2c_bus)?;
        let mut drv = Driver::new(i2c, Address::from(address))
            .map_err(|e| Error::Pca(format!("{e:?}")))?;

        let default_hz = 50.0_f64;
        drv.set_prescale(Self::hz_to_prescale(default_hz))
            .map_err(|e| Error::Pca(format!("{e:?}")))?;
        drv.enable().map_err(|e| Error::Pca(format!("{e:?}")))?;

        let driver = Arc::new(Mutex::new(drv));
        let channels = (0..16).map(|idx| RpiPcaChannel::new(Arc::clone(&driver), idx)).collect();

        Ok(Self { driver, channels, frequency: default_hz })
    }

    /// Convert a frequency in Hz to the PCA9685 prescale byte.
    ///
    /// Formula: `prescale = round(osc_clock / (4096 × freq)) − 1`; clamped to 3..=255.
    fn hz_to_prescale(hz: f64) -> u8 {
        const OSC_CLOCK: f64 = 25_000_000.0;
        ((OSC_CLOCK / (4096.0 * hz)).round() - 1.0).clamp(3.0, 255.0) as u8
    }
}

impl Pca9685Trait for RpiPca9685 {
    fn frequency(&self) -> f64 {
        self.frequency
    }

    fn set_frequency(&mut self, hz: f64) {
        self.frequency = hz;
        let prescale = Self::hz_to_prescale(hz);
        if let Ok(mut guard) = self.driver.lock() {
            if let Err(e) = guard.set_prescale(prescale) {
                tracing::error!("set_prescale({prescale}) failed: {e:?}");
            }
        } else {
            tracing::error!("RpiPca9685::set_frequency: mutex poisoned");
        }
    }

    fn deinit(&mut self) {
        if let Ok(mut guard) = self.driver.lock() {
            if let Err(e) = guard.disable() {
                tracing::error!("PCA9685 disable failed: {e:?}");
            }
        } else {
            tracing::error!("RpiPca9685::deinit: mutex poisoned");
        }
    }

    fn channel_mut(&mut self, idx: usize) -> &mut dyn PcaChannel {
        &mut self.channels[idx]
    }
}
