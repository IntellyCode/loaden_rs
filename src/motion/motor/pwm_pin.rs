//! PWM abstraction over GPIO pins and PCA9685 channels.
//!
//! Mirrors `robot/motion/motor/pwm_pin.py`.
//!
//! # Design: `PcaDriver` holds `Arc<HardwareContext>` + channel index
//!
//! Python's `PcaDriver` stored `pca.channels[channel]` directly after
//! acquiring the bus once in the constructor.  In Rust, `HardwareContext`
//! wraps each bus in a `Mutex`, so we cannot hold onto a borrowed channel
//! across calls.  Instead `PcaDriver` stores an `Arc<HardwareContext>` and
//! the channel index, and re-acquires the lock on every method call.  This
//! matches the Python semantics exactly (the channel object is re-derived
//! on each call via the context's mutex).
//!
//! For the servo PCA bus the `bus` parameter selects `servo_pca` vs `pca`.
//!
//! # Design: `GpioDriver` wraps `Box<dyn Pwm>`
//!
//! `GpioDriver` owns the `Box<dyn Pwm>` returned by `HardwareContext::gpio`
//! → `Gpio::pwm(pin, frequency)`.  The GPIO Arc is not stored; only the PWM
//! object itself is kept.

use std::sync::Arc;

use tracing::debug;

use crate::hardware::HardwareContext;

// ---------------------------------------------------------------------------
// Drivers
// ---------------------------------------------------------------------------

enum Driver {
    Gpio(GpioDriver),
    Pca(PcaDriver),
}

struct GpioDriver {
    pwm: Box<dyn crate::hardware::Pwm>,
}

impl GpioDriver {
    fn start(&self, speed: f64) {
        self.pwm.start(speed);
    }

    fn change_duty_cycle(&self, speed: f64) {
        self.pwm.change_duty_cycle(speed);
    }

    fn stop(&self) {
        self.pwm.stop();
    }
}

struct PcaDriver {
    ctx: Arc<HardwareContext>,
    channel: usize,
    servo: bool, // true → use servo_pca bus, false → use pca bus
}

impl PcaDriver {
    /// Convert a duty-cycle percentage (0–100) to the 16-bit PCA9685 value.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // pct is clamped to [0,100] by callers; result is in [0, 65535], fits in u16
    fn pct_to_u16(pct: f64) -> u16 {
        (pct * 65535.0 / 100.0) as u16
    }

    #[allow(clippy::unused_self)] // symmetric API with GpioDriver::start
    fn start(&self, _speed: f64) {
        debug!("Running start on a PCA9685 channel with no start method");
    }

    fn change_duty_cycle(&self, speed: f64) {
        let value = Self::pct_to_u16(speed);
        if self.servo {
            self.ctx.servo_pca().channel_mut(self.channel).set_duty_cycle(value);
        } else {
            self.ctx.pca().channel_mut(self.channel).set_duty_cycle(value);
        }
    }

    #[allow(clippy::unused_self)] // symmetric API with GpioDriver::stop
    fn stop(&self) {
        debug!("Running stop on a PCA9685 channel with no stop method");
    }
}

// ---------------------------------------------------------------------------
// PwmPin
// ---------------------------------------------------------------------------

/// Unified PWM abstraction for GPIO and PCA9685 sources.
pub struct PwmPin {
    driver: Driver,
}

impl PwmPin {
    /// Construct a `PwmPin` for the given `source` (`"gpio"` or `"pca"`).
    ///
    /// `bus` selects which PCA9685 to use: `"pca"` for the main bus,
    /// `"servo_pca"` for the servo bus.
    ///
    /// # Errors
    /// Returns [`MotorError::Configuration`] if `source` is not `"gpio"` or `"pca"`.
    ///
    /// # Panics
    /// Panics if the gpio mutex is poisoned (only when `source == "gpio"`).
    pub fn new(
        hw: Arc<HardwareContext>,
        source: &str,
        pin: u32,
        frequency: u32,
        bus: &str,
    ) -> Result<Self, crate::motion::motor::MotorError> {
        debug!(source, pin, frequency, bus, "PwmPin ready");
        let driver = match source {
            "gpio" => {
                let pwm = hw.gpio.lock().expect("gpio mutex poisoned")
                    .pwm(pin, f64::from(frequency));
                Driver::Gpio(GpioDriver { pwm })
            }
            "pca" => {
                let servo = bus == "servo_pca";
                Driver::Pca(PcaDriver {
                    ctx: hw,
                    channel: pin as usize,
                    servo,
                })
            }
            other => {
                return Err(crate::motion::motor::MotorError::Configuration(format!(
                    "{other} is not a valid source"
                )));
            }
        };
        Ok(Self { driver })
    }

    pub fn start(&self, speed: f64) {
        match &self.driver {
            Driver::Gpio(d) => d.start(speed),
            Driver::Pca(d) => d.start(speed),
        }
    }

    pub fn change_duty_cycle(&self, speed: f64) {
        match &self.driver {
            Driver::Gpio(d) => d.change_duty_cycle(speed),
            Driver::Pca(d) => d.change_duty_cycle(speed),
        }
    }

    pub fn stop(&self) {
        match &self.driver {
            Driver::Gpio(d) => d.stop(),
            Driver::Pca(d) => d.stop(),
        }
    }
}
