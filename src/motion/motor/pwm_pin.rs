//! PWM abstraction over GPIO pins and PCA9685 channels.

use std::sync::Arc;

use tracing::debug;

use crate::hardware::HardwareContext;

enum Driver {
    Gpio(GpioDriver),
    Pca(PcaDriver),
}

struct GpioDriver {
    pwm: Box<dyn crate::hardware::Pwm>,
}

impl GpioDriver {
    fn start(&self, speed: f64) { self.pwm.start(speed); }
    fn change_duty_cycle(&self, speed: f64) { self.pwm.change_duty_cycle(speed); }
    fn stop(&self) { self.pwm.stop(); }
}

struct PcaDriver {
    ctx: Arc<HardwareContext>,
    channel: usize,
}

impl PcaDriver {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn pct_to_u16(pct: f64) -> u16 {
        (pct * 65535.0 / 100.0) as u16
    }

    #[allow(clippy::unused_self)]
    fn start(&self, _speed: f64) {
        debug!("Running start on a PCA9685 channel with no start method");
    }

    fn change_duty_cycle(&self, speed: f64) {
        let value = Self::pct_to_u16(speed);
        self.ctx.pca().channel_mut(self.channel).set_duty_cycle(value);
    }

    #[allow(clippy::unused_self)]
    fn stop(&self) {
        debug!("Running stop on a PCA9685 channel with no stop method");
    }
}

/// Unified PWM abstraction for GPIO and PCA9685 sources.
pub struct PwmPin {
    driver: Driver,
}

impl PwmPin {
    /// Construct a `PwmPin` for the given `source` (`"gpio"` or `"pca"`).
    ///
    /// # Errors
    /// Returns [`MotorError::Configuration`] if `source` is not `"gpio"` or `"pca"`.
    pub fn new(
        hw: Arc<HardwareContext>,
        source: &str,
        pin: u32,
        frequency: u32,
    ) -> Result<Self, crate::motion::motor::MotorError> {
        debug!(source, pin, frequency, "PwmPin ready");
        let driver = match source {
            "gpio" => {
                let pwm = hw.gpio.lock().expect("gpio mutex poisoned")
                    .pwm(pin, f64::from(frequency));
                Driver::Gpio(GpioDriver { pwm })
            }
            "pca" => Driver::Pca(PcaDriver { ctx: hw, channel: pin as usize }),
            other => return Err(crate::motion::motor::MotorError::Configuration(format!(
                "{other} is not a valid source"
            ))),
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
