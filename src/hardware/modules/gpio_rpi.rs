#![cfg(all(not(feature = "simulate"), target_os = "linux"))]

//! Real Raspberry Pi GPIO + PWM implementation backed by `rppal`.
//!
//! Enabled only when the `hardware-rpi` cargo feature is active.
//! `rppal` always uses BCM numbering, so `setmode` and `setwarnings` are no-ops.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use rppal::gpio::{Gpio as RppalGpio, OutputPin};

use super::gpio::{Gpio, Pwm};

// ---------------------------------------------------------------------------
// RpiPwm
// ---------------------------------------------------------------------------

/// A PWM channel backed by an rppal `OutputPin` using software PWM.
pub struct RpiPwm {
    pin: Arc<Mutex<OutputPin>>,
    frequency: f64,
}

impl Pwm for RpiPwm {
    /// Start PWM.  `duty_cycle` is in the Python 0–100 range; rppal takes 0.0–1.0.
    fn start(&self, duty_cycle: f64) {
        let mut pin = self.pin.lock().unwrap();
        pin.set_pwm_frequency(self.frequency, duty_cycle / 100.0)
            .unwrap_or_else(|e| tracing::warn!("RpiPwm::start failed: {e}"));
    }

    /// Update duty cycle while PWM is running.
    fn change_duty_cycle(&self, duty_cycle: f64) {
        let mut pin = self.pin.lock().unwrap();
        pin.set_pwm_frequency(self.frequency, duty_cycle / 100.0)
            .unwrap_or_else(|e| tracing::warn!("RpiPwm::change_duty_cycle failed: {e}"));
    }

    /// Stop PWM on this pin.
    fn stop(&self) {
        let mut pin = self.pin.lock().unwrap();
        pin.clear_pwm()
            .unwrap_or_else(|e| tracing::warn!("RpiPwm::stop failed: {e}"));
    }
}

// ---------------------------------------------------------------------------
// RpiGpio
// ---------------------------------------------------------------------------

struct RpiGpioInner {
    pins: HashMap<u32, OutputPin>,
}

/// Real GPIO controller for Raspberry Pi, backed by `rppal`.
///
/// `setmode` and `setwarnings` are no-ops because rppal always uses BCM
/// numbering and does not expose a warnings flag.
pub struct RpiGpio {
    inner: Mutex<RpiGpioInner>,
    gpio: RppalGpio,
}

impl RpiGpio {
    /// Create a new `RpiGpio` instance.
    ///
    /// # Errors / Panics
    /// Panics if `rppal` cannot open the GPIO peripheral (e.g. not running on
    /// a Raspberry Pi or insufficient permissions).
    #[must_use]
    pub fn new() -> Self {
        let gpio = RppalGpio::new().expect("Failed to open rppal GPIO");
        Self {
            inner: Mutex::new(RpiGpioInner {
                pins: HashMap::new(),
            }),
            gpio,
        }
    }
}

impl Default for RpiGpio {
    fn default() -> Self {
        Self::new()
    }
}

impl Gpio for RpiGpio {
    /// No-op: rppal always uses BCM numbering.
    fn setmode(&self, _mode: &str) {}

    /// No-op: rppal does not expose a warnings flag.
    fn setwarnings(&self, _value: bool) {}

    /// Configure `pin` as an output.  Only `"OUT"` mode is supported.
    fn setup(&self, pin: u32, mode: &str) {
        if mode != "OUT" {
            tracing::warn!("RpiGpio::setup: unsupported mode '{mode}' for pin {pin}, ignoring");
            return;
        }
        match self.gpio.get(pin as u8) {
            Ok(p) => {
                let output_pin = p.into_output();
                self.inner.lock().unwrap().pins.insert(pin, output_pin);
            }
            Err(e) => tracing::warn!("RpiGpio::setup: failed to acquire pin {pin}: {e}"),
        }
    }

    /// Drive `pin` high (`1`) or low (`0`).
    fn output(&self, pin: u32, value: u8) {
        let mut inner = self.inner.lock().unwrap();
        if let Some(p) = inner.pins.get_mut(&pin) {
            if value == 0 {
                p.set_low();
            } else {
                p.set_high();
            }
        } else {
            tracing::warn!("RpiGpio::output: pin {pin} not set up");
        }
    }

    /// Allocate an `OutputPin` in software-PWM mode and return it wrapped in
    /// [`RpiPwm`].
    fn pwm(&self, pin: u32, frequency: f64) -> Box<dyn Pwm> {
        let output_pin = match self.gpio.get(pin as u8) {
            Ok(p) => p.into_output(),
            Err(e) => {
                panic!("RpiGpio::pwm: failed to acquire pin {pin}: {e}");
            }
        };
        // Also register in the pins map so cleanup() can drop it.
        self.inner.lock().unwrap().pins.insert(pin, output_pin);

        // Re-borrow after insertion so we can wrap in Arc<Mutex<OutputPin>>.
        // We move the pin out of the map into an Arc so RpiPwm can own it.
        let output_pin = self
            .inner
            .lock()
            .unwrap()
            .pins
            .remove(&pin)
            .expect("just inserted");

        let shared = Arc::new(Mutex::new(output_pin));
        Box::new(RpiPwm {
            pin: shared,
            frequency,
        })
    }

    /// Release (drop) the `OutputPin`s for the given pins.  rppal automatically
    /// resets the pin state when the `OutputPin` is dropped.
    fn cleanup(&self, pins: &[u32]) {
        let mut inner = self.inner.lock().unwrap();
        for &pin in pins {
            inner.pins.remove(&pin);
        }
    }
}
