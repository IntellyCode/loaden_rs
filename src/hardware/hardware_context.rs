use std::sync::{Arc, Mutex, MutexGuard};

use tracing::warn;

use super::modules::{Ads1115, Bno055, Camera, FakeI2c, FakePca9685, FakeSt3215, FakeVDevice, Gpio, I2c, Pca9685, St3215, VDevice};
#[cfg(feature = "simulate")]
use super::modules::{FakeAds1115, FakeBno055, FakeCamera, FakeGpio};

#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
use super::modules::{RpiAds1115, RpiBno055, RpiGpio, RpiPca9685};
#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
use crate::hardware::camera::RealSenseCamera;

/// Central hardware context — owns every shared bus behind a `Mutex`.
///
/// Mirrors `HardwareContext` from the Python reference.  Each accessor
/// acquires the matching mutex and returns the guard.  Downstream code
/// can therefore use the buses as it would Python's `contextmanager`-based
/// helpers: the lock is held for the duration of the guard's lifetime.
///
/// A single-struct design was chosen over a trait + impl pair because there
/// is only one context shape per binary — the `simulate` feature flag decides
/// which concrete buses are constructed, not a second impl type.
pub struct HardwareContext {
    i2c: Mutex<Box<dyn I2c>>,
    pca: Mutex<Box<dyn Pca9685>>,
    /// Secondary PCA9685 used for servo PWM (`servo_pca` bus in Python).
    servo_pca: Mutex<Box<dyn Pca9685>>,
    ads: Mutex<Box<dyn Ads1115>>,
    imu: Mutex<Box<dyn Bno055>>,
    servos: Mutex<Box<dyn St3215>>,
    camera: Mutex<Box<dyn Camera>>,
    hailo: Mutex<Box<dyn VDevice>>,
    /// GPIO controller — exposed so motor code can call setup/output/pwm.
    /// Wrapped in `Arc` so that motor structs can clone a handle without
    /// borrowing the whole context.
    pub gpio: Arc<Mutex<Box<dyn Gpio>>>,
}

#[cfg(feature = "simulate")]
impl HardwareContext {
    /// Construct a fully simulated context with all `Fake*` buses.
    #[must_use]
    pub fn new() -> Self {
        Self {
            i2c: Mutex::new(Box::new(FakeI2c)),
            pca: Mutex::new(Box::new(FakePca9685::new())),
            servo_pca: Mutex::new(Box::new(FakePca9685::new())),
            ads: Mutex::new(Box::new(FakeAds1115::new())),
            imu: Mutex::new(Box::new(FakeBno055::new())),
            servos: Mutex::new(Box::new(FakeSt3215::new())),
            camera: Mutex::new(Box::new(FakeCamera::new())),
            hailo: Mutex::new(Box::new(FakeVDevice)),
            gpio: Arc::new(Mutex::new(Box::new(FakeGpio::new()))),
        }
    }
}

#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
impl HardwareContext {
    /// Construct a real-hardware context targeting a Raspberry Pi.
    ///
    /// All initialisation failures are fatal — `.expect()` is used throughout
    /// because there is no graceful fallback on real hardware.
    ///
    /// I2C bus addresses:
    ///   - PCA9685  (PWM driver)   : bus 1, 0x40
    ///   - ADS1115  (ADC)          : bus 1, 0x48
    ///   - BNO055   (IMU)          : bus 1, 0x29
    #[must_use]
    pub fn new() -> Self {
        Self {
            // In real mode each driver opens its own rppal::i2c handle; this
            // field is unused but kept for API consistency.
            i2c: Mutex::new(Box::new(FakeI2c)),
            pca: Mutex::new(Box::new(
                RpiPca9685::new(1, 0x40).expect("PCA9685 @ 0x40 on I2C bus 1"),
            )),
            servo_pca: Mutex::new(Box::new(FakePca9685::new())), // ST3215 servos skipped; servo_pca path is unused
            ads: Mutex::new(Box::new(
                RpiAds1115::new(1, 0x48).expect("ADS1115 @ 0x48 on I2C bus 1"),
            )),
            imu: Mutex::new(Box::new(
                RpiBno055::new(1, 0x29).expect("BNO055 @ 0x29 on I2C bus 1"),
            )),
            servos: Mutex::new(Box::new(FakeSt3215::new())), // ST3215 explicitly skipped per user
            camera: Mutex::new(Box::new(RealSenseCamera::new())),
            hailo: Mutex::new(Box::new(FakeVDevice)), // Hailo inference is constructed separately in VisionOperation
            gpio: Arc::new(Mutex::new(Box::new(
                RpiGpio::new().expect("GPIO access — run as root or add user to gpio group"),
            ))),
        }
    }
}

impl HardwareContext {
    // -------------------------------------------------------------------------
    // Bus accessors — each returns a MutexGuard for the lifetime of the call.
    // -------------------------------------------------------------------------

    /// # Panics
    /// Panics if the i2c mutex is poisoned.
    pub fn i2c(&self) -> MutexGuard<'_, Box<dyn I2c>> {
        self.i2c.lock().expect("i2c mutex poisoned")
    }

    /// # Panics
    /// Panics if the pca mutex is poisoned.
    pub fn pca(&self) -> MutexGuard<'_, Box<dyn Pca9685>> {
        self.pca.lock().expect("pca mutex poisoned")
    }

    /// Acquire the servo PCA9685 bus (key `"servo_pca"` in Python).
    ///
    /// # Panics
    /// Panics if the `servo_pca` mutex is poisoned.
    pub fn servo_pca(&self) -> MutexGuard<'_, Box<dyn Pca9685>> {
        self.servo_pca.lock().expect("servo_pca mutex poisoned")
    }

    /// # Panics
    /// Panics if the ads mutex is poisoned.
    pub fn ads(&self) -> MutexGuard<'_, Box<dyn Ads1115>> {
        self.ads.lock().expect("ads mutex poisoned")
    }

    /// # Panics
    /// Panics if the imu mutex is poisoned.
    pub fn imu(&self) -> MutexGuard<'_, Box<dyn Bno055>> {
        self.imu.lock().expect("imu mutex poisoned")
    }

    /// # Panics
    /// Panics if the servos mutex is poisoned.
    pub fn servos(&self) -> MutexGuard<'_, Box<dyn St3215>> {
        self.servos.lock().expect("servos mutex poisoned")
    }

    /// # Panics
    /// Panics if the camera mutex is poisoned.
    pub fn camera(&self) -> MutexGuard<'_, Box<dyn Camera>> {
        self.camera.lock().expect("camera mutex poisoned")
    }

    /// # Panics
    /// Panics if the hailo mutex is poisoned.
    pub fn hailo(&self) -> MutexGuard<'_, Box<dyn VDevice>> {
        self.hailo.lock().expect("hailo mutex poisoned")
    }

    /// Acquire the ADS bus with an optional gain override applied before
    /// returning the guard.
    ///
    /// Mirrors Python's `ads_channel(channel, gain)`.  The caller reads a
    /// specific channel via `guard.read(ch)` and can convert the raw value
    /// with `AnalogIn::voltage_from(raw)`.
    ///
    /// # Panics
    /// Panics if the ads mutex is poisoned.
    pub fn ads_channel(&self, _ch: u8, gain: Option<i32>) -> MutexGuard<'_, Box<dyn Ads1115>> {
        let mut guard = self.ads.lock().expect("ads mutex poisoned");
        if let Some(g) = gain {
            guard.set_gain(g);
        }
        guard
    }
}

impl Default for HardwareContext {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for HardwareContext {
    fn drop(&mut self) {
        // Mirror Python's __del__: try to deinit PCA and close Camera.
        // Failures are non-fatal — just log a warning.
        if let Ok(mut pca) = self.pca.lock() {
            pca.deinit();
        } else {
            warn!("HardwareContext drop: pca mutex poisoned, skipping deinit");
        }

        if let Ok(mut cam) = self.camera.lock() {
            cam.close();
        } else {
            warn!("HardwareContext drop: camera mutex poisoned, skipping close");
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_hardware_context_does_not_panic() {
        let _ctx = HardwareContext::new();
    }
}
