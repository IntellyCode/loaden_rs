use std::sync::{Arc, Mutex, MutexGuard};

use tracing::warn;

use super::modules::{Ads1115, Camera, FakeI2c, Gpio, I2c, Pca9685, VDevice};
#[cfg(feature = "simulate")]
use super::modules::{FakeAds1115, FakeCamera, FakeGpio, FakePca9685, FakeVDevice};

#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
use super::modules::{RpiAds1115, RpiGpio, RpiPca9685, RpiVDevice};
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
    /// PCA9685 PWM driver.  Exposed as `pub(crate)` so that `BaseDriver::drop`
    /// can lock it directly with poison-error handling (the public `pca()`
    /// accessor panics on poison, which is unsuitable for use in a `Drop` impl).
    pub(crate) pca: Mutex<Box<dyn Pca9685>>,
    ads: Mutex<Box<dyn Ads1115>>,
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
            ads: Mutex::new(Box::new(FakeAds1115::new())),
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
    #[must_use]
    pub fn new() -> Self {
        Self {
            // In real mode each driver opens its own rppal::i2c handle; this
            // field is unused but kept for API consistency.
            i2c: Mutex::new(Box::new(FakeI2c)),
            pca: Mutex::new(Box::new(
                RpiPca9685::new(1, 0x40).expect("PCA9685 @ 0x40 on I2C bus 1"),
            )),
            ads: Mutex::new(Box::new(
                RpiAds1115::new(1, 0x48).expect("ADS1115 @ 0x48 on I2C bus 1"),
            )),
            camera: Mutex::new(Box::new(RealSenseCamera::new())),
            // One shared Hailo VDevice — `HailoInferenceModel` instances acquire
            // the mutex during construction to load their HEFs against this handle.
            hailo: Mutex::new(Box::new(RpiVDevice::new())),
            gpio: Arc::new(Mutex::new(Box::new(RpiGpio::new()))),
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

    /// # Panics
    /// Panics if the ads mutex is poisoned.
    pub fn ads(&self) -> MutexGuard<'_, Box<dyn Ads1115>> {
        self.ads.lock().expect("ads mutex poisoned")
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

    /// Acquire the Hailo bus and return the raw `hailo_vdevice` handle along
    /// with the lock guard.  Real-hardware only — used by `HailoInferenceModel`
    /// during HEF configuration.  The caller must keep the guard alive for the
    /// duration of any HailoRT call that uses the handle.
    ///
    /// # Panics
    /// Panics if the hailo mutex is poisoned, or if the contained `VDevice`
    /// is not an `RpiVDevice` (which would indicate a wiring bug — only
    /// `RpiVDevice` is constructed on real hardware).
    #[cfg(all(not(feature = "simulate"), target_os = "linux"))]
    pub fn hailo_raw(
        &self,
    ) -> (
        MutexGuard<'_, Box<dyn VDevice>>,
        hailort_sys::handles::hailo_vdevice,
    ) {
        let guard = self.hailo.lock().expect("hailo mutex poisoned");
        // SAFETY-equivalent: real-hw `HardwareContext::new()` only stores an
        // `RpiVDevice` in this slot.  Downcast via raw pointer cast on the
        // trait object's data pointer would be unsafe; instead use a typed
        // helper trait.  Simpler approach: expose `as_raw()` via a separate
        // accessor trait method.
        let raw = (**guard).as_raw_hailo();
        (guard, raw)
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
