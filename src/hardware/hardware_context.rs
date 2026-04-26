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
/// Each accessor acquires the matching mutex and returns the guard, mirroring Python's
/// `contextmanager`-based helpers. The `simulate` feature flag decides which concrete
/// buses are constructed.
pub struct HardwareContext {
    i2c: Mutex<Box<dyn I2c>>,
    /// Exposed as `pub(crate)` so `BaseDriver::drop` can lock it directly with poison handling.
    pub(crate) pca: Mutex<Box<dyn Pca9685>>,
    ads: Mutex<Box<dyn Ads1115>>,
    camera: Mutex<Box<dyn Camera>>,
    hailo: Mutex<Box<dyn VDevice>>,
    /// Wrapped in `Arc` so motor structs can clone a handle without borrowing the whole context.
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
    /// All initialisation failures are fatal — `.expect()` is used throughout.
    /// I2C addresses: PCA9685 → bus 1 / 0x40; ADS1115 → bus 1 / 0x48.
    #[must_use]
    pub fn new() -> Self {
        Self {
            i2c: Mutex::new(Box::new(FakeI2c)), // each real driver opens its own rppal::i2c handle
            pca: Mutex::new(Box::new(RpiPca9685::new(1, 0x40).expect("PCA9685 @ 0x40 on I2C bus 1"))),
            ads: Mutex::new(Box::new(RpiAds1115::new(1, 0x48).expect("ADS1115 @ 0x48 on I2C bus 1"))),
            camera: Mutex::new(Box::new(RealSenseCamera::new())),
            hailo: Mutex::new(Box::new(RpiVDevice::new())),
            gpio: Arc::new(Mutex::new(Box::new(RpiGpio::new()))),
        }
    }
}

impl HardwareContext {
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

    /// Acquire the Hailo bus and return the raw `hailo_vdevice` handle with the lock guard.
    ///
    /// Real-hardware only. The caller must keep the guard alive for any HailoRT call.
    ///
    /// # Panics
    /// Panics if the hailo mutex is poisoned.
    #[cfg(all(not(feature = "simulate"), target_os = "linux"))]
    pub fn hailo_raw(
        &self,
    ) -> (MutexGuard<'_, Box<dyn VDevice>>, hailort_sys::handles::hailo_vdevice) {
        let guard = self.hailo.lock().expect("hailo mutex poisoned");
        let raw = (**guard).as_raw_hailo();
        (guard, raw)
    }

    /// Acquire the ADS bus with an optional gain override applied before returning the guard.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_hardware_context_does_not_panic() {
        let _ctx = HardwareContext::new();
    }
}
