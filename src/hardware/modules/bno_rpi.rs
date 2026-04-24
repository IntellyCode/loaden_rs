//! Real BNO055 IMU driver backed by rppal I2C (Raspberry Pi only).
//!
//! Gated behind `#[cfg(feature = "hardware-rpi")]`.

use std::cell::RefCell;

use bno055::{BNO055OperationMode, Bno055};
use rppal::hal::Delay;
use rppal::i2c::I2c;

use super::bno::Bno055 as Bno055Trait;

/// Real BNO055 implementation using rppal's I2C.
///
/// All data-reading methods on the trait are `&self`, but the underlying
/// driver requires `&mut self`.  [`RefCell`] provides the necessary interior
/// mutability.
pub struct RpiBno055 {
    driver: RefCell<Bno055<I2c>>,
}

impl RpiBno055 {
    /// Open the I2C bus, construct the driver, and call `init()`.
    ///
    /// `i2c_bus` selects the hardware bus (e.g. `1` for `/dev/i2c-1`).
    /// `address` is the 7-bit I2C address byte.  The BNO055 supports two
    /// addresses: `0x29` (default, ADDR pin low) and `0x28` (alternate, ADDR
    /// pin high).
    pub fn new(i2c_bus: u8, address: u8) -> Result<Self, bno055::Error<rppal::i2c::Error>> {
        let i2c = I2c::with_bus(i2c_bus).map_err(bno055::Error::I2c)?;

        let mut driver = if address == 0x28 {
            Bno055::new(i2c).with_alternative_address()
        } else {
            Bno055::new(i2c)
        };

        let mut delay = Delay::new();
        driver.init(&mut delay)?;

        // Put the sensor into NDOF fusion mode (heading + calibration).
        driver
            .set_mode(BNO055OperationMode::NDOF, &mut delay)
            .ok();

        Ok(Self {
            driver: RefCell::new(driver),
        })
    }
}

impl Bno055Trait for RpiBno055 {
    fn euler(&self) -> [f64; 3] {
        self.driver
            .borrow_mut()
            .euler_angles()
            .map(|e| [e.a as f64, e.b as f64, e.c as f64])
            .unwrap_or([0.0, 0.0, 0.0])
    }

    fn calibration_status(&self) -> [i32; 4] {
        self.driver
            .borrow_mut()
            .get_calibration_status()
            .map(|s| [s.sys as i32, s.gyr as i32, s.acc as i32, s.mag as i32])
            .unwrap_or([0, 0, 0, 0])
    }

    fn temperature(&self) -> i32 {
        self.driver
            .borrow_mut()
            .temperature()
            .map(|t| t as i32)
            .unwrap_or(0)
    }

    fn linear_acceleration(&self) -> [f64; 3] {
        self.driver
            .borrow_mut()
            .linear_acceleration()
            .map(|v| [v.x as f64, v.y as f64, v.z as f64])
            .unwrap_or([0.0, 0.0, 0.0])
    }

    fn gravity(&self) -> [f64; 3] {
        self.driver
            .borrow_mut()
            .gravity()
            .map(|v| [v.x as f64, v.y as f64, v.z as f64])
            .unwrap_or([0.0, 0.0, 9.81])
    }

    fn quaternion(&self) -> [f64; 4] {
        self.driver
            .borrow_mut()
            .quaternion()
            .map(|q| [q.v.x as f64, q.v.y as f64, q.v.z as f64, q.s as f64])
            .unwrap_or([0.0, 0.0, 0.0, 0.0])
    }

    fn mode(&self) -> u8 {
        self.driver.borrow().mode.bits()
    }

    fn set_mode(&mut self, mode: u8) {
        let op_mode = BNO055OperationMode::from_bits(mode).unwrap_or(BNO055OperationMode::NDOF);
        let mut delay = Delay::new();
        let _ = self.driver.borrow_mut().set_mode(op_mode, &mut delay);
    }
}

// SAFETY: see explanation in ads_rpi.rs — `rppal::i2c::I2c` is `Send`;
// callers must serialise concurrent access if needed.
unsafe impl Sync for RpiBno055 {}
