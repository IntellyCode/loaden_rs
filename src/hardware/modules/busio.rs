/// I2C bus abstraction.
///
/// The real-hw impl (backed by `rppal` or similar) will be added later behind the
/// `hardware-pi` feature.  For now only the sim impl (`FakeI2c`) is provided.
pub trait I2c: Send + Sync {
    /// Write `buffer` to `address`.
    fn writeto(&self, address: u8, buffer: &[u8]);

    /// Read from `address` into `buffer`, zeroing every byte.
    fn readfrom_into(&self, address: u8, buffer: &mut [u8]);

    /// Combined write-then-read.  Default impl delegates to the two primitives.
    fn writeto_then_readfrom(
        &self,
        address: u8,
        buffer_out: &[u8],
        buffer_in: &mut [u8],
    ) {
        self.writeto(address, buffer_out);
        self.readfrom_into(address, buffer_in);
    }

    /// Return the list of device addresses that responded to the bus scan.
    fn scan(&self) -> Vec<u8>;
}

// ---------------------------------------------------------------------------
// Sim impl
// ---------------------------------------------------------------------------

/// A no-op I2C bus used in simulation.  `readfrom_into` always fills the
/// buffer with zeroes; `scan` always returns an empty list.
pub struct FakeI2c;

impl I2c for FakeI2c {
    fn writeto(&self, _address: u8, _buffer: &[u8]) {}

    fn readfrom_into(&self, _address: u8, buffer: &mut [u8]) {
        for byte in buffer.iter_mut() {
            *byte = 0;
        }
    }

    fn scan(&self) -> Vec<u8> {
        Vec::new()
    }
}
