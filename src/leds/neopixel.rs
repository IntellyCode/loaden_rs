//! Backend-agnostic NeoPixel abstraction.
//!
//! Production: `Ws281xNeopixel` driving the RP1 PIO C library (Linux/Pi5 only).
//! Simulate / non-Linux: `FakeNeopixel` keeps a logical pixel buffer for tests.

/// Minimal interface used by `LedStrip`.
pub trait Neopixel: Send {
    fn count(&self) -> usize;
    fn set_pixel(&mut self, index: usize, color: [u8; 3]);
    fn show(&mut self);
}

/// In-memory pixel buffer; used for tests and simulate-mode.
pub struct FakeNeopixel {
    pixels: Vec<[u8; 3]>,
}

impl FakeNeopixel {
    #[must_use]
    pub fn new(count: usize) -> Self { Self { pixels: vec![[0, 0, 0]; count] } }

    #[must_use]
    pub fn pixels(&self) -> &[[u8; 3]] { &self.pixels }
}

impl Neopixel for FakeNeopixel {
    fn count(&self) -> usize { self.pixels.len() }
    fn set_pixel(&mut self, index: usize, color: [u8; 3]) {
        if let Some(slot) = self.pixels.get_mut(index) { *slot = color; }
    }
    fn show(&mut self) {}
}

/// Real RP1-PIO-backed pixel strip via vendored Adafruit Pi5 C library. Linux-only.
#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
mod ffi {
    use std::os::raw::{c_int, c_void};
    extern "C" {
        pub fn pi5_strip_init(gpio: c_int, count: usize, err_code: *mut c_int) -> *mut c_void;
        pub fn pi5_strip_set_pixel(s: *mut c_void, index: usize, rgb: u32);
        pub fn pi5_strip_render(s: *mut c_void) -> c_int;
        pub fn pi5_strip_fini(s: *mut c_void);
    }
}

/// Real RP1-PIO-backed pixel strip. Linux-only because the C library is.
#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
pub struct Ws281xNeopixel {
    handle: *mut std::ffi::c_void,
    count: usize,
    brightness: f64,
}

// Safety: `Ws281xNeopixel` is owned exclusively by `LedOperation` on its own thread.
// The raw pointer `handle` is not shared across threads.
#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
unsafe impl Send for Ws281xNeopixel {}

#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
impl Ws281xNeopixel {
    /// Build a controller for the given GPIO pin.
    ///
    /// `brightness` is 0.0–1.0; applied per-pixel in Rust before sending to the
    /// C shim (the RP1 PIO library has no built-in brightness field).
    ///
    /// # Errors
    /// Returns an error string if `pi5_strip_init` fails.
    pub fn new(pin: i32, count: usize, brightness: f64) -> Result<Self, String> {
        use std::os::raw::c_int;
        let mut err_code: c_int = 0;
        // Safety: pi5_strip_init is a C function that allocates and returns an
        // opaque pointer.  We check for NULL before using it.
        let handle = unsafe { ffi::pi5_strip_init(pin, count, &mut err_code) };
        if handle.is_null() {
            return Err(format!("pi5_strip_init failed (err={err_code})"));
        }
        Ok(Self { handle, count, brightness: brightness.clamp(0.0, 1.0) })
    }
}

#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
impl Neopixel for Ws281xNeopixel {
    fn count(&self) -> usize { self.count }

    fn set_pixel(&mut self, index: usize, color: [u8; 3]) {
        if index >= self.count { return; }
        // Apply brightness scaling in Rust before handing to the C shim.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let r = (color[0] as f64 * self.brightness) as u8;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let g = (color[1] as f64 * self.brightness) as u8;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let b = (color[2] as f64 * self.brightness) as u8;
        let rgb: u32 = (r as u32) << 16 | (g as u32) << 8 | b as u32;
        // Safety: handle is non-null (checked in new()) and index < count.
        unsafe { ffi::pi5_strip_set_pixel(self.handle, index, rgb); }
    }

    fn show(&mut self) {
        // Safety: handle is non-null (checked in new()).
        let ret = unsafe { ffi::pi5_strip_render(self.handle) };
        if ret != 0 {
            tracing::warn!(code = ret, "Ws281xNeopixel: render failed");
        }
    }
}

#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
impl Drop for Ws281xNeopixel {
    fn drop(&mut self) {
        // Safety: handle is non-null (checked in new()).
        unsafe { ffi::pi5_strip_fini(self.handle); }
    }
}
