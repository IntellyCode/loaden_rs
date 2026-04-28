//! Backend-agnostic NeoPixel abstraction.
//!
//! Production: `Ws281xNeopixel` driving the rpi_ws281x C library (Linux only).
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

/// Real ws281x-backed pixel strip via vendored rpi_ws281x C library. Linux-only.
#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
mod ffi {
    use std::os::raw::{c_int, c_char};

    // Matches ws2811_channel_t in vendor/rpi_ws281x/ws2811.h exactly.
    #[repr(C)]
    pub struct ws2811_channel_t {
        pub gpionum: c_int,
        pub invert: c_int,
        pub count: c_int,
        pub strip_type: c_int,
        pub leds: *mut u32,
        pub brightness: u8,
        pub wshift: u8,
        pub rshift: u8,
        pub gshift: u8,
        pub bshift: u8,
        pub gamma: *mut u8,
    }

    pub const RPI_PWM_CHANNELS: usize = 2;

    // Matches ws2811_t in vendor/rpi_ws281x/ws2811.h exactly.
    // `device` and `rpi_hw` are opaque pointers populated by ws2811_init.
    #[repr(C)]
    pub struct ws2811_t {
        pub render_wait_time: u64,
        pub device: *mut std::ffi::c_void,
        pub rpi_hw: *const std::ffi::c_void,
        pub freq: u32,
        pub dmanum: c_int,
        pub channel: [ws2811_channel_t; RPI_PWM_CHANNELS],
    }

    pub const WS2811_TARGET_FREQ: u32 = 800_000;
    pub const WS2811_STRIP_GRB: c_int = 0x0008_1000;

    extern "C" {
        pub fn ws2811_init(ws: *mut ws2811_t) -> c_int;
        pub fn ws2811_render(ws: *mut ws2811_t) -> c_int;
        pub fn ws2811_fini(ws: *mut ws2811_t);
        pub fn ws2811_get_return_t_str(state: c_int) -> *const c_char;
    }
}

/// Real ws281x-backed pixel strip. Linux-only because the C library is.
#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
pub struct Ws281xNeopixel {
    ws: Box<ffi::ws2811_t>,
    count: usize,
}

// Safety: `Ws281xNeopixel` is owned exclusively by `LedOperation` on its own thread.
// The raw pointers inside `ws2811_t` are not shared across threads.
#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
unsafe impl Send for Ws281xNeopixel {}

#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
impl Ws281xNeopixel {
    /// Build a controller for one channel on the given GPIO pin.
    ///
    /// `brightness` is 0.0–1.0; mapped to ws281x's 0–255 range.
    ///
    /// # Errors
    /// Returns an error string if `ws2811_init` fails.
    pub fn new(pin: i32, count: usize, brightness: f64) -> Result<Self, String> {
        use std::mem::MaybeUninit;
        use ffi::*;

        // Safety: we zero the entire struct before handing it to the C library.
        let mut ws: Box<ws2811_t> = unsafe {
            let uninit = MaybeUninit::<ws2811_t>::zeroed();
            Box::new(uninit.assume_init())
        };

        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let brightness_u8 = (brightness.clamp(0.0, 1.0) * 255.0) as u8;
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let count_i32 = count as i32;

        ws.freq = WS2811_TARGET_FREQ;
        ws.dmanum = 10;
        ws.channel[0].gpionum = pin;
        ws.channel[0].count = count_i32;
        ws.channel[0].strip_type = WS2811_STRIP_GRB;
        ws.channel[0].brightness = brightness_u8;
        ws.channel[0].invert = 0;

        let ret = unsafe { ws2811_init(ws.as_mut() as *mut ws2811_t) };
        if ret != 0 {
            let msg = unsafe {
                let ptr = ws2811_get_return_t_str(ret);
                if ptr.is_null() { format!("ws2811_init error code {ret}") }
                else { std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned() }
            };
            return Err(msg);
        }
        Ok(Self { ws, count })
    }
}

#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
impl Neopixel for Ws281xNeopixel {
    fn count(&self) -> usize { self.count }

    fn set_pixel(&mut self, index: usize, color: [u8; 3]) {
        if index >= self.count { return; }
        let leds = self.ws.channel[0].leds;
        if leds.is_null() { return; }
        // The C library format is 0xWWRRGGBB; strip_type=GRB handles wire encoding.
        // We pass RGB and let the hardware shift handle it.
        let val = (color[0] as u32) << 16 | (color[1] as u32) << 8 | color[2] as u32;
        unsafe { leds.add(index).write(val); }
    }

    fn show(&mut self) {
        let ret = unsafe { ffi::ws2811_render(self.ws.as_mut() as *mut ffi::ws2811_t) };
        if ret != 0 {
            tracing::warn!(code = ret, "Ws281xNeopixel: render failed");
        }
    }
}

#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
impl Drop for Ws281xNeopixel {
    fn drop(&mut self) {
        unsafe { ffi::ws2811_fini(self.ws.as_mut() as *mut ffi::ws2811_t); }
    }
}
