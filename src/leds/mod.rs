//! Addressable LED strip control: hardware abstraction + effect rendering.

mod neopixel;
mod led_strip;

pub use neopixel::{Neopixel, FakeNeopixel};
#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
pub use neopixel::Ws281xNeopixel;
pub use led_strip::LedStrip;
