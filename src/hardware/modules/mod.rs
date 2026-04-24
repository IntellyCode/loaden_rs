mod ads;
mod analog_in;
mod bno;
mod board;
mod busio;
mod gpio;
#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
mod gpio_rpi;
mod hailo;
mod inputs;
#[cfg(not(feature = "simulate"))]
mod inputs_gilrs;
mod pca;
#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
mod pca_rpi;
mod pyrealsense;
mod sim_flag;
mod st3215;

#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
mod ads_rpi;
#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
mod bno_rpi;

pub mod camera;

pub use ads::*;
pub use analog_in::*;
pub use bno::*;
pub use board::*;
pub use busio::*;
pub use camera::{Camera, ColorFrame, DepthFrame, DistortionModel, FakeCamera, Intrinsics, NumpyFrame};
pub use gpio::*;
#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
pub use gpio_rpi::{RpiGpio, RpiPwm};
pub use hailo::*;
pub use inputs::*;
#[cfg(not(feature = "simulate"))]
pub use inputs_gilrs::GilrsGamepad;
pub use pca::*;
#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
pub use pca_rpi::{RpiPca9685, RpiPcaChannel};
pub use pyrealsense::*;
pub use sim_flag::*;
pub use st3215::*;

#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
pub use ads_rpi::RpiAds1115;
#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
pub use bno_rpi::RpiBno055;
