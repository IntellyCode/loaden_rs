mod ads;
mod analog_in;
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

#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
mod ads_rpi;

pub mod camera;

pub use ads::*;
pub use analog_in::*;
pub use board::*;
pub use busio::*;
pub use camera::{Camera, ColorFrame, DepthFrame, DistortionModel, FakeCamera, Intrinsics, NumpyFrame};
#[cfg(feature = "simulate")]
pub use camera::{make_simulate_camera, BagCamera};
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

#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
pub use ads_rpi::RpiAds1115;
