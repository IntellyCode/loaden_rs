#[cfg(all(not(feature = "simulate"), not(target_os = "linux")))]
compile_error!("Real hardware mode (--no-default-features) is only supported on Linux. Use default features for simulation.");

pub mod config;
pub mod logs;
pub mod core;
pub mod guiding;
pub mod hardware;
pub mod input;
pub mod instructions;
pub mod leds;
pub mod motion;
pub mod parallel;
pub mod planning;
pub mod processing;
pub mod runtime;
pub mod utils;
pub mod vision;
