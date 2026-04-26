//! Autonomous driving binary entry point.
//!
//! Run from the crate root: `cargo run --bin autonomous`
//! Config loaded from `robot/config.json` relative to the working directory.

use std::path::PathBuf;

use loaden_rs::config::Config;
use loaden_rs::logs::reconfigure_from_config;
use loaden_rs::runtime::AutonomousRobot;

fn main() {
    let config = Config::new(&PathBuf::from("robot/config.json")).expect("failed to load config");
    reconfigure_from_config(&config);
    tracing::info!("Bootstrap complete; starting AutonomousRobot");
    let mut robot = AutonomousRobot::new(config);
    robot.run();
}
