//! Manual teleoperation binary entry point.
//!
//! Run from the crate root: `cargo run --bin manual`
//! Config loaded from `robot/config.json` relative to the working directory.
//! Without a real gamepad, `ControllerOperation::run_loop` will block.

use std::path::PathBuf;

use loaden_rs::config::Config;
use loaden_rs::logs::{reconfigure_from_config, setup_logging};
use loaden_rs::runtime::ManualRobot;

fn main() {
    setup_logging(None, "DEBUG", Some("default"), None);
    let config = Config::new(&PathBuf::from("robot/config.json")).expect("failed to load config");
    reconfigure_from_config(&config);
    tracing::info!("Bootstrap complete; starting ManualRobot");
    let mut robot = ManualRobot::new(config);
    robot.run();
}
