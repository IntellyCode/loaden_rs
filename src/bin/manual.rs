//! Manual teleoperation binary entry point.
//!
//! Mirrors `entrypoints/manual.py`.
//!
//! # Config path
//!
//! The config is loaded from `robot/config.json` relative to the *current
//! working directory*.  Run this binary from the crate root:
//!
//! ```text
//! cargo run --bin manual
//! ```
//!
//! If you need a custom path, modify `config_path` below or pass it via an
//! environment variable in a future enhancement.
//!
//! # Gamepad / hardware
//!
//! Without a real gamepad connected, `ControllerOperation::run_loop` will
//! block waiting for events.  The binary will appear to hang — this is
//! expected.  Attach a gamepad (or inject `FakeGamepad` events) before running.

use std::path::PathBuf;

use loaden_rs::config::Config;
use loaden_rs::logs::setup_logging;
use loaden_rs::runtime::ManualRobot;

fn main() {
    // Bootstrap logging at DEBUG level (mirrors Python's initial `setup_logging(level="DEBUG")`).
    setup_logging(None, "DEBUG", Some("default"), None);

    let config_path = PathBuf::from("robot/config.json");
    let config = Config::new(&config_path).expect("failed to load config");

    // Reconfigure logging from the loaded config block (mirrors Python's second
    // `setup_logging(path=..., level=..., ...)` call).
    {
        let log = config.logging();
        let path = log.path.as_deref().map(std::path::Path::new);
        let level = format!("{:?}", log.default_level).to_uppercase();
        let module_levels: std::collections::HashMap<String, String> = log
            .module_levels
            .iter()
            .map(|(k, v)| (k.clone(), format!("{:?}", v).to_uppercase()))
            .collect();
        setup_logging(path, &level, Some(&log.mode), Some(&module_levels));
    }

    tracing::info!("Bootstrap complete; starting ManualRobot");

    let mut robot = ManualRobot::new(config);
    robot.run();
}
