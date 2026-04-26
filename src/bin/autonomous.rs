//! Autonomous driving binary entry point.
//!
//! Mirrors `entrypoints/autonomous.py`.
//!
//! # Config path
//!
//! The config is loaded from `robot/config.json` relative to the *current
//! working directory*.  Run this binary from the crate root:
//!
//! ```text
//! cargo run --bin autonomous
//! ```

use std::path::PathBuf;

use loaden_rs::config::Config;
use loaden_rs::logs::setup_logging;
use loaden_rs::runtime::AutonomousRobot;

fn main() {
    // Bootstrap logging at DEBUG level (mirrors Python's initial `setup_logging(level="DEBUG")`).
    setup_logging(None, "DEBUG", Some("default"), None);

    let config_path = PathBuf::from("robot/config.json");
    let config = Config::new(&config_path).expect("failed to load config");

    // Reconfigure logging from the loaded config block (mirrors Python's second
    // `setup_logging(path=..., level=..., ...)` call and matches `manual.rs` pattern).
    {
        let log = config.logging();
        let path = log.path.as_deref().map(std::path::Path::new);
        let level = format!("{:?}", log.default_level).to_uppercase();
        let module_levels: std::collections::HashMap<String, String> = log
            .module_levels
            .iter()
            .map(|(k, v)| (k.clone(), format!("{v:?}").to_uppercase()))
            .collect();
        setup_logging(path, &level, Some(&log.mode), Some(&module_levels));
    }

    tracing::info!("Bootstrap complete; starting AutonomousRobot");

    let mut robot = AutonomousRobot::new(config);
    robot.run();
}
