use std::path::PathBuf;

use loaden_rs::config::Config;
use loaden_rs::logs::setup_logging;
use loaden_rs::runtime::AutonomousRobot;

fn main() {
    setup_logging(None, "DEBUG", Some("default"), None);
    let config_path = PathBuf::from("robot/config.json");
    let config = Config::new(&config_path).expect("failed to load config");
    let mut robot = AutonomousRobot::new(config);
    robot.run();
}
