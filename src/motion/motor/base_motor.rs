//! Lifecycle guard helpers shared across motor implementations.

use tracing::{info, warn};

#[inline]
pub fn lifecycle_start(name: &str, running: &mut bool) -> bool {
    if *running {
        warn!(motor = name, "Start requested while motor already running");
        return false;
    }
    info!(motor = name, "Starting motor");
    *running = true;
    true
}

#[inline]
pub fn lifecycle_started(name: &str) {
    info!(motor = name, "Motor started successfully");
}

#[inline]
pub fn lifecycle_stop(name: &str, running: &mut bool) -> bool {
    if !*running {
        warn!(motor = name, "Stop requested while motor already idle");
        return false;
    }
    info!(motor = name, "Stopping motor");
    *running = false;
    true
}

#[inline]
pub fn lifecycle_stopped(name: &str) {
    info!(motor = name, "Motor stopped successfully");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::motion::motor::MotorProtocol;
    use std::sync::Arc;
    use crate::hardware::HardwareContext;

    struct DummyMotor {
        name: String,
        running: bool,
        pub last_value: Option<f64>,
        _ctx: Arc<HardwareContext>,
    }

    impl DummyMotor {
        fn new() -> Self {
            Self {
                name: "dummy".to_string(),
                running: false,
                last_value: None,
                _ctx: Arc::new(HardwareContext::new()),
            }
        }
    }

    impl MotorProtocol for DummyMotor {
        fn name(&self) -> &str { &self.name }
        fn is_running(&self) -> bool { self.running }

        fn start(&mut self, value: f64) {
            if !lifecycle_start(&self.name, &mut self.running) { return; }
            self.last_value = Some(value);
            lifecycle_started(&self.name);
        }

        fn stop(&mut self) {
            if !lifecycle_stop(&self.name, &mut self.running) { return; }
            self.last_value = None;
            lifecycle_stopped(&self.name);
        }
    }

    #[test]
    fn test_base_motor_lifecycle() {
        let mut motor = DummyMotor::new();
        motor.start(10.0);
        assert!(motor.is_running());
        assert_eq!(motor.last_value, Some(10.0));

        motor.stop();
        assert!(!motor.is_running());
        assert_eq!(motor.last_value, None);
    }

    #[test]
    fn test_base_motor_prevents_double_start() {
        let mut motor = DummyMotor::new();
        motor.start(1.0);
        motor.start(2.0);
        assert!(motor.is_running());
        assert_eq!(motor.last_value, Some(1.0));
    }

    #[test]
    fn test_base_motor_stop_requires_running() {
        let mut motor = DummyMotor::new();
        motor.stop();
        assert!(!motor.is_running());
        assert_eq!(motor.last_value, None);
    }
}
