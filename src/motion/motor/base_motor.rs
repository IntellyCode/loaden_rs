//! Lifecycle guard helpers shared across motor implementations.
//!
//! Mirrors `robot/motion/motor/base_motor.py`.
//!
//! # Design decision — duplicate vs trait-with-defaults
//!
//! The orchestrator's preference is to *duplicate* the five-line lifecycle
//! guard in each concrete motor rather than introducing a `Motor: MotorProtocol`
//! supertrait with default `start`/`stop` implementations.  This avoids
//! the accessor-method indirection (`fn state(&self) -> &MotorState; fn
//! state_mut(&mut self) -> &mut MotorState`) that a trait-default approach
//! requires.  Each concrete motor embeds a `running: bool` flag and
//! calls the `lifecycle_start` / `lifecycle_stop` free functions below to
//! keep the guard logic in one place while still being copy-free at the
//! source level.
//!
//! The free functions return `true` when the motor should proceed with its
//! hardware operation, and `false` when the guard blocked the call (motor
//! already running / already stopped).

use tracing::{info, warn};

/// Execute the pre-start lifecycle guard.
///
/// Returns `true` when the caller should proceed with activation.
/// Logs a warning and returns `false` when the motor is already running.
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

/// Execute the post-activation lifecycle log.
///
/// Call this after the hardware activation succeeded to emit the
/// "started successfully" log line.
#[inline]
pub fn lifecycle_started(name: &str) {
    info!(motor = name, "Motor started successfully");
}

/// Execute the pre-stop lifecycle guard.
///
/// Returns `true` when the caller should proceed with deactivation.
/// Logs a warning and returns `false` when the motor is already idle.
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

/// Execute the post-deactivation lifecycle log.
#[inline]
pub fn lifecycle_stopped(name: &str) {
    info!(motor = name, "Motor stopped successfully");
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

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
        fn name(&self) -> &str {
            &self.name
        }

        fn is_running(&self) -> bool {
            self.running
        }

        fn start(&mut self, value: f64) {
            if !lifecycle_start(&self.name, &mut self.running) {
                return;
            }
            // hardware activation
            self.last_value = Some(value);
            lifecycle_started(&self.name);
        }

        fn stop(&mut self) {
            if !lifecycle_stop(&self.name, &mut self.running) {
                return;
            }
            // hardware deactivation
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
        motor.start(2.0); // should be ignored
        assert!(motor.is_running());
        assert_eq!(motor.last_value, Some(1.0));
    }

    #[test]
    fn test_base_motor_stop_requires_running() {
        let mut motor = DummyMotor::new();
        motor.stop(); // should be a no-op
        assert!(!motor.is_running());
        assert_eq!(motor.last_value, None);
    }
}
