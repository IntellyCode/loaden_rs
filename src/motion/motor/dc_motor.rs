//! GPIO-backed DC motor implementation.
//!
//! Mirrors `robot/motion/motor/dc_motor.py`.
//!
//! Each `DCMotor` has two PWM outputs (`rpwm` / `lpwm`) for forward and
//! reverse direction and two enable pins (`r_en` / `l_en`).  Speed is
//! normalised to −100..100 %.
//!
//! # Lifecycle guard
//!
//! The lifecycle guard (`start`/`stop` idempotency + logging) is implemented
//! inline in each concrete motor rather than via a shared trait-with-defaults.
//! This avoids the accessor-method tax (`fn state(&self) → &MotorState`) while
//! keeping the logic trivially readable.

use std::sync::Arc;

use tracing::{debug, info, warn};

use crate::config::Config;
use crate::hardware::{HardwareContext, HIGH, LOW, OUT};
use crate::motion::motor::base_motor::{lifecycle_start, lifecycle_started, lifecycle_stop, lifecycle_stopped};
use crate::motion::motor::{MotorError, MotorProtocol, PwmPin};

// ---------------------------------------------------------------------------
// DCMotor
// ---------------------------------------------------------------------------

pub struct DCMotor {
    name: String,
    hardware_context: Arc<HardwareContext>,
    running: bool,

    frequency: u32,
    rpwm_pin: u32,
    lpwm_pin: u32,
    r_en_pin: u32,
    l_en_pin: u32,
    pwm_source: String,

    pwm_forward: Option<PwmPin>,
    pwm_reverse: Option<PwmPin>,
    setup_complete: bool,
}

impl DCMotor {
    /// Construct a new `DCMotor` by resolving pins from configuration.
    ///
    /// # Errors
    /// Returns [`MotorError::Configuration`] if the motor name is absent
    /// from the configuration or if configuration values are invalid.
    pub fn new(
        config: &Config,
        hardware_context: Arc<HardwareContext>,
        name: &str,
    ) -> Result<Self, MotorError> {
        let frequency = config.busses().dc_pwm_frequency;
        let pwm_source = config.busses().dc_pwm_source.clone();

        let motor_cfg = config
            .motors()
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| {
                MotorError::Configuration(format!(
                    "Motor '{name}' not found in configuration."
                ))
            })?;

        let rpwm_pin = motor_cfg.rpwm;
        let lpwm_pin = motor_cfg.lpwm;
        let r_en_pin = motor_cfg.r_en;
        let l_en_pin = motor_cfg.l_en;

        debug!(
            motor = name,
            rpwm = rpwm_pin,
            lpwm = lpwm_pin,
            r_en = r_en_pin,
            l_en = l_en_pin,
            "Motor pins resolved"
        );

        Ok(Self {
            name: name.to_string(),
            hardware_context,
            running: false,
            frequency,
            rpwm_pin,
            lpwm_pin,
            r_en_pin,
            l_en_pin,
            pwm_source,
            pwm_forward: None,
            pwm_reverse: None,
            setup_complete: false,
        })
    }

    // -----------------------------------------------------------------------
    // MotorProtocol impl
    // -----------------------------------------------------------------------

    /// Update the duty cycle without going through the lifecycle guard.
    ///
    /// If the motor is not yet running, delegates to `start`.
    pub fn set_speed(&mut self, speed: f64) {
        debug!(motor = self.name, speed, "Updating motor speed");
        let value = match self.normalize_speed(speed) {
            Ok(v) => v,
            Err(e) => {
                warn!(motor = self.name, error = %e, "normalize_speed failed in set_speed");
                return;
            }
        };
        if !self.running {
            debug!(motor = self.name, "Motor not running; delegating to start");
            self.start(value);
            return;
        }
        self.apply_speed(value);
    }

    // -----------------------------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------------------------

    fn setup_pwm(&mut self) -> Result<(), MotorError> {
        if self.setup_complete {
            return Ok(());
        }

        {
            let gpio = self.hardware_context.gpio.lock().expect("gpio mutex poisoned");
            gpio.setup(self.r_en_pin, OUT);
            gpio.setup(self.l_en_pin, OUT);
        }

        let forward = PwmPin::new(
            Arc::clone(&self.hardware_context),
            &self.pwm_source,
            self.rpwm_pin,
            self.frequency,
            "pca",
        )?;
        let reverse = PwmPin::new(
            Arc::clone(&self.hardware_context),
            &self.pwm_source,
            self.lpwm_pin,
            self.frequency,
            "pca",
        )?;

        forward.start(0.0);
        reverse.start(0.0);

        self.pwm_forward = Some(forward);
        self.pwm_reverse = Some(reverse);
        self.setup_complete = true;
        debug!(motor = self.name, source = self.pwm_source, "Motor PWM setup complete");
        Ok(())
    }

    fn set_enable(&self, enabled: bool) {
        if !self.setup_complete {
            return;
        }
        let level = if enabled { HIGH } else { LOW };
        let gpio = self.hardware_context.gpio.lock().expect("gpio mutex poisoned");
        gpio.output(self.r_en_pin, level);
        gpio.output(self.l_en_pin, level);
    }

    fn assert_ready(&self) -> Result<(), MotorError> {
        if !self.setup_complete || self.pwm_forward.is_none() || self.pwm_reverse.is_none() {
            return Err(MotorError::Configuration("Motor GPIO has not been set up.".to_string()));
        }
        Ok(())
    }

    fn apply_speed(&self, value: f64) {
        if let Err(e) = self.assert_ready() {
            warn!(motor = self.name, error = %e, "apply_speed called before setup");
            return;
        }
        let fwd = self.pwm_forward.as_ref().unwrap();
        let rev = self.pwm_reverse.as_ref().unwrap();
        let duty = value.abs();
        if value > 0.0 {
            debug!(motor = self.name, duty, "Driving forward");
            fwd.change_duty_cycle(duty);
            rev.change_duty_cycle(0.0);
        } else if value < 0.0 {
            debug!(motor = self.name, duty, "Driving reverse");
            fwd.change_duty_cycle(0.0);
            rev.change_duty_cycle(duty);
        } else {
            debug!(motor = self.name, "Commanded to neutral");
            fwd.change_duty_cycle(0.0);
            rev.change_duty_cycle(0.0);
        }
    }

    fn activate(&mut self, speed: f64) -> Result<(), MotorError> {
        let value = self.normalize_speed(speed)?;
        self.setup_pwm()?;
        self.set_enable(true);
        self.apply_speed(value);
        Ok(())
    }

    fn deactivate(&mut self) {
        self.apply_speed(0.0);
        self.set_enable(false);
        debug!(motor = self.name, "Motor output speed set to 0%");
    }

    /// Normalize `speed` into −100..100.
    ///
    /// # Errors
    /// Returns [`MotorError::Configuration`] if `speed` is NaN or infinite.
    pub fn normalize_speed(&self, speed: f64) -> Result<f64, MotorError> {
        if speed.is_nan() || speed.is_infinite() {
            return Err(MotorError::Configuration("Speed must be numeric.".to_string()));
        }
        let clamped = speed.clamp(-100.0, 100.0);
        if (clamped - speed).abs() > f64::EPSILON {
            warn!(motor = self.name, speed, "Received out-of-range speed request");
        }
        Ok(clamped)
    }

    /// Stop PWM channels and release configured GPIO pins.
    ///
    /// Mirrors `DCMotor._cleanup()`.
    ///
    /// # Panics
    /// Panics if the GPIO mutex is poisoned.
    pub fn cleanup(&mut self) {
        if !self.setup_complete {
            return;
        }
        let fwd = self.pwm_forward.take();
        let rev = self.pwm_reverse.take();
        if self.running {
            if let (Some(f), Some(r)) = (fwd.as_ref(), rev.as_ref()) {
                f.change_duty_cycle(0.0);
                r.change_duty_cycle(0.0);
            }
        }
        if let Some(f) = fwd {
            f.stop();
        }
        if let Some(r) = rev {
            r.stop();
        }
        self.set_enable(false);
        let mut cleanup_pins = vec![self.r_en_pin, self.l_en_pin];
        if self.pwm_source == "gpio" {
            cleanup_pins.push(self.rpwm_pin);
            cleanup_pins.push(self.lpwm_pin);
        }
        self.hardware_context
            .gpio
            .lock()
            .expect("gpio mutex poisoned")
            .cleanup(&cleanup_pins);
        self.setup_complete = false;
        self.running = false;
        info!(motor = self.name, "GPIO cleanup finished");
    }
}

impl MotorProtocol for DCMotor {
    fn name(&self) -> &str {
        &self.name
    }

    fn is_running(&self) -> bool {
        self.running
    }

    fn start(&mut self, speed: f64) {
        debug!(motor = self.name, speed, "Starting motor request");
        if !lifecycle_start(&self.name, &mut self.running) {
            return;
        }
        match self.activate(speed) {
            Ok(()) => lifecycle_started(&self.name),
            Err(e) => {
                warn!(motor = self.name, error = %e, "Motor activation failed");
                self.running = false; // roll back the guard
            }
        }
    }

    fn stop(&mut self) {
        debug!(motor = self.name, "Stopping motor request");
        if !lifecycle_stop(&self.name, &mut self.running) {
            return;
        }
        self.deactivate();
        lifecycle_stopped(&self.name);
    }
}

impl Drop for DCMotor {
    fn drop(&mut self) {
        self.cleanup();
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[allow(clippy::float_cmp)] // normalize_speed tests compare clamped/pass-through values against exact literals (no accumulated FP error)
mod tests {
    use super::*;
    use crate::config::{BusSchema, MotorSchema, RobotConfigSchema};
    use crate::hardware::FakeGpio;

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // test values are bounded constants (0–100); result fits in u16
    fn pca_duty(percent: f64) -> u16 {
        (percent * 65535.0 / 100.0) as u16
    }

    /// Build a minimal `RobotConfigSchema` with two motors and a `pca` PWM source.
    fn make_schema() -> RobotConfigSchema {
        RobotConfigSchema {
            motors: vec![
                MotorSchema {
                    name: "front_left".to_string(),
                    rpwm: 0,
                    lpwm: 1,
                    r_en: 22,
                    l_en: 23,
                    reversed: None,
                },
                MotorSchema {
                    name: "front_right".to_string(),
                    rpwm: 2,
                    lpwm: 3,
                    r_en: 8,
                    l_en: 7,
                    reversed: None,
                },
            ],
            servos: vec![],
            busses: BusSchema {
                dc_pwm_frequency: 1000,
                dc_pwm_source: "pca".to_string(),
                servo_pwm_frequency: None,
                servo_pwm_source: None,
            },
            // All other fields below are defaults / empty — only needed for the
            // Config::from_schema constructor which bypasses validation.
            logging: crate::config::LoggingSchema {
                path: None,
                default_level: crate::config::LoggingLevel::Info,
                mode: "default".to_string(),
                module_levels: std::collections::HashMap::new(),
            },
            controller: vec![],
            sleep_time: 0.0,
            sensors: std::collections::HashMap::new(),
            vision: None,
            autonomous_planner: None,
            autonomous_parameters: None,
            motion_controller: None,
        }
    }

    fn make_config() -> Config {
        Config::from_schema(make_schema())
    }

    fn make_hw() -> Arc<HardwareContext> {
        Arc::new(HardwareContext::new())
    }

    /// Extract the `FakeGpio` from the context for assertions.
    ///
    /// The inner `Box<dyn Gpio>` is downcast to `&FakeGpio`.  We do this via
    /// a raw-pointer cast instead of `Any` since `Gpio` is not `Any`-bounded.
    /// The alternative would be to store `Arc<FakeGpio>` alongside the mutex,
    /// which would be cleaner but requires restructuring `HardwareContext`.
    /// For test purposes the raw-pointer approach is acceptable.
    ///
    /// The function returns an `Arc<HardwareContext>` whose GPIO was reset so
    /// tests start with a clean slate.
    fn fresh_hw_with_fake_gpio() -> (Arc<HardwareContext>, Arc<FakeGpio>) {
        let fake = Arc::new(FakeGpio::new());
        let hw = HardwareContext::new();
        // Replace the gpio inside hw with our tracked fake.
        // SAFETY: we replace the Mutex content before any other thread could
        // have obtained the arc, so there is no concurrent access.
        {
            let mut g = hw.gpio.lock().unwrap();
            *g = Box::new({
                // Clone Arc into a new FakeGpio that we'll return.
                // Actually we need the same Arc on both sides.  Use a
                // shared-state approach: FakeGpio already uses inner Mutex.
                // We return Arc<FakeGpio> as a separate tracker.
                FakeGpio::new()
            });
        }
        // Since we can't easily share the FakeGpio Arc through the
        // Box<dyn Gpio> trait object, we instead make the HardwareContext
        // use the Arc<FakeGpio> directly by leaking it.
        // Simplest approach: wrap Arc<FakeGpio> as the Box<dyn Gpio>.
        let fake_clone = Arc::clone(&fake);
        {
            let mut g = hw.gpio.lock().unwrap();
            // We store a Box that delegates to our Arc<FakeGpio>.
            *g = Box::new(ArcFakeGpio(Arc::clone(&fake_clone)));
        }
        (Arc::new(hw), fake)
    }

    /// `Box<dyn Gpio>` shim that delegates all calls to an `Arc<FakeGpio>`.
    struct ArcFakeGpio(Arc<FakeGpio>);

    impl crate::hardware::Gpio for ArcFakeGpio {
        fn setmode(&self, mode: &str) { self.0.setmode(mode); }
        fn setwarnings(&self, value: bool) { self.0.setwarnings(value); }
        fn setup(&self, pin: u32, mode: &str) { self.0.setup(pin, mode); }
        fn output(&self, pin: u32, value: u8) { self.0.output(pin, value); }
        fn pwm(&self, pin: u32, frequency: f64) -> Box<dyn crate::hardware::Pwm> {
            self.0.pwm(pin, frequency)
        }
        fn cleanup(&self, pins: &[u32]) { self.0.cleanup(pins); }
    }

    // -----------------------------------------------------------------------

    #[test]
    fn test_start_configures_pwm_and_enable_lines() {
        let config = make_config();
        let (hw, gpio) = fresh_hw_with_fake_gpio();

        let mut motor = DCMotor::new(&config, Arc::clone(&hw), "front_left").unwrap();
        motor.start(60.0);

        let setup_calls = gpio.setup_calls();
        assert!(setup_calls.contains(&(motor.r_en_pin, OUT.to_string())));
        assert!(setup_calls.contains(&(motor.l_en_pin, OUT.to_string())));

        let outputs = gpio.outputs();
        assert_eq!(outputs[&motor.r_en_pin], HIGH);
        assert_eq!(outputs[&motor.l_en_pin], HIGH);

        let fwd_dc = hw.pca().channel_mut(motor.rpwm_pin as usize).duty_cycle();
        let rev_dc = hw.pca().channel_mut(motor.lpwm_pin as usize).duty_cycle();
        assert_eq!(fwd_dc, pca_duty(60.0));
        assert_eq!(rev_dc, pca_duty(0.0));
    }

    #[test]
    fn test_set_speed_on_idle_motor_bootstraps_start() {
        let config = make_config();
        let (hw, _gpio) = fresh_hw_with_fake_gpio();

        let mut motor = DCMotor::new(&config, Arc::clone(&hw), "front_left").unwrap();
        motor.set_speed(25.0);

        assert!(motor.is_running());
        let fwd_dc = hw.pca().channel_mut(motor.rpwm_pin as usize).duty_cycle();
        let rev_dc = hw.pca().channel_mut(motor.lpwm_pin as usize).duty_cycle();
        assert_eq!(fwd_dc, pca_duty(25.0));
        assert_eq!(rev_dc, pca_duty(0.0));
    }

    #[test]
    fn test_reverse_drive_and_cleanup_release_resources() {
        let config = make_config();
        let (hw, gpio) = fresh_hw_with_fake_gpio();

        let mut motor = DCMotor::new(&config, Arc::clone(&hw), "front_right").unwrap();
        motor.start(-40.0);
        motor.set_speed(-80.0);

        let fwd_dc = hw.pca().channel_mut(motor.rpwm_pin as usize).duty_cycle();
        let rev_dc = hw.pca().channel_mut(motor.lpwm_pin as usize).duty_cycle();
        assert_eq!(fwd_dc, pca_duty(0.0));
        assert_eq!(rev_dc, pca_duty(80.0));

        motor.cleanup();

        let outputs = gpio.outputs();
        assert_eq!(outputs[&motor.r_en_pin], LOW);
        assert_eq!(outputs[&motor.l_en_pin], LOW);
        let cleaned = gpio.cleaned().expect("cleanup() should have called GPIO.cleanup");
        assert!(cleaned.contains(&motor.r_en_pin));
        assert!(cleaned.contains(&motor.l_en_pin));
        assert!(!motor.is_running());
    }

    #[test]
    fn test_missing_motor_configuration_raises_error() {
        let config = make_config();
        let hw = make_hw();
        let result = DCMotor::new(&config, hw, "unknown");
        match result {
            Err(MotorError::Configuration(_)) => {}
            other => panic!("expected MotorError::Configuration, got: {:?}", other.err()),
        }
    }

    /// Table-driven test for `normalize_speed` clamping and pass-through.
    ///
    /// Consolidates three near-identical tests (above-100, below-−100, valid passthrough)
    /// that shared the same setup and differed only in (input, expected output).
    #[test]
    fn test_normalize_speed_clamp_and_passthrough() {
        let config = make_config();
        let hw = make_hw();
        let motor = DCMotor::new(&config, hw, "front_left").unwrap();

        let cases: &[(f64, f64)] = &[
            (150.0, 100.0),   // above range → clamped to 100
            (-150.0, -100.0), // below range → clamped to −100
            (42.0, 42.0),     // in range → passed through unchanged
        ];
        for &(input, expected) in cases {
            assert_eq!(
                motor.normalize_speed(input).unwrap(),
                expected,
                "normalize_speed({input}) should be {expected}"
            );
        }
    }

    #[test]
    fn test_normalize_speed_rejects_non_numeric() {
        let config = make_config();
        let hw = make_hw();
        let motor = DCMotor::new(&config, hw, "front_left").unwrap();
        // In Rust all f64 literals are numeric.  NaN is the closest equivalent
        // to Python's non-numeric speed ("fast").
        let result = motor.normalize_speed(f64::NAN);
        match result {
            Err(MotorError::Configuration(_)) => {}
            other => panic!("expected MotorError::Configuration, got: {:?}", other.ok()),
        }
    }
}
