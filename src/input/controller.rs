//! High-level controller orchestration for gamepad-driven inputs.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use thiserror::Error;

use crate::config::Config;
use crate::hardware::{Gamepad, UnpluggedError};
use crate::input::{Button, ControllerSignal};

/// Errors that can arise during controller initialisation or polling.
#[derive(Debug, Error)]
pub enum ControllerError {
    #[error("controller unplugged")]
    Unplugged,
    #[error("no gamepad available")]
    NoGamepad,
}

impl From<UnpluggedError> for ControllerError {
    fn from(_: UnpluggedError) -> Self { Self::Unplugged }
}

/// Aggregates buttons and exposes a coherent signal for consumers.
pub struct Controller<G: Gamepad> {
    gamepad: Arc<Mutex<G>>,
    buttons: HashMap<String, Button>,
}

impl<G: Gamepad> Controller<G> {
    /// Initialise the controller using configured button mappings.
    ///
    /// # Errors
    /// Returns [`ControllerError`] if the gamepad connection cannot be established.
    pub fn new(config: &Config, gamepad: Arc<Mutex<G>>) -> Result<Self, ControllerError> {
        let buttons: HashMap<String, Button> = config
            .controller()
            .iter()
            .map(|entry| {
                let btn = Button::new(&entry.name, &entry.code, entry.default.unwrap_or(0));
                (entry.name.clone(), btn)
            })
            .collect();

        tracing::info!(button_count = buttons.len(), "Controller initialized");
        tracing::debug!(buttons = ?buttons.keys().collect::<Vec<_>>(), "Controller buttons");

        Ok(Self { gamepad, buttons })
    }

    /// Iterate all configured button helpers.
    pub fn buttons(&self) -> impl Iterator<Item = &Button> { self.buttons.values() }

    /// Poll the gamepad and return an updated signal snapshot.
    ///
    /// # Errors
    /// Returns [`ControllerError::Unplugged`] if the gamepad is disconnected.
    ///
    /// # Panics
    /// Panics if the gamepad mutex is poisoned.
    pub fn update(&mut self) -> Result<ControllerSignal, ControllerError> {
        let events = {
            let mut gp = self.gamepad.lock().unwrap();
            gp.read().map_err(ControllerError::from)?
        };
        tracing::debug!(event_count = events.len(), "Controller read events");

        let mut signal = ControllerSignal::new();
        for button in self.buttons.values_mut() {
            let value = button.read(&events);
            signal.set_int(&button.name.clone(), value);
            tracing::debug!(button = %button.name, value, "Button updated");
        }
        Ok(signal)
    }

    /// Return a configured button helper by name.
    #[must_use]
    pub fn get_button(&self, name: &str) -> Option<&Button> { self.buttons.get(name) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{
        BusSchema, ControllerEntrySchema, LoggingSchema, MotorSchema, RobotConfigSchema,
    };
    use crate::hardware::FakeGamepad;
    use crate::input::Event;

    fn minimal_schema(controller: Vec<ControllerEntrySchema>) -> RobotConfigSchema {
        RobotConfigSchema {
            motors: vec![MotorSchema {
                name: "left".to_string(),
                rpwm: 17, lpwm: 18, r_en: 22, l_en: 23, reversed: None,
            }],
            busses: BusSchema {
                dc_pwm_frequency: 1000,
                dc_pwm_source: "pca".to_string(),
                servo_pwm_frequency: None,
                servo_pwm_source: None,
            },
            logging: LoggingSchema {
                path: None,
                default_level: crate::config::LoggingLevel::Info,
                mode: "default".to_string(),
                module_levels: HashMap::default(),
            },
            controller,
            sleep_time: 0.0,
            recording: false,
            sensors: HashMap::default(),
            vision: None,
            autonomous_planner: None,
            autonomous_parameters: None,
            motion_controller: None,
        }
    }

    fn throttle_entry() -> ControllerEntrySchema {
        ControllerEntrySchema {
            name: "throttle".to_string(),
            code: "ABS_X".to_string(),
            min: None, max: None, default: Some(0), inverted: false,
        }
    }

    #[test]
    fn test_controller_constructs_from_config() {
        let config = crate::config::Config::from_schema(minimal_schema(vec![throttle_entry()]));
        let gamepad = Arc::new(Mutex::new(FakeGamepad::new()));
        let controller = Controller::new(&config, gamepad).expect("controller should construct");
        assert_eq!(controller.buttons().count(), 1);
    }

    #[test]
    fn test_controller_update_reads_events() {
        let config = crate::config::Config::from_schema(minimal_schema(vec![throttle_entry()]));
        let gamepad = Arc::new(Mutex::new(FakeGamepad::new()));
        let mut controller = Controller::new(&config, Arc::clone(&gamepad)).expect("should construct");
        gamepad.lock().unwrap().push_event(Event { code: "ABS_X".to_string(), state: 150 });
        let signal = controller.update().expect("update should succeed");
        assert_eq!(signal.get_value("throttle"), Some(150.0));
    }
}
