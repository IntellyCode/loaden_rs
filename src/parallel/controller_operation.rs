//! Polls gamepad input and publishes a normalised `ControllerSignal` to context.

use std::sync::Arc;

use tracing::{info, warn};

use crate::hardware::Gamepad;
use crate::input::{Controller, ControllerSignal};
use crate::parallel::context::Context;
use crate::parallel::operation::Operation;
use crate::processing::{ControllerProcessor, DataProcessor};

/// Polls gamepad input and publishes a normalised `ControllerSignal` to context.
pub struct ControllerOperation<G: Gamepad + Send + 'static> {
    controller: Controller<G>,
    processor: ControllerProcessor,
    /// Shared context handle.
    pub context: Arc<Context<ControllerSignal>>,
}

impl<G: Gamepad + Send + 'static> ControllerOperation<G> {
    /// Construct; `controller` must already be fully initialised.
    pub fn new(controller: Controller<G>, processor: ControllerProcessor) -> Self {
        info!("ControllerOperation created");
        Self { controller, processor, context: Arc::new(Context::new()) }
    }

    /// Return a clone of the context handle.
    #[must_use]
    pub fn context_handle(&self) -> Arc<Context<ControllerSignal>> {
        Arc::clone(&self.context)
    }

    /// Run one poll iteration; returns `(continue, signal)`.
    pub fn poll(&mut self) -> (bool, Option<ControllerSignal>) {
        match self.controller.update() {
            Ok(signal) => {
                let stop = signal.get_value("b_button").is_some_and(|v| v != 0.0);
                (!stop, Some(signal))
            }
            Err(e) => {
                warn!(error = %e, "ControllerOperation: controller error; stopping");
                (false, None)
            }
        }
    }
}

impl<G: Gamepad + Send + 'static> Operation for ControllerOperation<G> {
    fn run_loop(&mut self) -> bool {
        let (cont, payload) = self.poll();
        if let Some(signal) = payload {
            match self.processor.process(signal) {
                Ok(processed) => self.context.write(processed),
                Err(e) => warn!(error = %e, "ControllerOperation: processor error; skipping write"),
            }
        }
        cont
    }

    fn name(&self) -> &'static str {
        "ControllerOperation"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};
    use crate::config::{
        BusSchema, ControllerEntrySchema, LoggingSchema, MotorSchema, RobotConfigSchema,
    };
    use crate::hardware::FakeGamepad;
    use crate::input::{Controller, Event};
    use crate::processing::ControllerProcessor;

    fn minimal_schema() -> RobotConfigSchema {
        RobotConfigSchema {
            motors: vec![MotorSchema { name: "left".to_string(), rpwm: 17, lpwm: 18, r_en: 22, l_en: 23, reversed: None }],
            busses: BusSchema { dc_pwm_frequency: 1000, dc_pwm_source: "pca".to_string(), servo_pwm_frequency: None, servo_pwm_source: None },
            logging: LoggingSchema { path: None, default_level: crate::config::LoggingLevel::Info, mode: "default".to_string(), module_levels: HashMap::default() },
            controller: vec![ControllerEntrySchema { name: "b_button".to_string(), code: "BTN_EAST".to_string(), min: None, max: None, default: Some(0), inverted: false }],
            sleep_time: 0.0,
            recording: false,
            sensors: HashMap::default(),
            vision: None,
            autonomous_planner: None,
            autonomous_parameters: None,
            motion_controller: None,
            leds: None,
        }
    }

    fn make_op() -> (ControllerOperation<FakeGamepad>, Arc<Mutex<FakeGamepad>>) {
        let config = Arc::new(crate::config::Config::from_schema(minimal_schema()));
        let gamepad = Arc::new(Mutex::new(FakeGamepad::new()));
        let controller = Controller::new(&config, Arc::clone(&gamepad)).expect("controller");
        let processor = ControllerProcessor::new(Arc::clone(&config));
        (ControllerOperation::new(controller, processor), gamepad)
    }

    #[test]
    fn test_controller_operation_loop_respects_btn_east_stop() {
        let (mut op, gamepad) = make_op();

        gamepad.lock().unwrap().push_event(Event { code: "BTN_EAST".to_string(), state: 0 });
        assert!(op.poll().0, "first iteration should continue");

        gamepad.lock().unwrap().push_event(Event { code: "BTN_EAST".to_string(), state: 0 });
        assert!(op.poll().0, "second iteration should continue");

        gamepad.lock().unwrap().push_event(Event { code: "BTN_EAST".to_string(), state: 1 });
        assert!(!op.poll().0, "third iteration should stop (b_button pressed)");
    }

    #[test]
    fn test_controller_operation_run_loop_writes_context() {
        let (mut op, gamepad) = make_op();
        gamepad.lock().unwrap().push_event(Event { code: "BTN_EAST".to_string(), state: 0 });
        let _cont = op.run_loop();
        assert!(op.context.read().is_ok(), "context should be written after run_loop");
    }
}
