//! Concrete `InputOperation` for the mecanum base driver.

use std::sync::{Arc, Mutex};

use tracing::{debug, info};

use crate::instructions::{BaseDriverActions, BaseDriverInstruction, EmptyInstruction,
                            InstructionQueue};
use crate::parallel::input_operation::InputSink;
use crate::parallel::operation::Operation;

/// Drains `BaseDriverInstruction`s and executes them against a `BaseDriverActions` impl.
pub struct BaseDriverOperation {
    /// Backing driver (e.g. `BaseDriver`).
    pub driver: Arc<Mutex<Box<dyn BaseDriverActions + Send>>>,
    /// Single-slot queue — always keeps the latest instruction.
    pub instruction_queue: Arc<InstructionQueue>,
    current_instruction: Box<dyn BaseDriverInstruction>,
    name: String,
}

impl BaseDriverOperation {
    /// Construct wrapping `driver`, creating a new size-1 queue.
    pub fn new(driver: Box<dyn BaseDriverActions + Send>, name: impl Into<String>) -> Self {
        let name = name.into();
        info!(name = %name, "BaseDriverOperation created");
        Self {
            driver: Arc::new(Mutex::new(driver)),
            instruction_queue: Arc::new(InstructionQueue::new(1)),
            current_instruction: Box::new(EmptyInstruction::new()),
            name,
        }
    }

    /// Construct with a pre-wrapped driver (for sharing externally).
    pub fn new_with_shared_driver(
        driver: Arc<Mutex<Box<dyn BaseDriverActions + Send>>>,
        name: impl Into<String>,
    ) -> Self {
        let name = name.into();
        info!(name = %name, "BaseDriverOperation created");
        Self {
            driver,
            instruction_queue: Arc::new(InstructionQueue::new(1)),
            current_instruction: Box::new(EmptyInstruction::new()),
            name,
        }
    }

    /// Construct with a pre-built shared driver AND shared queue.
    ///
    /// Use when two `BaseDriverOperation` instances must share the same instruction channel.
    pub fn new_with_shared_state(
        driver: Arc<Mutex<Box<dyn BaseDriverActions + Send>>>,
        queue: Arc<InstructionQueue>,
        name: impl Into<String>,
    ) -> Self {
        let name = name.into();
        info!(name = %name, "BaseDriverOperation created (shared state)");
        Self { driver, instruction_queue: queue, current_instruction: Box::new(EmptyInstruction::new()), name }
    }

    /// Return a clone of the queue handle.
    #[must_use]
    pub fn queue(&self) -> Arc<InstructionQueue> {
        Arc::clone(&self.instruction_queue)
    }
}

impl InputSink for BaseDriverOperation {
    fn put(&self, instruction: Box<dyn BaseDriverInstruction>) {
        self.instruction_queue.put(instruction);
    }
}

impl Operation for BaseDriverOperation {
    fn run_loop(&mut self) -> bool {
        if self.current_instruction.is_done() {
            debug!(instruction = self.current_instruction.name(), "Instruction done");
            match self.instruction_queue.get_nowait() {
                Some(next) => {
                    debug!(instruction = next.name(), "Switching to new instruction");
                    self.current_instruction = next;
                }
                None => return true,
            }
        }

        if !self.current_instruction.is_done() {
            let mut driver_guard = self.driver.lock().expect("BaseDriverOperation driver mutex poisoned");
            self.current_instruction.execute(driver_guard.as_mut());
            debug!(instruction = self.current_instruction.name(), "Executed instruction");
        }

        true
    }

    fn name(&self) -> &str {
        &self.name
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;
    use crate::instructions::base_driver::{Rotate, Straight, Strafe};
    use std::sync::{Arc, Mutex};

    type SpySink = Arc<Mutex<Vec<(String, f64)>>>;

    struct SpyDriver {
        commands: SpySink,
    }

    impl SpyDriver {
        fn new(log: SpySink) -> Self {
            Self { commands: log }
        }
    }

    impl BaseDriverActions for SpyDriver {
        fn rotate(&mut self, speed: f64) { self.commands.lock().unwrap().push(("rotate".into(), speed)); }
        fn strafe(&mut self, speed: f64) { self.commands.lock().unwrap().push(("strafe".into(), speed)); }
        fn straight(&mut self, speed: f64) { self.commands.lock().unwrap().push(("straight".into(), speed)); }
        fn stop_all(&mut self) { self.commands.lock().unwrap().push(("stop_all".into(), 0.0)); }
        fn set_speeds(&mut self, fl: f64, _fr: f64, _bl: f64, _br: f64) { self.commands.lock().unwrap().push(("set_speeds".into(), fl)); }
    }

    fn make_op() -> (BaseDriverOperation, SpySink) {
        let log: SpySink = Arc::new(Mutex::new(Vec::new()));
        let driver: Box<dyn BaseDriverActions + Send> = Box::new(SpyDriver::new(Arc::clone(&log)));
        (BaseDriverOperation::new(driver, "test_base_driver"), log)
    }

    #[test]
    fn test_base_driver_operation_executes_instruction() {
        let (mut op, log) = make_op();
        op.put(Box::new(Straight::new(10.0)));
        op.run_loop();
        op.run_loop();
        assert_eq!(*log.lock().unwrap(), vec![("straight".to_string(), 10.0)]);
    }

    #[test]
    fn test_base_driver_operation_keeps_latest_instruction_when_backlogged() {
        let (mut op, log) = make_op();
        op.put(Box::new(Straight::new(10.0)));
        op.put(Box::new(Rotate::new(30.0)));
        op.run_loop();
        op.run_loop();
        let guard = log.lock().unwrap();
        assert_eq!(guard.len(), 1, "only Rotate should have been executed");
        assert_eq!(guard[0].0, "rotate");
        assert_eq!(guard[0].1, 30.0);
    }

    #[test]
    fn test_input_sink_put_reaches_queue() {
        let (mut op, log) = make_op();
        let sink: &dyn InputSink = &op;
        sink.put(Box::new(Strafe::new(50.0)));
        op.run_loop();
        op.run_loop();
        assert_eq!(*log.lock().unwrap(), vec![("strafe".to_string(), 50.0)]);
    }
}
