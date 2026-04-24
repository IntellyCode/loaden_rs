/// Executor — dispatches a planning `Intent` to the robot's capabilities.
///
/// Mirrors `robot/runtime/executor.py`.
///
/// The `Executor` holds a reference to the `Capabilities` map and validates
/// that every operation ID in the incoming intent is known before dispatching
/// instructions.

use std::collections::HashSet;

use thiserror::Error;

use crate::parallel::capabilities::Capabilities;
use crate::parallel::input_operation::InputSink;
use crate::planning::Intent;

/// Errors that can arise during intent execution.
#[derive(Debug, Error)]
pub enum ExecutorError {
    /// The intent references an operation that is not registered in capabilities.
    #[error(
        "Intent includes operations that are not available in the runtime capabilities: {0:?}"
    )]
    UnknownOperation(Vec<String>),
}

/// Dispatches a planning step by routing each instruction to its operation.
pub struct Executor {
    capabilities: Capabilities,
    keys: HashSet<String>,
}

impl Executor {
    /// Construct an `Executor` from the robot's capabilities map.
    pub fn new(capabilities: Capabilities) -> Self {
        let keys = capabilities.keys().cloned().collect();
        Self { capabilities, keys }
    }

    /// Execute a single planning step by dispatching all instructions in the
    /// intent to their respective operations.
    ///
    /// Returns `Err` if the intent references an operation ID that is not in the
    /// capabilities map, mirroring the `RuntimeError` raised by Python.
    pub fn execute(&self, intent: Intent) -> Result<(), ExecutorError> {
        let intent_keys: HashSet<String> = intent.keys().cloned().collect();
        let unknown: Vec<String> = intent_keys.difference(&self.keys).cloned().collect();
        if !unknown.is_empty() {
            return Err(ExecutorError::UnknownOperation(unknown));
        }

        for (key, instructions) in intent {
            if let Some(op) = self.capabilities.get(&key) {
                for instruction in instructions {
                    op.put(instruction);
                }
            }
        }

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instructions::base_driver::Straight;
    use crate::instructions::BaseDriverActions;
    use crate::parallel::base_driver_operation::BaseDriverOperation;
    use std::sync::Arc;

    struct NullDriver;
    impl BaseDriverActions for NullDriver {
        fn rotate(&mut self, _: f64) {}
        fn strafe(&mut self, _: f64) {}
        fn straight(&mut self, _: f64) {}
        fn stop_all(&mut self) {}
        fn set_speeds(&mut self, _: f64, _: f64, _: f64, _: f64) {}
    }

    fn make_capabilities() -> Capabilities {
        let driver: Box<dyn BaseDriverActions + Send> = Box::new(NullDriver);
        let op = Arc::new(BaseDriverOperation::new(driver, "BaseDriverOperation"));
        let mut caps = Capabilities::new();
        caps.insert("0".to_string(), op);
        caps
    }

    #[test]
    fn test_execute_routes_instruction_to_capability() {
        let caps = make_capabilities();
        let op_ref = Arc::clone(caps.get("0").unwrap());
        let executor = Executor::new(caps);

        let mut intent = Intent::new();
        intent.insert("0".to_string(), vec![Box::new(Straight::new(50.0))]);

        executor.execute(intent).expect("execute should succeed");
        assert_eq!(op_ref.instruction_queue.len(), 1);
    }

    #[test]
    fn test_execute_returns_error_for_unknown_key() {
        let caps = make_capabilities();
        let executor = Executor::new(caps);

        let mut intent = Intent::new();
        intent.insert("unknown".to_string(), vec![Box::new(Straight::new(0.0))]);

        let result = executor.execute(intent);
        assert!(result.is_err());
    }
}
