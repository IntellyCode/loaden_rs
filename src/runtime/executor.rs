//! `Executor` — dispatches a planning `Intent` to the robot's capabilities.

use std::collections::HashSet;

use thiserror::Error;

use crate::parallel::Capabilities;
use crate::parallel::InputSink;
use crate::planning::Intent;

/// Errors that can arise during intent execution.
#[derive(Debug, Error)]
pub enum ExecutorError {
    /// Intent references an operation not registered in capabilities.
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
    #[must_use]
    pub fn new(capabilities: Capabilities) -> Self {
        let keys = capabilities.keys().cloned().collect();
        Self { capabilities, keys }
    }

    /// Execute a single planning step; routes all instructions to their operations.
    ///
    /// # Errors
    /// Returns [`ExecutorError::UnknownOperation`] if the intent references an unknown ID.
    pub fn execute(&self, intent: Intent) -> Result<(), ExecutorError> {
        let unknown: Vec<String> = intent
            .keys()
            .filter(|k| !self.keys.contains(*k))
            .cloned()
            .collect();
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instructions::{BaseDriverActions, BaseDriverInstr};
    use crate::parallel::BaseDriverOperation;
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
        intent.insert("0".to_string(), vec![BaseDriverInstr::Straight { value: 50.0, done: false }]);
        executor.execute(intent).expect("execute should succeed");
        assert_eq!(op_ref.instruction_queue.len(), 1);
    }

    #[test]
    fn test_execute_returns_error_for_unknown_key() {
        let executor = Executor::new(make_capabilities());
        let mut intent = Intent::new();
        intent.insert("unknown".to_string(), vec![BaseDriverInstr::Straight { value: 0.0, done: false }]);
        assert!(executor.execute(intent).is_err());
    }
}
