//! Thread-safe snapshot describing the currently executing instruction.

use serde_json::json;
use crate::utils::Data;

/// Holds the name of the instruction that is currently being executed.
#[derive(Debug, PartialEq)]
pub struct DriverState {
    current_instruction: String,
}

impl DriverState {
    pub fn new(current_instruction: impl Into<String>) -> Self {
        Self { current_instruction: current_instruction.into() }
    }

    pub fn set_instruction(&mut self, name: &str) {
        self.current_instruction = name.to_string();
    }

    #[must_use]
    pub fn current_instruction(&self) -> &str {
        &self.current_instruction
    }
}

impl Data for DriverState {
    fn get_data(&self) -> serde_json::Value {
        json!({ "current_instruction": self.current_instruction })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_driver_state_get_data_returns_json() {
        let state = DriverState::new("Rotate");
        let data = state.get_data();
        assert_eq!(data["current_instruction"], "Rotate");
    }

    #[test]
    fn test_driver_state_set_instruction_updates() {
        let mut state = DriverState::new("EmptyInstruction");
        state.set_instruction("Stop");
        assert_eq!(state.current_instruction(), "Stop");
    }

    #[test]
    fn test_driver_state_equality() {
        let a = DriverState::new("Rotate");
        let b = DriverState::new("Rotate");
        let c = DriverState::new("Stop");
        assert_eq!(a, b);
        assert_ne!(a, c);
    }
}
