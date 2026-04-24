//! Thread-safe snapshot describing the currently executing instruction.
//!
//! Mirrors `robot/motion/drivers/driver_state.py`.

use serde_json::json;

use crate::utils::Data;

// ---------------------------------------------------------------------------
// DriverState
// ---------------------------------------------------------------------------

/// Holds the name of the instruction that is currently being executed.
#[derive(Debug, PartialEq)]
pub struct DriverState {
    current_instruction: String,
}

impl DriverState {
    pub fn new(current_instruction: impl Into<String>) -> Self {
        Self {
            current_instruction: current_instruction.into(),
        }
    }

    /// Update the current instruction name.
    ///
    /// Mirrors `DriverState.set_instruction(instruction)` — stores
    /// `instruction.name()` (the Rust equivalent of Python's `str(instruction)`).
    pub fn set_instruction(&mut self, name: &str) {
        self.current_instruction = name.to_string();
    }

    /// Return the current instruction name.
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

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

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
