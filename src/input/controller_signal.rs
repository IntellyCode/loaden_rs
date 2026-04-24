use std::collections::HashMap;

use serde_json::{json, Value};

use crate::utils::Data;

/// Simple controller signal snapshot holding named integer values.
#[derive(Debug, PartialEq)]
pub struct ControllerSignal {
    /// Map of input name to its current integer state.
    pub values: HashMap<String, i32>,
}

impl ControllerSignal {
    /// Initialize the signal storage dictionary.
    pub fn new() -> Self {
        Self {
            values: HashMap::new(),
        }
    }

    /// Initialize the signal storage dictionary with pre-populated values.
    pub fn with_values(map: HashMap<String, i32>) -> Self {
        Self { values: map }
    }

    /// Update the cached value for a specific input.
    pub fn set_value(&mut self, name: &str, value: i32) {
        self.values.insert(name.to_string(), value);
    }

    /// Return a cached value or None if the key is absent.
    pub fn get_value(&self, name: &str) -> Option<i32> {
        self.values.get(name).copied()
    }
}

impl Data for ControllerSignal {
    /// Return the raw values dictionary as a JSON object.
    fn get_data(&self) -> Value {
        let map: serde_json::Map<String, Value> = self
            .values
            .iter()
            .map(|(k, v)| (k.clone(), json!(v)))
            .collect();
        Value::Object(map)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_set_and_get_value() {
        let mut signal = ControllerSignal::new();
        signal.set_value("throttle", 50);

        assert_eq!(signal.get_value("throttle"), Some(50));
    }

    #[test]
    fn test_get_value_returns_none_for_missing_key() {
        let signal = ControllerSignal::new();

        assert_eq!(signal.get_value("nonexistent"), None);
    }

    #[test]
    fn test_init_with_start_values() {
        let map = [("a".to_string(), 1), ("b".to_string(), 2)].into_iter().collect();
        let signal = ControllerSignal::with_values(map);

        assert_eq!(signal.get_value("a"), Some(1));
        assert_eq!(signal.get_value("b"), Some(2));
    }

    #[test]
    fn test_get_data_returns_values_dict() {
        let map = [("x".to_string(), 10)].into_iter().collect();
        let signal = ControllerSignal::with_values(map);

        assert_eq!(signal.get_data(), json!({"x": 10}));
    }

    #[test]
    fn test_equality_between_signals() {
        let a = ControllerSignal::with_values([("x".to_string(), 1)].into_iter().collect());
        let b = ControllerSignal::with_values([("x".to_string(), 1)].into_iter().collect());
        let c = ControllerSignal::with_values([("x".to_string(), 2)].into_iter().collect());

        assert_eq!(a, b);
        assert_ne!(a, c);
    }
}
