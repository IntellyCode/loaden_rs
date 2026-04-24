use std::collections::HashMap;

use serde_json::{json, Value};

use crate::utils::Data;

/// Simple controller signal snapshot holding named optional floating-point values.
///
/// `None` for a key means "signal present but value unknown / filtered out".
/// A key absent from the map means the signal was not received at all.
#[derive(Debug, Clone, PartialEq)]
pub struct ControllerSignal {
    /// Map of input name to its current optional state.
    pub values: HashMap<String, Option<f64>>,
}

impl Default for ControllerSignal {
    fn default() -> Self {
        Self::new()
    }
}

impl ControllerSignal {
    /// Initialize the signal storage dictionary.
    #[must_use]
    pub fn new() -> Self {
        Self {
            values: HashMap::new(),
        }
    }

    /// Initialize the signal storage dictionary with pre-populated values.
    #[must_use]
    pub fn with_values(map: HashMap<String, Option<f64>>) -> Self {
        Self { values: map }
    }

    /// Update the cached value for a specific input.
    pub fn set_value(&mut self, name: &str, value: Option<f64>) {
        self.values.insert(name.to_string(), value);
    }

    /// Convenience setter: wraps an integer as `Some(value as f64)`.
    pub fn set_int(&mut self, name: &str, value: i32) {
        self.values.insert(name.to_string(), Some(f64::from(value)));
    }

    /// Return a cached value, or `None` if the key is absent or its value is `None`.
    #[must_use]
    pub fn get_value(&self, name: &str) -> Option<f64> {
        self.values.get(name).copied().flatten()
    }

    /// Return `true` if the key is present in the map (regardless of whether its value is `None`).
    #[must_use]
    pub fn has_key(&self, name: &str) -> bool {
        self.values.contains_key(name)
    }
}

impl Data for ControllerSignal {
    /// Return the raw values dictionary as a JSON object.
    /// `None` values serialize as JSON `null`.
    fn get_data(&self) -> Value {
        let map: serde_json::Map<String, Value> = self
            .values
            .iter()
            .map(|(k, v)| {
                let json_val = match v {
                    Some(f) => json!(f),
                    None => Value::Null,
                };
                (k.clone(), json_val)
            })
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
        signal.set_int("throttle", 50);

        assert_eq!(signal.get_value("throttle"), Some(50.0));
    }

    #[test]
    fn test_get_value_returns_none_for_missing_key() {
        let signal = ControllerSignal::new();

        assert_eq!(signal.get_value("nonexistent"), None);
    }

    #[test]
    fn test_init_with_start_values() {
        let map = [
            ("a".to_string(), Some(1.0_f64)),
            ("b".to_string(), Some(2.0_f64)),
        ]
        .into_iter()
        .collect();
        let signal = ControllerSignal::with_values(map);

        assert_eq!(signal.get_value("a"), Some(1.0));
        assert_eq!(signal.get_value("b"), Some(2.0));
    }

    #[test]
    fn test_get_data_returns_values_dict() {
        let map = [("x".to_string(), Some(10.0_f64))].into_iter().collect();
        let signal = ControllerSignal::with_values(map);

        assert_eq!(signal.get_data(), json!({"x": 10.0}));
    }

    #[test]
    fn test_equality_between_signals() {
        let a = ControllerSignal::with_values(
            [("x".to_string(), Some(1.0_f64))].into_iter().collect(),
        );
        let b = ControllerSignal::with_values(
            [("x".to_string(), Some(1.0_f64))].into_iter().collect(),
        );
        let c = ControllerSignal::with_values(
            [("x".to_string(), Some(2.0_f64))].into_iter().collect(),
        );

        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn test_none_value_serializes_as_null() {
        let map = [("x".to_string(), None)].into_iter().collect();
        let signal = ControllerSignal::with_values(map);

        assert_eq!(signal.get_data(), json!({"x": null}));
    }

    #[test]
    fn test_has_key_present_and_absent() {
        let mut signal = ControllerSignal::new();
        signal.set_value("present", None);

        assert!(signal.has_key("present"));
        assert!(!signal.has_key("absent"));
        // get_value returns None for a None-valued key
        assert_eq!(signal.get_value("present"), None);
    }
}
