/// Controller event carrying a code and integer state.
pub struct Event {
    /// Event code emitted by the controller.
    pub code: String,
    /// State value carried by this event.
    pub state: i32,
}

/// Represent a single hardware input exposed via the controller.
pub struct Button {
    /// Human-readable button name.
    pub name: String,
    /// Event code emitted by the controller.
    pub code: String,
    default: i32,
    last_value: i32,
    reported_missing: bool,
}

impl Button {
    /// Initialize the controller button helper.
    pub fn new(name: impl Into<String>, code: impl Into<String>, default: i32) -> Self {
        Self {
            name: name.into(),
            code: code.into(),
            default,
            last_value: default,
            reported_missing: false,
        }
    }

    /// Consume the latest event batch and cache the matching value.
    pub fn read<'a>(&mut self, events: impl IntoIterator<Item = &'a Event>) -> i32 {
        for event in events {
            if event.code == self.code {
                self.last_value = event.state;
                self.reported_missing = false;
                return self.last_value;
            }
        }

        if !self.reported_missing {
            tracing::debug!(
                "Event for controller input '{}' (code {}) not present.",
                self.name,
                self.code
            );
            self.reported_missing = true;
        }

        self.last_value
    }

    /// Return true when the button deviates from its default state.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.last_value != self.default
    }

    /// Expose the last cached value without triggering a new read.
    #[must_use]
    pub fn last_value(&self) -> i32 {
        self.last_value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_read_returns_matching_event_state() {
        let mut button = Button::new("throttle", "ABS_X", 127);
        let event = Event { code: "ABS_X".to_string(), state: 200 };

        assert_eq!(button.read([&event]), 200);
    }

    #[test]
    fn test_read_returns_default_when_no_matching_event() {
        let mut button = Button::new("throttle", "ABS_X", 127);
        let event = Event { code: "ABS_Y".to_string(), state: 200 };

        assert_eq!(button.read([&event]), 127);
    }

    #[test]
    fn test_read_caches_last_matching_value() {
        let mut button = Button::new("throttle", "ABS_X", 0);
        let event = Event { code: "ABS_X".to_string(), state: 42 };
        button.read([&event]);

        assert_eq!(button.read(std::iter::empty()), 42);
    }

    #[test]
    fn test_is_active_when_value_deviates_from_default() {
        let mut button = Button::new("trigger", "BTN_EAST", 0);

        assert!(!button.is_active());

        let event = Event { code: "BTN_EAST".to_string(), state: 1 };
        button.read([&event]);

        assert!(button.is_active());
    }

    #[test]
    fn test_last_value_reflects_most_recent_read() {
        let mut button = Button::new("throttle", "ABS_X", 0);

        assert_eq!(button.last_value(), 0);

        let event = Event { code: "ABS_X".to_string(), state: 99 };
        button.read([&event]);

        assert_eq!(button.last_value(), 99);
    }
}
