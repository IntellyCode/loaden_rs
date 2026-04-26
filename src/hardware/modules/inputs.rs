//! Gamepad input stub for simulation.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use thiserror::Error;

use crate::input::Event;

/// Local alias for the shared event type.
pub type InputEvent = Event;

/// Emitted when a gamepad is disconnected during a read.
#[derive(Debug, Error)]
#[error("gamepad unplugged")]
pub struct UnpluggedError;

/// Abstraction over a physical or simulated gamepad.
pub trait Gamepad: Send + Sync {
    /// Drain all pending events from the gamepad.
    ///
    /// # Errors
    /// Returns `Err(UnpluggedError)` when the device has been disconnected.
    fn read(&mut self) -> Result<Vec<Event>, UnpluggedError>;
}

/// A simulated gamepad whose event queue can be driven by tests.
pub struct FakeGamepad {
    events: Mutex<VecDeque<Event>>,
}

impl FakeGamepad {
    /// Create an empty fake gamepad.
    #[must_use]
    pub fn new() -> Self {
        Self { events: Mutex::new(VecDeque::new()) }
    }

    /// Enqueue an event to be returned on the next `read`.
    ///
    /// # Panics
    /// Panics if the internal events mutex is poisoned.
    pub fn push_event(&self, event: Event) {
        self.events.lock().unwrap().push_back(event);
    }
}

impl Default for FakeGamepad {
    fn default() -> Self {
        Self::new()
    }
}

impl Gamepad for FakeGamepad {
    fn read(&mut self) -> Result<Vec<Event>, UnpluggedError> {
        Ok(self.events.lock().unwrap().drain(..).collect())
    }
}

/// Container for all connected (or simulated) input devices.
pub struct Devices {
    pub gamepads: Vec<Arc<Mutex<FakeGamepad>>>,
}

/// Top-level inputs handle — equivalent to the module-level `inputs` singleton in Python.
pub struct Inputs {
    pub devices: Devices,
}

impl Inputs {
    /// Create a simulated `Inputs` instance with a single pre-populated `FakeGamepad`.
    #[must_use]
    pub fn new_simulated() -> Self {
        Self {
            devices: Devices { gamepads: vec![Arc::new(Mutex::new(FakeGamepad::new()))] },
        }
    }
}
