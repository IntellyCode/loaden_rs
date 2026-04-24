//! Gamepad input stub for simulation.
//!
//! Mirrors `robot/hardware/modules/inputs.py`.  In production the `inputs`
//! Python library is swapped in; in Rust we always use the fake/sim path and
//! rely on the caller to inject real hardware later.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use thiserror::Error;

use crate::input::Event;

// ---------------------------------------------------------------------------
// Re-export alias
// ---------------------------------------------------------------------------

/// Local alias for the shared event type.
pub type InputEvent = Event;

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Emitted when a gamepad is disconnected during a read.
#[derive(Debug, Error)]
#[error("gamepad unplugged")]
pub struct UnpluggedError;

// ---------------------------------------------------------------------------
// Gamepad trait
// ---------------------------------------------------------------------------

/// Abstraction over a physical or simulated gamepad.
pub trait Gamepad: Send + Sync {
    /// Drain all pending events from the gamepad.
    ///
    /// # Errors
    /// Returns `Err(UnpluggedError)` when the device has been disconnected.
    fn read(&mut self) -> Result<Vec<Event>, UnpluggedError>;
}

// ---------------------------------------------------------------------------
// FakeGamepad
// ---------------------------------------------------------------------------

/// A simulated gamepad whose event queue can be driven by tests.
pub struct FakeGamepad {
    events: Mutex<VecDeque<Event>>,
}

impl FakeGamepad {
    /// Create an empty fake gamepad.
    #[must_use]
    pub fn new() -> Self {
        Self {
            events: Mutex::new(VecDeque::new()),
        }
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
        let mut queue = self.events.lock().unwrap();
        let events: Vec<Event> = queue.drain(..).collect();
        Ok(events)
    }
}

// ---------------------------------------------------------------------------
// Devices
// ---------------------------------------------------------------------------

/// Container for all connected (or simulated) input devices.
pub struct Devices {
    /// Gamepads accessible by index.
    pub gamepads: Vec<Arc<Mutex<FakeGamepad>>>,
}

// ---------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------

/// Top-level inputs handle — equivalent to the module-level `inputs` singleton
/// in Python.
pub struct Inputs {
    /// Device list for the current session.
    pub devices: Devices,
}

impl Inputs {
    /// Create a simulated `Inputs` instance with a single pre-populated
    /// `FakeGamepad`.
    #[must_use]
    pub fn new_simulated() -> Self {
        let gamepad = Arc::new(Mutex::new(FakeGamepad::new()));
        Self {
            devices: Devices {
                gamepads: vec![gamepad],
            },
        }
    }
}
