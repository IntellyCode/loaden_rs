//! Hardware gamepad implementation backed by the `gilrs` crate.
//!
//! Enabled via the `hardware-gamepad` Cargo feature.  Translates gilrs
//! events (which use type-safe enums) back to Linux evdev-style code strings
//! so that downstream `Button` structs can compare against the config.json
//! values unchanged.

#![cfg(not(feature = "simulate"))]

use std::sync::Mutex;

use gilrs::{Axis, Button, EventType};

use crate::hardware::modules::inputs::{Gamepad, UnpluggedError};
use crate::input::Event;

// ---------------------------------------------------------------------------
// evdev code mapping
// ---------------------------------------------------------------------------

/// Convert a gilrs event to an evdev-style `Event`.
///
/// Returns `None` for event kinds that have no evdev equivalent (e.g.
/// `Connected`, `Disconnected`, unmapped axes/buttons).
///
/// # Axis scaling
/// gilrs reports axis values in `-1.0..=1.0`.  The Python `inputs` library
/// emits 0..=255 for 8-bit Xbox sticks (config min=0, max=255, default=127),
/// so we scale: `state = ((value + 1.0) * 127.5).round() as i32`.
///
/// # Button state
/// gilrs fires `ButtonPressed` / `ButtonReleased` events with a `value`
/// field (1.0 / 0.0).  We map these to `state: 1` / `state: 0`.
pub fn gilrs_event_to_evdev(ev: &gilrs::Event) -> Option<Event> {
    let (code, state) = match ev.event {
        // Axes
        EventType::AxisChanged(axis, value, _) => {
            let (code, value) = match axis {
                Axis::LeftStickX => ("ABS_X", value),
                // Y axes: gilrs emits +1 for stick UP, but evdev's native convention
                // is 0 for UP / 255 for DOWN. Negate so downstream `inverted: true`
                // in config.json gives the expected "push up = go forward" behavior.
                Axis::LeftStickY => ("ABS_Y", -value),
                Axis::RightStickX => ("ABS_RX", value),
                Axis::RightStickY => ("ABS_RY", -value),
                Axis::LeftZ => ("ABS_Z", value),
                Axis::RightZ => ("ABS_RZ", value),
                _ => return None,
            };
            let state = ((value + 1.0) * 127.5).round() as i32;
            (code, state)
        }

        // Buttons
        EventType::ButtonPressed(button, _) => {
            let code = btn_to_evdev(button)?;
            (code, 1_i32)
        }
        EventType::ButtonReleased(button, _) => {
            let code = btn_to_evdev(button)?;
            (code, 0_i32)
        }

        // Ignore all other event kinds
        _ => return None,
    };

    Some(Event {
        code: code.to_owned(),
        state,
    })
}

fn btn_to_evdev(button: Button) -> Option<&'static str> {
    let code = match button {
        Button::East => "BTN_EAST",
        Button::South => "BTN_SOUTH",
        Button::North => "BTN_NORTH",
        Button::West => "BTN_WEST",
        Button::LeftThumb => "BTN_THUMBL",
        Button::RightThumb => "BTN_THUMBR",
        Button::LeftTrigger => "BTN_TL",
        Button::RightTrigger => "BTN_TR",
        Button::Start => "BTN_START",
        Button::Select => "BTN_SELECT",
        Button::Mode => "BTN_MODE",
        Button::DPadUp => "BTN_DPAD_UP",
        Button::DPadDown => "BTN_DPAD_DOWN",
        Button::DPadLeft => "BTN_DPAD_LEFT",
        Button::DPadRight => "BTN_DPAD_RIGHT",
        _ => return None,
    };
    Some(code)
}

// ---------------------------------------------------------------------------
// GilrsGamepad
// ---------------------------------------------------------------------------

/// Hardware gamepad implementation using the `gilrs` cross-platform library.
///
/// Picks the first connected gamepad on construction and tracks it by ID for
/// the lifetime of the struct.  Call `GilrsGamepad::new()` after the
/// controller is already plugged in.
///
/// `gilrs::Gilrs` is `Send` but not `Sync` (it contains an `mpsc::Receiver`
/// internally).  We wrap it in a `Mutex` so that `GilrsGamepad` satisfies
/// the `Send + Sync` bound required by the `Gamepad` trait.  `read` takes
/// `&mut self`, so in practice only one thread ever calls through the mutex.
pub struct GilrsGamepad {
    gilrs: Mutex<gilrs::Gilrs>,
    active_gamepad_id: Option<gilrs::GamepadId>,
}

impl GilrsGamepad {
    /// Construct a new `GilrsGamepad`, returning `Err(UnpluggedError)` if no
    /// gamepad is currently connected or if gilrs fails to initialise.
    ///
    /// # Errors
    /// Returns `UnpluggedError` when gilrs cannot initialise or no gamepad
    /// is detected at construction time.
    pub fn new() -> Result<Self, UnpluggedError> {
        let gilrs = gilrs::Gilrs::new().map_err(|_| UnpluggedError)?;
        let active_gamepad_id = gilrs.gamepads().next().map(|(id, _)| id);
        if active_gamepad_id.is_none() {
            return Err(UnpluggedError);
        }
        Ok(Self {
            gilrs: Mutex::new(gilrs),
            active_gamepad_id,
        })
    }
}

impl Gamepad for GilrsGamepad {
    /// Drain all pending gilrs events for the tracked gamepad and translate
    /// them to evdev-style `Event`s.
    ///
    /// Events from other gamepads (if any are connected) are silently dropped.
    ///
    /// # Errors
    /// Returns `Err(UnpluggedError)` if the internal mutex has been poisoned,
    /// which should never occur under normal usage.
    fn read(&mut self) -> Result<Vec<Event>, UnpluggedError> {
        let mut gilrs = self.gilrs.lock().map_err(|_| UnpluggedError)?;
        let mut events = Vec::new();
        while let Some(ev) = gilrs.next_event() {
            // Only accept events from the gamepad we latched onto at startup.
            if Some(ev.id) != self.active_gamepad_id {
                continue;
            }
            if let Some(translated) = gilrs_event_to_evdev(&ev) {
                events.push(translated);
            }
        }
        Ok(events)
    }
}
