//! Hardware gamepad implementation backed by the `gilrs` crate.
//!
//! Translates gilrs events (type-safe enums) to Linux evdev-style code strings
//! so downstream `Button` structs can compare against config.json values unchanged.

#![cfg(not(feature = "simulate"))]

use std::sync::Mutex;

use gilrs::{Axis, Button, EventType};

use crate::hardware::modules::inputs::{Gamepad, UnpluggedError};
use crate::input::Event;

/// Convert a gilrs event to an evdev-style `Event`; returns `None` for unmapped kinds.
///
/// Axis scaling: gilrs reports `-1.0..=1.0`; we scale to 0..=255 with
/// `state = ((value + 1.0) * 127.5).round() as i32`.
/// Y axes are negated so "push up = lower raw value" matches the evdev convention.
pub fn gilrs_event_to_evdev(ev: &gilrs::Event) -> Option<Event> {
    let (code, state) = match ev.event {
        EventType::AxisChanged(axis, value, _) => {
            let (code, value) = match axis {
                Axis::LeftStickX => ("ABS_X", value),
                Axis::LeftStickY => ("ABS_Y", -value),
                Axis::RightStickX => ("ABS_RX", value),
                Axis::RightStickY => ("ABS_RY", -value),
                Axis::LeftZ => ("ABS_Z", value),
                Axis::RightZ => ("ABS_RZ", value),
                _ => return None,
            };
            (code, ((value + 1.0) * 127.5).round() as i32)
        }
        EventType::ButtonPressed(button, _) => (btn_to_evdev(button)?, 1_i32),
        EventType::ButtonReleased(button, _) => (btn_to_evdev(button)?, 0_i32),
        _ => return None,
    };

    Some(Event { code: code.to_owned(), state })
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

/// Hardware gamepad using the `gilrs` cross-platform library.
///
/// Picks the first connected gamepad on construction and tracks it by ID.
/// Wrapped in a `Mutex` so `GilrsGamepad` satisfies `Send + Sync`.
pub struct GilrsGamepad {
    gilrs: Mutex<gilrs::Gilrs>,
    active_gamepad_id: Option<gilrs::GamepadId>,
}

impl GilrsGamepad {
    /// Construct a new `GilrsGamepad`. Returns `Err(UnpluggedError)` if no gamepad is connected.
    ///
    /// # Errors
    /// Returns `UnpluggedError` when gilrs cannot initialise or no gamepad is detected.
    pub fn new() -> Result<Self, UnpluggedError> {
        let gilrs = gilrs::Gilrs::new().map_err(|_| UnpluggedError)?;
        let active_gamepad_id = gilrs.gamepads().next().map(|(id, _)| id);
        if active_gamepad_id.is_none() {
            return Err(UnpluggedError);
        }
        Ok(Self { gilrs: Mutex::new(gilrs), active_gamepad_id })
    }
}

impl Gamepad for GilrsGamepad {
    /// Drain all pending gilrs events for the tracked gamepad and translate to evdev `Event`s.
    ///
    /// # Errors
    /// Returns `Err(UnpluggedError)` if the internal mutex has been poisoned.
    fn read(&mut self) -> Result<Vec<Event>, UnpluggedError> {
        let mut gilrs = self.gilrs.lock().map_err(|_| UnpluggedError)?;
        let mut events = Vec::new();
        while let Some(ev) = gilrs.next_event() {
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
