//! Map robot events to LED effects.

use crate::instructions::LedInstr;

/// Translate a high-level event name (`startup`, `target_acquired`, …) into
/// the concrete effect name a `LedStrip` knows how to render.
#[must_use]
pub fn event_to_effect(event: &str) -> Option<&'static str> {
    match event {
        "startup" => Some("boot"),
        "target_acquired" => Some("target_acquired"),
        "target_reacquired" => Some("target_reacquired"),
        "target_lost" => Some("target_lost"),
        "audio_flash" => Some("audio_flash"),
        "shutdown" => Some("off"),
        _ => None,
    }
}

/// Build a `SetEffect` instruction for the event, or `None` if unknown.
#[must_use]
pub fn event_instr(event: &str) -> Option<LedInstr> {
    event_to_effect(event).map(|name| LedInstr::SetEffect { name: name.to_string(), done: false })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_events_map_to_effects() {
        assert_eq!(event_to_effect("startup"), Some("boot"));
        assert_eq!(event_to_effect("target_acquired"), Some("target_acquired"));
        assert_eq!(event_to_effect("target_lost"), Some("target_lost"));
        assert_eq!(event_to_effect("shutdown"), Some("off"));
    }

    #[test]
    fn unknown_event_returns_none() {
        assert_eq!(event_to_effect("nope"), None);
        assert!(event_instr("nope").is_none());
    }
}
