use super::intent::Intent;

/// Abstract base for all planners.
///
/// Mirrors `robot/planning/base_planner.py` — the Python `BasePlanner` ABC
/// with a single abstract `step() -> Intent` method.
///
/// `&mut self` is used because concrete planners are stateful (they track
/// their current position in a build sequence, sensor state, etc.).
pub trait BasePlanner {
    /// Compute and return the next Intent.
    fn step(&mut self) -> Intent;
}
