use super::intent::Intent;

/// Abstract base for all planners.
pub trait BasePlanner {
    /// Compute and return the next Intent.
    fn step(&mut self) -> Intent;
}
