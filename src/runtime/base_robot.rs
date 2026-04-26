//! `BaseRobot` — coordinator for a collection of `OperationRunner`s.

use std::time::Duration;

use tracing::info;

use crate::parallel::OperationRunner;

/// Coordinates the lifecycle of a set of `OperationRunner`s.
pub struct BaseRobot {
    runners: Vec<OperationRunner>,
}

impl BaseRobot {
    /// Construct a `BaseRobot` with no runners.
    #[must_use]
    pub fn new() -> Self {
        Self { runners: Vec::new() }
    }

    /// Add a runner; started and stopped in insertion order (stop: reverse).
    pub fn add_runner(&mut self, runner: OperationRunner) {
        self.runners.push(runner);
    }

    /// Wrap `op` in a new `OperationRunner` and add it.
    ///
    /// `slow = true` inserts a 10 ms sleep between loop iterations.
    pub fn register<O: crate::parallel::Operation>(
        &mut self,
        op: O,
        name: impl Into<String>,
        slow: bool,
    ) {
        let sleep = if slow { Duration::from_millis(10) } else { Duration::from_millis(1) };
        let mut runner = OperationRunner::new(name.into(), sleep, slow);
        runner.start(op);
        self.runners.push(runner);
    }

    /// No-op: `register()` already starts; exists for callers using `add_runner`.
    pub fn start_all(&mut self) {
        info!("BaseRobot: starting all runners");
    }

    /// Stop all runners in reverse insertion order, then join each.
    pub fn stop_all(&mut self) {
        info!("BaseRobot: stopping all runners");
        for runner in self.runners.iter().rev() {
            runner.request_stop();
        }
        for runner in self.runners.iter_mut().rev() {
            runner.join(Some(Duration::from_secs(5)));
        }
    }
}

impl Default for BaseRobot {
    fn default() -> Self {
        Self::new()
    }
}
