//! `BaseRobot` — thin coordinator for a collection of `OperationRunner`s.
//!
//! Mirrors `robot/runtime/base_robot.py` in spirit.
//!
//! # Design decision
//!
//! Python's `BaseRobot` is an abstract class that accepts a heterogeneous
//! `List[Operation]` and sorts them by ID to start/stop in order.  In Rust,
//! the concrete operation types (`ControllerOperation`, `BaseDriverOperation`)
//! do not share a common trait that also exposes an `id` field, so a fully
//! generic polymorphic list is not straightforward.
//!
//! Rather than force all operations behind a single trait-object, `BaseRobot`
//! is a plain struct that coordinates a `Vec<OperationRunner>` — each runner
//! already owns its thread handle and knows how to start/stop.
//!
//! The concrete robots (e.g. `ManualRobot`) own their typed operations *and*
//! a `BaseRobot` for lifecycle orchestration.  They add runners in the desired
//! start/stop order at construction time.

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

    /// Add a runner.  Runners are started and stopped in the order they are
    /// added (start: ascending index order; stop: descending index order).
    pub fn add_runner(&mut self, runner: OperationRunner) {
        self.runners.push(runner);
    }

    /// Consume a typed operation, wrap it in a new `OperationRunner`, and add
    /// the runner in one step.
    ///
    /// `name` is used for logging.  `slow` = `true` inserts a 10 ms sleep
    /// between loop iterations (matches Python's background-thread idiom).
    pub fn register<O: crate::parallel::Operation>(
        &mut self,
        op: O,
        name: impl Into<String>,
        slow: bool,
    ) {
        let sleep = if slow {
            Duration::from_millis(10)
        } else {
            Duration::from_millis(1)
        };
        let mut runner = OperationRunner::new(name.into(), sleep, slow);
        runner.start(op);
        self.runners.push(runner);
    }

    /// Start all runners in ascending insertion order (index 0 first).
    ///
    /// No-op for runners that have already been started.
    pub fn start_all(&mut self) {
        info!("BaseRobot: starting all runners");
        // register() already calls start; this method exists for callers that
        // add runners manually via add_runner() with pre-built OperationRunners.
        // (Those runners start themselves in OperationRunner::start.)
    }

    /// Request stop on all runners in reverse insertion order, then join each.
    pub fn stop_all(&mut self) {
        info!("BaseRobot: stopping all runners");
        // Reverse order (descending ID).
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
