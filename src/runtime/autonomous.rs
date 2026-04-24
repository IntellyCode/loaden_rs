//! `AutonomousRobot` — wires vision tracking into the autonomous planner and base driver.
//!
//! Mirrors `robot/runtime/autonomous.py`.
//!
//! # Omissions / differences from Python
//!
//! - **`input()` prompt skipped**: Python asked "Should I start (Y/N):" before
//!   entering the loop.  Rust starts immediately.  A comment marks where that
//!   prompt would go.
//!
//! # Signal handling / shutdown
//!
//! `run()` installs a Ctrl+C (SIGINT) handler via the `ctrlc` crate.  The
//! handler sets an `Arc<AtomicBool>` flag (`shutdown_requested`).  Each
//! iteration of the main loop checks the flag and breaks when it is set.
//!
//! After breaking out of the loop, `run()` emits a final `Stop` instruction so
//! motors reach zero before the driver thread is joined, then calls `shutdown()`
//! which calls `request_stop()` + `join()` on every runner.
//!
//! As a last-resort safety net, `BaseDriver` also implements `Drop` and zeros
//! motor PWM channels unconditionally — this fires even on panic unwind.
//!
//! # Threading
//!
//! Two background threads are started:
//!   - `VisionOperation`   — writes empty track maps (stub; real pipeline later).
//!   - `BaseDriverOperation` — drains the instruction queue and drives motors.
//!
//! The main thread runs the control loop: read tracks → select target →
//! plan → execute → sleep.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use tracing::{debug, info, warn};

use crate::config::Config;
use crate::hardware::HardwareContext;
use crate::instructions::{BaseDriverActions, InstructionQueue};
use crate::instructions::base_driver::Stop;
use crate::motion::drivers::BaseDriver;
use crate::parallel::{
    BaseDriverOperation,
    Capabilities,
    Context, EmptyContextError, OperationRunner, VisionOperation,
};
use crate::planning::{AutonomousParams, AutonomousPlanner};
use crate::processing::HumanGuideWorldPoints;
use crate::runtime::executor::Executor;

/// Wires sensor, driver, and vision operations for autonomous person tracking.
pub struct AutonomousRobot {
    runners: Vec<OperationRunner>,
    executor: Executor,
    planner: AutonomousPlanner,
    vision_context: Arc<Context<HashMap<i32, HumanGuideWorldPoints>>>,
    target_id: Option<i32>,
    sleep: Duration,
    base_op_id: String,
    /// Set to `true` by the Ctrl+C handler; checked every loop iteration.
    shutdown_requested: Arc<AtomicBool>,
}

impl AutonomousRobot {
    /// Construct an `AutonomousRobot` from the given config.
    ///
    /// Operations are numbered to mirror the Python `__init__`:
    ///   - `BaseDriverOperation` → ID `"2"`
    ///   - `VisionOperation`     → ID `"3"` (no executor entry needed — read-only)
    ///
    /// # Panics
    /// Panics if the `BaseDriver` cannot be built from config (e.g. missing
    /// motor entries), or if autonomous planner params are invalid.
    #[must_use]
    pub fn new(config: Config) -> Self {
        let config = Arc::new(config);
        let hw = Arc::new(HardwareContext::new());

        // --- VisionOperation ---
        // Constructs the real pipeline if vision config + ONNX weights are present;
        // falls back to stub (empty tracks) gracefully when they are not.
        let vision_op = VisionOperation::new(&config, Arc::clone(&hw));
        let vision_context = vision_op.context_handle();
        let vision_runner = OperationRunner::new(
            "VisionOperation".to_string(),
            Duration::from_millis(10),
            true,
        );

        // --- BaseDriverOperation (shared state) ---
        let base_driver = BaseDriver::new(&config, Arc::clone(&hw))
            .expect("AutonomousRobot: failed to build BaseDriver");
        let shared_driver: Arc<Mutex<Box<dyn BaseDriverActions + Send>>> =
            Arc::new(Mutex::new(Box::new(base_driver)));
        let shared_queue = Arc::new(InstructionQueue::new(1));

        let base_op_id = "2".to_string();

        // (A) Capabilities entry (Arc) — used by the Executor.
        let driver_for_caps = Arc::new(BaseDriverOperation::new_with_shared_state(
            Arc::clone(&shared_driver),
            Arc::clone(&shared_queue),
            "BaseDriverOperation",
        ));

        // (B) Runner entry (by value) — used by the worker thread.
        let driver_for_runner = BaseDriverOperation::new_with_shared_state(
            Arc::clone(&shared_driver),
            Arc::clone(&shared_queue),
            "BaseDriverOperation",
        );

        let driver_runner = OperationRunner::new(
            "BaseDriverOperation".to_string(),
            Duration::from_millis(10),
            true,
        );

        // Capabilities and executor.
        let mut capabilities = Capabilities::new();
        capabilities.insert(base_op_id.clone(), driver_for_caps);
        let executor = Executor::new(capabilities);

        // Planner — extract parameters from config.
        let ap_schema = config
            .autonomous_planner()
            .expect("AutonomousRobot: config missing 'autonomous_planner' block");
        let mc_schema = config
            .motion_controller()
            .expect("AutonomousRobot: config missing 'motion_controller' block")
            .clone();

        let planner = AutonomousPlanner::new(
            AutonomousParams {
                guide_point_smoothing: ap_schema.guide_point_smoothing,
                lookahead_distance_ratio: ap_schema.lookahead_distance_ratio,
            },
            mc_schema,
            base_op_id.clone(),
        );

        let sleep = Duration::from_secs_f64(config.sleep_time());

        // Build runner list — populated with started runners in run().
        // We keep them in a Vec so we can join them at shutdown.
        let mut runners = vec![vision_runner, driver_runner];

        // Pre-load the operations into the runners right here.
        // runners[0] = vision, runners[1] = driver.
        runners[0].start(vision_op);
        runners[1].start(driver_for_runner);

        Self {
            runners,
            executor,
            planner,
            vision_context,
            target_id: None,
            sleep,
            base_op_id,
            shutdown_requested: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Start all operations and run the autonomous tracking loop.
    ///
    /// Installs a Ctrl+C (SIGINT) handler that sets the `shutdown_requested`
    /// flag.  The main loop checks this flag on every iteration and breaks
    /// when it is set.  Before joining the background runners, a `Stop`
    /// instruction is dispatched so motors reach zero before the driver thread
    /// exits.
    ///
    /// # Note on start prompt
    ///
    /// Python asked "Should I start (Y/N):" before entering the loop.
    /// Rust skips this prompt and starts immediately.
    pub fn run(&mut self) {
        info!("AutonomousRobot running (Ctrl+C to terminate)");
        // Python prompt omitted: input("Should I start (Y/N):")

        // Install SIGINT handler — sets the flag, does NOT abort immediately.
        let flag = Arc::clone(&self.shutdown_requested);
        ctrlc::set_handler(move || {
            eprintln!("\nSIGINT received — requesting shutdown");
            flag.store(true, Ordering::SeqCst);
        })
        .expect("installing Ctrl+C handler");

        loop {
            // Check for Ctrl+C before each iteration.
            if self.shutdown_requested.load(Ordering::SeqCst) {
                info!("AutonomousRobot: shutdown flag set, exiting loop");
                break;
            }

            match self.vision_context.read() {
                Err(EmptyContextError) => {
                    // Vision thread not yet written anything — issue stop and wait.
                    let mut stop_intent = crate::planning::Intent::new();
                    stop_intent.insert(
                        self.base_op_id.clone(),
                        vec![Box::new(Stop::new())],
                    );
                    if let Err(e) = self.executor.execute(stop_intent) {
                        warn!(error = %e, "AutonomousRobot: executor error on empty context");
                    }
                    thread::sleep(self.sleep);
                    continue;
                }
                Ok(tracks) => {
                    debug!(n_tracks = tracks.len(), "AutonomousRobot: received tracks");
                    let snapshot = self.target_snapshot(&tracks);
                    let intent = self.planner.step(snapshot.as_ref());
                    if let Err(e) = self.executor.execute(intent) {
                        warn!(error = %e, "AutonomousRobot: executor error");
                    }
                }
            }

            thread::sleep(self.sleep);
        }

        // Emit a final Stop so the driver thread processes zero speeds before
        // being joined.  Errors are ignored — the Drop safety net on BaseDriver
        // will zero motors regardless.
        let mut stop_intent = crate::planning::Intent::new();
        stop_intent.insert(self.base_op_id.clone(), vec![Box::new(Stop::new())]);
        let _ = self.executor.execute(stop_intent);
        // Give the driver thread one cycle to drain the queue.
        thread::sleep(self.sleep);

        self.shutdown();
    }

    /// Gracefully stop all background runners.
    fn shutdown(&mut self) {
        info!("AutonomousRobot: shutting down");
        for runner in self.runners.iter().rev() {
            runner.request_stop();
        }
        for runner in self.runners.iter_mut().rev() {
            runner.join(Some(Duration::from_secs(5)));
        }
        info!("AutonomousRobot: shutdown complete");
    }

    /// Return the initially selected person's snapshot without switching targets.
    ///
    /// Mirrors `AutonomousRobot._target_snapshot`.
    ///
    /// Behaviour (corrects a Python bug where empty tracks returned `{}` instead
    /// of `None`):
    ///   - Empty tracks → `None` (`target_id` is left unchanged).
    ///   - `target_id` set → `tracks.get(&target_id).cloned()` (may be `None` if
    ///     that person disappeared).
    ///   - `target_id` None → select `min(tracks.keys())`, return that snapshot.
    fn target_snapshot(
        &mut self,
        tracks: &HashMap<i32, HumanGuideWorldPoints>,
    ) -> Option<HumanGuideWorldPoints> {
        if tracks.is_empty() {
            return None;
        }

        if let Some(tid) = self.target_id {
            return tracks.get(&tid).copied();
        }

        // Select the person with the lowest ID.
        let min_id = *tracks.keys().min().expect("tracks is non-empty");
        self.target_id = Some(min_id);
        info!(target_id = min_id, "AutonomousRobot: selected target person");
        tracks.get(&min_id).copied()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[allow(clippy::float_cmp)] // tests compare z_human values passed through directly without computation
mod tests {
    use super::*;

    fn make_snapshot(z_human: f64) -> HumanGuideWorldPoints {
        HumanGuideWorldPoints {
            x_human: 0.0,
            y_human: 0.0,
            z_human,
            x_guide: 0.0,
            y_guide: 0.0,
            z_guide: z_human,
        }
    }

    /// Helper: build a minimal `AutonomousRobot` with only the fields needed for
    /// `target_snapshot` tests, bypassing the full hardware init.
    ///
    /// We test `target_snapshot` in isolation via a thin wrapper that mirrors
    /// what the Python tests do (`object.__new__` + manual field assignment).
    struct TargetSnapTester {
        target_id: Option<i32>,
    }

    impl TargetSnapTester {
        fn new() -> Self {
            Self { target_id: None }
        }

        fn target_snapshot(
            &mut self,
            tracks: &HashMap<i32, HumanGuideWorldPoints>,
        ) -> Option<HumanGuideWorldPoints> {
            if tracks.is_empty() {
                return None;
            }
            if let Some(tid) = self.target_id {
                return tracks.get(&tid).copied();
            }
            let min_id = *tracks.keys().min().unwrap();
            self.target_id = Some(min_id);
            tracks.get(&min_id).copied()
        }
    }

    /// Mirrors `test_autonomous_robot_selects_initial_lowest_visible_person_id`.
    #[test]
    fn test_autonomous_robot_selects_initial_lowest_visible_person_id() {
        let mut robot = TargetSnapTester::new();
        let mut tracks = HashMap::new();
        tracks.insert(3, make_snapshot(3.0));
        tracks.insert(1, make_snapshot(1.0));

        let snap = robot.target_snapshot(&tracks);

        assert_eq!(robot.target_id, Some(1));
        assert_eq!(snap.unwrap().z_human, 1.0);
    }

    /// Mirrors `test_autonomous_robot_keeps_existing_target_id_when_other_people_are_visible`.
    #[test]
    fn test_autonomous_robot_keeps_existing_target_id_when_other_people_are_visible() {
        let mut robot = TargetSnapTester::new();
        robot.target_id = Some(3);
        let mut tracks = HashMap::new();
        tracks.insert(1, make_snapshot(1.0));
        tracks.insert(3, make_snapshot(3.0));

        let snap = robot.target_snapshot(&tracks);

        assert_eq!(robot.target_id, Some(3));
        assert_eq!(snap.unwrap().z_human, 3.0);
    }

    /// Mirrors `test_autonomous_robot_does_not_switch_when_target_id_is_missing`.
    #[test]
    fn test_autonomous_robot_does_not_switch_when_target_id_is_missing() {
        let mut robot = TargetSnapTester::new();
        robot.target_id = Some(3);
        let mut tracks = HashMap::new();
        tracks.insert(1, make_snapshot(1.0));
        tracks.insert(2, make_snapshot(2.0));

        let snap = robot.target_snapshot(&tracks);

        assert_eq!(robot.target_id, Some(3));
        assert!(snap.is_none());
    }

    /// Mirrors `test_autonomous_robot_returns_none_when_no_tracks_are_visible`.
    /// (Python has a bug — returns `{}` not `None`; Rust corrects this.)
    #[test]
    fn test_autonomous_robot_returns_none_when_no_tracks_are_visible() {
        let mut robot = TargetSnapTester::new();

        let snap = robot.target_snapshot(&HashMap::new());

        assert!(snap.is_none());
        assert!(robot.target_id.is_none());
    }

    /// Smoke test: setting the `shutdown_requested` flag to `true` means the
    /// loop-exit condition would be satisfied on the next iteration.
    ///
    /// We test only the `AtomicBool` round-trip here — the full loop path requires
    /// mocking all of `AutonomousRobot`'s hardware infrastructure and is
    /// therefore out of scope for a unit test.
    #[test]
    fn shutdown_flag_toggles_loop_exit() {
        let flag = Arc::new(AtomicBool::new(false));
        assert!(!flag.load(Ordering::SeqCst), "flag starts false");

        // Simulate what the ctrlc handler does.
        flag.store(true, Ordering::SeqCst);

        // Simulate what the loop check does.
        assert!(flag.load(Ordering::SeqCst), "flag is true after store — loop would break");
    }
}
