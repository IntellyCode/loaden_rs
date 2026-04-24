//! `ManualRobot` — controller-driven teleoperation runtime.
//!
//! Mirrors `robot/runtime/manual.py`.
//!
//! # Design
//!
//! `ManualRobot` owns all operations and their runners directly rather than
//! delegating lifecycle management to a Python-style abstract `BaseRobot`.
//! See `base_robot.rs` for the `BaseRobot` coordinator that it uses under the
//! hood to start/stop runners in the correct order.
//!
//! # Threading
//!
//! Two background threads are started when `run()` is called via `OperationRunner`:
//!   0 — `ControllerOperation` (polls gamepad, publishes `ControllerSignal`)
//!   1 — `BaseDriverOperation`  (drains instruction queue, drives motors)
//!
//! The main thread runs the control loop: read snapshot → plan → execute.
//!
//! # Hardware availability
//!
//! `ControllerOperation::run_loop` blocks on `controller.update()`, which calls
//! `gamepad.read()`.  Without a real gamepad the thread blocks waiting for
//! injected events.  The `run()` loop will therefore hang until a gamepad event
//! is received.  This is expected and documented behaviour for the binary entry
//! point.
//!
//! # Shared instruction queue
//!
//! The `Executor` needs an `Arc<BaseDriverOperation>` in the `Capabilities` map
//! so it can call `put()`.  The `OperationRunner` needs to own a
//! `BaseDriverOperation` value so the worker thread can call `run_loop()`.
//! Both sides share the same `Arc<InstructionQueue>` (and the same
//! `Arc<Mutex<driver>>`), so every `put()` from the executor is visible to
//! the runner's `run_loop`.  See `BaseDriverOperation::new_with_shared_state`.

use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use tracing::{info, warn};

use crate::config::Config;
use crate::hardware::HardwareContext;
use crate::input::{Controller, ControllerSignal};
use crate::instructions::{BaseDriverActions, InstructionQueue};
use crate::motion::drivers::BaseDriver;
use crate::parallel::{
    BaseDriverOperation,
    ControllerOperation,
    OperationRunner,
    Context,
    Capabilities,
};
use crate::planning::ManualPlanner;
use crate::processing::ControllerProcessor;
use crate::runtime::executor::Executor;

// ---------------------------------------------------------------------------
// Gamepad type selection
// ---------------------------------------------------------------------------

/// The concrete gamepad type used at runtime, selected by feature flag.
///
/// In `simulate` mode (default): `FakeGamepad` — no hardware required.
/// In real hardware mode (`--no-default-features`): `GilrsGamepad` via gilrs.
#[cfg(feature = "simulate")]
use crate::hardware::FakeGamepad;
#[cfg(feature = "simulate")]
type RuntimeGamepad = FakeGamepad;

#[cfg(not(feature = "simulate"))]
use crate::hardware::GilrsGamepad;
#[cfg(not(feature = "simulate"))]
type RuntimeGamepad = GilrsGamepad;

/// Construct the runtime gamepad.
fn build_gamepad() -> Arc<Mutex<RuntimeGamepad>> {
    #[cfg(feature = "simulate")]
    {
        Arc::new(Mutex::new(FakeGamepad::new()))
    }
    #[cfg(not(feature = "simulate"))]
    {
        Arc::new(Mutex::new(
            GilrsGamepad::new().expect("No gamepad detected — connect a gamepad and retry"),
        ))
    }
}

// ---------------------------------------------------------------------------
// ManualRobot
// ---------------------------------------------------------------------------

/// Wires controller and driver operations for manual teleoperation.
pub struct ManualRobot {
    config: Arc<Config>,
    /// Shared context handle — accessible after the `controller_op` is moved into its runner.
    context: Arc<Context<ControllerSignal>>,
    /// Holds the `ControllerOperation` until `run()` moves it into the runner.
    controller_op: Option<ControllerOperation<RuntimeGamepad>>,
    /// Holds the runner-side `BaseDriverOperation` until `run()` moves it.
    driver_op_for_runner: Option<BaseDriverOperation>,
    executor: Executor,
    planner: ManualPlanner,
    controller_runner: OperationRunner,
    driver_runner: OperationRunner,
}

impl ManualRobot {
    /// Construct a `ManualRobot` from the given config.
    ///
    /// Operations are numbered to mirror the Python `__init__`:
    ///   - `ControllerOperation` → ID `"0"`
    ///   - `BaseDriverOperation` → ID `"2"` (`SensorOperation` would be `"1"`)
    ///
    /// # Panics
    /// Panics if the `Controller` cannot be built from config (e.g. missing
    /// button entries), or if the `BaseDriver` cannot initialise motors.
    #[must_use]
    pub fn new(config: Config) -> Self {
        let config = Arc::new(config);

        // Hardware context
        let hw = Arc::new(HardwareContext::new());

        // --- ControllerOperation ---
        let gamepad = build_gamepad();
        let controller = Controller::new(&config, Arc::clone(&gamepad))
            .expect("ManualRobot: failed to build Controller");
        let processor = ControllerProcessor::new(Arc::clone(&config));
        let controller_op = ControllerOperation::new(controller, processor);
        // Copy the context handle BEFORE moving controller_op into the runner.
        let context = Arc::clone(&controller_op.context);

        // --- BaseDriverOperation (shared state) ---
        //
        // We need two handles to "the same" operation:
        //   (A) `Arc<BaseDriverOperation>` in Capabilities — used by the Executor
        //       to push instructions via `InputSink::put`.
        //   (B) A `BaseDriverOperation` value moved into the OperationRunner —
        //       used by the worker thread to drain the queue and drive motors.
        //
        // Both (A) and (B) share the same `Arc<InstructionQueue>` and
        // `Arc<Mutex<driver>>`, so a `put()` on (A) is immediately visible
        // to `run_loop()` in (B).
        let base_driver = BaseDriver::new(&config, Arc::clone(&hw))
            .expect("ManualRobot: failed to build BaseDriver");
        let shared_driver: Arc<Mutex<Box<dyn BaseDriverActions + Send>>> =
            Arc::new(Mutex::new(Box::new(base_driver)));
        let shared_queue = Arc::new(InstructionQueue::new(1));

        // (A) — capabilities entry.
        let driver_for_caps = Arc::new(BaseDriverOperation::new_with_shared_state(
            Arc::clone(&shared_driver),
            Arc::clone(&shared_queue),
            "BaseDriverOperation",
        ));

        // (B) — runner entry.
        let driver_for_runner = BaseDriverOperation::new_with_shared_state(
            Arc::clone(&shared_driver),
            Arc::clone(&shared_queue),
            "BaseDriverOperation",
        );

        // Capabilities map and executor.
        let base_op_id = "2".to_string();
        let mut capabilities = Capabilities::new();
        capabilities.insert(base_op_id.clone(), driver_for_caps);
        let executor = Executor::new(capabilities);
        let planner = ManualPlanner::new(base_op_id);

        // Build OperationRunners (operations moved in on first run()).
        let controller_runner = OperationRunner::new(
            "ControllerOperation".to_string(),
            Duration::from_millis(1),
            false,
        );
        let driver_runner = OperationRunner::new(
            "BaseDriverOperation".to_string(),
            Duration::from_millis(10),
            true,
        );

        Self {
            config,
            context,
            controller_op: Some(controller_op),
            driver_op_for_runner: Some(driver_for_runner),
            executor,
            planner,
            controller_runner,
            driver_runner,
        }
    }

    /// Start all operations and run the manual control loop.
    ///
    /// The loop exits when:
    ///   - The `b_button` in the controller snapshot is truthy (user requested stop), OR
    ///   - The controller operation thread signals a stop (gamepad error / unplugged).
    ///
    /// # Panics
    ///
    /// Panics if called a second time (operations are consumed on first call).
    pub fn run(&mut self) {
        info!("ManualRobot: starting operations");

        // Move operations into their runners (consumes the Options).
        let ctrl_op = self.controller_op.take()
            .expect("ManualRobot::run called twice (controller_op already moved)");
        let driver_op = self.driver_op_for_runner.take()
            .expect("ManualRobot::run called twice (driver_op already moved)");

        self.controller_runner.start(ctrl_op);
        self.driver_runner.start(driver_op);

        info!("ManualRobot running");

        let sleep_dur = Duration::from_secs_f64(self.config.sleep_time());

        loop {
            let Ok(snapshot) = self.context.read() else {
                // Context not yet written — wait briefly and retry.
                thread::sleep(Duration::from_millis(1));
                continue;
            };

            // b_button non-zero → exit.
            if snapshot.get_value("b_button").is_some_and(|v| v != 0.0) {
                info!("ManualRobot: b_button pressed, stopping");
                break;
            }

            let intent = self.planner.step(&snapshot.values);
            if let Err(e) = self.executor.execute(intent) {
                warn!(error = %e, "ManualRobot: executor error");
            }

            if sleep_dur > Duration::ZERO {
                thread::sleep(sleep_dur);
            }
        }

        // Stop both runners in reverse order (driver first, then controller).
        self.driver_runner.request_stop();
        self.controller_runner.request_stop();
        self.driver_runner.join(Some(Duration::from_secs(5)));
        self.controller_runner.join(Some(Duration::from_secs(5)));

        info!("ManualRobot shutdown complete");
    }
}
