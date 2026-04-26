//! `ManualRobot` — controller-driven teleoperation runtime.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use tracing::{info, warn};

use crate::config::Config;
use crate::hardware::HardwareContext;
use crate::input::{Controller, ControllerSignal};
use crate::instructions::{BaseDriverActions, InstructionQueue};
use crate::instructions::base_driver::Stop;
use crate::motion::drivers::BaseDriver;
use crate::parallel::{
    BaseDriverOperation, Capabilities, Context, ControllerOperation, OperationRunner,
};
use crate::planning::{Intent, ManualPlanner};
use crate::processing::ControllerProcessor;
use crate::runtime::executor::Executor;

// Feature-gated gamepad selection: FakeGamepad in simulate, GilrsGamepad otherwise.
#[cfg(feature = "simulate")]
use crate::hardware::FakeGamepad;
#[cfg(feature = "simulate")]
type RuntimeGamepad = FakeGamepad;

#[cfg(not(feature = "simulate"))]
use crate::hardware::GilrsGamepad;
#[cfg(not(feature = "simulate"))]
type RuntimeGamepad = GilrsGamepad;

fn build_gamepad() -> Arc<Mutex<RuntimeGamepad>> {
    #[cfg(feature = "simulate")]
    { Arc::new(Mutex::new(FakeGamepad::new())) }
    #[cfg(not(feature = "simulate"))]
    { Arc::new(Mutex::new(GilrsGamepad::new().expect("No gamepad detected — connect a gamepad and retry"))) }
}

/// Wires controller and driver operations for manual teleoperation.
pub struct ManualRobot {
    config: Arc<Config>,
    context: Arc<Context<ControllerSignal>>,
    controller_op: Option<ControllerOperation<RuntimeGamepad>>,
    driver_op_for_runner: Option<BaseDriverOperation>,
    executor: Executor,
    planner: ManualPlanner,
    controller_runner: OperationRunner,
    driver_runner: OperationRunner,
    base_op_id: String,
    shutdown_requested: Arc<AtomicBool>,
}

impl ManualRobot {
    /// Build from config; panics if the `Controller` or `BaseDriver` cannot initialise.
    #[must_use]
    pub fn new(config: Config) -> Self {
        let config = Arc::new(config);
        let hw = Arc::new(HardwareContext::new());

        let gamepad = build_gamepad();
        let controller = Controller::new(&config, Arc::clone(&gamepad))
            .expect("ManualRobot: failed to build Controller");
        let controller_op = ControllerOperation::new(
            controller, ControllerProcessor::new(Arc::clone(&config)),
        );
        let context = Arc::clone(&controller_op.context);

        let base_driver = BaseDriver::new(&config, Arc::clone(&hw))
            .expect("ManualRobot: failed to build BaseDriver");
        let shared_driver: Arc<Mutex<Box<dyn BaseDriverActions + Send>>> =
            Arc::new(Mutex::new(Box::new(base_driver)));
        let shared_queue = Arc::new(InstructionQueue::new(1));

        let base_op_id = "2".to_string();
        let driver_for_caps = Arc::new(BaseDriverOperation::new_with_shared_state(
            Arc::clone(&shared_driver), Arc::clone(&shared_queue), "BaseDriverOperation",
        ));
        let driver_for_runner = BaseDriverOperation::new_with_shared_state(
            Arc::clone(&shared_driver), Arc::clone(&shared_queue), "BaseDriverOperation",
        );

        let mut capabilities = Capabilities::new();
        capabilities.insert(base_op_id.clone(), driver_for_caps);

        Self {
            config,
            context,
            controller_op: Some(controller_op),
            driver_op_for_runner: Some(driver_for_runner),
            executor: Executor::new(capabilities),
            planner: ManualPlanner::new(base_op_id.clone()),
            controller_runner: OperationRunner::new(
                "ControllerOperation".to_string(), Duration::from_millis(1), false,
            ),
            driver_runner: OperationRunner::new(
                "BaseDriverOperation".to_string(), Duration::from_millis(10), true,
            ),
            base_op_id,
            shutdown_requested: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Start all operations and run the manual control loop.
    ///
    /// Loop exits when `b_button` is pressed or Ctrl+C is received.
    ///
    /// # Panics
    /// Panics if called a second time (operations are consumed on first call).
    pub fn run(&mut self) {
        info!("ManualRobot: starting operations");

        self.controller_runner.start(
            self.controller_op.take().expect("ManualRobot::run called twice"),
        );
        self.driver_runner.start(
            self.driver_op_for_runner.take().expect("ManualRobot::run called twice"),
        );

        info!("ManualRobot running");

        let flag = Arc::clone(&self.shutdown_requested);
        ctrlc::set_handler(move || {
            eprintln!("\nSIGINT received — requesting shutdown");
            flag.store(true, Ordering::SeqCst);
        })
        .expect("installing Ctrl+C handler");

        let sleep_dur = Duration::from_secs_f64(self.config.sleep_time());

        loop {
            if self.shutdown_requested.load(Ordering::SeqCst) {
                info!("ManualRobot: shutdown flag set, exiting loop");
                break;
            }

            let Ok(snapshot) = self.context.read() else {
                thread::sleep(Duration::from_millis(1));
                continue;
            };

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

        let mut stop_intent = Intent::new();
        stop_intent.insert(self.base_op_id.clone(), vec![Box::new(Stop::new())]);
        let _ = self.executor.execute(stop_intent);
        if sleep_dur > Duration::ZERO { thread::sleep(sleep_dur); }

        self.driver_runner.request_stop();
        self.controller_runner.request_stop();
        self.driver_runner.join(Some(Duration::from_secs(5)));
        self.controller_runner.join(Some(Duration::from_secs(5)));

        info!("ManualRobot shutdown complete");
    }
}
