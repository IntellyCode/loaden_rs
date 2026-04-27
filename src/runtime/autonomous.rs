//! `AutonomousRobot` — wires vision tracking into the autonomous planner and base driver.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use tracing::{debug, info, warn};

use crate::config::Config;
use crate::hardware::HardwareContext;
use crate::instructions::{BaseDriverActions, BaseDriverInstr, InstructionQueue};
use crate::motion::drivers::BaseDriver;
use crate::parallel::{
    BaseDriverOperation, Capabilities, Context, EmptyContextError, OperationRunner, VisionOperation,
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
    shutdown_requested: Arc<AtomicBool>,
    /// Scratch buffer for tab log values; avoids per-frame allocations.
    tab_buf: String,
}

impl AutonomousRobot {
    /// Build from config; panics if the `BaseDriver` or planner params are invalid.
    #[must_use]
    pub fn new(config: Config) -> Self {
        let config = Arc::new(config);
        let hw = Arc::new(HardwareContext::new());

        let vision_op = VisionOperation::new(&config, Arc::clone(&hw));
        let vision_context = vision_op.context_handle();
        let mut vision_runner = OperationRunner::new(
            "VisionOperation".to_string(), Duration::from_millis(10), true,
        );
        vision_runner.start(vision_op);

        let base_driver = BaseDriver::new(&config, Arc::clone(&hw))
            .expect("AutonomousRobot: failed to build BaseDriver");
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
        let mut driver_runner = OperationRunner::new(
            "BaseDriverOperation".to_string(), Duration::from_millis(10), true,
        );
        driver_runner.start(driver_for_runner);

        let mut capabilities = Capabilities::new();
        capabilities.insert(base_op_id.clone(), driver_for_caps);
        let executor = Executor::new(capabilities);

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

        Self {
            runners: vec![vision_runner, driver_runner],
            executor,
            planner,
            vision_context,
            target_id: None,
            sleep: Duration::from_secs_f64(config.sleep_time()),
            base_op_id,
            shutdown_requested: Arc::new(AtomicBool::new(false)),
            tab_buf: String::with_capacity(32),
        }
    }

    /// Start all operations and run the autonomous tracking loop until Ctrl+C.
    pub fn run(&mut self) {
        info!("AutonomousRobot running (Ctrl+C to terminate)");

        let flag = Arc::clone(&self.shutdown_requested);
        ctrlc::set_handler(move || {
            eprintln!("\nSIGINT received — requesting shutdown");
            flag.store(true, Ordering::SeqCst);
        })
        .expect("installing Ctrl+C handler");

        loop {
            if self.shutdown_requested.load(Ordering::SeqCst) {
                info!("AutonomousRobot: shutdown flag set, exiting loop");
                break;
            }

            match self.vision_context.read() {
                Err(EmptyContextError) => {
                    let mut stop_intent = crate::planning::Intent::new();
                    stop_intent.insert(self.base_op_id.clone(), vec![BaseDriverInstr::Stop { done: false }]);
                    if let Err(e) = self.executor.execute(stop_intent) {
                        warn!(error = %e, "AutonomousRobot: executor error on empty context");
                    }
                    thread::sleep(self.sleep);
                    continue;
                }
                Ok(tracks) => {
                    debug!(n_tracks = tracks.len(), "AutonomousRobot: received tracks");
                    let mut keys: Vec<i32> = tracks.keys().copied().collect();
                    keys.sort_unstable();
                    self.tab_buf.clear();
                    self.tab_buf.push('[');
                    for (i, k) in keys.iter().enumerate() {
                        if i > 0 { self.tab_buf.push_str(", "); }
                        let _ = write!(self.tab_buf, "{k}");
                    }
                    self.tab_buf.push(']');
                    crate::logs::tab("Available Persons", &self.tab_buf);
                    let snapshot = self.target_snapshot(&tracks);
                    self.tab_buf.clear();
                    match self.target_id {
                        Some(t) => { let _ = write!(self.tab_buf, "{t}"); }
                        None => self.tab_buf.push('-'),
                    }
                    crate::logs::tab("Tracked Person", &self.tab_buf);
                    let intent = self.planner.step(snapshot.as_ref());
                    if let Err(e) = self.executor.execute(intent) {
                        warn!(error = %e, "AutonomousRobot: executor error");
                    }
                }
            }

            thread::sleep(self.sleep);
        }

        let mut stop_intent = crate::planning::Intent::new();
        stop_intent.insert(self.base_op_id.clone(), vec![BaseDriverInstr::Stop { done: false }]);
        let _ = self.executor.execute(stop_intent);
        thread::sleep(self.sleep);

        self.shutdown();
    }

    fn shutdown(&mut self) {
        info!("AutonomousRobot: shutting down");
        for runner in self.runners.iter().rev() { runner.request_stop(); }
        for runner in self.runners.iter_mut().rev() { runner.join(Some(Duration::from_secs(5))); }
        info!("AutonomousRobot: shutdown complete");
    }

    /// Select and track the person with the lowest ID; mirrors Python's `_target_snapshot`.
    fn target_snapshot(
        &mut self,
        tracks: &HashMap<i32, HumanGuideWorldPoints>,
    ) -> Option<HumanGuideWorldPoints> {
        if tracks.is_empty() { return None; }
        if let Some(tid) = self.target_id { return tracks.get(&tid).copied(); }
        let min_id = *tracks.keys().min().expect("tracks is non-empty");
        self.target_id = Some(min_id);
        info!(target_id = min_id, "AutonomousRobot: selected target person");
        tracks.get(&min_id).copied()
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;

    fn make_snapshot(z: f64) -> HumanGuideWorldPoints {
        HumanGuideWorldPoints { x_human: 0.0, y_human: 0.0, z_human: z, x_guide: 0.0, y_guide: 0.0, z_guide: z }
    }

    /// Thin wrapper mirroring only the target-selection logic.
    struct TssWrapper { target_id: Option<i32> }
    impl TssWrapper {
        fn target_snapshot(&mut self, tracks: &HashMap<i32, HumanGuideWorldPoints>) -> Option<HumanGuideWorldPoints> {
            if tracks.is_empty() { return None; }
            if let Some(tid) = self.target_id { return tracks.get(&tid).copied(); }
            let min_id = *tracks.keys().min().unwrap();
            self.target_id = Some(min_id);
            tracks.get(&min_id).copied()
        }
    }

    #[test]
    fn test_selects_initial_lowest_id() {
        let mut w = TssWrapper { target_id: None };
        let tracks: HashMap<_, _> = [(3, make_snapshot(3.0)), (1, make_snapshot(1.0))].into();
        let snap = w.target_snapshot(&tracks);
        assert_eq!(w.target_id, Some(1));
        assert_eq!(snap.unwrap().z_human, 1.0);
    }

    #[test]
    fn test_keeps_existing_target() {
        let mut w = TssWrapper { target_id: Some(3) };
        let tracks: HashMap<_, _> = [(1, make_snapshot(1.0)), (3, make_snapshot(3.0))].into();
        let snap = w.target_snapshot(&tracks);
        assert_eq!(w.target_id, Some(3));
        assert_eq!(snap.unwrap().z_human, 3.0);
    }

    #[test]
    fn test_returns_none_when_target_gone() {
        let mut w = TssWrapper { target_id: Some(3) };
        let tracks: HashMap<_, _> = [(1, make_snapshot(1.0)), (2, make_snapshot(2.0))].into();
        assert!(w.target_snapshot(&tracks).is_none());
        assert_eq!(w.target_id, Some(3));
    }

    #[test]
    fn test_returns_none_for_empty_tracks() {
        let mut w = TssWrapper { target_id: None };
        assert!(w.target_snapshot(&HashMap::new()).is_none());
        assert!(w.target_id.is_none());
    }

    #[test]
    fn shutdown_flag_toggles() {
        let flag = Arc::new(AtomicBool::new(false));
        assert!(!flag.load(Ordering::SeqCst));
        flag.store(true, Ordering::SeqCst);
        assert!(flag.load(Ordering::SeqCst));
    }
}
