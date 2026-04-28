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
    BaseDriverOperation, Capabilities, Context, EmptyContextError, LedOperation, LedQueue,
    OperationRunner, VisionOperation,
};
use crate::planning::{event_instr, AutonomousParams, AutonomousPlanner};
use crate::processing::{TrackedPerson, VisionSnapshot};
use crate::runtime::executor::Executor;

/// Wires sensor, driver, and vision operations for autonomous person tracking.
pub struct AutonomousRobot {
    runners: Vec<OperationRunner>,
    executor: Executor,
    planner: AutonomousPlanner,
    vision_context: Arc<Context<VisionSnapshot>>,
    target_id: Option<i32>,
    target_visible: bool,
    sleep: Duration,
    base_op_id: String,
    shutdown_requested: Arc<AtomicBool>,
    /// Optional LED instruction queue; `None` when the `leds` config block is absent.
    led_queue: Option<Arc<LedQueue>>,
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
            "VisionOperation".to_string(), Duration::ZERO, false,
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
            "BaseDriverOperation".to_string(), Duration::from_secs_f64(config.sleep_time()), true,
        );
        driver_runner.start(driver_for_runner);

        let mut capabilities = Capabilities::new();
        capabilities.insert(base_op_id.clone(), driver_for_caps);
        let executor = Executor::new(capabilities);

        let (led_queue, led_runner) = build_led_runner(&config);

        let ap_schema = config
            .autonomous_planner()
            .expect("AutonomousRobot: config missing 'autonomous_planner' block");
        let mc_schema = config
            .motion_controller()
            .expect("AutonomousRobot: config missing 'motion_controller' block")
            .clone();

        let intrinsics = hw.camera().depth_intrinsics();
        let cam_height = config.vision().map_or(480, |v| v.camera.height as usize);
        let cam_width  = config.vision().map_or(640, |v| v.camera.width  as usize);

        let planner = AutonomousPlanner::new(
            AutonomousParams {
                guide_point_smoothing: ap_schema.guide_point_smoothing,
                lookahead_distance_ratio: ap_schema.lookahead_distance_ratio,
                fallback_depth_meters: ap_schema.fallback_depth_meters,
                guider_config: ap_schema.guider_config.clone(),
            },
            mc_schema,
            base_op_id.clone(),
            intrinsics,
            cam_height,
            cam_width,
        );

        let mut runners = vec![vision_runner, driver_runner];
        if let Some(r) = led_runner { runners.push(r); }

        Self {
            runners,
            executor,
            planner,
            vision_context,
            target_id: None,
            target_visible: false,
            sleep: Duration::from_secs_f64(config.sleep_time()),
            base_op_id,
            shutdown_requested: Arc::new(AtomicBool::new(false)),
            led_queue,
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

        {
            use std::io::{BufRead as _, Write as _};
            print!("Should I start (Y/N): ");
            let _ = std::io::stdout().flush();
            let mut line = String::new();
            let _ = std::io::stdin().lock().read_line(&mut line);
            if line.trim().eq_ignore_ascii_case("n") {
                info!("AutonomousRobot: user declined — stopping");
                self.shutdown();
                return;
            }
        }

        self.led_event("startup");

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
                Ok(snapshot) => {
                    let n_tracks = snapshot.tracks.len();
                    debug!(n_tracks = n_tracks, "AutonomousRobot: received tracks");
                    let mut keys: Vec<i32> = snapshot.tracks.keys().copied().collect();
                    keys.sort_unstable();
                    self.tab_buf.clear();
                    self.tab_buf.push('[');
                    for (i, k) in keys.iter().enumerate() {
                        if i > 0 { self.tab_buf.push_str(", "); }
                        let _ = write!(self.tab_buf, "{k}");
                    }
                    self.tab_buf.push(']');
                    crate::logs::tab("Available Persons", &self.tab_buf);
                    let target_was_visible = self.target_visible;
                    let had_target = self.target_id.is_some();
                    let target = self.target_person(&snapshot.tracks);
                    self.tab_buf.clear();
                    match self.target_id {
                        Some(t) => { let _ = write!(self.tab_buf, "{t}"); }
                        None => self.tab_buf.push('-'),
                    }
                    crate::logs::tab("Tracked Person", &self.tab_buf);
                    let intent = self.planner.step(target.as_ref(), Some(&snapshot));
                    if let Err(e) = self.executor.execute(intent) {
                        warn!(error = %e, "AutonomousRobot: executor error");
                    }
                    if target.is_some() {
                        if !target_was_visible {
                            self.target_visible = true;
                            self.led_event(if had_target { "target_reacquired" } else { "target_acquired" });
                        }
                    } else if self.target_visible {
                        self.target_visible = false;
                        self.led_event("target_lost");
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
        // self.led_event("shutdown");
        // Brief pause so the LedOperation can drain the shutdown effect before its runner stops.
        thread::sleep(Duration::from_millis(50));
        for runner in self.runners.iter().rev() { runner.request_stop(); }
        for runner in self.runners.iter_mut().rev() { runner.join(Some(Duration::from_secs(5))); }
        info!("AutonomousRobot: shutdown complete");
    }

    /// Push an LED event onto the queue; no-op when LEDs are not configured.
    fn led_event(&self, event: &str) {
        let Some(q) = &self.led_queue else {
            warn!(event = event, "led_event: no LED queue — event dropped");
            return;
        };
        if let Some(instr) = event_instr(event) {
            warn!(event = event, "led_event: queuing");
            q.put(instr);
        }
    }

    /// Select and track the person with the lowest valid ID; mirrors Python's `_target_snapshot`.
    fn target_person(
        &mut self,
        tracks: &HashMap<i32, TrackedPerson>,
    ) -> Option<TrackedPerson> {
        if tracks.is_empty() { return None; }
        if let Some(tid) = self.target_id {
            if tid == -1 { self.target_id = None; } else { return tracks.get(&tid).copied(); }
        }
        let min_id = match tracks.keys().filter(|&&id| id != -1).min() {
            Some(&id) => id,
            None => return None,
        };
        self.target_id = Some(min_id);
        info!(target_id = min_id, "AutonomousRobot: selected target person");
        tracks.get(&min_id).copied()
    }
}

/// Build the LED operation + runner if the config has a `leds` block, else `(None, None)`.
///
/// On Linux without `simulate`, drives a real ws281x strip; otherwise uses an in-memory
/// `FakeNeopixel` so the rest of the runtime is unchanged on macOS / sim builds.
fn build_led_runner(config: &Config) -> (Option<Arc<LedQueue>>, Option<OperationRunner>) {
    let Some(cfg) = config.leds() else {
        warn!("build_led_runner: no 'leds' config block — LEDs disabled");
        return (None, None);
    };
    warn!(pin = %cfg.pin, count = cfg.count, "build_led_runner: configuring LEDs");

    #[cfg(all(not(feature = "simulate"), target_os = "linux"))]
    let pixels: Box<dyn crate::leds::Neopixel> = {
        // Strip Adafruit-style "D18" prefix → BCM 18.
        let pin_num: i32 = cfg.pin.trim_start_matches('D').parse().unwrap_or(18);
        match crate::leds::Ws281xNeopixel::new(pin_num, cfg.count as usize, cfg.brightness) {
            Ok(p) => {
                warn!(pin = pin_num, "build_led_runner: ws281x init OK");
                Box::new(p)
            }
            Err(e) => {
                warn!(error = %e, "build_led_runner: ws281x init failed; using fake backend");
                Box::new(crate::leds::FakeNeopixel::new(cfg.count as usize))
            }
        }
    };
    #[cfg(any(feature = "simulate", not(target_os = "linux")))]
    let pixels: Box<dyn crate::leds::Neopixel> =
        Box::new(crate::leds::FakeNeopixel::new(cfg.count as usize));

    let strip = crate::leds::LedStrip::new(cfg, pixels);
    let op = LedOperation::new(strip, cfg.alive_interval);
    let queue = op.queue();
    let mut runner = OperationRunner::new(
        "LedOperation".to_string(),
        Duration::from_millis(20),
        true,
    );
    runner.start(op);
    (Some(queue), Some(runner))
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;

    fn make_person(z_depth: f64, id: i32) -> TrackedPerson {
        TrackedPerson {
            person_id: id,
            bbox: (crate::core::FramePoint { x: 10, y: 10 }, crate::core::FramePoint { x: 30, y: 30 }),
            depth: z_depth,
        }
    }

    /// Thin wrapper mirroring only the target-selection logic.
    struct TssWrapper { target_id: Option<i32> }
    impl TssWrapper {
        fn target_person(&mut self, tracks: &HashMap<i32, TrackedPerson>) -> Option<TrackedPerson> {
            if tracks.is_empty() { return None; }
            if let Some(tid) = self.target_id {
                if tid == -1 { self.target_id = None; } else { return tracks.get(&tid).copied(); }
            }
            let min_id = match tracks.keys().filter(|&&id| id != -1).min() {
                Some(&id) => id,
                None => return None,
            };
            self.target_id = Some(min_id);
            tracks.get(&min_id).copied()
        }
    }

    #[test]
    fn test_selects_initial_lowest_id() {
        let mut w = TssWrapper { target_id: None };
        let tracks: HashMap<_, _> = [(3, make_person(3.0, 3)), (1, make_person(1.0, 1))].into();
        let snap = w.target_person(&tracks);
        assert_eq!(w.target_id, Some(1));
        assert_eq!(snap.unwrap().depth, 1.0);
    }

    #[test]
    fn test_does_not_select_negative_one_id() {
        let mut w = TssWrapper { target_id: None };
        let tracks: HashMap<_, _> = [(-1, make_person(0.5, -1))].into();
        assert!(w.target_person(&tracks).is_none());
        assert!(w.target_id.is_none());

        // -1 alongside a valid id → picks the valid id.
        let tracks2: HashMap<_, _> = [(-1, make_person(0.5, -1)), (2, make_person(2.0, 2))].into();
        let mut w2 = TssWrapper { target_id: None };
        let snap = w2.target_person(&tracks2);
        assert_eq!(w2.target_id, Some(2));
        assert_eq!(snap.unwrap().depth, 2.0);
    }

    #[test]
    fn test_keeps_existing_target() {
        let mut w = TssWrapper { target_id: Some(3) };
        let tracks: HashMap<_, _> = [(1, make_person(1.0, 1)), (3, make_person(3.0, 3))].into();
        let snap = w.target_person(&tracks);
        assert_eq!(w.target_id, Some(3));
        assert_eq!(snap.unwrap().depth, 3.0);
    }

    #[test]
    fn test_returns_none_when_target_gone() {
        let mut w = TssWrapper { target_id: Some(3) };
        let tracks: HashMap<_, _> = [(1, make_person(1.0, 1)), (2, make_person(2.0, 2))].into();
        assert!(w.target_person(&tracks).is_none());
        assert_eq!(w.target_id, Some(3));
    }

    #[test]
    fn test_returns_none_for_empty_tracks() {
        let mut w = TssWrapper { target_id: None };
        assert!(w.target_person(&HashMap::new()).is_none());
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
