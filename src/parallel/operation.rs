use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use super::status::{ThreadState, ThreadStatus};

/// Trait that concrete operations implement — provides the iteration logic.
pub trait Operation: Send + 'static {
    /// Run one iteration; return `false` to stop.
    fn run_loop(&mut self) -> bool;

    /// Called once before the loop starts.
    fn on_setup(&mut self) {}

    /// Called once after the loop stops; override for resource cleanup.
    fn on_teardown(&mut self) {}

    /// Name used in logging.
    fn name(&self) -> &str;
}

/// Manages the OS thread lifecycle for an [`Operation`].
pub struct OperationRunner {
    status: Arc<Mutex<ThreadStatus>>,
    running: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    sleep_duration: Duration,
    slow: bool,
    name: String,
}

impl OperationRunner {
    #[must_use]
    pub fn new(name: String, sleep_duration: Duration, slow: bool) -> Self {
        Self {
            status: Arc::new(Mutex::new(ThreadStatus::new())),
            running: Arc::new(AtomicBool::new(false)),
            thread: None,
            sleep_duration,
            slow,
            name,
        }
    }

    /// Spawn a thread that runs `op` through the lifecycle states.
    pub fn start<O: Operation>(&mut self, mut op: O) {
        assert!(self.thread.is_none(), "OperationRunner::start called while a thread is already active");

        let status = Arc::clone(&self.status);
        let running = Arc::clone(&self.running);
        let sleep_duration = self.sleep_duration;
        let slow = self.slow;

        running.store(true, Ordering::Relaxed);

        let handle = thread::spawn(move || {
            {
                let mut s = status.lock().expect("status mutex poisoned");
                if s.state == ThreadState::Init {
                    s.state = ThreadState::Running;
                }
            }

            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                op.on_setup();
                loop {
                    if !running.load(Ordering::Relaxed) { break; }
                    let cont = op.run_loop();
                    if !cont {
                        status.lock().expect("status mutex poisoned").state = ThreadState::Stopping;
                        break;
                    }
                    if slow { thread::sleep(sleep_duration); }
                }
                op.on_teardown();
            }));

            let mut s = status.lock().expect("status mutex poisoned");
            match result {
                Ok(()) => { if s.state != ThreadState::Error { s.state = ThreadState::Stopped; } }
                Err(_) => { s.state = ThreadState::Error; }
            }
        });

        self.thread = Some(handle);
    }

    /// Signal the running thread to exit.
    pub fn request_stop(&self) {
        self.running.store(false, Ordering::Relaxed);
        self.status.lock().expect("status mutex poisoned").state = ThreadState::Stopping;
    }

    /// Wait for the thread to finish.
    pub fn join(&mut self, timeout: Option<Duration>) {
        let Some(handle) = self.thread.take() else { return };

        match timeout {
            None => { let _ = handle.join(); }
            Some(dur) => {
                let deadline = std::time::Instant::now() + dur;
                while std::time::Instant::now() < deadline {
                    if handle.is_finished() {
                        let _ = handle.join();
                        return;
                    }
                    thread::sleep(Duration::from_millis(1));
                }
                self.thread = Some(handle);
            }
        }
    }

    /// Return a snapshot of the current [`ThreadStatus`].
    #[must_use]
    pub fn status(&self) -> ThreadStatus {
        self.status.lock().expect("status mutex poisoned").clone()
    }

    /// Return the name given at construction time.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct CountOp { n: u32 }

    impl Operation for CountOp {
        fn run_loop(&mut self) -> bool { self.n += 1; self.n < 5 }
        fn name(&self) -> &'static str { "count" }
    }

    #[test]
    fn test_operation_runner_runs_and_stops() {
        let mut runner = OperationRunner::new("count".into(), Duration::from_millis(1), false);
        runner.start(CountOp { n: 0 });
        runner.join(Some(Duration::from_secs(1)));
        assert_eq!(runner.status().state, ThreadState::Stopped);
    }

    #[test]
    fn test_operation_runner_request_stop() {
        struct InfiniteOp;
        impl Operation for InfiniteOp {
            fn run_loop(&mut self) -> bool { true }
            fn name(&self) -> &'static str { "infinite" }
        }

        let mut runner = OperationRunner::new("infinite".into(), Duration::from_millis(1), true);
        runner.start(InfiniteOp);
        runner.request_stop();
        runner.join(Some(Duration::from_secs(2)));
        assert_eq!(runner.status().state, ThreadState::Stopped);
    }

    #[test]
    fn test_operation_on_setup_called() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc as StdArc;

        struct SetupOp { flag: StdArc<AtomicBool> }
        impl Operation for SetupOp {
            fn on_setup(&mut self) { self.flag.store(true, Ordering::SeqCst); }
            fn run_loop(&mut self) -> bool { false }
            fn name(&self) -> &'static str { "setup" }
        }

        let flag = StdArc::new(AtomicBool::new(false));
        let mut runner = OperationRunner::new("setup".into(), Duration::from_millis(1), false);
        runner.start(SetupOp { flag: StdArc::clone(&flag) });
        runner.join(Some(Duration::from_secs(1)));
        assert!(flag.load(Ordering::SeqCst));
        assert_eq!(runner.status().state, ThreadState::Stopped);
    }

    #[test]
    fn test_operation_on_teardown_called_after_loop() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc as StdArc;

        struct TeardownOp { flag: StdArc<AtomicBool> }
        impl Operation for TeardownOp {
            fn on_teardown(&mut self) { self.flag.store(true, Ordering::SeqCst); }
            fn run_loop(&mut self) -> bool { false }
            fn name(&self) -> &'static str { "teardown" }
        }

        let flag = StdArc::new(AtomicBool::new(false));
        let mut runner = OperationRunner::new("teardown".into(), Duration::from_millis(1), false);
        runner.start(TeardownOp { flag: StdArc::clone(&flag) });
        runner.join(Some(Duration::from_secs(1)));
        assert!(flag.load(Ordering::SeqCst));
        assert_eq!(runner.status().state, ThreadState::Stopped);
    }
}
