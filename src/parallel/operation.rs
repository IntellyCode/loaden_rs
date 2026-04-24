use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use super::status::{ThreadState, ThreadStatus};

/// Trait that concrete operations implement.
///
/// Each type that implements `Operation` provides the iteration logic
/// (`run_loop`) and an optional one-time setup hook (`on_setup`).
/// The trait requires `Send + 'static` so it can be moved into an OS thread.
pub trait Operation: Send + 'static {
    /// Run one iteration of the operation loop.
    ///
    /// Returns `false` to signal that the loop should stop cleanly.
    fn run_loop(&mut self) -> bool;

    /// Called once before the loop starts.  Default is a no-op.
    fn on_setup(&mut self) {}

    /// Name used in logging.
    fn name(&self) -> &str;
}

/// Manages the OS thread lifecycle for an [`Operation`].
///
/// Ownership note: `start` moves the concrete `O` into the spawned thread.
/// The runner itself does not need `Arc<Mutex<O>>` — only the `ThreadStatus`
/// must be shared, because `request_stop` and `status` are the only
/// cross-thread accesses after the thread is spawned.  The operation value
/// is exclusively owned by the thread; there is no need for a shared
/// reference to it from the outside.
pub struct OperationRunner {
    status: Arc<Mutex<ThreadStatus>>,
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
            thread: None,
            sleep_duration,
            slow,
            name,
        }
    }

    /// Spawn a thread that runs `op`, transitioning through the lifecycle states.
    ///
    /// # Panics
    /// Panics if called when a thread is already running.
    pub fn start<O: Operation>(&mut self, mut op: O) {
        assert!(
            self.thread.is_none(),
            "OperationRunner::start called while a thread is already active"
        );

        let status = Arc::clone(&self.status);
        let sleep_duration = self.sleep_duration;
        let slow = self.slow;

        let handle = thread::spawn(move || {
            // Transition to Running, but only if no one has already requested
            // a stop before the thread got scheduled.
            {
                let mut s = status.lock().expect("status mutex poisoned");
                if s.state == ThreadState::Init {
                    s.state = ThreadState::Running;
                }
                // If state is already Stopping (request_stop called before we
                // ran), we leave it as-is; the loop below will skip immediately.
            }

            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                op.on_setup();
                loop {
                    let running = {
                        let s = status.lock().expect("status mutex poisoned");
                        s.state == ThreadState::Running
                    };
                    if !running {
                        break;
                    }
                    let cont = op.run_loop();
                    if !cont {
                        let mut s = status.lock().expect("status mutex poisoned");
                        s.state = ThreadState::Stopping;
                        break;
                    }
                    if slow {
                        thread::sleep(sleep_duration);
                    }
                }
            }));

            // Resolve final state.
            let mut s = status.lock().expect("status mutex poisoned");
            match result {
                Ok(()) => {
                    if s.state != ThreadState::Error {
                        s.state = ThreadState::Stopped;
                    }
                }
                Err(_) => {
                    s.state = ThreadState::Error;
                }
            }
        });

        self.thread = Some(handle);
    }

    /// Signal the running thread to exit its loop.
    ///
    /// # Panics
    /// Panics if the status mutex is poisoned.
    pub fn request_stop(&self) {
        let mut s = self.status.lock().expect("status mutex poisoned");
        s.state = ThreadState::Stopping;
    }

    /// Wait for the thread to finish.
    ///
    /// If `timeout` is `Some`, the call returns after that duration even if
    /// the thread is still running (mirrors Python's `thread.join(timeout)`).
    /// If `timeout` is `None`, waits indefinitely.
    pub fn join(&mut self, timeout: Option<Duration>) {
        let Some(handle) = self.thread.take() else { return };

        match timeout {
            None => {
                let _ = handle.join();
            }
            Some(dur) => {
                // std::thread has no native timed join.  Spin-poll
                // `is_finished()` (stable since 1.61) with small sleeps until
                // either the thread is done or the deadline is reached.
                let deadline = std::time::Instant::now() + dur;
                while std::time::Instant::now() < deadline {
                    if handle.is_finished() {
                        let _ = handle.join();
                        return;
                    }
                    thread::sleep(Duration::from_millis(1));
                }
                // Deadline reached; leave thread running (matches Python
                // Thread.join(timeout) behaviour — no forceful kill).
                // Put the handle back so a subsequent join() can collect it.
                self.thread = Some(handle);
            }
        }
    }

    /// Return a snapshot of the current [`ThreadStatus`].
    ///
    /// # Panics
    /// Panics if the status mutex is poisoned.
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

    struct CountOp {
        n: u32,
    }

    impl Operation for CountOp {
        fn run_loop(&mut self) -> bool {
            self.n += 1;
            self.n < 5
        }
        fn name(&self) -> &'static str {
            "count"
        }
    }

    #[test]
    fn test_operation_runner_runs_and_stops() {
        let mut runner =
            OperationRunner::new("count".into(), Duration::from_millis(1), false);
        runner.start(CountOp { n: 0 });
        runner.join(Some(Duration::from_secs(1)));
        assert_eq!(runner.status().state, ThreadState::Stopped);
    }

    #[test]
    fn test_operation_runner_request_stop() {
        struct InfiniteOp;
        impl Operation for InfiniteOp {
            fn run_loop(&mut self) -> bool {
                true
            }
            fn name(&self) -> &'static str {
                "infinite"
            }
        }

        let mut runner =
            OperationRunner::new("infinite".into(), Duration::from_millis(1), true);
        runner.start(InfiniteOp);
        runner.request_stop();
        runner.join(Some(Duration::from_secs(2)));
        assert_eq!(runner.status().state, ThreadState::Stopped);
    }

    #[test]
    fn test_operation_on_setup_called() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc as StdArc;

        struct SetupOp {
            flag: StdArc<AtomicBool>,
        }
        impl Operation for SetupOp {
            fn on_setup(&mut self) {
                self.flag.store(true, Ordering::SeqCst);
            }
            fn run_loop(&mut self) -> bool {
                false
            }
            fn name(&self) -> &'static str {
                "setup"
            }
        }

        let flag = StdArc::new(AtomicBool::new(false));
        let flag_clone = StdArc::clone(&flag);

        let mut runner =
            OperationRunner::new("setup".into(), Duration::from_millis(1), false);
        runner.start(SetupOp { flag: flag_clone });
        runner.join(Some(Duration::from_secs(1)));
        assert!(flag.load(Ordering::SeqCst));
        assert_eq!(runner.status().state, ThreadState::Stopped);
    }
}
