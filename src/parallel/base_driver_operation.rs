//! `BaseDriverOperation` — concrete `InputOperation` for the mecanum base driver.
//!
//! Mirrors `robot/parallel/base_driver_operation.py`.
//!
//! # Design
//!
//! - Owns an `Arc<InstructionQueue>` (size 1 — always keep only the latest command).
//! - Owns an `Arc<Mutex<dyn BaseDriverActions>>` so the operation thread can
//!   call driver methods while external code can still reach the driver via the
//!   same `Arc` clone (e.g. for shutdown).
//! - Implements [`Operation`] directly: `run_loop` drains the queue with a
//!   non-blocking get and executes the current instruction against the driver.
//! - Implements [`InputSink`] so planners/executors can push instructions
//!   without holding a reference to the concrete struct.
//!
//! # Queue semantics
//!
//! `queue_size = 1` matches Python — only the latest command is kept; older
//! ones are evicted.  This is already handled by `InstructionQueue::put`.

use std::sync::{Arc, Mutex};

use tracing::{debug, info};

use crate::instructions::{BaseDriverActions, BaseDriverInstruction, EmptyInstruction,
                            InstructionQueue};
use crate::parallel::input_operation::InputSink;
use crate::parallel::operation::Operation;

/// Concrete `InputOperation` that drains `BaseDriverInstruction`s and executes
/// them against a `BaseDriverActions` implementation.
pub struct BaseDriverOperation {
    /// The backing driver (e.g. `BaseDriver`).
    pub driver: Arc<Mutex<Box<dyn BaseDriverActions + Send>>>,
    /// Single-slot queue — always keep the latest instruction.
    pub instruction_queue: Arc<InstructionQueue>,
    /// The instruction currently being executed.
    current_instruction: Box<dyn BaseDriverInstruction>,
    name: String,
}

impl BaseDriverOperation {
    /// Construct a `BaseDriverOperation` wrapping the given driver.
    ///
    /// The driver is wrapped in `Arc<Mutex<Box<…>>>` so that external code can
    /// also hold a clone.  The queue is created with `maxsize = 1` (Python's default).
    pub fn new(
        driver: Box<dyn BaseDriverActions + Send>,
        name: impl Into<String>,
    ) -> Self {
        let name = name.into();
        info!(name = %name, "BaseDriverOperation created");
        Self {
            driver: Arc::new(Mutex::new(driver)),
            instruction_queue: Arc::new(InstructionQueue::new(1)),
            current_instruction: Box::new(EmptyInstruction::new()),
            name,
        }
    }

    /// Construct with a pre-wrapped Arc<Mutex<Box<…>>> (for sharing the driver externally).
    pub fn new_with_shared_driver(
        driver: Arc<Mutex<Box<dyn BaseDriverActions + Send>>>,
        name: impl Into<String>,
    ) -> Self {
        let name = name.into();
        info!(name = %name, "BaseDriverOperation created");
        Self {
            driver,
            instruction_queue: Arc::new(InstructionQueue::new(1)),
            current_instruction: Box::new(EmptyInstruction::new()),
            name,
        }
    }

    /// Construct with a pre-built shared driver AND a pre-built shared queue.
    ///
    /// This constructor is used when two `BaseDriverOperation` instances must
    /// share the same instruction channel:
    ///   - One instance (wrapped in `Arc`) lives in the `Capabilities` map so
    ///     that the `Executor` can push instructions via `InputSink::put`.
    ///   - The other instance (owned by value) lives inside an `OperationRunner`
    ///     so the worker thread can drain the queue and drive the motors.
    ///
    /// Because both share `Arc<InstructionQueue>`, a `put()` on the capabilities
    /// entry is immediately visible to the runner's `run_loop`.
    pub fn new_with_shared_state(
        driver: Arc<Mutex<Box<dyn BaseDriverActions + Send>>>,
        queue: Arc<InstructionQueue>,
        name: impl Into<String>,
    ) -> Self {
        let name = name.into();
        info!(name = %name, "BaseDriverOperation created (shared state)");
        Self {
            driver,
            instruction_queue: queue,
            current_instruction: Box::new(EmptyInstruction::new()),
            name,
        }
    }

    /// Return a clone of the queue handle so callers can inject instructions.
    pub fn queue(&self) -> Arc<InstructionQueue> {
        Arc::clone(&self.instruction_queue)
    }
}

// ---------------------------------------------------------------------------
// InputSink impl — lets external code push instructions
// ---------------------------------------------------------------------------

impl InputSink for BaseDriverOperation {
    fn put(&self, instruction: Box<dyn BaseDriverInstruction>) {
        self.instruction_queue.put(instruction);
    }
}

// ---------------------------------------------------------------------------
// Operation impl — the thread-loop body
// ---------------------------------------------------------------------------

impl Operation for BaseDriverOperation {
    fn run_loop(&mut self) -> bool {
        // If the current instruction has been executed (is_done), try to fetch
        // the next one from the queue.
        if self.current_instruction.is_done() {
            debug!(
                instruction = self.current_instruction.name(),
                "Instruction done"
            );
            match self.instruction_queue.get_nowait() {
                Some(next) => {
                    debug!(instruction = next.name(), "Switching to new instruction");
                    self.current_instruction = next;
                }
                None => {
                    // Nothing pending — keep the done instruction and return true
                    // so the loop continues.
                    return true;
                }
            }
        }

        // If we already know the current instruction was executed in a previous
        // iteration (is_done == true after an execute call that set the flag),
        // we would have swapped it above.  So here the instruction is pending.
        if !self.current_instruction.is_done() {
            let mut driver_guard = self.driver.lock().expect("BaseDriverOperation driver mutex poisoned");
            self.current_instruction.execute(driver_guard.as_mut());
            debug!(instruction = self.current_instruction.name(), "Executed instruction");
        }

        true
    }

    fn name(&self) -> &str {
        &self.name
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[allow(clippy::float_cmp)] // tests compare speed values passed through directly without computation
mod tests {
    use super::*;
    use crate::instructions::base_driver::{Rotate, Straight, Strafe};
    use std::sync::{Arc, Mutex};

    // -----------------------------------------------------------------------
    // Spy driver shares its command log via Arc<Mutex<...>>
    // -----------------------------------------------------------------------

    struct SpyDriver {
        commands: Arc<Mutex<Vec<(String, f64)>>>,
    }

    impl SpyDriver {
        fn new(log: Arc<Mutex<Vec<(String, f64)>>>) -> Self {
            Self { commands: log }
        }
    }

    impl BaseDriverActions for SpyDriver {
        fn rotate(&mut self, speed: f64) {
            self.commands.lock().unwrap().push(("rotate".into(), speed));
        }
        fn strafe(&mut self, speed: f64) {
            self.commands.lock().unwrap().push(("strafe".into(), speed));
        }
        fn straight(&mut self, speed: f64) {
            self.commands.lock().unwrap().push(("straight".into(), speed));
        }
        fn stop_all(&mut self) {
            self.commands.lock().unwrap().push(("stop_all".into(), 0.0));
        }
        fn set_speeds(&mut self, fl: f64, _fr: f64, _bl: f64, _br: f64) {
            self.commands.lock().unwrap().push(("set_speeds".into(), fl));
        }
    }

    fn make_op() -> (BaseDriverOperation, Arc<Mutex<Vec<(String, f64)>>>) {
        let log: Arc<Mutex<Vec<(String, f64)>>> = Arc::new(Mutex::new(Vec::new()));
        let driver: Box<dyn BaseDriverActions + Send> = Box::new(SpyDriver::new(Arc::clone(&log)));
        let op = BaseDriverOperation::new(driver, "test_base_driver");
        (op, log)
    }

    /// Mirrors `test_base_driver_operation_executes_instruction`:
    /// after bootstrap (`EmptyInstruction` done) the queued `Straight` executes.
    #[test]
    fn test_base_driver_operation_executes_instruction() {
        let (mut op, log) = make_op();

        op.put(Box::new(Straight::new(10.0)));

        // First loop: EmptyInstruction already done → pulls Straight → executes.
        op.run_loop();
        // Second loop: Straight done, no new instruction → idle.
        op.run_loop();

        let guard = log.lock().unwrap();
        assert_eq!(*guard, vec![("straight".to_string(), 10.0)]);
    }

    /// Mirrors `test_base_driver_operation_keeps_latest_instruction_when_backlogged`:
    /// with `queue_size=1`, only the latest instruction survives; the first is evicted.
    #[test]
    fn test_base_driver_operation_keeps_latest_instruction_when_backlogged() {
        let (mut op, log) = make_op();

        // Push two instructions into a queue of size 1; first should be evicted.
        op.put(Box::new(Straight::new(10.0)));
        op.put(Box::new(Rotate::new(30.0)));

        // Bootstrap loop: EmptyInstruction done → pulls Rotate (Straight evicted).
        op.run_loop();
        // Second loop: Rotate done → idle.
        op.run_loop();

        let guard = log.lock().unwrap();
        assert_eq!(guard.len(), 1, "only Rotate should have been executed");
        assert_eq!(guard[0].0, "rotate");
        assert_eq!(guard[0].1, 30.0);
    }

    /// Pushing a `Strafe` via `InputSink` trait reaches the queue.
    #[test]
    fn test_input_sink_put_reaches_queue() {
        let (mut op, log) = make_op();

        // Use the InputSink trait object.
        let sink: &dyn InputSink = &op;
        sink.put(Box::new(Strafe::new(50.0)));

        op.run_loop();
        op.run_loop();

        let guard = log.lock().unwrap();
        assert_eq!(*guard, vec![("strafe".to_string(), 50.0)]);
    }
}
