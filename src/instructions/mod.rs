/// Instruction system for the robot motion pipeline.
///
/// Design choice: simpler BaseDriverInstruction-only path
///
/// The orchestrator recommended dropping the generic `Actuator`/`Instruction`
/// abstraction because only one driver kind (BaseDriver) is in the runtime
/// path (arm_driver is deprecated/dead code and is not ported).
///
/// Instead of fighting Rust's lack of duck typing with `Any` downcasts, the
/// instruction queue holds `Box<dyn BaseDriverInstruction>` and each concrete
/// instruction's `execute` takes `&mut dyn BaseDriverActions`, eliminating all
/// downcast complexity while preserving full faithfulness to the Python logic.
pub mod base_driver;

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};

/// Actions that a `BaseDriver` concrete driver must expose.
///
/// Mirrors the `actuator.rotate(speed)` / `actuator.strafe(speed)` / …
/// call sites in the Python base-driver instructions.  Only `BaseDriver`
/// implements this trait in the runtime path.
pub trait BaseDriverActions: Send {
    fn rotate(&mut self, speed: f64);
    fn strafe(&mut self, speed: f64);
    fn straight(&mut self, speed: f64);
    fn stop_all(&mut self);
    fn set_speeds(&mut self, fl: f64, fr: f64, bl: f64, br: f64);
}

/// Trait for instructions that target a `BaseDriver`.
///
/// Mirrors `robot/instructions/instruction.py` (abstract base) combined with
/// the base-driver-specific concrete instructions.  The `was_executed` boolean
/// from Python becomes private state inside each implementing struct.
pub trait BaseDriverInstruction: std::fmt::Debug + Send + Sync {
    /// Execute this instruction against the provided driver.
    fn execute(&mut self, driver: &mut dyn BaseDriverActions);
    /// Returns `true` once the instruction has been executed.
    fn is_done(&self) -> bool;
    /// Short display name for logging (mirrors Python's `__repr__`/`__str__`).
    fn name(&self) -> &'static str;
}

/// Thread-safe FIFO queue for `BaseDriverInstruction`s.
///
/// Mirrors `robot/instructions/queue.py` — when the queue is full the oldest
/// item is evicted to make room for the new one, ensuring the consumer always
/// acts on the latest command.
///
/// Uses a `Condvar` for the blocking `get_blocking` variant (Python's
/// `Queue.get(block=True)`).
pub struct InstructionQueue {
    inner: Mutex<VecDeque<Box<dyn BaseDriverInstruction>>>,
    not_empty: Condvar,
    maxsize: usize,
}

impl InstructionQueue {
    /// Create a new queue with the given capacity.
    ///
    /// `maxsize == 0` means unbounded (matches Python `queue.Queue(maxsize=0)`).
    #[must_use]
    pub fn new(maxsize: usize) -> Self {
        Self {
            inner: Mutex::new(VecDeque::new()),
            not_empty: Condvar::new(),
            maxsize,
        }
    }

    /// Enqueue an instruction.
    ///
    /// If the queue is full (`maxsize > 0` and current size ≥ `maxsize`),
    /// the oldest item is evicted before the new one is pushed, matching the
    /// Python `InstructionQueue.put` override.
    ///
    /// # Panics
    /// Panics if the instruction queue mutex is poisoned.
    pub fn put(&self, item: Box<dyn BaseDriverInstruction>) {
        let mut guard = self.inner.lock().expect("instruction queue mutex poisoned");
        if self.maxsize > 0 {
            while guard.len() >= self.maxsize {
                guard.pop_front(); // evict oldest
            }
        }
        guard.push_back(item);
        self.not_empty.notify_one();
    }

    /// Block until an instruction is available, then return it.
    ///
    /// Mirrors Python's `Queue.get(block=True)`.
    ///
    /// # Panics
    /// Panics if the instruction queue mutex or condvar is poisoned.
    pub fn get_blocking(&self) -> Box<dyn BaseDriverInstruction> {
        let mut guard = self.inner.lock().expect("instruction queue mutex poisoned");
        loop {
            if let Some(item) = guard.pop_front() {
                return item;
            }
            guard = self
                .not_empty
                .wait(guard)
                .expect("instruction queue condvar poisoned");
        }
    }

    /// Return the next instruction immediately, or `None` if the queue is empty.
    ///
    /// Mirrors Python's `Queue.get_nowait()`.
    ///
    /// # Panics
    /// Panics if the instruction queue mutex is poisoned.
    pub fn get_nowait(&self) -> Option<Box<dyn BaseDriverInstruction>> {
        let mut guard = self.inner.lock().expect("instruction queue mutex poisoned");
        guard.pop_front()
    }

    /// Current number of items in the queue.
    ///
    /// # Panics
    /// Panics if the instruction queue mutex is poisoned.
    pub fn len(&self) -> usize {
        self.inner.lock().expect("instruction queue mutex poisoned").len()
    }

    /// Returns `true` if the queue is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

// ---------------------------------------------------------------------------
// EmptyInstruction
// ---------------------------------------------------------------------------

/// A no-op instruction that completes as soon as `execute` is called.
///
/// Mirrors `robot/instructions/empty_instruction.py`.
#[derive(Debug)]
pub struct EmptyInstruction {
    was_executed: bool,
}

impl EmptyInstruction {
    #[must_use]
    pub fn new() -> Self {
        Self { was_executed: false }
    }
}

impl Default for EmptyInstruction {
    fn default() -> Self {
        Self::new()
    }
}

impl BaseDriverInstruction for EmptyInstruction {
    fn execute(&mut self, _driver: &mut dyn BaseDriverActions) {
        self.was_executed = true;
    }

    fn is_done(&self) -> bool {
        self.was_executed
    }

    fn name(&self) -> &'static str {
        "EmptyInstruction"
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    // -----------------------------------------------------------------------
    // EmptyInstruction tests
    // -----------------------------------------------------------------------

    struct NullDriver;
    impl BaseDriverActions for NullDriver {
        fn rotate(&mut self, _speed: f64) {}
        fn strafe(&mut self, _speed: f64) {}
        fn straight(&mut self, _speed: f64) {}
        fn stop_all(&mut self) {}
        fn set_speeds(&mut self, _fl: f64, _fr: f64, _bl: f64, _br: f64) {}
    }

    #[test]
    fn test_empty_instruction_not_done_before_execute() {
        let instr = EmptyInstruction::new();
        assert!(!instr.is_done());
    }

    #[test]
    fn test_empty_instruction_done_after_execute() {
        let mut instr = EmptyInstruction::new();
        let mut driver = NullDriver;
        instr.execute(&mut driver);
        assert!(instr.is_done());
    }

    // -----------------------------------------------------------------------
    // InstructionQueue tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_queue_put_and_get_nowait() {
        let q = InstructionQueue::new(10);
        q.put(Box::new(EmptyInstruction::new()));
        assert_eq!(q.len(), 1);
        let item = q.get_nowait();
        assert!(item.is_some());
        assert_eq!(q.len(), 0);
    }

    #[test]
    fn test_queue_evicts_oldest_when_full() {
        use crate::instructions::base_driver::Rotate;
        let q = InstructionQueue::new(2);
        q.put(Box::new(Rotate::new(10.0)));
        q.put(Box::new(Rotate::new(20.0)));
        // Queue is now full; this should evict the first (speed=10.0)
        q.put(Box::new(Rotate::new(30.0)));
        assert_eq!(q.len(), 2);
        let first = q.get_nowait().unwrap();
        assert_eq!(first.name(), "Rotate");
    }

    #[test]
    fn test_queue_get_nowait_returns_none_when_empty() {
        let q = InstructionQueue::new(5);
        assert!(q.get_nowait().is_none());
    }

    #[test]
    fn test_queue_get_blocking_returns_item() {
        let q = Arc::new(InstructionQueue::new(5));
        q.put(Box::new(EmptyInstruction::new()));
        let item = q.get_blocking();
        assert_eq!(item.name(), "EmptyInstruction");
    }

    #[test]
    fn test_queue_get_blocking_blocks_then_receives() {
        use std::thread;
        use std::time::Duration;

        let q = Arc::new(InstructionQueue::new(5));
        let q_clone = Arc::clone(&q);

        let handle = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            q_clone.put(Box::new(EmptyInstruction::new()));
        });

        let item = q.get_blocking(); // blocks until the spawned thread puts an item
        assert_eq!(item.name(), "EmptyInstruction");
        handle.join().unwrap();
    }
}
