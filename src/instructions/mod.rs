//! Instruction system: `BaseDriverInstruction` trait, `InstructionQueue`, `EmptyInstruction`.
//!
//! Only one driver kind (BaseDriver) is in the runtime path; arm_driver is not ported.
pub mod base_driver;

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};

/// Actions a `BaseDriver` concrete driver must expose.
pub trait BaseDriverActions: Send {
    fn rotate(&mut self, speed: f64);
    fn strafe(&mut self, speed: f64);
    fn straight(&mut self, speed: f64);
    fn stop_all(&mut self);
    fn set_speeds(&mut self, fl: f64, fr: f64, bl: f64, br: f64);
}

/// Trait for instructions targeting a `BaseDriver`.
pub trait BaseDriverInstruction: std::fmt::Debug + Send + Sync {
    fn execute(&mut self, driver: &mut dyn BaseDriverActions);
    fn is_done(&self) -> bool;
    /// Short display name for logging.
    fn name(&self) -> &'static str;
}

/// Thread-safe FIFO queue; evicts the oldest item when full (non-zero `maxsize`).
pub struct InstructionQueue {
    inner: Mutex<VecDeque<Box<dyn BaseDriverInstruction>>>,
    not_empty: Condvar,
    maxsize: usize,
}

impl InstructionQueue {
    /// `maxsize == 0` → unbounded.
    #[must_use]
    pub fn new(maxsize: usize) -> Self {
        Self { inner: Mutex::new(VecDeque::new()), not_empty: Condvar::new(), maxsize }
    }

    /// Enqueue; evicts oldest if full.
    ///
    /// # Panics
    /// Panics if the mutex is poisoned.
    pub fn put(&self, item: Box<dyn BaseDriverInstruction>) {
        let mut g = self.inner.lock().expect("instruction queue mutex poisoned");
        if self.maxsize > 0 { while g.len() >= self.maxsize { g.pop_front(); } }
        g.push_back(item);
        self.not_empty.notify_one();
    }

    /// Block until an item is available.
    ///
    /// # Panics
    /// Panics if the mutex or condvar is poisoned.
    pub fn get_blocking(&self) -> Box<dyn BaseDriverInstruction> {
        let mut g = self.inner.lock().expect("instruction queue mutex poisoned");
        loop {
            if let Some(item) = g.pop_front() { return item; }
            g = self.not_empty.wait(g).expect("instruction queue condvar poisoned");
        }
    }

    /// Return next item immediately, or `None` if empty.
    ///
    /// # Panics
    /// Panics if the mutex is poisoned.
    pub fn get_nowait(&self) -> Option<Box<dyn BaseDriverInstruction>> {
        self.inner.lock().expect("instruction queue mutex poisoned").pop_front()
    }

    /// # Panics
    /// Panics if the mutex is poisoned.
    pub fn len(&self) -> usize {
        self.inner.lock().expect("instruction queue mutex poisoned").len()
    }

    pub fn is_empty(&self) -> bool { self.len() == 0 }
}

/// No-op instruction; completes on first `execute`.
#[derive(Debug, Default)]
pub struct EmptyInstruction { was_executed: bool }

impl EmptyInstruction {
    #[must_use]
    pub fn new() -> Self { Self { was_executed: false } }
}

impl BaseDriverInstruction for EmptyInstruction {
    fn execute(&mut self, _driver: &mut dyn BaseDriverActions) { self.was_executed = true; }
    fn is_done(&self) -> bool { self.was_executed }
    fn name(&self) -> &'static str { "EmptyInstruction" }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    struct NullDriver;
    impl BaseDriverActions for NullDriver {
        fn rotate(&mut self, _: f64) {}
        fn strafe(&mut self, _: f64) {}
        fn straight(&mut self, _: f64) {}
        fn stop_all(&mut self) {}
        fn set_speeds(&mut self, _: f64, _: f64, _: f64, _: f64) {}
    }

    #[test]
    fn test_empty_instruction_not_done_before_execute() {
        assert!(!EmptyInstruction::new().is_done());
    }

    #[test]
    fn test_empty_instruction_done_after_execute() {
        let mut instr = EmptyInstruction::new();
        instr.execute(&mut NullDriver);
        assert!(instr.is_done());
    }

    #[test]
    fn test_queue_put_and_get_nowait() {
        let q = InstructionQueue::new(10);
        q.put(Box::new(EmptyInstruction::new()));
        assert_eq!(q.len(), 1);
        assert!(q.get_nowait().is_some());
        assert_eq!(q.len(), 0);
    }

    #[test]
    fn test_queue_get_nowait_returns_none_when_empty() {
        assert!(InstructionQueue::new(5).get_nowait().is_none());
    }

    #[test]
    fn test_queue_get_blocking_returns_item() {
        let q = Arc::new(InstructionQueue::new(5));
        q.put(Box::new(EmptyInstruction::new()));
        assert_eq!(q.get_blocking().name(), "EmptyInstruction");
    }

    #[test]
    fn test_queue_evicts_oldest_when_full() {
        use crate::instructions::base_driver::Rotate;
        let q = InstructionQueue::new(2);
        q.put(Box::new(Rotate::new(10.0)));
        q.put(Box::new(Rotate::new(20.0)));
        q.put(Box::new(Rotate::new(30.0)));
        assert_eq!(q.len(), 2);
        assert_eq!(q.get_nowait().unwrap().name(), "Rotate");
    }

    #[test]
    fn test_queue_get_blocking() {
        let q = Arc::new(InstructionQueue::new(5));
        q.put(Box::new(EmptyInstruction::new()));
        assert_eq!(q.get_blocking().name(), "EmptyInstruction");
    }

    #[test]
    fn test_queue_get_blocking_blocks_then_receives() {
        use std::thread;
        use std::time::Duration;
        let q = Arc::new(InstructionQueue::new(5));
        let qc = Arc::clone(&q);
        let handle = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            qc.put(Box::new(EmptyInstruction::new()));
        });
        assert_eq!(q.get_blocking().name(), "EmptyInstruction");
        handle.join().unwrap();
    }
}
