//! Instruction system: `BaseDriverInstr` enum and `InstructionQueue`.
pub mod base_driver;
pub mod led;

pub use base_driver::BaseDriverInstr;
pub use led::LedInstr;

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

/// Thread-safe FIFO queue; evicts the oldest item when full (non-zero `maxsize`).
pub struct InstructionQueue {
    inner: Mutex<VecDeque<BaseDriverInstr>>,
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
    pub fn put(&self, item: BaseDriverInstr) {
        let mut g = self.inner.lock().expect("instruction queue mutex poisoned");
        if self.maxsize > 0 { while g.len() >= self.maxsize { g.pop_front(); } }
        g.push_back(item);
        self.not_empty.notify_one();
    }

    /// Block until an item is available.
    pub fn get_blocking(&self) -> BaseDriverInstr {
        let mut g = self.inner.lock().expect("instruction queue mutex poisoned");
        loop {
            if let Some(item) = g.pop_front() { return item; }
            g = self.not_empty.wait(g).expect("instruction queue condvar poisoned");
        }
    }

    /// Return next item immediately, or `None` if empty.
    pub fn get_nowait(&self) -> Option<BaseDriverInstr> {
        self.inner.lock().expect("instruction queue mutex poisoned").pop_front()
    }

    /// # Panics
    /// Panics if the mutex is poisoned.
    pub fn len(&self) -> usize {
        self.inner.lock().expect("instruction queue mutex poisoned").len()
    }

    pub fn is_empty(&self) -> bool { self.len() == 0 }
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
        let mut instr = BaseDriverInstr::Stop { done: false };
        assert!(!instr.is_done());
        instr.execute(&mut NullDriver);
        assert!(instr.is_done());
    }

    #[test]
    fn test_empty_instruction_done_after_execute() {
        let instr = BaseDriverInstr::Empty;
        assert!(instr.is_done());
    }

    #[test]
    fn test_queue_put_and_get_nowait() {
        let q = InstructionQueue::new(10);
        q.put(BaseDriverInstr::Empty);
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
        q.put(BaseDriverInstr::Empty);
        assert_eq!(q.get_blocking().name(), "Empty");
    }

    #[test]
    fn test_queue_evicts_oldest_when_full() {
        let q = InstructionQueue::new(2);
        q.put(BaseDriverInstr::Rotate { value: 10.0, done: false });
        q.put(BaseDriverInstr::Rotate { value: 20.0, done: false });
        q.put(BaseDriverInstr::Rotate { value: 30.0, done: false });
        assert_eq!(q.len(), 2);
        assert_eq!(q.get_nowait().unwrap().name(), "Rotate");
    }

    #[test]
    fn test_queue_get_blocking() {
        let q = Arc::new(InstructionQueue::new(5));
        q.put(BaseDriverInstr::Empty);
        assert_eq!(q.get_blocking().name(), "Empty");
    }

    #[test]
    fn test_queue_get_blocking_blocks_then_receives() {
        use std::thread;
        use std::time::Duration;
        let q = Arc::new(InstructionQueue::new(5));
        let qc = Arc::clone(&q);
        let handle = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            qc.put(BaseDriverInstr::Empty);
        });
        assert_eq!(q.get_blocking().name(), "Empty");
        handle.join().unwrap();
    }
}
