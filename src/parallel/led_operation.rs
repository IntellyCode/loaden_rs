//! `LedOperation` — drains `LedInstr`s and runs an idle "alive" pulse.
//!
//! Mirrors `robot/parallel/led_operation.py`: receives `SetEffect` instructions,
//! and when the queue is empty for `alive_interval` seconds emits the `alive`
//! effect to show the robot is still up.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::Instant;

use tracing::warn;

use crate::instructions::LedInstr;
use crate::leds::LedStrip;
use crate::parallel::operation::Operation;

/// Single-slot LED instruction queue (parallels `InstructionQueue`).
pub struct LedQueue {
    inner: Mutex<VecDeque<LedInstr>>,
    maxsize: usize,
}

impl LedQueue {
    #[must_use]
    pub fn new(maxsize: usize) -> Self {
        Self { inner: Mutex::new(VecDeque::new()), maxsize }
    }

    /// Enqueue; evicts oldest if full.
    pub fn put(&self, item: LedInstr) {
        let mut g = self.inner.lock().expect("led queue poisoned");
        if self.maxsize > 0 { while g.len() >= self.maxsize { g.pop_front(); } }
        g.push_back(item);
    }

    /// Pop front, or `None` if empty.
    pub fn get_nowait(&self) -> Option<LedInstr> {
        self.inner.lock().expect("led queue poisoned").pop_front()
    }
}

/// Parallel operation that consumes `LedInstr`s and renders effects.
pub struct LedOperation {
    strip: LedStrip,
    queue: std::sync::Arc<LedQueue>,
    alive_interval_secs: f64,
    next_alive: Instant,
    name: String,
}

impl LedOperation {
    /// Build with an already-constructed strip; queue starts empty.
    #[must_use]
    pub fn new(strip: LedStrip, alive_interval_secs: f64) -> Self {
        warn!("LedOperation initialized");
        Self {
            strip,
            queue: std::sync::Arc::new(LedQueue::new(1)),
            alive_interval_secs,
            next_alive: Instant::now() + std::time::Duration::from_secs_f64(alive_interval_secs.max(0.0)),
            name: "LedOperation".to_string(),
        }
    }

    /// Clone of the queue handle for external producers.
    #[must_use]
    pub fn queue(&self) -> std::sync::Arc<LedQueue> { std::sync::Arc::clone(&self.queue) }

    /// Convenience: enqueue `SetEffect`.
    pub fn set_effect(&self, name: impl Into<String>) {
        self.queue.put(LedInstr::SetEffect { name: name.into(), done: false });
    }

    fn schedule_alive(&mut self) {
        self.next_alive = Instant::now() + std::time::Duration::from_secs_f64(self.alive_interval_secs.max(0.0));
    }

    fn run_alive_if_due(&mut self) {
        if self.alive_interval_secs <= 0.0 { return; }
        if Instant::now() >= self.next_alive {
            self.strip.set_effect("alive");
            self.schedule_alive();
        }
    }
}

impl Operation for LedOperation {
    fn run_loop(&mut self) -> bool {
        match self.queue.get_nowait() {
            Some(mut instr) => {
                let LedInstr::SetEffect { ref name, .. } = instr;
                self.strip.set_effect(name);
                instr.mark_done();
                self.schedule_alive();
            }
            None => self.run_alive_if_due(),
        }
        true
    }

    fn on_setup(&mut self) {
        self.strip.set_effect("idle");
        self.schedule_alive();
    }

    fn on_teardown(&mut self) {
        // self.strip.set_effect("off");
    }

    fn name(&self) -> &str { &self.name }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::LedsSchema;
    use crate::leds::{FakeNeopixel, LedStrip};
    use std::collections::HashMap;

    fn cfg() -> LedsSchema {
        let mut zones = HashMap::new();
        zones.insert("left_eye".into(), [1, 4]);
        zones.insert("center".into(), [5, 8]);
        zones.insert("right_eye".into(), [9, 12]);
        let mut colors = HashMap::new();
        colors.insert("off".into(), [0, 0, 0]);
        colors.insert("eye".into(), [0, 80, 255]);
        colors.insert("dim".into(), [0, 20, 60]);
        colors.insert("flash".into(), [0, 80, 255]);
        LedsSchema {
            pin: "D18".into(), count: 14, brightness: 0.3,
            flash_seconds: 0.0, animation_frame_seconds: 0.0, alive_interval: 0.0,
            zones, colors,
        }
    }

    fn make_op() -> LedOperation {
        let strip = LedStrip::new(&cfg(), Box::new(FakeNeopixel::new(14)));
        LedOperation::new(strip, 0.0)
    }

    #[test]
    fn run_loop_consumes_set_effect() {
        let mut op = make_op();
        op.set_effect("idle");
        assert!(op.run_loop());
    }

    #[test]
    fn run_loop_with_empty_queue_returns_true() {
        let mut op = make_op();
        assert!(op.run_loop());
    }
}
