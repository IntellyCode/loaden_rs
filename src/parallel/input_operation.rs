//! `InputOperation` — shared abstraction for operations that receive instructions.
//!
//! In Python, `InputOperation` is an abstract base that holds an `InstructionQueue`
//! and exposes `put()`.  In Rust we don't create a separate trait layer for the
//! threading lifecycle.  Instead, each concrete input operation (`BaseDriverOperation`)
//! owns its own `Arc<InstructionQueue>` and implements `Operation` directly.
//!
//! The only cross-cutting piece callers need is the ability to push instructions
//! into the operation's queue from the outside (the planner/executor side).
//! That is captured by the `InputSink` trait below.

use crate::instructions::BaseDriverInstruction;

/// Trait that lets external code enqueue instructions into a running operation.
///
/// Concrete input operations expose this so that planners and executors can push
/// commands without holding a reference to the concrete type.
///
/// `Sync` is not required here because `InstructionQueue` uses an internal
/// `Mutex` and is therefore safe to call `put` from multiple threads without
/// the struct itself being `Sync`.
pub trait InputSink: Send {
    /// Enqueue an instruction for execution by this operation's thread.
    fn put(&self, instruction: Box<dyn BaseDriverInstruction>);
}
