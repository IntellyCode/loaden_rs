//! `InputOperation` — shared abstraction for operations that receive instructions.

use crate::instructions::BaseDriverInstruction;

/// Trait that lets external code enqueue instructions into a running operation.
pub trait InputSink: Send {
    /// Enqueue an instruction for execution by this operation's thread.
    fn put(&self, instruction: Box<dyn BaseDriverInstruction>);
}
