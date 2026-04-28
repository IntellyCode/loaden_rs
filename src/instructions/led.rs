//! LED instructions consumed by `LedOperation`.

/// Stack-allocated LED instruction.
#[derive(Debug, Clone)]
pub enum LedInstr {
    /// Trigger a named effect on the strip (e.g. "boot", "target_acquired").
    SetEffect { name: String, done: bool },
}

impl LedInstr {
    /// Short name for logging.
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self { Self::SetEffect { .. } => "SetEffect" }
    }

    /// Mark this instruction as done.
    pub fn mark_done(&mut self) {
        match self { Self::SetEffect { done, .. } => *done = true }
    }

    /// Returns true once executed.
    #[must_use]
    pub fn is_done(&self) -> bool {
        match self { Self::SetEffect { done, .. } => *done }
    }
}
