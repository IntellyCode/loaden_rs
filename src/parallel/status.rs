use std::collections::HashMap;
use serde_json::Value;

/// Lifecycle stages for an operation thread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ThreadState {
    Init,
    Running,
    Stopping,
    Stopped,
    Error,
}

/// Combines a lifecycle state with arbitrary key-value metadata.
#[derive(Debug, Clone)]
pub struct ThreadStatus {
    pub state: ThreadState,
    pub metadata: HashMap<String, Value>,
}

impl ThreadStatus {
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: ThreadState::Init,
            metadata: HashMap::new(),
        }
    }
}

impl Default for ThreadStatus {
    fn default() -> Self {
        Self::new()
    }
}
