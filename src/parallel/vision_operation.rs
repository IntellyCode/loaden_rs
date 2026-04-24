/// Stub VisionOperation — publishes an empty tracks map every iteration.
///
/// Real implementation (with camera + inference + ByteTrack) will land in a
/// later batch.  This stub allows `AutonomousRobot` to compile and run the
/// control loop without any camera hardware.
use std::collections::HashMap;
use std::sync::Arc;

use crate::parallel::context::Context;
use crate::parallel::operation::Operation;
use crate::processing::HumanGuideWorldPoints;

/// Stub VisionOperation that publishes an empty tracks map forever.
pub struct VisionOperation {
    pub context: Arc<Context<HashMap<i32, HumanGuideWorldPoints>>>,
    name: String,
}

impl VisionOperation {
    /// Construct a new `VisionOperation` with its own `Context`.
    pub fn new() -> Self {
        Self {
            context: Arc::new(Context::new()),
            name: "VisionOperation".to_string(),
        }
    }

    /// Return a shared handle to the context so the robot loop can read tracks.
    pub fn context_handle(&self) -> Arc<Context<HashMap<i32, HumanGuideWorldPoints>>> {
        Arc::clone(&self.context)
    }
}

impl Default for VisionOperation {
    fn default() -> Self {
        Self::new()
    }
}

impl Operation for VisionOperation {
    fn run_loop(&mut self) -> bool {
        // Publish an empty snapshot every iteration.
        self.context.write(HashMap::new());
        true
    }

    fn name(&self) -> &str {
        &self.name
    }
}
