/// Errors that can arise during motor lifecycle operations.
#[derive(Debug, thiserror::Error)]
pub enum MotorError {
    #[error("motor already running: {0}")]
    AlreadyRunning(String),
    #[error("motor not running: {0}")]
    NotRunning(String),
    #[error("motor configuration error: {0}")]
    Configuration(String),
    #[error("motor error: {0}")]
    Other(String),
}
