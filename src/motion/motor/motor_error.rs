/// Errors that can arise during motor lifecycle operations.
///
/// Mirrors `robot/motion/motor/motor_error.py`.  The Python module defined
/// four separate exception classes; in Rust all four collapse into a single
/// enum so callers can match on the variant they care about.
#[derive(Debug, thiserror::Error)]
pub enum MotorError {
    /// Motor was already running when `start` was called.
    #[error("motor already running: {0}")]
    AlreadyRunning(String),

    /// Motor was not running when `stop` was called.
    #[error("motor not running: {0}")]
    NotRunning(String),

    /// Configuration data is invalid or incomplete.
    #[error("motor configuration error: {0}")]
    Configuration(String),

    /// Any other motor-related error not covered by the variants above.
    #[error("motor error: {0}")]
    Other(String),
}
