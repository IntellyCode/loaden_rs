use std::sync::Arc;

use arc_swap::ArcSwapOption;
use thiserror::Error;

/// Error returned when `read()` is called before any `write()`.
#[derive(Debug, Error)]
#[error("Context is empty. Call write first")]
pub struct EmptyContextError;

/// Lock-free SPSC snapshot container backed by `ArcSwapOption`.
pub struct Context<T> {
    slot: ArcSwapOption<T>,
}

impl<T> Context<T> {
    /// Create an empty context.
    #[must_use]
    pub fn new() -> Self {
        Self { slot: ArcSwapOption::const_empty() }
    }

    /// Atomically publish `data` as the new readable snapshot.
    pub fn write(&self, data: T) {
        self.slot.store(Some(Arc::new(data)));
    }

    /// Return an `Arc` pointing at the current snapshot (atomic refcount bump, no lock).
    ///
    /// # Errors
    /// Returns [`EmptyContextError`] if no value has been written yet.
    pub fn read(&self) -> Result<Arc<T>, EmptyContextError> {
        self.slot.load_full().ok_or(EmptyContextError)
    }
}

impl<T> Default for Context<T> {
    fn default() -> Self { Self::new() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_write_then_read_returns_latest_data() {
        let ctx: Context<String> = Context::new();
        ctx.write("value".to_string());
        assert_eq!(*ctx.read().unwrap(), "value");
    }

    #[test]
    fn test_read_before_write_raises_error() {
        let ctx: Context<String> = Context::new();
        assert!(ctx.read().is_err());
    }

    #[test]
    fn test_successive_writes_expose_latest_value() {
        let ctx: Context<String> = Context::new();
        ctx.write("first".to_string());
        ctx.write("second".to_string());
        assert_eq!(*ctx.read().unwrap(), "second");
    }

    #[test]
    fn test_read_is_stable_between_writes() {
        let ctx: Context<String> = Context::new();
        ctx.write("snapshot".to_string());
        assert_eq!(*ctx.read().unwrap(), "snapshot");
        assert_eq!(*ctx.read().unwrap(), "snapshot");
    }
}
