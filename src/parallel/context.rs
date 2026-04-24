use std::sync::Mutex;
use thiserror::Error;

/// Error returned when `read()` is called before any `write()`.
#[derive(Debug, Error)]
#[error("Context is empty. Call write first")]
pub struct EmptyContextError;

struct InnerState<T> {
    buffers: [Option<T>; 2],
    read_index: usize,
    write_index: usize,
    empty: bool,
}

impl<T> InnerState<T> {
    fn new() -> Self {
        Self {
            buffers: [None, None],
            read_index: 1,
            write_index: 0,
            empty: true,
        }
    }
}

/// Thread-safe double-buffered container.
///
/// `write` stores a value into the write slot then swaps the read/write indices
/// under a lock — matching the Python `threading.Lock` + two-slot swap pattern.
/// `read` returns a **clone** of the current snapshot so callers can hold it
/// after the lock is released without racing against the next `write`.
pub struct Context<T> {
    inner: Mutex<InnerState<T>>,
}

impl<T: Clone> Context<T> {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(InnerState::new()),
        }
    }

    /// Write `data` into the write slot, then swap read and write indices.
    ///
    /// # Panics
    /// Panics if the context mutex is poisoned.
    pub fn write(&self, data: T) {
        let mut state = self.inner.lock().expect("Context mutex poisoned");
        state.empty = false;
        let wi = state.write_index;
        state.buffers[wi] = Some(data);
        // Swap indices manually to avoid two simultaneous mutable field borrows.
        let old_read = state.read_index;
        state.read_index = state.write_index;
        state.write_index = old_read;
    }

    /// Return a clone of the current readable snapshot.
    ///
    /// # Errors
    /// Returns [`EmptyContextError`] if no value has been written yet.
    ///
    /// # Panics
    /// Panics if the context mutex is poisoned.
    pub fn read(&self) -> Result<T, EmptyContextError> {
        let state = self.inner.lock().expect("Context mutex poisoned");
        if state.empty {
            return Err(EmptyContextError);
        }
        // SAFETY: empty == false guarantees buffers[read_index] is Some.
        Ok(state.buffers[state.read_index]
            .as_ref()
            .expect("read_index slot empty despite empty=false")
            .clone())
    }
}

impl<T: Clone> Default for Context<T> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_write_then_read_returns_latest_data() {
        let ctx: Context<String> = Context::new();
        ctx.write("value".to_string());
        assert_eq!(ctx.read().unwrap(), "value");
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
        assert_eq!(ctx.read().unwrap(), "second");
    }

    #[test]
    fn test_read_is_stable_between_writes() {
        let ctx: Context<String> = Context::new();
        ctx.write("snapshot".to_string());
        assert_eq!(ctx.read().unwrap(), "snapshot");
        assert_eq!(ctx.read().unwrap(), "snapshot");
    }
}
