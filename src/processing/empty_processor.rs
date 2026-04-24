use super::data_processor::DataProcessor;

/// A no-op processor that returns the payload unchanged.
///
/// Mirrors Python's `EmptyProcessor`.
pub struct EmptyProcessor;

impl<T> DataProcessor<T, T> for EmptyProcessor {
    /// Return the payload unchanged.
    fn process(&self, payload: T) -> T {
        payload
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_empty_processor_returns_payload_unchanged() {
        let processor = EmptyProcessor;
        assert_eq!(processor.process(42_i32), 42);
    }

    #[test]
    fn test_empty_processor_with_string() {
        let processor = EmptyProcessor;
        assert_eq!(processor.process("hello"), "hello");
    }
}
