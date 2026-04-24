/// Abstract base trait for data processors.
///
/// Mirrors Python's `DataProcessor` ABC with a single `process` method.
/// Generic over the payload type `P` and the return type `R`.
pub trait DataProcessor<P, R> {
    /// Compute and return a processed data snapshot.
    ///
    /// The returned object must be lightweight and safe to store in a Context.
    fn process(&self, payload: P) -> R;
}
