/// Abstract base trait for data processors.
pub trait DataProcessor<P, R> {
    /// Compute and return a processed data snapshot.
    fn process(&self, payload: P) -> R;
}
