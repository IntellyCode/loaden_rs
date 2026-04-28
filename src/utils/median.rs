/// Circular-buffer median filter that skips zero values (depth-noise fix).
pub struct Median {
    buffer: Vec<f32>,
    index: usize,
    count: usize,
}

impl Median {
    /// Create a new `Median` with the given circular-buffer capacity.
    #[must_use]
    pub fn new(window_size: usize) -> Self {
        assert!(window_size >= 1, "Median window_size must be >= 1");
        Self { buffer: vec![0.0; window_size], index: 0, count: 0 }
    }

    /// Add a new observation, overwriting the oldest slot.
    pub fn update(&mut self, value: f32) {
        self.buffer[self.index] = value;
        self.index = (self.index + 1) % self.buffer.len();
        if self.count < self.buffer.len() {
            self.count += 1;
        }
    }

    /// Return the median of non-zero buffered values; 0.0 if empty or all zeros.
    #[must_use]
    pub fn value(&self) -> f32 {
        if self.count == 0 {
            return 0.0;
        }
        let mut valid: Vec<f32> = self.buffer[..self.count]
            .iter()
            .copied()
            .filter(|&v| v != 0.0)
            .collect();
        if valid.is_empty() {
            return 0.0;
        }
        let mid = valid.len() / 2;
        if valid.len() % 2 == 1 {
            let (_, m, _) = valid.select_nth_unstable_by(mid, f32::total_cmp);
            *m
        } else {
            let (lower, hi, _) = valid.select_nth_unstable_by(mid, f32::total_cmp);
            let hi_val = *hi;
            let (_, lo, _) = lower.select_nth_unstable_by(mid - 1, f32::total_cmp);
            (hi_val + *lo) / 2.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_median_single_value() {
        let mut m = Median::new(5);
        m.update(3.0);
        assert!((m.value() - 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_median_skips_zeros() {
        let mut m = Median::new(5);
        m.update(0.0);
        m.update(0.0);
        m.update(2.0);
        assert!((m.value() - 2.0).abs() < 1e-6);
    }

    #[test]
    fn test_median_all_zeros_returns_zero() {
        let mut m = Median::new(3);
        m.update(0.0);
        m.update(0.0);
        assert!((m.value()).abs() < 1e-6);
    }

    #[test]
    fn test_median_empty_returns_zero() {
        let m = Median::new(4);
        assert!((m.value()).abs() < 1e-6);
    }

    #[test]
    fn test_median_circular_buffer_evicts_old() {
        let mut m = Median::new(3);
        m.update(1.0);
        m.update(2.0);
        m.update(3.0);
        // buffer full: [1, 2, 3], median = 2
        assert!((m.value() - 2.0).abs() < 1e-6);
        // overwrite oldest (1) with 10
        m.update(10.0);
        // buffer: [10, 2, 3], median = 3
        assert!((m.value() - 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_median_robust_to_spike() {
        let mut m = Median::new(10);
        for _ in 0..9 { m.update(2.0); }
        m.update(8.0);
        // 9 values of 2.0, 1 of 8.0 → median = 2.0
        assert!((m.value() - 2.0).abs() < 0.05);
    }
}
