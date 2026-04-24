use ndarray::Array1;

/// Exponential Moving Average (EMA) calculator for scalar `f64` values.
///
/// # Parameters
/// - `alpha`: Smoothing factor in `(0.0, 1.0]`.
/// - `value`: Current EMA value (starts at `initial`).
pub struct EmaScalar {
    pub alpha: f64,
    pub value: f64,
}

impl EmaScalar {
    /// Create a new `EmaScalar`.
    ///
    /// # Errors
    /// Returns `Err` if `alpha` is not in `(0.0, 1.0]`.
    pub fn new(alpha: f64, initial: f64) -> Result<Self, &'static str> {
        if !(alpha > 0.0 && alpha <= 1.0) {
            return Err("EMA alpha must be 0 < alpha <= 1");
        }
        Ok(Self { alpha, value: initial })
    }

    /// Incorporate a new observation into the moving average.
    pub fn update(&mut self, new_value: f64) {
        self.value += self.alpha * (new_value - self.value);
    }

    /// Return the current EMA value as `f64`.
    #[must_use]
    pub fn as_f64(&self) -> f64 {
        self.value
    }
}

/// Exponential Moving Average (EMA) calculator for vector (`Array1<f64>`) values.
///
/// # Parameters
/// - `alpha`: Smoothing factor in `(0.0, 1.0]`.
/// - `value`: Current EMA vector.
pub struct EmaVec {
    pub alpha: f64,
    pub value: Array1<f64>,
}

impl EmaVec {
    /// Create a new `EmaVec`.
    ///
    /// # Errors
    /// Returns `Err` if `alpha` is not in `(0.0, 1.0]`.
    pub fn new(alpha: f64, initial: Array1<f64>) -> Result<Self, &'static str> {
        if !(alpha > 0.0 && alpha <= 1.0) {
            return Err("EMA alpha must be 0 < alpha <= 1");
        }
        Ok(Self { alpha, value: initial })
    }

    /// Incorporate a new observation vector into the moving average.
    pub fn update(&mut self, new_value: &Array1<f64>) {
        self.value = &self.value + self.alpha * (new_value - &self.value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_constant() {
        let mut ema = EmaScalar::new(0.2, 0.0).unwrap();
        for _ in 0..30 {
            ema.update(10.0);
        }
        let expected = 10.0 * (1.0 - 0.8_f64.powi(30));
        assert_abs_diff_eq!(ema.as_f64(), expected, epsilon = 1e-9);
    }

    #[test]
    fn test_step() {
        let mut ema = EmaScalar::new(0.2, 0.0).unwrap();
        for _ in 0..15 {
            ema.update(10.0);
        }
        for _ in 0..15 {
            ema.update(30.0);
        }
        let first_phase = 10.0 * (1.0 - 0.8_f64.powi(15));
        let expected = 30.0 + (first_phase - 30.0) * 0.8_f64.powi(15);
        assert_abs_diff_eq!(ema.as_f64(), expected, epsilon = 1e-9);
    }

    #[test]
    fn test_noise() {
        let mut ema = EmaScalar::new(0.1, 20.0).unwrap();
        let signals = [20.0, 25.0, 15.0, 24.0, 16.0, 23.0, 17.0, 22.0_f64];
        let mut ema_values = Vec::new();

        for &signal in &signals {
            ema.update(signal);
            ema_values.push(ema.as_f64());
        }

        let raw_change: f64 = signals
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .sum();
        let ema_change: f64 = ema_values
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .sum();

        assert!(ema_change < raw_change);
    }

    #[test]
    fn test_sine() {
        let mut ema = EmaScalar::new(0.15, 10.0).unwrap();
        let signals: Vec<f64> = (0..40)
            .map(|i| 10.0 + 5.0 * (f64::from(i) * 0.3).sin())
            .collect();
        let mut ema_values = Vec::new();

        for &signal in &signals {
            ema.update(signal);
            ema_values.push(ema.as_f64());
        }

        let raw_amplitude = signals[10..]
            .iter()
            .map(|s| (s - 10.0).abs())
            .fold(0.0_f64, f64::max);
        let ema_amplitude = ema_values[10..]
            .iter()
            .map(|v| (v - 10.0).abs())
            .fold(0.0_f64, f64::max);

        assert!(ema_amplitude < raw_amplitude);
    }

    #[test]
    fn test_alpha_zero_raises_value_error() {
        assert!(EmaScalar::new(0.0, 0.0).is_err());
    }

    #[test]
    fn test_alpha_above_one_raises_value_error() {
        assert!(EmaScalar::new(1.5, 0.0).is_err());
    }
}
