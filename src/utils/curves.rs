/// Evaluate a parabola defined by three (x, y) points at position x.
#[must_use]
pub fn parabola_3_points(x: f64, x1: f64, y1: f64, x2: f64, y2: f64, x3: f64, y3: f64) -> f64 {
    y1 + (y2 - y1) / (x2 - x1) * (x - x1)
        + ((y3 - y2) / ((x3 - x1) * (x3 - x2)) - (y2 - y1) / ((x3 - x1) * (x2 - x1)))
            * (x - x1)
            * (x - x2)
}

/// Evaluate a parabola passing through the origin and two given points at position x.
#[must_use]
pub fn parabola_2_points(x: f64, x2: f64, y2: f64, x3: f64, y3: f64) -> f64 {
    parabola_3_points(x, 0.0, 0.0, x2, y2, x3, y3)
}

/// Evaluate a quadratic Bézier curve with an implicit start at 0 at parameter t (0..1).
///
/// # Parameters
/// - `t`: Curve parameter in the range 0..1.
/// - `y1`: Control point value.
/// - `y2`: End point value.
///
/// # Returns
/// Interpolated value at t.
#[must_use]
pub fn quadratic_bezier(t: f64, y1: f64, y2: f64) -> f64 {
    2.0 * (1.0 - t) * t * y1 + t * t * y2
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    // Helper mirroring Python's _parabola_value
    fn parabola_value_2(z: f64, guide: (f64, f64), human: (f64, f64)) -> f64 {
        let (zg, xg) = guide;
        let (zh, xh) = human;
        parabola_2_points(z, zg, xg, zh, xh)
    }

    fn parabola_value_3(z: f64, guide: (f64, f64), human: (f64, f64)) -> f64 {
        let (zg, xg) = guide;
        let (zh, xh) = human;
        parabola_3_points(z, 0.0, 0.0, zg, xg, zh, xh)
    }

    #[test]
    fn test_parabola_2_trend_when_guide_and_human_are_collinear() {
        let guide = (2.0, 1.0);
        let human = (4.0, 2.0);
        let near_value = parabola_value_2(1.0, guide, human);
        let far_value = parabola_value_2(3.0, guide, human);
        assert!(near_value > 0.0);
        assert!(far_value > near_value);
    }

    #[test]
    fn test_parabola_3_trend_when_guide_and_human_are_collinear() {
        let guide = (2.0, 1.0);
        let human = (4.0, 2.0);
        let near_value = parabola_value_3(1.0, guide, human);
        let far_value = parabola_value_3(3.0, guide, human);
        assert!(near_value > 0.0);
        assert!(far_value > near_value);
    }

    #[test]
    fn test_parabola_2_trend_when_guide_is_left_of_human() {
        let guide = (2.0, -0.5);
        let human = (4.0, 1.0);
        let near_value = parabola_value_2(1.0, guide, human);
        let far_value = parabola_value_2(3.5, guide, human);
        assert!(near_value < 0.0);
        assert!(far_value > 0.0);
        assert!(far_value > near_value);
    }

    #[test]
    fn test_parabola_3_trend_when_guide_is_left_of_human() {
        let guide = (2.0, -0.5);
        let human = (4.0, 1.0);
        let near_value = parabola_value_3(1.0, guide, human);
        let far_value = parabola_value_3(3.5, guide, human);
        assert!(near_value < 0.0);
        assert!(far_value > 0.0);
        assert!(far_value > near_value);
    }

    #[test]
    fn test_parabola_2_trend_when_guide_is_right_of_human() {
        let guide = (2.0, 1.0);
        let human = (4.0, -1.0);
        let near_value = parabola_value_2(1.0, guide, human);
        let far_value = parabola_value_2(3.5, guide, human);
        assert!(near_value > 0.0);
        assert!(far_value < 0.0);
        assert!(far_value < near_value);
    }

    #[test]
    fn test_parabola_3_trend_when_guide_is_right_of_human() {
        let guide = (2.0, 1.0);
        let human = (4.0, -1.0);
        let near_value = parabola_value_3(1.0, guide, human);
        let far_value = parabola_value_3(3.5, guide, human);
        assert!(near_value > 0.0);
        assert!(far_value < 0.0);
        assert!(far_value < near_value);
    }

    #[test]
    fn test_quadratic_bezier_trend_when_guide_and_human_are_collinear() {
        let near_value = quadratic_bezier(0.25, 1.0, 2.0);
        let far_value = quadratic_bezier(0.75, 1.0, 2.0);
        assert!(near_value > 0.0);
        assert!(far_value > near_value);
    }

    #[test]
    fn test_quadratic_bezier_trend_when_guide_is_left_of_human() {
        let near_value = quadratic_bezier(0.25, -0.5, 1.0);
        let far_value = quadratic_bezier(0.875, -0.5, 1.0);
        assert!(near_value < 0.0);
        assert!(far_value > 0.0);
        assert!(far_value > near_value);
    }

    #[test]
    fn test_quadratic_bezier_trend_when_guide_is_right_of_human() {
        let near_value = quadratic_bezier(0.25, 1.0, -1.0);
        let far_value = quadratic_bezier(0.875, 1.0, -1.0);
        assert!(near_value > 0.0);
        assert!(far_value < 0.0);
        assert!(far_value < near_value);
    }

    #[test]
    fn test_parabola_2_points_returns_expected_value() {
        let result = parabola_2_points(3.0, 2.0, 1.0, 4.0, 2.0);
        assert_abs_diff_eq!(result, 1.5, epsilon = 1e-6);
    }

    #[test]
    fn test_parabola_3_points_returns_expected_value() {
        let result = parabola_3_points(3.0, 0.0, 0.0, 2.0, 1.0, 4.0, 2.0);
        assert_abs_diff_eq!(result, 1.5, epsilon = 1e-6);
    }

    #[test]
    fn test_quadratic_bezier_returns_expected_value() {
        let result = quadratic_bezier(0.5, 2.0, 4.0);
        assert_abs_diff_eq!(result, 2.0, epsilon = 1e-6);
    }
}
