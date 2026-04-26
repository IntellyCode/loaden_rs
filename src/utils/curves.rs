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

/// Evaluate a quadratic Bézier with an implicit start at 0 at parameter t (0..1).
#[must_use]
pub fn quadratic_bezier(t: f64, y1: f64, y2: f64) -> f64 {
    2.0 * (1.0 - t) * t * y1 + t * t * y2
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_parabola_2_trend_when_guide_and_human_are_collinear() {
        let (near, far) = (parabola_2_points(1.0, 2.0, 1.0, 4.0, 2.0), parabola_2_points(3.0, 2.0, 1.0, 4.0, 2.0));
        assert!(near > 0.0 && far > near);
    }

    #[test]
    fn test_parabola_2_trend_when_guide_is_left_of_human() {
        let (near, far) = (parabola_2_points(1.0, 2.0, -0.5, 4.0, 1.0), parabola_2_points(3.5, 2.0, -0.5, 4.0, 1.0));
        assert!(near < 0.0 && far > 0.0 && far > near);
    }

    #[test]
    fn test_parabola_2_trend_when_guide_is_right_of_human() {
        let (near, far) = (parabola_2_points(1.0, 2.0, 1.0, 4.0, -1.0), parabola_2_points(3.5, 2.0, 1.0, 4.0, -1.0));
        assert!(near > 0.0 && far < 0.0 && far < near);
    }

    #[test]
    fn test_parabola_3_trend_when_guide_and_human_are_collinear() {
        let (near, far) = (parabola_3_points(1.0, 0.0, 0.0, 2.0, 1.0, 4.0, 2.0), parabola_3_points(3.0, 0.0, 0.0, 2.0, 1.0, 4.0, 2.0));
        assert!(near > 0.0 && far > near);
    }

    #[test]
    fn test_parabola_3_trend_when_guide_is_left_of_human() {
        let (near, far) = (parabola_3_points(1.0, 0.0, 0.0, 2.0, -0.5, 4.0, 1.0), parabola_3_points(3.5, 0.0, 0.0, 2.0, -0.5, 4.0, 1.0));
        assert!(near < 0.0 && far > 0.0 && far > near);
    }

    #[test]
    fn test_parabola_3_trend_when_guide_is_right_of_human() {
        let (near, far) = (parabola_3_points(1.0, 0.0, 0.0, 2.0, 1.0, 4.0, -1.0), parabola_3_points(3.5, 0.0, 0.0, 2.0, 1.0, 4.0, -1.0));
        assert!(near > 0.0 && far < 0.0 && far < near);
    }

    #[test]
    fn test_quadratic_bezier_trend_when_guide_and_human_are_collinear() {
        let (near, far) = (quadratic_bezier(0.25, 1.0, 2.0), quadratic_bezier(0.75, 1.0, 2.0));
        assert!(near > 0.0 && far > near);
    }

    #[test]
    fn test_quadratic_bezier_trend_when_guide_is_left_of_human() {
        let (near, far) = (quadratic_bezier(0.25, -0.5, 1.0), quadratic_bezier(0.875, -0.5, 1.0));
        assert!(near < 0.0 && far > 0.0 && far > near);
    }

    #[test]
    fn test_quadratic_bezier_trend_when_guide_is_right_of_human() {
        let (near, far) = (quadratic_bezier(0.25, 1.0, -1.0), quadratic_bezier(0.875, 1.0, -1.0));
        assert!(near > 0.0 && far < 0.0 && far < near);
    }

    #[test]
    fn test_parabola_2_points_returns_expected_value() {
        assert_abs_diff_eq!(parabola_2_points(3.0, 2.0, 1.0, 4.0, 2.0), 1.5, epsilon = 1e-6);
    }

    #[test]
    fn test_parabola_3_points_returns_expected_value() {
        assert_abs_diff_eq!(parabola_3_points(3.0, 0.0, 0.0, 2.0, 1.0, 4.0, 2.0), 1.5, epsilon = 1e-6);
    }

    #[test]
    fn test_quadratic_bezier_returns_expected_value() {
        assert_abs_diff_eq!(quadratic_bezier(0.5, 2.0, 4.0), 2.0, epsilon = 1e-6);
    }
}
