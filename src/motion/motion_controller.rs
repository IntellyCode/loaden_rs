//! Autonomous motion controller.
//!
//! Mirrors `robot/motion/motion_controller.py`.  Given a distance (metres)
//! and a heading error (radians), computes a forward speed and angular
//! velocity command that can be passed directly to the base driver.

use crate::config::MotionControllerSchema;

// ---------------------------------------------------------------------------
// MotionControllerParams
// ---------------------------------------------------------------------------

/// Runtime parameters for the motion controller.
///
/// Mirrors `MotionControllerParams` in Python, which was a plain dataclass.
/// Stored by value inside [`MotionController`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionControllerParams {
    pub rotation_multiplier: f64,
    pub min_speed: f64,
    pub max_speed: f64,
    pub min_distance: f64,
    pub max_distance: f64,
    pub min_angular_vel: f64,
    pub max_angular_vel: f64,
    pub angle_deadband: f64,
}

impl From<MotionControllerSchema> for MotionControllerParams {
    fn from(s: MotionControllerSchema) -> Self {
        Self {
            rotation_multiplier: s.rotation_multiplier,
            min_speed: s.min_speed,
            max_speed: s.max_speed,
            min_distance: s.min_distance,
            max_distance: s.max_distance,
            min_angular_vel: s.min_angular_vel,
            max_angular_vel: s.max_angular_vel,
            angle_deadband: s.angle_deadband,
        }
    }
}

// ---------------------------------------------------------------------------
// MotionController
// ---------------------------------------------------------------------------

/// Autonomous motion controller.
///
/// Accepts a `MotionControllerSchema` directly so it can be constructed and
/// tested in isolation, without needing a full `Config` object.  At runtime
/// the caller extracts the schema from `Config::motion_controller()` and
/// passes it here.
pub struct MotionController {
    pub params: MotionControllerParams,
}

impl MotionController {
    /// Construct a `MotionController` from its parameter schema.
    ///
    /// Mirrors `MotionController.__init__` in Python.  The orchestrator's
    /// preferred signature: take `MotionControllerSchema` directly rather than
    /// `&Config`, so tests can pass a minimal schema without constructing a
    /// full config.  Runtime wiring extracts the schema from config first.
    #[must_use]
    pub fn new(params: MotionControllerSchema) -> Self {
        Self {
            params: MotionControllerParams::from(params),
        }
    }

    // -----------------------------------------------------------------------
    // Internal helpers — mirrors Python underscore methods
    // -----------------------------------------------------------------------

    /// Clamp `x` to the range `[lo, hi]`.
    ///
    /// Mirrors `MotionController._clamp`.
    fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
        x.clamp(lo, hi)
    }

    /// Compute the raw target speed for a given distance.
    ///
    /// Mirrors `MotionController._target_speed`.
    fn target_speed(&self, distance_meters: f64) -> f64 {
        if distance_meters <= self.params.min_distance {
            return 0.0;
        }
        if distance_meters >= self.params.max_distance {
            return self.params.max_speed;
        }
        let ratio = (distance_meters - self.params.min_distance)
            / (self.params.max_distance - self.params.min_distance);
        ratio * self.params.max_speed
    }

    /// Compute the raw target angular velocity for a given heading error.
    ///
    /// Mirrors `MotionController._target_angular_vel`.
    fn target_angular_vel(&self, angle_rads: f64) -> f64 {
        if angle_rads.abs() < self.params.angle_deadband {
            return 0.0;
        }
        let angular_vel = angle_rads * self.params.rotation_multiplier;
        Self::clamp(angular_vel, -self.params.max_angular_vel, self.params.max_angular_vel)
    }

    // -----------------------------------------------------------------------
    // Public commands
    // -----------------------------------------------------------------------

    /// Return the forward speed command for the given distance.
    ///
    /// Returns `0.0` if the computed speed is below `min_speed`.
    /// Mirrors `MotionController.speed`.
    #[must_use]
    pub fn speed(&self, distance_meters: f64) -> f64 {
        let speed = self.target_speed(distance_meters);
        if speed >= self.params.min_speed {
            speed
        } else {
            0.0
        }
    }

    /// Return the angular velocity command for the given heading error.
    ///
    /// Returns `0.0` if the computed angular velocity magnitude is below
    /// `min_angular_vel`.  Mirrors `MotionController.angular_vel`.
    #[must_use]
    pub fn angular_vel(&self, angle_rads: f64) -> f64 {
        let angular_vel = self.target_angular_vel(angle_rads);
        if angular_vel.abs() >= self.params.min_angular_vel {
            angular_vel
        } else {
            0.0
        }
    }

    /// Return speed and angular velocity commands together.
    ///
    /// Mirrors `MotionController.control`.
    #[must_use]
    pub fn control(&self, distance_meters: f64, angle_rads: f64) -> (f64, f64) {
        (self.speed(distance_meters), self.angular_vel(angle_rads))
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[allow(clippy::float_cmp)] // controller tests compare exact boundary/clamped values (no accumulated FP error)
mod tests {
    use super::*;
    use crate::config::MotionControllerSchema;

    /// Build a `MotionController` from the canonical PARAMS block used in
    /// Python's `test_motion_controller.py`.
    fn make_controller() -> MotionController {
        MotionController::new(MotionControllerSchema {
            rotation_multiplier: 25.0,
            max_speed: 100.0,
            min_speed: 0.1,
            min_distance: 0.3,
            max_distance: 3.0,
            min_angular_vel: 0.1,
            max_angular_vel: 10.0,
            angle_deadband: 0.05,
        })
    }

    // -----------------------------------------------------------------------
    // test_init_loads_motion_controller_params
    // -----------------------------------------------------------------------

    #[test]
    fn test_init_loads_motion_controller_params() {
        let controller = make_controller();
        assert_eq!(controller.params.max_speed, 100.0);
        assert_eq!(controller.params.min_distance, 0.3);
    }

    // -----------------------------------------------------------------------
    // test_speed_returns_zero_below_min_distance
    // -----------------------------------------------------------------------

    #[test]
    fn test_speed_returns_zero_below_min_distance() {
        let controller = make_controller();
        assert_eq!(controller.speed(0.2), 0.0);
        assert_eq!(controller.speed(0.3), 0.0); // exactly at min_distance
    }

    // -----------------------------------------------------------------------
    // test_speed_returns_max_at_or_above_max_distance
    // -----------------------------------------------------------------------

    #[test]
    fn test_speed_returns_max_at_or_above_max_distance() {
        let controller = make_controller();
        assert_eq!(controller.speed(3.0), 100.0); // exactly at max_distance
        assert_eq!(controller.speed(4.0), 100.0); // beyond max_distance
    }

    // -----------------------------------------------------------------------
    // test_speed_interpolates_linearly_in_range
    // -----------------------------------------------------------------------

    #[test]
    fn test_speed_interpolates_linearly_in_range() {
        let controller = make_controller();
        let speed = controller.speed(1.65);
        assert!((speed - 50.0).abs() < 1e-9, "expected ~50.0, got {speed}");
    }

    // -----------------------------------------------------------------------
    // test_angular_vel_returns_zero_inside_deadband
    // -----------------------------------------------------------------------

    #[test]
    fn test_angular_vel_returns_zero_inside_deadband() {
        let controller = make_controller();
        assert_eq!(controller.angular_vel(0.0), 0.0);
        assert_eq!(controller.angular_vel(0.04), 0.0);
        assert_eq!(controller.angular_vel(-0.04), 0.0);
    }

    // -----------------------------------------------------------------------
    // test_angular_vel_scales_and_clamps
    // -----------------------------------------------------------------------

    #[test]
    fn test_angular_vel_scales_and_clamps() {
        let controller = make_controller();
        let pos = controller.angular_vel(0.2);
        assert!((pos - 5.0).abs() < 1e-9, "expected 5.0, got {pos}");

        let neg = controller.angular_vel(-0.2);
        assert!((neg - (-5.0)).abs() < 1e-9, "expected -5.0, got {neg}");

        // Clamped at max
        assert_eq!(controller.angular_vel(1.0), 10.0);
        assert_eq!(controller.angular_vel(-1.0), -10.0);
    }

    // -----------------------------------------------------------------------
    // test_speed_applies_min_speed_threshold
    // -----------------------------------------------------------------------

    #[test]
    fn test_speed_applies_min_speed_threshold() {
        let controller = MotionController::new(MotionControllerSchema {
            rotation_multiplier: 25.0,
            max_speed: 100.0,
            min_speed: 1.0,
            min_distance: 0.3,
            max_distance: 3.0,
            min_angular_vel: 0.1,
            max_angular_vel: 10.0,
            angle_deadband: 0.05,
        });
        assert_eq!(controller.speed(0.31), 0.0);
        assert!(controller.speed(0.33) > 0.0);
    }

    // -----------------------------------------------------------------------
    // test_angular_vel_applies_min_angular_velocity_threshold
    // -----------------------------------------------------------------------

    #[test]
    fn test_angular_vel_applies_min_angular_velocity_threshold() {
        let controller = MotionController::new(MotionControllerSchema {
            rotation_multiplier: 25.0,
            max_speed: 100.0,
            min_speed: 0.1,
            min_distance: 0.3,
            max_distance: 3.0,
            min_angular_vel: 1.0,
            max_angular_vel: 10.0,
            angle_deadband: 0.05,
        });
        assert_eq!(controller.angular_vel(0.03), 0.0);
        let val = controller.angular_vel(0.051);
        assert!(
            (val - 1.275).abs() < 1e-9,
            "expected 1.275, got {val}"
        );
    }

    // -----------------------------------------------------------------------
    // test_control_returns_speed_and_angular_velocity_together
    // -----------------------------------------------------------------------

    #[test]
    fn test_control_returns_speed_and_angular_velocity_together() {
        let controller = make_controller();
        let (speed, angular_vel) = controller.control(1.65, 0.2);
        assert!((speed - 50.0).abs() < 1e-9, "expected speed ~50.0, got {speed}");
        assert!((angular_vel - 5.0).abs() < 1e-9, "expected angular_vel ~5.0, got {angular_vel}");
    }
}
