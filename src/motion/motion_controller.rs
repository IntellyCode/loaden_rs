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
    pub max_angular_vel: f64,
    pub angle_deadband_max: f64,
    pub angle_deadband_min: f64,
    pub angle_deadband_max_distance: f64,
}

impl From<MotionControllerSchema> for MotionControllerParams {
    fn from(s: MotionControllerSchema) -> Self {
        Self {
            rotation_multiplier: s.rotation_multiplier,
            min_speed: s.min_speed,
            max_speed: s.max_speed,
            min_distance: s.min_distance,
            max_distance: s.max_distance,
            max_angular_vel: s.max_angular_vel,
            angle_deadband_max: s.angle_deadband_max,
            angle_deadband_min: s.angle_deadband_min,
            angle_deadband_max_distance: s.angle_deadband_max_distance,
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
    /// Mirrors `MotionController._target_speed` (Python new branch).
    /// Interpolates from `min_speed` at `min_distance` to `max_speed` at
    /// `max_distance`, clamped at both ends.
    fn target_speed(&self, distance_meters: f64) -> f64 {
        if distance_meters <= self.params.min_distance {
            return 0.0;
        }
        if distance_meters >= self.params.max_distance {
            return self.params.max_speed;
        }
        let ratio = (distance_meters - self.params.min_distance)
            / (self.params.max_distance - self.params.min_distance);
        self.params.min_speed + ratio * (self.params.max_speed - self.params.min_speed)
    }

    /// Compute the dynamic deadband for a given distance.
    ///
    /// Mirrors `MotionController._compute_deadband` in Python new branch.
    fn compute_deadband(&self, distance_meters: f64) -> f64 {
        let d = distance_meters.clamp(self.params.min_distance, self.params.angle_deadband_max_distance);
        let ratio = (d - self.params.min_distance)
            / (self.params.angle_deadband_max_distance - self.params.min_distance).max(f64::EPSILON);
        self.params.angle_deadband_min + ratio * (self.params.angle_deadband_max - self.params.angle_deadband_min)
    }

    /// Compute the raw target angular velocity for a given heading error.
    ///
    /// Mirrors `MotionController._target_angular_vel`.
    fn target_angular_vel(&self, angle_rads: f64, distance_meters: f64) -> f64 {
        let deadband = self.compute_deadband(distance_meters);
        if angle_rads.abs() < deadband {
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
    /// Returns the raw `_target_speed` value — no `min_speed` threshold filter.
    /// Mirrors `MotionController.speed` (Python new branch).
    #[must_use]
    pub fn speed(&self, distance_meters: f64) -> f64 {
        self.target_speed(distance_meters)
    }

    /// Return the angular velocity command for the given heading error and distance.
    ///
    /// Mirrors `MotionController.angular_vel` in Python new branch.
    #[must_use]
    pub fn angular_vel(&self, angle_rads: f64, distance_meters: f64) -> f64 {
        self.target_angular_vel(angle_rads, distance_meters)
    }

    /// Return speed and angular velocity commands together.
    ///
    /// Mirrors `MotionController.control`.
    #[must_use]
    pub fn control(&self, distance_meters: f64, angle_rads: f64) -> (f64, f64) {
        (self.speed(distance_meters), self.angular_vel(angle_rads, distance_meters))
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
    /// Python's `test_motion_controller.py` (new branch).
    fn make_controller() -> MotionController {
        MotionController::new(MotionControllerSchema {
            rotation_multiplier: 25.0,
            max_speed: 100.0,
            min_speed: 20.0,
            min_distance: 0.3,
            max_distance: 3.0,
            max_angular_vel: 10.0,
            angle_deadband_max: 0.05,
            angle_deadband_min: 0.01,
            angle_deadband_max_distance: 1.5,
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
    // Python new branch: min_speed=20, so speed(1.65) ≈ 60.0 (interpolates min→max).
    // ratio = (1.65 - 0.3) / (3.0 - 0.3) = 1.35 / 2.7 = 0.5
    // speed = 20 + 0.5 * (100 - 20) = 20 + 40 = 60
    // -----------------------------------------------------------------------

    #[test]
    fn test_speed_interpolates_linearly_in_range() {
        let controller = make_controller();
        let speed = controller.speed(1.65);
        assert!((speed - 60.0).abs() < 1e-9, "expected ~60.0, got {speed}");
    }

    // -----------------------------------------------------------------------
    // test_angular_vel_returns_zero_inside_deadband
    // distance=3.0 → deadband at max (0.05 at max_distance=1.5, clamped).
    // -----------------------------------------------------------------------

    #[test]
    fn test_angular_vel_returns_zero_inside_deadband() {
        let controller = make_controller();
        // Use distance=3.0, which clamps deadband to angle_deadband_max (0.05).
        assert_eq!(controller.angular_vel(0.0, 3.0), 0.0);
        assert_eq!(controller.angular_vel(0.04, 3.0), 0.0);
        assert_eq!(controller.angular_vel(-0.04, 3.0), 0.0);
    }

    // -----------------------------------------------------------------------
    // test_angular_vel_scales_and_clamps
    // distance=3.0 → deadband clamped to angle_deadband_max (0.05).
    // angle=0.2: 0.2 * 25.0 = 5.0, within max_angular_vel=10.0 → 5.0
    // angle=-0.2: -0.2 * 25.0 = -5.0 → -5.0
    // angle=1.0: 1.0 * 25.0 = 25.0 → clamped to 10.0
    // angle=-1.0: -1.0 * 25.0 = -25.0 → clamped to -10.0
    // -----------------------------------------------------------------------

    #[test]
    fn test_angular_vel_scales_and_clamps() {
        let controller = make_controller();
        let pos = controller.angular_vel(0.2, 3.0);
        assert!((pos - 5.0).abs() < 1e-9, "expected 5.0, got {pos}");

        let neg = controller.angular_vel(-0.2, 3.0);
        assert!((neg - (-5.0)).abs() < 1e-9, "expected -5.0, got {neg}");

        // Clamped at max
        assert_eq!(controller.angular_vel(1.0, 3.0), 10.0);
        assert_eq!(controller.angular_vel(-1.0, 3.0), -10.0);
    }

    // -----------------------------------------------------------------------
    // test_speed_applies_min_speed_threshold
    // Python new branch: no threshold filter — speed interpolates from
    // min_speed=20 starting at min_distance. A distance just above min_distance
    // returns a small positive value (close to min_speed, not 0).
    // The OLD snap-to-zero filter is gone; instead, the ramp starts at min_speed.
    // -----------------------------------------------------------------------

    #[test]
    fn test_speed_applies_min_speed_threshold() {
        let controller = MotionController::new(MotionControllerSchema {
            rotation_multiplier: 25.0,
            max_speed: 100.0,
            min_speed: 20.0,
            min_distance: 0.3,
            max_distance: 3.0,
            max_angular_vel: 10.0,
            angle_deadband_max: 0.05,
            angle_deadband_min: 0.01,
            angle_deadband_max_distance: 1.5,
        });
        // At exactly min_distance: returns 0 (boundary)
        assert_eq!(controller.speed(0.3), 0.0);
        // Just above min_distance: returns a positive value near min_speed (no snap-to-zero)
        let s = controller.speed(0.31);
        assert!(s > 0.0, "expected positive speed just above min_distance, got {s}");
        // The value should be close to min_speed (start of interpolation range)
        assert!(s < 21.0, "expected speed close to min_speed=20, got {s}");
    }

    // -----------------------------------------------------------------------
    // test_angular_vel_dynamic_deadband
    // Replaces old min_angular_vel threshold test.
    // Python new branch: deadband is distance-interpolated.
    //   At min_distance (0.3): deadband = angle_deadband_min (0.01)
    //   At angle_deadband_max_distance (1.5): deadband = angle_deadband_max (0.05)
    //   At intermediate distance: interpolated.
    // -----------------------------------------------------------------------

    #[test]
    fn test_angular_vel_dynamic_deadband() {
        let controller = make_controller();

        // At distance = min_distance (0.3): deadband = angle_deadband_min = 0.01
        // angle=0.005 < 0.01 → 0.0
        assert_eq!(controller.angular_vel(0.005, 0.3), 0.0);
        // angle=0.02 > 0.01 → non-zero
        assert!(controller.angular_vel(0.02, 0.3) != 0.0);

        // At distance = angle_deadband_max_distance (1.5): deadband = angle_deadband_max = 0.05
        // angle=0.04 < 0.05 → 0.0
        assert_eq!(controller.angular_vel(0.04, 1.5), 0.0);
        // angle=0.06 > 0.05 → non-zero
        assert!(controller.angular_vel(0.06, 1.5) != 0.0);

        // At distance > angle_deadband_max_distance: clamped to max deadband (0.05)
        assert_eq!(controller.angular_vel(0.04, 3.0), 0.0);
        assert!(controller.angular_vel(0.06, 3.0) != 0.0);
    }

    // -----------------------------------------------------------------------
    // test_control_returns_speed_and_angular_velocity_together
    // Python test: controller.control(1.65, 0.2) → speed≈60.0, angular_vel≈5.0
    // speed(1.65): ratio=0.5, 20 + 0.5*80 = 60.0
    // angular_vel(0.2, 1.65): deadband at 1.65 < angle_deadband_max_distance(1.5)?
    //   Actually 1.65 > 1.5, so deadband = angle_deadband_max = 0.05
    //   0.2 > 0.05 → 0.2 * 25.0 = 5.0
    // -----------------------------------------------------------------------

    #[test]
    fn test_control_returns_speed_and_angular_velocity_together() {
        let controller = make_controller();
        let (speed, angular_vel) = controller.control(1.65, 0.2);
        assert!((speed - 60.0).abs() < 1e-9, "expected speed ~60.0, got {speed}");
        assert!((angular_vel - 5.0).abs() < 1e-9, "expected angular_vel ~5.0, got {angular_vel}");
    }
}
