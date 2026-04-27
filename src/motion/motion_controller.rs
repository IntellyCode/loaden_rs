//! Autonomous motion controller with hysteresis latching.

use crate::config::MotionControllerSchema;

/// Runtime parameters for the motion controller.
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

/// Autonomous motion controller — computes speed and angular velocity commands.
pub struct MotionController {
    pub params: MotionControllerParams,
    /// Latch: remains `true` until distance rises above `min_distance + SPEED_RESUME_MARGIN`.
    speed_stopped: bool,
    /// Latch: remains `true` until `|angle| > deadband + ANGLE_RESUME_MARGIN`.
    angle_zeroed: bool,
}

impl MotionController {
    /// Margin above `min_distance` required to exit the stopped latch.
    pub const SPEED_RESUME_MARGIN: f64 = 0.7;
    /// Margin above the angle deadband required to exit the zeroed latch.
    pub const ANGLE_RESUME_MARGIN: f64 = 0.1;

    /// Construct from a parameter schema; both latches start in the stopped/zeroed state.
    #[must_use]
    pub fn new(params: MotionControllerSchema) -> Self {
        Self { params: MotionControllerParams::from(params), speed_stopped: true, angle_zeroed: true }
    }

    fn target_speed(&mut self, distance_meters: f64) -> f64 {
        if self.speed_stopped {
            if distance_meters < self.params.min_distance + Self::SPEED_RESUME_MARGIN {
                return 0.0;
            }
            self.speed_stopped = false;
        } else if distance_meters <= self.params.min_distance {
            self.speed_stopped = true;
            return 0.0;
        }
        if distance_meters >= self.params.max_distance {
            return self.params.max_speed;
        }
        let ratio = (distance_meters - self.params.min_distance)
            / (self.params.max_distance - self.params.min_distance);
        self.params.min_speed + ratio * (self.params.max_speed - self.params.min_speed)
    }

    fn compute_deadband(&self, distance_meters: f64) -> f64 {
        let d = distance_meters.clamp(self.params.min_distance, self.params.angle_deadband_max_distance);
        let ratio = (d - self.params.min_distance)
            / (self.params.angle_deadband_max_distance - self.params.min_distance).max(f64::EPSILON);
        self.params.angle_deadband_min + ratio * (self.params.angle_deadband_max - self.params.angle_deadband_min)
    }

    fn target_angular_vel(&mut self, angle_rads: f64, distance_meters: f64) -> f64 {
        let deadband = self.compute_deadband(distance_meters);
        let resume_band = deadband + Self::ANGLE_RESUME_MARGIN;
        if self.angle_zeroed {
            if angle_rads.abs() < resume_band {
                return 0.0;
            }
            self.angle_zeroed = false;
        } else if angle_rads.abs() < deadband {
            self.angle_zeroed = true;
            return 0.0;
        }
        let angular_vel = angle_rads * self.params.rotation_multiplier;
        angular_vel.clamp(-self.params.max_angular_vel, self.params.max_angular_vel)
    }

    /// Forward speed command for the given distance.
    #[must_use]
    pub fn speed(&mut self, distance_meters: f64) -> f64 {
        self.target_speed(distance_meters)
    }

    /// Angular velocity command for the given heading error and distance.
    #[must_use]
    pub fn angular_vel(&mut self, angle_rads: f64, distance_meters: f64) -> f64 {
        self.target_angular_vel(angle_rads, distance_meters)
    }

    /// Speed and angular velocity commands together.
    #[must_use]
    pub fn control(&mut self, distance_meters: f64, angle_rads: f64) -> (f64, f64) {
        (self.speed(distance_meters), self.angular_vel(angle_rads, distance_meters))
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;
    use crate::config::MotionControllerSchema;

    fn default_motion_params() -> MotionControllerSchema {
        MotionControllerSchema {
            rotation_multiplier: 25.0,
            max_speed: 100.0,
            min_speed: 20.0,
            min_distance: 0.3,
            max_distance: 3.0,
            max_angular_vel: 10.0,
            angle_deadband_max: 0.05,
            angle_deadband_min: 0.01,
            angle_deadband_max_distance: 1.5,
        }
    }

    fn make_controller() -> MotionController {
        MotionController::new(default_motion_params())
    }

    #[test]
    fn test_init_loads_motion_controller_params() {
        let controller = make_controller();
        assert_eq!(controller.params.max_speed, 100.0);
        assert_eq!(controller.params.min_distance, 0.3);
    }

    #[test]
    fn test_speed_returns_zero_below_min_distance() {
        let mut c = make_controller();
        // Both below min and at min should return 0 (latch starts stopped).
        assert_eq!(c.speed(0.2), 0.0);
        assert_eq!(c.speed(0.3), 0.0);
    }

    #[test]
    fn test_speed_returns_max_at_or_above_max_distance() {
        let mut c = make_controller();
        // Unlatch first (distance > min_distance + SPEED_RESUME_MARGIN = 0.3 + 0.7 = 1.0).
        let _ = c.speed(1.1);
        // Now at or beyond max_distance should return max_speed.
        assert_eq!(c.speed(3.0), 100.0);
        assert_eq!(c.speed(4.0), 100.0);
    }

    #[test]
    fn test_speed_interpolates_linearly_in_range() {
        let mut c = make_controller();
        // Unlatch first.
        let _ = c.speed(5.0);
        let speed = c.speed(1.65);
        assert!((speed - 60.0).abs() < 1e-9, "expected ~60.0, got {speed}");
    }

    #[test]
    fn test_angular_vel_returns_zero_inside_deadband() {
        let mut c = make_controller();
        assert_eq!(c.angular_vel(0.0, 3.0), 0.0);
        // Latch starts zeroed; resume_band = 0.05 + 0.1 = 0.15, so 0.04 stays zeroed.
        assert_eq!(c.angular_vel(0.04, 3.0), 0.0);
        assert_eq!(c.angular_vel(-0.04, 3.0), 0.0);
    }

    #[test]
    fn test_angular_vel_scales_and_clamps() {
        let mut c = make_controller();
        // Unlatch by providing angle above resume_band (>0.15).
        let pos = c.angular_vel(0.2, 3.0);
        assert!((pos - 5.0).abs() < 1e-9, "expected 5.0, got {pos}");

        let neg = c.angular_vel(-0.2, 3.0);
        assert!((neg - (-5.0)).abs() < 1e-9, "expected -5.0, got {neg}");

        assert_eq!(c.angular_vel(1.0, 3.0), 10.0);
        assert_eq!(c.angular_vel(-1.0, 3.0), -10.0);
    }

    #[test]
    fn test_speed_applies_min_speed_threshold() {
        let mut c = make_controller();
        assert_eq!(c.speed(0.3), 0.0);
        // Speed latch still engaged; must cross resume threshold first.
        assert_eq!(c.speed(0.31), 0.0);
        // Unlatch.
        let _ = c.speed(5.0);
        let s = c.speed(0.31);
        assert!(s > 0.0, "expected positive speed just above min_distance, got {s}");
        assert!(s < 21.0, "expected speed close to min_speed=20, got {s}");
    }

    #[test]
    fn test_angular_vel_dynamic_deadband() {
        let mut c = make_controller();
        // Unlatch angle first.
        let _ = c.angular_vel(0.5, 0.3);
        // Now re-latch by going inside deadband.
        let _ = c.angular_vel(0.005, 0.3);

        // Latch engaged: deadband_min = 0.01, resume = 0.01+0.1 = 0.11
        assert_eq!(c.angular_vel(0.005, 0.3), 0.0);
        assert!(c.angular_vel(0.2, 0.3) != 0.0);

        let _ = c.angular_vel(0.003, 0.3); // re-latch
        assert_eq!(c.angular_vel(0.04, 1.5), 0.0);
        assert!(c.angular_vel(0.2, 1.5) != 0.0);

        let _ = c.angular_vel(0.003, 3.0); // re-latch
        assert_eq!(c.angular_vel(0.04, 3.0), 0.0);
        assert!(c.angular_vel(0.2, 3.0) != 0.0);
    }

    #[test]
    fn test_control_returns_speed_and_angular_velocity_together() {
        let mut c = make_controller();
        // Unlatch both.
        let _ = c.speed(5.0);
        let _ = c.angular_vel(0.5, 5.0);
        let (speed, angular_vel) = c.control(1.65, 0.2);
        assert!((speed - 60.0).abs() < 1e-9, "expected speed ~60.0, got {speed}");
        assert!((angular_vel - 5.0).abs() < 1e-9, "expected angular_vel ~5.0, got {angular_vel}");
    }

    #[test]
    fn test_speed_hysteresis_latch_prevents_oscillation() {
        let mut c = make_controller();
        // Starts stopped; won't move below resume_threshold.
        assert_eq!(c.speed(0.9), 0.0); // 0.3 + 0.7 = 1.0; 0.9 < 1.0 → still stopped
        // Cross threshold — unlatch.
        assert!(c.speed(1.1) > 0.0);
        // Fall below min_distance — re-latch.
        assert_eq!(c.speed(0.2), 0.0);
        // Still within resume zone.
        assert_eq!(c.speed(0.9), 0.0);
    }

    #[test]
    fn test_angle_hysteresis_latch_prevents_oscillation() {
        let mut c = make_controller();
        // Starts zeroed; won't move below resume_band = 0.05 + 0.1 = 0.15.
        assert_eq!(c.angular_vel(0.12, 3.0), 0.0);
        // Cross resume band — unlatch.
        assert!(c.angular_vel(0.2, 3.0) != 0.0);
        // Drop inside deadband — re-latch.
        assert_eq!(c.angular_vel(0.03, 3.0), 0.0);
        // Still below resume band.
        assert_eq!(c.angular_vel(0.12, 3.0), 0.0);
    }
}
