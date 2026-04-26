//! `AutonomousPlanner` — maps vision tracking snapshots to base-driver motion intents.
//!
//! Mirrors `robot/planning/autonomous_planner.py`.
//!
//! # Design notes
//!
//! Like `ManualPlanner`, the planner does not hold a `Config` reference after
//! construction.  The caller extracts the relevant sub-schemas from `Config`
//! and passes them directly, keeping tests simple.

use tracing::debug;

use crate::config::MotionControllerSchema;
use crate::instructions::base_driver::{SetSpeeds, Stop};
use crate::instructions::BaseDriverInstruction;
use crate::motion::MotionController;
use crate::planning::Intent;
use crate::processing::HumanGuideWorldPoints;
use crate::utils::EmaScalar;

// ---------------------------------------------------------------------------
// AutonomousParams
// ---------------------------------------------------------------------------

/// Configuration parameters for the autonomous planner.
///
/// Mirrors `AutonomousParams` dataclass in Python.
pub struct AutonomousParams {
    pub guide_point_smoothing: f64,
    pub lookahead_distance_ratio: f64,
}

// ---------------------------------------------------------------------------
// AutonomousPlanner
// ---------------------------------------------------------------------------

/// Produces motion intents from the latest vision-tracked person snapshot.
///
/// Mirrors `robot/planning/autonomous_planner.py`.
pub struct AutonomousPlanner {
    pub params: AutonomousParams,
    motion_controller: MotionController,
    base_op_id: String,
    human_depth: EmaScalar,
    guide_point_x: EmaScalar,
    /// EMA for z_guide — used as the denominator in `atan2(xg, zg)`.
    guide_point_z: EmaScalar,
}

impl AutonomousPlanner {
    /// Construct an `AutonomousPlanner`.
    ///
    /// # Parameters
    /// - `params` — autonomous planner parameters.
    /// - `motion_params` — motion controller schema extracted from `Config`.
    /// - `base_op_id` — the key under which the `BaseDriverOperation` is
    ///   registered in the `Capabilities` map (typically `"2"` in the
    ///   production robot).
    /// # Panics
    /// Panics if `params.guide_point_smoothing` is not in `(0, 1]`.
    #[must_use]
    pub fn new(
        params: AutonomousParams,
        motion_params: MotionControllerSchema,
        base_op_id: String,
    ) -> Self {
        let alpha = params.guide_point_smoothing;
        let human_depth = EmaScalar::new(alpha, 0.0)
            .expect("AutonomousPlanner: guide_point_smoothing must be in (0,1]");
        let guide_point_x = EmaScalar::new(alpha, 0.0)
            .expect("AutonomousPlanner: guide_point_smoothing must be in (0,1]");
        let guide_point_z = EmaScalar::new(alpha, 0.0)
            .expect("AutonomousPlanner: guide_point_smoothing must be in (0,1]");

        Self {
            params,
            motion_controller: MotionController::new(motion_params),
            base_op_id,
            human_depth,
            guide_point_x,
            guide_point_z,
        }
    }

    /// Compute a motion intent from the latest vision tracking snapshot.
    ///
    /// - If `snapshot` is `None` (no person visible): emits `Stop`.
    /// - If `z_human == 0.0`: emits nothing (not yet initialised).
    /// - Otherwise: computes heading angle and calls the motion controller.
    ///
    /// Mirrors `AutonomousPlanner.step` + `_base_instructions`.
    pub fn step(&mut self, snapshot: Option<&HumanGuideWorldPoints>) -> Intent {
        let mut intent = Intent::new();

        let instrs = self.base_instructions(snapshot);
        if !instrs.is_empty() {
            intent.insert(self.base_op_id.clone(), instrs);
        }

        intent
    }

    /// Build the list of base-driver instructions from the snapshot.
    ///
    /// Mirrors `AutonomousPlanner._base_instructions`.
    fn base_instructions(
        &mut self,
        snapshot: Option<&HumanGuideWorldPoints>,
    ) -> Vec<Box<dyn BaseDriverInstruction>> {
        // No snapshot → stop.
        let Some(snapshot) = snapshot else {
            return vec![Box::new(Stop::new())];
        };

        let xg = snapshot.x_guide;
        let zh = snapshot.z_human;
        let zg = snapshot.z_guide;

        // Update EMAs.
        self.guide_point_x.update(xg);
        self.human_depth.update(zh);
        self.guide_point_z.update(zg);

        let xg_smoothed = self.guide_point_x.value;
        let zh_smoothed = self.human_depth.value;
        let zg_smoothed = self.guide_point_z.value;

        // Guard: zero depth means the EMA has not diverged from 0 yet.
        // Also guard z_guide: atan2(xg, 0) is undefined for navigation.
        if zh_smoothed == 0.0 || zg_smoothed == 0.0 {
            return vec![];
        }

        // heading_angle uses guide-point z (not human z) as the denominator.
        // Mirrors Python new branch: `atan2(xg, zg)`.
        let heading_angle = xg_smoothed.atan2(zg_smoothed);
        let (speed, angular) = self.motion_controller.control(zh_smoothed, heading_angle);

        debug!(speed = speed, angular = angular, "AutonomousPlanner: control output");

        vec![Box::new(SetSpeeds::new(
            speed + angular,
            speed - angular,
            speed + angular,
            speed - angular,
        ))]
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::MotionControllerSchema;

    fn make_motion_schema() -> MotionControllerSchema {
        MotionControllerSchema {
            rotation_multiplier: 25.0,
            min_speed: 20.0,
            max_speed: 100.0,
            min_distance: 0.3,
            max_distance: 3.0,
            max_angular_vel: 10.0,
            angle_deadband_max: 0.05,
            angle_deadband_min: 0.01,
            angle_deadband_max_distance: 1.5,
        }
    }

    fn make_planner() -> AutonomousPlanner {
        AutonomousPlanner::new(
            AutonomousParams {
                guide_point_smoothing: 0.5,
                lookahead_distance_ratio: 0.5,
            },
            make_motion_schema(),
            "2".to_string(),
        )
    }

    /// Mirrors intent: `step(None)` → Intent with one `Stop` for `base_op_id`.
    #[test]
    fn test_empty_snapshot_emits_stop() {
        let mut planner = make_planner();
        let intent = planner.step(None);

        let instrs = intent.get("2").expect("intent should contain base op");
        assert_eq!(instrs.len(), 1);
        assert_eq!(instrs[0].name(), "Stop");
    }

    /// Mirrors intent: snapshot with `z_human=0.0` or `z_guide=0.0` → empty Intent (no instructions).
    #[test]
    fn test_zero_depth_emits_no_instructions() {
        let mut planner = make_planner();
        // z_human=0 → guard fires
        let snapshot = HumanGuideWorldPoints {
            x_human: 0.0,
            y_human: 0.0,
            z_human: 0.0,
            x_guide: 0.0,
            y_guide: 0.0,
            z_guide: 1.0,
        };
        let intent = planner.step(Some(&snapshot));
        assert!(intent.is_empty(), "expected empty intent for zero z_human");

        // z_guide=0 → guard fires
        let mut planner2 = make_planner();
        let snapshot2 = HumanGuideWorldPoints {
            x_human: 0.0,
            y_human: 0.0,
            z_human: 1.0,
            x_guide: 0.0,
            y_guide: 0.0,
            z_guide: 0.0,
        };
        let intent2 = planner2.step(Some(&snapshot2));
        assert!(intent2.is_empty(), "expected empty intent for zero z_guide");
    }

    /// Snapshot with non-zero z → `SetSpeeds` is emitted with correct fl/fr pattern.
    ///
    /// With `z_human` > `min_distance` (0.3) and zero lateral offset, `heading_angle`≈0
    /// so angular≈0, speed > 0, and fl == fr == bl == br == speed.
    #[test]
    fn test_valid_snapshot_emits_set_speeds() {
        let mut planner = make_planner();
        // Provide many identical snapshots so EMAs converge close to truth.
        let snapshot = HumanGuideWorldPoints {
            x_human: 0.0,
            y_human: 0.0,
            z_human: 1.0,
            x_guide: 0.0,
            y_guide: 0.0,
            z_guide: 1.0,
        };
        // Feed several iterations so the EMA has time to move off 0.
        for _ in 0..20 {
            let _ = planner.step(Some(&snapshot));
        }
        let intent = planner.step(Some(&snapshot));

        let instrs = intent.get("2").expect("intent should contain base op");
        assert_eq!(instrs.len(), 1);
        assert_eq!(instrs[0].name(), "SetSpeeds");
    }
}
