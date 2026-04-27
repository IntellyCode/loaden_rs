//! Maps vision tracking snapshots to base-driver motion intents.

use std::fmt::Write as _;
use tracing::debug;

use crate::config::MotionControllerSchema;
use crate::instructions::BaseDriverInstr;
use crate::motion::MotionController;
use crate::planning::Intent;
use crate::processing::HumanGuideWorldPoints;
use crate::utils::EmaScalar;

/// Configuration parameters for the autonomous planner.
pub struct AutonomousParams {
    pub guide_point_smoothing: f64,
    pub lookahead_distance_ratio: f64,
}

/// Produces motion intents from the latest vision-tracked person snapshot.
pub struct AutonomousPlanner {
    pub params: AutonomousParams,
    motion_controller: MotionController,
    base_op_id: String,
    human_depth: EmaScalar,
    guide_point_x: EmaScalar,
    /// EMA for z_guide — denominator in `atan2(xg, zg)`.
    guide_point_z: EmaScalar,
    /// Scratch buffer for Planner:* tab values; avoids per-step allocations.
    tab_buf: String,
}

impl AutonomousPlanner {
    /// Construct an `AutonomousPlanner`.
    #[must_use]
    pub fn new(params: AutonomousParams, motion_params: MotionControllerSchema, base_op_id: String) -> Self {
        let alpha = params.guide_point_smoothing;
        let make_ema = || EmaScalar::new(alpha, 0.0)
            .expect("AutonomousPlanner: guide_point_smoothing must be in (0,1]");
        Self {
            params,
            motion_controller: MotionController::new(motion_params),
            base_op_id,
            human_depth: make_ema(),
            guide_point_x: make_ema(),
            guide_point_z: make_ema(),
            tab_buf: String::with_capacity(16),
        }
    }

    /// Compute a motion intent from the latest vision tracking snapshot.
    pub fn step(&mut self, snapshot: Option<&HumanGuideWorldPoints>) -> Intent {
        let mut intent = Intent::new();
        let instrs = self.base_instructions(snapshot);
        if !instrs.is_empty() {
            intent.insert(self.base_op_id.clone(), instrs);
        }
        intent
    }

    fn base_instructions(&mut self, snapshot: Option<&HumanGuideWorldPoints>) -> Vec<BaseDriverInstr> {
        let Some(snapshot) = snapshot else {
            return vec![BaseDriverInstr::Stop { done: false }];
        };

        self.guide_point_x.update(snapshot.x_guide);
        self.human_depth.update(snapshot.z_human);
        self.guide_point_z.update(snapshot.z_guide);

        let (xg, zh, zg) = (self.guide_point_x.value, self.human_depth.value, self.guide_point_z.value);

        if zh == 0.0 || zg == 0.0 {
            return vec![];
        }

        let heading_angle = xg.atan2(zg);
        let (speed, angular) = self.motion_controller.control(zh, heading_angle);
        debug!(speed = speed, angular = angular, "AutonomousPlanner: control output");
        self.tab_buf.clear(); let _ = write!(self.tab_buf, "{heading_angle:.1}");
        crate::logs::tab("Planner:heading_angle", &self.tab_buf);
        self.tab_buf.clear(); let _ = write!(self.tab_buf, "{speed:.1}");
        crate::logs::tab("Planner:speed", &self.tab_buf);
        self.tab_buf.clear(); let _ = write!(self.tab_buf, "{angular:.1}");
        crate::logs::tab("Planner:angular", &self.tab_buf);

        vec![BaseDriverInstr::SetSpeeds {
            fl: speed + angular,
            fr: speed - angular,
            bl: speed + angular,
            br: speed - angular,
            done: false,
        }]
    }
}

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
            AutonomousParams { guide_point_smoothing: 0.5, lookahead_distance_ratio: 0.5 },
            make_motion_schema(),
            "2".to_string(),
        )
    }

    #[test]
    fn test_empty_snapshot_emits_stop() {
        let intent = make_planner().step(None);
        let instrs = intent.get("2").expect("intent should contain base op");
        assert_eq!(instrs.len(), 1);
        assert_eq!(instrs[0].name(), "Stop");
    }

    #[test]
    fn test_zero_depth_emits_no_instructions() {
        let mut planner = make_planner();
        let snapshot = HumanGuideWorldPoints { x_human: 0.0, y_human: 0.0, z_human: 0.0, x_guide: 0.0, y_guide: 0.0, z_guide: 1.0 };
        assert!(planner.step(Some(&snapshot)).is_empty(), "expected empty intent for zero z_human");

        let mut planner2 = make_planner();
        let snapshot2 = HumanGuideWorldPoints { x_human: 0.0, y_human: 0.0, z_human: 1.0, x_guide: 0.0, y_guide: 0.0, z_guide: 0.0 };
        assert!(planner2.step(Some(&snapshot2)).is_empty(), "expected empty intent for zero z_guide");
    }

    #[test]
    fn test_valid_snapshot_emits_set_speeds() {
        let mut planner = make_planner();
        let snapshot = HumanGuideWorldPoints { x_human: 0.0, y_human: 0.0, z_human: 1.0, x_guide: 0.0, y_guide: 0.0, z_guide: 1.0 };
        for _ in 0..20 {
            let _ = planner.step(Some(&snapshot));
        }
        let intent = planner.step(Some(&snapshot));
        let instrs = intent.get("2").expect("intent should contain base op");
        assert_eq!(instrs.len(), 1);
        assert_eq!(instrs[0].name(), "SetSpeeds");
    }
}
