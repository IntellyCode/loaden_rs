//! Maps vision tracking snapshots to base-driver motion intents via VFH guidance.

use std::cell::RefCell;
use std::fmt::Write as _;
use tracing::debug;

use crate::config::{MotionControllerSchema, VfhGuiderSchema};
use crate::core::{CameraPoint, GuidePoint, MovingEntity};
use crate::guiding::VfhGuiderParams;
use crate::guiding::VfhGuider;
use crate::hardware::Intrinsics;
use crate::instructions::BaseDriverInstr;
use crate::motion::MotionController;
use crate::planning::Intent;
use crate::processing::TrackedPerson;
use crate::utils::EmaScalar;
use crate::vision::projection::PointProjector;
use crate::processing::VisionSnapshot;

/// Configuration parameters for the autonomous planner.
pub struct AutonomousParams {
    pub guide_point_smoothing: f64,
    pub lookahead_distance_ratio: f64,
    pub fallback_depth_meters: f64,
    pub guider_config: VfhGuiderSchema,
}

/// Produces motion intents from the latest vision-tracked person snapshot; owns VFH guider.
pub struct AutonomousPlanner {
    pub params: AutonomousParams,
    motion_controller: MotionController,
    base_op_id: String,
    guider: RefCell<VfhGuider>,
    projector: PointProjector,
    human_depth: EmaScalar,
    guide_point_x: EmaScalar,
    lost_frames: u32,
    /// Scratch buffer for Planner:* tab values; avoids per-step allocations.
    tab_buf: String,
}

impl AutonomousPlanner {
    /// Number of frames without a valid detection before emitting Stop.
    pub const MAX_LOST_FRAMES: u32 = 8;

    /// Construct an `AutonomousPlanner` with intrinsics for VFH and projection.
    #[must_use]
    pub fn new(
        params: AutonomousParams,
        motion_params: MotionControllerSchema,
        base_op_id: String,
        intrinsics: Intrinsics,
        height: usize,
        width: usize,
    ) -> Self {
        let alpha = params.guide_point_smoothing;
        let make_ema = || EmaScalar::new(alpha, 0.0)
            .expect("AutonomousPlanner: guide_point_smoothing must be in (0,1]");
        let guider_params = VfhGuiderParams::from(params.guider_config.clone());
        let guider = VfhGuider::new(guider_params, &intrinsics, height, width);
        Self {
            params,
            motion_controller: MotionController::new(motion_params),
            base_op_id,
            guider: RefCell::new(guider),
            projector: PointProjector::new(intrinsics),
            human_depth: make_ema(),
            guide_point_x: make_ema(),
            lost_frames: 0,
            tab_buf: String::with_capacity(16),
        }
    }

    /// Compute a motion intent from the latest vision tracking snapshot.
    pub fn step(&mut self, snapshot: Option<&TrackedPerson>, depth_snapshot: Option<&VisionSnapshot>) -> Intent {
        let mut intent = Intent::new();
        let instrs = self.base_instructions(snapshot, depth_snapshot);
        if !instrs.is_empty() {
            intent.insert(self.base_op_id.clone(), instrs);
        }
        intent
    }

    fn base_instructions(&mut self, snapshot: Option<&TrackedPerson>, depth_snapshot: Option<&VisionSnapshot>) -> Vec<BaseDriverInstr> {
        let (Some(person), Some(full_snap)) = (snapshot, depth_snapshot) else {
            return self.coast_or_stop();
        };

        let depth = person.depth;
        if depth == 0.0 {
            return self.coast_or_stop();
        }

        let (p1, p2) = person.bbox;
        let center_x = f64::from(p1.x + p2.x) / 2.0;
        let center_y = f64::from(p1.y + p2.y) / 2.0;
        let camera_point = CameraPoint { x: center_x, y: center_y, depth };
        let moving_entity = MovingEntity::from_camera_point(camera_point, person.person_id);

        let guide_point: GuidePoint = if camera_point.depth < self.params.fallback_depth_meters {
            self.guider.borrow_mut().update_angle(&moving_entity);
            GuidePoint { point: CameraPoint { x: 0.0, y: 0.0, depth: 0.0 } }
        } else {
            let x1 = p1.x.max(0) as usize;
            let x2 = p2.x.max(0) as usize;
            self.guider.borrow_mut().point(&moving_entity, x1, x2, &full_snap.depth_frame)
        };

        let human_world = self.projector.deproject(camera_point);
        let guide_world = self.projector.deproject(guide_point.as_camera_point());

        let zh = human_world.z;
        let xg_raw = guide_world.x;
        let zg = guide_world.z;

        self.guide_point_x.update(xg_raw);
        self.human_depth.update(zh);

        let xg = self.guide_point_x.value;
        let zh = self.human_depth.value;

        if zh == 0.0 || zg == 0.0 {
            return self.coast_or_stop();
        }

        self.lost_frames = 0;
        self.tab_buf.clear(); let _ = write!(self.tab_buf, "0");
        crate::logs::tab("Planner:lost_frames", &self.tab_buf);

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

    /// Coast (empty instruction list) for up to `MAX_LOST_FRAMES`, then emit Stop.
    fn coast_or_stop(&mut self) -> Vec<BaseDriverInstr> {
        self.lost_frames += 1;
        self.tab_buf.clear(); let _ = write!(self.tab_buf, "{}", self.lost_frames);
        crate::logs::tab("Planner:lost_frames", &self.tab_buf);
        if self.lost_frames > Self::MAX_LOST_FRAMES {
            return vec![BaseDriverInstr::Stop { done: false }];
        }
        vec![]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::MotionControllerSchema;
    use crate::hardware::camera::{DistortionModel, Intrinsics};

    fn fake_intrinsics() -> Intrinsics {
        Intrinsics {
            width: 64, height: 48, fx: 64.0, fy: 64.0, ppx: 32.0, ppy: 24.0,
            coeffs: [0.0; 5], model: DistortionModel::None,
        }
    }

    fn fake_guider_schema() -> VfhGuiderSchema {
        VfhGuiderSchema {
            angular_resolution_deg: 2.0, top_trim_percent: 0.2, bottom_trim_percent: 0.1,
            robot_width_meters: 0.45, risk_horizon_meters: 1.5, guide_angle_smoothing: 0.9,
        }
    }

    fn make_motion_schema() -> MotionControllerSchema {
        MotionControllerSchema {
            rotation_multiplier: 25.0, min_speed: 20.0, max_speed: 100.0,
            min_distance: 0.3, max_distance: 3.0, max_angular_vel: 10.0,
            angle_deadband_max: 0.05, angle_deadband_min: 0.01, angle_deadband_max_distance: 1.5,
        }
    }

    fn make_planner() -> AutonomousPlanner {
        AutonomousPlanner::new(
            AutonomousParams {
                guide_point_smoothing: 0.5, lookahead_distance_ratio: 0.5,
                fallback_depth_meters: 0.5, guider_config: fake_guider_schema(),
            },
            make_motion_schema(), "2".to_string(), fake_intrinsics(), 48, 64,
        )
    }

    fn make_person(depth: f64) -> TrackedPerson {
        use crate::core::FramePoint;
        TrackedPerson {
            person_id: 1,
            bbox: (FramePoint { x: 20, y: 10 }, FramePoint { x: 40, y: 30 }),
            depth,
        }
    }

    fn make_depth_snapshot(depth_val: u16) -> VisionSnapshot {
        use std::collections::HashMap;
        use std::sync::Arc;
        VisionSnapshot {
            depth_frame: Arc::new(crate::hardware::DepthFrame::new(ndarray::Array2::<u16>::from_elem((48, 64), depth_val))),
            tracks: HashMap::new(),
        }
    }

    #[test]
    fn test_empty_snapshot_coasts_then_stops() {
        let mut planner = make_planner();
        // First MAX_LOST_FRAMES calls should produce empty intent (coasting)
        for _ in 0..AutonomousPlanner::MAX_LOST_FRAMES {
            let intent = planner.step(None, None);
            assert!(intent.is_empty(), "expected coasting (empty intent) within budget");
        }
        // One more should emit Stop
        let intent = planner.step(None, None);
        let instrs = intent.get("2").expect("intent should contain base op after budget exhausted");
        assert_eq!(instrs[0].name(), "Stop");
    }

    #[test]
    fn test_zero_depth_coasts() {
        let mut planner = make_planner();
        let person = make_person(0.0);
        let snap = make_depth_snapshot(0);
        let intent = planner.step(Some(&person), Some(&snap));
        assert!(intent.is_empty(), "zero depth should coast");
    }

    #[test]
    fn test_valid_person_resets_lost_frames() {
        let mut planner = make_planner();
        // Consume some lost-frame budget
        planner.step(None, None);
        planner.step(None, None);
        assert_eq!(planner.lost_frames, 2);
        // Valid person resets the counter
        let person = make_person(2.0);
        let snap = make_depth_snapshot(2000);
        let _ = planner.step(Some(&person), Some(&snap));
        assert_eq!(planner.lost_frames, 0);
    }

    #[test]
    fn test_valid_snapshot_emits_set_speeds() {
        let mut planner = make_planner();
        let person = make_person(1.5);
        let snap = make_depth_snapshot(1500);
        for _ in 0..20 {
            let _ = planner.step(Some(&person), Some(&snap));
        }
        let intent = planner.step(Some(&person), Some(&snap));
        let instrs = intent.get("2").expect("intent should contain base op");
        assert_eq!(instrs[0].name(), "SetSpeeds");
    }

    #[test]
    fn test_fallback_path_emits_empty_or_speeds() {
        // depth < fallback_depth_meters (0.5) → update_angle path, guide point is origin
        // zh and zg will both be ~0 after projection → coast_or_stop is called
        let mut planner = make_planner();
        let person = make_person(0.3);
        let snap = make_depth_snapshot(300);
        // Should coast (no Stop yet) because guide_point is (0,0,0)
        let intent = planner.step(Some(&person), Some(&snap));
        assert!(intent.is_empty(), "fallback depth path with zero guide should coast");
    }
}
