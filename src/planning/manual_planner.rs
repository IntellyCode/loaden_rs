//! Maps controller snapshot values to base-driver instructions.

use std::collections::HashMap;

use crate::instructions::BaseDriverInstr;
use crate::planning::Intent;

/// Dead-band threshold: axis values below this magnitude are treated as zero.
const DEADBAND: f64 = 2.0;

/// Produces a motion `Intent` for each controller snapshot.
pub struct ManualPlanner {
    base_op_id: String,
    prev_y_button: i32,
}

impl ManualPlanner {
    /// Construct targeting the given operation ID.
    #[must_use]
    pub fn new(base_op_id: String) -> Self {
        Self { base_op_id, prev_y_button: 0 }
    }

    /// Produce a motion intent from the current controller snapshot.
    #[must_use]
    pub fn step(&mut self, snapshot: &HashMap<String, Option<f64>>) -> Intent {
        let mut intent: Intent = HashMap::new();
        let instrs = self.base_instructions(snapshot);
        if !instrs.is_empty() {
            intent.insert(self.base_op_id.clone(), instrs);
        }
        intent
    }

    #[allow(clippy::float_cmp)]
    fn base_instructions(&mut self, snapshot: &HashMap<String, Option<f64>>) -> Vec<BaseDriverInstr> {
        let mut instructions: Vec<BaseDriverInstr> = Vec::new();
        let mut all_zero = true;
        let mut ltb: usize = 0;

        // Process keys in insertion order to match Python dict order.
        for key in &["left_thumb_button", "left_stick_x", "left_stick_y", "x_button", "y_button"] {
            let value = match snapshot.get(*key) {
                Some(Some(v)) => *v,
                _ => continue,
            };

            if *key == "y_button" {
                let v_int = if value == 1.0 { 1 } else { 0 };
                if v_int == 1 && self.prev_y_button == 0 {
                    instructions.push(BaseDriverInstr::Dance { speed: 40.0, frame: 0 });
                    all_zero = false;
                }
                self.prev_y_button = v_int;
                continue;
            } else if *key == "x_button" && value == 1.0 {
                instructions.push(BaseDriverInstr::Stop { done: false });
                all_zero = false;
                break;
            } else if *key == "left_thumb_button" {
                if value == 1.0 { ltb = 1; }
                continue;
            }

            if value.abs() < DEADBAND { continue; }
            all_zero = false;

            match *key {
                "left_stick_x" => instructions.push(if ltb == 0 {
                    BaseDriverInstr::Strafe { value, done: false }
                } else {
                    BaseDriverInstr::Rotate { value, done: false }
                }),
                "left_stick_y" => instructions.push(BaseDriverInstr::Straight { value, done: false }),
                _ => {}
            }
        }

        if all_zero {
            instructions.push(BaseDriverInstr::Straight { value: 0.0, done: false });
        }

        instructions
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn planner() -> ManualPlanner {
        ManualPlanner::new("0".to_string())
    }

    fn snap(pairs: &[(&str, f64)]) -> HashMap<String, Option<f64>> {
        pairs.iter().map(|(k, v)| (k.to_string(), Some(*v))).collect()
    }

    #[test]
    fn test_y_axis_produces_straight_instruction() {
        let instrs = planner().step(&snap(&[("left_stick_y", 50.0)])).remove("0").unwrap();
        assert_eq!(instrs.len(), 1);
        assert_eq!(instrs[0].name(), "Straight");
    }

    #[test]
    fn test_x_axis_produces_strafe_instruction() {
        let instrs = planner().step(&snap(&[("left_stick_x", 30.0)])).remove("0").unwrap();
        assert_eq!(instrs.len(), 1);
        assert_eq!(instrs[0].name(), "Strafe");
    }

    #[test]
    fn test_x_axis_with_thumb_button_produces_rotate_instruction() {
        let instrs = planner().step(&snap(&[("left_thumb_button", 1.0), ("left_stick_x", 30.0)])).remove("0").unwrap();
        assert_eq!(instrs.len(), 1);
        assert_eq!(instrs[0].name(), "Rotate");
    }

    #[test]
    fn test_x_button_produces_stop_instruction() {
        let instrs = planner().step(&snap(&[("x_button", 1.0)])).remove("0").unwrap();
        assert_eq!(instrs.len(), 1);
        assert_eq!(instrs[0].name(), "Stop");
    }

    #[test]
    fn test_deadband_filters_small_values() {
        let instrs = planner().step(&snap(&[("left_stick_y", 1.0)])).remove("0").unwrap();
        assert_eq!(instrs.len(), 1);
        assert_eq!(instrs[0].name(), "Straight");
    }

    #[test]
    fn test_empty_snapshot_sends_zero_straight() {
        let instrs = planner().step(&HashMap::new()).remove("0").unwrap();
        assert_eq!(instrs.len(), 1);
        assert_eq!(instrs[0].name(), "Straight");
    }

    #[test]
    fn test_y_button_rising_edge_emits_dance() {
        let mut p = planner();
        // First press: rising edge → Dance.
        let instrs = p.step(&snap(&[("y_button", 1.0)])).remove("0").unwrap();
        assert_eq!(instrs.len(), 1);
        assert_eq!(instrs[0].name(), "Dance");
        // Hold: no new Dance.
        let instrs2 = p.step(&snap(&[("y_button", 1.0)])).remove("0").unwrap();
        assert_eq!(instrs2[0].name(), "Straight"); // all_zero path
        // Release then press again: new Dance.
        let _ = p.step(&snap(&[("y_button", 0.0)]));
        let instrs3 = p.step(&snap(&[("y_button", 1.0)])).remove("0").unwrap();
        assert_eq!(instrs3[0].name(), "Dance");
    }
}
