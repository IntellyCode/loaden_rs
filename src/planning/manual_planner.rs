//! `ManualPlanner` — maps controller snapshot values to base-driver instructions.
//!
//! Mirrors `robot/planning/manual_planner.py`.
//!
//! # Design notes
//!
//! The Python planner accepted a `Capabilities` map and searched it for the
//! `BaseDriverOperation` entry by matching on `cls.name == "BaseDriverOperation"`.
//! In Rust, rather than depending on `Capabilities` at construction time we
//! accept the already-resolved operation ID directly (`base_op_id: String`).
//! The caller (`ManualRobot`) performs the one-time lookup; tests trivially pass
//! `"0"` without needing a real `HardwareContext`.

use std::collections::HashMap;

use crate::instructions::base_driver::{Rotate, Stop, Straight, Strafe};
use crate::instructions::BaseDriverInstruction;
use crate::planning::Intent;

/// Dead-band threshold: axis values whose absolute magnitude is below this
/// are treated as zero.
const DEADBAND: f64 = 2.0;

/// Produces a motion `Intent` for each controller snapshot.
pub struct ManualPlanner {
    base_op_id: String,
}

impl ManualPlanner {
    /// Construct a `ManualPlanner` that targets the given operation ID.
    ///
    /// # Parameters
    /// - `base_op_id` — the key under which the `BaseDriverOperation` is
    ///   registered in the `Capabilities` map (typically `"2"` in the
    ///   production robot, `"0"` in tests).
    #[must_use]
    pub fn new(base_op_id: String) -> Self {
        Self { base_op_id }
    }

    /// Produce a motion intent from the current controller snapshot.
    ///
    /// `snapshot` maps input names to their current optional values.
    /// `None` means the signal is present but filtered; a missing key means
    /// the signal was not received at all.
    ///
    /// Mirrors `ManualPlanner.step`.
    #[must_use]
    pub fn step(&self, snapshot: &HashMap<String, Option<f64>>) -> Intent {
        let mut intent: Intent = HashMap::new();

        let instrs = self.base_instructions(snapshot);
        if !instrs.is_empty() {
            intent.insert(self.base_op_id.clone(), instrs);
        }

        intent
    }

    /// Build the list of base-driver instructions from the snapshot.
    ///
    /// Mirrors `ManualPlanner._base_instructions`.
    #[allow(clippy::float_cmp)] // gamepad button values are exactly 0.0 or 1.0 (digital, not computed)
    fn base_instructions(
        &self,
        snapshot: &HashMap<String, Option<f64>>,
    ) -> Vec<Box<dyn BaseDriverInstruction>> {
        let mut instructions: Vec<Box<dyn BaseDriverInstruction>> = Vec::new();
        let mut all_zero = true;
        let mut ltb: usize = 0; // left_thumb_button flag (0 or 1)

        // The Python code iterates `_AXIS_TO_INSTRUCTION` in insertion order.
        // Replicate with explicit key order:
        //   1. left_thumb_button  — sets ltb flag, no instruction emitted
        //   2. left_stick_x       — Strafe (ltb=0) or Rotate (ltb=1)
        //   3. left_stick_y       — Straight (ltb=0) or Straight (ltb=1)
        //   4. x_button           — Stop (only when value == 1)
        //
        // We must process left_thumb_button first so ltb is set before
        // left_stick_x/y are evaluated, matching the Python dict order.
        let key_order = [
            "left_thumb_button",
            "left_stick_x",
            "left_stick_y",
            "x_button",
        ];

        for key in &key_order {
            // Flatten: None-valued entry → skip, same as Python `snapshot.get(key)` returning None.
            let value = match snapshot.get(*key) {
                Some(Some(v)) => *v,
                _ => continue,
            };

            if *key == "x_button" && value == 1.0 {
                instructions.push(Box::new(Stop::new()));
                all_zero = false;
                break;
            } else if *key == "left_thumb_button" {
                if value == 1.0 {
                    ltb = 1;
                }
                continue;
            }

            if value.abs() < DEADBAND {
                continue;
            }

            all_zero = false;

            match *key {
                "left_stick_x" => {
                    if ltb == 0 {
                        instructions.push(Box::new(Strafe::new(value)));
                    } else {
                        instructions.push(Box::new(Rotate::new(value)));
                    }
                }
                "left_stick_y" => {
                    // Both ltb=0 and ltb=1 produce Straight for left_stick_y.
                    instructions.push(Box::new(Straight::new(value)));
                }
                _ => {}
            }
        }

        if all_zero {
            instructions.push(Box::new(Straight::new(0.0)));
        }

        instructions
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn planner() -> ManualPlanner {
        ManualPlanner::new("0".to_string())
    }

    fn snap(pairs: &[(&str, f64)]) -> HashMap<String, Option<f64>> {
        pairs.iter().map(|(k, v)| (k.to_string(), Some(*v))).collect()
    }

    /// Mirrors `test_y_axis_produces_straight_instruction`.
    #[test]
    fn test_y_axis_produces_straight_instruction() {
        let intent = planner().step(&snap(&[("left_stick_y", 50.0)]));
        let instrs = intent.get("0").expect("intent should contain base op");
        assert_eq!(instrs.len(), 1);
        assert_eq!(instrs[0].name(), "Straight");
    }

    /// Mirrors `test_x_axis_produces_strafe_instruction`.
    #[test]
    fn test_x_axis_produces_strafe_instruction() {
        let intent = planner().step(&snap(&[("left_stick_x", 30.0)]));
        let instrs = intent.get("0").expect("intent should contain base op");
        assert_eq!(instrs.len(), 1);
        assert_eq!(instrs[0].name(), "Strafe");
    }

    /// Mirrors `test_x_axis_with_thumb_button_produces_rotate_instruction`.
    #[test]
    fn test_x_axis_with_thumb_button_produces_rotate_instruction() {
        let intent = planner().step(&snap(&[("left_thumb_button", 1.0), ("left_stick_x", 30.0)]));
        let instrs = intent.get("0").expect("intent should contain base op");
        assert_eq!(instrs.len(), 1);
        assert_eq!(instrs[0].name(), "Rotate");
    }

    /// Mirrors `test_x_button_produces_stop_instruction`.
    #[test]
    fn test_x_button_produces_stop_instruction() {
        let intent = planner().step(&snap(&[("x_button", 1.0)]));
        let instrs = intent.get("0").expect("intent should contain base op");
        assert_eq!(instrs.len(), 1);
        assert_eq!(instrs[0].name(), "Stop");
    }

    /// Mirrors `test_deadband_filters_small_values`.
    #[test]
    fn test_deadband_filters_small_values() {
        let intent = planner().step(&snap(&[("left_stick_y", 1.0)]));
        let instrs = intent.get("0").expect("intent should contain base op");
        assert_eq!(instrs.len(), 1);
        // Value is below deadband → all_zero fallback → Straight(0.0)
        assert_eq!(instrs[0].name(), "Straight");
    }

    /// Mirrors `test_empty_snapshot_sends_zero_straight`.
    #[test]
    fn test_empty_snapshot_sends_zero_straight() {
        let intent = planner().step(&HashMap::new());
        let instrs = intent.get("0").expect("intent should contain base op");
        assert_eq!(instrs.len(), 1);
        assert_eq!(instrs[0].name(), "Straight");
    }
}
