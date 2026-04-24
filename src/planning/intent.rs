use std::collections::HashMap;

use crate::instructions::BaseDriverInstruction;

/// Mapping from robot-component ID to a list of instructions for that component.
///
/// Mirrors `robot/planning/intent.py` — Python uses `dict[int | str, List[Instruction]]`.
/// In Rust, integer IDs are stringified so all keys are `String`.
pub type Intent = HashMap<String, Vec<Box<dyn BaseDriverInstruction>>>;
