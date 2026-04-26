use std::collections::HashMap;

use crate::instructions::BaseDriverInstruction;

/// Mapping from robot-component ID to a list of instructions for that component.
pub type Intent = HashMap<String, Vec<Box<dyn BaseDriverInstruction>>>;
