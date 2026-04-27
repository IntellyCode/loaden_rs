use std::collections::HashMap;

use crate::instructions::BaseDriverInstr;

/// Mapping from robot-component ID to a list of instructions for that component.
pub type Intent = HashMap<String, Vec<BaseDriverInstr>>;
