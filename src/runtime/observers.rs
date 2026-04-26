//! `DataObservers` type alias — mirrors Python's `dict[int | str, OutputOperation]`.

use std::collections::HashMap;
use std::sync::Arc;

/// Map from component ID to a type-erased observer handle.
pub type DataObservers = HashMap<String, Arc<dyn Send + Sync>>;
