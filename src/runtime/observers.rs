//! `DataObservers` type alias.
//!
//! Mirrors `robot/runtime/observers.py`:
//! ```python
//! DataObservers = dict[int | str, OutputOperation]
//! ```
//!
//! In Python, `OutputOperation` is an abstract base for operations that publish
//! data (e.g. `ControllerOperation`, `SensorOperation`).  In Rust we don't yet
//! have a shared trait for all output operations, so this type alias is left as
//! a placeholder map keyed by String ID.
//!
//! # Design note
//!
//! The Python runtime uses this map to store observers generically.  In the
//! current Rust port `ManualRobot` holds its `ControllerOperation` directly
//! (not via this alias) because the concrete type is needed to access the
//! `context` handle.  The alias is kept here for completeness and to ease
//! future expansion.

use std::collections::HashMap;
use std::sync::Arc;

use crate::hardware::FakeGamepad;
use crate::parallel::ControllerOperation;

/// A map from component ID to `ControllerOperation` observer.
///
/// Mirrors `DataObservers = dict[int | str, OutputOperation]` — we use the
/// concrete `ControllerOperation<FakeGamepad>` type because it is the only
/// observer in the current runtime path.  Future ports can extend this to a
/// trait-object map.
pub type DataObservers = HashMap<String, Arc<ControllerOperation<FakeGamepad>>>;
