//! `DataObservers` type alias.
//!
//! Mirrors `robot/runtime/observers.py`:
//! ```python
//! DataObservers = dict[int | str, OutputOperation]
//! ```
//!
//! In Python, `OutputOperation` is an abstract base for operations that publish
//! data (e.g. `ControllerOperation`, `SensorOperation`).  In Rust we don't yet
//! have a shared trait for all output operations, so this type alias uses the
//! existing `Operation` trait as the common abstraction.
//!
//! # Design note
//!
//! The previous definition hardcoded `ControllerOperation<FakeGamepad>`, which
//! would break on real-hardware builds where the gamepad type differs.  Using
//! `Arc<dyn Send + Sync>` (or a trait object of `Operation`) as the value type
//! removes that coupling.
//!
//! `Operation` is not object-safe as-is because its blanket implementations
//! require `'static` bounds; however `Arc<dyn Send + Sync>` is sufficient here
//! because `DataObservers` is currently unused in any consumer (the
//! `ManualRobot` holds its `ControllerOperation` directly).  A richer
//! `ObserverTrait` can be introduced later without breaking this boundary.

use std::collections::HashMap;
use std::sync::Arc;

/// A map from component ID to a type-erased observer handle.
///
/// Mirrors `DataObservers = dict[int | str, OutputOperation]`.  The value is
/// `Arc<dyn Send + Sync>` so that `ControllerOperation<G>` for any `G: Gamepad`
/// can be stored without hardcoding the gamepad type.
pub type DataObservers = HashMap<String, Arc<dyn Send + Sync>>;
