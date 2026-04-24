/// Capabilities map — maps component IDs to their input operations.
///
/// Mirrors `robot/parallel/capabilities.py`:
///
/// ```python
/// from .input_operation import InputOperation
/// Capabilities = dict[int | str, InputOperation]
/// ```
///
/// In Rust we use `Arc<BaseDriverOperation>` as the concrete type rather than
/// a trait object, because `BaseDriverOperation` is the only concrete input
/// operation in the runtime path.  Using the concrete type avoids the overhead
/// of an extra trait-object indirection and keeps downcasts unnecessary.
///
/// Keys are `String` (Python's `int | str` union becomes `String` for simplicity
/// — callers use `"0"`, `"1"` etc. when integer IDs are needed).

use std::collections::HashMap;
use std::sync::Arc;

use crate::parallel::base_driver_operation::BaseDriverOperation;

/// A map from component ID to `BaseDriverOperation`.
///
/// External code (planners, executors) looks up an operation by ID and calls
/// `put()` to enqueue an instruction.
pub type Capabilities = HashMap<String, Arc<BaseDriverOperation>>;

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instructions::BaseDriverActions;
    use crate::parallel::input_operation::InputSink;
    use crate::instructions::base_driver::Straight;

    struct NullDriver;

    impl BaseDriverActions for NullDriver {
        fn rotate(&mut self, _speed: f64) {}
        fn strafe(&mut self, _speed: f64) {}
        fn straight(&mut self, _speed: f64) {}
        fn stop_all(&mut self) {}
        fn set_speeds(&mut self, _fl: f64, _fr: f64, _bl: f64, _br: f64) {}
    }

    fn null_op(name: &str) -> Arc<BaseDriverOperation> {
        let driver: Box<dyn BaseDriverActions + Send> = Box::new(NullDriver);
        Arc::new(BaseDriverOperation::new(driver, name))
    }

    /// Smoke test: construct a `Capabilities` map, insert and retrieve an operation.
    #[test]
    fn test_capabilities_insert_and_get() {
        let op = null_op("base");

        let mut caps: Capabilities = HashMap::new();
        caps.insert("0".to_string(), Arc::clone(&op));

        let retrieved = caps.get("0").expect("should find operation under key '0'");
        // Verify we can push an instruction through the retrieved operation.
        retrieved.put(Box::new(Straight::new(10.0)));
        assert_eq!(retrieved.instruction_queue.len(), 1);
    }

    /// Multiple operations can be stored under different keys.
    #[test]
    fn test_capabilities_multiple_operations() {
        let mut caps: Capabilities = HashMap::new();

        for i in 0..3_u32 {
            let op = null_op(&format!("op_{}", i));
            caps.insert(i.to_string(), op);
        }

        assert_eq!(caps.len(), 3);
        assert!(caps.contains_key("0"));
        assert!(caps.contains_key("1"));
        assert!(caps.contains_key("2"));
    }
}
