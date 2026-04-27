//! Capabilities map — maps component IDs to their input operations.

use std::collections::HashMap;
use std::sync::Arc;

use crate::parallel::base_driver_operation::BaseDriverOperation;

/// Maps component ID to `BaseDriverOperation`; planners use this to push instructions.
pub type Capabilities = HashMap<String, Arc<BaseDriverOperation>>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instructions::BaseDriverActions;
    use crate::instructions::BaseDriverInstr;
    use crate::parallel::input_operation::InputSink;

    struct NullDriver;

    impl BaseDriverActions for NullDriver {
        fn rotate(&mut self, _speed: f64) {}
        fn strafe(&mut self, _speed: f64) {}
        fn straight(&mut self, _speed: f64) {}
        fn stop_all(&mut self) {}
        fn set_speeds(&mut self, _fl: f64, _fr: f64, _bl: f64, _br: f64) {}
    }

    fn null_op(name: &str) -> Arc<BaseDriverOperation> {
        Arc::new(BaseDriverOperation::new(Box::new(NullDriver) as Box<dyn BaseDriverActions + Send>, name))
    }

    #[test]
    fn test_capabilities_insert_and_get() {
        let op = null_op("base");
        let mut caps: Capabilities = HashMap::new();
        caps.insert("0".to_string(), Arc::clone(&op));
        let retrieved = caps.get("0").expect("should find operation under key '0'");
        retrieved.put(BaseDriverInstr::Straight { value: 10.0, done: false });
        assert_eq!(retrieved.instruction_queue.len(), 1);
    }

    #[test]
    fn test_capabilities_multiple_operations() {
        let mut caps: Capabilities = HashMap::new();
        for i in 0..3_u32 {
            caps.insert(i.to_string(), null_op(&format!("op_{i}")));
        }
        assert_eq!(caps.len(), 3);
        assert!(caps.contains_key("0"));
        assert!(caps.contains_key("1"));
        assert!(caps.contains_key("2"));
    }
}
