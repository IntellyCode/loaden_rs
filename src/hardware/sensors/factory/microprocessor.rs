/// Factory function for Microprocessor sensors.
use std::sync::Arc;

use crate::config::Config;
use crate::hardware::HardwareContext;
use crate::hardware::sensors::microprocessor::Microprocessor;

use super::SensorError;

/// Build the Microprocessor sensor list from `config` and `ctx`.
///
/// # Errors
/// This function currently always succeeds; the `Result` is for API consistency.
pub fn build_microprocessor(
    _config: &Config,
    ctx: Arc<HardwareContext>,
) -> Result<Vec<Microprocessor>, SensorError> {
    Ok(vec![Microprocessor::new(ctx, "Microprocessor")])
}
