/// Factory function for Microprocessor sensors.
///
/// Mirrors `factory/microprocessor.py` — always returns a single
/// `Microprocessor` named `"Microprocessor"`.
use std::sync::Arc;

use crate::config::Config;
use crate::hardware::HardwareContext;
use crate::hardware::sensors::microprocessor::Microprocessor;

use super::SensorError;

/// Build the Microprocessor sensor list from `config` and `ctx`.
///
/// Always returns a `Vec` containing a single `Microprocessor`.
///
/// # Errors
/// This function currently always succeeds; the `Result` wrapper exists for
/// API consistency with other sensor factory functions.
pub fn build_microprocessor(
    _config: &Config,
    ctx: Arc<HardwareContext>,
) -> Result<Vec<Microprocessor>, SensorError> {
    Ok(vec![Microprocessor::new(ctx, "Microprocessor")])
}
