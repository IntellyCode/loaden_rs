use std::collections::HashMap;
use std::sync::Arc;

use crate::config::Config;
use crate::input::ControllerSignal;
use super::data_processor::DataProcessor;

/// Normalizes raw controller values to the −100..100 range.
///
/// Mirrors Python's `ControllerProcessor`.
pub struct ControllerProcessor {
    config: Arc<Config>,
}

impl ControllerProcessor {
    /// Create a new processor using the supplied configuration.
    pub fn new(config: Arc<Config>) -> Self {
        Self { config }
    }

    /// Normalize a single named value according to the controller entry in config.
    ///
    /// Returns `Err` if the value is outside the [min, max] range defined in config.
    fn normalize_value(&self, key: &str, value: f64) -> Result<f64, String> {
        let entry = self
            .config
            .get_controller_input(key)
            .ok_or_else(|| format!("unknown controller input '{}'", key))?;

        let max = entry.max.map(|v| v as f64);
        let min = entry.min.map(|v| v as f64);
        let default = entry.default.map(|v| v as f64);
        let inverted = entry.inverted;

        match (min, max) {
            (Some(minm), Some(maxm)) => {
                if value > maxm || value < minm {
                    return Err(format!(
                        "Controller value must be between {} and {} defined in config",
                        minm, maxm
                    ));
                }
                let def = default.unwrap_or(f64::midpoint(minm, maxm));
                let upper = 100.0 * (value - def) / (maxm - def);
                let lower = 100.0 * (value - def) / (def - minm);
                let normalized = if value >= def { upper } else { lower };
                Ok(if inverted { -normalized } else { normalized })
            }
            _ => {
                // No range defined — pass through (or negate if inverted).
                Ok(if inverted { -value } else { value })
            }
        }
    }
}

impl DataProcessor<ControllerSignal, Result<ControllerSignal, String>> for ControllerProcessor {
    /// Normalize every non-`None` entry in the signal.
    ///
    /// Entries whose value is `None` are skipped (filtered out).
    /// Returns `Err` if any value is outside its configured range.
    fn process(&self, payload: ControllerSignal) -> Result<ControllerSignal, String> {
        let mut new_values: HashMap<String, Option<f64>> = HashMap::new();

        for (key, opt_val) in &payload.values {
            let raw = match opt_val {
                Some(v) => *v,
                None => continue, // skip None values
            };
            let normalized = self.normalize_value(key, raw)?;
            new_values.insert(key.clone(), Some(normalized));
        }

        Ok(ControllerSignal::with_values(new_values))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{
        ControllerEntrySchema, BusSchema, LoggingSchema, MotorSchema, RobotConfigSchema,
    };

    /// Build a minimal `Config` containing a single controller entry named "stick".
    fn make_config(
        min: Option<i32>,
        max: Option<i32>,
        default: Option<i32>,
        inverted: bool,
    ) -> Arc<Config> {
        let entry = ControllerEntrySchema {
            name: "stick".to_string(),
            code: "ABS_X".to_string(),
            min,
            max,
            default,
            inverted,
        };
        let schema = RobotConfigSchema {
            motors: vec![MotorSchema {
                name: "left".to_string(),
                rpwm: 17,
                lpwm: 18,
                r_en: 22,
                l_en: 23,
                reversed: None,
            }],
            servos: vec![],
            busses: BusSchema {
                dc_pwm_frequency: 1000,
                dc_pwm_source: "pca".to_string(),
                servo_pwm_frequency: None,
                servo_pwm_source: None,
            },
            logging: LoggingSchema {
                path: None,
                default_level: crate::config::LoggingLevel::Info,
                mode: "default".to_string(),
                module_levels: HashMap::new(),
            },
            controller: vec![entry],
            sleep_time: 0.02,
            sensors: HashMap::new(),
            vision: None,
            autonomous_planner: None,
            autonomous_parameters: None,
            motion_controller: None,
        };
        Arc::new(Config::from_schema(schema))
    }

    fn ranged_config(inverted: bool) -> Arc<Config> {
        // min=0, max=255, default=127 — mirroring _ranged_config() in Python tests
        make_config(Some(0), Some(255), Some(127), inverted)
    }

    fn signal(value: Option<f64>) -> ControllerSignal {
        ControllerSignal::with_values([("stick".to_string(), value)].into_iter().collect())
    }

    // --- 7 ported tests ---

    #[test]
    fn test_value_at_max_normalizes_to_100() {
        let processor = ControllerProcessor::new(ranged_config(false));
        let result = processor.process(signal(Some(255.0))).unwrap();
        let v = result.values["stick"].unwrap();
        assert!((v - 100.0).abs() < 1e-9, "expected 100.0, got {}", v);
    }

    #[test]
    fn test_value_at_min_normalizes_to_negative_100() {
        let processor = ControllerProcessor::new(ranged_config(false));
        let result = processor.process(signal(Some(0.0))).unwrap();
        let v = result.values["stick"].unwrap();
        assert!((v - (-100.0)).abs() < 1e-9, "expected -100.0, got {}", v);
    }

    #[test]
    fn test_value_at_default_normalizes_to_zero() {
        let processor = ControllerProcessor::new(ranged_config(false));
        let result = processor.process(signal(Some(127.0))).unwrap();
        let v = result.values["stick"].unwrap();
        assert!(v.abs() < 1e-9, "expected 0.0, got {}", v);
    }

    #[test]
    fn test_inverted_flips_sign() {
        let processor = ControllerProcessor::new(ranged_config(true));
        let result = processor.process(signal(Some(255.0))).unwrap();
        let v = result.values["stick"].unwrap();
        assert!((v - (-100.0)).abs() < 1e-9, "expected -100.0, got {}", v);
    }

    #[test]
    fn test_out_of_range_returns_err() {
        let processor = ControllerProcessor::new(ranged_config(false));
        let result = processor.process(signal(Some(300.0)));
        assert!(result.is_err(), "expected Err for out-of-range value");
        let msg = result.unwrap_err();
        assert!(
            msg.contains("between"),
            "error message should mention range, got: {}",
            msg
        );
    }

    #[test]
    fn test_no_min_max_passes_value_through() {
        // min=None, max=None → pass-through
        let processor = ControllerProcessor::new(make_config(None, None, None, false));
        let result = processor.process(signal(Some(42.0))).unwrap();
        let v = result.values["stick"].unwrap();
        assert!((v - 42.0).abs() < 1e-9, "expected 42.0, got {}", v);
    }

    #[test]
    fn test_none_values_are_filtered_out() {
        let processor = ControllerProcessor::new(ranged_config(false));
        // Signal with stick=None and an extra key that is also None.
        let mut map: HashMap<String, Option<f64>> = HashMap::new();
        map.insert("stick".to_string(), None);
        // "other" is not in config — but since it's None it gets skipped before lookup.
        map.insert("other".to_string(), None);
        let input = ControllerSignal::with_values(map);
        let result = processor.process(input).unwrap();
        assert!(
            result.values.is_empty(),
            "expected empty map, got {:?}",
            result.values
        );
    }
}
