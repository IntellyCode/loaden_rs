use std::collections::HashMap;
use std::sync::Arc;

use crate::config::Config;
use crate::input::ControllerSignal;
use super::data_processor::DataProcessor;

/// Normalizes raw controller values to the −100..100 range.
pub struct ControllerProcessor {
    config: Arc<Config>,
}

impl ControllerProcessor {
    /// Create a new processor using the supplied configuration.
    #[must_use]
    pub fn new(config: Arc<Config>) -> Self {
        Self { config }
    }

    fn normalize_value(&self, key: &str, value: f64) -> Result<f64, String> {
        let entry = self.config.get_controller_input(key)
            .ok_or_else(|| format!("unknown controller input '{key}'"))?;

        let max = entry.max.map(f64::from);
        let min = entry.min.map(f64::from);
        let default = entry.default.map(f64::from);
        let inverted = entry.inverted;

        let normalized = match (min, max) {
            (Some(minm), Some(maxm)) => {
                if value > maxm || value < minm {
                    return Err(format!(
                        "Controller value must be between {minm} and {maxm} defined in config"
                    ));
                }
                let def = default.unwrap_or(f64::midpoint(minm, maxm));
                if value >= def {
                    100.0 * (value - def) / (maxm - def)
                } else {
                    100.0 * (value - def) / (def - minm)
                }
            }
            _ => if inverted { -value } else { value },
        };

        Ok(if inverted { -normalized } else { normalized })
    }
}

impl DataProcessor<ControllerSignal, Result<ControllerSignal, String>> for ControllerProcessor {
    /// Normalize every non-`None` entry in the signal; returns `Err` if any value is out of range.
    fn process(&self, payload: ControllerSignal) -> Result<ControllerSignal, String> {
        let new_values = payload.values.iter()
            .filter_map(|(key, opt_val)| opt_val.map(|v| (key, v)))
            .map(|(key, raw)| self.normalize_value(key, raw).map(|n| (key.clone(), Some(n))))
            .collect::<Result<HashMap<_, _>, _>>()?;

        Ok(ControllerSignal::with_values(new_values))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{
        ControllerEntrySchema, BusSchema, LoggingSchema, MotorSchema, RobotConfigSchema,
    };

    fn make_config(min: Option<i32>, max: Option<i32>, default: Option<i32>, inverted: bool) -> Arc<Config> {
        let schema = RobotConfigSchema {
            motors: vec![MotorSchema { name: "left".to_string(), rpwm: 17, lpwm: 18, r_en: 22, l_en: 23, reversed: None }],
            busses: BusSchema { dc_pwm_frequency: 1000, dc_pwm_source: "pca".to_string(), servo_pwm_frequency: None, servo_pwm_source: None },
            logging: LoggingSchema { path: None, default_level: crate::config::LoggingLevel::Info, mode: "default".to_string(), module_levels: HashMap::new() },
            controller: vec![ControllerEntrySchema { name: "stick".to_string(), code: "ABS_X".to_string(), min, max, default, inverted }],
            sleep_time: 0.02,
            recording: false,
            sensors: HashMap::new(),
            vision: None,
            autonomous_planner: None,
            autonomous_parameters: None,
            motion_controller: None,
            leds: None,
        };
        Arc::new(Config::from_schema(schema))
    }

    fn ranged_config(inverted: bool) -> Arc<Config> {
        make_config(Some(0), Some(255), Some(127), inverted)
    }

    fn signal(value: Option<f64>) -> ControllerSignal {
        ControllerSignal::with_values([("stick".to_string(), value)].into_iter().collect())
    }

    #[test]
    fn test_value_at_max_normalizes_to_100() {
        let v = ControllerProcessor::new(ranged_config(false)).process(signal(Some(255.0))).unwrap().values["stick"].unwrap();
        assert!((v - 100.0).abs() < 1e-9, "expected 100.0, got {v}");
    }

    #[test]
    fn test_value_at_min_normalizes_to_negative_100() {
        let v = ControllerProcessor::new(ranged_config(false)).process(signal(Some(0.0))).unwrap().values["stick"].unwrap();
        assert!((v - (-100.0)).abs() < 1e-9, "expected -100.0, got {v}");
    }

    #[test]
    fn test_value_at_default_normalizes_to_zero() {
        let v = ControllerProcessor::new(ranged_config(false)).process(signal(Some(127.0))).unwrap().values["stick"].unwrap();
        assert!(v.abs() < 1e-9, "expected 0.0, got {v}");
    }

    #[test]
    fn test_inverted_flips_sign() {
        let v = ControllerProcessor::new(ranged_config(true)).process(signal(Some(255.0))).unwrap().values["stick"].unwrap();
        assert!((v - (-100.0)).abs() < 1e-9, "expected -100.0, got {v}");
    }

    #[test]
    fn test_out_of_range_returns_err() {
        let result = ControllerProcessor::new(ranged_config(false)).process(signal(Some(300.0)));
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("between"));
    }

    #[test]
    fn test_no_min_max_passes_value_through() {
        let v = ControllerProcessor::new(make_config(None, None, None, false)).process(signal(Some(42.0))).unwrap().values["stick"].unwrap();
        assert!((v - 42.0).abs() < 1e-9, "expected 42.0, got {v}");
    }

    #[test]
    fn test_none_values_are_filtered_out() {
        let mut map: HashMap<String, Option<f64>> = HashMap::new();
        map.insert("stick".to_string(), None);
        map.insert("other".to_string(), None);
        let result = ControllerProcessor::new(ranged_config(false)).process(ControllerSignal::with_values(map)).unwrap();
        assert!(result.values.is_empty());
    }
}
