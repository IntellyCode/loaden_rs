//! Runtime configuration loading and validation.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::Value;
use thiserror::Error;

use crate::hardware::sensor_keys;

/// All errors that can arise when loading or validating configuration.
#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Validation error: {0}")]
    Validation(String),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

fn validation_err(msg: impl Into<String>) -> ConfigError {
    ConfigError::Validation(msg.into())
}

/// Mirrors Python's `LoggingLevel` literal type.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, serde::Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum LoggingLevel {
    Trace,
    Debug,
    Info,
    Success,
    Warning,
    Error,
    Critical,
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct BusSchema {
    pub dc_pwm_frequency: u32,
    pub dc_pwm_source: String,
    pub servo_pwm_frequency: Option<u32>,
    pub servo_pwm_source: Option<String>,
}

impl BusSchema {
    fn validate(&self) -> Result<(), ConfigError> {
        let valid_src = ["gpio", "pca"];
        if self.dc_pwm_frequency == 0 {
            return Err(validation_err("dc_pwm_frequency must be > 0"));
        }
        if !valid_src.contains(&self.dc_pwm_source.as_str()) {
            return Err(validation_err(format!(
                "dc_pwm_source must be 'gpio' or 'pca', got '{}'",
                self.dc_pwm_source
            )));
        }
        if self.servo_pwm_frequency == Some(0) {
            return Err(validation_err("servo_pwm_frequency must be > 0"));
        }
        if let Some(src) = &self.servo_pwm_source {
            if !valid_src.contains(&src.as_str()) {
                return Err(validation_err(format!(
                    "servo_pwm_source must be 'gpio' or 'pca', got '{src}'"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct MotorSchema {
    pub name: String,
    pub rpwm: u32,
    pub lpwm: u32,
    pub r_en: u32,
    pub l_en: u32,
    pub reversed: Option<bool>,
}

impl MotorSchema {
    fn validate_and_apply(&mut self) -> Result<(), ConfigError> {
        if self.name.trim().is_empty() {
            return Err(validation_err("motor name must not be empty"));
        }
        if self.reversed == Some(true) {
            std::mem::swap(&mut self.rpwm, &mut self.lpwm);
            std::mem::swap(&mut self.r_en, &mut self.l_en);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct LoggingSchema {
    pub path: Option<String>,
    #[serde(default = "default_logging_level")]
    pub default_level: LoggingLevel,
    #[serde(default = "default_logging_mode")]
    pub mode: String,
    #[serde(default)]
    pub module_levels: HashMap<String, LoggingLevel>,
}

fn default_logging_level() -> LoggingLevel { LoggingLevel::Info }
fn default_logging_mode() -> String { "default".to_string() }

impl LoggingSchema {
    fn validate(&mut self) -> Result<(), ConfigError> {
        let normalised = self.mode.trim().to_lowercase();
        if normalised != "default" && normalised != "tabular" {
            return Err(validation_err(format!(
                "logging mode must be 'default' or 'tabular', got '{}'",
                self.mode
            )));
        }
        self.mode = normalised;
        Ok(())
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct ControllerEntrySchema {
    pub name: String,
    pub code: String,
    pub min: Option<i32>,
    pub max: Option<i32>,
    pub default: Option<i32>,
    pub inverted: bool,
}

impl<'de> Deserialize<'de> for ControllerEntrySchema {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = serde_json::Map::<String, Value>::deserialize(deserializer)?;

        let name = raw.get("name").and_then(Value::as_str)
            .ok_or_else(|| serde::de::Error::custom("missing field `name`"))?.to_string();
        let code = raw.get("code").and_then(Value::as_str)
            .ok_or_else(|| serde::de::Error::custom("missing field `code`"))?.to_string();

        let inverted_val = raw.get("inverted")
            .ok_or_else(|| serde::de::Error::custom("missing field `inverted`"))?;
        let Value::Bool(inverted) = inverted_val else {
            return Err(serde::de::Error::custom("field `inverted` must be a boolean (strict bool)"));
        };

        fn parse_i32<E: serde::de::Error>(v: &Value) -> Result<i32, E> {
            v.as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .ok_or_else(|| E::custom("field must be an integer"))
        }

        let min = raw.get("min").map(parse_i32).transpose()?;
        let max = raw.get("max").map(parse_i32).transpose()?;
        let default = raw.get("default").map(parse_i32).transpose()?;

        Ok(ControllerEntrySchema { name, code, min, max, default, inverted: *inverted })
    }
}

impl ControllerEntrySchema {
    fn validate_and_apply(&mut self) -> Result<(), ConfigError> {
        if self.name.trim().is_empty() {
            return Err(validation_err("controller entry name must not be empty"));
        }
        if self.code.trim().is_empty() {
            return Err(validation_err("controller entry code must not be empty"));
        }
        if let (Some(lower), Some(upper)) = (self.min, self.max) {
            if self.default.is_none() {
                self.default = Some(i32::midpoint(lower, upper));
            }
            let d = self.default.unwrap();
            if lower >= upper || d == lower || d == upper {
                return Err(validation_err(format!(
                    "invalid range/default for controller entry '{}'",
                    self.name
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct VisionCameraSchema {
    pub device: String,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
}

impl VisionCameraSchema {
    fn validate(&self) -> Result<(), ConfigError> {
        if self.device.trim().is_empty() {
            return Err(validation_err("vision.camera.device must not be empty"));
        }
        for (name, val) in [("width", self.width), ("height", self.height), ("fps", self.fps)] {
            if val == 0 {
                return Err(validation_err(format!("vision.camera.{name} must be > 0")));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct VisionInferenceSchema {
    pub model: String,
    pub min_conf: f64,
    pub cid: u32,
}

impl VisionInferenceSchema {
    fn validate(&self) -> Result<(), ConfigError> {
        if self.model.trim().is_empty() {
            return Err(validation_err("vision.inference.model must not be empty"));
        }
        if !(0.0..=1.0).contains(&self.min_conf) {
            return Err(validation_err("vision.inference.min_conf must be in [0,1]"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct VisionTrackerSchema {
    pub buffer: u32,
}

impl VisionTrackerSchema {
    fn validate(&self) -> Result<(), ConfigError> {
        if self.buffer == 0 {
            return Err(validation_err("vision.tracker.buffer must be > 0"));
        }
        Ok(())
    }
}

/// Schema for VFH guider settings.
#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct VfhGuiderSchema {
    pub angular_resolution_deg: f64,
    pub top_trim_percent: f64,
    pub bottom_trim_percent: f64,
    pub robot_width_meters: f64,
    pub risk_horizon_meters: f64,
    pub guide_angle_smoothing: f64,
    pub masked_max_distance: f64,
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct VisionProcessorSchema {
    pub human_bbox_top_percent: f64,
    pub depth_analyzer_min_percentile: f64,
    /// Typo `analuzer` mirrors the Python schema and JSON key intentionally.
    pub depth_analuzer_max_percentile: f64,
    pub guider_fallback_depth_meters: f64,
    pub guider_fallback_hyst_meters: f64,
    pub guider_config: VfhGuiderSchema,
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct VisionReIDSchema {
    pub model: String,
    pub similarity_threshold: f64,
    pub embedding_alpha: f64,
    #[serde(default = "default_refresh_interval")]
    pub refresh_interval: u32,
}

fn default_refresh_interval() -> u32 { 5 }

impl VisionReIDSchema {
    fn validate(&self) -> Result<(), ConfigError> {
        if self.model.trim().is_empty() {
            return Err(validation_err("vision.reid.model must not be empty"));
        }
        if !(0.0..=1.0).contains(&self.similarity_threshold) {
            return Err(validation_err("vision.reid.similarity_threshold must be in [0,1]"));
        }
        if self.embedding_alpha <= 0.0 || self.embedding_alpha > 1.0 {
            return Err(validation_err("vision.reid.embedding_alpha must be in (0,1]"));
        }
        if self.refresh_interval == 0 {
            return Err(validation_err("vision.reid.refresh_interval must be > 0"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct VisionSchema {
    pub camera: VisionCameraSchema,
    pub inference: VisionInferenceSchema,
    pub tracker: VisionTrackerSchema,
    pub processor: VisionProcessorSchema,
    pub reid: VisionReIDSchema,
}

impl VisionSchema {
    fn validate(&self) -> Result<(), ConfigError> {
        self.camera.validate()?;
        self.inference.validate()?;
        self.tracker.validate()?;
        self.reid.validate()
    }
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct AutonomousPlannerSchema {
    pub guide_point_smoothing: f64,
    pub lookahead_distance_ratio: f64,
}

/// Schema for autonomous motion controller parameters.
#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct MotionControllerSchema {
    pub rotation_multiplier: f64,
    pub min_speed: f64,
    pub max_speed: f64,
    pub min_distance: f64,
    pub max_distance: f64,
    pub max_angular_vel: f64,
    pub angle_deadband_max: f64,
    pub angle_deadband_min: f64,
    pub angle_deadband_max_distance: f64,
}

impl MotionControllerSchema {
    fn validate(&self) -> Result<(), ConfigError> {
        if self.min_distance <= 0.0 {
            return Err(validation_err("motion_controller.min_distance must be > 0"));
        }
        if self.max_distance <= 0.0 {
            return Err(validation_err("motion_controller.max_distance must be > 0"));
        }
        if self.max_distance <= self.min_distance {
            return Err(validation_err(
                "'motion_controller.max_distance' must be greater than min_distance",
            ));
        }
        Ok(())
    }
}

/// Intermediate deserialization target; sensors field uses `Value` for strict-bool checking.
#[derive(Debug, Clone, Deserialize, serde::Serialize)]
struct RobotConfigRaw {
    motors: Vec<MotorSchema>,
    busses: BusSchema,
    logging: LoggingSchema,
    controller: Vec<ControllerEntrySchema>,
    #[serde(default)]
    sleep_time: f64,
    #[serde(default)]
    recording: bool,
    #[serde(default)]
    sensors: Value,
    vision: Option<VisionSchema>,
    autonomous_planner: Option<AutonomousPlannerSchema>,
    autonomous_parameters: Option<AutonomousPlannerSchema>,
    motion_controller: Option<MotionControllerSchema>,
}

/// Fully-validated top-level configuration.
#[derive(Debug, Clone)]
pub struct RobotConfigSchema {
    pub motors: Vec<MotorSchema>,
    pub busses: BusSchema,
    pub logging: LoggingSchema,
    pub controller: Vec<ControllerEntrySchema>,
    pub sleep_time: f64,
    pub recording: bool,
    pub sensors: HashMap<String, bool>,
    pub vision: Option<VisionSchema>,
    pub autonomous_planner: Option<AutonomousPlannerSchema>,
    pub autonomous_parameters: Option<AutonomousPlannerSchema>,
    pub motion_controller: Option<MotionControllerSchema>,
}

impl RobotConfigSchema {
    /// Deserialize from a `serde_json::Value` and run all validators.
    pub fn from_json_value(v: Value) -> Result<Self, ConfigError> {
        let raw: RobotConfigRaw = serde_json::from_value(v)
            .map_err(|e| ConfigError::Validation(e.to_string()))?;
        Self::from_raw(raw)
    }

    fn from_raw(mut raw: RobotConfigRaw) -> Result<Self, ConfigError> {
        if raw.motors.is_empty() {
            return Err(validation_err("motors list must not be empty"));
        }
        for m in &mut raw.motors {
            m.validate_and_apply()?;
        }
        raw.busses.validate()?;
        raw.logging.validate()?;

        if raw.controller.is_empty() {
            return Err(validation_err("controller list must not be empty"));
        }
        for c in &mut raw.controller {
            c.validate_and_apply()?;
        }

        if raw.sleep_time < 0.0 {
            return Err(validation_err("sleep_time must be >= 0"));
        }

        let sensors = Self::parse_sensors(&raw.sensors)?;

        if let Some(v) = &raw.vision {
            v.validate()?;
        }
        if let Some(mc) = &raw.motion_controller {
            mc.validate()?;
        }

        // Duplicate controller names
        let names: Vec<&str> = raw.controller.iter().map(|c| c.name.as_str()).collect();
        let unique: std::collections::HashSet<&str> = names.iter().copied().collect();
        if names.len() != unique.len() {
            return Err(validation_err("duplicate controller input names are not allowed"));
        }

        // Unknown sensor keys
        let available = sensor_keys();
        for key in sensors.keys() {
            if !available.contains(key.as_str()) {
                return Err(validation_err(format!(
                    "sensor '{key}' is not a known sensor key; must be one of {available:?}"
                )));
            }
        }

        Ok(RobotConfigSchema {
            motors: raw.motors,
            busses: raw.busses,
            logging: raw.logging,
            controller: raw.controller,
            sleep_time: raw.sleep_time,
            recording: raw.recording,
            sensors,
            vision: raw.vision,
            autonomous_planner: raw.autonomous_planner,
            autonomous_parameters: raw.autonomous_parameters,
            motion_controller: raw.motion_controller,
        })
    }

    fn parse_sensors(raw: &Value) -> Result<HashMap<String, bool>, ConfigError> {
        match raw {
            Value::Object(map) => map
                .iter()
                .map(|(k, v)| match v {
                    Value::Bool(b) => Ok((k.clone(), *b)),
                    _ => Err(validation_err(format!(
                        "sensor '{k}' value must be a boolean (strict bool), got {v:?}"
                    ))),
                })
                .collect(),
            Value::Null => Ok(HashMap::new()),
            _ => Err(validation_err(
                "sensors must be an object mapping sensor keys to booleans",
            )),
        }
    }
}

/// Loaded and validated runtime configuration.
#[derive(Debug)]
pub struct Config {
    path: PathBuf,
    data: RobotConfigSchema,
}

impl Config {
    /// Load, deserialize, and validate the configuration at `path`.
    pub fn new(path: &Path) -> Result<Self, ConfigError> {
        let json_str = std::fs::read_to_string(path)?;
        let raw_value: Value = serde_json::from_str(&json_str)?;
        let mut data = RobotConfigSchema::from_json_value(raw_value)?;

        if let Some(log_path_str) = data.logging.path.clone() {
            let config_dir = path
                .parent()
                .ok_or_else(|| validation_err("cannot determine parent directory of config path"))?;
            let base_dir = config_dir.parent().ok_or_else(|| {
                validation_err("cannot determine grandparent directory of config path")
            })?;
            let log_dir = base_dir.join(&log_path_str);
            std::fs::create_dir_all(&log_dir)?;
            let canonical = log_dir.canonicalize()?;
            data.logging.path = Some(canonical.to_string_lossy().into_owned());
        }

        Ok(Config { path: path.to_path_buf(), data })
    }

    /// Build a `Config` from a pre-validated schema (test use only).
    #[cfg(test)]
    #[must_use]
    pub fn from_schema(data: RobotConfigSchema) -> Self {
        Config { path: PathBuf::from("<test>"), data }
    }

    #[must_use] pub fn motors(&self) -> &[MotorSchema] { &self.data.motors }
    #[must_use] pub fn busses(&self) -> &BusSchema { &self.data.busses }
    #[must_use] pub fn logging(&self) -> &LoggingSchema { &self.data.logging }
    #[must_use] pub fn controller(&self) -> &[ControllerEntrySchema] { &self.data.controller }
    #[must_use] pub fn sleep_time(&self) -> f64 { self.data.sleep_time }
    #[must_use] pub fn sensors(&self) -> &HashMap<String, bool> { &self.data.sensors }
    #[must_use] pub fn vision(&self) -> Option<&VisionSchema> { self.data.vision.as_ref() }
    #[must_use] pub fn autonomous_planner(&self) -> Option<&AutonomousPlannerSchema> { self.data.autonomous_planner.as_ref() }
    #[must_use] pub fn autonomous_parameters(&self) -> Option<&AutonomousPlannerSchema> { self.data.autonomous_parameters.as_ref() }
    #[must_use] pub fn motion_controller(&self) -> Option<&MotionControllerSchema> { self.data.motion_controller.as_ref() }
    #[must_use] pub fn path(&self) -> &Path { &self.path }

    /// Retrieve a top-level section as a `serde_json::Value`.
    #[must_use]
    pub fn get_value(&self, key: &str) -> Option<Value> {
        match key {
            "motors" => serde_json::to_value(&self.data.motors).ok(),
            "busses" => serde_json::to_value(&self.data.busses).ok(),
            "logging" => serde_json::to_value(&self.data.logging).ok(),
            "controller" => serde_json::to_value(&self.data.controller).ok(),
            "sleep_time" => serde_json::to_value(self.data.sleep_time).ok(),
            "sensors" => serde_json::to_value(&self.data.sensors).ok(),
            "vision" => serde_json::to_value(&self.data.vision).ok(),
            "autonomous_planner" => serde_json::to_value(&self.data.autonomous_planner).ok(),
            "autonomous_parameters" => serde_json::to_value(&self.data.autonomous_parameters).ok(),
            "motion_controller" => serde_json::to_value(&self.data.motion_controller).ok(),
            _ => None,
        }
    }

    /// Find a controller entry by name.
    #[must_use]
    pub fn get_controller_input(&self, name: &str) -> Option<&ControllerEntrySchema> {
        self.data.controller.iter().find(|c| c.name == name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    fn base_config() -> serde_json::Map<String, Value> {
        serde_json::from_str(r#"{
            "motors": [
                {"name": "left_motor", "rpwm": 17, "lpwm": 18, "r_en": 22, "l_en": 23}
            ],
            "busses": {
                "dc_pwm_frequency": 1000,
                "dc_pwm_source": "pca",
                "servo_pwm_frequency": 50,
                "servo_pwm_source": "pca"
            },
            "logging": {
                "path": "logs/session",
                "default_level": "INFO",
                "mode": "default",
                "module_levels": {"tests": "DEBUG"}
            },
            "controller": [
                {"name": "throttle", "code": "ABS_X", "min": 0, "max": 255, "default": 127, "inverted": false}
            ],
            "sleep_time": 0.02,
            "sensors": {}
        }"#).unwrap()
    }

    fn write_config(dir: &TempDir, payload: &serde_json::Map<String, Value>) -> PathBuf {
        let config_dir = dir.path().join("robot");
        fs::create_dir_all(&config_dir).unwrap();
        let config_path = config_dir.join("config.json");
        fs::write(&config_path, serde_json::to_string(payload).unwrap()).unwrap();
        config_path
    }

    #[test]
    fn test_config_normalizes_logging_block_and_creates_directory() {
        let dir = TempDir::new().unwrap();
        let mut payload = base_config();
        payload.insert("logging".to_string(), {
            let mut l = payload["logging"].as_object().unwrap().clone();
            l.insert("mode".to_string(), Value::String(" DEFAULT ".to_string()));
            Value::Object(l)
        });
        let config_path = write_config(&dir, &payload);

        let config = Config::new(&config_path).expect("should load successfully");

        let logging = config.logging();
        assert_eq!(logging.mode, "default");
        assert!(logging.module_levels.contains_key("tests"));

        let log_path_str = logging.path.as_ref().expect("logging.path should be set");
        let log_path = PathBuf::from(log_path_str);
        let expected = dir.path().join("logs").join("session").canonicalize().unwrap();
        assert_eq!(log_path, expected);
        assert!(expected.is_dir());
    }

    #[test]
    fn test_config_rejects_motor_missing_required_fields() {
        let dir = TempDir::new().unwrap();
        let mut payload = base_config();
        let motors = payload["motors"].as_array().unwrap();
        let mut motor = motors[0].as_object().unwrap().clone();
        motor.remove("lpwm");
        payload.insert("motors".to_string(), Value::Array(vec![Value::Object(motor)]));
        let config_path = write_config(&dir, &payload);

        let result = Config::new(&config_path);
        assert!(result.is_err(), "should fail with missing field");
        let err_str = format!("{:?}", result.unwrap_err()).to_lowercase();
        assert!(err_str.contains("missing"), "error should contain 'missing', got: {err_str}");
    }

    #[test]
    fn test_config_detects_duplicate_controller_names() {
        let dir = TempDir::new().unwrap();
        let mut payload = base_config();
        let second = serde_json::json!({"name": "throttle", "code": "ABS_Y", "inverted": false});
        let mut ctrl = payload["controller"].as_array().unwrap().clone();
        ctrl.push(second);
        payload.insert("controller".to_string(), Value::Array(ctrl));
        let config_path = write_config(&dir, &payload);

        let result = Config::new(&config_path);
        assert!(result.is_err());
        let err_str = format!("{:?}", result.unwrap_err()).to_lowercase();
        assert!(err_str.contains("duplicate"), "error should contain 'duplicate', got: {err_str}");
    }

    #[test]
    fn test_config_rejects_empty_controller_list() {
        let dir = TempDir::new().unwrap();
        let mut payload = base_config();
        payload.insert("controller".to_string(), Value::Array(vec![]));
        let config_path = write_config(&dir, &payload);

        let result = Config::new(&config_path);
        assert!(result.is_err());
        let err_str = format!("{:?}", result.unwrap_err()).to_lowercase();
        assert!(err_str.contains("controller"), "error should contain 'controller', got: {err_str}");
    }

    #[test]
    fn test_config_rejects_missing_controller_inverted() {
        let dir = TempDir::new().unwrap();
        let mut payload = base_config();
        let ctrl = payload["controller"].as_array().unwrap();
        let mut entry = ctrl[0].as_object().unwrap().clone();
        entry.remove("inverted");
        payload.insert("controller".to_string(), Value::Array(vec![Value::Object(entry)]));
        let config_path = write_config(&dir, &payload);

        let result = Config::new(&config_path);
        assert!(result.is_err());
        let err_str = format!("{:?}", result.unwrap_err()).to_lowercase();
        assert!(err_str.contains("inverted"), "error should contain 'inverted', got: {err_str}");
    }

    #[test]
    fn test_config_rejects_non_bool_controller_inverted() {
        let dir = TempDir::new().unwrap();
        let mut payload = base_config();
        let ctrl = payload["controller"].as_array().unwrap();
        let mut entry = ctrl[0].as_object().unwrap().clone();
        entry.insert("inverted".to_string(), Value::String("yes".to_string()));
        payload.insert("controller".to_string(), Value::Array(vec![Value::Object(entry)]));
        let config_path = write_config(&dir, &payload);

        let result = Config::new(&config_path);
        assert!(result.is_err());
        let err_str = format!("{:?}", result.unwrap_err()).to_lowercase();
        assert!(err_str.contains("inverted"), "error should contain 'inverted', got: {err_str}");
    }

    #[test]
    fn test_config_infers_controller_default_when_range_provided() {
        let dir = TempDir::new().unwrap();
        let mut payload = base_config();
        let ctrl = payload["controller"].as_array().unwrap();
        let mut entry = ctrl[0].as_object().unwrap().clone();
        entry.remove("default");
        entry.insert("min".to_string(), serde_json::json!(10));
        entry.insert("max".to_string(), serde_json::json!(20));
        payload.insert("controller".to_string(), Value::Array(vec![Value::Object(entry)]));
        let config_path = write_config(&dir, &payload);

        let config = Config::new(&config_path).expect("should load");
        let entry = &config.controller()[0];
        assert_eq!(entry.default, Some(15));
    }

    #[test]
    fn test_config_requires_sensors_mapping() {
        let dir = TempDir::new().unwrap();
        let mut payload = base_config();
        payload.insert("sensors".to_string(), Value::Array(vec![]));
        let config_path = write_config(&dir, &payload);

        let result = Config::new(&config_path);
        assert!(result.is_err(), "sensors as array should be rejected");
    }

    #[test]
    fn test_config_rejects_empty_motors_list() {
        let dir = TempDir::new().unwrap();
        let mut payload = base_config();
        payload.insert("motors".to_string(), Value::Array(vec![]));
        let config_path = write_config(&dir, &payload);

        let result = Config::new(&config_path);
        assert!(result.is_err());
        let err_str = format!("{:?}", result.unwrap_err()).to_lowercase();
        assert!(err_str.contains("motors"), "error should contain 'motors', got: {err_str}");
    }

    #[test]
    fn test_config_rejects_uppercase_pwm_source() {
        let dir = TempDir::new().unwrap();
        let mut payload = base_config();
        let mut busses = payload["busses"].as_object().unwrap().clone();
        busses.insert("dc_pwm_source".to_string(), Value::String("PCA".to_string()));
        payload.insert("busses".to_string(), Value::Object(busses));
        let config_path = write_config(&dir, &payload);

        let result = Config::new(&config_path);
        assert!(result.is_err());
        let err_str = format!("{:?}", result.unwrap_err()).to_lowercase();
        assert!(err_str.contains("pwm_source"), "error should contain 'pwm_source', got: {err_str}");
    }

    #[test]
    fn test_config_rejects_controller_zero_range_at_bound_default() {
        let dir = TempDir::new().unwrap();
        let mut payload = base_config();
        let ctrl = payload["controller"].as_array().unwrap();
        let mut entry = ctrl[0].as_object().unwrap().clone();
        entry.insert("min".to_string(), serde_json::json!(0));
        entry.insert("max".to_string(), serde_json::json!(10));
        entry.insert("default".to_string(), serde_json::json!(0));
        payload.insert("controller".to_string(), Value::Array(vec![Value::Object(entry)]));
        let config_path = write_config(&dir, &payload);

        let result = Config::new(&config_path);
        assert!(result.is_err());
        let err_str = format!("{:?}", result.unwrap_err()).to_lowercase();
        assert!(err_str.contains("invalid range"), "error should contain 'invalid range', got: {err_str}");
    }

    #[test]
    fn test_config_rejects_unknown_sensor_or_type() {
        let dir = TempDir::new().unwrap();

        let mut payload = base_config();
        payload.insert("sensors".to_string(), serde_json::json!({"unknown_sensor": true}));
        let config_path = write_config(&dir, &payload);
        assert!(Config::new(&config_path).is_err(), "unknown sensor key should fail");

        payload.insert("sensors".to_string(), serde_json::json!({"motor_current": "yes"}));
        let config_path2 = write_config(&dir, &payload);
        assert!(Config::new(&config_path2).is_err(), "non-bool sensor value should fail");
    }

    #[test]
    fn test_config_accepts_motion_controller_block() {
        let dir = TempDir::new().unwrap();
        let mut payload = base_config();
        payload.insert("motion_controller".to_string(), serde_json::json!({
            "rotation_multiplier": 100.0,
            "min_speed": 20.0,
            "max_speed": 100.0,
            "min_distance": 0.7,
            "max_distance": 3.0,
            "max_angular_vel": 100.0,
            "angle_deadband_max": 0.050,
            "angle_deadband_min": 0.015,
            "angle_deadband_max_distance": 1.0
        }));
        let config_path = write_config(&dir, &payload);

        let config = Config::new(&config_path).expect("should load with motion_controller");
        let mc = config.motion_controller().expect("motion_controller should be present");
        assert!((mc.rotation_multiplier - 100.0).abs() < 1e-9);
        assert!((mc.min_speed - 20.0).abs() < 1e-9);
        assert!((mc.max_speed - 100.0).abs() < 1e-9);
        assert!((mc.min_distance - 0.7).abs() < 1e-9);
        assert!((mc.max_distance - 3.0).abs() < 1e-9);
        assert!((mc.max_angular_vel - 100.0).abs() < 1e-9);
        assert!((mc.angle_deadband_max - 0.050).abs() < 1e-9);
        assert!((mc.angle_deadband_min - 0.015).abs() < 1e-9);
        assert!((mc.angle_deadband_max_distance - 1.0).abs() < 1e-9);
    }

    fn motion_controller_base() -> serde_json::Map<String, Value> {
        serde_json::from_str(r#"{
            "rotation_multiplier": 100.0,
            "min_speed": 20.0,
            "max_speed": 100.0,
            "min_distance": 0.7,
            "max_distance": 3.0,
            "max_angular_vel": 100.0,
            "angle_deadband_max": 0.050,
            "angle_deadband_min": 0.015,
            "angle_deadband_max_distance": 1.0
        }"#).unwrap()
    }

    #[test]
    fn test_motion_controller_rejects_invalid_minmax_pairs() {
        let pairs = [("min_distance", "max_distance")];
        for (min_key, max_key) in pairs {
            let dir = TempDir::new().unwrap();
            let mut payload = base_config();
            let mut mc = motion_controller_base();
            mc.insert(min_key.to_string(), serde_json::json!(10));
            mc.insert(max_key.to_string(), serde_json::json!(5));
            payload.insert("motion_controller".to_string(), Value::Object(mc));
            let config_path = write_config(&dir, &payload);

            let result = Config::new(&config_path);
            assert!(result.is_err(), "should fail for pair ({min_key}, {max_key})");
        }
    }
}
