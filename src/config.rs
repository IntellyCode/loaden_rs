//! Runtime configuration loading and validation.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::Value;
use thiserror::Error;

use crate::hardware::sensor_keys;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("JSON error: {0}")] Json(#[from] serde_json::Error),
    #[error("Validation error: {0}")] Validation(String),
    #[error("IO error: {0}")] Io(#[from] std::io::Error),
}
fn validation_err(msg: impl Into<String>) -> ConfigError { ConfigError::Validation(msg.into()) }

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, serde::Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum LoggingLevel { Trace, Debug, Info, Success, Warning, Error, Critical }

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct BusSchema {
    pub dc_pwm_frequency: u32, pub dc_pwm_source: String,
    pub servo_pwm_frequency: Option<u32>, pub servo_pwm_source: Option<String>,
}
impl BusSchema {
    fn validate(&self) -> Result<(), ConfigError> {
        let valid = ["gpio", "pca"];
        if self.dc_pwm_frequency == 0 { return Err(validation_err("dc_pwm_frequency must be > 0")); }
        if !valid.contains(&self.dc_pwm_source.as_str()) {
            return Err(validation_err(format!("dc_pwm_source must be 'gpio' or 'pca', got '{}'", self.dc_pwm_source)));
        }
        if self.servo_pwm_frequency == Some(0) { return Err(validation_err("servo_pwm_frequency must be > 0")); }
        if let Some(src) = &self.servo_pwm_source {
            if !valid.contains(&src.as_str()) {
                return Err(validation_err(format!("servo_pwm_source must be 'gpio' or 'pca', got '{src}'")));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct MotorSchema {
    pub name: String, pub rpwm: u32, pub lpwm: u32, pub r_en: u32, pub l_en: u32,
    pub reversed: Option<bool>,
}
impl MotorSchema {
    fn validate_and_apply(&mut self) -> Result<(), ConfigError> {
        if self.name.trim().is_empty() { return Err(validation_err("motor name must not be empty")); }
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
    #[serde(default = "default_logging_level")] pub default_level: LoggingLevel,
    #[serde(default = "default_logging_mode")] pub mode: String,
    #[serde(default)] pub module_levels: HashMap<String, LoggingLevel>,
}
fn default_logging_level() -> LoggingLevel { LoggingLevel::Info }
fn default_logging_mode() -> String { "default".to_string() }
impl LoggingSchema {
    fn validate(&mut self) -> Result<(), ConfigError> {
        let n = self.mode.trim().to_lowercase();
        if n != "default" && n != "tabular" {
            return Err(validation_err(format!("logging mode must be 'default' or 'tabular', got '{}'", self.mode)));
        }
        self.mode = n; Ok(())
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct ControllerEntrySchema {
    pub name: String, pub code: String,
    pub min: Option<i32>, pub max: Option<i32>, pub default: Option<i32>,
    pub inverted: bool,
}
impl<'de> Deserialize<'de> for ControllerEntrySchema {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = serde_json::Map::<String, Value>::deserialize(deserializer)?;
        let name = raw.get("name").and_then(Value::as_str)
            .ok_or_else(|| serde::de::Error::custom("missing field `name`"))?.to_string();
        let code = raw.get("code").and_then(Value::as_str)
            .ok_or_else(|| serde::de::Error::custom("missing field `code`"))?.to_string();
        let inverted_val = raw.get("inverted").ok_or_else(|| serde::de::Error::custom("missing field `inverted`"))?;
        let Value::Bool(inverted) = inverted_val else {
            return Err(serde::de::Error::custom("field `inverted` must be a boolean (strict bool)"));
        };
        fn p32<E: serde::de::Error>(v: &Value) -> Result<i32, E> {
            v.as_i64().and_then(|n| i32::try_from(n).ok()).ok_or_else(|| E::custom("field must be an integer"))
        }
        Ok(ControllerEntrySchema {
            name, code, inverted: *inverted,
            min: raw.get("min").map(p32).transpose()?,
            max: raw.get("max").map(p32).transpose()?,
            default: raw.get("default").map(p32).transpose()?,
        })
    }
}
impl ControllerEntrySchema {
    fn validate_and_apply(&mut self) -> Result<(), ConfigError> {
        if self.name.trim().is_empty() { return Err(validation_err("controller entry name must not be empty")); }
        if self.code.trim().is_empty() { return Err(validation_err("controller entry code must not be empty")); }
        if let (Some(lo), Some(hi)) = (self.min, self.max) {
            if self.default.is_none() { self.default = Some(i32::midpoint(lo, hi)); }
            let d = self.default.unwrap();
            if lo >= hi || d == lo || d == hi {
                return Err(validation_err(format!("invalid range/default for controller entry '{}'", self.name)));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct VisionCameraSchema { pub device: String, pub width: u32, pub height: u32, pub fps: u32 }
impl VisionCameraSchema {
    fn validate(&self) -> Result<(), ConfigError> {
        if self.device.trim().is_empty() { return Err(validation_err("vision.camera.device must not be empty")); }
        for (n, v) in [("width", self.width), ("height", self.height), ("fps", self.fps)] {
            if v == 0 { return Err(validation_err(format!("vision.camera.{n} must be > 0"))); }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct VisionInferenceSchema { pub model: String, pub min_conf: f64, pub cid: u32 }
impl VisionInferenceSchema {
    fn validate(&self) -> Result<(), ConfigError> {
        if self.model.trim().is_empty() { return Err(validation_err("vision.inference.model must not be empty")); }
        if !(0.0..=1.0).contains(&self.min_conf) { return Err(validation_err("vision.inference.min_conf must be in [0,1]")); }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct VisionTrackerSchema { pub buffer: u32 }
impl VisionTrackerSchema {
    fn validate(&self) -> Result<(), ConfigError> {
        if self.buffer == 0 { return Err(validation_err("vision.tracker.buffer must be > 0")); }
        Ok(())
    }
}

/// VFH guider geometry and static hysteresis parameters.
#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct VfhGuiderSchema {
    pub angular_resolution_deg: f64, pub top_trim_percent: f64, pub bottom_trim_percent: f64,
    pub robot_width_meters: f64, pub risk_horizon_meters: f64,
    pub guide_angle_smoothing: f64,
    pub tau_high: f64,
    pub tau_low: f64,
}

/// Vision processor settings (thin pass-through; no configurable fields).
#[derive(Debug, Clone, Default, Deserialize, serde::Serialize)]
pub struct VisionProcessorSchema {}

/// ReID model and gallery configuration.
#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct VisionReIDSchema {
    pub model: String, pub similarity_threshold: f64, pub embedding_alpha: f64,
    #[serde(default = "default_refresh_interval")] pub refresh_interval: u32,
    #[serde(default = "default_min_update_confidence")] pub min_update_confidence: f64,
    #[serde(default = "default_min_update_area_ratio")] pub min_update_area_ratio: f64,
    #[serde(default = "default_min_update_long_side_ratio")] pub min_update_long_side_ratio: f64,
    #[serde(default = "default_min_update_aspect_ratio")] pub min_update_aspect_ratio: f64,
    #[serde(default = "default_reid_range_meters")] pub reid_range_meters: f64,
}
fn default_refresh_interval() -> u32 { 5 }
fn default_min_update_confidence() -> f64 { 0.6 }
fn default_min_update_area_ratio() -> f64 { 0.015 }
fn default_min_update_long_side_ratio() -> f64 { 0.2 }
fn default_min_update_aspect_ratio() -> f64 { 1.2 }
fn default_reid_range_meters() -> f64 { 2.0 }
impl VisionReIDSchema {
    fn validate(&self) -> Result<(), ConfigError> {
        if self.model.trim().is_empty() { return Err(validation_err("vision.reid.model must not be empty")); }
        if !(0.0..=1.0).contains(&self.similarity_threshold) { return Err(validation_err("vision.reid.similarity_threshold must be in [0,1]")); }
        if self.embedding_alpha <= 0.0 || self.embedding_alpha > 1.0 { return Err(validation_err("vision.reid.embedding_alpha must be in (0,1]")); }
        if self.refresh_interval == 0 { return Err(validation_err("vision.reid.refresh_interval must be > 0")); }
        Ok(())
    }
}

/// Top-level vision pipeline configuration.
#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct VisionSchema {
    pub camera: VisionCameraSchema, pub inference: VisionInferenceSchema,
    pub tracker: VisionTrackerSchema,
    #[serde(default)] pub processor: VisionProcessorSchema,
    pub reid: VisionReIDSchema,
    #[serde(default)] pub profile_interval: u32,
}
impl VisionSchema {
    fn validate(&self) -> Result<(), ConfigError> {
        self.camera.validate()?; self.inference.validate()?; self.tracker.validate()?; self.reid.validate()
    }
}

/// Autonomous planner smoothing, lookahead, and VFH guider parameters.
#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct AutonomousPlannerSchema {
    pub guide_point_smoothing: f64,
    pub lookahead_distance_ratio: f64,
    pub fallback_depth_meters: f64,
    pub guider_config: VfhGuiderSchema,
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct MotionControllerSchema {
    pub rotation_multiplier: f64, pub min_speed: f64, pub max_speed: f64,
    pub min_distance: f64, pub max_distance: f64, pub max_angular_vel: f64,
    pub angle_deadband_max: f64, pub angle_deadband_min: f64, pub angle_deadband_max_distance: f64,
}
impl MotionControllerSchema {
    fn validate(&self) -> Result<(), ConfigError> {
        if self.min_distance <= 0.0 { return Err(validation_err("motion_controller.min_distance must be > 0")); }
        if self.max_distance <= 0.0 { return Err(validation_err("motion_controller.max_distance must be > 0")); }
        if self.max_distance <= self.min_distance {
            return Err(validation_err("'motion_controller.max_distance' must be greater than min_distance"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct LedsSchema {
    pub pin: String,
    pub count: u32,
    pub brightness: f64,
    pub flash_seconds: f64,
    pub animation_frame_seconds: f64,
    #[serde(default = "default_alive_interval")]
    pub alive_interval: f64,
    pub zones: HashMap<String, [u32; 2]>,
    pub colors: HashMap<String, [u8; 3]>,
}
fn default_alive_interval() -> f64 { 8.0 }

/// Intermediate deserialization target; sensors uses `Value` for strict-bool checking.
#[derive(Debug, Clone, Deserialize, serde::Serialize)]
struct RobotConfigRaw {
    motors: Vec<MotorSchema>, busses: BusSchema, logging: LoggingSchema,
    controller: Vec<ControllerEntrySchema>,
    #[serde(default)] sleep_time: f64, #[serde(default)] recording: bool,
    #[serde(default)] sensors: Value,
    vision: Option<VisionSchema>, autonomous_planner: Option<AutonomousPlannerSchema>,
    autonomous_parameters: Option<AutonomousPlannerSchema>,
    motion_controller: Option<MotionControllerSchema>,
    leds: Option<LedsSchema>,
}

/// Fully-validated top-level configuration.
#[derive(Debug, Clone)]
pub struct RobotConfigSchema {
    pub motors: Vec<MotorSchema>, pub busses: BusSchema, pub logging: LoggingSchema,
    pub controller: Vec<ControllerEntrySchema>, pub sleep_time: f64, pub recording: bool,
    pub sensors: HashMap<String, bool>, pub vision: Option<VisionSchema>,
    pub autonomous_planner: Option<AutonomousPlannerSchema>,
    pub autonomous_parameters: Option<AutonomousPlannerSchema>,
    pub motion_controller: Option<MotionControllerSchema>,
    pub leds: Option<LedsSchema>,
}
impl RobotConfigSchema {
    /// Deserialize from a `serde_json::Value` and run all validators.
    pub fn from_json_value(v: Value) -> Result<Self, ConfigError> {
        Self::from_raw(serde_json::from_value(v).map_err(|e| ConfigError::Validation(e.to_string()))?)
    }
    fn from_raw(mut raw: RobotConfigRaw) -> Result<Self, ConfigError> {
        if raw.motors.is_empty() { return Err(validation_err("motors list must not be empty")); }
        for m in &mut raw.motors { m.validate_and_apply()?; }
        raw.busses.validate()?;
        raw.logging.validate()?;
        if raw.controller.is_empty() { return Err(validation_err("controller list must not be empty")); }
        for c in &mut raw.controller { c.validate_and_apply()?; }
        if raw.sleep_time < 0.0 { return Err(validation_err("sleep_time must be >= 0")); }
        let sensors = Self::parse_sensors(&raw.sensors)?;
        if let Some(v) = &raw.vision { v.validate()?; }
        if let Some(mc) = &raw.motion_controller { mc.validate()?; }
        let names: Vec<&str> = raw.controller.iter().map(|c| c.name.as_str()).collect();
        let unique: std::collections::HashSet<&str> = names.iter().copied().collect();
        if names.len() != unique.len() { return Err(validation_err("duplicate controller input names are not allowed")); }
        let available = sensor_keys();
        for key in sensors.keys() {
            if !available.contains(key.as_str()) {
                return Err(validation_err(format!("sensor '{key}' is not a known sensor key; must be one of {available:?}")));
            }
        }
        Ok(RobotConfigSchema {
            motors: raw.motors, busses: raw.busses, logging: raw.logging, controller: raw.controller,
            sleep_time: raw.sleep_time, recording: raw.recording, sensors,
            vision: raw.vision, autonomous_planner: raw.autonomous_planner,
            autonomous_parameters: raw.autonomous_parameters, motion_controller: raw.motion_controller,
            leds: raw.leds,
        })
    }
    fn parse_sensors(raw: &Value) -> Result<HashMap<String, bool>, ConfigError> {
        match raw {
            Value::Object(map) => map.iter().map(|(k, v)| match v {
                Value::Bool(b) => Ok((k.clone(), *b)),
                _ => Err(validation_err(format!("sensor '{k}' value must be a boolean (strict bool), got {v:?}"))),
            }).collect(),
            Value::Null => Ok(HashMap::new()),
            _ => Err(validation_err("sensors must be an object mapping sensor keys to booleans")),
        }
    }
}

/// Loaded and validated runtime configuration.
#[derive(Debug)]
pub struct Config { path: PathBuf, data: RobotConfigSchema }
impl Config {
    /// Load, deserialize, and validate the configuration at `path`.
    pub fn new(path: &Path) -> Result<Self, ConfigError> {
        let raw_value: Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        let mut data = RobotConfigSchema::from_json_value(raw_value)?;
        if let Some(lp) = data.logging.path.clone() {
            let config_dir = path.parent().ok_or_else(|| validation_err("cannot determine parent directory of config path"))?;
            let base_dir = config_dir.parent().ok_or_else(|| validation_err("cannot determine grandparent directory of config path"))?;
            let log_dir = base_dir.join(&lp);
            std::fs::create_dir_all(&log_dir)?;
            data.logging.path = Some(log_dir.canonicalize()?.to_string_lossy().into_owned());
        }
        Ok(Config { path: path.to_path_buf(), data })
    }
    #[cfg(test)] #[must_use]
    pub fn from_schema(data: RobotConfigSchema) -> Self { Config { path: PathBuf::from("<test>"), data } }
    #[must_use] pub fn motors(&self) -> &[MotorSchema] { &self.data.motors }
    #[must_use] pub fn busses(&self) -> &BusSchema { &self.data.busses }
    #[must_use] pub fn logging(&self) -> &LoggingSchema { &self.data.logging }
    #[must_use] pub fn controller(&self) -> &[ControllerEntrySchema] { &self.data.controller }
    #[must_use] pub fn sleep_time(&self) -> f64 { self.data.sleep_time }
    #[must_use] pub fn recording(&self) -> bool { self.data.recording }
    #[must_use] pub fn sensors(&self) -> &HashMap<String, bool> { &self.data.sensors }
    #[must_use] pub fn vision(&self) -> Option<&VisionSchema> { self.data.vision.as_ref() }
    #[must_use] pub fn autonomous_planner(&self) -> Option<&AutonomousPlannerSchema> { self.data.autonomous_planner.as_ref() }
    #[must_use] pub fn autonomous_parameters(&self) -> Option<&AutonomousPlannerSchema> { self.data.autonomous_parameters.as_ref() }
    #[must_use] pub fn motion_controller(&self) -> Option<&MotionControllerSchema> { self.data.motion_controller.as_ref() }
    #[must_use] pub fn leds(&self) -> Option<&LedsSchema> { self.data.leds.as_ref() }
    #[must_use] pub fn path(&self) -> &Path { &self.path }
    #[must_use]
    pub fn get_value(&self, key: &str) -> Option<Value> {
        let d = &self.data;
        macro_rules! tv { ($e:expr) => { serde_json::to_value($e).ok() } }
        match key {
            "motors" => tv!(&d.motors), "busses" => tv!(&d.busses), "logging" => tv!(&d.logging),
            "controller" => tv!(&d.controller), "sleep_time" => tv!(d.sleep_time),
            "sensors" => tv!(&d.sensors), "vision" => tv!(&d.vision),
            "autonomous_planner" => tv!(&d.autonomous_planner),
            "autonomous_parameters" => tv!(&d.autonomous_parameters),
            "motion_controller" => tv!(&d.motion_controller), _ => None,
        }
    }
    #[must_use]
    pub fn get_controller_input(&self, name: &str) -> Option<&ControllerEntrySchema> {
        self.data.controller.iter().find(|c| c.name == name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    const BASE: &str = r#"{
        "motors":     [{"name":"left_motor","rpwm":17,"lpwm":18,"r_en":22,"l_en":23}],
        "busses":     {"dc_pwm_frequency":1000,"dc_pwm_source":"pca","servo_pwm_frequency":50,"servo_pwm_source":"pca"},
        "logging":    {"path":"logs/session","default_level":"INFO","mode":"default","module_levels":{"tests":"DEBUG"}},
        "controller": [{"name":"throttle","code":"ABS_X","min":0,"max":255,"default":127,"inverted":false}],
        "sleep_time": 0.02, "sensors": {}
    }"#;

    fn base_map() -> serde_json::Map<String, Value> { serde_json::from_str(BASE).unwrap() }
    fn parse(map: serde_json::Map<String, Value>) -> Result<RobotConfigSchema, ConfigError> {
        RobotConfigSchema::from_json_value(Value::Object(map))
    }
    fn err_has(r: Result<RobotConfigSchema, ConfigError>, needle: &str) {
        let msg = format!("{:?}", r.expect_err("expected error")).to_lowercase();
        assert!(msg.contains(needle), "expected '{needle}' in: {msg}");
    }
    fn write_config(dir: &TempDir, payload: &serde_json::Map<String, Value>) -> std::path::PathBuf {
        let p = dir.path().join("robot"); std::fs::create_dir_all(&p).unwrap();
        let p = p.join("config.json"); std::fs::write(&p, serde_json::to_string(payload).unwrap()).unwrap(); p
    }
    fn ctrl0(map: &serde_json::Map<String, Value>) -> serde_json::Map<String, Value> {
        map["controller"].as_array().unwrap()[0].as_object().unwrap().clone()
    }

    #[test]
    fn test_config_normalizes_logging_and_creates_dir() {
        let dir = TempDir::new().unwrap();
        let mut payload = base_map();
        let mut logging = payload["logging"].as_object().unwrap().clone();
        logging.insert("mode".into(), Value::String(" DEFAULT ".into()));
        payload.insert("logging".into(), Value::Object(logging));
        let config = Config::new(&write_config(&dir, &payload)).unwrap();
        assert_eq!(config.logging().mode, "default");
        assert!(config.logging().module_levels.contains_key("tests"));
        let expected = dir.path().join("logs").join("session").canonicalize().unwrap();
        assert_eq!(std::path::PathBuf::from(config.logging().path.as_ref().unwrap()), expected);
        assert!(expected.is_dir());
    }

    #[test]
    fn test_config_rejects_motor_missing_required_fields() {
        let dir = TempDir::new().unwrap();
        let mut payload = base_map();
        let mut motor = payload["motors"].as_array().unwrap()[0].as_object().unwrap().clone();
        motor.remove("lpwm");
        payload.insert("motors".into(), Value::Array(vec![Value::Object(motor)]));
        let err = format!("{:?}", Config::new(&write_config(&dir, &payload)).unwrap_err()).to_lowercase();
        assert!(err.contains("missing"), "expected 'missing', got: {err}");
    }

    #[test]
    fn test_config_detects_duplicate_controller_names() {
        let mut map = base_map();
        let mut ctrl = map["controller"].as_array().unwrap().clone();
        ctrl.push(serde_json::json!({"name":"throttle","code":"ABS_Y","inverted":false}));
        map.insert("controller".into(), Value::Array(ctrl));
        err_has(parse(map), "duplicate");
    }

    #[test]
    fn test_config_rejects_missing_controller_inverted() {
        let mut map = base_map(); let mut e = ctrl0(&map); e.remove("inverted");
        map.insert("controller".into(), Value::Array(vec![Value::Object(e)]));
        err_has(parse(map), "inverted");
    }
    #[test]
    fn test_config_rejects_non_bool_controller_inverted() {
        let mut map = base_map(); let mut e = ctrl0(&map);
        e.insert("inverted".into(), Value::String("yes".into()));
        map.insert("controller".into(), Value::Array(vec![Value::Object(e)]));
        err_has(parse(map), "inverted");
    }

    #[test]
    fn test_config_infers_controller_default_when_range_provided() {
        let mut map = base_map(); let mut entry = ctrl0(&map); entry.remove("default");
        entry.insert("min".into(), serde_json::json!(10)); entry.insert("max".into(), serde_json::json!(20));
        map.insert("controller".into(), Value::Array(vec![Value::Object(entry)]));
        assert_eq!(parse(map).unwrap().controller[0].default, Some(15));
    }

    #[test]
    fn test_config_requires_sensors_mapping() {
        let mut m = base_map(); m.insert("sensors".into(), Value::Array(vec![])); assert!(parse(m).is_err());
    }
    #[test]
    fn test_config_rejects_empty_motors_list() {
        let mut m = base_map(); m.insert("motors".into(), Value::Array(vec![])); err_has(parse(m), "motors");
    }
    #[test]
    fn test_config_rejects_empty_controller_list() {
        let mut m = base_map(); m.insert("controller".into(), Value::Array(vec![])); err_has(parse(m), "controller");
    }

    #[test]
    fn test_config_rejects_uppercase_pwm_source() {
        let mut map = base_map();
        let mut busses = map["busses"].as_object().unwrap().clone();
        busses.insert("dc_pwm_source".into(), Value::String("PCA".into()));
        map.insert("busses".into(), Value::Object(busses));
        err_has(parse(map), "pwm_source");
    }

    #[test]
    fn test_config_rejects_controller_zero_range_at_bound_default() {
        let mut map = base_map();
        let mut entry = ctrl0(&map);
        entry.insert("min".into(), serde_json::json!(0)); entry.insert("max".into(), serde_json::json!(10));
        entry.insert("default".into(), serde_json::json!(0));
        map.insert("controller".into(), Value::Array(vec![Value::Object(entry)]));
        err_has(parse(map), "invalid range");
    }

    #[test]
    fn test_config_rejects_unknown_sensor_or_type() {
        let mut map = base_map();
        map.insert("sensors".into(), serde_json::json!({"unknown_sensor": true}));
        assert!(parse(map.clone()).is_err());
        map.insert("sensors".into(), serde_json::json!({"motor_current": "yes"}));
        assert!(parse(map).is_err());
    }

    #[test]
    fn test_config_accepts_motion_controller_block() {
        let mc = serde_json::json!({"rotation_multiplier":100.0,"min_speed":20.0,"max_speed":100.0,"min_distance":0.7,"max_distance":3.0,"max_angular_vel":100.0,"angle_deadband_max":0.050,"angle_deadband_min":0.015,"angle_deadband_max_distance":1.0});
        let mut map = base_map(); map.insert("motion_controller".into(), mc);
        let m = parse(map).unwrap().motion_controller.unwrap();
        assert!((m.rotation_multiplier - 100.0).abs() < 1e-9 && (m.min_distance - 0.7).abs() < 1e-9);
    }

    #[test]
    fn test_motion_controller_rejects_invalid_minmax_pairs() {
        let mc_json = r#"{"rotation_multiplier":100.0,"min_speed":20.0,"max_speed":100.0,"min_distance":0.7,"max_distance":3.0,"max_angular_vel":100.0,"angle_deadband_max":0.050,"angle_deadband_min":0.015,"angle_deadband_max_distance":1.0}"#;
        let mut mc: serde_json::Map<String, Value> = serde_json::from_str(mc_json).unwrap();
        mc.insert("min_distance".into(), serde_json::json!(10)); mc.insert("max_distance".into(), serde_json::json!(5));
        let mut map = base_map(); map.insert("motion_controller".into(), Value::Object(mc));
        assert!(parse(map).is_err());
    }
}
