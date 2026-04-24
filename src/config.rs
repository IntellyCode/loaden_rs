//! Runtime configuration loading and validation.
//!
//! Mirrors `robot/config.py`.  The public entry-point is [`Config::new`].
//!
//! # Design notes
//!
//! ## Strict bool (pydantic `StrictBool`)
//! Pydantic's `StrictBool` rejects strings like `"yes"` and integers.  In
//! `serde_json` every field is first parsed as a `serde_json::Value`; we then
//! manually check that sensor-map values and `inverted` fields are
//! `Value::Bool(_)` before converting.  This gives the same rejection
//! behaviour as `StrictBool`.
//!
//! ## Logging `mode` pre-validator
//! Pydantic uses `mode="before"` to trim whitespace and lowercase `mode` before
//! it is matched against the `Literal`.  We replicate this by normalising the
//! raw string inside `LoggingSchema`'s validation pass: we call
//! `.trim().to_lowercase()` on whatever the JSON supplied and then match against
//! `"default"` / `"tabular"`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::Value;
use thiserror::Error;

use crate::hardware::sensor_keys;

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// All errors that can arise when loading or validating configuration.
#[derive(Debug, Error)]
pub enum ConfigError {
    /// JSON (de)serialisation error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// A field or cross-field validation constraint was violated.
    #[error("Validation error: {0}")]
    Validation(String),

    /// An I/O error (e.g. file not found).
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

// Convenience constructor
fn validation_err(msg: impl Into<String>) -> ConfigError {
    ConfigError::Validation(msg.into())
}

// ---------------------------------------------------------------------------
// LoggingLevel
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// BusSchema
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct BusSchema {
    pub dc_pwm_frequency: u32,
    pub dc_pwm_source: String,
    pub servo_pwm_frequency: Option<u32>,
    pub servo_pwm_source: Option<String>,
}

impl BusSchema {
    fn validate(&self) -> Result<(), ConfigError> {
        if self.dc_pwm_frequency == 0 {
            return Err(validation_err("dc_pwm_frequency must be > 0"));
        }
        if self.dc_pwm_source != "gpio" && self.dc_pwm_source != "pca" {
            return Err(validation_err(format!(
                "dc_pwm_source must be 'gpio' or 'pca', got '{}'",
                self.dc_pwm_source
            )));
        }
        if let Some(f) = self.servo_pwm_frequency {
            if f == 0 {
                return Err(validation_err("servo_pwm_frequency must be > 0"));
            }
        }
        if let Some(src) = &self.servo_pwm_source {
            if src != "gpio" && src != "pca" {
                return Err(validation_err(format!(
                    "servo_pwm_source must be 'gpio' or 'pca', got '{src}'"
                )));
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// MotorSchema
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct MotorSchema {
    pub name: String,
    pub rpwm: u32,
    pub lpwm: u32,
    pub r_en: u32,
    pub l_en: u32,
    pub reversed: Option<bool>,
}

// ---------------------------------------------------------------------------
// ServoSchema
// ---------------------------------------------------------------------------

/// Configuration for a single servo motor.
///
/// PWM servos (`type = "pwm"`) use `pwm_pin`, `min_angle`, `max_angle`,
/// `min_pulse`, and `max_pulse`.  UART (ST3215) servos (`type = "uart"`) use
/// `id`, `min_angle`, `max_angle`, `min_tick`, and `max_tick`.  All fields
/// other than `name` and `type` are optional so that both servo families can
/// share one struct.
#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct ServoSchema {
    pub name: String,
    /// Must be `"pwm"` or `"uart"`.
    #[serde(rename = "type")]
    pub servo_type: String,
    /// PWM channel/pin number (PWM servos).
    pub pwm_pin: Option<u32>,
    pub min_angle: Option<f64>,
    pub max_angle: Option<f64>,
    /// Minimum pulse width in microseconds (PWM servos).
    pub min_pulse: Option<f64>,
    /// Maximum pulse width in microseconds (PWM servos).
    pub max_pulse: Option<f64>,
    /// ST3215 bus ID (UART servos).
    pub id: Option<u8>,
    /// Minimum tick position (UART servos).
    pub min_tick: Option<i32>,
    /// Maximum tick position (UART servos).
    pub max_tick: Option<i32>,
}

impl ServoSchema {
    fn validate(&self) -> Result<(), ConfigError> {
        if self.name.trim().is_empty() {
            return Err(validation_err("servo name must not be empty"));
        }
        if self.servo_type != "pwm" && self.servo_type != "uart" {
            return Err(validation_err(format!(
                "servo type must be 'pwm' or 'uart', got '{}'",
                self.servo_type
            )));
        }
        Ok(())
    }
}

impl MotorSchema {
    fn validate_and_apply(&mut self) -> Result<(), ConfigError> {
        if self.name.trim().is_empty() {
            return Err(validation_err("motor name must not be empty"));
        }
        // Apply reverse mapping (pydantic model_validator mode="after")
        if self.reversed == Some(true) {
            std::mem::swap(&mut self.rpwm, &mut self.lpwm);
            std::mem::swap(&mut self.r_en, &mut self.l_en);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// LoggingSchema
// ---------------------------------------------------------------------------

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

fn default_logging_level() -> LoggingLevel {
    LoggingLevel::Info
}

fn default_logging_mode() -> String {
    "default".to_string()
}

impl LoggingSchema {
    fn validate(&mut self) -> Result<(), ConfigError> {
        // mode='before' normaliser: trim + lowercase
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

// ---------------------------------------------------------------------------
// ControllerEntrySchema
// ---------------------------------------------------------------------------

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
        // Deserialize into a raw Value so we can do strict-bool checking on
        // `inverted` before conversion.
        let raw = serde_json::Map::<String, Value>::deserialize(deserializer)?;

        let name = raw
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| serde::de::Error::custom("missing field `name`"))?
            .to_string();
        let code = raw
            .get("code")
            .and_then(Value::as_str)
            .ok_or_else(|| serde::de::Error::custom("missing field `code`"))?
            .to_string();

        // Strict bool: `inverted` must be a JSON boolean literal.
        let inverted_val = raw
            .get("inverted")
            .ok_or_else(|| serde::de::Error::custom("missing field `inverted`"))?;
        let Value::Bool(inverted) = inverted_val else {
            return Err(serde::de::Error::custom(
                "field `inverted` must be a boolean (strict bool)",
            ));
        };
        let inverted = *inverted;

        let min = raw
            .get("min")
            .map(|v| {
                v.as_i64()
                    .and_then(|n| i32::try_from(n).ok())
                    .ok_or_else(|| serde::de::Error::custom("field `min` must be an integer"))
            })
            .transpose()?;
        let max = raw
            .get("max")
            .map(|v| {
                v.as_i64()
                    .and_then(|n| i32::try_from(n).ok())
                    .ok_or_else(|| serde::de::Error::custom("field `max` must be an integer"))
            })
            .transpose()?;
        let default = raw
            .get("default")
            .map(|v| {
                v.as_i64()
                    .and_then(|n| i32::try_from(n).ok())
                    .ok_or_else(|| serde::de::Error::custom("field `default` must be an integer"))
            })
            .transpose()?;

        Ok(ControllerEntrySchema {
            name,
            code,
            min,
            max,
            default,
            inverted,
        })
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
        // Range / default validation (pydantic model_validator mode="after")
        if let (Some(lower), Some(upper)) = (self.min, self.max) {
            // Infer default if not provided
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

// ---------------------------------------------------------------------------
// Vision sub-schemas
// ---------------------------------------------------------------------------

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
        if self.width == 0 {
            return Err(validation_err("vision.camera.width must be > 0"));
        }
        if self.height == 0 {
            return Err(validation_err("vision.camera.height must be > 0"));
        }
        if self.fps == 0 {
            return Err(validation_err("vision.camera.fps must be > 0"));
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

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct VisionProcessorSchema {
    pub depth_bins: u32,
    pub top_trim_percent: f64,
    pub bottom_trim_percent: f64,
    pub empty_bin_epsilon: f64,
}

impl VisionProcessorSchema {
    fn validate(&self) -> Result<(), ConfigError> {
        if self.depth_bins == 0 {
            return Err(validation_err("vision.processor.depth_bins must be > 0"));
        }
        if !(0.0..1.0).contains(&self.top_trim_percent) {
            return Err(validation_err(
                "vision.processor.top_trim_percent must be in [0,1)",
            ));
        }
        if !(0.0..1.0).contains(&self.bottom_trim_percent) {
            return Err(validation_err(
                "vision.processor.bottom_trim_percent must be in [0,1)",
            ));
        }
        if self.empty_bin_epsilon <= 0.0 {
            return Err(validation_err(
                "vision.processor.empty_bin_epsilon must be > 0",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct VisionReIDSchema {
    pub model: String,
    pub similarity_threshold: f64,
    pub embedding_alpha: f64,
    #[serde(default = "default_refresh_interval")]
    pub refresh_interval: u32,
}

fn default_refresh_interval() -> u32 {
    5
}

impl VisionReIDSchema {
    fn validate(&self) -> Result<(), ConfigError> {
        if self.model.trim().is_empty() {
            return Err(validation_err("vision.reid.model must not be empty"));
        }
        if !(0.0..=1.0).contains(&self.similarity_threshold) {
            return Err(validation_err(
                "vision.reid.similarity_threshold must be in [0,1]",
            ));
        }
        if self.embedding_alpha <= 0.0 || self.embedding_alpha > 1.0 {
            return Err(validation_err(
                "vision.reid.embedding_alpha must be in (0,1]",
            ));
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
        self.processor.validate()?;
        self.reid.validate()?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// AutonomousPlannerSchema
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct AutonomousPlannerSchema {
    pub guide_point_smoothing: f64,
    pub lookahead_distance_ratio: f64,
}

// ---------------------------------------------------------------------------
// MotionControllerSchema
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct MotionControllerSchema {
    pub rotation_multiplier: f64,
    pub min_speed: f64,
    pub max_speed: f64,
    pub min_distance: f64,
    pub max_distance: f64,
    pub min_angular_vel: f64,
    pub max_angular_vel: f64,
    pub angle_deadband: f64,
}

impl MotionControllerSchema {
    fn validate(&self) -> Result<(), ConfigError> {
        if self.min_distance <= 0.0 {
            return Err(validation_err(
                "motion_controller.min_distance must be > 0",
            ));
        }
        if self.max_distance <= 0.0 {
            return Err(validation_err(
                "motion_controller.max_distance must be > 0",
            ));
        }
        if self.min_angular_vel < 0.0 {
            return Err(validation_err(
                "motion_controller.min_angular_vel must be >= 0",
            ));
        }
        if self.max_speed <= self.min_speed {
            return Err(validation_err(
                "'motion_controller.max_speed' must be greater than min_speed",
            ));
        }
        if self.max_distance <= self.min_distance {
            return Err(validation_err(
                "'motion_controller.max_distance' must be greater than min_distance",
            ));
        }
        if self.max_angular_vel <= self.min_angular_vel {
            return Err(validation_err(
                "'motion_controller.max_angular_vel' must be greater than in_angular_vel",
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// RobotConfigSchema
// ---------------------------------------------------------------------------

/// Intermediate deserialization target for the sensors field.
///
/// We cannot directly use `HashMap<String, bool>` because serde will happily
/// coerce strings → bools.  We instead deserialize into `HashMap<String, Value>`
/// and check each entry ourselves.
#[derive(Debug, Clone, Deserialize, serde::Serialize)]
struct RobotConfigRaw {
    motors: Vec<MotorSchema>,
    #[serde(default)]
    servos: Vec<ServoSchema>,
    busses: BusSchema,
    logging: LoggingSchema,
    controller: Vec<ControllerEntrySchema>,
    #[serde(default)]
    sleep_time: f64,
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
    pub servos: Vec<ServoSchema>,
    pub busses: BusSchema,
    pub logging: LoggingSchema,
    pub controller: Vec<ControllerEntrySchema>,
    pub sleep_time: f64,
    pub sensors: HashMap<String, bool>,
    pub vision: Option<VisionSchema>,
    pub autonomous_planner: Option<AutonomousPlannerSchema>,
    pub autonomous_parameters: Option<AutonomousPlannerSchema>,
    pub motion_controller: Option<MotionControllerSchema>,
}

impl RobotConfigSchema {
    /// Deserialize from a `serde_json::Value` and run all validators.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Validation`] if any field fails validation.
    pub fn from_json_value(v: Value) -> Result<Self, ConfigError> {
        let raw: RobotConfigRaw = serde_json::from_value(v).map_err(|e| {
            // Improve message legibility: surface "missing field" directly
            ConfigError::Validation(e.to_string())
        })?;
        Self::from_raw(raw)
    }

    fn from_raw(mut raw: RobotConfigRaw) -> Result<Self, ConfigError> {
        // motors — min 1
        if raw.motors.is_empty() {
            return Err(validation_err("motors list must not be empty"));
        }
        for m in &mut raw.motors {
            m.validate_and_apply()?;
        }

        // servos — optional; validate each entry if present
        for s in &raw.servos {
            s.validate()?;
        }

        // busses
        raw.busses.validate()?;

        // logging (mutating normaliser)
        raw.logging.validate()?;

        // controller — min 1
        if raw.controller.is_empty() {
            return Err(validation_err("controller list must not be empty"));
        }
        for c in &mut raw.controller {
            c.validate_and_apply()?;
        }

        // sleep_time ≥ 0
        if raw.sleep_time < 0.0 {
            return Err(validation_err("sleep_time must be >= 0"));
        }

        // sensors — must be an object (not array, not null, etc.) with strict bools
        let sensors: HashMap<String, bool> = match &raw.sensors {
            Value::Object(map) => {
                let mut out = HashMap::new();
                for (k, v) in map {
                    match v {
                        Value::Bool(b) => {
                            out.insert(k.clone(), *b);
                        }
                        _ => {
                            return Err(validation_err(format!(
                                "sensor '{k}' value must be a boolean (strict bool), got {v:?}"
                            )));
                        }
                    }
                }
                out
            }
            Value::Null => HashMap::new(), // field absent is equivalent to {}
            _ => {
                return Err(validation_err(
                    "sensors must be an object mapping sensor keys to booleans",
                ));
            }
        };

        // vision
        if let Some(v) = &raw.vision {
            v.validate()?;
        }

        // motion_controller
        if let Some(mc) = &raw.motion_controller {
            mc.validate()?;
        }

        // Cross-field: duplicate controller names
        let names: Vec<&str> = raw.controller.iter().map(|c| c.name.as_str()).collect();
        let unique: std::collections::HashSet<&str> = names.iter().copied().collect();
        if names.len() != unique.len() {
            return Err(validation_err(
                "duplicate controller input names are not allowed",
            ));
        }

        // Cross-field: sensor keys must be known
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
            servos: raw.servos,
            busses: raw.busses,
            logging: raw.logging,
            controller: raw.controller,
            sleep_time: raw.sleep_time,
            sensors,
            vision: raw.vision,
            autonomous_planner: raw.autonomous_planner,
            autonomous_parameters: raw.autonomous_parameters,
            motion_controller: raw.motion_controller,
        })
    }
}

// ---------------------------------------------------------------------------
// Config — public API
// ---------------------------------------------------------------------------

/// Loaded and validated runtime configuration.
///
/// # Changes from Python
/// `path` is required; Python's `__file__`-relative default is not replicated
/// because Rust has no equivalent at runtime.  Callers must always supply a
/// path explicitly.
#[derive(Debug)]
pub struct Config {
    path: PathBuf,
    data: RobotConfigSchema,
}

impl Config {
    /// Load, deserialize, and validate the configuration at `path`.
    ///
    /// After successful validation, if `logging.path` is set, that directory is
    /// resolved relative to `path.parent().parent()` (mirroring the Python
    /// `(self.path.parent.parent / Path(log_path)).resolve()`) and created.
    ///
    /// The resolved logging path is stored back into `data.logging.path`.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if the file cannot be read, parsed, or validated.
    pub fn new(path: &Path) -> Result<Self, ConfigError> {
        let json_str = std::fs::read_to_string(path)?;
        let raw_value: Value = serde_json::from_str(&json_str)?;
        let mut data = RobotConfigSchema::from_json_value(raw_value)?;

        // Resolve & create logging directory if logging.path is set.
        if let Some(log_path_str) = data.logging.path.clone() {
            // Equivalent to: (self.path.parent.parent / Path(log_path)).resolve()
            let config_dir = path.parent().ok_or_else(|| {
                validation_err("cannot determine parent directory of config path")
            })?;
            let base_dir = config_dir.parent().ok_or_else(|| {
                validation_err("cannot determine grandparent directory of config path")
            })?;
            let log_dir = base_dir.join(&log_path_str);
            std::fs::create_dir_all(&log_dir)?;
            // canonicalize() mirrors Python's Path.resolve()
            let canonical = log_dir.canonicalize()?;
            data.logging.path = Some(canonical.to_string_lossy().into_owned());
        }

        Ok(Config {
            path: path.to_path_buf(),
            data,
        })
    }

    /// Construct a `Config` directly from a pre-built `RobotConfigSchema`
    /// without loading or validating a file.
    ///
    /// This is the Rust equivalent of Python's `NonValidatingConfig` helper
    /// used in unit tests.  Only available in `#[cfg(test)]` contexts to
    /// prevent accidental use in production code.
    #[cfg(test)]
    #[must_use]
    pub fn from_schema(data: RobotConfigSchema) -> Self {
        Config {
            path: std::path::PathBuf::from("<test>"),
            data,
        }
    }

    // -----------------------------------------------------------------------
    // Typed accessors (preferred over generic Index)
    // -----------------------------------------------------------------------

    #[must_use]
    pub fn motors(&self) -> &[MotorSchema] {
        &self.data.motors
    }

    #[must_use]
    pub fn servos(&self) -> &[ServoSchema] {
        &self.data.servos
    }

    #[must_use]
    pub fn busses(&self) -> &BusSchema {
        &self.data.busses
    }

    #[must_use]
    pub fn logging(&self) -> &LoggingSchema {
        &self.data.logging
    }

    #[must_use]
    pub fn controller(&self) -> &[ControllerEntrySchema] {
        &self.data.controller
    }

    #[must_use]
    pub fn sleep_time(&self) -> f64 {
        self.data.sleep_time
    }

    #[must_use]
    pub fn sensors(&self) -> &HashMap<String, bool> {
        &self.data.sensors
    }

    #[must_use]
    pub fn vision(&self) -> Option<&VisionSchema> {
        self.data.vision.as_ref()
    }

    #[must_use]
    pub fn autonomous_planner(&self) -> Option<&AutonomousPlannerSchema> {
        self.data.autonomous_planner.as_ref()
    }

    #[must_use]
    pub fn autonomous_parameters(&self) -> Option<&AutonomousPlannerSchema> {
        self.data.autonomous_parameters.as_ref()
    }

    #[must_use]
    pub fn motion_controller(&self) -> Option<&MotionControllerSchema> {
        self.data.motion_controller.as_ref()
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    // -----------------------------------------------------------------------
    // Python-compatible bracket/get API
    // -----------------------------------------------------------------------

    /// Retrieve a top-level section as a `serde_json::Value`.
    ///
    /// Mirrors `Config.__getitem__` — supports keys: `"motors"`, `"busses"`,
    /// `"logging"`, `"controller"`, `"sleep_time"`, `"sensors"`,
    /// `"vision"`, `"autonomous_planner"`, `"autonomous_parameters"`,
    /// `"motion_controller"`.
    #[must_use]
    pub fn get_value(&self, key: &str) -> Option<Value> {
        match key {
            "motors" => serde_json::to_value(&self.data.motors).ok(),
            "servos" => serde_json::to_value(&self.data.servos).ok(),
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

    /// Find a controller entry by name.  Mirrors `get_controller_input`.
    #[must_use]
    pub fn get_controller_input(&self, name: &str) -> Option<&ControllerEntrySchema> {
        self.data.controller.iter().find(|c| c.name == name)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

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

    // -----------------------------------------------------------------------
    // test 1: logging block normalisation + directory creation
    // -----------------------------------------------------------------------
    #[test]
    fn test_config_normalizes_logging_block_and_creates_directory() {
        let dir = TempDir::new().unwrap();
        let mut payload = base_config();
        // Logging mode with surrounding whitespace + uppercase — must be normalised.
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

        // Logging path must be resolved to tmp_path/logs/session and exist.
        let log_path_str = logging.path.as_ref().expect("logging.path should be set");
        let log_path = PathBuf::from(log_path_str);
        let expected = dir.path().join("logs").join("session").canonicalize().unwrap();
        assert_eq!(log_path, expected);
        assert!(expected.is_dir());
    }

    // -----------------------------------------------------------------------
    // test 2: motor missing required field
    // -----------------------------------------------------------------------
    #[test]
    fn test_config_rejects_motor_missing_required_fields() {
        let dir = TempDir::new().unwrap();
        let mut payload = base_config();
        // Remove lpwm from the first motor.
        let motors = payload["motors"].as_array().unwrap();
        let mut motor = motors[0].as_object().unwrap().clone();
        motor.remove("lpwm");
        payload.insert("motors".to_string(), Value::Array(vec![Value::Object(motor)]));
        let config_path = write_config(&dir, &payload);

        let result = Config::new(&config_path);
        assert!(result.is_err(), "should fail with missing field");
        let err_str = format!("{:?}", result.unwrap_err()).to_lowercase();
        assert!(
            err_str.contains("missing"),
            "error should contain 'missing', got: {err_str}"
        );
    }

    // -----------------------------------------------------------------------
    // test 3: duplicate controller names
    // -----------------------------------------------------------------------
    #[test]
    fn test_config_detects_duplicate_controller_names() {
        let dir = TempDir::new().unwrap();
        let mut payload = base_config();
        let second = serde_json::json!({
            "name": "throttle",
            "code": "ABS_Y",
            "inverted": false
        });
        let mut ctrl = payload["controller"].as_array().unwrap().clone();
        ctrl.push(second);
        payload.insert("controller".to_string(), Value::Array(ctrl));
        let config_path = write_config(&dir, &payload);

        let result = Config::new(&config_path);
        assert!(result.is_err());
        let err_str = format!("{:?}", result.unwrap_err()).to_lowercase();
        assert!(
            err_str.contains("duplicate"),
            "error should contain 'duplicate', got: {err_str}"
        );
    }

    // -----------------------------------------------------------------------
    // test 4: empty controller list
    // -----------------------------------------------------------------------
    #[test]
    fn test_config_rejects_empty_controller_list() {
        let dir = TempDir::new().unwrap();
        let mut payload = base_config();
        payload.insert("controller".to_string(), Value::Array(vec![]));
        let config_path = write_config(&dir, &payload);

        let result = Config::new(&config_path);
        assert!(result.is_err());
        let err_str = format!("{:?}", result.unwrap_err()).to_lowercase();
        assert!(
            err_str.contains("controller"),
            "error should contain 'controller', got: {err_str}"
        );
    }

    // -----------------------------------------------------------------------
    // test 5: missing inverted field
    // -----------------------------------------------------------------------
    #[test]
    fn test_config_rejects_missing_controller_inverted() {
        let dir = TempDir::new().unwrap();
        let mut payload = base_config();
        let ctrl = payload["controller"].as_array().unwrap();
        let mut entry = ctrl[0].as_object().unwrap().clone();
        entry.remove("inverted");
        payload.insert(
            "controller".to_string(),
            Value::Array(vec![Value::Object(entry)]),
        );
        let config_path = write_config(&dir, &payload);

        let result = Config::new(&config_path);
        assert!(result.is_err());
        let err_str = format!("{:?}", result.unwrap_err()).to_lowercase();
        assert!(
            err_str.contains("inverted"),
            "error should contain 'inverted', got: {err_str}"
        );
    }

    // -----------------------------------------------------------------------
    // test 6: non-bool inverted (strict bool)
    // -----------------------------------------------------------------------
    #[test]
    fn test_config_rejects_non_bool_controller_inverted() {
        let dir = TempDir::new().unwrap();
        let mut payload = base_config();
        let ctrl = payload["controller"].as_array().unwrap();
        let mut entry = ctrl[0].as_object().unwrap().clone();
        entry.insert("inverted".to_string(), Value::String("yes".to_string()));
        payload.insert(
            "controller".to_string(),
            Value::Array(vec![Value::Object(entry)]),
        );
        let config_path = write_config(&dir, &payload);

        let result = Config::new(&config_path);
        assert!(result.is_err());
        let err_str = format!("{:?}", result.unwrap_err()).to_lowercase();
        assert!(
            err_str.contains("inverted"),
            "error should contain 'inverted', got: {err_str}"
        );
    }

    // -----------------------------------------------------------------------
    // test 7: default inferred from range
    // -----------------------------------------------------------------------
    #[test]
    fn test_config_infers_controller_default_when_range_provided() {
        let dir = TempDir::new().unwrap();
        let mut payload = base_config();
        let ctrl = payload["controller"].as_array().unwrap();
        let mut entry = ctrl[0].as_object().unwrap().clone();
        entry.remove("default");
        entry.insert("min".to_string(), serde_json::json!(10));
        entry.insert("max".to_string(), serde_json::json!(20));
        payload.insert(
            "controller".to_string(),
            Value::Array(vec![Value::Object(entry)]),
        );
        let config_path = write_config(&dir, &payload);

        let config = Config::new(&config_path).expect("should load");
        let entry = &config.controller()[0];
        assert_eq!(entry.default, Some(15));
    }

    // -----------------------------------------------------------------------
    // test 8: sensors must be a mapping (not a list)
    // -----------------------------------------------------------------------
    #[test]
    fn test_config_requires_sensors_mapping() {
        let dir = TempDir::new().unwrap();
        let mut payload = base_config();
        payload.insert("sensors".to_string(), Value::Array(vec![]));
        let config_path = write_config(&dir, &payload);

        let result = Config::new(&config_path);
        assert!(result.is_err(), "sensors as array should be rejected");
    }

    // -----------------------------------------------------------------------
    // test 9: empty motors list
    // -----------------------------------------------------------------------
    #[test]
    fn test_config_rejects_empty_motors_list() {
        let dir = TempDir::new().unwrap();
        let mut payload = base_config();
        payload.insert("motors".to_string(), Value::Array(vec![]));
        let config_path = write_config(&dir, &payload);

        let result = Config::new(&config_path);
        assert!(result.is_err());
        let err_str = format!("{:?}", result.unwrap_err()).to_lowercase();
        assert!(
            err_str.contains("motors"),
            "error should contain 'motors', got: {err_str}"
        );
    }

    // -----------------------------------------------------------------------
    // test 10: uppercase pwm_source rejected
    // -----------------------------------------------------------------------
    #[test]
    fn test_config_rejects_uppercase_pwm_source() {
        let dir = TempDir::new().unwrap();
        let mut payload = base_config();
        let mut busses = payload["busses"].as_object().unwrap().clone();
        busses.insert(
            "dc_pwm_source".to_string(),
            Value::String("PCA".to_string()),
        );
        payload.insert("busses".to_string(), Value::Object(busses));
        let config_path = write_config(&dir, &payload);

        let result = Config::new(&config_path);
        assert!(result.is_err());
        let err_str = format!("{:?}", result.unwrap_err()).to_lowercase();
        assert!(
            err_str.contains("pwm_source"),
            "error should contain 'pwm_source', got: {err_str}"
        );
    }

    // -----------------------------------------------------------------------
    // test 11: controller default at range bound
    // -----------------------------------------------------------------------
    #[test]
    fn test_config_rejects_controller_zero_range_at_bound_default() {
        let dir = TempDir::new().unwrap();
        let mut payload = base_config();
        let ctrl = payload["controller"].as_array().unwrap();
        let mut entry = ctrl[0].as_object().unwrap().clone();
        entry.insert("min".to_string(), serde_json::json!(0));
        entry.insert("max".to_string(), serde_json::json!(10));
        entry.insert("default".to_string(), serde_json::json!(0));
        payload.insert(
            "controller".to_string(),
            Value::Array(vec![Value::Object(entry)]),
        );
        let config_path = write_config(&dir, &payload);

        let result = Config::new(&config_path);
        assert!(result.is_err());
        let err_str = format!("{:?}", result.unwrap_err()).to_lowercase();
        assert!(
            err_str.contains("invalid range"),
            "error should contain 'invalid range', got: {err_str}"
        );
    }

    // -----------------------------------------------------------------------
    // test 12: unknown sensor key + non-bool sensor value
    // -----------------------------------------------------------------------
    #[test]
    fn test_config_rejects_unknown_sensor_or_type() {
        let dir = TempDir::new().unwrap();

        // Part 1: unknown sensor key
        let mut payload = base_config();
        payload.insert(
            "sensors".to_string(),
            serde_json::json!({"unknown_sensor": true}),
        );
        let config_path = write_config(&dir, &payload);
        assert!(Config::new(&config_path).is_err(), "unknown sensor key should fail");

        // Part 2: non-bool sensor value (strict bool)
        payload.insert(
            "sensors".to_string(),
            serde_json::json!({"motor_current": "yes"}),
        );
        let config_path2 = write_config(&dir, &payload);
        assert!(Config::new(&config_path2).is_err(), "non-bool sensor value should fail");
    }

    // -----------------------------------------------------------------------
    // test 13: motion_controller block accepted
    // -----------------------------------------------------------------------
    #[test]
    fn test_config_accepts_motion_controller_block() {
        let dir = TempDir::new().unwrap();
        let mut payload = base_config();
        payload.insert(
            "motion_controller".to_string(),
            serde_json::json!({
                "rotation_multiplier": 1.2,
                "min_speed": 0.1,
                "max_speed": 2.0,
                "min_distance": 0.2,
                "max_distance": 5.0,
                "min_angular_vel": 0.1,
                "max_angular_vel": 1.0,
                "angle_deadband": 0.05
            }),
        );
        let config_path = write_config(&dir, &payload);

        let config = Config::new(&config_path).expect("should load with motion_controller");
        let mc = config.motion_controller().expect("motion_controller should be present");
        assert!((mc.rotation_multiplier - 1.2).abs() < 1e-9);
        assert!((mc.min_speed - 0.1).abs() < 1e-9);
        assert!((mc.max_speed - 2.0).abs() < 1e-9);
        assert!((mc.min_distance - 0.2).abs() < 1e-9);
        assert!((mc.max_distance - 5.0).abs() < 1e-9);
        assert!((mc.min_angular_vel - 0.1).abs() < 1e-9);
        assert!((mc.max_angular_vel - 1.0).abs() < 1e-9);
        assert!((mc.angle_deadband - 0.05).abs() < 1e-9);
    }

    // -----------------------------------------------------------------------
    // test 14: motion_controller invalid min/max pairs (parametrized in Python)
    // -----------------------------------------------------------------------
    fn motion_controller_base() -> serde_json::Map<String, Value> {
        serde_json::from_str(r#"{
            "rotation_multiplier": 1.2,
            "min_speed": 0.1,
            "max_speed": 2.0,
            "min_distance": 0.2,
            "max_distance": 5.0,
            "min_angular_vel": 0.1,
            "max_angular_vel": 1.0,
            "angle_deadband": 0.05
        }"#).unwrap()
    }

    #[test]
    fn test_motion_controller_rejects_invalid_minmax_pairs() {
        let pairs = [
            ("min_speed", "max_speed"),
            ("min_distance", "max_distance"),
            ("min_angular_vel", "max_angular_vel"),
        ];

        for (min_key, max_key) in pairs {
            let dir = TempDir::new().unwrap();
            let mut payload = base_config();
            let mut mc = motion_controller_base();
            mc.insert(min_key.to_string(), serde_json::json!(10));
            mc.insert(max_key.to_string(), serde_json::json!(5));
            payload.insert("motion_controller".to_string(), Value::Object(mc));
            let config_path = write_config(&dir, &payload);

            let result = Config::new(&config_path);
            assert!(
                result.is_err(),
                "should fail for pair ({min_key}, {max_key})"
            );
        }
    }
}
