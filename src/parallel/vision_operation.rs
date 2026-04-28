//! Vision pipeline operation: camera → TrackingPipeline → ReIdAssigner → depth.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss,
         clippy::cast_sign_loss, clippy::cast_possible_wrap)]

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use image::{ImageBuffer, Rgb, RgbImage};
use ndarray::Array2;
use tracing::{warn, debug};

use crate::config::Config;
use crate::hardware::HardwareContext;
use crate::parallel::context::Context;
use crate::parallel::operation::Operation;
use crate::processing::{DataProcessor, VisionProcessor, VisionSnapshot};
use crate::hardware::camera::{ColorFrame, DepthFrame};
use crate::vision::{Recording, TrackingPipeline, ReIdAssigner};

const STAGES: [(&str, &str); 5] = [
    ("camera",   "VisionProfile:camera_ms"),
    ("arrays",   "VisionProfile:arrays_ms"),
    ("tracking", "VisionProfile:tracking_ms"),
    ("reid",     "VisionProfile:reid_ms"),
    ("total",    "VisionProfile:total_ms"),
];

/// Accumulates per-stage durations and emits averaged tab entries every `interval` frames.
struct VisionProfile {
    totals: [f64; 5],
    frame_count: u32,
    interval: u32,
    value_buf: String,
}

impl VisionProfile {
    fn new(interval: u32) -> Self {
        Self { totals: [0.0; 5], frame_count: 0, interval, value_buf: String::with_capacity(8) }
    }

    /// Add a duration (in seconds) for a named stage.
    fn record(&mut self, stage: &'static str, dt: f64) {
        if let Some(i) = STAGES.iter().position(|(s, _)| *s == stage) {
            self.totals[i] += dt;
        }
    }

    /// Emit tab entries if the interval has been reached, then reset.
    /// An interval of 0 means profiling is disabled (Python parity: `if not self.profile_interval: return`).
    fn emit_if_due(&mut self) {
        if self.interval == 0 {
            return;
        }
        self.frame_count += 1;
        if self.frame_count < self.interval {
            return;
        }
        let n = f64::from(self.frame_count);
        for (i, &total) in self.totals.iter().enumerate() {
            let avg_ms = (total * 1000.0 / n * 10.0).round() / 10.0;
            use std::fmt::Write as _;
            self.value_buf.clear();
            let _ = write!(self.value_buf, "{avg_ms:.1}");
            crate::logs::tab(STAGES[i].1, &self.value_buf);
        }
        self.frame_count = 0;
        self.totals = [0.0; 5];
    }
}

struct RealPipeline {
    tracking: TrackingPipeline,
    reid: ReIdAssigner,
    vision_processor: VisionProcessor,
}

/// Full vision pipeline operation; falls back to stub mode when models can't load.
pub struct VisionOperation {
    pub context: Arc<Context<VisionSnapshot>>,
    hw: Arc<HardwareContext>,
    /// `None` = stub mode.
    pipeline: Option<Box<RealPipeline>>,
    name: String,
    profile: VisionProfile,
    recording: Option<Recording>,
}

impl VisionOperation {
    /// Build a real (or stub-fallback) `VisionOperation`.
    pub fn new(config: &Config, hw: Arc<HardwareContext>) -> Self {
        let context = Arc::new(Context::new());
        let Some(vcfg) = config.vision() else {
            warn!("VisionOperation: no 'vision' config block — running in stub mode");
            return Self::stub(context, hw);
        };
        { let mut cam = hw.camera(); cam.setup(&vcfg.camera.device, vcfg.camera.width, vcfg.camera.height, vcfg.camera.fps); }
        let vision_processor = VisionProcessor::new(&vcfg.processor);
        let cam = &vcfg.camera;
        let recording = if config.recording() {
            Recording::new(cam.width, cam.height, cam.fps)
                .map_err(|e| warn!(error=%e, "VisionOperation: failed to open recording"))
                .ok()
        } else {
            None
        };
        let pipeline = Box::new(RealPipeline {
            tracking: TrackingPipeline::new(vcfg, Arc::clone(&hw)),
            reid: ReIdAssigner::new(&vcfg.reid, Arc::clone(&hw)),
            vision_processor,
        });
        Self { context, hw, pipeline: Some(pipeline), name: "VisionOperation".to_string(), profile: VisionProfile::new(vcfg.profile_interval), recording }
    }

    fn stub(context: Arc<Context<VisionSnapshot>>, hw: Arc<HardwareContext>) -> Self {
        Self { context, hw, pipeline: None, name: "VisionOperation".to_string(), profile: VisionProfile::new(30), recording: None }
    }

    #[must_use]
    pub fn context_handle(&self) -> Arc<Context<VisionSnapshot>> { Arc::clone(&self.context) }

    fn color_to_rgb_image(frame: ColorFrame) -> RgbImage {
        let data = frame.data;
        let (h, w) = (data.shape()[0], data.shape()[1]);
        let flat = if data.is_standard_layout() {
            data.into_raw_vec_and_offset().0
        } else {
            data.as_standard_layout().into_owned().into_raw_vec_and_offset().0
        };
        ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw(w as u32, h as u32, flat)
            .unwrap_or_else(|| RgbImage::new(w as u32, h as u32))
    }

    fn run_real(&mut self, p: &mut RealPipeline) {
        let t0 = Instant::now();
        let (color_frame, depth_frame): (ColorFrame, DepthFrame) = self.hw.camera().read();
        let depth_arc = Arc::new(depth_frame);
        let t_camera = Instant::now();

        let rgb_image = Self::color_to_rgb_image(color_frame);
        let t_arrays = Instant::now();
        self.profile.record("camera",  t_camera.duration_since(t0).as_secs_f64());
        self.profile.record("arrays",  t_arrays.duration_since(t_camera).as_secs_f64());

        let tracks = p.tracking.update(&rgb_image);
        let t_tracking = Instant::now();
        self.profile.record("tracking", t_tracking.duration_since(t_arrays).as_secs_f64());

        let (reid_tracks, smoothed_depths) = if tracks.nrows() > 0 {
            let (person_ids, depths) = p.reid.assign(&rgb_image, &tracks, &depth_arc.data);
            use std::fmt::Write as _;
            let mut k = String::with_capacity(40);
            let mut v = String::with_capacity(8);
            for &pid in &person_ids {
                if pid < 0 { continue; }
                k.clear(); v.clear();
                let _ = write!(&mut k, "ReID:conf_id_{pid}");
                match p.reid.last_similarity(pid) {
                    Some(s) => { let _ = write!(&mut v, "{s:.3}"); }
                    None => v.push('-'),
                }
                crate::logs::tab(&k, &v);
            }
            let mut rt = tracks;
            for (i, pid) in person_ids.iter().enumerate() {
                rt[[i, 4]] = *pid as f32;
            }
            (rt, depths)
        } else {
            (tracks, vec![])
        };
        let t_reid = Instant::now();
        self.profile.record("reid",  t_reid.duration_since(t_tracking).as_secs_f64());
        self.profile.record("total", t_reid.duration_since(t0).as_secs_f64());

        self.context.write(run_vision_processor(&p.vision_processor, depth_arc, &reid_tracks, &smoothed_depths));
        if let Some(rec) = &mut self.recording { rec.write(&rgb_image); }
        debug!(n_tracks = reid_tracks.nrows(), "VisionOperation: frame processed");

        self.profile.emit_if_due();
    }
}

/// Run VisionProcessor with ByteTrack-native `[x1,y1,x2,y2,id]` column order; no reorder copy.
/// `smoothed_depths` are the per-track depths (metres) produced by `ReIdAssigner` (histogram
/// modal-bin algorithm + 10-frame per-person median), matching Python `reid_tracks[:, 7]`.
fn run_vision_processor(vp: &VisionProcessor, depth_frame: Arc<crate::hardware::camera::DepthFrame>, tracks: &Array2<f32>, smoothed_depths: &[f32]) -> VisionSnapshot {
    vp.process((depth_frame, tracks, smoothed_depths))
}

impl Default for VisionOperation {
    fn default() -> Self { Self::stub(Arc::new(Context::new()), Arc::new(HardwareContext::new())) }
}

impl Operation for VisionOperation {
    fn run_loop(&mut self) -> bool {
        match self.pipeline.take() {
            None => {
                let stub_frame = Arc::new(DepthFrame::new(ndarray::Array2::<u16>::zeros((1, 1))));
                self.context.write(VisionSnapshot { depth_frame: stub_frame, tracks: HashMap::new() });
                true
            }
            Some(mut p) => { self.run_real(&mut p); self.pipeline = Some(p); true }
        }
    }
    fn name(&self) -> &str { &self.name }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vision_operation_stub_publishes_empty_tracks() {
        let mut op = VisionOperation::default();
        assert!(op.run_loop());
        assert!(op.context.read().unwrap().tracks.is_empty());
    }

    fn minimal_schema() -> crate::config::RobotConfigSchema {
        use crate::config::{BusSchema, ControllerEntrySchema, LoggingSchema, LoggingLevel, MotorSchema, RobotConfigSchema};
        RobotConfigSchema {
            motors: vec![MotorSchema { name: "m".into(), rpwm: 1, lpwm: 2, r_en: 3, l_en: 4, reversed: None }],
            busses: BusSchema { dc_pwm_frequency: 1000, dc_pwm_source: "pca".into(), servo_pwm_frequency: None, servo_pwm_source: None },
            logging: LoggingSchema { path: None, default_level: LoggingLevel::Info, mode: "default".into(), module_levels: HashMap::new() },
            controller: vec![ControllerEntrySchema { name: "t".into(), code: "ABS_X".into(), min: None, max: None, default: None, inverted: false }],
            sleep_time: 0.0, recording: false, sensors: HashMap::new(),
            vision: None, autonomous_planner: None, autonomous_parameters: None, motion_controller: None,
            leds: None,
        }
    }

    #[test]
    fn test_vision_operation_no_vision_config_is_stub() {
        let mut op = VisionOperation::new(&Config::from_schema(minimal_schema()), Arc::new(HardwareContext::new()));
        assert!(op.pipeline.is_none());
        assert!(op.run_loop());
        assert!(op.context.read().unwrap().tracks.is_empty());
    }

    #[test]
    fn test_vision_profile_accumulates_and_resets() {
        let mut prof = VisionProfile::new(3);
        prof.record("camera", 0.01);
        prof.record("tracking", 0.05);
        prof.emit_if_due(); // frame 1
        assert_eq!(prof.frame_count, 1);
        prof.record("camera", 0.02);
        prof.record("tracking", 0.03);
        prof.emit_if_due(); // frame 2
        assert_eq!(prof.frame_count, 2);
        prof.record("camera", 0.03);
        prof.record("tracking", 0.07);
        prof.emit_if_due(); // frame 3 — should emit and reset
        assert_eq!(prof.frame_count, 0);
        assert!(prof.totals.iter().all(|&t| t == 0.0));
    }
}
