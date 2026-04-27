//! Vision pipeline operation: camera → YOLO → ByteTrack → ReID → depth.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss,
         clippy::cast_sign_loss, clippy::cast_possible_wrap)]

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use image::{ImageBuffer, Rgb, RgbImage};
use ndarray::{Array2, IxDyn, s};
use tracing::{warn, debug};

use crate::config::Config;
use crate::hardware::HardwareContext;
use crate::parallel::context::Context;
use crate::parallel::operation::Operation;
use crate::processing::{DataProcessor, VisionProcessor, VisionSnapshot};
use crate::hardware::camera::{ColorFrame, DepthFrame};
use crate::vision::{ByteTrack, IdentityGallery, PersonTrackMap, Recording};
use crate::vision::inference::InferenceModel;
use crate::vision::processing::{FindClass, LetterBoxer, ReIDPreprocessor};
use crate::utils::similarity::l2_normalize;

#[cfg(feature = "simulate")]
use crate::vision::inference::{BatchedOnnxInferenceModel, OnnxInferenceModel};
#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
use crate::vision::inference::{BatchedHailoInferenceModel, HailoInferenceModel};

const STAGES: [(&str, &str); 7] = [
    ("camera",    "VisionProfile:camera_ms"),
    ("arrays",    "VisionProfile:arrays_ms"),
    ("letterbox", "VisionProfile:letterbox_ms"),
    ("inference", "VisionProfile:inference_ms"),
    ("tracking",  "VisionProfile:tracking_ms"),
    ("reid",      "VisionProfile:reid_ms"),
    ("total",     "VisionProfile:total_ms"),
];

/// Accumulates per-stage durations and emits averaged tab entries every `interval` frames.
struct VisionProfile {
    totals: [f64; 7],
    frame_count: u32,
    interval: u32,
    value_buf: String,
}

impl VisionProfile {
    fn new(interval: u32) -> Self {
        Self { totals: [0.0; 7], frame_count: 0, interval, value_buf: String::with_capacity(8) }
    }

    /// Add a duration (in seconds) for a named stage.
    fn record(&mut self, stage: &'static str, dt: f64) {
        if let Some(i) = STAGES.iter().position(|(s, _)| *s == stage) {
            self.totals[i] += dt;
        }
    }

    /// Emit tab entries if the interval has been reached, then reset.
    fn emit_if_due(&mut self) {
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
        self.totals = [0.0; 7];
    }
}

fn load_yolo(path: &std::path::Path,
    #[cfg(all(not(feature = "simulate"), target_os = "linux"))] hw: Arc<HardwareContext>,
    #[cfg(feature = "simulate")] _hw: Arc<HardwareContext>,
) -> Option<Box<dyn InferenceModel + Send>> {
    #[cfg(feature = "simulate")]
    { OnnxInferenceModel::new(path)
        .map_err(|e| warn!(error=%e, path=%path.display(), "VisionOperation: failed to load YOLO model — running in stub mode"))
        .ok().map(|m| Box::new(m) as _) }
    #[cfg(all(not(feature = "simulate"), target_os = "linux"))]
    { HailoInferenceModel::new(path, hw, 10_000)
        .map_err(|e| warn!(error=%e, path=%path.display(), "VisionOperation: failed to load YOLO HEF model — running in stub mode"))
        .ok().map(|m| Box::new(m) as _) }
}

fn load_osnet(path: &std::path::Path,
    #[cfg(all(not(feature = "simulate"), target_os = "linux"))] hw: Arc<HardwareContext>,
    #[cfg(feature = "simulate")] _hw: Arc<HardwareContext>,
) -> Option<Box<dyn InferenceModel + Send>> {
    #[cfg(feature = "simulate")]
    { BatchedOnnxInferenceModel::new(path, 8)
        .map_err(|e| warn!(error=%e, path=%path.display(), "VisionOperation: failed to load ReID model — running in stub mode"))
        .ok().map(|m| Box::new(m) as _) }
    #[cfg(all(not(feature = "simulate"), target_os = "linux"))]
    { BatchedHailoInferenceModel::new_uint8(path, hw, 10_000)
        .map_err(|e| warn!(error=%e, path=%path.display(), "VisionOperation: failed to load ReID HEF model — running in stub mode"))
        .ok().map(|m| Box::new(m) as _) }
}

struct RealPipeline {
    inference: Box<dyn InferenceModel + Send>,
    osnet: Box<dyn InferenceModel + Send>,
    letterboxer: LetterBoxer,
    find_class: FindClass,
    tracker: ByteTrack,
    reid_preprocessor: ReIDPreprocessor,
    gallery: IdentityGallery,
    active_tracks: PersonTrackMap,
    vision_processor: VisionProcessor,
    reid_refresh_interval: u32,
    embedding_dim: usize,
}

/// Full vision pipeline operation; falls back to stub mode when models can't load.
pub struct VisionOperation {
    pub context: Arc<Context<VisionSnapshot>>,
    hw: Arc<HardwareContext>,
    /// `None` = stub mode.
    pipeline: Option<Box<RealPipeline>>,
    frame_index: u32,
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
        let Some(inference) = load_yolo(&PathBuf::from(&vcfg.inference.model), Arc::clone(&hw)) else { return Self::stub(context, hw); };
        let Some(osnet) = load_osnet(&PathBuf::from(&vcfg.reid.model), Arc::clone(&hw)) else { return Self::stub(context, hw); };
        let cam = &vcfg.camera;
        let recording = if config.recording() {
            Recording::new(cam.width, cam.height, cam.fps)
                .map_err(|e| warn!(error=%e, "VisionOperation: failed to open recording"))
                .ok()
        } else {
            None
        };
        let pipeline = Box::new(RealPipeline {
            inference, osnet,
            letterboxer: LetterBoxer::new((cam.height, cam.width), (640, 640)),
            find_class: FindClass::new(vcfg.inference.cid as usize, vcfg.inference.min_conf as f32),
            tracker: ByteTrack::new(vcfg.tracker.buffer),
            reid_preprocessor: ReIDPreprocessor::new(),
            gallery: IdentityGallery::new(vcfg.reid.similarity_threshold as f32, vcfg.reid.embedding_alpha as f32, 512),
            active_tracks: PersonTrackMap::new(),
            vision_processor,
            reid_refresh_interval: vcfg.reid.refresh_interval,
            embedding_dim: 512,
        });
        Self { context, hw, pipeline: Some(pipeline), frame_index: 0, name: "VisionOperation".to_string(), profile: VisionProfile::new(vcfg.profile_interval.max(1)), recording }
    }

    fn stub(context: Arc<Context<VisionSnapshot>>, hw: Arc<HardwareContext>) -> Self {
        Self { context, hw, pipeline: None, frame_index: 0, name: "VisionOperation".to_string(), profile: VisionProfile::new(30), recording: None }
    }

    #[must_use]
    pub fn context_handle(&self) -> Arc<Context<VisionSnapshot>> { Arc::clone(&self.context) }

    fn color_to_rgb_image(frame: &ColorFrame) -> RgbImage {
        let data = &frame.data;
        let (h, w) = (data.shape()[0], data.shape()[1]);
        let flat = data.as_standard_layout().into_owned().into_raw_vec_and_offset().0;
        ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw(w as u32, h as u32, flat)
            .unwrap_or_else(|| RgbImage::new(w as u32, h as u32))
    }

    /// Extract a single class slice from a 3-D YOLO output tensor.
    fn parse_yolo_class(raw: &ndarray::Array<f32, IxDyn>, class_id: usize) -> Array2<f32> {
        let shape = raw.shape();
        match shape.len() {
            3 => raw.slice(s![class_id, .., ..])
                    .to_owned()
                    .into_dimensionality::<ndarray::Ix2>()
                    .expect("3D slice → 2D"),
            _ => { warn!("VisionOperation: unexpected YOLO output shape {:?}", shape); Array2::zeros((0, 0)) }
        }
    }

    fn person_ids_for_tracks(p: &mut RealPipeline, frame_index: &mut u32, rgb_image: &RgbImage, tracks: &Array2<f32>) -> Vec<i64> {
        let n = tracks.nrows();
        let track_ids: Vec<i64> = (0..n).map(|i| tracks[[i, 4]] as i64).collect();
        let mut person_ids: Vec<Option<i64>> = track_ids.iter().map(|&tid| p.active_tracks.person_for(tid)).collect();
        if person_ids.iter().any(Option::is_none) { *frame_index = 0; }
        if *frame_index != 0 { return person_ids.iter().map(|pid| pid.unwrap_or(0)).collect(); }

        let boxes = Array2::from_shape_fn((n, 4), |(i, j)| match j {
            0 => tracks[[i, 0]], 1 => tracks[[i, 1]], 2 => tracks[[i, 2]], 3 => tracks[[i, 3]], _ => unreachable!(),
        });
        let crops_dyn = p.reid_preprocessor.preprocess(rgb_image, &boxes).into_dyn();
        let raw_emb = match p.osnet.infer(&crops_dyn) {
            Ok(e) => e,
            Err(err) => { warn!(error=%err, "VisionOperation: OSNet inference failed; using zero embeddings"); ndarray::Array::zeros(IxDyn(&[n, p.embedding_dim])) }
        };
        let embed_dim = raw_emb.len() / n.max(1);
        let emb2d = raw_emb.into_shape_with_order((n, embed_dim)).unwrap_or_else(|_| Array2::zeros((n, p.embedding_dim)));
        let mut norm = Array2::<f32>::zeros(emb2d.raw_dim());
        for i in 0..n { norm.row_mut(i).assign(&l2_normalize(&emb2d.row(i).to_owned())); }
        let ecol: Array2<f32> = norm.t().to_owned();
        let dim = p.embedding_dim.max(embed_dim);

        let new_idx: Vec<usize> = (0..n).filter(|&i| person_ids[i].is_none()).collect();
        if !new_idx.is_empty() {
            let cols = Array2::from_shape_fn((dim, new_idx.len()), |(r, c)| if r < embed_dim { ecol[[r, new_idx[c]]] } else { 0.0 });
            let found = p.gallery.find(&cols);
            for (idx, &ni) in new_idx.iter().enumerate() { person_ids[ni] = Some(found[idx] as i64); }
        }
        let known_idx: Vec<usize> = (0..n).filter(|&i| person_ids[i].is_some()).collect();
        if !known_idx.is_empty() {
            let pids: Vec<usize> = known_idx.iter().map(|&i| person_ids[i].unwrap() as usize).collect();
            let cols = Array2::from_shape_fn((dim, known_idx.len()), |(r, c)| if r < embed_dim { ecol[[r, known_idx[c]]] } else { 0.0 });
            p.gallery.update(&pids, &cols);
        }
        for (i, &tid) in track_ids.iter().enumerate() {
            if let Some(pid) = person_ids[i] { p.active_tracks.assign(pid, tid); }
        }
        person_ids.iter().map(|pid| pid.unwrap_or(0)).collect()
    }

    fn empty_snapshot(depth_frame: DepthFrame) -> VisionSnapshot {
        VisionSnapshot { depth_frame, tracks: HashMap::new() }
    }

    fn run_real(&mut self, p: &mut RealPipeline) {
        let t0 = Instant::now();
        let (color_frame, depth_frame): (ColorFrame, DepthFrame) = self.hw.camera().read();
        let t_camera = Instant::now();

        let rgb_image = Self::color_to_rgb_image(&color_frame);
        let t_arrays = Instant::now();
        self.profile.record("camera",    t_camera.duration_since(t0).as_secs_f64());
        self.profile.record("arrays",    t_arrays.duration_since(t_camera).as_secs_f64());

        let letterboxed = p.letterboxer.process(&rgb_image);
        let t_letterbox = Instant::now();
        self.profile.record("letterbox", t_letterbox.duration_since(t_arrays).as_secs_f64());
        let (lh, lw) = letterboxed.dimensions();
        let img_arr = ndarray::Array::from_shape_vec(IxDyn(&[lh as usize, lw as usize, 3]), letterboxed.into_raw())
            .unwrap_or_else(|_| ndarray::Array::zeros(IxDyn(&[lh as usize, lw as usize, 3])));

        let raw_detections = match p.inference.infer(&img_arr) {
            Ok(d) => d,
            Err(err) => {
                warn!(error=%err, "VisionOperation: YOLO inference failed; skipping frame");
                self.profile.record("inference", 0.0); self.profile.record("tracking", 0.0); self.profile.record("reid", 0.0);
                self.profile.record("total", t_letterbox.duration_since(t0).as_secs_f64());
                self.profile.emit_if_due(); self.context.write(Self::empty_snapshot(depth_frame)); return;
            }
        };
        let t_inference = Instant::now();
        self.profile.record("inference", t_inference.duration_since(t_letterbox).as_secs_f64());
        let class_dets = Self::parse_yolo_class(&raw_detections, p.find_class.class_id);
        if class_dets.ncols() == 0 {
            self.profile.record("tracking", 0.0); self.profile.record("reid", 0.0);
            self.profile.record("total", t_inference.duration_since(t0).as_secs_f64());
            self.profile.emit_if_due(); self.context.write(Self::empty_snapshot(depth_frame)); return;
        }

        let mut filtered: Array2<f32> = p.find_class.process_class(&class_dets);
        p.letterboxer.reverse(&mut filtered);
        let n_det = filtered.nrows();
        if n_det == 0 {
            let tracks = p.tracker.update(&Array2::<f32>::zeros((0, 6)));
            self.context.write(run_vision_processor(&p.vision_processor, &depth_frame, &tracks));
            self.profile.record("tracking", 0.0); self.profile.record("reid", 0.0);
            self.profile.record("total", t_inference.duration_since(t0).as_secs_f64());
            self.profile.emit_if_due(); return;
        }

        let class_id = p.find_class.class_id as f32;
        let mut det6 = Array2::<f32>::zeros((n_det, 6));
        for i in 0..n_det {
            det6[[i, 0]] = filtered[[i, 1]]; det6[[i, 1]] = filtered[[i, 0]];
            det6[[i, 2]] = filtered[[i, 3]]; det6[[i, 3]] = filtered[[i, 2]];
            det6[[i, 4]] = filtered[[i, 4]]; det6[[i, 5]] = class_id;
        }
        let tracks = p.tracker.update(&det6);
        let t_tracking = Instant::now();
        let reid_tracks = if tracks.nrows() > 0 {
            let pids = Self::person_ids_for_tracks(p, &mut self.frame_index, &rgb_image, &tracks);
            let mut rt = tracks;
            for (i, pid) in pids.iter().enumerate() { rt[[i, 4]] = *pid as f32; }
            rt
        } else { tracks };
        let t_reid = Instant::now();

        self.frame_index = (self.frame_index + 1) % p.reid_refresh_interval;
        self.context.write(run_vision_processor(&p.vision_processor, &depth_frame, &reid_tracks));
        if let Some(rec) = &mut self.recording { rec.write(&rgb_image); }
        debug!(n_tracks = reid_tracks.nrows(), "VisionOperation: frame processed");

        self.profile.record("tracking",  t_tracking.duration_since(t_inference).as_secs_f64());
        self.profile.record("reid",      t_reid.duration_since(t_tracking).as_secs_f64());
        self.profile.record("total",     t_reid.duration_since(t0).as_secs_f64());
        self.profile.emit_if_due();
    }
}

/// Reorder ByteTrack output `[x1,y1,x2,y2,id,...]` → `[y1,x1,y2,x2,id]` and run VisionProcessor.
fn run_vision_processor(vp: &VisionProcessor, depth_frame: &DepthFrame, tracks: &Array2<f32>) -> VisionSnapshot {
    let n = tracks.nrows();
    if n == 0 { return vp.process((depth_frame, &Array2::<f32>::zeros((0, 5)))); }
    let reordered = Array2::from_shape_fn((n, 5), |(i, j)| match j {
        0 => tracks[[i, 1]], 1 => tracks[[i, 0]], 2 => tracks[[i, 3]], 3 => tracks[[i, 2]], 4 => tracks[[i, 4]], _ => unreachable!(),
    });
    vp.process((depth_frame, &reordered))
}

impl Default for VisionOperation {
    fn default() -> Self { Self::stub(Arc::new(Context::new()), Arc::new(HardwareContext::new())) }
}

impl Operation for VisionOperation {
    fn run_loop(&mut self) -> bool {
        match self.pipeline.take() {
            None => {
                let stub_frame = DepthFrame::new(ndarray::Array2::<u16>::zeros((1, 1)));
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
        prof.record("inference", 0.05);
        prof.emit_if_due(); // frame 1
        assert_eq!(prof.frame_count, 1);
        prof.record("camera", 0.02);
        prof.record("inference", 0.03);
        prof.emit_if_due(); // frame 2
        assert_eq!(prof.frame_count, 2);
        prof.record("camera", 0.03);
        prof.record("inference", 0.07);
        prof.emit_if_due(); // frame 3 — should emit and reset
        assert_eq!(prof.frame_count, 0);
        assert!(prof.totals.iter().all(|&t| t == 0.0));
    }
}
