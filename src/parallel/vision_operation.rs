//! # Cast safety
//! Casts in this module are safe by domain invariants:
//! - Camera frame dimensions come from hardware config (≤ 4K), so usize→u32 is lossless.
//! - Track IDs and person IDs are small positive integers; f32↔i64↔usize casts are safe.
//! - Config fields (`cid`, `min_conf`, percentages) are small f64 values cast to f32/usize.
//! - Construction-site test values are bounded constants.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
)]

/// Real `VisionOperation` — camera → letterbox → YOLO inference → `ByteTrack` → `ReID` → depth.
///
/// Mirrors `robot/parallel/vision_operation.py`.
///
/// # Inference backend selection
///
/// In `simulate` mode (default) ONNX Runtime is used and model paths must point to `.onnx` files.
/// In real hardware mode (`--no-default-features` on Linux) the Hailo 8 NPU is used and model
/// paths must point to `.hef` files.
///
/// # Not-found strategy
///
/// If either inference model fails to load (file missing, malformed, etc.)
/// `VisionOperation::new` logs a warning and returns a **stub** that publishes
/// empty tracks every iteration.  This keeps the binary always runnable even
/// without real model weights.
///
/// # YOLO output convention
///
/// The model is expected to produce a tensor of shape
/// `(num_classes, max_det, 5)` where columns are `[y1, x1, y2, x2, conf]`
/// (normalised to `[0,1]`).  `VisionOperation` reshapes the raw `IxDyn` tensor into
/// `Vec<Array2<f32>>` for `FindClass`.
///
/// # TODO
///
/// Profiling (per-stage timing averaged every N frames) is not yet ported.
/// Add a `profile_interval` field and timing logic in a follow-up batch.
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use image::{ImageBuffer, Rgb, RgbImage};
use ndarray::{Array2, IxDyn, s};
use tracing::{warn, debug};

use crate::config::Config;
use crate::hardware::HardwareContext;
use crate::parallel::context::Context;
use crate::parallel::operation::Operation;
use crate::processing::{DataProcessor, HumanGuideWorldPoints, VisionProcessor};
use crate::guiding::HistogramGuiderParams;
use crate::hardware::camera::{ColorFrame, DepthFrame};
use crate::vision::{ByteTrack, IdentityGallery, PersonTrackMap};
use crate::vision::inference::{InferenceModel};
use crate::vision::processing::{FindClass, LetterBoxer, ReIDPreprocessor};
use crate::utils::similarity::l2_normalize;

// ---------------------------------------------------------------------------
// Inference loader helpers — backend selected at compile time
// ---------------------------------------------------------------------------

#[cfg(feature = "simulate")]
use crate::vision::inference::{BatchedOnnxInferenceModel, OnnxInferenceModel};

#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
use crate::vision::inference::{BatchedHailoInferenceModel, HailoInferenceModel};

/// Load the YOLO detector model from `path`.
///
/// Returns `None` if the file is missing or the model fails to initialise
/// (stub mode — no crash).
fn load_yolo(
    path: &Path,
    #[cfg(all(not(feature = "simulate"), target_os = "linux"))] hw: Arc<HardwareContext>,
    #[cfg(feature = "simulate")] _hw: Arc<HardwareContext>,
) -> Option<Box<dyn InferenceModel + Send>> {
    #[cfg(feature = "simulate")]
    {
        OnnxInferenceModel::new(path)
            .map_err(|e| {
                warn!(error = %e, path = %path.display(), "VisionOperation: failed to load YOLO model — running in stub mode");
            })
            .ok()
            .map(|m| Box::new(m) as Box<dyn InferenceModel + Send>)
    }
    #[cfg(all(not(feature = "simulate"), target_os = "linux"))]
    {
        HailoInferenceModel::new(path, hw, 10_000)
            .map_err(|e| {
                warn!(error = %e, path = %path.display(), "VisionOperation: failed to load YOLO HEF model — running in stub mode");
            })
            .ok()
            .map(|m| Box::new(m) as Box<dyn InferenceModel + Send>)
    }
}

/// Load the ReID (OSNet) model from `path`.
///
/// Returns `None` if the file is missing or the model fails to initialise.
fn load_osnet(
    path: &Path,
    #[cfg(all(not(feature = "simulate"), target_os = "linux"))] hw: Arc<HardwareContext>,
    #[cfg(feature = "simulate")] _hw: Arc<HardwareContext>,
) -> Option<Box<dyn InferenceModel + Send>> {
    #[cfg(feature = "simulate")]
    {
        BatchedOnnxInferenceModel::new(path, 8)
            .map_err(|e| {
                warn!(error = %e, path = %path.display(), "VisionOperation: failed to load ReID model — running in stub mode");
            })
            .ok()
            .map(|m| Box::new(m) as Box<dyn InferenceModel + Send>)
    }
    #[cfg(all(not(feature = "simulate"), target_os = "linux"))]
    {
        BatchedHailoInferenceModel::new(path, hw, 10_000)
            .map_err(|e| {
                warn!(error = %e, path = %path.display(), "VisionOperation: failed to load ReID HEF model — running in stub mode");
            })
            .ok()
            .map(|m| Box::new(m) as Box<dyn InferenceModel + Send>)
    }
}

// ---------------------------------------------------------------------------
// Inner pipeline (real) vs. stub
// ---------------------------------------------------------------------------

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
    /// Embedding dimensionality expected from `OSNet`.  512 is the `OSNet` default.
    embedding_dim: usize,
}

// ---------------------------------------------------------------------------
// Public struct
// ---------------------------------------------------------------------------

/// Full vision pipeline operation.
///
/// When the inference models can't be loaded, falls back to publishing empty
/// tracks (stub mode) and logs a warning.
pub struct VisionOperation {
    pub context: Arc<Context<HashMap<i32, HumanGuideWorldPoints>>>,
    hw: Arc<HardwareContext>,
    /// `None` = stub mode (model not available).
    pipeline: Option<Box<RealPipeline>>,
    frame_index: u32,
    name: String,
}

impl VisionOperation {
    // -----------------------------------------------------------------------
    // Construction
    // -----------------------------------------------------------------------

    /// Build a real (or stub-fallback) `VisionOperation`.
    ///
    /// If `config` has no `vision` block or inference models fail to load,
    /// this function succeeds but the returned operation runs in stub mode.
    pub fn new(config: &Config, hw: Arc<HardwareContext>) -> Self {
        let context = Arc::new(Context::new());

        let Some(vision_cfg) = config.vision() else {
            warn!("VisionOperation: no 'vision' config block — running in stub mode");
            return Self::stub(context, hw);
        };

        // Setup camera.
        {
            let mut cam = hw.camera();
            cam.setup(
                &vision_cfg.camera.device,
                vision_cfg.camera.width,
                vision_cfg.camera.height,
                vision_cfg.camera.fps,
            );
        }

        // Read depth intrinsics (after setup).
        let depth_intrinsics = hw.camera().depth_intrinsics();

        // Build VisionProcessor.
        // TODO(task#16/vfh-port): HistogramGuider is being replaced by VfhGuider;
        // until VfhGuider is ported, we supply HistogramGuiderParams from the
        // guider_config trim fields and a fixed bin count / epsilon.
        let processor_params = HistogramGuiderParams {
            depth_bins: 64,
            top_trim_percent: vision_cfg.processor.guider_config.top_trim_percent as f32,
            bottom_trim_percent: vision_cfg.processor.guider_config.bottom_trim_percent as f32,
            empty_bin_epsilon: 1e-6_f32,
        };
        let vision_processor = VisionProcessor::new(processor_params, depth_intrinsics);

        // Load inference models — fall back to stub on error.
        let yolo_path = PathBuf::from(&vision_cfg.inference.model);
        let Some(inference) = load_yolo(&yolo_path, Arc::clone(&hw)) else {
            return Self::stub(context, hw);
        };

        let reid_path = PathBuf::from(&vision_cfg.reid.model);
        let Some(osnet) = load_osnet(&reid_path, Arc::clone(&hw)) else {
            return Self::stub(context, hw);
        };

        let camera_cfg = &vision_cfg.camera;
        let input_size = (camera_cfg.height, camera_cfg.width);
        let target_size = (640, 640);
        let letterboxer = LetterBoxer::new(input_size, target_size);

        let find_class = FindClass::new(
            vision_cfg.inference.cid as usize,
            vision_cfg.inference.min_conf as f32,
        );

        let tracker = ByteTrack::new(vision_cfg.tracker.buffer);
        let reid_preprocessor = ReIDPreprocessor::new();
        let gallery = IdentityGallery::new(
            vision_cfg.reid.similarity_threshold as f32,
            vision_cfg.reid.embedding_alpha as f32,
            512, // OSNet default embedding dimension
        );
        let active_tracks = PersonTrackMap::new();

        let pipeline = Box::new(RealPipeline {
            inference,
            osnet,
            letterboxer,
            find_class,
            tracker,
            reid_preprocessor,
            gallery,
            active_tracks,
            vision_processor,
            reid_refresh_interval: vision_cfg.reid.refresh_interval,
            embedding_dim: 512,
        });

        Self {
            context,
            hw,
            pipeline: Some(pipeline),
            frame_index: 0,
            name: "VisionOperation".to_string(),
        }
    }

    /// Construct a stub (no-pipeline) instance.
    ///
    /// Used as the common return path when either the config block is missing
    /// or a model fails to load.
    fn stub(
        context: Arc<Context<HashMap<i32, HumanGuideWorldPoints>>>,
        hw: Arc<HardwareContext>,
    ) -> Self {
        Self {
            context,
            hw,
            pipeline: None,
            frame_index: 0,
            name: "VisionOperation".to_string(),
        }
    }

    /// Return a shared handle to the context (used by the robot control loop).
    #[must_use]
    pub fn context_handle(&self) -> Arc<Context<HashMap<i32, HumanGuideWorldPoints>>> {
        Arc::clone(&self.context)
    }

    // -----------------------------------------------------------------------
    // Internal pipeline helpers
    // -----------------------------------------------------------------------

    /// Convert `ColorFrame` (Array3<u8>) to an `image::RgbImage`.
    fn color_to_rgb_image(frame: &ColorFrame) -> RgbImage {
        let data = &frame.data;
        let (h, w, _) = (data.shape()[0], data.shape()[1], data.shape()[2]);
        let flat: Vec<u8> = data
            .as_standard_layout()
            .into_owned()
            .into_raw_vec_and_offset()
            .0;
        ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw(w as u32, h as u32, flat)
            .unwrap_or_else(|| RgbImage::new(w as u32, h as u32))
    }

    /// Interpret raw YOLO output as `Vec<Array2<f32>>` (one per class).
    ///
    /// Expected shape: `(num_classes, max_det, 5)` — columns `[y1, x1, y2, x2, conf]`.
    /// Falls back to an empty slice on unexpected shapes.
    fn parse_yolo_output(raw: &ndarray::Array<f32, IxDyn>) -> Vec<Array2<f32>> {
        let shape = raw.shape();
        match shape.len() {
            3 => {
                // (num_classes, max_det, 5)
                let num_classes = shape[0];
                let max_det = shape[1];
                let ncols = shape[2];
                (0..num_classes)
                    .map(|c| {
                        let slice = raw.slice(s![c, .., ..]);
                        let rows: Vec<f32> = slice.iter().copied().collect();
                        Array2::from_shape_vec((max_det, ncols), rows)
                            .unwrap_or_else(|_| Array2::zeros((0, ncols)))
                    })
                    .collect()
            }
            2 => {
                // (max_det, 5+num_classes) — compact YOLO11 format; not supported yet.
                // TODO: add post-processing for compact YOLO11 format.
                warn!("VisionOperation: 2-D YOLO output shape {:?} not yet supported", shape);
                vec![]
            }
            _ => {
                warn!("VisionOperation: unexpected YOLO output shape {:?}", shape);
                vec![]
            }
        }
    }

    /// Port of Python `_person_ids_for_tracks`.
    ///
    /// For each track, look up its stable person ID.  If any track is new
    /// (no person ID assigned yet), reset `frame_index` to 0 to force a
    /// `ReID` run this frame.  On `frame_index` != 0, return cached IDs.
    /// On `frame_index` == 0, run `OSNet` → embeddings → L2-normalize → assign via gallery.
    fn person_ids_for_tracks(
        p: &mut RealPipeline,
        frame_index: &mut u32,
        rgb_image: &RgbImage,
        tracks: &Array2<f32>,
    ) -> Vec<i64> {
        let n = tracks.nrows();
        let track_ids: Vec<i64> = (0..n).map(|i| tracks[[i, 4]] as i64).collect();

        // Collect known person IDs (None if not yet assigned).
        let mut person_ids: Vec<Option<i64>> =
            track_ids.iter().map(|&tid| p.active_tracks.person_for(tid)).collect();

        // If any track is new, force a ReID run.
        if person_ids.iter().any(Option::is_none) {
            *frame_index = 0;
        }

        // Use cached IDs if not on a ReID frame.
        if *frame_index != 0 {
            return person_ids
                .iter()
                .map(|pid| pid.unwrap_or(0))
                .collect();
        }

        // Build bounding box array (N, 4) = [x1, y1, x2, y2] for ReIDPreprocessor.
        let boxes: Array2<f32> = Array2::from_shape_fn((n, 4), |(i, j)| match j {
            0 => tracks[[i, 0]], // x1
            1 => tracks[[i, 1]], // y1
            2 => tracks[[i, 2]], // x2
            3 => tracks[[i, 3]], // y2
            _ => unreachable!(),
        });

        // Crop + resize → OSNet forward pass.
        let crops = p.reid_preprocessor.preprocess(rgb_image, &boxes);

        // crops: (N, H, W, 3) u8 → flatten to IxDyn for InferenceModel.
        let crops_dyn = crops.into_dyn();

        let raw_embeddings = match p.osnet.infer(&crops_dyn) {
            Ok(e) => e,
            Err(err) => {
                warn!(error = %err, "VisionOperation: OSNet inference failed; using zero embeddings");
                let dim = p.embedding_dim;
                ndarray::Array::zeros(IxDyn(&[n, dim]))
            }
        };

        // Reshape to (N, embedding_dim) and L2-normalize each row.
        let embed_dim = raw_embeddings.len() / n.max(1);
        let embeddings_2d = raw_embeddings
            .into_shape_with_order((n, embed_dim))
            .unwrap_or_else(|_| Array2::zeros((n, p.embedding_dim)));

        // L2-normalize each row, then transpose to (dim, N) for gallery.
        let mut normalized = Array2::<f32>::zeros(embeddings_2d.raw_dim());
        for i in 0..n {
            let row = embeddings_2d.row(i).to_owned();
            let normed = l2_normalize(&row);
            normalized.row_mut(i).assign(&normed);
        }
        let embeddings_col: Array2<f32> = normalized.t().to_owned(); // (dim, N)

        // Separate new and known detections.
        let new_indices: Vec<usize> = (0..n).filter(|&i| person_ids[i].is_none()).collect();
        let known_indices: Vec<usize> = (0..n).filter(|&i| person_ids[i].is_some()).collect();

        if !new_indices.is_empty() {
            // Build (dim, N_new) column matrix for gallery.find.
            let new_cols: Array2<f32> = Array2::from_shape_fn(
                (p.embedding_dim.max(embed_dim), new_indices.len()),
                |(r, c)| {
                    let row = new_indices[c];
                    if r < embed_dim { embeddings_col[[r, row]] } else { 0.0 }
                },
            );
            let found = p.gallery.find(&new_cols);
            for (idx, &ni) in new_indices.iter().enumerate() {
                person_ids[ni] = Some(found[idx] as i64);
            }
        }

        if !known_indices.is_empty() {
            let known_person_ids: Vec<usize> = known_indices
                .iter()
                .map(|&i| person_ids[i].unwrap() as usize)
                .collect();
            let known_cols: Array2<f32> = Array2::from_shape_fn(
                (p.embedding_dim.max(embed_dim), known_indices.len()),
                |(r, c)| {
                    let row = known_indices[c];
                    if r < embed_dim { embeddings_col[[r, row]] } else { 0.0 }
                },
            );
            p.gallery.update(&known_person_ids, &known_cols);
        }

        // Assign in active_tracks.
        for (i, &tid) in track_ids.iter().enumerate() {
            if let Some(pid) = person_ids[i] {
                p.active_tracks.assign(pid, tid);
            }
        }

        person_ids.iter().map(|pid| pid.unwrap_or(0)).collect()
    }

    /// Run one iteration of the real vision pipeline.
    fn run_real(&mut self, p: &mut RealPipeline) {
        use crate::processing::DataProcessor;
        // 1. Read frames from camera.
        let (color_frame, depth_frame): (ColorFrame, DepthFrame) = {
            let mut cam = self.hw.camera();
            cam.read()
        };

        // 2. Convert ColorFrame to RgbImage for LetterBoxer / ReIDPreprocessor.
        let rgb_image = Self::color_to_rgb_image(&color_frame);

        // 3. Letterbox.
        let letterboxed = p.letterboxer.process(&rgb_image);

        // 4. YOLO inference.
        // The image is (H, W, 3) u8; wrap in IxDyn.
        let (lh, lw) = letterboxed.dimensions();
        let lh = lh as usize;
        let lw = lw as usize;
        let img_flat: Vec<u8> = letterboxed.into_raw();
        let img_arr = ndarray::Array::from_shape_vec(IxDyn(&[lh, lw, 3]), img_flat)
            .unwrap_or_else(|_| ndarray::Array::zeros(IxDyn(&[lh, lw, 3])));

        let raw_detections = match p.inference.infer(&img_arr) {
            Ok(d) => d,
            Err(err) => {
                warn!(error = %err, "VisionOperation: YOLO inference failed; skipping frame");
                self.context.write(HashMap::new());
                return;
            }
        };

        // 5. Parse YOLO output → Vec<Array2<f32>>.
        let det_per_class = Self::parse_yolo_output(&raw_detections);
        if det_per_class.is_empty() {
            self.context.write(HashMap::new());
            return;
        }

        // 6. Filter by class / confidence (FindClass uses DataProcessor trait).
        let mut filtered: Array2<f32> = p.find_class.process(det_per_class.as_slice());

        // 7. Reverse letterbox transform (modifies filtered in place).
        p.letterboxer.reverse(&mut filtered);

        // 8. Append class_id column → (N, 6) = [x1, y1, x2, y2, score, class_id].
        let n_det = filtered.nrows();
        if n_det == 0 {
            // No detections — update tracker with empty input and write result.
            let empty = Array2::<f32>::zeros((0, 6));
            let tracks = p.tracker.update(&empty);
            let result = run_vision_processor(&mut p.vision_processor, &depth_frame, &tracks);
            self.context.write(result);
            return;
        }

        let class_id = p.find_class.class_id as f32;
        let mut det6 = Array2::<f32>::zeros((n_det, 6));
        for i in 0..n_det {
            // filtered columns: [y1, x1, y2, x2, score, ...]
            // ByteTrack expects: [x1, y1, x2, y2, score, class_id]
            det6[[i, 0]] = filtered[[i, 1]]; // x1
            det6[[i, 1]] = filtered[[i, 0]]; // y1
            det6[[i, 2]] = filtered[[i, 3]]; // x2
            det6[[i, 3]] = filtered[[i, 2]]; // y2
            det6[[i, 4]] = filtered[[i, 4]]; // score
            det6[[i, 5]] = class_id;
        }

        // 9. ByteTrack update → (M, 7) = [x1, y1, x2, y2, track_id, score, class_id].
        let tracks = p.tracker.update(&det6);

        // 10. Compute ReID person_ids for each track.
        let reid_tracks = if tracks.nrows() > 0 {
            let person_ids = Self::person_ids_for_tracks(
                p,
                &mut self.frame_index,
                &rgb_image,
                &tracks,
            );

            // Replace track_id column (col 4) with person_id.
            let mut rt = tracks.clone();
            for (i, pid) in person_ids.iter().enumerate() {
                rt[[i, 4]] = *pid as f32;
            }
            rt
        } else {
            tracks
        };

        // 11. Advance frame index.
        self.frame_index = (self.frame_index + 1) % p.reid_refresh_interval;

        // 12. Run VisionProcessor and write result to context.
        let result = run_vision_processor(&mut p.vision_processor, &depth_frame, &reid_tracks);
        self.context.write(result);

        debug!(n_tracks = reid_tracks.nrows(), "VisionOperation: frame processed");
    }
}

/// Convert `DepthFrame` to `NumpyFrame` and run `VisionProcessor`.
///
/// `VisionProcessor` expects:
///   - `depth_frame: &NumpyFrame`  (f32 `Array2`)
///   - `tracks: &Array2<f32>` with columns [`y1`, `x1`, `y2`, `x2`, `person_id`, ...]
///
/// `ByteTrack` output is [`x1`, `y1`, `x2`, `y2`, `track_id`, `score`, `class_id`].
/// We need to reorder to [`y1`, `x1`, `y2`, `x2`, `person_id`] for `VisionProcessor`.
fn run_vision_processor(
    vp: &mut VisionProcessor,
    depth_frame: &DepthFrame,
    tracks: &Array2<f32>,
) -> HashMap<i32, HumanGuideWorldPoints> {
    let numpy_depth = depth_frame.to_numpy_frame();

    // Reorder tracks columns: [x1,y1,x2,y2,person_id,...] → [y1,x1,y2,x2,person_id]
    let n = tracks.nrows();
    if n == 0 {
        let empty_tracks = Array2::<f32>::zeros((0, 5));
        return vp.process((&numpy_depth, &empty_tracks));
    }

    let mut reordered = Array2::<f32>::zeros((n, 5));
    for i in 0..n {
        reordered[[i, 0]] = tracks[[i, 1]]; // y1
        reordered[[i, 1]] = tracks[[i, 0]]; // x1
        reordered[[i, 2]] = tracks[[i, 3]]; // y2
        reordered[[i, 3]] = tracks[[i, 2]]; // x2
        reordered[[i, 4]] = tracks[[i, 4]]; // person_id
    }

    vp.process((&numpy_depth, &reordered))
}

// ---------------------------------------------------------------------------
// Operation impl
// ---------------------------------------------------------------------------

impl Default for VisionOperation {
    /// Construct a `VisionOperation` with no config — runs in stub mode.
    fn default() -> Self {
        Self {
            context: Arc::new(Context::new()),
            hw: Arc::new(HardwareContext::new()),
            pipeline: None,
            frame_index: 0,
            name: "VisionOperation".to_string(),
        }
    }
}

impl Operation for VisionOperation {
    fn run_loop(&mut self) -> bool {
        match self.pipeline.take() {
            None => {
                // Stub mode: publish empty tracks.
                self.context.write(HashMap::new());
                true
            }
            Some(mut p) => {
                self.run_real(&mut p);
                self.pipeline = Some(p);
                true
            }
        }
    }

    fn name(&self) -> &str {
        &self.name
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Smoke test: `VisionOperation` in stub mode publishes an empty `HashMap`.
    #[test]
    fn test_vision_operation_stub_publishes_empty_tracks() {
        let hw = Arc::new(HardwareContext::new());

        // Construct VisionOperation without a Config (stub mode via Default).
        let mut vision_op = VisionOperation::default();

        // Spin one iteration.
        let cont = vision_op.run_loop();
        assert!(cont, "run_loop should return true");

        // The context should contain an empty HashMap.
        let result = vision_op.context.read();
        assert!(result.is_ok(), "context should have been written");
        assert!(result.unwrap().is_empty(), "stub should publish empty tracks");

        // hw kept alive until here.
        drop(hw);
    }

    #[test]
    fn test_vision_operation_no_vision_config_is_stub() {
        // Build a minimal config with no vision block.
        // VisionOperation::new should succeed and return stub mode.
        use crate::config::{
            BusSchema, ControllerEntrySchema, LoggingSchema, LoggingLevel, MotorSchema,
            RobotConfigSchema,
        };

        let schema = RobotConfigSchema {
            motors: vec![MotorSchema {
                name: "m".into(),
                rpwm: 1,
                lpwm: 2,
                r_en: 3,
                l_en: 4,
                reversed: None,
            }],
            busses: BusSchema {
                dc_pwm_frequency: 1000,
                dc_pwm_source: "pca".into(),
                servo_pwm_frequency: None,
                servo_pwm_source: None,
            },
            logging: LoggingSchema {
                path: None,
                default_level: LoggingLevel::Info,
                mode: "default".into(),
                module_levels: HashMap::new(),
            },
            controller: vec![ControllerEntrySchema {
                name: "throttle".into(),
                code: "ABS_X".into(),
                min: None,
                max: None,
                default: None,
                inverted: false,
            }],
            sleep_time: 0.01,
            recording: false,
            sensors: HashMap::new(),
            vision: None,
            autonomous_planner: None,
            autonomous_parameters: None,
            motion_controller: None,
        };

        let config = Config::from_schema(schema);
        let hw = Arc::new(HardwareContext::new());
        let mut vision_op = VisionOperation::new(&config, hw);

        assert!(vision_op.pipeline.is_none(), "should be in stub mode without vision config");

        let cont = vision_op.run_loop();
        assert!(cont);
        assert!(vision_op.context.read().unwrap().is_empty());
    }
}
