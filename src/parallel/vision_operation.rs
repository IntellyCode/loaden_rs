//! Vision pipeline operation: camera → YOLO → ByteTrack → ReID → depth.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
)]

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
use crate::hardware::camera::{ColorFrame, DepthFrame};
use crate::vision::{ByteTrack, IdentityGallery, PersonTrackMap};
use crate::vision::inference::InferenceModel;
use crate::vision::processing::{FindClass, LetterBoxer, ReIDPreprocessor};
use crate::utils::similarity::l2_normalize;

#[cfg(feature = "simulate")]
use crate::vision::inference::{BatchedOnnxInferenceModel, OnnxInferenceModel};

#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
use crate::vision::inference::{BatchedHailoInferenceModel, HailoInferenceModel};

/// Load the YOLO detector model; returns `None` on error (stub mode).
fn load_yolo(
    path: &Path,
    #[cfg(all(not(feature = "simulate"), target_os = "linux"))] hw: Arc<HardwareContext>,
    #[cfg(feature = "simulate")] _hw: Arc<HardwareContext>,
) -> Option<Box<dyn InferenceModel + Send>> {
    #[cfg(feature = "simulate")]
    {
        OnnxInferenceModel::new(path)
            .map_err(|e| warn!(error = %e, path = %path.display(), "VisionOperation: failed to load YOLO model — running in stub mode"))
            .ok()
            .map(|m| Box::new(m) as Box<dyn InferenceModel + Send>)
    }
    #[cfg(all(not(feature = "simulate"), target_os = "linux"))]
    {
        HailoInferenceModel::new(path, hw, 10_000)
            .map_err(|e| warn!(error = %e, path = %path.display(), "VisionOperation: failed to load YOLO HEF model — running in stub mode"))
            .ok()
            .map(|m| Box::new(m) as Box<dyn InferenceModel + Send>)
    }
}

/// Load the ReID (OSNet) model; returns `None` on error (stub mode).
fn load_osnet(
    path: &Path,
    #[cfg(all(not(feature = "simulate"), target_os = "linux"))] hw: Arc<HardwareContext>,
    #[cfg(feature = "simulate")] _hw: Arc<HardwareContext>,
) -> Option<Box<dyn InferenceModel + Send>> {
    #[cfg(feature = "simulate")]
    {
        BatchedOnnxInferenceModel::new(path, 8)
            .map_err(|e| warn!(error = %e, path = %path.display(), "VisionOperation: failed to load ReID model — running in stub mode"))
            .ok()
            .map(|m| Box::new(m) as Box<dyn InferenceModel + Send>)
    }
    #[cfg(all(not(feature = "simulate"), target_os = "linux"))]
    {
        BatchedHailoInferenceModel::new(path, hw, 10_000)
            .map_err(|e| warn!(error = %e, path = %path.display(), "VisionOperation: failed to load ReID HEF model — running in stub mode"))
            .ok()
            .map(|m| Box::new(m) as Box<dyn InferenceModel + Send>)
    }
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
    /// Embedding dimensionality expected from OSNet (default 512).
    embedding_dim: usize,
}

/// Full vision pipeline operation; falls back to stub mode when models can't load.
pub struct VisionOperation {
    pub context: Arc<Context<HashMap<i32, HumanGuideWorldPoints>>>,
    hw: Arc<HardwareContext>,
    /// `None` = stub mode.
    pipeline: Option<Box<RealPipeline>>,
    frame_index: u32,
    name: String,
}

impl VisionOperation {
    /// Build a real (or stub-fallback) `VisionOperation`.
    pub fn new(config: &Config, hw: Arc<HardwareContext>) -> Self {
        let context = Arc::new(Context::new());

        let Some(vision_cfg) = config.vision() else {
            warn!("VisionOperation: no 'vision' config block — running in stub mode");
            return Self::stub(context, hw);
        };

        {
            let mut cam = hw.camera();
            cam.setup(
                &vision_cfg.camera.device,
                vision_cfg.camera.width,
                vision_cfg.camera.height,
                vision_cfg.camera.fps,
            );
        }

        let depth_intrinsics = hw.camera().depth_intrinsics();
        let vision_processor = VisionProcessor::new(
            &vision_cfg.processor,
            depth_intrinsics,
            vision_cfg.camera.height as usize,
            vision_cfg.camera.width as usize,
        );

        let yolo_path = PathBuf::from(&vision_cfg.inference.model);
        let Some(inference) = load_yolo(&yolo_path, Arc::clone(&hw)) else {
            return Self::stub(context, hw);
        };

        let reid_path = PathBuf::from(&vision_cfg.reid.model);
        let Some(osnet) = load_osnet(&reid_path, Arc::clone(&hw)) else {
            return Self::stub(context, hw);
        };

        let camera_cfg = &vision_cfg.camera;
        let letterboxer = LetterBoxer::new((camera_cfg.height, camera_cfg.width), (640, 640));
        let find_class = FindClass::new(
            vision_cfg.inference.cid as usize,
            vision_cfg.inference.min_conf as f32,
        );
        let tracker = ByteTrack::new(vision_cfg.tracker.buffer);
        let gallery = IdentityGallery::new(
            vision_cfg.reid.similarity_threshold as f32,
            vision_cfg.reid.embedding_alpha as f32,
            512,
        );

        let pipeline = Box::new(RealPipeline {
            inference,
            osnet,
            letterboxer,
            find_class,
            tracker,
            reid_preprocessor: ReIDPreprocessor::new(),
            gallery,
            active_tracks: PersonTrackMap::new(),
            vision_processor,
            reid_refresh_interval: vision_cfg.reid.refresh_interval,
            embedding_dim: 512,
        });

        Self { context, hw, pipeline: Some(pipeline), frame_index: 0, name: "VisionOperation".to_string() }
    }

    fn stub(context: Arc<Context<HashMap<i32, HumanGuideWorldPoints>>>, hw: Arc<HardwareContext>) -> Self {
        Self { context, hw, pipeline: None, frame_index: 0, name: "VisionOperation".to_string() }
    }

    /// Return a shared handle to the context.
    #[must_use]
    pub fn context_handle(&self) -> Arc<Context<HashMap<i32, HumanGuideWorldPoints>>> {
        Arc::clone(&self.context)
    }

    fn color_to_rgb_image(frame: &ColorFrame) -> RgbImage {
        let data = &frame.data;
        let (h, w) = (data.shape()[0], data.shape()[1]);
        let flat = data.as_standard_layout().into_owned().into_raw_vec_and_offset().0;
        ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw(w as u32, h as u32, flat)
            .unwrap_or_else(|| RgbImage::new(w as u32, h as u32))
    }

    /// Parse raw YOLO output `(num_classes, max_det, 5)` into per-class arrays.
    fn parse_yolo_output(raw: &ndarray::Array<f32, IxDyn>) -> Vec<Array2<f32>> {
        let shape = raw.shape();
        match shape.len() {
            3 => {
                let (num_classes, max_det, ncols) = (shape[0], shape[1], shape[2]);
                (0..num_classes)
                    .map(|c| {
                        let rows: Vec<f32> = raw.slice(s![c, .., ..]).iter().copied().collect();
                        Array2::from_shape_vec((max_det, ncols), rows)
                            .unwrap_or_else(|_| Array2::zeros((0, ncols)))
                    })
                    .collect()
            }
            2 => {
                warn!("VisionOperation: 2-D YOLO output shape {:?} not yet supported", shape);
                vec![]
            }
            _ => {
                warn!("VisionOperation: unexpected YOLO output shape {:?}", shape);
                vec![]
            }
        }
    }

    /// Assign stable person IDs to each track via ReID gallery.
    fn person_ids_for_tracks(
        p: &mut RealPipeline,
        frame_index: &mut u32,
        rgb_image: &RgbImage,
        tracks: &Array2<f32>,
    ) -> Vec<i64> {
        let n = tracks.nrows();
        let track_ids: Vec<i64> = (0..n).map(|i| tracks[[i, 4]] as i64).collect();
        let mut person_ids: Vec<Option<i64>> =
            track_ids.iter().map(|&tid| p.active_tracks.person_for(tid)).collect();

        if person_ids.iter().any(Option::is_none) {
            *frame_index = 0;
        }

        if *frame_index != 0 {
            return person_ids.iter().map(|pid| pid.unwrap_or(0)).collect();
        }

        let boxes: Array2<f32> = Array2::from_shape_fn((n, 4), |(i, j)| match j {
            0 => tracks[[i, 0]],
            1 => tracks[[i, 1]],
            2 => tracks[[i, 2]],
            3 => tracks[[i, 3]],
            _ => unreachable!(),
        });

        let crops_dyn = p.reid_preprocessor.preprocess(rgb_image, &boxes).into_dyn();

        let raw_embeddings = match p.osnet.infer(&crops_dyn) {
            Ok(e) => e,
            Err(err) => {
                warn!(error = %err, "VisionOperation: OSNet inference failed; using zero embeddings");
                ndarray::Array::zeros(IxDyn(&[n, p.embedding_dim]))
            }
        };

        let embed_dim = raw_embeddings.len() / n.max(1);
        let embeddings_2d = raw_embeddings
            .into_shape_with_order((n, embed_dim))
            .unwrap_or_else(|_| Array2::zeros((n, p.embedding_dim)));

        let mut normalized = Array2::<f32>::zeros(embeddings_2d.raw_dim());
        for i in 0..n {
            normalized.row_mut(i).assign(&l2_normalize(&embeddings_2d.row(i).to_owned()));
        }
        let embeddings_col: Array2<f32> = normalized.t().to_owned();

        let new_indices: Vec<usize> = (0..n).filter(|&i| person_ids[i].is_none()).collect();
        let known_indices: Vec<usize> = (0..n).filter(|&i| person_ids[i].is_some()).collect();

        if !new_indices.is_empty() {
            let new_cols: Array2<f32> = Array2::from_shape_fn(
                (p.embedding_dim.max(embed_dim), new_indices.len()),
                |(r, c)| if r < embed_dim { embeddings_col[[r, new_indices[c]]] } else { 0.0 },
            );
            let found = p.gallery.find(&new_cols);
            for (idx, &ni) in new_indices.iter().enumerate() {
                person_ids[ni] = Some(found[idx] as i64);
            }
        }

        if !known_indices.is_empty() {
            let known_person_ids: Vec<usize> = known_indices.iter()
                .map(|&i| person_ids[i].unwrap() as usize)
                .collect();
            let known_cols: Array2<f32> = Array2::from_shape_fn(
                (p.embedding_dim.max(embed_dim), known_indices.len()),
                |(r, c)| if r < embed_dim { embeddings_col[[r, known_indices[c]]] } else { 0.0 },
            );
            p.gallery.update(&known_person_ids, &known_cols);
        }

        for (i, &tid) in track_ids.iter().enumerate() {
            if let Some(pid) = person_ids[i] {
                p.active_tracks.assign(pid, tid);
            }
        }

        person_ids.iter().map(|pid| pid.unwrap_or(0)).collect()
    }

    fn run_real(&mut self, p: &mut RealPipeline) {
        use crate::processing::DataProcessor;

        let (color_frame, depth_frame): (ColorFrame, DepthFrame) = self.hw.camera().read();
        let rgb_image = Self::color_to_rgb_image(&color_frame);
        let letterboxed = p.letterboxer.process(&rgb_image);

        let (lh, lw) = letterboxed.dimensions();
        let img_arr = ndarray::Array::from_shape_vec(
            IxDyn(&[lh as usize, lw as usize, 3]),
            letterboxed.into_raw(),
        ).unwrap_or_else(|_| ndarray::Array::zeros(IxDyn(&[lh as usize, lw as usize, 3])));

        let raw_detections = match p.inference.infer(&img_arr) {
            Ok(d) => d,
            Err(err) => {
                warn!(error = %err, "VisionOperation: YOLO inference failed; skipping frame");
                self.context.write(HashMap::new());
                return;
            }
        };

        let det_per_class = Self::parse_yolo_output(&raw_detections);
        if det_per_class.is_empty() {
            self.context.write(HashMap::new());
            return;
        }

        let mut filtered: Array2<f32> = p.find_class.process(det_per_class.as_slice());
        p.letterboxer.reverse(&mut filtered);

        let n_det = filtered.nrows();
        if n_det == 0 {
            let empty = Array2::<f32>::zeros((0, 6));
            let tracks = p.tracker.update(&empty);
            let result = run_vision_processor(&mut p.vision_processor, &depth_frame, &tracks);
            self.context.write(result);
            return;
        }

        let class_id = p.find_class.class_id as f32;
        let mut det6 = Array2::<f32>::zeros((n_det, 6));
        for i in 0..n_det {
            det6[[i, 0]] = filtered[[i, 1]]; // x1
            det6[[i, 1]] = filtered[[i, 0]]; // y1
            det6[[i, 2]] = filtered[[i, 3]]; // x2
            det6[[i, 3]] = filtered[[i, 2]]; // y2
            det6[[i, 4]] = filtered[[i, 4]]; // score
            det6[[i, 5]] = class_id;
        }

        let tracks = p.tracker.update(&det6);

        let reid_tracks = if tracks.nrows() > 0 {
            let person_ids = Self::person_ids_for_tracks(p, &mut self.frame_index, &rgb_image, &tracks);
            let mut rt = tracks.clone();
            for (i, pid) in person_ids.iter().enumerate() {
                rt[[i, 4]] = *pid as f32;
            }
            rt
        } else {
            tracks
        };

        self.frame_index = (self.frame_index + 1) % p.reid_refresh_interval;

        let result = run_vision_processor(&mut p.vision_processor, &depth_frame, &reid_tracks);
        self.context.write(result);

        debug!(n_tracks = reid_tracks.nrows(), "VisionOperation: frame processed");
    }
}

/// Reorder ByteTrack output `[x1,y1,x2,y2,id,...]` → `[y1,x1,y2,x2,id]` and run VisionProcessor.
fn run_vision_processor(
    vp: &mut VisionProcessor,
    depth_frame: &DepthFrame,
    tracks: &Array2<f32>,
) -> HashMap<i32, HumanGuideWorldPoints> {
    let numpy_depth = depth_frame.to_numpy_frame();
    let n = tracks.nrows();
    if n == 0 {
        return vp.process((&numpy_depth, &Array2::<f32>::zeros((0, 5))));
    }

    let reordered = Array2::from_shape_fn((n, 5), |(i, j)| match j {
        0 => tracks[[i, 1]], // y1
        1 => tracks[[i, 0]], // x1
        2 => tracks[[i, 3]], // y2
        3 => tracks[[i, 2]], // x2
        4 => tracks[[i, 4]], // person_id
        _ => unreachable!(),
    });

    vp.process((&numpy_depth, &reordered))
}

impl Default for VisionOperation {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vision_operation_stub_publishes_empty_tracks() {
        let hw = Arc::new(HardwareContext::new());
        let mut vision_op = VisionOperation::default();

        let cont = vision_op.run_loop();
        assert!(cont, "run_loop should return true");

        let result = vision_op.context.read();
        assert!(result.is_ok(), "context should have been written");
        assert!(result.unwrap().is_empty(), "stub should publish empty tracks");

        drop(hw);
    }

    #[test]
    fn test_vision_operation_no_vision_config_is_stub() {
        use crate::config::{
            BusSchema, ControllerEntrySchema, LoggingSchema, LoggingLevel, MotorSchema,
            RobotConfigSchema,
        };

        let schema = RobotConfigSchema {
            motors: vec![MotorSchema { name: "m".into(), rpwm: 1, lpwm: 2, r_en: 3, l_en: 4, reversed: None }],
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
