//! Detection + tracking pipeline: letterbox → infer → filter → ByteTrack.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss, clippy::cast_sign_loss)]

use std::sync::Arc;

use image::RgbImage;
use ndarray::{Array2, ArrayView2, IxDyn, s};
use tracing::warn;

use crate::config::VisionSchema;
use crate::hardware::HardwareContext;
use crate::vision::ByteTrack;
use crate::vision::inference::InferenceModel;
use crate::vision::processing::{FindClass, LetterBoxer};

#[cfg(feature = "simulate")]
use crate::vision::inference::OnnxInferenceModel;
#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
use crate::vision::inference::HailoInferenceModel;

/// Letterbox → YOLO inference → class filter → ByteTrack wrapper.
pub struct TrackingPipeline {
    inference: Option<Box<dyn InferenceModel + Send>>,
    letterboxer: LetterBoxer,
    find_class: FindClass,
    tracker: ByteTrack,
}

impl TrackingPipeline {
    /// Build a `TrackingPipeline` from vision config; returns `None` if model load fails.
    #[must_use]
    pub fn new(cfg: &VisionSchema, hw: Arc<HardwareContext>) -> Self {
        let inference = Self::load_yolo(&std::path::PathBuf::from(&cfg.inference.model), hw);
        let cam = &cfg.camera;
        Self {
            inference,
            letterboxer: LetterBoxer::new((cam.height, cam.width), (640, 640)),
            find_class: FindClass::new(cfg.inference.cid as usize, cfg.inference.min_conf as f32),
            tracker: ByteTrack::new(cfg.tracker.buffer),
        }
    }

    fn load_yolo(
        path: &std::path::Path,
        #[cfg(feature = "simulate")] _hw: Arc<HardwareContext>,
        #[cfg(all(not(feature = "simulate"), target_os = "linux"))] hw: Arc<HardwareContext>,
    ) -> Option<Box<dyn InferenceModel + Send>> {
        #[cfg(feature = "simulate")]
        { OnnxInferenceModel::new(path)
            .map_err(|e| warn!(error=%e, path=%path.display(), "TrackingPipeline: failed to load YOLO model"))
            .ok().map(|m| Box::new(m) as _) }
        #[cfg(all(not(feature = "simulate"), target_os = "linux"))]
        { HailoInferenceModel::new(path, hw, 10_000)
            .map_err(|e| warn!(error=%e, path=%path.display(), "TrackingPipeline: failed to load YOLO HEF model"))
            .ok().map(|m| Box::new(m) as _) }
    }

    /// Run one detection + tracking step; returns tracked bounding boxes.
    pub fn update(&mut self, rgb_image: &RgbImage) -> Array2<f32> {
        let Some(ref mut inference) = self.inference else {
            return self.tracker.update(&Array2::<f32>::zeros((0, 6)));
        };
        // process() returns &[u8] into the persistent canvas — no heap allocation.
        let lh = self.letterboxer.target_h() as usize;
        let lw = self.letterboxer.target_w() as usize;
        let input_shape = [lh, lw, 3];
        let letterboxed_slice = self.letterboxer.process(rgb_image);

        // infer_bytes avoids wrapping in Array and, on Hailo, skips the input_buffer copy.
        let raw_detections = match inference.infer_bytes(letterboxed_slice, &input_shape) {
            Ok(d) => d,
            Err(err) => {
                warn!(error=%err, "TrackingPipeline: YOLO inference failed; skipping frame");
                return self.tracker.update(&Array2::<f32>::zeros((0, 6)));
            }
        };

        let class_dets = Self::parse_yolo_class(&raw_detections, self.find_class.class_id);
        if class_dets.ncols() == 0 {
            return self.tracker.update(&Array2::<f32>::zeros((0, 6)));
        }

        let mut filtered = self.find_class.process_class(class_dets);
        self.letterboxer.reverse(&mut filtered);
        let n_det = filtered.nrows();
        if n_det == 0 {
            return self.tracker.update(&Array2::<f32>::zeros((0, 6)));
        }

        let class_id = self.find_class.class_id as f32;
        let mut det6 = Array2::<f32>::zeros((n_det, 6));
        for i in 0..n_det {
            det6[[i, 0]] = filtered[[i, 1]];
            det6[[i, 1]] = filtered[[i, 0]];
            det6[[i, 2]] = filtered[[i, 3]];
            det6[[i, 3]] = filtered[[i, 2]];
            det6[[i, 4]] = filtered[[i, 4]];
            det6[[i, 5]] = class_id;
        }
        self.tracker.update(&det6)
    }

    /// Extract a single class slice from a 3-D YOLO output tensor.
    /// Returns a zero-copy `ArrayView2` borrowed from `raw`; no allocation.
    fn parse_yolo_class(raw: &ndarray::Array<f32, IxDyn>, class_id: usize) -> ArrayView2<'_, f32> {
        let shape = raw.shape();
        match shape.len() {
            3 => raw
                .slice(s![class_id, .., ..])
                .into_dimensionality::<ndarray::Ix2>()
                .expect("3D slice → 2D"),
            _ => {
                warn!("TrackingPipeline: unexpected YOLO output shape {:?}", shape);
                ArrayView2::from_shape((0, 0), &[]).expect("empty view")
            }
        }
    }
}
