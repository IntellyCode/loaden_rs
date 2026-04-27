//! ReID-based stable person identity assignment with per-person depth smoothing.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss, clippy::cast_sign_loss)]

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use image::RgbImage;
use ndarray::{Array2, IxDyn};
use tracing::warn;

use crate::config::VisionReIDSchema;
use crate::core::FramePoint;
use crate::hardware::HardwareContext;
use crate::utils::similarity::l2_normalize;
use crate::vision::{IdentityGallery, PersonTrackMap};
use crate::vision::inference::InferenceModel;
use crate::vision::processing::{ReIDPreprocessor, depth_analyzing::{DepthAnalyzer, DepthFromHistogram}};

#[cfg(feature = "simulate")]
use crate::vision::inference::BatchedOnnxInferenceModel;
#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
use crate::vision::inference::BatchedHailoInferenceModel;

/// Window of depths kept per person for median smoothing.
const DEPTH_SMOOTHING_WINDOW: usize = 10;

/// Assign stable person IDs to tracked bounding boxes using ReID embeddings.
pub struct ReIdAssigner {
    osnet: Option<Box<dyn InferenceModel + Send>>,
    reid_preprocessor: ReIDPreprocessor,
    gallery: IdentityGallery,
    active_tracks: PersonTrackMap,
    depth_analyzer: DepthFromHistogram,
    depth_history: HashMap<i64, VecDeque<f32>>,
    /// Reusable scratch buffer for per-person median computation; avoids per-call allocation.
    depth_sort_scratch: Vec<f32>,
    frame_index: u32,
    reid_refresh_interval: u32,
    reid_range_meters: f32,
    min_update_confidence: f32,
    min_update_area_ratio: f32,
    min_update_long_side_ratio: f32,
    min_update_aspect_ratio: f32,
    embedding_dim: usize,
}

impl ReIdAssigner {
    /// Build a `ReIdAssigner` from vision ReID config.
    #[must_use]
    pub fn new(cfg: &VisionReIDSchema, hw: Arc<HardwareContext>) -> Self {
        let osnet = Self::load_osnet(&std::path::PathBuf::from(&cfg.model), hw);
        Self {
            osnet,
            reid_preprocessor: ReIDPreprocessor::new(),
            gallery: IdentityGallery::new(
                cfg.similarity_threshold as f32,
                cfg.embedding_alpha as f32,
                512,
            ),
            active_tracks: PersonTrackMap::new(),
            depth_analyzer: DepthFromHistogram::new(50),
            depth_history: HashMap::new(),
            depth_sort_scratch: Vec::with_capacity(DEPTH_SMOOTHING_WINDOW),
            frame_index: 0,
            reid_refresh_interval: cfg.refresh_interval,
            reid_range_meters: cfg.reid_range_meters as f32,
            min_update_confidence: cfg.min_update_confidence as f32,
            min_update_area_ratio: cfg.min_update_area_ratio as f32,
            min_update_long_side_ratio: cfg.min_update_long_side_ratio as f32,
            min_update_aspect_ratio: cfg.min_update_aspect_ratio as f32,
            embedding_dim: 512,
        }
    }

    fn load_osnet(
        path: &std::path::Path,
        #[cfg(feature = "simulate")] _hw: Arc<HardwareContext>,
        #[cfg(all(not(feature = "simulate"), target_os = "linux"))] hw: Arc<HardwareContext>,
    ) -> Option<Box<dyn InferenceModel + Send>> {
        #[cfg(feature = "simulate")]
        { BatchedOnnxInferenceModel::new(path, 8)
            .map_err(|e| warn!(error=%e, path=%path.display(), "ReIdAssigner: failed to load ReID model"))
            .ok().map(|m| Box::new(m) as _) }
        #[cfg(all(not(feature = "simulate"), target_os = "linux"))]
        { BatchedHailoInferenceModel::new_uint8(path, hw, 10_000)
            .map_err(|e| warn!(error=%e, path=%path.display(), "ReIdAssigner: failed to load ReID HEF model"))
            .ok().map(|m| Box::new(m) as _) }
    }

    /// Assign stable person IDs and smoothed depths for the current tracker outputs.
    ///
    /// Returns `(person_ids, smoothed_depths)` where unknown tracks have person_id = -1.
    pub fn assign(
        &mut self,
        rgb_image: &RgbImage,
        tracks: &Array2<f32>,
        depth_data: &ndarray::Array2<u16>,
    ) -> (Vec<i64>, Vec<f32>) {
        let n = tracks.nrows();
        if n == 0 {
            return (vec![], vec![]);
        }

        let track_ids: Vec<i64> = (0..n).map(|i| tracks[[i, 4]] as i64).collect();
        let mut person_ids: Vec<i64> = track_ids
            .iter()
            .map(|&tid| self.active_tracks.person_for(tid).unwrap_or(-1))
            .collect();

        let depths: Vec<f32> = (0..n)
            .map(|i| {
                let fp1 = FramePoint { x: tracks[[i, 0]] as i32, y: tracks[[i, 1]] as i32 };
                let fp2 = FramePoint { x: tracks[[i, 2]] as i32, y: tracks[[i, 3]] as i32 };
                self.depth_analyzer.extract_depth(depth_data, fp1, fp2).depth as f32
            })
            .collect();

        // Force refresh if any unidentified person is in range
        let any_unidentified_close = person_ids.iter().zip(depths.iter()).any(|(&pid, &d)| {
            pid == -1 && d < self.reid_range_meters
        });
        if any_unidentified_close {
            self.frame_index = 0;
        }

        let should_refresh = self.frame_index == 0;
        self.frame_index = (self.frame_index + 1) % self.reid_refresh_interval;

        let close_mask: Vec<bool> = depths.iter().map(|&d| d < self.reid_range_meters).collect();
        let any_close = close_mask.iter().any(|&b| b);

        if should_refresh && any_close {
            self.run_reid(rgb_image, tracks, &track_ids, &mut person_ids, &depths, &close_mask);
        }

        let smoothed = self.smooth_depths(&person_ids, &depths);
        (person_ids, smoothed)
    }

    fn run_reid(
        &mut self,
        rgb_image: &RgbImage,
        tracks: &Array2<f32>,
        track_ids: &[i64],
        person_ids: &mut [i64],
        depths: &[f32],
        close_mask: &[bool],
    ) {
        let n = tracks.nrows();
        let close_indices: Vec<usize> = (0..n).filter(|&i| close_mask[i]).collect();
        if close_indices.is_empty() {
            return;
        }

        let boxes_close = Array2::from_shape_fn((close_indices.len(), 4), |(row, col)| {
            let i = close_indices[row];
            match col {
                0 => tracks[[i, 0]],
                1 => tracks[[i, 1]],
                2 => tracks[[i, 2]],
                _ => tracks[[i, 3]],
            }
        });
        let crops = self.reid_preprocessor.preprocess(rgb_image, &boxes_close).into_dyn();

        let Some(ref mut osnet) = self.osnet else { return; };
        let raw_emb = match osnet.infer(&crops) {
            Ok(e) => e,
            Err(err) => {
                warn!(error=%err, "ReIdAssigner: OSNet inference failed");
                ndarray::Array::zeros(IxDyn(&[close_indices.len(), self.embedding_dim]))
            }
        };
        let n_close = close_indices.len();
        let embed_dim = raw_emb.len() / n_close.max(1);
        let emb2d = raw_emb
            .into_shape_with_order((n_close, embed_dim))
            .unwrap_or_else(|_| Array2::zeros((n_close, self.embedding_dim)));
        let mut norm = Array2::<f32>::zeros(emb2d.raw_dim());
        for i in 0..n_close {
            norm.row_mut(i).assign(&l2_normalize(&emb2d.row(i).to_owned()));
        }
        // norm is (n_close, embed_dim) — row per detection; no transpose needed.

        // quality mask for all tracks
        let quality_mask = self.compute_quality_mask(tracks, rgb_image.height(), rgb_image.width());

        // Build O(1) reverse map: global_index → close_pos (usize::MAX = not in close set).
        let mut gi_to_close = vec![usize::MAX; n];
        for (cp, &gi) in close_indices.iter().enumerate() {
            gi_to_close[gi] = cp;
        }

        // Find new persons (pid == -1 and close); rows selected via gi_to_close.
        let new_global_indices: Vec<usize> = (0..n)
            .filter(|&i| close_mask[i] && person_ids[i] == -1)
            .collect();
        if !new_global_indices.is_empty() {
            let new_rows = Array2::from_shape_fn((new_global_indices.len(), embed_dim), |(r, c)| {
                norm[[gi_to_close[new_global_indices[r]], c]]
            });
            let found = self.gallery.find(new_rows.view());
            for (k, &gi) in new_global_indices.iter().enumerate() {
                person_ids[gi] = found[k] as i64;
            }
            let new_pids: Vec<i64> = new_global_indices.iter().map(|&i| person_ids[i]).collect();
            let new_tids: Vec<i64> = new_global_indices.iter().map(|&i| track_ids[i]).collect();
            self.active_tracks.assign_batch(&new_pids, &new_tids);
        }

        // Update known persons that pass quality gate; rows selected via gi_to_close.
        let known_update_indices: Vec<usize> = (0..n)
            .filter(|&i| close_mask[i] && person_ids[i] != -1 && quality_mask[i])
            .collect();
        if !known_update_indices.is_empty() {
            let pids: Vec<usize> = known_update_indices.iter().map(|&i| person_ids[i] as usize).collect();
            let upd_rows = Array2::from_shape_fn((known_update_indices.len(), embed_dim), |(r, c)| {
                norm[[gi_to_close[known_update_indices[r]], c]]
            });
            self.gallery.update(&pids, upd_rows.view());
        }

        let _ = depths; // used indirectly via close_mask
    }

    fn compute_quality_mask(&self, tracks: &Array2<f32>, frame_height: u32, frame_width: u32) -> Vec<bool> {
        let n = tracks.nrows();
        let fh = frame_height.max(1) as f32;
        let fw = frame_width.max(1) as f32;
        let frame_area = fh * fw;
        (0..n)
            .map(|i| {
                let primary = (tracks[[i, 2]] - tracks[[i, 0]]).abs();
                let secondary = (tracks[[i, 3]] - tracks[[i, 1]]).abs();
                let long_side = primary.max(secondary);
                let short_side = primary.min(secondary).max(1.0);
                let aspect_ratio = long_side / short_side;
                let area_ratio = (primary * secondary) / frame_area;
                let long_side_ratio = long_side / fh;
                let confidence = tracks[[i, 5]];
                confidence >= self.min_update_confidence
                    && area_ratio >= self.min_update_area_ratio
                    && long_side_ratio >= self.min_update_long_side_ratio
                    && aspect_ratio >= self.min_update_aspect_ratio
            })
            .collect()
    }

    /// Expose for tests: run depth median smoothing on explicit (id, depth) pairs.
    #[cfg(test)]
    pub(super) fn smooth_depths_for_test(&mut self, person_ids: &[i64], depths: &[f32]) -> Vec<f32> {
        self.smooth_depths(person_ids, depths)
    }

    /// Expose for tests: compute quality mask from a raw tracks matrix.
    #[cfg(test)]
    pub(super) fn quality_mask_for_test(&self, tracks: &ndarray::Array2<f32>, h: u32, w: u32) -> Vec<bool> {
        self.compute_quality_mask(tracks, h, w)
    }

    /// Build a minimal `ReIdAssigner` for unit tests (no model, custom thresholds).
    #[cfg(test)]
    pub(super) fn new_for_test(
        min_update_confidence: f32,
        min_update_area_ratio: f32,
        min_update_long_side_ratio: f32,
        min_update_aspect_ratio: f32,
    ) -> Self {
        Self {
            osnet: None,
            reid_preprocessor: ReIDPreprocessor::new(),
            gallery: IdentityGallery::new(0.5, 0.5, 512),
            active_tracks: PersonTrackMap::new(),
            depth_analyzer: DepthFromHistogram::new(50),
            depth_history: HashMap::new(),
            depth_sort_scratch: Vec::with_capacity(DEPTH_SMOOTHING_WINDOW),
            frame_index: 0,
            reid_refresh_interval: 5,
            reid_range_meters: 2.0,
            min_update_confidence,
            min_update_area_ratio,
            min_update_long_side_ratio,
            min_update_aspect_ratio,
            embedding_dim: 512,
        }
    }

    fn smooth_depths(&mut self, person_ids: &[i64], depths: &[f32]) -> Vec<f32> {
        let mut smoothed = depths.to_vec();
        for (i, &pid) in person_ids.iter().enumerate() {
            if pid == -1 {
                continue;
            }
            let buf = self.depth_history.entry(pid).or_default();
            buf.push_back(depths[i]);
            if buf.len() > DEPTH_SMOOTHING_WINDOW {
                buf.pop_front();
            }
            let len = buf.len();
            let mid = len / 2;
            self.depth_sort_scratch.clear();
            self.depth_sort_scratch.extend(buf.iter().copied());
            smoothed[i] = if len.is_multiple_of(2) {
                // Even count: average of elements at sorted positions mid-1 and mid.
                // First partition so that scratch[mid] is the mid-th order statistic.
                let (lower_half, hi_elem, _) =
                    self.depth_sort_scratch.select_nth_unstable_by(mid, f32::total_cmp);
                let hi_val = *hi_elem;
                // lower_half now contains exactly the mid elements smaller than hi_val;
                // find the largest of them (index mid-1 within that slice).
                let (_, lo_elem, _) =
                    lower_half.select_nth_unstable_by(mid - 1, f32::total_cmp);
                (hi_val + *lo_elem) / 2.0
            } else {
                // Odd count: single quickselect at the middle index.
                let (_, median, _) =
                    self.depth_sort_scratch.select_nth_unstable_by(mid, f32::total_cmp);
                *median
            };
        }
        smoothed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// T5: Median smoothing is robust to a single outlier spike in the depth window.
    #[test]
    fn test_smooth_depths_median_robust_to_spike() {
        let mut assigner = ReIdAssigner::new_for_test(0.6, 0.015, 0.2, 1.2);
        // Feed 9 frames at 2.0 m, then 1 spike at 8.0 m (10 values total = full window).
        let pid = 1_i64;
        for _ in 0..9 {
            assigner.smooth_depths_for_test(&[pid], &[2.0_f32]);
        }
        let result = assigner.smooth_depths_for_test(&[pid], &[8.0_f32]);
        // Median of [2.0 ×9, 8.0 ×1] = 2.0 (10 values; even-count average of 5th and 6th = (2.0+2.0)/2).
        assert!(
            (result[0] - 2.0_f32).abs() < 0.05,
            "smoothed depth {:.3} should be ~2.0 m despite one spike at 8.0 m",
            result[0]
        );
    }

    /// T5 variant: constant stream at steady-state returns the exact value.
    #[test]
    fn test_smooth_depths_steady_state() {
        let mut assigner = ReIdAssigner::new_for_test(0.6, 0.015, 0.2, 1.2);
        let pid = 2_i64;
        for _ in 0..10 {
            assigner.smooth_depths_for_test(&[pid], &[3.5_f32]);
        }
        let result = assigner.smooth_depths_for_test(&[pid], &[3.5_f32]);
        assert!(
            (result[0] - 3.5_f32).abs() < 1e-4,
            "steady-state depth should remain 3.5, got {}",
            result[0]
        );
    }

    /// T7: compute_quality_mask returns false for low-confidence bbox.
    #[test]
    fn test_quality_mask_rejects_low_confidence() {
        let assigner = ReIdAssigner::new_for_test(0.6, 0.015, 0.2, 1.2);
        // Single track: large box but confidence=0.1 (below 0.6 threshold).
        // cols: x1, y1, x2, y2, track_id, confidence
        let mut tracks = ndarray::Array2::<f32>::zeros((1, 6));
        tracks[[0, 0]] = 10.0; tracks[[0, 1]] = 10.0;
        tracks[[0, 2]] = 200.0; tracks[[0, 3]] = 400.0; // big box
        tracks[[0, 4]] = 1.0;   tracks[[0, 5]] = 0.1;  // low confidence
        let mask = assigner.quality_mask_for_test(&tracks, 480, 640);
        assert!(!mask[0], "low-confidence bbox must be rejected by quality gate");
    }

    /// T7 variant: large, well-proportioned bbox with high confidence must pass quality gate.
    #[test]
    fn test_quality_mask_accepts_high_quality_bbox() {
        let assigner = ReIdAssigner::new_for_test(0.6, 0.015, 0.2, 1.2);
        // Box: width=100, height=250 (aspect=2.5 ≥ 1.2), area=25000/(480*640)=0.081 ≥ 0.015,
        // long_side_ratio=250/480=0.52 ≥ 0.2, confidence=0.9.
        let mut tracks = ndarray::Array2::<f32>::zeros((1, 6));
        tracks[[0, 0]] = 100.0; tracks[[0, 1]] = 50.0;
        tracks[[0, 2]] = 200.0; tracks[[0, 3]] = 300.0;
        tracks[[0, 4]] = 1.0;   tracks[[0, 5]] = 0.9;
        let mask = assigner.quality_mask_for_test(&tracks, 480, 640);
        assert!(mask[0], "high-quality bbox must pass quality gate");
    }

    /// T7 variant: small bbox below area threshold must be rejected.
    #[test]
    fn test_quality_mask_rejects_small_bbox() {
        let assigner = ReIdAssigner::new_for_test(0.6, 0.015, 0.2, 1.2);
        // Tiny box: width=5, height=5 → area=25/(480*640) ≈ 8e-5 << 0.015; high confidence.
        let mut tracks = ndarray::Array2::<f32>::zeros((1, 6));
        tracks[[0, 0]] = 100.0; tracks[[0, 1]] = 100.0;
        tracks[[0, 2]] = 105.0; tracks[[0, 3]] = 105.0;
        tracks[[0, 4]] = 1.0;   tracks[[0, 5]] = 0.95;
        let mask = assigner.quality_mask_for_test(&tracks, 480, 640);
        assert!(!mask[0], "tiny bbox must be rejected by area quality gate");
    }
}
