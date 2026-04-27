//! Vision data processor: thin pass-through that packs bbox + depth per tracked person.
//!
//! Depth is supplied by [`ReIdAssigner`](crate::vision::ReIdAssigner) (histogram modal-bin +
//! 10-frame per-person median smoothing).  `VisionProcessor` no longer runs its own depth
//! analysis; it only packs the upstream smoothed depths into [`TrackedPerson`] values.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt::Write as FmtWrite;
use std::sync::Arc;

use crate::config::VisionProcessorSchema;
use crate::core::FramePoint;
use crate::hardware::DepthFrame;

// DepthFromPercentileAvg is kept in the codebase for potential future use but is no longer
// called from VisionProcessor; depth now comes from ReIdAssigner (histogram + median smoothing).
#[allow(unused_imports)]
use crate::vision::processing::depth_analyzing::DepthFromPercentileAvg;

use super::DataProcessor;

/// Bounding-box corners and depth for a single tracked person.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackedPerson {
    pub person_id: i32,
    pub bbox: (FramePoint, FramePoint),
    pub depth: f64,
}

/// Depth frame paired with per-person bbox+depth map; the planner's input.
#[derive(Clone)]
pub struct VisionSnapshot {
    pub depth_frame: Arc<DepthFrame>,
    pub tracks: HashMap<i32, TrackedPerson>,
}

/// Thin vision processor: packs bbox corners and smoothed depths supplied by `ReIdAssigner`.
///
/// Depths are **not** recomputed here; they arrive pre-smoothed (histogram modal-bin algorithm
/// + 10-frame per-person median) from the upstream `ReIdAssigner`.
pub struct VisionProcessor {
    /// Scratch buffer for the tab key string, reused every frame to avoid per-track allocations.
    tab_key_buf: RefCell<String>,
    /// Scratch buffer for the tab value string, reused every frame to avoid per-track allocations.
    tab_val_buf: RefCell<String>,
}

impl VisionProcessor {
    /// Build from schema.
    #[must_use]
    pub fn new(_schema: &VisionProcessorSchema) -> Self {
        Self {
            tab_key_buf: RefCell::new(String::with_capacity(40)),
            tab_val_buf: RefCell::new(String::with_capacity(8)),
        }
    }
}

impl DataProcessor<(Arc<DepthFrame>, &ndarray::Array2<f32>, &[f32]), VisionSnapshot> for VisionProcessor {
    /// Pack bounding-box corners and smoothed depths from `ReIdAssigner` into a snapshot.
    ///
    /// `payload.2` is the per-track smoothed depth slice (metres) produced by `ReIdAssigner::assign`.
    /// Its length must equal `payload.1.nrows()`; the two are always paired at the call site.
    #[allow(clippy::cast_possible_truncation)]
    fn process(&self, payload: (Arc<DepthFrame>, &ndarray::Array2<f32>, &[f32])) -> VisionSnapshot {
        let (depth_frame, tracks, smoothed_depths) = payload;

        let persons: HashMap<i32, TrackedPerson> = tracks.outer_iter().enumerate().map(|(i, row)| {
            let (x1, y1, x2, y2) = (row[0], row[1], row[2], row[3]);
            let person_id = row[4] as i32;
            let depth = f64::from(*smoothed_depths.get(i).unwrap_or(&0.0));

            {
                let mut k = self.tab_key_buf.borrow_mut();
                let mut v = self.tab_val_buf.borrow_mut();
                k.clear();
                v.clear();
                let _ = write!(&mut *k, "VisionProcessor:depth_id_{person_id}");
                let _ = write!(&mut *v, "{depth:.3}");
                crate::logs::tab(&k, &v);
            }

            (person_id, TrackedPerson {
                person_id,
                bbox: (
                    FramePoint { x: x1 as i32, y: y1 as i32 },
                    FramePoint { x: x2 as i32, y: y2 as i32 },
                ),
                depth,
            })
        }).collect();

        VisionSnapshot { depth_frame: Arc::clone(&depth_frame), tracks: persons }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::VisionProcessorSchema;

    fn make_processor() -> VisionProcessor {
        VisionProcessor::new(&VisionProcessorSchema::default())
    }

    fn single_track(x1: f32, y1: f32, x2: f32, y2: f32, id: f32) -> ndarray::Array2<f32> {
        let mut t = ndarray::Array2::<f32>::zeros((1, 5));
        t[[0,0]] = x1; t[[0,1]] = y1; t[[0,2]] = x2; t[[0,3]] = y2; t[[0,4]] = id;
        t
    }

    #[test]
    fn test_vision_processor_empty_tracks_returns_empty_map() {
        let processor = make_processor();
        let depth_frame = Arc::new(DepthFrame::new(ndarray::Array2::zeros((48, 64))));
        let tracks = ndarray::Array2::<f32>::zeros((0, 5));
        let snap = processor.process((depth_frame, &tracks, &[]));
        assert!(snap.tracks.is_empty());
    }

    #[test]
    fn test_vision_processor_single_track_returns_bbox_and_depth() {
        let processor = make_processor();
        let depth_frame = Arc::new(DepthFrame::new(ndarray::Array2::<u16>::from_elem((48, 64), 2000u16)));
        // Smoothed depth supplied by upstream ReIdAssigner (2.0 m = 2000 mm histogram result).
        let snap = processor.process((depth_frame, &single_track(20.0, 10.0, 40.0, 30.0, 1.0), &[2.0f32]));
        let person = snap.tracks[&1];
        assert_eq!(person.person_id, 1);
        assert_eq!(person.bbox.0, FramePoint { x: 20, y: 10 });
        assert_eq!(person.bbox.1, FramePoint { x: 40, y: 30 });
        assert!((person.depth - 2.0).abs() < 1e-9, "depth should be the upstream smoothed value 2.0, got {}", person.depth);
    }

    #[test]
    fn test_vision_processor_depth_frame_arc_into_snapshot() {
        let processor = make_processor();
        let depth_frame = Arc::new(DepthFrame::new(ndarray::Array2::<u16>::from_elem((48, 64), 1500u16)));
        let snap = processor.process((depth_frame, &single_track(5.0, 5.0, 20.0, 20.0, 2.0), &[1.5f32]));
        assert_eq!(snap.depth_frame.data.shape(), &[48, 64]);
    }

    #[test]
    fn test_vision_processor_multiple_tracks() {
        let processor = make_processor();
        let depth_frame = Arc::new(DepthFrame::new(ndarray::Array2::<u16>::from_elem((48, 64), 1500u16)));
        let mut tracks = ndarray::Array2::<f32>::zeros((2, 5));
        tracks[[0,0]] = 5.0; tracks[[0,1]] = 5.0; tracks[[0,2]] = 20.0; tracks[[0,3]] = 20.0; tracks[[0,4]] = 5.0;
        tracks[[1,0]] = 5.0; tracks[[1,1]] = 40.0; tracks[[1,2]] = 20.0; tracks[[1,3]] = 55.0; tracks[[1,4]] = 6.0;
        let snap = processor.process((depth_frame, &tracks, &[1.2f32, 0.9f32]));
        assert_eq!(snap.tracks.len(), 2);
        assert!(snap.tracks.contains_key(&5) && snap.tracks.contains_key(&6));
    }

    #[test]
    fn test_vision_processor_uses_upstream_smoothed_depth() {
        // Verify that the depth stored in TrackedPerson is exactly the smoothed value passed in,
        // not a value recomputed from the depth frame (parity with Python reid_tracks[:, 7]).
        let processor = make_processor();
        let depth_frame = Arc::new(DepthFrame::new(ndarray::Array2::<u16>::from_elem((48, 64), 500u16)));
        let smoothed_depth = 3.15f32;
        let snap = processor.process((depth_frame, &single_track(10.0, 10.0, 30.0, 30.0, 7.0), &[smoothed_depth]));
        let person = snap.tracks[&7];
        assert!((person.depth - f64::from(smoothed_depth)).abs() < 1e-6,
            "depth {} != smoothed {smoothed_depth}", person.depth);
    }
}
