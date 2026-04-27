//! Vision data processor: thin pass-through that packs bbox + depth per tracked person.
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
use crate::vision::processing::depth_analyzing::{DepthAnalyzer, DepthFromPercentileAvg};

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

/// Thin vision processor: extracts per-track depth and packs bbox corners; no VFH.
pub struct VisionProcessor {
    depth_analyzer: DepthFromPercentileAvg,
    /// Scratch buffer for the tab key string, reused every frame to avoid per-track allocations.
    tab_key_buf: RefCell<String>,
    /// Scratch buffer for the tab value string, reused every frame to avoid per-track allocations.
    tab_val_buf: RefCell<String>,
}

impl VisionProcessor {
    /// Build from schema (currently empty; percentile defaults are fixed).
    #[must_use]
    pub fn new(_schema: &VisionProcessorSchema) -> Self {
        let depth_analyzer = DepthFromPercentileAvg::new(0.15, 0.35)
            .expect("hardcoded depth percentile bounds are valid");
        Self {
            depth_analyzer,
            tab_key_buf: RefCell::new(String::with_capacity(40)),
            tab_val_buf: RefCell::new(String::with_capacity(8)),
        }
    }
}

impl DataProcessor<(Arc<DepthFrame>, &ndarray::Array2<f32>), VisionSnapshot> for VisionProcessor {
    /// Extract depth per track; accepts ByteTrack-native `[x1,y1,x2,y2,id]` column order.
    #[allow(clippy::cast_possible_truncation)]
    fn process(&self, payload: (Arc<DepthFrame>, &ndarray::Array2<f32>)) -> VisionSnapshot {
        let (depth_frame, tracks) = payload;

        let persons: HashMap<i32, TrackedPerson> = tracks.outer_iter().map(|row| {
            let (x1, y1, x2, y2) = (row[0], row[1], row[2], row[3]);
            let person_id = row[4] as i32;

            let camera_point = self.depth_analyzer.extract_depth(
                &depth_frame.data,
                FramePoint { x: x1 as i32, y: y1 as i32 },
                FramePoint { x: x2 as i32, y: y2 as i32 },
            );
            {
                let mut k = self.tab_key_buf.borrow_mut();
                let mut v = self.tab_val_buf.borrow_mut();
                k.clear();
                v.clear();
                let _ = write!(&mut *k, "VisionProcessor:depth_id_{person_id}");
                let _ = write!(&mut *v, "{:.3}", camera_point.depth);
                crate::logs::tab(&k, &v);
            }

            (person_id, TrackedPerson {
                person_id,
                bbox: (
                    FramePoint { x: x1 as i32, y: y1 as i32 },
                    FramePoint { x: x2 as i32, y: y2 as i32 },
                ),
                depth: camera_point.depth,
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
        let snap = processor.process((depth_frame, &tracks));
        assert!(snap.tracks.is_empty());
    }

    #[test]
    fn test_vision_processor_single_track_returns_bbox_and_depth() {
        let processor = make_processor();
        let depth_frame = Arc::new(DepthFrame::new(ndarray::Array2::<u16>::from_elem((48, 64), 2000u16)));
        let snap = processor.process((depth_frame, &single_track(20.0, 10.0, 40.0, 30.0, 1.0)));
        let person = snap.tracks[&1];
        assert_eq!(person.person_id, 1);
        assert_eq!(person.bbox.0, FramePoint { x: 20, y: 10 });
        assert_eq!(person.bbox.1, FramePoint { x: 40, y: 30 });
        assert!(person.depth > 0.0);
    }

    #[test]
    fn test_vision_processor_depth_frame_arc_into_snapshot() {
        let processor = make_processor();
        let depth_frame = Arc::new(DepthFrame::new(ndarray::Array2::<u16>::from_elem((48, 64), 1500u16)));
        let snap = processor.process((depth_frame, &single_track(5.0, 5.0, 20.0, 20.0, 2.0)));
        assert_eq!(snap.depth_frame.data.shape(), &[48, 64]);
    }

    #[test]
    fn test_vision_processor_multiple_tracks() {
        let processor = make_processor();
        let depth_frame = Arc::new(DepthFrame::new(ndarray::Array2::<u16>::from_elem((48, 64), 1500u16)));
        let mut tracks = ndarray::Array2::<f32>::zeros((2, 5));
        tracks[[0,0]] = 5.0; tracks[[0,1]] = 5.0; tracks[[0,2]] = 20.0; tracks[[0,3]] = 20.0; tracks[[0,4]] = 5.0;
        tracks[[1,0]] = 5.0; tracks[[1,1]] = 40.0; tracks[[1,2]] = 20.0; tracks[[1,3]] = 55.0; tracks[[1,4]] = 6.0;
        let snap = processor.process((depth_frame, &tracks));
        assert_eq!(snap.tracks.len(), 2);
        assert!(snap.tracks.contains_key(&5) && snap.tracks.contains_key(&6));
    }
}
