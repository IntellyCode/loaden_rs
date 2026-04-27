//! `ByteTrack` multi-object tracker — thin adapter over the `trackforge` crate.

use ndarray::Array2;
use trackforge::trackers::byte_track::{ByteTrack as TfByteTrack, STrack, TrackState as TfTrackState};

/// Axis-aligned bounding box in pixel coordinates.
#[derive(Debug, Clone, Copy)]
pub struct BoundingBox {
    pub x1: f32, pub y1: f32, pub x2: f32, pub y2: f32,
}

impl BoundingBox {
    #[must_use] #[inline] pub fn width(&self) -> f32 { self.x2 - self.x1 }
    #[must_use] #[inline] pub fn height(&self) -> f32 { self.y2 - self.y1 }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TrackState { Tentative, Confirmed, Lost, Removed }

#[derive(Debug, Clone)]
pub struct Track {
    pub id: i32,
    pub state: TrackState,
    pub last_box: BoundingBox,
    pub score: f32,
    pub class_id: f32,
}

fn tf_state_to_ours(s: &TfTrackState, is_activated: bool) -> TrackState {
    match s {
        TfTrackState::New if !is_activated => TrackState::Tentative,
        TfTrackState::New | TfTrackState::Tracked => TrackState::Confirmed,
        TfTrackState::Lost => TrackState::Lost,
        TfTrackState::Removed => TrackState::Removed,
    }
}

fn tlwh_to_bbox(tlwh: [f32; 4]) -> BoundingBox {
    BoundingBox { x1: tlwh[0], y1: tlwh[1], x2: tlwh[0] + tlwh[2], y2: tlwh[1] + tlwh[3] }
}

fn bbox_to_tlwh(b: &BoundingBox) -> [f32; 4] {
    [b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1]
}

fn strack_to_track(st: &STrack) -> Track {
    Track {
        id: st.track_id as i32,
        state: tf_state_to_ours(&st.state, st.is_activated),
        last_box: tlwh_to_bbox(st.tlwh),
        score: st.score,
        class_id: st.class_id as f32,
    }
}

/// `ByteTrack` multi-object tracker.
pub struct ByteTrack {
    inner: TfByteTrack,
    cached_tracks: Vec<Track>,
    /// Persistent scratch: detection tuples cleared and refilled each frame.
    dets_buf: Vec<([f32; 4], f32, i64)>,
    /// Persistent scratch: flat f32 output, taken and rebuilt each frame.
    out_buf: Vec<f32>,
}

impl ByteTrack {
    /// Create a tracker; `track_buffer` = frames a track may be lost before removal.
    #[must_use]
    pub fn new(track_buffer: u32) -> Self {
        // Mirror the hand-rolled defaults: high_thresh=0.6, match_thresh=0.8, new_track_thresh=0.6
        ByteTrack {
            inner: TfByteTrack::new(0.6, track_buffer as usize, 0.8, 0.6),
            cached_tracks: Vec::new(),
            dets_buf: Vec::new(),
            out_buf: Vec::new(),
        }
    }

    /// Advance by one frame. `detections`: `(N, 6)` — `[x1,y1,x2,y2,score,class_id]`.
    /// Returns confirmed tracks `(M, 7)` — `[x1,y1,x2,y2,track_id,score,class_id]`.
    pub fn update(&mut self, detections: &Array2<f32>) -> Array2<f32> {
        // Reuse dets_buf allocation: clear, fill, then move ownership into inner.update.
        self.dets_buf.clear();
        self.dets_buf.extend(detections.rows().into_iter().map(|r| {
            let bbox = BoundingBox { x1: r[0], y1: r[1], x2: r[2], y2: r[3] };
            (bbox_to_tlwh(&bbox), r[4], r[5] as i64)
        }));
        let active = self.inner.update(std::mem::take(&mut self.dets_buf));

        self.cached_tracks.clear();
        self.cached_tracks.extend(active.iter().map(strack_to_track));

        let n = active.len();
        // Reuse out_buf: take it, fill it, then wrap into Array2 without extra copy.
        let mut flat = std::mem::take(&mut self.out_buf);
        flat.clear();
        flat.reserve(n * 7);
        #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
        for st in &active {
            let b = tlwh_to_bbox(st.tlwh);
            flat.extend_from_slice(&[
                b.x1, b.y1, b.x2, b.y2,
                st.track_id as f32, st.score, st.class_id as f32,
            ]);
        }
        Array2::<f32>::from_shape_vec((n, 7), flat)
            .unwrap_or_else(|_| Array2::zeros((n, 7)))
    }

    #[must_use]
    pub fn tracks(&self) -> &[Track] { &self.cached_tracks }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn det(x1: f32, y1: f32, x2: f32, y2: f32, score: f32) -> Array2<f32> {
        array![[x1, y1, x2, y2, score, 0.0]]
    }

    #[test]
    fn test_same_detection_across_frames_confirms_track() {
        let mut tracker = ByteTrack::new(30);
        let dets = det(100.0, 100.0, 200.0, 200.0, 0.9);
        for _ in 0..3 { tracker.update(&dets); }
        assert!(tracker.tracks().iter().any(|t| t.state == TrackState::Confirmed));
    }

    #[test]
    fn test_missing_detection_marks_track_removed() {
        let track_buffer = 3u32;
        let mut tracker = ByteTrack::new(track_buffer);
        let dets = det(100.0, 100.0, 200.0, 200.0, 0.9);
        tracker.update(&dets);
        tracker.update(&dets);
        let empty = Array2::<f32>::zeros((0, 6));
        for _ in 0..=(track_buffer + 1) { tracker.update(&empty); }
        assert!(
            tracker.tracks().is_empty(),
            "expected all tracks removed, got {:?}",
            tracker.tracks().iter().map(|t| t.state).collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_two_detections_far_apart_create_two_tracks() {
        let mut tracker = ByteTrack::new(30);
        let dets = array![
            [0.0_f32, 0.0, 50.0, 50.0, 0.9, 0.0],
            [500.0, 500.0, 600.0, 600.0, 0.9, 0.0],
        ];
        tracker.update(&dets);
        assert_eq!(tracker.tracks().len(), 2);
        assert_ne!(tracker.tracks()[0].id, tracker.tracks()[1].id);
    }

    #[test]
    fn test_track_ids_are_stable_across_frames() {
        let mut tracker = ByteTrack::new(30);
        let dets = det(100.0, 100.0, 200.0, 200.0, 0.9);
        tracker.update(&dets);
        let initial_id = tracker.tracks()[0].id;
        for _ in 0..4 { tracker.update(&dets); }
        assert_eq!(tracker.tracks().len(), 1);
        assert_eq!(tracker.tracks()[0].id, initial_id);
        assert_eq!(tracker.tracks()[0].state, TrackState::Confirmed);
    }
}
