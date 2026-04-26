//! `ByteTrack` multi-object tracker (`per_class=False` mode, no GMC/fuse_score).

use nalgebra::{SMatrix, SVector};
use ndarray::Array2;
use pathfinding::kuhn_munkres::kuhn_munkres_min;
use pathfinding::matrix::Matrix;

/// Axis-aligned bounding box in pixel coordinates.
#[derive(Debug, Clone, Copy)]
pub struct BoundingBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

impl BoundingBox {
    #[must_use] #[inline] pub fn width(&self) -> f32 { self.x2 - self.x1 }
    #[must_use] #[inline] pub fn height(&self) -> f32 { self.y2 - self.y1 }
    #[must_use] #[inline] pub fn cx(&self) -> f32 { (self.x1 + self.x2) * 0.5 }
    #[must_use] #[inline] pub fn cy(&self) -> f32 { (self.y1 + self.y2) * 0.5 }
    /// Aspect ratio (width / height), clamped away from zero.
    #[must_use] #[inline]
    pub fn aspect(&self) -> f32 { self.width() / self.height().max(1e-6) }
}

/// `IoU` distance between two boxes: `1.0 - IoU`.
#[allow(clippy::similar_names)]
fn iou_distance(a: &BoundingBox, b: &BoundingBox) -> f32 {
    let inter_x1 = a.x1.max(b.x1);
    let inter_y1 = a.y1.max(b.y1);
    let inter_x2 = a.x2.min(b.x2);
    let inter_y2 = a.y2.min(b.y2);
    let inter = ((inter_x2 - inter_x1).max(0.0)) * ((inter_y2 - inter_y1).max(0.0));
    let union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    if union <= 0.0 { 1.0 } else { 1.0 - inter / union }
}

/// Bounding-box Kalman filter in XYAH space.
/// State: `[cx, cy, a, h, vcx, vcy, va, vh]`; observation: `[cx, cy, a, h]`.
#[derive(Debug, Clone)]
pub struct KalmanFilter {
    /// Mean state estimate (8-vector).
    pub mean: SVector<f64, 8>,
    /// Covariance of state estimate (8×8).
    pub covariance: SMatrix<f64, 8, 8>,
}

const STD_WEIGHT_POS: f64 = 1.0 / 20.0;
const STD_WEIGHT_VEL: f64 = 1.0 / 160.0;

fn motion_matrix() -> SMatrix<f64, 8, 8> {
    let mut f = SMatrix::<f64, 8, 8>::identity();
    for i in 0..4 { f[(i, i + 4)] = 1.0; }
    f
}

fn observation_matrix() -> SMatrix<f64, 4, 8> {
    let mut h = SMatrix::<f64, 4, 8>::zeros();
    for i in 0..4 { h[(i, i)] = 1.0; }
    h
}

/// Build a diagonal matrix from an 8-element std-dev array (squared → variance).
fn diag8(stds: &[f64; 8]) -> SMatrix<f64, 8, 8> {
    let mut m = SMatrix::<f64, 8, 8>::zeros();
    for (i, &s) in stds.iter().enumerate() { m[(i, i)] = s * s; }
    m
}

/// Build a diagonal 4×4 matrix from a std-dev array.
fn diag4(stds: &[f64; 4]) -> SMatrix<f64, 4, 4> {
    let mut m = SMatrix::<f64, 4, 4>::zeros();
    for (i, &s) in stds.iter().enumerate() { m[(i, i)] = s * s; }
    m
}

impl KalmanFilter {
    /// Initialise from a measurement `[cx, cy, a, h]`.
    #[must_use]
    pub fn initiate(meas: &SVector<f64, 4>) -> Self {
        let h = meas[3];
        let mean = SVector::<f64, 8>::from_column_slice(&[
            meas[0], meas[1], meas[2], meas[3], 0.0, 0.0, 0.0, 0.0,
        ]);
        let cov = diag8(&[
            2.0 * STD_WEIGHT_POS * h, 2.0 * STD_WEIGHT_POS * h, 1e-2,
            2.0 * STD_WEIGHT_POS * h,
            10.0 * STD_WEIGHT_VEL * h, 10.0 * STD_WEIGHT_VEL * h, 1e-5,
            10.0 * STD_WEIGHT_VEL * h,
        ]);
        KalmanFilter { mean, covariance: cov }
    }

    /// Prediction step: advance state one time step.
    pub fn predict(&mut self) {
        let h = self.mean[3].abs().max(1.0);
        let f = motion_matrix();
        let q = {
            let mut m = SMatrix::<f64, 8, 8>::zeros();
            let sp = [STD_WEIGHT_POS * h, STD_WEIGHT_POS * h, 1e-2, STD_WEIGHT_POS * h];
            let sv = [STD_WEIGHT_VEL * h, STD_WEIGHT_VEL * h, 1e-5, STD_WEIGHT_VEL * h];
            for i in 0..4 {
                m[(i, i)] = sp[i] * sp[i];
                m[(i + 4, i + 4)] = sv[i] * sv[i];
            }
            m
        };
        self.mean = f * self.mean;
        self.covariance = f * self.covariance * f.transpose() + q;
    }

    fn project(&self) -> (SVector<f64, 4>, SMatrix<f64, 4, 4>) {
        let h_obs = observation_matrix();
        let h = self.mean[3].abs().max(1.0);
        let r = diag4(&[STD_WEIGHT_POS * h, STD_WEIGHT_POS * h, 1e-1, STD_WEIGHT_POS * h]);
        (h_obs * self.mean, h_obs * self.covariance * h_obs.transpose() + r)
    }

    /// Update step: correct state with measurement `[cx, cy, a, h]`.
    ///
    /// # Panics
    /// Panics if projected covariance is not positive-definite.
    pub fn update(&mut self, meas: &SVector<f64, 4>) {
        let h_obs = observation_matrix();
        let (proj_mean, proj_cov) = self.project();
        let cross: SMatrix<f64, 8, 4> = self.covariance * h_obs.transpose();
        let chol = proj_cov.cholesky().expect("Kalman: proj_cov not positive-definite");
        let kalman_gain: SMatrix<f64, 8, 4> = chol.solve(&cross.transpose()).transpose();
        self.mean += kalman_gain * (meas - proj_mean);
        self.covariance -= kalman_gain * proj_cov * kalman_gain.transpose();
    }

    /// Convert state to a `BoundingBox`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn to_bbox(&self) -> BoundingBox {
        let cx = self.mean[0] as f32;
        let cy = self.mean[1] as f32;
        let w = self.mean[2] as f32 * self.mean[3] as f32;
        let h = self.mean[3] as f32;
        BoundingBox { x1: cx - w / 2.0, y1: cy - h / 2.0, x2: cx + w / 2.0, y2: cy + h / 2.0 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TrackState { Tentative, Confirmed, Lost, Removed }

#[derive(Debug, Clone)]
pub struct Track {
    pub id: i32,
    pub state: TrackState,
    pub kalman: KalmanFilter,
    pub last_box: BoundingBox,
    pub score: f32,
    pub class_id: f32,
    pub frames_since_update: u32,
    pub hits: u32,
    pub age: u32,
}

impl Track {
    fn new(id: i32, bbox: BoundingBox, score: f32, class_id: f32) -> Self {
        let kalman = KalmanFilter::initiate(&bbox_to_xyah(&bbox));
        Track { id, state: TrackState::Tentative, kalman, last_box: bbox,
                score, class_id, frames_since_update: 0, hits: 1, age: 1 }
    }

    fn predict(&mut self) {
        if self.state == TrackState::Lost {
            for i in 4..8 { self.kalman.mean[i] = 0.0; }
        }
        self.kalman.predict();
        self.last_box = self.kalman.to_bbox();
        self.age += 1;
        self.frames_since_update += 1;
    }

    fn update_matched(&mut self, bbox: BoundingBox, score: f32, class_id: f32) {
        self.kalman.update(&bbox_to_xyah(&bbox));
        self.last_box = self.kalman.to_bbox();
        self.score = score;
        self.class_id = class_id;
        self.hits += 1;
        self.frames_since_update = 0;
        self.state = TrackState::Confirmed;
    }
}

/// Convert `BoundingBox` to XYAH measurement `[cx, cy, aspect, height]`.
fn bbox_to_xyah(b: &BoundingBox) -> SVector<f64, 4> {
    let h = f64::from(b.height());
    SVector::<f64, 4>::new(f64::from(b.cx()), f64::from(b.cy()), f64::from(b.width()) / h.max(1e-6), h)
}

const SCALE: f64 = 1_000_000.0;
const BLOCKED: i64 = i64::MAX / 4;

/// Hungarian assignment on IoU distance matrix.
/// Returns `(matches, unmatched_tracks, unmatched_detections)`.
fn linear_assignment(
    tracks: &[&Track],
    dets: &[BoundingBox],
    thresh: f32,
) -> (Vec<(usize, usize)>, Vec<usize>, Vec<usize>) {
    let (n_tracks, n_dets) = (tracks.len(), dets.len());
    if n_tracks == 0 || n_dets == 0 {
        return (vec![], (0..n_tracks).collect(), (0..n_dets).collect());
    }

    let transposed = n_tracks > n_dets;
    let (n_rows, n_cols) = if transposed { (n_dets, n_tracks) } else { (n_tracks, n_dets) };

    #[allow(clippy::cast_possible_truncation)]
    let cost_fn = |(r, c): (usize, usize)| -> i64 {
        let (ti, di) = if transposed { (c, r) } else { (r, c) };
        let dist = iou_distance(&tracks[ti].last_box, &dets[di]);
        if dist <= thresh { (f64::from(dist) * SCALE) as i64 } else { BLOCKED }
    };

    let matrix = Matrix::from_fn(n_rows, n_cols, cost_fn);
    if !(0..n_rows).any(|r| (0..n_cols).any(|c| matrix[(r, c)] < BLOCKED)) {
        return (vec![], (0..n_tracks).collect(), (0..n_dets).collect());
    }

    let (_total, assignments) = kuhn_munkres_min(&matrix);
    let mut matched_tracks = std::collections::HashSet::new();
    let mut matched_dets = std::collections::HashSet::new();
    let mut matches = vec![];

    for row in 0..n_rows {
        let col = assignments[row];
        let (ti, di) = if transposed { (col, row) } else { (row, col) };
        if matrix[(row, col)] < BLOCKED {
            matches.push((ti, di));
            matched_tracks.insert(ti);
            matched_dets.insert(di);
        }
    }

    let unmatched_tracks = (0..n_tracks).filter(|i| !matched_tracks.contains(i)).collect();
    let unmatched_dets = (0..n_dets).filter(|i| !matched_dets.contains(i)).collect();
    (matches, unmatched_tracks, unmatched_dets)
}

/// `ByteTrack` multi-object tracker.
pub struct ByteTrack {
    tracks: Vec<Track>,
    next_track_id: i32,
    track_buffer: u32,
    match_thresh_high: f32,
    match_thresh_low: f32,
    new_track_thresh: f32,
    track_high_thresh: f32,
    track_low_thresh: f32,
    frame_id: u64,
}

impl ByteTrack {
    /// Create a tracker; `track_buffer` = frames a track may be lost before removal.
    #[must_use]
    pub fn new(track_buffer: u32) -> Self {
        ByteTrack {
            tracks: Vec::new(),
            next_track_id: 1,
            track_buffer,
            match_thresh_high: 0.8,
            match_thresh_low: 0.5,
            new_track_thresh: 0.6,
            track_high_thresh: 0.6,
            track_low_thresh: 0.1,
            frame_id: 0,
        }
    }

    /// Advance the tracker by one frame.
    ///
    /// `detections` shape: `(N, 6)` — `[x1, y1, x2, y2, score, class_id]`.
    /// Returns confirmed tracks `(M, 7)` — `[x1, y1, x2, y2, track_id, score, class_id]`.
    pub fn update(&mut self, detections: &Array2<f32>) -> Array2<f32> {
        self.frame_id += 1;

        let mut high_dets: Vec<(BoundingBox, f32, f32)> = vec![];
        let mut low_dets: Vec<(BoundingBox, f32, f32)> = vec![];
        for row in detections.rows() {
            let score = row[4];
            if score < self.track_low_thresh { continue; }
            let bbox = BoundingBox { x1: row[0], y1: row[1], x2: row[2], y2: row[3] };
            if score >= self.track_high_thresh { high_dets.push((bbox, score, row[5])); }
            else { low_dets.push((bbox, score, row[5])); }
        }

        for t in &mut self.tracks { t.predict(); }

        let active_indices: Vec<usize> = self.tracks.iter().enumerate()
            .filter(|(_, t)| t.state == TrackState::Tentative || t.state == TrackState::Confirmed)
            .map(|(i, _)| i).collect();
        let lost_indices: Vec<usize> = self.tracks.iter().enumerate()
            .filter(|(_, t)| t.state == TrackState::Lost)
            .map(|(i, _)| i).collect();

        let pool_indices: Vec<usize> = active_indices.iter().chain(lost_indices.iter()).copied().collect();
        let pool_refs: Vec<&Track> = pool_indices.iter().map(|i| &self.tracks[*i]).collect();

        // Stage 1: high-score detections → full track pool.
        let high_boxes: Vec<BoundingBox> = high_dets.iter().map(|(b, _, _)| *b).collect();
        let (matches1, u_pool, u_high) = linear_assignment(&pool_refs, &high_boxes, self.match_thresh_high);

        let mut matched_track_flags = vec![false; pool_indices.len()];
        for (pi, di) in &matches1 {
            let ti = pool_indices[*pi];
            let (bbox, score, cls) = high_dets[*di];
            self.tracks[ti].update_matched(bbox, score, cls);
            matched_track_flags[*pi] = true;
        }

        // Stage 2: low-score detections → unmatched active tracks only.
        let u_active_unmatched: Vec<usize> = u_pool.iter()
            .filter(|&&pi| {
                let s = self.tracks[pool_indices[pi]].state;
                s == TrackState::Confirmed || s == TrackState::Tentative
            })
            .copied().collect();

        let second_refs: Vec<&Track> = u_active_unmatched.iter()
            .map(|&pi| &self.tracks[pool_indices[pi]]).collect();
        let low_boxes: Vec<BoundingBox> = low_dets.iter().map(|(b, _, _)| *b).collect();
        let (matches2, u_active2, _u_low) = linear_assignment(&second_refs, &low_boxes, self.match_thresh_low);

        for (si, di) in &matches2 {
            let pi = u_active_unmatched[*si];
            let ti = pool_indices[pi];
            let (bbox, score, cls) = low_dets[*di];
            self.tracks[ti].update_matched(bbox, score, cls);
            matched_track_flags[pi] = true;
        }

        // Active tracks unmatched in both stages → Lost.
        for &pi in &u_pool {
            let ti = pool_indices[pi];
            let is_in_second = u_active_unmatched.contains(&pi);
            if !is_in_second { continue; }
            let in_second_unmatched = u_active2.iter().any(|&si| u_active_unmatched[si] == pi);
            if in_second_unmatched && self.tracks[ti].state != TrackState::Lost {
                self.tracks[ti].state = TrackState::Lost;
            }
        }
        for &pi in &u_pool {
            let ti = pool_indices[pi];
            if matches!(self.tracks[ti].state, TrackState::Tentative | TrackState::Confirmed) {
                self.tracks[ti].state = TrackState::Lost;
            }
        }

        // Stage 3: unmatched high-score detections → new tracks.
        for &di in &u_high {
            let (bbox, score, cls) = high_dets[di];
            if score < self.new_track_thresh { continue; }
            let id = self.next_track_id;
            self.next_track_id += 1;
            self.tracks.push(Track::new(id, bbox, score, cls));
        }

        // Stage 4: remove stale lost tracks.
        for t in &mut self.tracks {
            if t.state == TrackState::Lost && t.frames_since_update > self.track_buffer {
                t.state = TrackState::Removed;
            }
        }
        self.tracks.retain(|t| t.state != TrackState::Removed);

        let confirmed: Vec<&Track> = self.tracks.iter()
            .filter(|t| t.state == TrackState::Confirmed).collect();
        let n = confirmed.len();
        let mut out = Array2::<f32>::zeros((n, 7));
        #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
        for (i, t) in confirmed.iter().enumerate() {
            out[[i, 0]] = t.last_box.x1;
            out[[i, 1]] = t.last_box.y1;
            out[[i, 2]] = t.last_box.x2;
            out[[i, 3]] = t.last_box.y2;
            out[[i, 4]] = t.id as f32;
            out[[i, 5]] = t.score;
            out[[i, 6]] = t.class_id;
        }
        out
    }

    /// Access the current track list.
    #[must_use]
    pub fn tracks(&self) -> &[Track] { &self.tracks }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn det(x1: f32, y1: f32, x2: f32, y2: f32, score: f32) -> Array2<f32> {
        array![[x1, y1, x2, y2, score, 0.0]]
    }

    #[test]
    fn test_new_detection_creates_tentative_track() {
        let mut tracker = ByteTrack::new(30);
        tracker.update(&det(100.0, 100.0, 200.0, 200.0, 0.9));
        assert_eq!(tracker.tracks().len(), 1);
        assert_eq!(tracker.tracks()[0].state, TrackState::Tentative);
    }

    #[test]
    fn test_same_detection_across_frames_confirms_track() {
        let mut tracker = ByteTrack::new(30);
        let dets = det(100.0, 100.0, 200.0, 200.0, 0.9);
        for _ in 0..3 { tracker.update(&dets); }
        assert!(tracker.tracks().iter().any(|t| t.state == TrackState::Confirmed));
    }

    #[test]
    fn test_missing_detection_marks_track_lost_then_removed() {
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
