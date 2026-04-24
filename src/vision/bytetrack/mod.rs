//! `ByteTrack` multi-object tracker (`per_class=False` mode).
//!
//! Hand-ported from the `ByteTrack` paper algorithm and the `Ultralytics`/`boxmot`
//! reference implementation.  Implements:
//!   - Kalman filter on XYAH state (`x_center`, `y_center`, `aspect_ratio`, height, velocities).
//!   - Two-stage Hungarian association (high-score → all tracks, low-score → tracked-only).
//!   - Track lifecycle: Tentative → Confirmed → Lost → Removed.
//!
//! Simplifications vs. full `boxmot` `ByteTrack`:
//!   - `per_class=True` not implemented (class IDs are passed through but ignored during matching).
//!   - Camera-motion compensation (GMC) not implemented.
//!   - `fuse_score` not implemented.
//!   - Duplicate-track removal based on `IoU` overlap not implemented (simple enough cases don't need it).

use nalgebra::{SMatrix, SVector};
use ndarray::Array2;
use pathfinding::kuhn_munkres::kuhn_munkres_min;
use pathfinding::matrix::Matrix;

// ── Types ─────────────────────────────────────────────────────────────────────

/// Axis-aligned bounding box in pixel coordinates.
#[derive(Debug, Clone, Copy)]
pub struct BoundingBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

impl BoundingBox {
    /// Width of the box.
    #[must_use]
    #[inline]
    pub fn width(&self) -> f32 {
        self.x2 - self.x1
    }

    /// Height of the box.
    #[must_use]
    #[inline]
    pub fn height(&self) -> f32 {
        self.y2 - self.y1
    }

    /// Centre-x.
    #[must_use]
    #[inline]
    pub fn cx(&self) -> f32 {
        (self.x1 + self.x2) * 0.5
    }

    /// Centre-y.
    #[must_use]
    #[inline]
    pub fn cy(&self) -> f32 {
        (self.y1 + self.y2) * 0.5
    }

    /// Aspect ratio (width / height).  Clamped away from zero.
    #[must_use]
    #[inline]
    pub fn aspect(&self) -> f32 {
        let h = self.height().max(1e-6);
        self.width() / h
    }
}

/// `IoU` distance between two boxes: `1.0 - IoU`.
#[allow(clippy::similar_names)] // inter_x1/inter_y1/inter_x2/inter_y2 are standard IoU variable names
fn iou_distance(a: &BoundingBox, b: &BoundingBox) -> f32 {
    let inter_x1 = a.x1.max(b.x1);
    let inter_y1 = a.y1.max(b.y1);
    let inter_x2 = a.x2.min(b.x2);
    let inter_y2 = a.y2.min(b.y2);
    let inter_w = (inter_x2 - inter_x1).max(0.0);
    let inter_h = (inter_y2 - inter_y1).max(0.0);
    let inter = inter_w * inter_h;
    let area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    let area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    let union = area_a + area_b - inter;
    if union <= 0.0 {
        1.0
    } else {
        1.0 - inter / union
    }
}

// ── Kalman filter ─────────────────────────────────────────────────────────────

/// Bounding-box Kalman filter in XYAH space.
///
/// State vector: `[cx, cy, a, h, vcx, vcy, va, vh]`  (8-dimensional)
/// Observation:  `[cx, cy, a, h]`                     (4-dimensional)
///
/// Noise weights from the `ByteTrack` / `Ultralytics` reference:
///   `std_weight_position` = 1/20
///   `std_weight_velocity` = 1/160
#[derive(Debug, Clone)]
pub struct KalmanFilter {
    /// Mean state estimate (8-vector).
    pub mean: SVector<f64, 8>,
    /// Covariance of state estimate (8×8 matrix).
    pub covariance: SMatrix<f64, 8, 8>,
}

const STD_WEIGHT_POS: f64 = 1.0 / 20.0;
const STD_WEIGHT_VEL: f64 = 1.0 / 160.0;

/// Build the constant-velocity motion matrix F (8×8).
///
/// F = I₈ with identity block plus dt=1 off-diagonal for (pos, vel) coupling:
///   `x_{k+1}` = `x_k` + `vx_k`  etc.
fn motion_matrix() -> SMatrix<f64, 8, 8> {
    let mut f = SMatrix::<f64, 8, 8>::identity();
    // Upper-right 4×4 block: position += velocity * dt (dt=1)
    f[(0, 4)] = 1.0;
    f[(1, 5)] = 1.0;
    f[(2, 6)] = 1.0;
    f[(3, 7)] = 1.0;
    f
}

/// Build the observation matrix H (4×8): H = [I₄ | 0₄].
fn observation_matrix() -> SMatrix<f64, 4, 8> {
    let mut h = SMatrix::<f64, 4, 8>::zeros();
    h[(0, 0)] = 1.0;
    h[(1, 1)] = 1.0;
    h[(2, 2)] = 1.0;
    h[(3, 3)] = 1.0;
    h
}

impl KalmanFilter {
    /// Initialise a new filter from a measurement `[cx, cy, a, h]`.
    #[must_use]
    pub fn initiate(meas: &SVector<f64, 4>) -> Self {
        let h = meas[3]; // height for noise scaling

        let state_mean = SVector::<f64, 8>::from_column_slice(&[
            meas[0], meas[1], meas[2], meas[3], 0.0, 0.0, 0.0, 0.0,
        ]);

        // Initial covariance — generous uncertainty on positions and velocities.
        let std_arr = [
            2.0 * STD_WEIGHT_POS * h,
            2.0 * STD_WEIGHT_POS * h,
            1e-2,
            2.0 * STD_WEIGHT_POS * h,
            10.0 * STD_WEIGHT_VEL * h,
            10.0 * STD_WEIGHT_VEL * h,
            1e-5,
            10.0 * STD_WEIGHT_VEL * h,
        ];

        let mut cov = SMatrix::<f64, 8, 8>::zeros();
        for i in 0..8 {
            cov[(i, i)] = std_arr[i] * std_arr[i];
        }

        KalmanFilter { mean: state_mean, covariance: cov }
    }

    /// Prediction step: advance state by one time step.
    pub fn predict(&mut self) {
        let h = self.mean[3].abs().max(1.0); // guard against zero height
        let f = motion_matrix();

        let std_pos = [
            STD_WEIGHT_POS * h,
            STD_WEIGHT_POS * h,
            1e-2,
            STD_WEIGHT_POS * h,
        ];
        let std_vel = [
            STD_WEIGHT_VEL * h,
            STD_WEIGHT_VEL * h,
            1e-5,
            STD_WEIGHT_VEL * h,
        ];

        let mut q = SMatrix::<f64, 8, 8>::zeros();
        for i in 0..4 {
            q[(i, i)] = std_pos[i] * std_pos[i];
            q[(i + 4, i + 4)] = std_vel[i] * std_vel[i];
        }

        self.mean = f * self.mean;
        self.covariance = f * self.covariance * f.transpose() + q;
    }

    /// Project state into measurement space: returns `(projected_mean, projected_cov)`.
    fn project(&self) -> (SVector<f64, 4>, SMatrix<f64, 4, 4>) {
        let h_obs = observation_matrix();
        let h = self.mean[3].abs().max(1.0);

        let std_arr = [
            STD_WEIGHT_POS * h,
            STD_WEIGHT_POS * h,
            1e-1,
            STD_WEIGHT_POS * h,
        ];
        let mut r = SMatrix::<f64, 4, 4>::zeros();
        for i in 0..4 {
            r[(i, i)] = std_arr[i] * std_arr[i];
        }

        let proj_mean = h_obs * self.mean;
        let proj_cov = h_obs * self.covariance * h_obs.transpose() + r;
        (proj_mean, proj_cov)
    }

    /// Update step: correct state with a new measurement `[cx, cy, a, h]`.
    ///
    /// # Panics
    /// Panics if the projected covariance is not positive-definite (Cholesky fails).
    pub fn update(&mut self, meas: &SVector<f64, 4>) {
        let h_obs = observation_matrix();
        let (proj_mean, proj_cov) = self.project();

        // Kalman gain K = P * H^T * S^{-1}  where S = proj_cov
        // Cross-covariance: P * H^T  (8×4)
        let cross: SMatrix<f64, 8, 4> = self.covariance * h_obs.transpose();

        // Solve S * K^T = cross^T  →  K = (S^{-1} * cross^T)^T
        // Use Cholesky for numerical stability (S is symmetric positive-definite).
        let chol = proj_cov.cholesky().expect("Kalman: proj_cov not positive-definite");
        // chol.solve(B) solves L * L^T * X = B
        let kt: SMatrix<f64, 4, 8> = chol.solve(&cross.transpose()); // 4×8
        let kalman_gain: SMatrix<f64, 8, 4> = kt.transpose(); // 8×4

        let innovation = meas - proj_mean;
        self.mean += kalman_gain * innovation;
        self.covariance -= kalman_gain * proj_cov * kalman_gain.transpose();
    }

    /// Convert internal state to a `BoundingBox`.
    ///
    /// # Panics
    /// Panics if the projected covariance matrix is not positive-definite (Cholesky failure).
    #[must_use]
    #[allow(clippy::cast_possible_truncation)] // Kalman state is f64 precision tradeoff; f64→f32 truncation is intentional
    pub fn to_bbox(&self) -> BoundingBox {
        let cx = self.mean[0] as f32;
        let cy = self.mean[1] as f32;
        let a = self.mean[2] as f32;
        let h = self.mean[3] as f32;
        let w = a * h;
        BoundingBox {
            x1: cx - w / 2.0,
            y1: cy - h / 2.0,
            x2: cx + w / 2.0,
            y2: cy + h / 2.0,
        }
    }
}

// ── Track ─────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TrackState {
    Tentative,
    Confirmed,
    Lost,
    Removed,
}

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
        let meas = bbox_to_xyah(&bbox);
        let kalman = KalmanFilter::initiate(&meas);
        Track {
            id,
            state: TrackState::Tentative,
            kalman,
            last_box: bbox,
            score,
            class_id,
            frames_since_update: 0,
            hits: 1,
            age: 1,
        }
    }

    /// Advance Kalman filter one step (called before association).
    fn predict(&mut self) {
        if self.state == TrackState::Lost {
            // Zero out velocity component in mean to avoid drift when lost.
            self.kalman.mean[4] = 0.0;
            self.kalman.mean[5] = 0.0;
            self.kalman.mean[6] = 0.0;
            self.kalman.mean[7] = 0.0;
        }
        self.kalman.predict();
        self.last_box = self.kalman.to_bbox();
        self.age += 1;
        self.frames_since_update += 1;
    }

    /// Update track with a matched detection.
    fn update_matched(&mut self, bbox: BoundingBox, score: f32, class_id: f32) {
        let meas = bbox_to_xyah(&bbox);
        self.kalman.update(&meas);
        self.last_box = self.kalman.to_bbox();
        self.score = score;
        self.class_id = class_id;
        self.hits += 1;
        self.frames_since_update = 0;
        self.state = TrackState::Confirmed;
    }
}

/// Convert a `BoundingBox` to XYAH measurement vector `[cx, cy, aspect, height]`.
fn bbox_to_xyah(b: &BoundingBox) -> SVector<f64, 4> {
    let h = f64::from(b.height());
    let h_safe = h.max(1e-6);
    SVector::<f64, 4>::new(f64::from(b.cx()), f64::from(b.cy()), f64::from(b.width()) / h_safe, h)
}

// ── Hungarian assignment ──────────────────────────────────────────────────────

const SCALE: f64 = 1_000_000.0;
const BLOCKED: i64 = i64::MAX / 4;

/// Run Hungarian assignment on an `IoU` distance matrix.
///
/// Returns `(matches, unmatched_tracks, unmatched_detections)` where:
///   - `matches` = `Vec<(track_idx, det_idx)>`
///   - `unmatched_*` = indices into the respective input slices.
fn linear_assignment(
    tracks: &[&Track],
    dets: &[BoundingBox],
    thresh: f32,
) -> (Vec<(usize, usize)>, Vec<usize>, Vec<usize>) {
    let n_tracks = tracks.len();
    let n_dets = dets.len();

    if n_tracks == 0 || n_dets == 0 {
        return (
            vec![],
            (0..n_tracks).collect(),
            (0..n_dets).collect(),
        );
    }

    // Build cost matrix: rows = tracks, cols = detections.
    // kuhn_munkres_min requires rows ≤ cols; handle transpose if needed.
    let transposed = n_tracks > n_dets;
    let (n_rows, n_cols) = if transposed {
        (n_dets, n_tracks)
    } else {
        (n_tracks, n_dets)
    };

    #[allow(clippy::cast_possible_truncation)] // IoU distance ∈ [0,1] × SCALE = [0, 1_000_000], fits in i64
    let cost_fn = |(r, c): (usize, usize)| -> i64 {
        let (ti, di) = if transposed { (c, r) } else { (r, c) };
        let dist = iou_distance(&tracks[ti].last_box, &dets[di]);
        if dist <= thresh {
            (f64::from(dist) * SCALE) as i64
        } else {
            BLOCKED
        }
    };

    let matrix = Matrix::from_fn(n_rows, n_cols, cost_fn);

    // If no finite cell exists, everything is unmatched.
    let has_finite = (0..n_rows).any(|r| (0..n_cols).any(|c| matrix[(r, c)] < BLOCKED));
    if !has_finite {
        return (
            vec![],
            (0..n_tracks).collect(),
            (0..n_dets).collect(),
        );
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

    let unmatched_tracks: Vec<usize> = (0..n_tracks).filter(|i| !matched_tracks.contains(i)).collect();
    let unmatched_dets: Vec<usize> = (0..n_dets).filter(|i| !matched_dets.contains(i)).collect();

    (matches, unmatched_tracks, unmatched_dets)
}

// ── ByteTrack ─────────────────────────────────────────────────────────────────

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
    /// Create a new tracker.
    ///
    /// * `track_buffer` – number of frames a track may be lost before being removed.
    #[must_use]
    pub fn new(track_buffer: u32) -> Self {
        ByteTrack {
            tracks: Vec::new(),
            next_track_id: 1,
            track_buffer,
            // IoU distance thresholds for matching (distance = 1 - IoU)
            match_thresh_high: 0.8,  // ≥ ~0.2 IoU required for high-score association
            match_thresh_low: 0.5,   // ≥ 0.5 IoU required for low-score association
            new_track_thresh: 0.6,   // minimum score to start a new track
            track_high_thresh: 0.6,  // score threshold separating high / low detections
            track_low_thresh: 0.1,   // minimum score to be considered at all
            frame_id: 0,
        }
    }

    /// Advance the tracker by one frame.
    ///
    /// `detections` shape: `(N, 6)` — columns `[x1, y1, x2, y2, score, class_id]`.
    ///
    /// Returns confirmed tracks shape: `(M, 7)` — columns
    /// `[x1, y1, x2, y2, track_id, score, class_id]`.
    pub fn update(&mut self, detections: &Array2<f32>) -> Array2<f32> {
        self.frame_id += 1;

        // ── Split detections into high-score / low-score ──────────────────────
        let mut high_dets: Vec<(BoundingBox, f32, f32)> = vec![];
        let mut low_dets: Vec<(BoundingBox, f32, f32)> = vec![];

        for row in detections.rows() {
            let score = row[4];
            if score < self.track_low_thresh {
                continue;
            }
            let bbox = BoundingBox { x1: row[0], y1: row[1], x2: row[2], y2: row[3] };
            let cls = row[5];
            if score >= self.track_high_thresh {
                high_dets.push((bbox, score, cls));
            } else {
                low_dets.push((bbox, score, cls));
            }
        }

        // ── Predict all existing tracks ───────────────────────────────────────
        for t in &mut self.tracks {
            t.predict();
        }

        // Separate tracks into active (Tentative/Confirmed) and lost.
        let mut active_indices: Vec<usize> = Vec::new();
        let mut lost_indices: Vec<usize> = Vec::new();
        for (i, t) in self.tracks.iter().enumerate() {
            if t.state == TrackState::Tentative || t.state == TrackState::Confirmed {
                active_indices.push(i);
            } else if t.state == TrackState::Lost {
                lost_indices.push(i);
            }
        }

        // Pool = active + lost (matched against high-score dets first, matching Python).
        let pool_indices: Vec<usize> = active_indices
            .iter()
            .copied()
            .chain(lost_indices.iter().copied())
            .collect();
        let pool_refs: Vec<&Track> = pool_indices.iter().map(|i| &self.tracks[*i]).collect();

        // ── Step 1: High-score detections → full track pool ───────────────────
        let high_boxes: Vec<BoundingBox> = high_dets.iter().map(|(b, _, _)| *b).collect();
        let (matches1, u_pool, u_high) = linear_assignment(&pool_refs, &high_boxes, self.match_thresh_high);

        // Apply matches from step 1.
        let mut matched_track_flags: Vec<bool> = vec![false; pool_indices.len()];
        for (pi, di) in &matches1 {
            let ti = pool_indices[*pi];
            let (bbox, score, cls) = high_dets[*di];
            self.tracks[ti].update_matched(bbox, score, cls);
            matched_track_flags[*pi] = true;
        }

        // ── Step 2: Low-score detections → unmatched active tracks only ───────
        // Only tracks that are Confirmed (already tracked) and unmatched from step 1.
        let u_active_unmatched: Vec<usize> = u_pool
            .iter()
            .filter(|&&pi| {
                // pi is index into pool; check it was active (not lost)
                let ti = pool_indices[pi];
                self.tracks[ti].state == TrackState::Confirmed
                    || self.tracks[ti].state == TrackState::Tentative
            })
            .copied()
            .collect();

        let second_track_refs: Vec<&Track> = u_active_unmatched
            .iter()
            .map(|&pi| &self.tracks[pool_indices[pi]])
            .collect();
        let low_boxes: Vec<BoundingBox> = low_dets.iter().map(|(b, _, _)| *b).collect();
        let (matches2, u_active2, _u_low) = linear_assignment(&second_track_refs, &low_boxes, self.match_thresh_low);

        for (si, di) in &matches2 {
            let pi = u_active_unmatched[*si];
            let ti = pool_indices[pi];
            let (bbox, score, cls) = low_dets[*di];
            self.tracks[ti].update_matched(bbox, score, cls);
            matched_track_flags[pi] = true;
        }

        // Tracks still unmatched after both stages → Lost.
        // u_pool already holds unmatched from step 1; we now also have u_active2
        // for the subset that went into step 2.
        for &pi in &u_pool {
            let ti = pool_indices[pi];
            let is_in_second = u_active_unmatched.contains(&pi);
            if !is_in_second {
                // Was lost pool — leave state alone (will be managed below).
                continue;
            }
            // Active track, not matched in step 2.
            let in_second_and_unmatched = u_active2
                .iter()
                .any(|&si| u_active_unmatched[si] == pi);
            if in_second_and_unmatched && self.tracks[ti].state != TrackState::Lost {
                self.tracks[ti].state = TrackState::Lost;
            }
        }

        // Any pool track not matched at all → Lost.
        for &pi in &u_pool {
            let ti = pool_indices[pi];
            if self.tracks[ti].state == TrackState::Tentative
                || self.tracks[ti].state == TrackState::Confirmed
            {
                self.tracks[ti].state = TrackState::Lost;
            }
        }

        // ── Step 3: Unmatched high-score detections → new tracks ──────────────
        for &di in &u_high {
            let (bbox, score, cls) = high_dets[di];
            if score < self.new_track_thresh {
                continue;
            }
            let id = self.next_track_id;
            self.next_track_id += 1;
            self.tracks.push(Track::new(id, bbox, score, cls));
        }

        // ── Step 4: Remove stale lost tracks ──────────────────────────────────
        for t in &mut self.tracks {
            if t.state == TrackState::Lost && t.frames_since_update > self.track_buffer {
                t.state = TrackState::Removed;
            }
        }
        self.tracks.retain(|t| t.state != TrackState::Removed);

        // ── Collect output ────────────────────────────────────────────────────
        let confirmed: Vec<&Track> = self
            .tracks
            .iter()
            .filter(|t| t.state == TrackState::Confirmed)
            .collect();

        let n = confirmed.len();
        let mut out = Array2::<f32>::zeros((n, 7));
        #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)] // track IDs are small sequential integers (< 2^24), fit exactly in f32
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

    /// Access the current track list (for testing / introspection).
    #[must_use]
    pub fn tracks(&self) -> &[Track] {
        &self.tracks
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// Helper: make a detection row `[x1, y1, x2, y2, score, class_id]`.
    fn det(x1: f32, y1: f32, x2: f32, y2: f32, score: f32) -> Array2<f32> {
        array![[x1, y1, x2, y2, score, 0.0]]
    }

    // ── 1 ─────────────────────────────────────────────────────────────────────
    #[test]
    fn test_new_detection_creates_tentative_track() {
        let mut tracker = ByteTrack::new(30);
        let dets = det(100.0, 100.0, 200.0, 200.0, 0.9);

        tracker.update(&dets);

        assert_eq!(tracker.tracks().len(), 1);
        assert_eq!(tracker.tracks()[0].state, TrackState::Tentative);
    }

    // ── 2 ─────────────────────────────────────────────────────────────────────
    #[test]
    fn test_same_detection_across_frames_confirms_track() {
        let mut tracker = ByteTrack::new(30);
        let dets = det(100.0, 100.0, 200.0, 200.0, 0.9);

        tracker.update(&dets);
        tracker.update(&dets);
        tracker.update(&dets);

        // After the second update the track should be Confirmed.
        let confirmed: Vec<_> = tracker
            .tracks()
            .iter()
            .filter(|t| t.state == TrackState::Confirmed)
            .collect();
        assert!(!confirmed.is_empty(), "expected at least one Confirmed track");
    }

    // ── 3 ─────────────────────────────────────────────────────────────────────
    #[test]
    fn test_missing_detection_marks_track_lost_then_removed() {
        let track_buffer = 3u32;
        let mut tracker = ByteTrack::new(track_buffer);
        let dets = det(100.0, 100.0, 200.0, 200.0, 0.9);

        // Build up a confirmed track.
        tracker.update(&dets);
        tracker.update(&dets);

        // Feed empty detections for (track_buffer + 1) frames.
        let empty = Array2::<f32>::zeros((0, 6));
        for _ in 0..=(track_buffer + 1) {
            tracker.update(&empty);
        }

        // Track must be gone.
        assert!(
            tracker.tracks().is_empty(),
            "expected all tracks removed, got {:?}",
            tracker.tracks().iter().map(|t| t.state).collect::<Vec<_>>()
        );
    }

    // ── 4 ─────────────────────────────────────────────────────────────────────
    #[test]
    fn test_two_detections_far_apart_create_two_tracks() {
        let mut tracker = ByteTrack::new(30);

        // Two boxes with zero overlap.
        let dets = array![
            [0.0_f32, 0.0, 50.0, 50.0, 0.9, 0.0],
            [500.0, 500.0, 600.0, 600.0, 0.9, 0.0],
        ];

        tracker.update(&dets);

        assert_eq!(tracker.tracks().len(), 2, "expected 2 tracks");
        let id0 = tracker.tracks()[0].id;
        let id1 = tracker.tracks()[1].id;
        assert_ne!(id0, id1, "track IDs must be distinct");
    }

    // ── 5 ─────────────────────────────────────────────────────────────────────
    #[test]
    fn test_track_ids_are_stable_across_frames() {
        let mut tracker = ByteTrack::new(30);
        let dets = det(100.0, 100.0, 200.0, 200.0, 0.9);

        // First update creates the track (Tentative).
        tracker.update(&dets);
        let initial_id = tracker.tracks()[0].id;

        // Run 4 more frames — same box.
        for _ in 0..4 {
            tracker.update(&dets);
        }

        // The track should still be there with the same ID.
        assert_eq!(tracker.tracks().len(), 1);
        assert_eq!(tracker.tracks()[0].id, initial_id, "track ID must be stable");
        assert_eq!(tracker.tracks()[0].state, TrackState::Confirmed);
    }
}
