use ndarray::{Array1, Array2, Axis, s};
use pathfinding::kuhn_munkres::kuhn_munkres_min;
use pathfinding::matrix::Matrix;

/// Large cost sentinel used for cells that are below the similarity threshold.
/// Scaled to integer space (see cost matrix construction).
const BLOCKED: i64 = i64::MAX / 4;

/// Scale factor for converting f32 similarities to i64 costs.
const SCALE: f64 = 1_000_000.0;

/// Maintain stable person identities from embeddings.
///
/// Embeddings are expected to be L2-normalised so that inner products equal
/// cosine similarity directly.
pub struct IdentityGallery {
    similarity_threshold: f32,
    embedding_alpha: f32,
    embedding_dim: usize,
    person_embeddings: Array2<f32>,
    last_similarity: Array1<f32>,
}

impl IdentityGallery {
    /// Initialize gallery with similarity and EMA parameters.
    ///
    /// * `similarity_threshold` – minimum cosine similarity to match a
    ///   detection to a known person.
    /// * `embedding_alpha` – EMA smoothing factor applied on every match.
    /// * `embedding_dim` – dimensionality of the `ReID` embeddings (default 512
    ///   in Python; callers must supply it explicitly here).
    #[must_use]
    pub fn new(similarity_threshold: f32, embedding_alpha: f32, embedding_dim: usize) -> Self {
        Self {
            similarity_threshold,
            embedding_alpha,
            embedding_dim,
            person_embeddings: Array2::zeros((0, embedding_dim)),
            last_similarity: Array1::from(vec![]),
        }
    }

    /// Match detections to known persons, registering new ones as needed.
    ///
    /// `embeddings` has shape `(embedding_dim, N_detections)` and must be
    /// L2-normalised.  Returns a `Vec<usize>` of person ids in detection order.
    ///
    /// # Panics
    /// Panics if `ndarray::concatenate` fails while extending `person_embeddings`.
    pub fn find(&mut self, embeddings: &Array2<f32>) -> Vec<usize> {
        let n_detections = embeddings.ncols();
        let mut ids: Vec<Option<usize>> = vec![None; n_detections];

        let n_persons = self.person_embeddings.nrows();
        if n_persons > 0 {
            // similarity shape: (n_persons, n_detections)
            let similarity = self.person_embeddings.dot(embeddings);

            // Build integer cost matrix.  Rows = persons, cols = detections.
            // Kuhn-Munkres requires rows <= cols, so if n_persons > n_detections
            // we transpose: we assign each detection to a person (or dummy).
            // We handle both orientations below.
            let n_rows = n_persons;
            let n_cols = n_detections;

            // We need rows <= cols for kuhn_munkres_min.  When there are more
            // persons than detections we still need to run assignment on the
            // (detections x persons) transpose so that every detection is
            // assigned.  However the standard contract is:
            //   rows = workers (persons), cols = jobs (detections)
            // and every row gets exactly one column assigned.
            // When n_persons <= n_detections this works directly.
            // When n_persons > n_detections we transpose the matrix (swap the
            // role of rows and cols) and re-map the result back.

            let transposed = n_rows > n_cols;
            let (mat_rows, mat_cols) = if transposed {
                (n_cols, n_rows) // detections × persons
            } else {
                (n_rows, n_cols) // persons × detections
            };

            #[allow(clippy::cast_possible_truncation)] // sim ∈ [-1,1] × SCALE = [-1_000_000, 1_000_000]; fits in i64
            let cost_fn = |(r, c): (usize, usize)| -> i64 {
                let (person, det) = if transposed { (c, r) } else { (r, c) };
                let sim = similarity[(person, det)];
                if sim >= self.similarity_threshold {
                    // Negate: we want min-cost = max-similarity.
                    (-f64::from(sim) * SCALE) as i64
                } else {
                    BLOCKED
                }
            };

            let matrix = Matrix::from_fn(mat_rows, mat_cols, cost_fn);

            // Only run Hungarian if at least one finite cell exists.
            let has_finite = (0..mat_rows)
                .any(|r| (0..mat_cols).any(|c| matrix[(r, c)] < BLOCKED));

            if has_finite {
                let (_total, assignments) = kuhn_munkres_min(&matrix);
                // `assignments[row]` = the column assigned to that row.
                for row in 0..mat_rows {
                    let col = assignments[row];
                    let (person, det) = if transposed { (col, row) } else { (row, col) };
                    let cost = matrix[(row, col)];
                    if cost < BLOCKED {
                        // Valid match: update EMA and record.
                        let emb_col = embeddings.column(det);
                        let mut person_row = self.person_embeddings.row_mut(person);
                        let diff: Array1<f32> = &emb_col - &person_row;
                        person_row += &(self.embedding_alpha * diff);
                        self.last_similarity[person] = similarity[(person, det)];
                        ids[det] = Some(person);
                    }
                }
            }
        }

        // Register new persons for unmatched detections.
        let mut new_rows: Vec<Array1<f32>> = Vec::new();
        for (det, id) in ids.iter_mut().enumerate() {
            if id.is_none() {
                let person_id = n_persons + new_rows.len();
                *id = Some(person_id);
                new_rows.push(embeddings.column(det).to_owned());
            }
        }

        if !new_rows.is_empty() {
            // Append new person rows to person_embeddings.
            let new_count = new_rows.len();
            let new_array = Array2::from_shape_fn((new_count, self.embedding_dim), |(i, j)| {
                new_rows[i][j]
            });
            let updated = ndarray::concatenate(
                Axis(0),
                &[self.person_embeddings.view(), new_array.view()],
            )
            .expect("concatenate person_embeddings failed");
            self.person_embeddings = updated;

            // Append NaN for each new person.
            let nan_vec: Vec<f32> = vec![f32::NAN; new_count];
            let old_len = self.last_similarity.len();
            let mut new_sim = Array1::from(vec![0f32; old_len + new_count]);
            new_sim.slice_mut(s![..old_len]).assign(&self.last_similarity);
            for i in 0..new_count {
                new_sim[old_len + i] = f32::NAN;
            }
            self.last_similarity = new_sim;
            let _ = nan_vec; // suppress unused warning
        }

        ids.into_iter().map(|id| id.unwrap()).collect()
    }

    /// Update one or more known persons' embeddings via EMA.
    ///
    /// `person_ids` — slice of row indices into the gallery.
    /// `embeddings` — shape `(embedding_dim, N)` where `N == person_ids.len()`.
    pub fn update(&mut self, person_ids: &[usize], embeddings: &Array2<f32>) {
        for (k, &person_id) in person_ids.iter().enumerate() {
            let emb_col = embeddings.column(k);
            let mut person_row = self.person_embeddings.row_mut(person_id);
            let diff: Array1<f32> = &emb_col - &person_row;
            person_row += &(self.embedding_alpha * diff);
        }
    }

    /// Last matched cosine similarity per person.  `NaN` for newly-registered persons.
    ///
    /// # Panics
    /// Panics if concatenating person embeddings fails (invalid array shapes).
    #[must_use]
    pub fn last_similarity(&self) -> &Array1<f32> {
        &self.last_similarity
    }

    /// Return the number of known persons.
    #[must_use]
    pub fn person_count(&self) -> usize {
        self.person_embeddings.nrows()
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;


    const DIM: usize = 512;

    /// Return the first standard basis vector `e_i` as a (`DIM`,) unit vector.
    fn basis(i: usize) -> Array1<f32> {
        let mut v = Array1::zeros(DIM);
        v[i] = 1.0;
        v
    }

    /// L2-normalise a 1-D array in-place and return it.
    fn l2_normalize(mut v: Array1<f32>) -> Array1<f32> {
        let norm = v.dot(&v).sqrt();
        if norm > 0.0 {
            v /= norm;
        }
        v
    }

    /// Wrap a (DIM,) embedding as a (DIM, 1) column matrix for `find`.
    fn col(v: &Array1<f32>) -> Array2<f32> {
        v.view().insert_axis(Axis(1)).to_owned()
    }

    fn make_e0() -> Array1<f32> {
        basis(0) // already unit
    }

    fn make_e1() -> Array1<f32> {
        basis(1) // already unit
    }

    fn make_similar_to_e0() -> Array1<f32> {
        // [1.0, 0.01, 0.0, …] normalised
        let mut v = Array1::zeros(DIM);
        v[0] = 1.0_f32;
        v[1] = 0.01_f32;
        l2_normalize(v)
    }

    fn make_similar_to_e0_b() -> Array1<f32> {
        // [0.99, 0.1, 0.0, …] normalised
        let mut v = Array1::zeros(DIM);
        v[0] = 0.99_f32;
        v[1] = 0.1_f32;
        l2_normalize(v)
    }

    // ── 1 ────────────────────────────────────────────────────────────────────
    #[test]
    fn test_gallery_find_creates_new_person() {
        let mut gallery = IdentityGallery::new(0.6, 0.2, DIM);

        let person_ids = gallery.find(&col(&make_e0()));

        assert_eq!(person_ids, vec![0]);
        assert_eq!(gallery.person_count(), 1);
    }

    // ── 2 ────────────────────────────────────────────────────────────────────
    #[test]
    fn test_gallery_find_same_embedding_returns_same_person() {
        let mut gallery = IdentityGallery::new(0.6, 0.2, DIM);
        let e0 = make_e0();

        let first = gallery.find(&col(&e0))[0];
        let second = gallery.find(&col(&e0))[0];

        assert_eq!(first, second);
    }

    // ── 3 ────────────────────────────────────────────────────────────────────
    #[test]
    fn test_gallery_find_different_embeddings_create_different_persons() {
        let mut gallery = IdentityGallery::new(0.6, 0.2, DIM);

        let p1 = gallery.find(&col(&make_e0()))[0];
        let p2 = gallery.find(&col(&make_e1()))[0];

        assert_ne!(p1, p2);
        assert_eq!(gallery.person_count(), 2);
    }

    // ── 4 ────────────────────────────────────────────────────────────────────
    #[test]
    fn test_gallery_find_similar_embedding_matches_existing_person() {
        let mut gallery = IdentityGallery::new(0.5, 0.2, DIM);

        gallery.find(&col(&make_e0()));
        let person_id = gallery.find(&col(&make_similar_to_e0()))[0];

        assert_eq!(person_id, 0);
        assert_eq!(gallery.person_count(), 1);
    }

    // ── 5 ────────────────────────────────────────────────────────────────────
    #[test]
    fn test_gallery_find_returns_same_person_after_gap() {
        let mut gallery = IdentityGallery::new(0.5, 0.2, DIM);
        let e0 = make_e0();

        let first = gallery.find(&col(&e0))[0];
        let second = gallery.find(&col(&e0))[0];

        assert_eq!(first, second);
        assert_eq!(gallery.person_count(), 1);
    }

    // ── 6 ────────────────────────────────────────────────────────────────────
    #[test]
    fn test_gallery_find_does_not_assign_same_person_twice_in_one_frame() {
        let mut gallery = IdentityGallery::new(0.5, 0.2, DIM);
        gallery.find(&col(&make_e0()));

        let similar_a = make_similar_to_e0();
        let similar_b = make_similar_to_e0_b();

        // Stack as (DIM, 2) column matrix.
        let both = ndarray::concatenate(
            Axis(1),
            &[col(&similar_a).view(), col(&similar_b).view()],
        )
        .unwrap();

        let person_ids = gallery.find(&both);

        // One of the two detections must match person 0; the other becomes new.
        assert_eq!(person_ids[0], 0, "first detection should match person 0");
        assert_ne!(person_ids[1], 0, "second detection should be a new person");
        assert_ne!(person_ids[0], person_ids[1]);
    }
}
