use ndarray::{Array1, Array2, ArrayView2, s};
use pathfinding::kuhn_munkres::kuhn_munkres_min;
use pathfinding::matrix::Matrix;

const BLOCKED: i64 = i64::MAX / 4;
const SCALE: f64 = 1_000_000.0;
const INITIAL_CAPACITY: usize = 32;

/// Maintain stable person identities from L2-normalised embeddings.
pub struct IdentityGallery {
    similarity_threshold: f32,
    embedding_alpha: f32,
    embedding_dim: usize,
    /// Pre-allocated backing buffer; rows `0..n_persons` are valid.
    embeddings_buf: Array2<f32>,
    n_persons: usize,
    last_similarity: Array1<f32>,
}

impl IdentityGallery {
    /// Initialize gallery with similarity and EMA parameters.
    #[must_use]
    pub fn new(similarity_threshold: f32, embedding_alpha: f32, embedding_dim: usize) -> Self {
        Self {
            similarity_threshold,
            embedding_alpha,
            embedding_dim,
            embeddings_buf: Array2::zeros((INITIAL_CAPACITY, embedding_dim)),
            n_persons: 0,
            last_similarity: Array1::zeros(0),
        }
    }

    /// Return a view of the active embeddings rows.
    fn active_embeddings(&self) -> ndarray::ArrayView2<'_, f32> {
        self.embeddings_buf.slice(s![..self.n_persons, ..])
    }

    /// Scale EMA alpha by similarity: `embedding_alpha * clip((sim - threshold) / (1 - threshold), 0, 1)`.
    fn weighted_alpha(&self, similarity: f32) -> f32 {
        let denom = (1.0 - self.similarity_threshold).max(f32::EPSILON);
        let weight = ((similarity - self.similarity_threshold) / denom).clamp(0.0, 1.0);
        self.embedding_alpha * weight
    }

    /// EMA-update a single person row towards `emb_row` with similarity weighting, then re-normalise.
    fn ema_update(&mut self, person: usize, emb_row: ndarray::ArrayView1<f32>, similarity: f32) {
        let alpha = self.weighted_alpha(similarity);
        {
            let mut row = self.embeddings_buf.row_mut(person);
            for (r, &e) in row.iter_mut().zip(emb_row.iter()) {
                *r += alpha * (e - *r);
            }
        }
        // Re-normalise to keep the embedding on the unit sphere.
        let norm = {
            let row = self.embeddings_buf.row(person);
            row.dot(&row).sqrt()
        };
        if norm > f32::EPSILON {
            let mut row = self.embeddings_buf.row_mut(person);
            row.mapv_inplace(|v| v / norm);
        }
    }

    /// Grow the backing buffer to at least `needed` rows (doubles capacity).
    fn grow_if_needed(&mut self, needed: usize) {
        let cap = self.embeddings_buf.nrows();
        if needed <= cap { return; }
        let new_cap = (cap * 2).max(needed);
        let mut new_buf = Array2::zeros((new_cap, self.embedding_dim));
        new_buf.slice_mut(s![..self.n_persons, ..]).assign(&self.active_embeddings());
        self.embeddings_buf = new_buf;
    }

    /// Match detections to known persons; `embeddings` is row-per-detection `(n_det, embed_dim)`.
    pub fn find(&mut self, embeddings: ArrayView2<f32>) -> Vec<usize> {
        let n_detections = embeddings.nrows();
        // usize::MAX sentinel: unmatched detections are assigned a new person below.
        let mut ids: Vec<usize> = vec![usize::MAX; n_detections];

        if self.n_persons > 0 {
            // active: (n_persons, embed_dim) · embeddings.t(): (embed_dim, n_det) → (n_persons, n_det)
            let similarity = self.active_embeddings().dot(&embeddings.t());
            let n_persons = self.n_persons;

            #[allow(clippy::cast_possible_truncation)]
            let cost = |person: usize, det: usize| -> i64 {
                let sim = similarity[(person, det)];
                if sim >= self.similarity_threshold { (-f64::from(sim) * SCALE) as i64 } else { BLOCKED }
            };

            // kuhn_munkres_min requires rows <= cols.
            // When n_persons <= n_detections: rows=persons, cols=detections (natural).
            // When n_persons > n_detections: transpose so rows=detections, cols=persons.
            let has_finite = (0..n_persons).any(|p| (0..n_detections).any(|d| cost(p, d) < BLOCKED));

            if has_finite {
                if n_persons <= n_detections {
                    // Natural orientation: rows=persons, cols=detections.
                    let matrix = Matrix::from_fn(n_persons, n_detections, |(p, d)| cost(p, d));
                    let (_total, assignments) = kuhn_munkres_min(&matrix);
                    // assignments[p] = d
                    for person in 0..n_persons {
                        let det = assignments[person];
                        if det < n_detections && matrix[(person, det)] < BLOCKED {
                            let sim = similarity[(person, det)];
                            self.ema_update(person, embeddings.row(det), sim);
                            self.last_similarity[person] = sim;
                            ids[det] = person;
                        }
                    }
                } else {
                    // Transposed orientation: rows=detections, cols=persons.
                    let matrix = Matrix::from_fn(n_detections, n_persons, |(d, p)| cost(p, d));
                    let (_total, assignments) = kuhn_munkres_min(&matrix);
                    // assignments[d] = p
                    for det in 0..n_detections {
                        let person = assignments[det];
                        if person < n_persons && matrix[(det, person)] < BLOCKED {
                            let sim = similarity[(person, det)];
                            self.ema_update(person, embeddings.row(det), sim);
                            self.last_similarity[person] = sim;
                            ids[det] = person;
                        }
                    }
                }
            }
        }

        let unmatched: Vec<usize> = (0..n_detections).filter(|&d| ids[d] == usize::MAX).collect();
        if !unmatched.is_empty() {
            let new_count = unmatched.len();
            self.grow_if_needed(self.n_persons + new_count);

            let mut new_sim = Array1::zeros(self.n_persons + new_count);
            new_sim.slice_mut(s![..self.n_persons]).assign(&self.last_similarity);

            for (k, &det) in unmatched.iter().enumerate() {
                let new_person = self.n_persons + k;
                ids[det] = new_person;
                self.embeddings_buf.row_mut(new_person).assign(&embeddings.row(det));
                new_sim[new_person] = f32::NAN;
            }
            self.n_persons += new_count;
            self.last_similarity = new_sim;
        }

        ids
    }

    /// Update known persons' embeddings; `embeddings` is row-per-detection `(n_det, embed_dim)`.
    pub fn update(&mut self, person_ids: &[usize], embeddings: ArrayView2<f32>) {
        for (k, &person_id) in person_ids.iter().enumerate() {
            let sim = if self.n_persons > 0 && person_id < self.n_persons {
                let row = self.embeddings_buf.row(person_id);
                let emb_row = embeddings.row(k);
                row.dot(&emb_row)
            } else {
                0.0
            };
            self.ema_update(person_id, embeddings.row(k), sim);
            if person_id < self.last_similarity.len() {
                self.last_similarity[person_id] = sim;
            }
        }
    }

    /// Last matched cosine similarity per person; `NaN` for newly-registered persons.
    #[must_use]
    pub fn last_similarity(&self) -> &Array1<f32> { &self.last_similarity }

    /// Return the number of known persons.
    #[must_use]
    pub fn person_count(&self) -> usize { self.n_persons }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Axis;

    const DIM: usize = 512;

    fn basis(i: usize) -> Array1<f32> {
        let mut v = Array1::zeros(DIM);
        v[i] = 1.0;
        v
    }

    fn l2_normalize(mut v: Array1<f32>) -> Array1<f32> {
        let norm = v.dot(&v).sqrt();
        if norm > 0.0 { v /= norm; }
        v
    }

    fn row(v: &Array1<f32>) -> Array2<f32> {
        v.view().insert_axis(Axis(0)).to_owned()
    }

    fn near_e0() -> Array1<f32> {
        let mut v = Array1::zeros(DIM);
        v[0] = 1.0_f32; v[1] = 0.01_f32;
        l2_normalize(v)
    }

    fn near_e0_b() -> Array1<f32> {
        let mut v = Array1::zeros(DIM);
        v[0] = 0.99_f32; v[1] = 0.1_f32;
        l2_normalize(v)
    }

    #[test]
    fn test_gallery_find_creates_new_person() {
        let mut gallery = IdentityGallery::new(0.6, 0.2, DIM);
        assert_eq!(gallery.find(row(&basis(0)).view()), vec![0]);
        assert_eq!(gallery.person_count(), 1);
    }

    #[test]
    fn test_gallery_find_different_embeddings_create_different_persons() {
        let mut gallery = IdentityGallery::new(0.6, 0.2, DIM);
        let p1 = gallery.find(row(&basis(0)).view())[0];
        let p2 = gallery.find(row(&basis(1)).view())[0];
        assert_ne!(p1, p2);
        assert_eq!(gallery.person_count(), 2);
    }

    #[test]
    fn test_gallery_find_same_embedding_returns_same_person() {
        let mut gallery = IdentityGallery::new(0.6, 0.2, DIM);
        let e0 = basis(0);
        assert_eq!(gallery.find(row(&e0).view())[0], gallery.find(row(&e0).view())[0]);
    }

    #[test]
    fn test_gallery_find_similar_embedding_matches_existing_person() {
        let mut gallery = IdentityGallery::new(0.5, 0.2, DIM);
        gallery.find(row(&basis(0)).view());
        assert_eq!(gallery.find(row(&near_e0()).view())[0], 0);
        assert_eq!(gallery.person_count(), 1);
    }

    #[test]
    fn test_gallery_find_returns_same_person_after_gap() {
        let mut gallery = IdentityGallery::new(0.5, 0.2, DIM);
        let e0 = basis(0);
        let first = gallery.find(row(&e0).view())[0];
        let second = gallery.find(row(&e0).view())[0];
        assert_eq!(first, second);
        assert_eq!(gallery.person_count(), 1);
    }

    #[test]
    fn test_gallery_find_does_not_assign_same_person_twice_in_one_frame() {
        let mut gallery = IdentityGallery::new(0.5, 0.2, DIM);
        gallery.find(row(&basis(0)).view());

        let both = ndarray::concatenate(
            Axis(0),
            &[row(&near_e0()).view(), row(&near_e0_b()).view()],
        ).unwrap();

        let person_ids = gallery.find(both.view());
        assert_eq!(person_ids[0], 0, "first detection should match person 0");
        assert_ne!(person_ids[1], 0, "second detection should be a new person");
        assert_ne!(person_ids[0], person_ids[1]);
    }

    #[test]
    fn test_gallery_grows_beyond_initial_capacity() {
        let mut gallery = IdentityGallery::new(0.6, 0.2, DIM);
        for i in 0..INITIAL_CAPACITY + 4 {
            gallery.find(row(&basis(i)).view());
        }
        assert_eq!(gallery.person_count(), INITIAL_CAPACITY + 4);
    }
}
