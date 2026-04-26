use ndarray::{Array1, Array2, Axis, s};
use pathfinding::kuhn_munkres::kuhn_munkres_min;
use pathfinding::matrix::Matrix;

const BLOCKED: i64 = i64::MAX / 4;
const SCALE: f64 = 1_000_000.0;

/// Maintain stable person identities from L2-normalised embeddings.
pub struct IdentityGallery {
    similarity_threshold: f32,
    embedding_alpha: f32,
    embedding_dim: usize,
    person_embeddings: Array2<f32>,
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
            person_embeddings: Array2::zeros((0, embedding_dim)),
            last_similarity: Array1::from(vec![]),
        }
    }

    /// Match detections to known persons, registering new ones as needed.
    ///
    /// `embeddings` has shape `(embedding_dim, N_detections)`, L2-normalised.
    /// Returns person ids in detection order.
    ///
    /// # Panics
    /// Panics if `ndarray::concatenate` fails while extending `person_embeddings`.
    pub fn find(&mut self, embeddings: &Array2<f32>) -> Vec<usize> {
        let n_detections = embeddings.ncols();
        let mut ids: Vec<Option<usize>> = vec![None; n_detections];

        let n_persons = self.person_embeddings.nrows();
        if n_persons > 0 {
            let similarity = self.person_embeddings.dot(embeddings);
            let transposed = n_persons > n_detections;
            let (mat_rows, mat_cols) = if transposed {
                (n_detections, n_persons)
            } else {
                (n_persons, n_detections)
            };

            #[allow(clippy::cast_possible_truncation)]
            let cost_fn = |(r, c): (usize, usize)| -> i64 {
                let (person, det) = if transposed { (c, r) } else { (r, c) };
                let sim = similarity[(person, det)];
                if sim >= self.similarity_threshold {
                    (-f64::from(sim) * SCALE) as i64
                } else {
                    BLOCKED
                }
            };

            let matrix = Matrix::from_fn(mat_rows, mat_cols, cost_fn);
            let has_finite = (0..mat_rows).any(|r| (0..mat_cols).any(|c| matrix[(r, c)] < BLOCKED));

            if has_finite {
                let (_total, assignments) = kuhn_munkres_min(&matrix);
                for row in 0..mat_rows {
                    let col = assignments[row];
                    let (person, det) = if transposed { (col, row) } else { (row, col) };
                    if matrix[(row, col)] < BLOCKED {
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

        let mut new_rows: Vec<Array1<f32>> = Vec::new();
        for (det, id) in ids.iter_mut().enumerate() {
            if id.is_none() {
                *id = Some(n_persons + new_rows.len());
                new_rows.push(embeddings.column(det).to_owned());
            }
        }

        if !new_rows.is_empty() {
            let new_count = new_rows.len();
            let new_array = Array2::from_shape_fn((new_count, self.embedding_dim), |(i, j)| new_rows[i][j]);
            let updated = ndarray::concatenate(Axis(0), &[self.person_embeddings.view(), new_array.view()])
                .expect("concatenate person_embeddings failed");
            self.person_embeddings = updated;

            let old_len = self.last_similarity.len();
            let mut new_sim = Array1::from(vec![0f32; old_len + new_count]);
            new_sim.slice_mut(s![..old_len]).assign(&self.last_similarity);
            for i in 0..new_count {
                new_sim[old_len + i] = f32::NAN;
            }
            self.last_similarity = new_sim;
        }

        ids.into_iter().map(|id| id.unwrap()).collect()
    }

    /// Update known persons' embeddings via EMA.
    ///
    /// `embeddings` has shape `(embedding_dim, N)` where `N == person_ids.len()`.
    pub fn update(&mut self, person_ids: &[usize], embeddings: &Array2<f32>) {
        for (k, &person_id) in person_ids.iter().enumerate() {
            let emb_col = embeddings.column(k);
            let mut person_row = self.person_embeddings.row_mut(person_id);
            let diff: Array1<f32> = &emb_col - &person_row;
            person_row += &(self.embedding_alpha * diff);
        }
    }

    /// Last matched cosine similarity per person; `NaN` for newly-registered persons.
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

#[cfg(test)]
mod tests {
    use super::*;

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

    fn col(v: &Array1<f32>) -> Array2<f32> {
        v.view().insert_axis(Axis(1)).to_owned()
    }

    fn make_similar_to_e0() -> Array1<f32> {
        let mut v = Array1::zeros(DIM);
        v[0] = 1.0_f32; v[1] = 0.01_f32;
        l2_normalize(v)
    }

    fn make_similar_to_e0_b() -> Array1<f32> {
        let mut v = Array1::zeros(DIM);
        v[0] = 0.99_f32; v[1] = 0.1_f32;
        l2_normalize(v)
    }

    #[test]
    fn test_gallery_find_creates_new_person() {
        let mut gallery = IdentityGallery::new(0.6, 0.2, DIM);
        let person_ids = gallery.find(&col(&basis(0)));
        assert_eq!(person_ids, vec![0]);
        assert_eq!(gallery.person_count(), 1);
    }

    #[test]
    fn test_gallery_find_same_embedding_returns_same_person() {
        let mut gallery = IdentityGallery::new(0.6, 0.2, DIM);
        let e0 = basis(0);
        assert_eq!(gallery.find(&col(&e0))[0], gallery.find(&col(&e0))[0]);
    }

    #[test]
    fn test_gallery_find_different_embeddings_create_different_persons() {
        let mut gallery = IdentityGallery::new(0.6, 0.2, DIM);
        let p1 = gallery.find(&col(&basis(0)))[0];
        let p2 = gallery.find(&col(&basis(1)))[0];
        assert_ne!(p1, p2);
        assert_eq!(gallery.person_count(), 2);
    }

    #[test]
    fn test_gallery_find_similar_embedding_matches_existing_person() {
        let mut gallery = IdentityGallery::new(0.5, 0.2, DIM);
        gallery.find(&col(&basis(0)));
        assert_eq!(gallery.find(&col(&make_similar_to_e0()))[0], 0);
        assert_eq!(gallery.person_count(), 1);
    }

    #[test]
    fn test_gallery_find_returns_same_person_after_gap() {
        let mut gallery = IdentityGallery::new(0.5, 0.2, DIM);
        let e0 = basis(0);
        let first = gallery.find(&col(&e0))[0];
        let second = gallery.find(&col(&e0))[0];
        assert_eq!(first, second);
        assert_eq!(gallery.person_count(), 1);
    }

    #[test]
    fn test_gallery_find_does_not_assign_same_person_twice_in_one_frame() {
        let mut gallery = IdentityGallery::new(0.5, 0.2, DIM);
        gallery.find(&col(&basis(0)));

        let both = ndarray::concatenate(
            Axis(1),
            &[col(&make_similar_to_e0()).view(), col(&make_similar_to_e0_b()).view()],
        ).unwrap();

        let person_ids = gallery.find(&both);
        assert_eq!(person_ids[0], 0, "first detection should match person 0");
        assert_ne!(person_ids[1], 0, "second detection should be a new person");
        assert_ne!(person_ids[0], person_ids[1]);
    }
}
