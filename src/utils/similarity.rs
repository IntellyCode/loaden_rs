//! Vector similarity utilities for vision embeddings.
//!
//! All functions assume `f32` arrays. `l2_normalize` returns a unit vector;
//! `cosine_similarity` assumes pre-normalized inputs and reduces to a dot product.

use ndarray::Array1;

/// Return L2-normalized array (unit vector).
#[must_use]
pub fn l2_normalize(x: &Array1<f32>) -> Array1<f32> {
    let norm = x.dot(x).sqrt();
    x / norm
}

/// Return cosine similarity between two L2-normalized embeddings.
///
/// # Parameters
/// - `left`: First normalized embedding.
/// - `right`: Second normalized embedding.
///
/// # Returns
/// Cosine similarity score as `f32`.
#[must_use]
pub fn cosine_similarity(left: &Array1<f32>, right: &Array1<f32>) -> f32 {
    left.dot(right)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;
    use rand::{rngs::StdRng, SeedableRng};
    use rand::distributions::{Distribution, Standard};

    #[test]
    fn test_l2_normalize_produces_unit_vector() {
        let vector = array![3.0_f32, 4.0];
        let result = l2_normalize(&vector);
        let magnitude = result.dot(&result).sqrt();
        assert_abs_diff_eq!(magnitude, 1.0_f32, epsilon = 1e-6);
    }

    #[test]
    fn test_l2_normalize_direction() {
        let vector = array![3.0_f32, 4.0];
        let result = l2_normalize(&vector);
        assert_abs_diff_eq!(result[0], 0.6_f32, epsilon = 1e-6);
        assert_abs_diff_eq!(result[1], 0.8_f32, epsilon = 1e-6);
    }

    #[test]
    fn test_l2_normalize_already_unit() {
        let vector = array![1.0_f32, 0.0];
        let result = l2_normalize(&vector);
        assert_abs_diff_eq!(result[0], 1.0_f32, epsilon = 1e-6);
        assert_abs_diff_eq!(result[1], 0.0_f32, epsilon = 1e-6);
    }

    #[test]
    fn test_l2_normalize_high_dimensional() {
        let mut rng: StdRng = StdRng::seed_from_u64(42);
        let data: Vec<f32> = Standard.sample_iter(&mut rng).take(512).collect();
        let vector = Array1::from(data);
        let result = l2_normalize(&vector);
        let magnitude = result.dot(&result).sqrt();
        assert_abs_diff_eq!(magnitude, 1.0_f32, epsilon = 1e-6);
    }

    #[test]
    fn test_cosine_similarity_identical() {
        let a_raw = array![1.0_f32, 2.0, 3.0];
        let a = l2_normalize(&a_raw);
        let sim = cosine_similarity(&a, &a);
        assert_abs_diff_eq!(sim, 1.0_f32, epsilon = 1e-6);
    }

    #[test]
    fn test_cosine_similarity_orthogonal() {
        let a = array![1.0_f32, 0.0];
        let b = array![0.0_f32, 1.0];
        let sim = cosine_similarity(&a, &b);
        assert_abs_diff_eq!(sim, 0.0_f32, epsilon = 1e-6);
    }

    #[test]
    fn test_cosine_similarity_opposite() {
        let a = array![1.0_f32, 0.0];
        let b = array![-1.0_f32, 0.0];
        let sim = cosine_similarity(&a, &b);
        assert_abs_diff_eq!(sim, -1.0_f32, epsilon = 1e-6);
    }
}
