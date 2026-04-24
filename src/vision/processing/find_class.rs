use ndarray::Array2;

use crate::processing::DataProcessor;

/// Filter YOLO detections by class ID and minimum confidence score.
///
/// Mirrors `FindClass` from Python.
///
/// The input slice `res` is indexed by class ID.  Each element is a 2-D array
/// whose rows are individual detections and whose column 4 is the confidence
/// score.
pub struct FindClass {
    pub class_id: usize,
    pub min_conf: f32,
}

impl FindClass {
    #[must_use]
    pub fn new(class_id: usize, min_conf: f32) -> Self {
        Self { class_id, min_conf }
    }
}

impl DataProcessor<&[Array2<f32>], Array2<f32>> for FindClass {
    fn process(&self, res: &[Array2<f32>]) -> Array2<f32> {
        let class_dets = &res[self.class_id];
        let min_conf = self.min_conf;

        let rows: Vec<_> = class_dets
            .rows()
            .into_iter()
            .filter(|row| row[4] >= min_conf)
            .collect();

        if rows.is_empty() {
            // Return empty array with the same number of columns.
            let ncols = class_dets.ncols();
            Array2::zeros((0, ncols))
        } else {
            let ncols = rows[0].len();
            let flat: Vec<f32> = rows.iter().flat_map(|r| r.iter().copied()).collect();
            Array2::from_shape_vec((rows.len(), ncols), flat)
                .expect("shape is consistent by construction")
        }
    }
}
