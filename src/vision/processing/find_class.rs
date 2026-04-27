use std::cell::RefCell;

use ndarray::{Array2, ArrayView2};

use crate::processing::DataProcessor;

/// Filter YOLO detections by class ID and minimum confidence score.
pub struct FindClass {
    pub class_id: usize,
    pub min_conf: f32,
    scratch: RefCell<Vec<f32>>,
}

impl FindClass {
    #[must_use]
    pub fn new(class_id: usize, min_conf: f32) -> Self {
        Self { class_id, min_conf, scratch: RefCell::new(Vec::new()) }
    }

    /// Filter a single pre-extracted class detection matrix by confidence.
    pub fn process_class(&self, class_dets: ArrayView2<f32>) -> Array2<f32> {
        let min_conf = self.min_conf;
        let ncols = class_dets.ncols();
        if ncols == 0 || class_dets.nrows() == 0 { return Array2::zeros((0, ncols)); }
        let mut scratch = self.scratch.borrow_mut();
        scratch.clear();
        let mut count = 0usize;
        for row in class_dets.rows() {
            if row[4] >= min_conf {
                scratch.extend_from_slice(row.as_slice().expect("contiguous"));
                count += 1;
            }
        }
        if count == 0 { Array2::zeros((0, ncols)) }
        else { Array2::from_shape_vec((count, ncols), scratch.drain(..).collect()).expect("shape is consistent by construction") }
    }
}

impl DataProcessor<&[Array2<f32>], Array2<f32>> for FindClass {
    fn process(&self, res: &[Array2<f32>]) -> Array2<f32> {
        self.process_class(res[self.class_id].view())
    }
}
