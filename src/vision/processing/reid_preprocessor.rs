//! # Cast safety
//! Casts in this module are safe by domain invariants:
//! - Bounding-box coordinates come from the YOLO pipeline and are bounded by
//!   frame dimensions (≤ 4K), so f32→u32 and u32→usize conversions are safe.
//! - `TARGET_HEIGHT` (256) and `TARGET_WIDTH` (128) are compile-time constants
//!   that trivially fit in any integer type.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
)]

use image::{RgbImage, imageops};
use ndarray::{Array4, Array2};

/// Target height for `OSNet` input.
pub const TARGET_HEIGHT: u32 = 256;
/// Target width for `OSNet` input.
pub const TARGET_WIDTH: u32 = 128;

/// Crop and resize person detections for `OSNet` re-identification.
///
/// Mirrors Python `ReIDPreprocessor`: for each bounding box in `boxes`, crops
/// the corresponding region from `frame`, resizes it to `(TARGET_HEIGHT,
/// TARGET_WIDTH)` and stacks results into a `(N, 256, 128, 3)` array.
pub struct ReIDPreprocessor;

impl ReIDPreprocessor {
    /// Create a new [`ReIDPreprocessor`].
    #[must_use]
    pub fn new() -> Self {
        Self
    }

    /// Crop and resize bounding boxes for `OSNet` input.
    ///
    /// # Arguments
    /// * `frame` — Full RGB frame.
    /// * `boxes` — Bounding boxes `(N, 4+)` as `[x1, y1, x2, y2, ...]` in pixel coords.
    ///
    /// # Returns
    /// `Array4<u8>` of shape `(N, TARGET_HEIGHT, TARGET_WIDTH, 3)`.
    #[must_use]
    pub fn preprocess(&self, frame: &RgbImage, boxes: &Array2<f32>) -> Array4<u8> {
        let n = boxes.nrows();
        let mut out = Array4::<u8>::zeros((n, TARGET_HEIGHT as usize, TARGET_WIDTH as usize, 3));

        let (frame_w, frame_h) = frame.dimensions();

        for i in 0..n {
            let x1 = (boxes[[i, 0]] as u32).clamp(0, frame_w.saturating_sub(1));
            let y1 = (boxes[[i, 1]] as u32).clamp(0, frame_h.saturating_sub(1));
            let x2 = (boxes[[i, 2]] as u32).clamp(x1, frame_w);
            let y2 = (boxes[[i, 3]] as u32).clamp(y1, frame_h);

            let crop_w = x2 - x1;
            let crop_h = y2 - y1;

            if crop_w == 0 || crop_h == 0 {
                continue;
            }

            // Sub-image crop via view into raw pixels
            let crop = sub_image(frame, x1, y1, crop_w, crop_h);
            let resized =
                imageops::resize(&crop, TARGET_WIDTH, TARGET_HEIGHT, imageops::FilterType::Triangle);

            for y in 0..(TARGET_HEIGHT as usize) {
                for x in 0..(TARGET_WIDTH as usize) {
                    let px = resized.get_pixel(x as u32, y as u32);
                    out[[i, y, x, 0]] = px[0];
                    out[[i, y, x, 1]] = px[1];
                    out[[i, y, x, 2]] = px[2];
                }
            }
        }

        out
    }
}

impl Default for ReIDPreprocessor {
    fn default() -> Self {
        Self::new()
    }
}

/// Copy a rectangular region from an [`RgbImage`] into a new [`RgbImage`].
fn sub_image(frame: &RgbImage, x: u32, y: u32, w: u32, h: u32) -> RgbImage {
    let mut crop = RgbImage::new(w, h);
    for cy in 0..h {
        for cx in 0..w {
            crop.put_pixel(cx, cy, *frame.get_pixel(x + cx, y + cy));
        }
    }
    crop
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::arr2;

    #[test]
    fn smoke_preprocess_shape() {
        let frame = RgbImage::new(200, 200);
        let boxes = arr2(&[[10.0_f32, 10.0, 50.0, 80.0]]);
        let out = ReIDPreprocessor::new().preprocess(&frame, &boxes);
        assert_eq!(out.shape(), &[1, 256, 128, 3]);
    }
}
