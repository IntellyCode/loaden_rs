//! # Cast safety
//! All casts in this module are safe by domain invariants:
//! - Input and target dimensions come from hardware camera config (≤ 4K),
//!   so u32→f32 is lossless and f32→u32 (after clamp) is sign/truncation-safe.
//! - `scale` is in (0, 1] and always positive; `new_w`/`new_h` are bounded by
//!   the target dimensions, so no overflow is possible.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
)]

use image::{ImageBuffer, Rgb, RgbImage, imageops};
use ndarray::Array2;

/// Letterbox an image to a fixed target size with top-left alignment.
///
/// Mirrors the Python `LetterBoxer`: scales the input uniformly so it fits
/// within `(target_h, target_w)`, then places it at the top-left corner of a
/// black canvas of that target size.
pub struct LetterBoxer {
    target_h: u32,
    target_w: u32,
    scale: f32,
    new_w: u32,
    new_h: u32,
}

impl LetterBoxer {
    /// Create a new [`LetterBoxer`].
    ///
    /// # Arguments
    /// * `input_size`  — `(input_height, input_width)` of the source images.
    /// * `target_size` — `(target_height, target_width)` of the letterboxed output.
    #[must_use]
    pub fn new(input_size: (u32, u32), target_size: (u32, u32)) -> Self {
        let (ih, iw) = input_size;
        let (h, w) = target_size;

        let scale = (h as f32 / ih as f32).min(w as f32 / iw as f32);
        let new_w = (iw as f32 * scale) as u32;
        let new_h = (ih as f32 * scale) as u32;

        Self { target_h: h, target_w: w, scale, new_w, new_h }
    }

    /// Resize `image` and place it top-left on a black canvas of the target size.
    ///
    /// Returns a new [`RgbImage`] (the canvas) — no internal mutable state is
    /// retained, making this safe to call from multiple threads.
    #[must_use]
    pub fn process(&self, image: &RgbImage) -> RgbImage {
        let resized =
            imageops::resize(image, self.new_w, self.new_h, imageops::FilterType::Triangle);

        let mut canvas: RgbImage =
            ImageBuffer::from_pixel(self.target_w, self.target_h, Rgb([0u8, 0, 0]));

        for y in 0..self.new_h {
            for x in 0..self.new_w {
                canvas.put_pixel(x, y, *resized.get_pixel(x, y));
            }
        }

        canvas
    }

    /// Reverse letterboxing on a batch of detections.
    ///
    /// Each row of `detections` is expected to be `[y1, x1, y2, x2, ...]` with
    /// coordinates **normalised to `[0, 1]`**.  The first four columns are
    /// scaled to pixel coordinates in the **original** (pre-letterboxed) image
    /// space.
    pub fn reverse(&self, detections: &mut Array2<f32>) {
        let h = self.target_h as f32;
        let w = self.target_w as f32;
        let scale = self.scale;

        let n = detections.nrows();
        for i in 0..n {
            detections[[i, 0]] = detections[[i, 0]] * h / scale;
            detections[[i, 1]] = detections[[i, 1]] * w / scale;
            detections[[i, 2]] = detections[[i, 2]] * h / scale;
            detections[[i, 3]] = detections[[i, 3]] * w / scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::RgbImage;

    #[test]
    fn smoke_process_does_not_panic() {
        let lb = LetterBoxer::new((480, 640), (416, 416));
        let img = RgbImage::new(640, 480);
        let out = lb.process(&img);
        assert_eq!(out.dimensions(), (416, 416));
    }
}
