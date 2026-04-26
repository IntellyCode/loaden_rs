//! Letterboxing for fixed-size model input; all u32/f32 casts are safe within ≤4K frame bounds.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss, clippy::cast_sign_loss)]

use image::{ImageBuffer, Rgb, RgbImage, imageops};
use ndarray::Array2;

/// Letterbox an image to a fixed target size with top-left alignment.
pub struct LetterBoxer {
    target_h: u32,
    target_w: u32,
    scale: f32,
    new_w: u32,
    new_h: u32,
}

impl LetterBoxer {
    /// `input_size` = `(height, width)` of source; `target_size` = `(height, width)` of output.
    #[must_use]
    pub fn new(input_size: (u32, u32), target_size: (u32, u32)) -> Self {
        let (ih, iw) = input_size;
        let (h, w) = target_size;
        let scale = (h as f32 / ih as f32).min(w as f32 / iw as f32);
        Self { target_h: h, target_w: w, scale, new_w: (iw as f32 * scale) as u32, new_h: (ih as f32 * scale) as u32 }
    }

    /// Resize and place top-left on a black canvas of the target size.
    #[must_use]
    pub fn process(&self, image: &RgbImage) -> RgbImage {
        let resized = imageops::resize(image, self.new_w, self.new_h, imageops::FilterType::Triangle);
        let mut canvas: RgbImage = ImageBuffer::from_pixel(self.target_w, self.target_h, Rgb([0u8, 0, 0]));
        for y in 0..self.new_h {
            for x in 0..self.new_w {
                canvas.put_pixel(x, y, *resized.get_pixel(x, y));
            }
        }
        canvas
    }

    /// Reverse letterboxing: un-normalise `[y1, x1, y2, x2, ...]` rows to original pixel coords.
    pub fn reverse(&self, detections: &mut Array2<f32>) {
        let h = self.target_h as f32;
        let w = self.target_w as f32;
        for i in 0..detections.nrows() {
            detections[[i, 0]] = detections[[i, 0]] * h / self.scale;
            detections[[i, 1]] = detections[[i, 1]] * w / self.scale;
            detections[[i, 2]] = detections[[i, 2]] * h / self.scale;
            detections[[i, 3]] = detections[[i, 3]] * w / self.scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_process_does_not_panic() {
        let lb = LetterBoxer::new((480, 640), (416, 416));
        let out = lb.process(&RgbImage::new(640, 480));
        assert_eq!(out.dimensions(), (416, 416));
    }
}
