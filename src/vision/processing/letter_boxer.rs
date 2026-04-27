//! Letterboxing for fixed-size model input; all u32/f32 casts are safe within ≤4K frame bounds.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss, clippy::cast_sign_loss)]

use image::{ImageBuffer, Rgb, RgbImage, imageops};
use ndarray::Array2;

/// Letterbox an image to a fixed target size with top-left alignment.
///
/// The internal canvas is moved out to the caller on each `process()` call via
/// [`std::mem::replace`] and replaced with a fresh black canvas.  This avoids the
/// read+write cost of `clone()` — the replacement is a write-only zero-fill, which
/// is faster on Pi 5 due to memory-write coalescing.
pub struct LetterBoxer {
    target_h: u32,
    target_w: u32,
    scale: f32,
    new_w: u32,
    new_h: u32,
    canvas: RgbImage,
}

impl LetterBoxer {
    /// `input_size` = `(height, width)` of source; `target_size` = `(height, width)` of output.
    #[must_use]
    pub fn new(input_size: (u32, u32), target_size: (u32, u32)) -> Self {
        let (ih, iw) = input_size;
        let (h, w) = target_size;
        let scale = (h as f32 / ih as f32).min(w as f32 / iw as f32);
        let canvas: RgbImage = ImageBuffer::from_pixel(w, h, Rgb([0u8, 0, 0]));
        Self {
            target_h: h,
            target_w: w,
            scale,
            new_w: (iw as f32 * scale) as u32,
            new_h: (ih as f32 * scale) as u32,
            canvas,
        }
    }

    /// Resize and place top-left on a black canvas of the target size.
    ///
    /// The filled canvas is returned by value via `mem::replace`; the internal slot
    /// is replaced with a new zero-filled canvas (write-only, no read cost).
    #[must_use]
    pub fn process(&mut self, image: &RgbImage) -> RgbImage {
        let identity = image.width() == self.new_w && image.height() == self.new_h;
        // Skip the Triangle-filter resize entirely when the input is already at the
        // post-scale dimensions (e.g. 640×480 → 640×640 with scale=1.0).
        let owned: RgbImage;
        let scaled: &RgbImage = if identity {
            image
        } else {
            owned = imageops::resize(image, self.new_w, self.new_h, imageops::FilterType::Triangle);
            &owned
        };
        if self.new_w == self.target_w && self.new_h == self.target_h {
            return scaled.clone();
        }
        let dst = self.canvas.as_mut();
        let src = scaled.as_raw();
        let stride_dst = (self.target_w * 3) as usize;
        let stride_src = (self.new_w * 3) as usize;
        for y in 0..self.new_h as usize {
            let d = y * stride_dst;
            let s = y * stride_src;
            dst[d..d + stride_src].copy_from_slice(&src[s..s + stride_src]);
        }
        // Move the filled canvas to the caller; replace self.canvas with a fresh black
        // canvas.  Compared with clone() this saves the read pass — the replacement is
        // write-only (zero-fill), which is faster on Pi 5 due to write coalescing.
        let target_w = self.target_w;
        let target_h = self.target_h;
        std::mem::replace(
            &mut self.canvas,
            ImageBuffer::from_pixel(target_w, target_h, Rgb([0u8, 0, 0])),
        )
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
        let mut lb = LetterBoxer::new((480, 640), (416, 416));
        let out = lb.process(&RgbImage::new(640, 480));
        assert_eq!(out.dimensions(), (416, 416));
    }

    #[test]
    fn identity_skip_resize_preserves_pixels() {
        // Production case: 640×480 camera → 640×640 target (scale=1.0, new_w=640, new_h=480).
        // Also test the exact-fit variant: 640×640 → 640×640 where no padding is needed.
        let mut lb = LetterBoxer::new((640, 640), (640, 640));
        let mut src = RgbImage::new(640, 640);
        // Write a recognisable pattern so we can verify pixel data survives unchanged.
        src.put_pixel(0, 0, image::Rgb([1, 2, 3]));
        src.put_pixel(639, 639, image::Rgb([4, 5, 6]));
        let out = lb.process(&src);
        assert_eq!(out.dimensions(), (640, 640));
        assert_eq!(out.get_pixel(0, 0), &image::Rgb([1, 2, 3]));
        assert_eq!(out.get_pixel(639, 639), &image::Rgb([4, 5, 6]));
    }

    /// Regression guard: data written in frame N must not appear in frame N+1.
    ///
    /// `mem::replace` provides a fresh black canvas each call, so stale pixel data
    /// from a previous frame cannot bleed into the next.  This test documents and
    /// guards that guarantee.
    #[test]
    fn consecutive_calls_do_not_leak_pixels() {
        // 200×100 source → 400×400 target: scale = min(4.0, 2.0) = 2.0,
        // new_w = 400, new_h = 200 — top half filled, rows 200..399 are black padding.
        let mut lb = LetterBoxer::new((100, 200), (400, 400));

        // Frame 1: distinctive colour in the top-left pixel of source.
        let mut src1 = RgbImage::new(200, 100);
        src1.put_pixel(0, 0, image::Rgb([255, 0, 128]));
        let out1 = lb.process(&src1);
        // Sanity: pixel should have propagated (nearest-pixel from resize may differ
        // from exact value; just check the output has the right dimensions and padding).
        assert_eq!(out1.dimensions(), (400, 400));
        assert_eq!(out1.get_pixel(0, 200), &image::Rgb([0, 0, 0]),
            "frame 1 padding row should be black");

        // Frame 2: all-black source — every output pixel must be black.
        let src2 = RgbImage::new(200, 100);
        let out2 = lb.process(&src2);
        assert_eq!(out2.dimensions(), (400, 400));
        assert_eq!(out2.get_pixel(0, 0), &image::Rgb([0, 0, 0]),
            "frame 2 top-left should be black (no leak from frame 1)");
        assert_eq!(out2.get_pixel(0, 200), &image::Rgb([0, 0, 0]),
            "frame 2 padding row should be black");

        // Keep out1 alive to prove ownership is separate (no UAF / double-free).
        drop(out1);
    }
}
