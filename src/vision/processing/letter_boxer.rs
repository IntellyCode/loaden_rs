//! Letterboxing for fixed-size model input; all u32/f32 casts are safe within ≤4K frame bounds.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss, clippy::cast_sign_loss)]

use fast_image_resize::images::{Image as FirImage, ImageRef};
use fast_image_resize::{FilterType as FirFilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use image::RgbImage;
use ndarray::Array2;

/// Letterbox an image to a fixed target size with top-left alignment.
pub struct LetterBoxer {
    target_h: u32,
    target_w: u32,
    scale: f32,
    new_w: u32,
    new_h: u32,
    /// Persistent flat canvas — padding rows (new_h..target_h) are zeroed once at construction and never touched.
    canvas: Vec<u8>,
    resizer: Resizer,
    /// Persistent FIR resize destination — pre-allocated at new_w × new_h to avoid per-frame alloc.
    dst: FirImage<'static>,
}

impl LetterBoxer {
    /// `input_size` = `(height, width)` of source; `target_size` = `(height, width)` of output.
    #[must_use]
    pub fn new(input_size: (u32, u32), target_size: (u32, u32)) -> Self {
        let (ih, iw) = input_size;
        let (h, w) = target_size;
        let scale = (h as f32 / ih as f32).min(w as f32 / iw as f32);
        let new_w = (iw as f32 * scale) as u32;
        let new_h = (ih as f32 * scale) as u32;
        // All bytes zero: padding rows stay zero forever; active rows overwritten each frame.
        let canvas = vec![0u8; (w * h * 3) as usize];
        let dst = FirImage::new(new_w, new_h, PixelType::U8x3);
        Self {
            target_h: h,
            target_w: w,
            scale,
            new_w,
            new_h,
            canvas,
            resizer: Resizer::new(),
            dst,
        }
    }

    /// Resize and place top-left on the persistent black canvas; returns a slice of the canvas.
    ///
    /// The returned slice is valid until the next call to `process`.
    /// Padding rows beyond `new_h` remain zero across calls — no fresh allocation per frame.
    pub fn process(&mut self, image: &RgbImage) -> &[u8] {
        let identity = image.width() == self.new_w && image.height() == self.new_h;
        let stride_dst = (self.target_w * 3) as usize;
        let stride_src = (self.new_w * 3) as usize;

        if identity {
            // Fast path: no resize needed — blit directly from source pixels.
            let src = image.as_raw();
            for y in 0..self.new_h as usize {
                let d = y * stride_dst;
                let s = y * stride_src;
                self.canvas[d..d + stride_src].copy_from_slice(&src[s..s + stride_src]);
            }
        } else {
            // Resize into persistent FIR destination, then blit into canvas.
            let src = ImageRef::new(image.width(), image.height(), image.as_raw(), PixelType::U8x3)
                .expect("fir src");
            self.resizer
                .resize(
                    &src,
                    &mut self.dst,
                    &ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FirFilterType::Bilinear)),
                )
                .expect("fir resize");
            let resized = self.dst.buffer();
            for y in 0..self.new_h as usize {
                let d = y * stride_dst;
                let s = y * stride_src;
                self.canvas[d..d + stride_src].copy_from_slice(&resized[s..s + stride_src]);
            }
        }

        &self.canvas
    }

    /// Returns the target canvas height in pixels.
    #[must_use]
    pub fn target_h(&self) -> u32 { self.target_h }

    /// Returns the target canvas width in pixels.
    #[must_use]
    pub fn target_w(&self) -> u32 { self.target_w }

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
        assert_eq!(out.len(), 416 * 416 * 3);
    }

    #[test]
    fn identity_skip_resize_preserves_pixels() {
        // Production case: 640×640 → 640×640 exact-fit, no padding needed.
        let mut lb = LetterBoxer::new((640, 640), (640, 640));
        let mut src = RgbImage::new(640, 640);
        src.put_pixel(0, 0, image::Rgb([1, 2, 3]));
        src.put_pixel(639, 639, image::Rgb([4, 5, 6]));
        let out = lb.process(&src);
        assert_eq!(out.len(), 640 * 640 * 3);
        assert_eq!(&out[0..3], &[1u8, 2, 3], "top-left pixel");
        let last_px = (640 * 640 - 1) * 3;
        assert_eq!(&out[last_px..last_px + 3], &[4u8, 5, 6], "bottom-right pixel");
    }

    #[test]
    fn consecutive_calls_do_not_leak_pixels() {
        // 200×100 source → 400×400 target: scale=2.0, new_w=400, new_h=200; rows 200..399 are black padding.
        let mut lb = LetterBoxer::new((100, 200), (400, 400));

        let mut src1 = RgbImage::new(200, 100);
        src1.put_pixel(0, 0, image::Rgb([255, 0, 128]));
        let out1_data: Vec<u8> = lb.process(&src1).to_vec();
        assert_eq!(out1_data.len(), 400 * 400 * 3);
        // Row 200 (y=200) is the first padding row — must be black.
        let pad_row_offset = 200 * 400 * 3;
        assert_eq!(&out1_data[pad_row_offset..pad_row_offset + 3], &[0u8, 0, 0],
            "frame 1 padding row should be black");

        // Frame 2: all-black source — every output pixel must be black.
        let src2 = RgbImage::new(200, 100);
        let out2_data: Vec<u8> = lb.process(&src2).to_vec();
        assert_eq!(out2_data.len(), 400 * 400 * 3);
        assert_eq!(&out2_data[0..3], &[0u8, 0, 0],
            "frame 2 top-left should be black (no leak from frame 1)");
        assert_eq!(&out2_data[pad_row_offset..pad_row_offset + 3], &[0u8, 0, 0],
            "frame 2 padding row should be black");
    }
}
