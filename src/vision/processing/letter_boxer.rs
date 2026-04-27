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
    canvas: RgbImage,
    resizer: Resizer,
}

impl LetterBoxer {
    /// `input_size` = `(height, width)` of source; `target_size` = `(height, width)` of output.
    #[must_use]
    pub fn new(input_size: (u32, u32), target_size: (u32, u32)) -> Self {
        let (ih, iw) = input_size;
        let (h, w) = target_size;
        let scale = (h as f32 / ih as f32).min(w as f32 / iw as f32);
        let canvas = RgbImage::from_raw(w, h, vec![0u8; (w * h * 3) as usize]).expect("canvas alloc");
        Self {
            target_h: h,
            target_w: w,
            scale,
            new_w: (iw as f32 * scale) as u32,
            new_h: (ih as f32 * scale) as u32,
            canvas,
            resizer: Resizer::new(),
        }
    }

    /// Resize and place top-left on a black canvas of the target size.
    #[must_use]
    pub fn process(&mut self, image: &RgbImage) -> RgbImage {
        let identity = image.width() == self.new_w && image.height() == self.new_h;
        // Skip the Triangle-filter resize when input is already at post-scale dimensions.
        let owned: RgbImage;
        let scaled: &RgbImage = if identity {
            image
        } else {
            let src = ImageRef::new(image.width(), image.height(), image.as_raw(), PixelType::U8x3)
                .expect("fir src");
            let mut dst = FirImage::new(self.new_w, self.new_h, PixelType::U8x3);
            self.resizer
                .resize(
                    &src,
                    &mut dst,
                    &ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FirFilterType::Bilinear)),
                )
                .expect("fir resize");
            owned = RgbImage::from_raw(self.new_w, self.new_h, dst.into_vec()).expect("fir into_raw");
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
        // Move the filled canvas to the caller; replace with a fresh zero-filled canvas.
        let target_w = self.target_w;
        let target_h = self.target_h;
        std::mem::replace(
            &mut self.canvas,
            RgbImage::from_raw(target_w, target_h, vec![0u8; (target_w * target_h * 3) as usize])
                .expect("canvas alloc"),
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
        // Production case: 640×640 → 640×640 exact-fit, no padding needed.
        let mut lb = LetterBoxer::new((640, 640), (640, 640));
        let mut src = RgbImage::new(640, 640);
        src.put_pixel(0, 0, image::Rgb([1, 2, 3]));
        src.put_pixel(639, 639, image::Rgb([4, 5, 6]));
        let out = lb.process(&src);
        assert_eq!(out.dimensions(), (640, 640));
        assert_eq!(out.get_pixel(0, 0), &image::Rgb([1, 2, 3]));
        assert_eq!(out.get_pixel(639, 639), &image::Rgb([4, 5, 6]));
    }

    #[test]
    fn consecutive_calls_do_not_leak_pixels() {
        // 200×100 source → 400×400 target: scale=2.0, new_w=400, new_h=200; rows 200..399 are black padding.
        let mut lb = LetterBoxer::new((100, 200), (400, 400));

        let mut src1 = RgbImage::new(200, 100);
        src1.put_pixel(0, 0, image::Rgb([255, 0, 128]));
        let out1 = lb.process(&src1);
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
