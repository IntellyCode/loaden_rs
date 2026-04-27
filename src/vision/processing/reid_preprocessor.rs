//! Crop + resize person detections for OSNet ReID; f32/u32 casts safe within <=4K frame bounds.
#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss)]

use fast_image_resize::images::{Image as FirImage, ImageRef};
use fast_image_resize::{FilterType as FirFilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use image::RgbImage;
use ndarray::{Array2, Array4};

/// Target height for `OSNet` input.
pub const TARGET_HEIGHT: u32 = 256;
/// Target width for `OSNet` input.
pub const TARGET_WIDTH: u32 = 128;

/// Crop and resize person detections for `OSNet` re-identification.
pub struct ReIDPreprocessor {
    resizer: Resizer,
    dst: FirImage<'static>,
}

impl ReIDPreprocessor {
    #[must_use]
    pub fn new() -> Self {
        Self {
            resizer: Resizer::new(),
            dst: FirImage::new(TARGET_WIDTH, TARGET_HEIGHT, PixelType::U8x3),
        }
    }

    /// Crop and resize boxes from `frame` into `(N, TARGET_HEIGHT, TARGET_WIDTH, 3)`.
    #[must_use]
    pub fn preprocess(&mut self, frame: &RgbImage, boxes: &Array2<f32>) -> Array4<u8> {
        let n = boxes.nrows();
        let mut out = Array4::<u8>::zeros((n, TARGET_HEIGHT as usize, TARGET_WIDTH as usize, 3));
        let (frame_w, frame_h) = frame.dimensions();
        let out_slice = out.as_slice_mut().expect("contiguous");
        let crop_size = (TARGET_HEIGHT * TARGET_WIDTH * 3) as usize;
        let src = ImageRef::new(frame_w, frame_h, frame.as_raw(), PixelType::U8x3)
            .expect("fir src");
        for i in 0..n {
            let x1 = (boxes[[i, 0]] as u32).clamp(0, frame_w.saturating_sub(1));
            let y1 = (boxes[[i, 1]] as u32).clamp(0, frame_h.saturating_sub(1));
            let x2 = (boxes[[i, 2]] as u32).clamp(x1, frame_w);
            let y2 = (boxes[[i, 3]] as u32).clamp(y1, frame_h);
            let (crop_w, crop_h) = (x2 - x1, y2 - y1);
            if crop_w == 0 || crop_h == 0 { continue; }
            let opts = ResizeOptions::new()
                .crop(x1 as f64, y1 as f64, crop_w as f64, crop_h as f64)
                .resize_alg(ResizeAlg::Convolution(FirFilterType::Bilinear));
            self.resizer
                .resize(&src, &mut self.dst, &opts)
                .expect("fir resize");
            let i_offset = i * crop_size;
            out_slice[i_offset..i_offset + crop_size].copy_from_slice(self.dst.buffer());
        }
        out
    }
}

impl Default for ReIDPreprocessor {
    fn default() -> Self { Self::new() }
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
