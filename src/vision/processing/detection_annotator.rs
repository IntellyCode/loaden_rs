//! Draw tracked bounding boxes onto frames; f32→i32/u32 casts safe within ≤4K pixel bounds.
#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_possible_wrap)]

use image::{Rgb, RgbImage};
use imageproc::drawing::draw_hollow_rect_mut;
use imageproc::rect::Rect;

/// Draw tracked bounding boxes onto a frame.
///
/// Text labels are omitted: `imageproc::drawing::draw_text_mut` requires a bundled `.ttf` font.
pub struct DetectionAnnotator {
    /// RGB colour for bounding-box lines.
    pub color: Rgb<u8>,
    /// Line thickness in pixels.
    pub thickness: u32,
}

impl DetectionAnnotator {
    #[must_use]
    pub fn new(color: Rgb<u8>, thickness: u32) -> Self { Self { color, thickness } }
}

impl Default for DetectionAnnotator {
    fn default() -> Self { Self::new(Rgb([0u8, 255, 0]), 2) }
}

impl DetectionAnnotator {
    /// Draw the bounding box for one track onto `frame`.
    ///
    /// `track` = `[y1, x1, y2, x2, track_id, ...]` in pixel coords.
    ///
    /// # Panics
    /// Panics if `track.len() < 5`.
    pub fn process(&self, frame: &mut RgbImage, track: &[f32]) {
        assert!(track.len() >= 5, "track slice must have at least 5 elements");
        let (y1, x1, y2, x2) = (track[0] as i32, track[1] as i32, track[2] as i32, track[3] as i32);
        let width = (x2 - x1).max(1) as u32;
        let height = (y2 - y1).max(1) as u32;
        for t in 0..self.thickness {
            let t = t as i32;
            let rect = Rect::at(x1 + t, y1 + t)
                .of_size(width.saturating_sub(2 * t as u32).max(1),
                         height.saturating_sub(2 * t as u32).max(1));
            draw_hollow_rect_mut(frame, rect, self.color);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_process_does_not_panic() {
        let mut frame = RgbImage::new(100, 100);
        DetectionAnnotator::default().process(&mut frame, &[10.0, 10.0, 50.0, 50.0, 1.0]);
    }
}
