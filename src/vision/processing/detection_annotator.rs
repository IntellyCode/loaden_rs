//! # Cast safety
//! Casts in this module are safe by domain invariants:
//! - Track coordinates (`[y1, x1, y2, x2]`) are pixel positions in a bounded
//!   camera frame (≤ 4K), so f32→i32 and (i32).max(1) as u32 are safe.
//! - `thickness` is a small u32 config value; t as i32 and 2*t as u32 are safe.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
)]

use image::{Rgb, RgbImage};
use imageproc::drawing::draw_hollow_rect_mut;
use imageproc::rect::Rect;

/// Draw tracked bounding boxes onto a frame.
///
/// # Text labels
/// Text labels (e.g. `"ID:42"`) are omitted from this implementation.
/// `imageproc::drawing::draw_text_mut` requires a caller-supplied font loaded
/// via the `ab_glyph` crate, which in turn needs a bundled `.ttf` file.
/// Adding a font file is left to a later commit once the runtime actually needs
/// on-frame labels.  The rectangle itself is drawn correctly.
pub struct DetectionAnnotator {
    /// RGB colour used for bounding-box lines.
    pub color: Rgb<u8>,
    /// Line thickness in pixels.
    pub thickness: u32,
}

impl DetectionAnnotator {
    /// Create a new [`DetectionAnnotator`] with the given colour and thickness.
    ///
    /// Mirrors Python default of `color=(0,255,0)` and `thickness=2`.
    #[must_use]
    pub fn new(color: Rgb<u8>, thickness: u32) -> Self {
        Self { color, thickness }
    }
}

impl Default for DetectionAnnotator {
    fn default() -> Self {
        Self::new(Rgb([0u8, 255, 0]), 2)
    }
}

impl DetectionAnnotator {
    /// Draw the bounding box for a single track onto `frame` in place.
    ///
    /// `track` must be at least 5 elements: `[y1, x1, y2, x2, track_id, ...]`
    /// in pixel coordinates (matching the Python layout).
    ///
    /// # Panics
    /// Panics if `track.len() < 5`.
    ///
    /// # Text labels omitted
    /// See the struct-level documentation for why `putText` is not ported here.
    pub fn process(&self, frame: &mut RgbImage, track: &[f32]) {
        assert!(
            track.len() >= 5,
            "track slice must have at least 5 elements [y1, x1, y2, x2, track_id]"
        );

        let y1 = track[0] as i32;
        let x1 = track[1] as i32;
        let y2 = track[2] as i32;
        let x2 = track[3] as i32;

        let width = (x2 - x1).max(1) as u32;
        let height = (y2 - y1).max(1) as u32;

        // Draw `thickness` nested hollow rects to simulate a thick border.
        for t in 0..self.thickness {
            let t = t as i32;
            let left = x1 + t;
            let top = y1 + t;
            let w = width.saturating_sub(2 * t as u32).max(1);
            let h = height.saturating_sub(2 * t as u32).max(1);

            let rect = Rect::at(left, top).of_size(w, h);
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
        let annotator = DetectionAnnotator::default();
        annotator.process(&mut frame, &[10.0, 10.0, 50.0, 50.0, 1.0]);
    }
}
