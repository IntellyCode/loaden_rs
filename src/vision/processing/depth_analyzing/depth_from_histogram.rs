//! Modal-depth estimator: depth of the most-populous histogram bin.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss, clippy::cast_sign_loss)]

use ndarray::Array2;
use crate::core::{CameraPoint, FramePoint};
use super::depth_analyzer::DepthAnalyzer;

/// Returns the mean depth of the most-populous bin in a fixed-width histogram over non-zero pixels.
pub struct DepthFromHistogram {
    pixel_range: u16,
}

impl DepthFromHistogram {
    /// Create an estimator whose bin width is `pixel_range` depth units (millimetres).
    #[must_use]
    pub fn new(pixel_range: u16) -> Self { Self { pixel_range } }
}

impl DepthAnalyzer for DepthFromHistogram {
    fn extract_depth(&self, depth: &Array2<u16>, fp1: FramePoint, fp2: FramePoint) -> CameraPoint {
        let (h, w) = (depth.shape()[0] as i32, depth.shape()[1] as i32);
        let x1 = fp1.x.clamp(0, w - 1);
        let x2 = fp2.x.clamp(0, w - 1);
        let y1 = fp1.y.clamp(0, h - 1);
        let y2 = fp2.y.clamp(0, h - 1);
        let (x1, x2) = (x1.min(x2), x1.max(x2));
        let (y1, y2) = (y1.min(y2), y1.max(y2));
        let mid_x = i32::midpoint(x1, x2);
        let mid_y = i32::midpoint(y1, y2);

        let region = depth.slice(ndarray::s![y1 as usize..=y2 as usize, x1 as usize..=x2 as usize]);
        let valid: Vec<u16> = region.iter().copied().filter(|&v| v != 0).collect();
        if valid.is_empty() {
            return CameraPoint { x: f64::from(mid_x), y: f64::from(mid_y), depth: 0.0 };
        }

        let min_val = *valid.iter().min().unwrap();
        let max_val = *valid.iter().max().unwrap();
        let bin_width = self.pixel_range.max(1);

        let num_bins = ((max_val - min_val) / bin_width + 1) as usize;
        let mut hist: Vec<usize> = vec![0usize; num_bins];
        for &v in &valid {
            let bin = ((v - min_val) / bin_width) as usize;
            hist[bin.min(num_bins - 1)] += 1;
        }

        let dominant_idx = hist.iter().enumerate().max_by_key(|&(_, &c)| c).map(|(i, _)| i).unwrap_or(0);

        let lo = min_val + dominant_idx as u16 * bin_width;
        let hi = lo + bin_width;
        let dominant_pixels: Vec<f64> = valid.iter()
            .copied()
            .filter(|&v| v >= lo && v < hi)
            .map(f64::from)
            .collect();

        let mean = dominant_pixels.iter().sum::<f64>() / dominant_pixels.len() as f64;
        CameraPoint { x: f64::from(mid_x), y: f64::from(mid_y), depth: mean / 1000.0 }
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;
    use super::*;

    fn fp(x: i32, y: i32) -> FramePoint { FramePoint { x, y } }

    #[test]
    fn test_depth_from_histogram_returns_zero_on_empty_region() {
        let d = Array2::<u16>::zeros((5, 5));
        let est = DepthFromHistogram::new(50);
        assert_eq!(est.extract_depth(&d, fp(0, 0), fp(4, 4)).depth, 0.0);
    }

    #[test]
    fn test_depth_from_histogram_returns_dominant_bin_mean() {
        // Many pixels near 2000 mm, a few near 5000 mm — dominant bin should be 2000.
        let mut data = vec![2000u16; 20];
        data.extend_from_slice(&[5000u16; 3]);
        let arr = Array2::from_shape_vec((1, 23), data).unwrap();
        let est = DepthFromHistogram::new(50);
        let cp = est.extract_depth(&arr, fp(0, 0), fp(22, 0));
        assert!((cp.depth - 2.0).abs() < 0.01, "expected ~2.0 m, got {}", cp.depth);
    }

    #[test]
    fn test_depth_from_histogram_single_nonzero_pixel() {
        let d = array![[0u16, 3000, 0]];
        let est = DepthFromHistogram::new(50);
        let cp = est.extract_depth(&d, fp(0, 0), fp(2, 0));
        assert!((cp.depth - 3.0).abs() < 1e-9);
    }

    #[test]
    fn test_depth_from_histogram_does_not_panic_on_oob_bbox() {
        let d = array![
            [1000u16, 2000, 3000],
            [4000,    5000, 6000],
            [7000,    8000, 9000],
        ];
        let est = DepthFromHistogram::new(50);
        let cp = est.extract_depth(&d, fp(0, 0), fp(10000, 10000));
        assert!(cp.depth > 0.0);
    }
}
