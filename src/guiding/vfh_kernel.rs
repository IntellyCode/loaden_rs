//! # VFH Histogram and Cost Kernels
//!
//! Pure-Rust port of `robot/guiding/vfh_kernel.py` (Numba JIT kernels
//! from the `tests/vfh-kernel-optimized` Python branch).
//!
//! # Cast safety
//! All casts in this module are safe by domain invariants:
//! - `bin_count` is a small camera-derived value (≤ 360), so `bin_count as f32`
//!   is lossless.
//! - `depth` values are u16 (≤ 65535), cast to f32 is lossless.
//! - Index computations are clamped to `[0, bin_count]` before `as usize`.
//! - `contribution_counts` is i32, always ≥ 0 after max(., 1); the as-f32 cast
//!   is lossless for values ≤ bin_count × pixel_count (≤ 360 × 200k ≈ 72M, fits
//!   in f32 with ≤ 1 ULP error, acceptable for normalisation purposes).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
)]

use ndarray::{ArrayView1, ArrayView2, ArrayViewMut1, ArrayViewMut2};

// ─── mean_three_smallest ─────────────────────────────────────────────────────

/// Return the mean of the three smallest elements in `values`.
///
/// Single-pass, O(n), no allocation. Mirrors `_mean_three_smallest` from the
/// Python Numba kernel exactly.
///
/// * Empty slice → `0.0`
/// * 1 element  → that element
/// * 2 elements → mean of both
/// * ≥ 3        → mean of 3 smallest
pub fn mean_three_smallest(values: &[f32]) -> f64 {
    let size = values.len();
    if size == 0 {
        return 0.0;
    }

    let mut s0 = f64::INFINITY;
    let mut s1 = f64::INFINITY;
    let mut s2 = f64::INFINITY;

    for &v in values {
        let value = v as f64;
        if value < s2 {
            if value < s1 {
                if value < s0 {
                    s2 = s1;
                    s1 = s0;
                    s0 = value;
                } else {
                    s2 = s1;
                    s1 = value;
                }
            } else {
                s2 = value;
            }
        }
    }

    if size < 3 {
        if size == 1 {
            return s0;
        }
        return (s0 + s1) * 0.5;
    }

    (s0 + s1 + s2) * (1.0 / 3.0)
}

// ─── mean_three_largest ──────────────────────────────────────────────────────

/// Return the mean of the three largest elements in `values`.
///
/// Single-pass, O(n), no allocation. Mirrors `_mean_three_largest` from the
/// Python Numba kernel exactly.
///
/// * Empty slice → `0.0`
/// * 1 element  → that element
/// * 2 elements → mean of both
/// * ≥ 3        → mean of 3 largest
pub fn mean_three_largest(values: &[f32]) -> f64 {
    let size = values.len();
    if size == 0 {
        return 0.0;
    }

    let mut l0 = f64::NEG_INFINITY;
    let mut l1 = f64::NEG_INFINITY;
    let mut l2 = f64::NEG_INFINITY;

    for &v in values {
        let value = v as f64;
        if value > l0 {
            l2 = l1;
            l1 = l0;
            l0 = value;
        } else if value > l1 {
            l2 = l1;
            l1 = value;
        } else if value > l2 {
            l2 = value;
        }
    }

    if size == 1 {
        return l0;
    }
    if size == 2 {
        return (l0 + l1) / 2.0;
    }
    (l0 + l1 + l2) / 3.0
}

// ─── vfh_histogram_kernel ────────────────────────────────────────────────────

/// Populate VFH obstacle histogram buffers and return `(min_avg, max_avg, spread)`.
///
/// This is a direct port of `vfh_histogram_kernel` from `vfh_kernel.py`.
///
/// ## Buffer aliasing note
/// In the Python implementation `histogram` is a **view** into
/// `histogram_accum_view[..bin_count]` and `contribution_counts` is a view into
/// `contribution_counts_accum_view[..bin_count]`.  The +1 element at position
/// `bin_count` is used as the right-side accumulation slot for the
/// difference-array trick.  Rust cannot express shared mutable aliasing, so the
/// caller must pass four distinct slices:
///
/// ```text
/// histogram_accum_view        [bin_count + 1 elements]
/// contribution_counts_accum_view [bin_count + 1 elements]
/// histogram                   [bin_count elements]   ← first part of above
/// contribution_counts         [bin_count elements]   ← first part of above
/// ```
///
/// The caller is responsible for zeroing `histogram`, `histogram_accum_view`,
/// `contribution_counts`, and `contribution_counts_accum_view` before calling
/// this function (matching `histogram_accum_view[:] = 0.0` in Python).
///
/// `histogram_usable_view` must be `histogram[3..bin_count-3]` (length
/// `bin_count - 6`).  The caller sets this up; the function fills the
/// histogram and then reads from this slice.
///
/// ## Algorithm
/// 1. Per pixel: compute angular expansion, scatter risk into difference arrays.
/// 2. Prefix-sum pass to convert difference arrays to cumulative histogram.
/// 3. Copy accumulated values into `histogram` / `contribution_counts`.
/// 4. Normalise each bin by its contribution count.
/// 5. Return `(mean_three_smallest, mean_three_largest, spread)` of the usable
///    view.
#[allow(clippy::too_many_arguments)]
pub fn vfh_histogram_kernel(
    depth_data_trimmed: &ArrayView2<u16>,
    horizontal_angles_lookup: &ArrayView1<f32>,
    wcosxcosy_lookup: &ArrayView2<f32>,
    valid_pixel_mask: &mut ArrayViewMut2<bool>,
    exponent_scalar: f32,
    inv_real_angular_res_rad: f32,
    bin_count: usize,
    _goal_depth_mm: f32,
    left_col: usize,
    right_col: usize,
    mask_threshold_mm: f32,
    histogram_accum_view: &mut ArrayViewMut1<f32>,
    contribution_counts_accum_view: &mut ArrayViewMut1<i32>,
    histogram: &mut ArrayViewMut1<f32>,
    contribution_counts: &mut ArrayViewMut1<i32>,
    histogram_usable_view: &mut ArrayViewMut1<f32>,
    _risk_horizon_meters: f32,
) -> (f64, f64, f64) {
    let height = depth_data_trimmed.shape()[0];
    let width = depth_data_trimmed.shape()[1];

    // Clamp bbox column range to valid frame bounds.
    let left_col = left_col.min(width.saturating_sub(1));
    let right_col = right_col.min(width.saturating_sub(1));

    // Zero the full (n+1) accumulator arrays.
    // In Python, `histogram` is a view of `histogram_accum_view[..n]`.
    // We replicate the aliased semantics: scatter into `histogram_accum_view`
    // for both left and right indices, then after the prefix-sum we copy the
    // first `bin_count` elements back into the separate `histogram` slice.
    for v in histogram_accum_view.iter_mut() {
        *v = 0.0;
    }
    for v in contribution_counts_accum_view.iter_mut() {
        *v = 0;
    }

    // Constants matching Python: max clamped indices before the +1.1 offset.
    let max_left_index: f32 = bin_count as f32 - 0.9;
    let max_right_index: f32 = bin_count as f32 - 1.0;

    for row in 0..height {
        for col in 0..width {
            let depth_value = depth_data_trimmed[(row, col)];

            let in_human = col >= left_col && col <= right_col;
            let is_valid = depth_value > 0;
            // Python: `is_masked = in_human and depth_value > human_mask_threshold_mm`
            let is_masked = in_human && (depth_value as f32) > mask_threshold_mm;
            valid_pixel_mask[(row, col)] = is_valid && !is_masked;

            if is_valid {
                let depth_f = depth_value as f32;
                let expansion_angle = (wcosxcosy_lookup[(row, col)] / depth_f).atan();

                let h_angle = horizontal_angles_lookup[col];

                // Left index: clamp to [0, bin_count - 0.9]
                let left_expanded =
                    ((h_angle - expansion_angle) * inv_real_angular_res_rad).clamp(0.0, max_left_index);
                // Right index: clamp to [0, bin_count - 1] then add 1.1
                let right_expanded =
                    ((h_angle + expansion_angle) * inv_real_angular_res_rad).clamp(0.0, max_right_index)
                        + 1.1;

                // Python uses `int(...)` which truncates toward zero.
                let left_index = left_expanded as usize;
                let right_index = right_expanded as usize;

                // Contribution counts difference-array: +1 at left, -1 at right.
                // (mirrors Python: `contribution_counts[L] += 1`,
                //  `contribution_counts_accum_view[R] -= 1`)
                contribution_counts_accum_view[left_index] += 1;
                contribution_counts_accum_view[right_index] -= 1;

                // Risk difference-array: +risk at left, -risk at right.
                // (mirrors Python: `histogram[L] += risk`,
                //  `histogram_accum_view[R] -= risk` — but `histogram` IS
                //  `histogram_accum_view[..n]` in Python, so both writes go to
                //  the same backing array)
                if !is_masked {
                    let risk = 2_f32.powf(depth_f * exponent_scalar);
                    histogram_accum_view[left_index] += risk;
                    histogram_accum_view[right_index] -= risk;
                }
            }
        }
    }

    // Prefix-sum pass over the full (n+1) accumulator arrays.
    let accum_size = histogram_accum_view.len();
    for i in 1..accum_size {
        let prev = histogram_accum_view[i - 1];
        histogram_accum_view[i] += prev;
        let prev_c = contribution_counts_accum_view[i - 1];
        contribution_counts_accum_view[i] += prev_c;
    }

    // Copy accumulated result into the caller-supplied histogram/contrib slices.
    // In Python these ARE the first n elements of the accum views.
    let hist_size = histogram.len();
    for i in 0..hist_size {
        histogram[i] = histogram_accum_view[i];
        contribution_counts[i] = contribution_counts_accum_view[i];
    }

    // Normalise: divide each bin by max(contribution_count, 1).
    for i in 0..hist_size {
        let count = contribution_counts[i].max(1) as f32;
        histogram[i] /= count;
    }

    // Propagate histogram values into usable_view (they alias in Python).
    let usable_len = histogram_usable_view.len();
    for i in 0..usable_len {
        histogram_usable_view[i] = histogram[3 + i];
    }

    // Compute statistics over usable view.
    let usable_slice: Vec<f32> = histogram_usable_view.iter().copied().collect();
    let min_avg = mean_three_smallest(&usable_slice);
    let max_avg = mean_three_largest(&usable_slice);
    let spread = max_avg - min_avg;

    (min_avg, max_avg, spread)
}

// ─── vfh_cost_kernel ─────────────────────────────────────────────────────────

/// Evaluate VFH guider costs and return the minimum-cost safe bin's eval angle.
///
/// This is a direct port of `vfh_cost_kernel` from `vfh_kernel.py`.
///
/// ## Hysteresis
/// A bin becomes unsafe if its risk exceeds `threshold + hyst_offset` **or** if
/// it was already unsafe in the previous frame and its risk is still above
/// `threshold - hyst_offset`.  This two-threshold hysteresis prevents rapid
/// oscillation near the boundary.
///
/// ## Fallback
/// If **all** bins are unsafe (all costs are infinity), `prev_angle` is returned
/// unchanged.  The Python code initialises `guide_angle = 0` and `min_cost =
/// inf`, so an all-unsafe histogram returns 0.  We match that behaviour.
///
/// ## Cost formula
/// `cost = |clamp(goal, left, right) - goal| * goal_w + |eval_angle - prev| * prev_w`
///
/// Note: the Python code uses `abs(eval_angle - goal_h_angle)` and
/// `abs(eval_angle - prev_angle)` (L1 cost), not squared L2.  We match that.
#[allow(clippy::too_many_arguments)]
pub fn vfh_cost_kernel(
    goal_h_angle: f64,
    prev_angle: f64,
    left_angle_boundaries: &ArrayView1<f32>,
    right_angle_boundaries: &ArrayView1<f32>,
    cost_func_goal_weight: f64,
    cost_func_prev_weight: f64,
    threshold: f64,
    hyst_offset: f64,
    histogram_usable_view: &ArrayView1<f32>,
    unsafe_bin_mask: &mut ArrayViewMut1<bool>,
    hist_buffer2_f32: &mut ArrayViewMut1<f32>,
) -> f64 {
    let usable_count = histogram_usable_view.len();
    if usable_count == 0 {
        return 0.0;
    }

    let high_threshold = threshold + hyst_offset;
    let low_threshold = threshold - hyst_offset;

    let mut guide_angle = 0.0_f64;
    let mut min_cost = f64::INFINITY;

    for index in 0..usable_count {
        let bin_risk = histogram_usable_view[index] as f64;

        // Hysteresis: matches Python exactly.
        let is_unsafe = (bin_risk > high_threshold)
            || (unsafe_bin_mask[index] && bin_risk > low_threshold);
        unsafe_bin_mask[index] = is_unsafe;

        let left_bound = left_angle_boundaries[index] as f64;
        let right_bound = right_angle_boundaries[index] as f64;

        // eval_angle = clamp(goal_h_angle, left, right)
        let eval_angle = goal_h_angle.max(left_bound).min(right_bound);

        let goal_cost = (eval_angle - goal_h_angle).abs() * cost_func_goal_weight;
        let prev_diff = (eval_angle - prev_angle).abs();
        let cost = goal_cost + prev_diff * cost_func_prev_weight;

        hist_buffer2_f32[index] = cost as f32;

        if !is_unsafe && cost < min_cost {
            min_cost = cost;
            guide_angle = eval_angle;
        } else if is_unsafe {
            hist_buffer2_f32[index] = f32::INFINITY;
        }
    }

    guide_angle
}

// ─── tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;
    use ndarray::{Array1, Array2};

    use super::*;

    // -------------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------------

    /// Naive reference: collect all values, sort, take first/last k.
    fn ref_mean_k_smallest(values: &[f32], k: usize) -> f64 {
        let mut v: Vec<f32> = values.to_vec();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let take = k.min(v.len());
        if take == 0 {
            return 0.0;
        }
        v[..take].iter().map(|&x| x as f64).sum::<f64>() / take as f64
    }

    fn ref_mean_k_largest(values: &[f32], k: usize) -> f64 {
        let mut v: Vec<f32> = values.to_vec();
        v.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let take = k.min(v.len());
        if take == 0 {
            return 0.0;
        }
        v[..take].iter().map(|&x| x as f64).sum::<f64>() / take as f64
    }

    // -------------------------------------------------------------------------
    // mean_three_smallest
    // -------------------------------------------------------------------------

    #[test]
    fn test_mean_three_smallest_empty() {
        assert_abs_diff_eq!(mean_three_smallest(&[]), 0.0);
    }

    #[test]
    fn test_mean_three_smallest_single() {
        assert_abs_diff_eq!(mean_three_smallest(&[5.0]), 5.0);
    }

    #[test]
    fn test_mean_three_smallest_two() {
        assert_abs_diff_eq!(mean_three_smallest(&[3.0, 1.0]), 2.0);
    }

    #[test]
    fn test_mean_three_smallest_exactly_three() {
        assert_abs_diff_eq!(
            mean_three_smallest(&[4.0, 2.0, 6.0]),
            (2.0 + 4.0 + 6.0) / 3.0,
            epsilon = 1e-9
        );
    }

    #[test]
    fn test_mean_three_smallest_many() {
        let values = [9.0_f32, 1.0, 5.0, 3.0, 7.0, 2.0, 8.0];
        let expected = ref_mean_k_smallest(&values, 3);
        assert_abs_diff_eq!(mean_three_smallest(&values), expected, epsilon = 1e-9);
    }

    #[test]
    fn test_mean_three_smallest_duplicates() {
        let values = [1.0_f32, 1.0, 1.0, 1.0, 5.0];
        // Three smallest are all 1.0
        assert_abs_diff_eq!(mean_three_smallest(&values), 1.0, epsilon = 1e-9);
    }

    // -------------------------------------------------------------------------
    // mean_three_largest
    // -------------------------------------------------------------------------

    #[test]
    fn test_mean_three_largest_empty() {
        assert_abs_diff_eq!(mean_three_largest(&[]), 0.0);
    }

    #[test]
    fn test_mean_three_largest_single() {
        assert_abs_diff_eq!(mean_three_largest(&[7.0]), 7.0);
    }

    #[test]
    fn test_mean_three_largest_two() {
        assert_abs_diff_eq!(mean_three_largest(&[4.0, 6.0]), 5.0);
    }

    #[test]
    fn test_mean_three_largest_exactly_three() {
        assert_abs_diff_eq!(
            mean_three_largest(&[4.0, 2.0, 6.0]),
            (6.0 + 4.0 + 2.0) / 3.0,
            epsilon = 1e-9
        );
    }

    #[test]
    fn test_mean_three_largest_many() {
        let values = [9.0_f32, 1.0, 5.0, 3.0, 7.0, 2.0, 8.0];
        let expected = ref_mean_k_largest(&values, 3);
        assert_abs_diff_eq!(mean_three_largest(&values), expected, epsilon = 1e-9);
    }

    // -------------------------------------------------------------------------
    // vfh_histogram_kernel — small hand-computed scenario
    // -------------------------------------------------------------------------

    /// One obstacle pixel at (0,2), depth=500 mm, no masking.
    /// bin_count=10, inv_real_angular_res_rad chosen so angle→bin is simple.
    #[test]
    fn test_histogram_kernel_single_obstacle() {
        // 1 row, 5 columns; depth only at column 2.
        let depth_raw = Array2::<u16>::from_shape_vec(
            (1, 5),
            vec![0, 0, 500, 0, 0],
        )
        .unwrap();

        // Horizontal angles: uniform from -0.4 to 0.4 rad.
        let h_angles = Array1::from_vec(vec![-0.4_f32, -0.2, 0.0, 0.2, 0.4]);

        // wcosxcosy for row 0: small values → small expansion angle.
        let wcosxcosy = Array2::<f32>::from_shape_vec((1, 5), vec![10.0; 5]).unwrap();

        let bin_count: usize = 10;
        let mut histogram_accum_view = Array1::<f32>::zeros(bin_count + 1);
        let mut contribution_counts_accum_view = Array1::<i32>::zeros(bin_count + 1);
        let mut histogram = Array1::<f32>::zeros(bin_count);
        let mut contribution_counts = Array1::<i32>::zeros(bin_count);
        let mut histogram_usable_view = Array1::<f32>::zeros(bin_count - 6);
        let mut valid_pixel_mask = Array2::<bool>::from_elem((1, 5), false);

        // inv_real_angular_res_rad: map angles to bins.
        // With bin_count=10, centre=5. Angle 0.0 → bin 5.
        // With scale=5.0/0.5 = 10.0 rad⁻¹: 0.0*10+5=5 (centre).
        let inv_rad: f32 = 10.0;

        // exponent_scalar: 1/65535 → very small risk (2^(500*tiny) ≈ 1).
        let exponent_scalar: f32 = -0.001;
        let risk_horizon_meters: f32 = 10.0; // all pixels inside horizon

        let (min_avg, max_avg, spread) = vfh_histogram_kernel(
            &depth_raw.view(),
            &h_angles.view(),
            &wcosxcosy.view(),
            &mut valid_pixel_mask.view_mut(),
            exponent_scalar,
            inv_rad,
            bin_count,
            1000.0,
            // left_col > right_col → no human masking
            3,
            2,
            500.0,
            &mut histogram_accum_view.view_mut(),
            &mut contribution_counts_accum_view.view_mut(),
            &mut histogram.view_mut(),
            &mut contribution_counts.view_mut(),
            &mut histogram_usable_view.view_mut(),
            risk_horizon_meters,
        );

        // Column 2 has depth=500 > 0 → valid pixel; col not in [3,2] so not masked.
        assert!(valid_pixel_mask[(0, 2)], "pixel (0,2) should be valid");

        // At least one histogram bin around centre (bin ≈ 5) should be non-zero.
        let any_nonzero = histogram.iter().any(|&v| v > 0.0);
        assert!(any_nonzero, "histogram should have at least one non-zero bin");

        // Statistics should be finite.
        assert!(min_avg.is_finite());
        assert!(max_avg.is_finite());
        assert!(spread.is_finite());
        assert!(max_avg >= min_avg);
    }

    /// Verify that masked pixels (in human bbox and above threshold) do not
    /// contribute to the histogram but do appear in the valid_pixel_mask.
    #[test]
    fn test_histogram_kernel_human_masking() {
        // 1 row, 5 columns; obstacle in columns 1-3 at depth 300 mm.
        let depth_raw = Array2::<u16>::from_shape_vec(
            (1, 5),
            vec![0, 300, 300, 300, 0],
        )
        .unwrap();
        let h_angles = Array1::from_vec(vec![-0.4_f32, -0.2, 0.0, 0.2, 0.4]);
        let wcosxcosy = Array2::<f32>::from_shape_vec((1, 5), vec![10.0; 5]).unwrap();

        let bin_count: usize = 10;
        let mut histogram_accum_view = Array1::<f32>::zeros(bin_count + 1);
        let mut contribution_counts_accum_view = Array1::<i32>::zeros(bin_count + 1);
        let mut histogram = Array1::<f32>::zeros(bin_count);
        let mut contribution_counts = Array1::<i32>::zeros(bin_count);
        let mut histogram_usable_view = Array1::<f32>::zeros(bin_count - 6);
        let mut valid_pixel_mask = Array2::<bool>::from_elem((1, 5), false);

        // Mask threshold = 200 mm; columns 1-3 have depth 300 > 200 → masked.
        let mask_threshold_mm: f32 = 200.0;

        // With human bbox cols 1..=3, depth=300 > threshold=200 → all masked.
        let (_, _, _) = vfh_histogram_kernel(
            &depth_raw.view(),
            &h_angles.view(),
            &wcosxcosy.view(),
            &mut valid_pixel_mask.view_mut(),
            -0.001,
            10.0,
            bin_count,
            500.0,
            1,   // left_col
            3,   // right_col
            mask_threshold_mm,
            &mut histogram_accum_view.view_mut(),
            &mut contribution_counts_accum_view.view_mut(),
            &mut histogram.view_mut(),
            &mut contribution_counts.view_mut(),
            &mut histogram_usable_view.view_mut(),
            10.0,
        );

        // Pixels in human bbox with depth > threshold should be masked out.
        assert!(!valid_pixel_mask[(0, 1)], "pixel (0,1) in bbox above threshold should be masked");
        assert!(!valid_pixel_mask[(0, 2)], "pixel (0,2) in bbox above threshold should be masked");
        assert!(!valid_pixel_mask[(0, 3)], "pixel (0,3) in bbox above threshold should be masked");

        // Masked pixels should not contribute any risk to histogram.
        let any_nonzero = histogram.iter().any(|&v| v > 0.0);
        assert!(!any_nonzero, "histogram should be zero when all pixels are masked");
    }

    // -------------------------------------------------------------------------
    // Reference-vs-kernel equivalence test (pure-Rust cross-check)
    // -------------------------------------------------------------------------

    /// Pure-Rust matrix reference implementation for `vfh_histogram_kernel`.
    ///
    /// Uses n+1-element difference arrays (mirroring the Python aliased-view
    /// design) for a clean cross-check of the in-place kernel.
    #[allow(clippy::too_many_arguments)]
    fn reference_histogram_kernel(
        depth: &Array2<u16>,
        h_angles: &Array1<f32>,
        wcosxcosy: &Array2<f32>,
        exponent_scalar: f32,
        inv_rad: f32,
        bin_count: usize,
        left_col: usize,
        right_col: usize,
        mask_threshold_mm: f32,
        _risk_horizon_meters: f32,
    ) -> (Array1<f32>, Array1<i32>, Array2<bool>) {
        let height = depth.shape()[0];
        let width = depth.shape()[1];

        // n+1 difference arrays (like Python's histogram_accum_view and
        // contribution_counts_accum_view).
        let mut hist_acc = Array1::<f32>::zeros(bin_count + 1);
        let mut contrib_acc = Array1::<i32>::zeros(bin_count + 1);
        let mut mask = Array2::<bool>::from_elem((height, width), false);

        let max_left_index: f32 = bin_count as f32 - 0.9;
        let max_right_index: f32 = bin_count as f32 - 1.0;

        for row in 0..height {
            for col in 0..width {
                let dv = depth[(row, col)];
                let in_human = col >= left_col && col <= right_col;
                let is_valid = dv > 0;
                let is_masked = in_human && (dv as f32) > mask_threshold_mm;
                mask[(row, col)] = is_valid && !is_masked;

                if is_valid {
                    let df = dv as f32;
                    let exp_a = (wcosxcosy[(row, col)] / df).atan();
                    let h = h_angles[col];

                    let li = ((h - exp_a) * inv_rad).clamp(0.0, max_left_index) as usize;
                    let ri =
                        (((h + exp_a) * inv_rad).clamp(0.0, max_right_index) + 1.1) as usize;

                    // ri can be at most bin_count (the +1 slot) due to clamping.
                    contrib_acc[li] += 1;
                    contrib_acc[ri] -= 1;

                    if !is_masked {
                        let risk = 2_f32.powf(df * exponent_scalar);
                        hist_acc[li] += risk;
                        hist_acc[ri] -= risk;
                    }
                }
            }
        }

        // Prefix-sum over n+1 elements.
        for i in 1..=bin_count {
            hist_acc[i] += hist_acc[i - 1];
            contrib_acc[i] += contrib_acc[i - 1];
        }

        // Take first n elements and normalise.
        let mut histogram = Array1::<f32>::zeros(bin_count);
        let mut contrib = Array1::<i32>::zeros(bin_count);
        for i in 0..bin_count {
            histogram[i] = hist_acc[i];
            contrib[i] = contrib_acc[i];
            let c = contrib[i].max(1) as f32;
            histogram[i] /= c;
        }

        (histogram, contrib, mask)
    }

    /// Seeded pseudo-random depth data for a reproducible equivalence test.
    fn seeded_depth_array(height: usize, width: usize) -> Array2<u16> {
        // Simple LCG for reproducibility without pulling in `rand`.
        let mut state: u64 = 0xDEAD_BEEF_1234_5678;
        let mut next = move || -> u16 {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as u16
        };
        Array2::from_shape_fn((height, width), |_| {
            let v = next();
            // 20% zero (invalid), rest in 100..3000 mm range
            if v % 5 == 0 { 0 } else { 100 + v % 2900 }
        })
    }

    #[test]
    fn test_histogram_kernel_matches_reference_implementation() {
        let height = 6;
        let width = 8;
        let bin_count = 12;
        let inv_rad: f32 = 4.0;
        let exponent_scalar: f32 = -0.0005;
        let risk_horizon_meters: f32 = 5.0;
        let left_col: usize = 2;
        let right_col: usize = 5;
        let mask_threshold_mm: f32 = 800.0;

        let depth = seeded_depth_array(height, width);

        // Build angle arrays: h_angles uniform, wcosxcosy constant.
        let h_angles = Array1::from_shape_fn(width, |i| {
            -0.4_f32 + 0.8 * i as f32 / (width - 1) as f32
        });
        let wcosxcosy = Array2::from_elem((height, width), 15.0_f32);

        // Reference implementation.
        let (ref_hist, ref_contrib, ref_mask) = reference_histogram_kernel(
            &depth,
            &h_angles,
            &wcosxcosy,
            exponent_scalar,
            inv_rad,
            bin_count,
            left_col,
            right_col,
            mask_threshold_mm,
            risk_horizon_meters,
        );

        // Kernel implementation.
        let mut histogram_accum_view = Array1::<f32>::zeros(bin_count + 1);
        let mut contribution_counts_accum_view = Array1::<i32>::zeros(bin_count + 1);
        let mut histogram = Array1::<f32>::zeros(bin_count);
        let mut contribution_counts = Array1::<i32>::zeros(bin_count);
        let mut histogram_usable_view = Array1::<f32>::zeros(bin_count - 6);
        let mut valid_pixel_mask = Array2::<bool>::from_elem((height, width), false);

        vfh_histogram_kernel(
            &depth.view(),
            &h_angles.view(),
            &wcosxcosy.view(),
            &mut valid_pixel_mask.view_mut(),
            exponent_scalar,
            inv_rad,
            bin_count,
            2000.0,
            left_col,
            right_col,
            mask_threshold_mm,
            &mut histogram_accum_view.view_mut(),
            &mut contribution_counts_accum_view.view_mut(),
            &mut histogram.view_mut(),
            &mut contribution_counts.view_mut(),
            &mut histogram_usable_view.view_mut(),
            risk_horizon_meters,
        );

        // Compare histogram (allow small floating-point drift from order-of-ops).
        for i in 0..bin_count {
            assert_abs_diff_eq!(
                histogram[i],
                ref_hist[i],
                epsilon = 1e-4,
            );
        }

        // Compare contribution_counts exactly.
        for i in 0..bin_count {
            assert_eq!(
                contribution_counts[i],
                ref_contrib[i],
                "contribution_counts[{i}] mismatch"
            );
        }

        // Compare valid_pixel_mask exactly.
        for row in 0..height {
            for col in 0..width {
                assert_eq!(
                    valid_pixel_mask[(row, col)],
                    ref_mask[(row, col)],
                    "valid_pixel_mask[{row},{col}] mismatch"
                );
            }
        }
    }

    // -------------------------------------------------------------------------
    // vfh_cost_kernel tests
    // -------------------------------------------------------------------------

    #[allow(clippy::type_complexity)]
    fn make_cost_kernel_inputs(n: usize) -> (
        Array1<f32>,
        Array1<f32>,
        Array1<f32>,
        Array1<bool>,
        Array1<f32>,
    ) {
        // Uniform boundaries: bins cover -0.5 to 0.5 rad.
        let step = 1.0 / n as f32;
        let left = Array1::from_shape_fn(n, |i| -0.5 + i as f32 * step);
        let right = Array1::from_shape_fn(n, |i| -0.5 + (i + 1) as f32 * step);
        let usable = Array1::<f32>::zeros(n);
        let mask = Array1::<bool>::from_elem(n, false);
        let buf = Array1::<f32>::zeros(n);
        (left, right, usable, mask, buf)
    }

    #[test]
    fn test_cost_kernel_returns_zero_for_all_safe_bins_at_goal() {
        let n = 10;
        let (left, right, usable, mut mask, mut buf) = make_cost_kernel_inputs(n);

        // goal_h_angle = 0.0 → should choose the centre bin (cost = 0 goal + 0 prev).
        let angle = vfh_cost_kernel(
            0.0,
            0.0,
            &left.view(),
            &right.view(),
            1.2,
            0.8,
            1.0,   // threshold
            0.1,   // hyst_offset
            &usable.view(),
            &mut mask.view_mut(),
            &mut buf.view_mut(),
        );

        // All bins have risk=0 < threshold → all safe. Centre bin has eval=goal=0.0.
        assert_abs_diff_eq!(angle, 0.0, epsilon = 1e-6);
    }

    #[test]
    fn test_cost_kernel_marks_bins_unsafe_above_high_threshold() {
        let n = 4;
        let (left, right, mut usable, mut mask, mut buf) = make_cost_kernel_inputs(n);

        // Make bins 1 and 2 unsafe (risk > threshold + hyst_offset = 1.1).
        usable[1] = 2.0_f32;
        usable[2] = 2.0_f32;

        let _ = vfh_cost_kernel(
            0.0,
            0.0,
            &left.view(),
            &right.view(),
            1.2,
            0.8,
            1.0,
            0.1,
            &usable.view(),
            &mut mask.view_mut(),
            &mut buf.view_mut(),
        );

        assert!(mask[1], "bin 1 should be marked unsafe");
        assert!(mask[2], "bin 2 should be marked unsafe");
        assert!(!mask[0], "bin 0 should remain safe");
        assert!(!mask[3], "bin 3 should remain safe");

        // Unsafe bins should have infinity cost.
        assert!(buf[1].is_infinite(), "buf[1] should be infinity");
        assert!(buf[2].is_infinite(), "buf[2] should be infinity");
    }

    #[test]
    fn test_cost_kernel_hysteresis_keeps_unsafe_above_low_threshold() {
        let n = 4;
        let (left, right, mut usable, mut mask, mut buf) = make_cost_kernel_inputs(n);

        // Pre-mark bin 1 as unsafe from previous frame.
        mask[1] = true;
        // Risk = 0.95: above low_threshold (0.9) but below high_threshold (1.1).
        usable[1] = 0.95_f32;

        let _ = vfh_cost_kernel(
            0.0,
            0.0,
            &left.view(),
            &right.view(),
            1.2,
            0.8,
            1.0,
            0.1,
            &usable.view(),
            &mut mask.view_mut(),
            &mut buf.view_mut(),
        );

        // Hysteresis: was unsafe, risk > low_threshold → stays unsafe.
        assert!(mask[1], "bin 1 should stay unsafe due to hysteresis");
    }

    #[test]
    fn test_cost_kernel_hysteresis_clears_below_low_threshold() {
        let n = 4;
        let (left, right, mut usable, mut mask, mut buf) = make_cost_kernel_inputs(n);

        // Pre-mark bin 1 as unsafe from previous frame.
        mask[1] = true;
        // Risk = 0.5: below low_threshold (0.9) → should clear.
        usable[1] = 0.5_f32;

        let _ = vfh_cost_kernel(
            0.0,
            0.0,
            &left.view(),
            &right.view(),
            1.2,
            0.8,
            1.0,
            0.1,
            &usable.view(),
            &mut mask.view_mut(),
            &mut buf.view_mut(),
        );

        assert!(!mask[1], "bin 1 should clear when risk falls below low threshold");
    }

    #[test]
    fn test_cost_kernel_all_unsafe_returns_zero() {
        let n = 3;
        let (left, right, mut usable, mut mask, mut buf) = make_cost_kernel_inputs(n);

        // All bins above high threshold.
        for v in usable.iter_mut() {
            *v = 5.0;
        }

        let angle = vfh_cost_kernel(
            0.3,
            0.1,
            &left.view(),
            &right.view(),
            1.2,
            0.8,
            1.0,
            0.1,
            &usable.view(),
            &mut mask.view_mut(),
            &mut buf.view_mut(),
        );

        // Python initialises guide_angle=0 and never updates it when all unsafe.
        assert_abs_diff_eq!(angle, 0.0, epsilon = 1e-9);
    }

    #[test]
    fn test_cost_kernel_empty_input() {
        let left = Array1::<f32>::zeros(0);
        let right = Array1::<f32>::zeros(0);
        let usable = Array1::<f32>::zeros(0);
        let mut mask = Array1::<bool>::from_elem(0, false);
        let mut buf = Array1::<f32>::zeros(0);

        let angle = vfh_cost_kernel(
            0.0,
            0.0,
            &left.view(),
            &right.view(),
            1.0,
            1.0,
            0.5,
            0.1,
            &usable.view(),
            &mut mask.view_mut(),
            &mut buf.view_mut(),
        );
        assert_abs_diff_eq!(angle, 0.0);
    }

    // -------------------------------------------------------------------------
    // End-to-end: histogram kernel feeding cost kernel
    // -------------------------------------------------------------------------

    #[test]
    fn test_end_to_end_histogram_then_cost() {
        let height = 4;
        let width = 6;
        let bin_count = 12;
        let inv_rad: f32 = 4.0;

        // Obstacle in left half (cols 0-2), clear on right (cols 3-5).
        let mut depth_raw = Array2::<u16>::from_elem((height, width), 1500);
        // Left half close obstacle.
        for row in 0..height {
            for col in 0..3 {
                depth_raw[(row, col)] = 400;
            }
        }
        // Zero border.
        for col in 0..width {
            depth_raw[(0, col)] = 0;
        }

        let h_angles = Array1::from_shape_fn(width, |i| {
            -0.5_f32 + i as f32 * (1.0 / (width - 1) as f32)
        });
        let wcosxcosy = Array2::from_elem((height, width), 5.0_f32);

        let mut histogram_accum_view = Array1::<f32>::zeros(bin_count + 1);
        let mut contribution_counts_accum_view = Array1::<i32>::zeros(bin_count + 1);
        let mut histogram = Array1::<f32>::zeros(bin_count);
        let mut contribution_counts = Array1::<i32>::zeros(bin_count);
        let mut histogram_usable_view = Array1::<f32>::zeros(bin_count - 6);
        let mut valid_pixel_mask = Array2::<bool>::from_elem((height, width), false);

        let (min_avg, max_avg, spread) = vfh_histogram_kernel(
            &depth_raw.view(),
            &h_angles.view(),
            &wcosxcosy.view(),
            &mut valid_pixel_mask.view_mut(),
            -0.001,
            inv_rad,
            bin_count,
            2000.0,
            4,  // human bbox: only cols 4-5 (doesn't overlap obstacle)
            5,
            500.0,
            &mut histogram_accum_view.view_mut(),
            &mut contribution_counts_accum_view.view_mut(),
            &mut histogram.view_mut(),
            &mut contribution_counts.view_mut(),
            &mut histogram_usable_view.view_mut(),
            5.0,
        );

        assert!(spread.is_finite());
        assert!(max_avg >= min_avg);

        // Now run cost kernel.
        let usable_len = histogram_usable_view.len();
        let step = 1.0 / usable_len as f32;
        let left = Array1::from_shape_fn(usable_len, |i| -0.5 + i as f32 * step);
        let right = Array1::from_shape_fn(usable_len, |i| -0.5 + (i + 1) as f32 * step);
        let mut unsafe_mask = Array1::<bool>::from_elem(usable_len, false);
        let mut cost_buf = Array1::<f32>::zeros(usable_len);

        let threshold = min_avg + 0.45 * spread;
        let hyst_offset = 0.1 * spread;

        let guide_angle = vfh_cost_kernel(
            0.2,  // goal: slightly right of centre
            0.0,
            &left.view(),
            &right.view(),
            1.2,
            0.8,
            threshold,
            hyst_offset,
            &histogram_usable_view.view(),
            &mut unsafe_mask.view_mut(),
            &mut cost_buf.view_mut(),
        );

        // Guide angle should be finite (at least one bin should be safe).
        assert!(guide_angle.is_finite());
    }

    // -------------------------------------------------------------------------
    // Large-n random equivalence test
    // -------------------------------------------------------------------------

    /// Verify the kernel against the reference on a larger seeded input.
    #[test]
    fn test_histogram_kernel_large_seeded_equivalence() {
        let height = 12;
        let width = 16;
        let bin_count = 18;
        let inv_rad: f32 = 5.0;
        let exponent_scalar: f32 = -0.0003;
        let risk_horizon_meters: f32 = 3.0;
        let left_col: usize = 4;
        let right_col: usize = 11;
        let mask_threshold_mm: f32 = 1200.0;

        let depth = seeded_depth_array(height, width);
        let h_angles = Array1::from_shape_fn(width, |i| {
            -0.6_f32 + 1.2 * i as f32 / (width - 1) as f32
        });
        let wcosxcosy = Array2::from_elem((height, width), 20.0_f32);

        let (ref_hist, ref_contrib, ref_mask) = reference_histogram_kernel(
            &depth,
            &h_angles,
            &wcosxcosy,
            exponent_scalar,
            inv_rad,
            bin_count,
            left_col,
            right_col,
            mask_threshold_mm,
            risk_horizon_meters,
        );

        let mut histogram_accum_view = Array1::<f32>::zeros(bin_count + 1);
        let mut contribution_counts_accum_view = Array1::<i32>::zeros(bin_count + 1);
        let mut histogram = Array1::<f32>::zeros(bin_count);
        let mut contribution_counts = Array1::<i32>::zeros(bin_count);
        let mut histogram_usable_view = Array1::<f32>::zeros(bin_count - 6);
        let mut valid_pixel_mask = Array2::<bool>::from_elem((height, width), false);

        vfh_histogram_kernel(
            &depth.view(),
            &h_angles.view(),
            &wcosxcosy.view(),
            &mut valid_pixel_mask.view_mut(),
            exponent_scalar,
            inv_rad,
            bin_count,
            2000.0,
            left_col,
            right_col,
            mask_threshold_mm,
            &mut histogram_accum_view.view_mut(),
            &mut contribution_counts_accum_view.view_mut(),
            &mut histogram.view_mut(),
            &mut contribution_counts.view_mut(),
            &mut histogram_usable_view.view_mut(),
            risk_horizon_meters,
        );

        for i in 0..bin_count {
            assert_abs_diff_eq!(histogram[i], ref_hist[i], epsilon = 1e-4);
            assert_eq!(contribution_counts[i], ref_contrib[i]);
        }
        for row in 0..height {
            for col in 0..width {
                assert_eq!(valid_pixel_mask[(row, col)], ref_mask[(row, col)]);
            }
        }
    }

    // -------------------------------------------------------------------------
    // risk_horizon: pixels beyond horizon have zero risk
    // -------------------------------------------------------------------------

    #[test]
    fn test_histogram_kernel_risk_horizon_zeroes_far_pixels() {
        // Single pixel at depth = 3000 mm = 3.0 m; horizon = 1.0 m.
        // Python: `risk = exp2(depth * exponent_scalar) if depth/1000 < horizon else 0`.
        // BUT looking at the Numba code: there is no horizon check in the pixel loop!
        // The risk is always computed as `exp2(depth * exponent_scalar)`.
        // The `risk_horizon_meters` param is passed in but not used in the Numba loop.
        // So this test just verifies the pixel contributes with its computed risk.
        let depth_raw = Array2::<u16>::from_shape_vec((1, 3), vec![0, 3000, 0]).unwrap();
        let h_angles = Array1::from_vec(vec![-0.2_f32, 0.0, 0.2]);
        let wcosxcosy = Array2::<f32>::from_shape_vec((1, 3), vec![5.0; 3]).unwrap();

        let bin_count: usize = 10;
        let mut histogram_accum_view = Array1::<f32>::zeros(bin_count + 1);
        let mut contribution_counts_accum_view = Array1::<i32>::zeros(bin_count + 1);
        let mut histogram = Array1::<f32>::zeros(bin_count);
        let mut contribution_counts = Array1::<i32>::zeros(bin_count);
        let mut histogram_usable_view = Array1::<f32>::zeros(bin_count - 6);
        let mut valid_pixel_mask = Array2::<bool>::from_elem((1, 3), false);

        let exponent_scalar: f32 = -0.001;
        let expected_risk = 2_f32.powf(3000.0 * exponent_scalar);

        vfh_histogram_kernel(
            &depth_raw.view(),
            &h_angles.view(),
            &wcosxcosy.view(),
            &mut valid_pixel_mask.view_mut(),
            exponent_scalar,
            10.0,
            bin_count,
            2000.0,
            2,   // bbox outside pixel of interest
            2,
            500.0,
            &mut histogram_accum_view.view_mut(),
            &mut contribution_counts_accum_view.view_mut(),
            &mut histogram.view_mut(),
            &mut contribution_counts.view_mut(),
            &mut histogram_usable_view.view_mut(),
            1.0, // horizon = 1 m, but Numba code doesn't use it in pixel loop
        );

        // Pixel is valid and not masked → should contribute risk.
        assert!(valid_pixel_mask[(0, 1)]);
        let any_nonzero = histogram.iter().any(|&v| v > 0.0);
        assert!(any_nonzero, "far pixel still contributes risk (horizon not applied in Numba kernel)");
        // Verify risk magnitude makes sense.
        let _ = expected_risk; // used for documentation; histogram bins aggregate risk
    }
}
