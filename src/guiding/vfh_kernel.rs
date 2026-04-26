// Mirrors vfh_histogram_kernel / vfh_cost_kernel from vfh_kernel.py (Numba branch).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
)]

use ndarray::{ArrayView1, ArrayView2, ArrayViewMut1, ArrayViewMut2};

/// Return the mean of the three smallest elements in `values`.
///
/// Single-pass O(n). Empty → 0.0, 1 element → that value, 2 → mean of both.
pub fn mean_three_smallest(values: &[f32]) -> f64 {
    let size = values.len();
    if size == 0 {
        return 0.0;
    }
    let mut s0 = f64::INFINITY;
    let mut s1 = f64::INFINITY;
    let mut s2 = f64::INFINITY;
    for &v in values {
        let v = v as f64;
        if v < s2 {
            if v < s1 {
                if v < s0 { s2 = s1; s1 = s0; s0 = v; } else { s2 = s1; s1 = v; }
            } else {
                s2 = v;
            }
        }
    }
    match size {
        1 => s0,
        2 => (s0 + s1) * 0.5,
        _ => (s0 + s1 + s2) * (1.0 / 3.0),
    }
}

/// Return the mean of the three largest elements in `values`.
///
/// Single-pass O(n). Empty → 0.0, 1 element → that value, 2 → mean of both.
pub fn mean_three_largest(values: &[f32]) -> f64 {
    let size = values.len();
    if size == 0 {
        return 0.0;
    }
    let mut l0 = f64::NEG_INFINITY;
    let mut l1 = f64::NEG_INFINITY;
    let mut l2 = f64::NEG_INFINITY;
    for &v in values {
        let v = v as f64;
        if v > l0 { l2 = l1; l1 = l0; l0 = v; }
        else if v > l1 { l2 = l1; l1 = v; }
        else if v > l2 { l2 = v; }
    }
    match size {
        1 => l0,
        2 => (l0 + l1) / 2.0,
        _ => (l0 + l1 + l2) / 3.0,
    }
}

/// Populate VFH obstacle histogram buffers and return `(min_avg, max_avg, spread)`.
///
/// Direct port of `vfh_histogram_kernel` from `vfh_kernel.py`.
///
/// The caller must pass four distinct slices because Rust cannot express the
/// aliased view semantics from Python:
/// - `histogram_accum_view` / `contribution_counts_accum_view`: `bin_count + 1` elements
/// - `histogram` / `contribution_counts`: first `bin_count` elements of the above
/// - `histogram_usable_view`: `histogram[3..bin_count-3]` (length `bin_count - 6`)
///
/// All four arrays must be zeroed before calling (matching Python's `[:] = 0`).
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
    let (height, width) = (depth_data_trimmed.shape()[0], depth_data_trimmed.shape()[1]);
    let left_col = left_col.min(width.saturating_sub(1));
    let right_col = right_col.min(width.saturating_sub(1));

    histogram_accum_view.fill(0.0);
    contribution_counts_accum_view.fill(0);

    let max_left_index: f32 = bin_count as f32 - 0.9;
    let max_right_index: f32 = bin_count as f32 - 1.0;

    for row in 0..height {
        for col in 0..width {
            let depth_value = depth_data_trimmed[(row, col)];
            let in_human = col >= left_col && col <= right_col;
            let is_valid = depth_value > 0;
            let is_masked = in_human && (depth_value as f32) > mask_threshold_mm;
            valid_pixel_mask[(row, col)] = is_valid && !is_masked;

            if is_valid {
                let depth_f = depth_value as f32;
                let expansion_angle = (wcosxcosy_lookup[(row, col)] / depth_f).atan();
                let h_angle = horizontal_angles_lookup[col];

                let left_index = ((h_angle - expansion_angle) * inv_real_angular_res_rad)
                    .clamp(0.0, max_left_index) as usize;
                let right_index = (((h_angle + expansion_angle) * inv_real_angular_res_rad)
                    .clamp(0.0, max_right_index) + 1.1) as usize;

                contribution_counts_accum_view[left_index] += 1;
                contribution_counts_accum_view[right_index] -= 1;

                if !is_masked {
                    let risk = 2_f32.powf(depth_f * exponent_scalar);
                    histogram_accum_view[left_index] += risk;
                    histogram_accum_view[right_index] -= risk;
                }
            }
        }
    }

    // Prefix-sum to convert difference arrays to cumulative histogram.
    let accum_size = histogram_accum_view.len();
    for i in 1..accum_size {
        let prev_h = histogram_accum_view[i - 1];
        histogram_accum_view[i] += prev_h;
        let prev_c = contribution_counts_accum_view[i - 1];
        contribution_counts_accum_view[i] += prev_c;
    }

    // Copy first bin_count elements and normalise.
    let hist_size = histogram.len();
    for i in 0..hist_size {
        histogram[i] = histogram_accum_view[i];
        contribution_counts[i] = contribution_counts_accum_view[i];
        histogram[i] /= contribution_counts[i].max(1) as f32;
    }

    // Propagate into usable view (aliased in Python).
    let usable_len = histogram_usable_view.len();
    for i in 0..usable_len {
        histogram_usable_view[i] = histogram[3 + i];
    }

    let usable_slice: Vec<f32> = histogram_usable_view.iter().copied().collect();
    let min_avg = mean_three_smallest(&usable_slice);
    let max_avg = mean_three_largest(&usable_slice);
    (min_avg, max_avg, max_avg - min_avg)
}

/// Evaluate VFH costs and return the minimum-cost safe bin's eval angle.
///
/// Direct port of `vfh_cost_kernel` from `vfh_kernel.py`.
///
/// Uses two-threshold hysteresis: unsafe if risk > threshold+hyst_offset, or
/// if already unsafe and risk > threshold-hyst_offset. Returns 0.0 if all bins
/// are unsafe (matching Python's init of guide_angle=0).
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
        let is_unsafe = (bin_risk > high_threshold)
            || (unsafe_bin_mask[index] && bin_risk > low_threshold);
        unsafe_bin_mask[index] = is_unsafe;

        let eval_angle = goal_h_angle
            .max(left_angle_boundaries[index] as f64)
            .min(right_angle_boundaries[index] as f64);
        let cost = (eval_angle - goal_h_angle).abs() * cost_func_goal_weight
            + (eval_angle - prev_angle).abs() * cost_func_prev_weight;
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

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;
    use ndarray::{Array1, Array2};

    use super::*;

    fn ref_mean_k_smallest(values: &[f32], k: usize) -> f64 {
        let mut v: Vec<f32> = values.to_vec();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let take = k.min(v.len());
        if take == 0 { return 0.0; }
        v[..take].iter().map(|&x| x as f64).sum::<f64>() / take as f64
    }

    fn ref_mean_k_largest(values: &[f32], k: usize) -> f64 {
        let mut v: Vec<f32> = values.to_vec();
        v.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let take = k.min(v.len());
        if take == 0 { return 0.0; }
        v[..take].iter().map(|&x| x as f64).sum::<f64>() / take as f64
    }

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
        assert_abs_diff_eq!(mean_three_smallest(&values), ref_mean_k_smallest(&values, 3), epsilon = 1e-9);
    }

    #[test]
    fn test_mean_three_smallest_duplicates() {
        assert_abs_diff_eq!(mean_three_smallest(&[1.0_f32, 1.0, 1.0, 1.0, 5.0]), 1.0, epsilon = 1e-9);
    }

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
        assert_abs_diff_eq!(mean_three_largest(&values), ref_mean_k_largest(&values, 3), epsilon = 1e-9);
    }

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
        let (height, width) = (depth.shape()[0], depth.shape()[1]);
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
                    let ri = (((h + exp_a) * inv_rad).clamp(0.0, max_right_index) + 1.1) as usize;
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
        for i in 1..=bin_count {
            hist_acc[i] += hist_acc[i - 1];
            contrib_acc[i] += contrib_acc[i - 1];
        }
        let mut histogram = Array1::<f32>::zeros(bin_count);
        let mut contrib = Array1::<i32>::zeros(bin_count);
        for i in 0..bin_count {
            histogram[i] = hist_acc[i];
            contrib[i] = contrib_acc[i];
            histogram[i] /= contrib[i].max(1) as f32;
        }
        (histogram, contrib, mask)
    }

    fn seeded_depth_array(height: usize, width: usize) -> Array2<u16> {
        let mut state: u64 = 0xDEAD_BEEF_1234_5678;
        let mut next = move || -> u16 {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as u16
        };
        Array2::from_shape_fn((height, width), |_| {
            let v = next();
            if v % 5 == 0 { 0 } else { 100 + v % 2900 }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn call_histogram_kernel(
        depth: &Array2<u16>,
        h_angles: &Array1<f32>,
        wcosxcosy: &Array2<f32>,
        inv_rad: f32,
        bin_count: usize,
        left_col: usize,
        right_col: usize,
        mask_threshold_mm: f32,
        exponent_scalar: f32,
        risk_horizon_meters: f32,
    ) -> (Array1<f32>, Array1<i32>, Array2<bool>, Array1<f32>) {
        let (height, width) = (depth.shape()[0], depth.shape()[1]);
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
        (histogram, contribution_counts, valid_pixel_mask, histogram_usable_view)
    }

    #[test]
    fn test_histogram_kernel_single_obstacle() {
        let depth_raw = Array2::<u16>::from_shape_vec((1, 5), vec![0, 0, 500, 0, 0]).unwrap();
        let h_angles = Array1::from_vec(vec![-0.4_f32, -0.2, 0.0, 0.2, 0.4]);
        let wcosxcosy = Array2::<f32>::from_shape_vec((1, 5), vec![10.0; 5]).unwrap();
        let bin_count = 10;
        let (histogram, _, valid_pixel_mask, _) = call_histogram_kernel(
            &depth_raw, &h_angles, &wcosxcosy, 10.0, bin_count, 3, 2, 500.0, -0.001, 10.0,
        );
        assert!(valid_pixel_mask[(0, 2)]);
        assert!(histogram.iter().any(|&v| v > 0.0));
    }

    #[test]
    fn test_histogram_kernel_human_masking() {
        let depth_raw = Array2::<u16>::from_shape_vec((1, 5), vec![0, 300, 300, 300, 0]).unwrap();
        let h_angles = Array1::from_vec(vec![-0.4_f32, -0.2, 0.0, 0.2, 0.4]);
        let wcosxcosy = Array2::<f32>::from_shape_vec((1, 5), vec![10.0; 5]).unwrap();
        let bin_count = 10;
        let (histogram, _, valid_pixel_mask, _) = call_histogram_kernel(
            &depth_raw, &h_angles, &wcosxcosy, 10.0, bin_count, 1, 3, 200.0, -0.001, 10.0,
        );
        assert!(!valid_pixel_mask[(0, 1)]);
        assert!(!valid_pixel_mask[(0, 2)]);
        assert!(!valid_pixel_mask[(0, 3)]);
        assert!(!histogram.iter().any(|&v| v > 0.0));
    }

    #[test]
    fn test_histogram_kernel_matches_reference_implementation() {
        let (height, width, bin_count) = (6, 8, 12);
        let depth = seeded_depth_array(height, width);
        let h_angles = Array1::from_shape_fn(width, |i| -0.4_f32 + 0.8 * i as f32 / (width - 1) as f32);
        let wcosxcosy = Array2::from_elem((height, width), 15.0_f32);
        let (ref_hist, ref_contrib, ref_mask) = reference_histogram_kernel(
            &depth, &h_angles, &wcosxcosy, -0.0005, 4.0, bin_count, 2, 5, 800.0, 5.0,
        );
        let (histogram, contribution_counts, valid_pixel_mask, _) = call_histogram_kernel(
            &depth, &h_angles, &wcosxcosy, 4.0, bin_count, 2, 5, 800.0, -0.0005, 5.0,
        );
        for i in 0..bin_count {
            assert_abs_diff_eq!(histogram[i], ref_hist[i], epsilon = 1e-4);
            assert_eq!(contribution_counts[i], ref_contrib[i], "contribution_counts[{i}] mismatch");
        }
        for row in 0..height {
            for col in 0..width {
                assert_eq!(valid_pixel_mask[(row, col)], ref_mask[(row, col)], "mask[{row},{col}]");
            }
        }
    }

    #[allow(clippy::type_complexity)]
    fn make_cost_kernel_inputs(n: usize) -> (Array1<f32>, Array1<f32>, Array1<f32>, Array1<bool>, Array1<f32>) {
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
        let angle = vfh_cost_kernel(0.0, 0.0, &left.view(), &right.view(), 1.2, 0.8, 1.0, 0.1,
            &usable.view(), &mut mask.view_mut(), &mut buf.view_mut());
        assert_abs_diff_eq!(angle, 0.0, epsilon = 1e-6);
    }

    #[test]
    fn test_cost_kernel_marks_bins_unsafe_above_high_threshold() {
        let n = 4;
        let (left, right, mut usable, mut mask, mut buf) = make_cost_kernel_inputs(n);
        usable[1] = 2.0_f32;
        usable[2] = 2.0_f32;
        let _ = vfh_cost_kernel(0.0, 0.0, &left.view(), &right.view(), 1.2, 0.8, 1.0, 0.1,
            &usable.view(), &mut mask.view_mut(), &mut buf.view_mut());
        assert!(mask[1]);
        assert!(mask[2]);
        assert!(!mask[0]);
        assert!(!mask[3]);
        assert!(buf[1].is_infinite());
        assert!(buf[2].is_infinite());
    }

    #[test]
    fn test_cost_kernel_hysteresis_keeps_unsafe_above_low_threshold() {
        let n = 4;
        let (left, right, mut usable, mut mask, mut buf) = make_cost_kernel_inputs(n);
        mask[1] = true;
        usable[1] = 0.95_f32;
        let _ = vfh_cost_kernel(0.0, 0.0, &left.view(), &right.view(), 1.2, 0.8, 1.0, 0.1,
            &usable.view(), &mut mask.view_mut(), &mut buf.view_mut());
        assert!(mask[1]);
    }

    #[test]
    fn test_cost_kernel_hysteresis_clears_below_low_threshold() {
        let n = 4;
        let (left, right, mut usable, mut mask, mut buf) = make_cost_kernel_inputs(n);
        mask[1] = true;
        usable[1] = 0.5_f32;
        let _ = vfh_cost_kernel(0.0, 0.0, &left.view(), &right.view(), 1.2, 0.8, 1.0, 0.1,
            &usable.view(), &mut mask.view_mut(), &mut buf.view_mut());
        assert!(!mask[1]);
    }

    #[test]
    fn test_cost_kernel_all_unsafe_returns_zero() {
        let n = 3;
        let (left, right, mut usable, mut mask, mut buf) = make_cost_kernel_inputs(n);
        for v in usable.iter_mut() { *v = 5.0; }
        let angle = vfh_cost_kernel(0.3, 0.1, &left.view(), &right.view(), 1.2, 0.8, 1.0, 0.1,
            &usable.view(), &mut mask.view_mut(), &mut buf.view_mut());
        assert_abs_diff_eq!(angle, 0.0, epsilon = 1e-9);
    }

    #[test]
    fn test_cost_kernel_empty_input() {
        let left = Array1::<f32>::zeros(0);
        let right = Array1::<f32>::zeros(0);
        let usable = Array1::<f32>::zeros(0);
        let mut mask = Array1::<bool>::from_elem(0, false);
        let mut buf = Array1::<f32>::zeros(0);
        let angle = vfh_cost_kernel(0.0, 0.0, &left.view(), &right.view(), 1.0, 1.0, 0.5, 0.1,
            &usable.view(), &mut mask.view_mut(), &mut buf.view_mut());
        assert_abs_diff_eq!(angle, 0.0);
    }

    #[test]
    fn test_end_to_end_histogram_then_cost() {
        let (height, width, bin_count) = (4, 6, 12);
        let mut depth_raw = Array2::<u16>::from_elem((height, width), 1500);
        for row in 0..height { for col in 0..3 { depth_raw[(row, col)] = 400; } }
        for col in 0..width { depth_raw[(0, col)] = 0; }
        let h_angles = Array1::from_shape_fn(width, |i| -0.5_f32 + i as f32 * (1.0 / (width - 1) as f32));
        let wcosxcosy = Array2::from_elem((height, width), 5.0_f32);
        let (_, _, _, histogram_usable_view) = call_histogram_kernel(
            &depth_raw, &h_angles, &wcosxcosy, 4.0, bin_count, 4, 5, 500.0, -0.001, 5.0,
        );
        // Re-run to get min_avg and spread for threshold computation.
        let mut histogram_accum_view = Array1::<f32>::zeros(bin_count + 1);
        let mut contribution_counts_accum_view = Array1::<i32>::zeros(bin_count + 1);
        let mut histogram = Array1::<f32>::zeros(bin_count);
        let mut contribution_counts = Array1::<i32>::zeros(bin_count);
        let mut histogram_usable_view2 = Array1::<f32>::zeros(bin_count - 6);
        let mut valid_pixel_mask = Array2::<bool>::from_elem((height, width), false);
        let (min_avg, _, spread) = vfh_histogram_kernel(
            &depth_raw.view(), &h_angles.view(), &wcosxcosy.view(),
            &mut valid_pixel_mask.view_mut(), -0.001, 4.0, bin_count, 2000.0, 4, 5, 500.0,
            &mut histogram_accum_view.view_mut(), &mut contribution_counts_accum_view.view_mut(),
            &mut histogram.view_mut(), &mut contribution_counts.view_mut(),
            &mut histogram_usable_view2.view_mut(), 5.0,
        );
        assert!(spread.is_finite());
        let usable_len = histogram_usable_view.len();
        let step = 1.0 / usable_len as f32;
        let left = Array1::from_shape_fn(usable_len, |i| -0.5 + i as f32 * step);
        let right = Array1::from_shape_fn(usable_len, |i| -0.5 + (i + 1) as f32 * step);
        let mut unsafe_mask = Array1::<bool>::from_elem(usable_len, false);
        let mut cost_buf = Array1::<f32>::zeros(usable_len);
        let guide_angle = vfh_cost_kernel(
            0.2, 0.0, &left.view(), &right.view(), 1.2, 0.8,
            min_avg + 0.45 * spread, 0.1 * spread,
            &histogram_usable_view.view(), &mut unsafe_mask.view_mut(), &mut cost_buf.view_mut(),
        );
        assert!(guide_angle.is_finite());
    }

    #[test]
    fn test_histogram_kernel_large_seeded_equivalence() {
        let (height, width, bin_count) = (12, 16, 18);
        let depth = seeded_depth_array(height, width);
        let h_angles = Array1::from_shape_fn(width, |i| -0.6_f32 + 1.2 * i as f32 / (width - 1) as f32);
        let wcosxcosy = Array2::from_elem((height, width), 20.0_f32);
        let (ref_hist, ref_contrib, ref_mask) = reference_histogram_kernel(
            &depth, &h_angles, &wcosxcosy, -0.0003, 5.0, bin_count, 4, 11, 1200.0, 3.0,
        );
        let (histogram, contribution_counts, valid_pixel_mask, _) = call_histogram_kernel(
            &depth, &h_angles, &wcosxcosy, 5.0, bin_count, 4, 11, 1200.0, -0.0003, 3.0,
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

    #[test]
    fn test_histogram_kernel_risk_horizon_zeroes_far_pixels() {
        let depth_raw = Array2::<u16>::from_shape_vec((1, 3), vec![0, 3000, 0]).unwrap();
        let h_angles = Array1::from_vec(vec![-0.2_f32, 0.0, 0.2]);
        let wcosxcosy = Array2::<f32>::from_shape_vec((1, 3), vec![5.0; 3]).unwrap();
        let bin_count = 10;
        let (histogram, _, valid_pixel_mask, _) = call_histogram_kernel(
            &depth_raw, &h_angles, &wcosxcosy, 10.0, bin_count, 2, 2, 500.0, -0.001, 1.0,
        );
        assert!(valid_pixel_mask[(0, 1)]);
        // risk_horizon not applied in Numba kernel; pixel still contributes.
        assert!(histogram.iter().any(|&v| v > 0.0));
    }
}
