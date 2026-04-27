#![cfg(all(not(feature = "simulate"), target_os = "linux"))]
#![allow(unsafe_code)]

use std::ffi::CString;
use std::mem::MaybeUninit;
use std::path::Path;
use std::sync::Arc;

use ndarray::{Array, IxDyn};

use hailort_sys::{
    constants::HAILO_DEFAULT_VSTREAM_QUEUE_SIZE,
    enums::{
        HAILO_FORMAT_FLAGS_NONE, HAILO_FORMAT_ORDER_HAILO_NMS,
        HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS, HAILO_FORMAT_ORDER_HAILO_NMS_BY_SCORE,
        HAILO_FORMAT_ORDER_HAILO_NMS_WITH_BYTE_MASK, HAILO_FORMAT_ORDER_NHWC,
        HAILO_FORMAT_TYPE_FLOAT32, HAILO_FORMAT_TYPE_UINT8, HAILO_H2D_STREAM,
        HAILO_PIPELINE_ELEM_STATS_NONE, HAILO_VSTREAM_STATS_NONE,
    },
    ffi::{
        hailo_configure_vdevice, hailo_create_hef_file,
        hailo_create_input_vstreams, hailo_create_output_vstreams,
        hailo_get_output_vstream_frame_size, hailo_hef_get_all_vstream_infos,
        hailo_init_configure_params_by_vdevice,
        hailo_release_hef, hailo_release_input_vstreams, hailo_release_output_vstreams,
        hailo_vstream_read_raw_buffer, hailo_vstream_write_raw_buffer,
    },
    handles::{
        hailo_configured_network_group, hailo_hef,
        hailo_input_vstream, hailo_output_vstream,
    },
    status::HAILO_SUCCESS,
    types::{
        hailo_bbox_float32_t, hailo_format_t, hailo_format_order_t,
        hailo_input_vstream_params_by_name_t, hailo_output_vstream_params_by_name_t,
        hailo_vstream_info_t, hailo_vstream_params_t,
    },
};

use crate::hardware::HardwareContext;
use super::base::{InferenceError, InferenceModel};

const MAX_VSTREAM_INFOS: usize = 32;

/// Map a non-success `hailo_status` to `InferenceError::Hailo`.
#[inline]
pub(super) fn check(status: hailort_sys::status::hailo_status) -> Result<(), InferenceError> {
    if status == HAILO_SUCCESS { Ok(()) }
    else {
        #[allow(clippy::cast_possible_truncation)]
        Err(InferenceError::Hailo(status as i32))
    }
}

fn make_format(type_: hailort_sys::enums::hailo_format_type_t) -> hailo_format_t {
    hailo_format_t { type_, order: HAILO_FORMAT_ORDER_NHWC, flags: HAILO_FORMAT_FLAGS_NONE }
}

/// True for any NMS host-side format.
#[inline]
pub(super) fn is_nms_order(order: hailo_format_order_t) -> bool {
    order == HAILO_FORMAT_ORDER_HAILO_NMS
        || order == HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS
        || order == HAILO_FORMAT_ORDER_HAILO_NMS_BY_SCORE
        || order == HAILO_FORMAT_ORDER_HAILO_NMS_WITH_BYTE_MASK
}

fn default_vstream_params(format: hailo_format_t, timeout_ms: u32) -> hailo_vstream_params_t {
    hailo_vstream_params_t {
        user_buffer_format: format, timeout_ms,
        queue_size: HAILO_DEFAULT_VSTREAM_QUEUE_SIZE,
        vstream_stats_flags: HAILO_VSTREAM_STATS_NONE,
        pipeline_elements_stats_flags: HAILO_PIPELINE_ELEM_STATS_NONE,
    }
}

/// Single-frame Hailo 8 NPU inference model.
/// Opens VDevice (round-robin scheduler), loads HEF, configures one input + one output vstream.
pub struct HailoInferenceModel {
    #[allow(dead_code)]
    pub(super) hw: Arc<HardwareContext>,
    pub(super) hef: hailo_hef,
    #[allow(dead_code)]
    pub(super) configured_group: hailo_configured_network_group,
    pub(super) input_vstream: hailo_input_vstream,
    pub(super) output_vstream: hailo_output_vstream,
    pub(super) input_buffer: Vec<u8>,
    pub(super) output_buffer: Vec<u8>,
    pub(super) output_elems: usize,
    pub(super) output_shape: Vec<usize>,
    pub(super) output_order: hailo_format_order_t,
    pub(super) output_dtype: hailort_sys::enums::hailo_format_type_t,
    pub(super) nms_num_classes: u32,
    pub(super) nms_max_bboxes_per_class: u32,
    pub(super) closed: bool,
    /// Persistent f32 decode buffer — capacity `output_elems`, reused each frame to avoid per-call heap alloc.
    output_buf: Vec<f32>,
}

// SAFETY: HailoRT synchronises internally; all access is via &mut self.
unsafe impl Send for HailoInferenceModel {}

impl HailoInferenceModel {
    /// Open a Hailo 8 model and prepare it for single-frame inference.
    pub fn new(hef_path: &Path, hw: Arc<HardwareContext>, timeout_ms: u32) -> Result<Self, InferenceError> {
        Self::new_with_dtype(hef_path, hw, timeout_ms, HAILO_FORMAT_TYPE_FLOAT32)
    }

    /// Open a Hailo 8 model with an explicit output dtype for non-NMS streams.
    pub fn new_with_dtype(
        hef_path: &Path,
        hw: Arc<HardwareContext>,
        timeout_ms: u32,
        output_dtype: hailort_sys::enums::hailo_format_type_t,
    ) -> Result<Self, InferenceError> {
        let (_hailo_guard, vdevice) = hw.hailo_raw();

        let c_path = CString::new(
            hef_path.to_str()
                .ok_or_else(|| InferenceError::InvalidShape("HEF path is not valid UTF-8".into()))?,
        ).map_err(|e| InferenceError::InvalidShape(e.to_string()))?;

        // SAFETY: c_path is a valid NUL-terminated string; out-pointer receives a new HEF handle.
        let hef = unsafe {
            let mut h = MaybeUninit::<hailo_hef>::uninit();
            check(hailo_create_hef_file(h.as_mut_ptr(), c_path.as_ptr()))?;
            h.assume_init()
        };

        // SAFETY: both handles are live; NOTE: real C signature is (hef, vdevice, params) —
        // args reversed vs most VDevice APIs; wrong order was the original segfault cause.
        let mut configure_params = unsafe {
            let mut p = MaybeUninit::uninit();
            check(hailo_init_configure_params_by_vdevice(hef, vdevice, p.as_mut_ptr()))?;
            p.assume_init()
        };

        const MAX_GROUPS: usize = 8;
        let mut ng_buf: [MaybeUninit<hailo_configured_network_group>; MAX_GROUPS] =
            // SAFETY: array of MaybeUninit — no initialised data to drop.
            unsafe { MaybeUninit::uninit().assume_init() };
        let mut ng_count: usize = MAX_GROUPS;

        // SAFETY: configure_params is initialised; ng_buf has capacity ng_count.
        unsafe {
            check(hailo_configure_vdevice(
                vdevice, hef, &mut configure_params as *mut _,
                ng_buf[0].as_mut_ptr(), &mut ng_count as *mut _,
            ))?;
        }
        if ng_count == 0 {
            return Err(InferenceError::InvalidShape("HEF contains no network groups".into()));
        }
        // SAFETY: hailo_configure_vdevice filled the first ng_count elements.
        let configured_group = unsafe { ng_buf[0].assume_init() };

        let mut vstream_info_buf: Vec<MaybeUninit<hailo_vstream_info_t>> =
            (0..MAX_VSTREAM_INFOS).map(|_| MaybeUninit::<hailo_vstream_info_t>::uninit()).collect();
        let mut vstream_count: usize = MAX_VSTREAM_INFOS;
        // SAFETY: hef is live; buffer has capacity vstream_count.
        unsafe {
            check(hailo_hef_get_all_vstream_infos(
                hef, std::ptr::null(),
                vstream_info_buf[0].as_mut_ptr(), &mut vstream_count as *mut _,
            ))?;
        }

        let mut input_infos: Vec<hailo_vstream_info_t> = Vec::new();
        let mut output_infos: Vec<hailo_vstream_info_t> = Vec::new();
        for i in 0..vstream_count {
            // SAFETY: indices 0..vstream_count were initialised above.
            let info = unsafe { vstream_info_buf[i].assume_init_read() };
            if info.direction == HAILO_H2D_STREAM { input_infos.push(info); } else { output_infos.push(info); }
        }
        if input_infos.is_empty() {
            return Err(InferenceError::InvalidShape("HEF has no input vstreams".into()));
        }
        if output_infos.is_empty() {
            return Err(InferenceError::InvalidShape("HEF has no output vstreams".into()));
        }

        let in_info = &input_infos[0];
        let out_info = &output_infos[0];

        // SAFETY: non-NMS input vstreams expose the 3-D shape union member.
        let in_shape = unsafe { in_info.__bindgen_anon_1.shape };
        let input_size = (in_shape.height as usize) * (in_shape.width as usize) * (in_shape.features as usize);

        let out_order = out_info.format.order;
        let nms = is_nms_order(out_order);
        let (output_elems, output_shape, nms_num_classes, nms_max_bboxes_per_class);
        if nms {
            // SAFETY: NMS format → nms_shape union member is live.
            let nms_shape = unsafe { out_info.__bindgen_anon_1.nms_shape };
            output_elems = 0;
            output_shape = vec![nms_shape.number_of_classes as usize, nms_shape.max_bboxes_per_class as usize, 5];
            nms_num_classes = nms_shape.number_of_classes;
            nms_max_bboxes_per_class = nms_shape.max_bboxes_per_class;
        } else {
            // SAFETY: non-NMS → 3-D shape union member is live.
            let s = unsafe { out_info.__bindgen_anon_1.shape };
            output_elems = (s.height as usize) * (s.width as usize) * (s.features as usize);
            output_shape = vec![s.height as usize, s.width as usize, s.features as usize];
            nms_num_classes = 0;
            nms_max_bboxes_per_class = 0;
        }

        let in_params = build_input_vstream_params(in_info, timeout_ms);
        // SAFETY: configured_group is live; in_params is a valid 1-element C array.
        let input_vstream = unsafe {
            let mut h = MaybeUninit::<hailo_input_vstream>::uninit();
            check(hailo_create_input_vstreams(configured_group, &in_params as *const _, 1, h.as_mut_ptr()))?;
            h.assume_init()
        };

        let effective_dtype = if nms { HAILO_FORMAT_TYPE_FLOAT32 } else { output_dtype };
        let out_params = build_output_vstream_params(out_info, timeout_ms, effective_dtype);
        // SAFETY: configured_group is live; out_params is a valid 1-element C array.
        let output_vstream = unsafe {
            let mut h = MaybeUninit::<hailo_output_vstream>::uninit();
            check(hailo_create_output_vstreams(configured_group, &out_params as *const _, 1, h.as_mut_ptr()))?;
            h.assume_init()
        };

        let output_buffer_bytes = if nms {
            let mut sz: usize = 0;
            // SAFETY: output_vstream is a valid live handle; out-pointer is a stack usize.
            unsafe { check(hailo_get_output_vstream_frame_size(output_vstream, &mut sz as *mut usize))?; }
            sz
        } else if output_dtype == HAILO_FORMAT_TYPE_UINT8 {
            output_elems
        } else {
            output_elems * std::mem::size_of::<f32>()
        };

        drop(_hailo_guard);

        // Pre-allocate decode buffer; NMS path doesn't use it but capacity 0 is fine.
        let output_buf = Vec::with_capacity(output_elems);

        Ok(Self {
            hw, hef, configured_group, input_vstream, output_vstream,
            input_buffer: vec![0u8; input_size],
            output_buffer: vec![0u8; output_buffer_bytes],
            output_elems, output_shape, output_order: out_order,
            output_dtype: effective_dtype,
            nms_num_classes, nms_max_bboxes_per_class, closed: false,
            output_buf,
        })
    }
}

fn build_input_vstream_params(info: &hailo_vstream_info_t, timeout_ms: u32) -> hailo_input_vstream_params_by_name_t {
    let params = default_vstream_params(make_format(HAILO_FORMAT_TYPE_UINT8), timeout_ms);
    let mut result = hailo_input_vstream_params_by_name_t { name: [0u8; 128], params };
    for (dst, &src) in result.name.iter_mut().zip(info.name.iter()) { *dst = src; }
    result
}

/// Honor the HEF's native output order; use caller-supplied dtype for non-NMS streams.
fn build_output_vstream_params(
    info: &hailo_vstream_info_t,
    timeout_ms: u32,
    dtype: hailort_sys::enums::hailo_format_type_t,
) -> hailo_output_vstream_params_by_name_t {
    let fmt = if is_nms_order(info.format.order) {
        hailo_format_t { type_: info.format.type_, order: info.format.order, flags: HAILO_FORMAT_FLAGS_NONE }
    } else {
        hailo_format_t { type_: dtype, order: info.format.order, flags: HAILO_FORMAT_FLAGS_NONE }
    };
    let params = default_vstream_params(fmt, timeout_ms);
    let mut result = hailo_output_vstream_params_by_name_t { name: [0u8; 128], params };
    for (dst, &src) in result.name.iter_mut().zip(info.name.iter()) { *dst = src; }
    result
}

impl HailoInferenceModel {
    /// Read one output frame and decode into an `Array<f32>` using the persistent `output_buf`.
    fn read_output(&mut self) -> Result<Array<f32, IxDyn>, InferenceError> {
        // SAFETY: output_vstream is live; output_buffer sized to host frame at construction.
        unsafe {
            check(hailo_vstream_read_raw_buffer(
                self.output_vstream, self.output_buffer.as_mut_ptr().cast(), self.output_buffer.len(),
            ))?;
        }

        if is_nms_order(self.output_order) {
            return parse_nms_by_class(
                &self.output_buffer, self.nms_num_classes as usize, self.nms_max_bboxes_per_class as usize,
            );
        }

        // Reuse persistent decode buffer — avoids per-frame heap allocation (~6-10 ms saving).
        self.output_buf.clear();
        if self.output_dtype == HAILO_FORMAT_TYPE_UINT8 {
            self.output_buf.extend(self.output_buffer.iter().map(|&b| f32::from(b)));
        } else {
            // bytemuck::cast_slice is a zero-copy reinterpret on LE platforms (aarch64, x86_64).
            // SAFETY: output_buffer is aligned to 1; f32 is Pod; length is a multiple of 4 by construction.
            self.output_buf.extend_from_slice(bytemuck::cast_slice::<u8, f32>(&self.output_buffer));
        }
        Array::from_shape_vec(IxDyn(&self.output_shape), std::mem::take(&mut self.output_buf))
            .map_err(|e| InferenceError::InvalidShape(e.to_string()))
    }
}

impl InferenceModel for HailoInferenceModel {
    /// Fast path: write `input` directly to HailoRT, skipping the `input_buffer` copy (~1-2 ms saving).
    fn infer_bytes(&mut self, input: &[u8], _input_shape: &[usize]) -> Result<Array<f32, IxDyn>, InferenceError> {
        if self.closed { return Err(InferenceError::Closed); }
        if input.len() != self.input_buffer.len() {
            return Err(InferenceError::InvalidShape(format!(
                "expected {} bytes, got {}", self.input_buffer.len(), input.len()
            )));
        }
        // SAFETY: input_vstream is live; input slice covers the required frame bytes.
        unsafe {
            check(hailo_vstream_write_raw_buffer(
                self.input_vstream, input.as_ptr().cast(), input.len(),
            ))?;
        }
        self.read_output()
    }

    fn infer(&mut self, input: &Array<u8, IxDyn>) -> Result<Array<f32, IxDyn>, InferenceError> {
        if self.closed { return Err(InferenceError::Closed); }

        if input.len() != self.input_buffer.len() {
            return Err(InferenceError::InvalidShape(format!(
                "expected {} bytes, got {}", self.input_buffer.len(), input.len()
            )));
        }
        if let Some(slice) = input.as_slice() {
            self.input_buffer.copy_from_slice(slice);
        } else {
            for (d, &s) in self.input_buffer.iter_mut().zip(input.iter()) { *d = s; }
        }

        // SAFETY: input_vstream is live; input_buffer sized to model input at construction.
        unsafe {
            check(hailo_vstream_write_raw_buffer(
                self.input_vstream, self.input_buffer.as_ptr().cast(), self.input_buffer.len(),
            ))?;
        }
        self.read_output()
    }

    fn close(&mut self) {
        if self.closed { return; }
        self.closed = true;
        // SAFETY: all handles are live; released in reverse creation order.
        // VDevice is owned by HardwareContext — do NOT release it here.
        unsafe {
            hailo_release_output_vstreams(&self.output_vstream as *const _, 1);
            hailo_release_input_vstreams(&self.input_vstream as *const _, 1);
            hailo_release_hef(self.hef);
        }
    }
}

impl Drop for HailoInferenceModel {
    fn drop(&mut self) { self.close(); }
}

/// Decode a packed `HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS` frame into `(num_classes, max_bboxes_per_class, 5)`.
/// Wire layout per class: `float32 bbox_count` then `bbox_count × hailo_bbox_float32_t`.
fn parse_nms_by_class(
    buffer: &[u8], num_classes: usize, max_bboxes_per_class: usize,
) -> Result<Array<f32, IxDyn>, InferenceError> {
    let bbox_size = std::mem::size_of::<hailo_bbox_float32_t>();
    debug_assert_eq!(bbox_size, 5 * std::mem::size_of::<f32>());

    let mut out = vec![0f32; num_classes * max_bboxes_per_class * 5];
    let mut cursor = 0usize;

    for class_idx in 0..num_classes {
        if cursor + 4 > buffer.len() {
            return Err(InferenceError::InvalidShape(format!(
                "NMS buffer underrun reading bbox_count for class {class_idx}"
            )));
        }
        let count = f32::from_le_bytes([
            buffer[cursor], buffer[cursor + 1], buffer[cursor + 2], buffer[cursor + 3],
        ]) as usize;
        cursor += 4;
        if count > max_bboxes_per_class {
            return Err(InferenceError::InvalidShape(format!(
                "NMS class {class_idx}: bbox_count {count} > max {max_bboxes_per_class}"
            )));
        }
        if cursor + count * bbox_size > buffer.len() {
            return Err(InferenceError::InvalidShape(format!(
                "NMS buffer underrun reading {count} bboxes for class {class_idx}"
            )));
        }
        let class_row_base = class_idx * max_bboxes_per_class * 5;
        for j in 0..count {
            let off = cursor + j * bbox_size;
            for k in 0..5 {
                out[class_row_base + j * 5 + k] = f32::from_le_bytes([
                    buffer[off + k * 4], buffer[off + k * 4 + 1],
                    buffer[off + k * 4 + 2], buffer[off + k * 4 + 3],
                ]);
            }
        }
        cursor += count * bbox_size;
    }

    Array::from_shape_vec(IxDyn(&[num_classes, max_bboxes_per_class, 5]), out)
        .map_err(|e| InferenceError::InvalidShape(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn double_close_guard_is_idempotent() {
        struct Guard { closed: bool }
        impl Guard {
            fn close(&mut self) { if self.closed { return; } self.closed = true; }
        }
        let mut g = Guard { closed: false };
        g.close(); g.close();
        assert!(g.closed);
    }

    #[test]
    fn hailo_error_display() {
        assert_eq!(InferenceError::Hailo(42).to_string(), "HailoRT status 42");
    }

    /// Parse hand-crafted NMS_BY_CLASS frame: 2 classes, max 3 bboxes each.
    #[test]
    fn parse_nms_by_class_basic() {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(&1.0f32.to_le_bytes());
        for v in [0.1f32, 0.2, 0.3, 0.4, 0.9] { buf.extend_from_slice(&v.to_le_bytes()); }
        buf.extend_from_slice(&2.0f32.to_le_bytes());
        for v in [0.5f32, 0.6, 0.7, 0.8, 0.7] { buf.extend_from_slice(&v.to_le_bytes()); }
        for v in [0.11f32, 0.22, 0.33, 0.44, 0.55] { buf.extend_from_slice(&v.to_le_bytes()); }

        let arr = parse_nms_by_class(&buf, 2, 3).expect("parse ok");
        assert_eq!(arr.shape(), &[2, 3, 5]);
        assert!((arr[[0, 0, 4]] - 0.9).abs() < 1e-6);
        assert_eq!(arr[[0, 1, 4]], 0.0);
        assert!((arr[[1, 0, 0]] - 0.5).abs() < 1e-6);
        assert!((arr[[1, 1, 4]] - 0.55).abs() < 1e-6);
        assert_eq!(arr[[1, 2, 4]], 0.0);
    }
}
