//! Hailo 8 NPU-backed single-frame inference model.
//!
//! Mirrors `robot/vision/inference/hailo.py` and its `HardwareContext` VDevice wrapper
//! from `robot/hardware/modules/hailo.py`.  Uses the low-level `hailort-sys` FFI crate
//! which binds directly to the installed `libhailort.so` on the target system.
//!
//! # Safety contract
//!
//! Every `unsafe` block in this file calls exactly one FFI function and is preceded by
//! a `// SAFETY:` comment explaining the invariants upheld by the caller.

#![cfg(all(not(feature = "simulate"), target_os = "linux"))]
#![allow(unsafe_code)]

use std::ffi::CString;
use std::mem::MaybeUninit;
use std::path::Path;

use ndarray::{Array, IxDyn};

use hailort_sys::{
    constants::HAILO_DEFAULT_VSTREAM_QUEUE_SIZE,
    enums::{
        HAILO_FORMAT_FLAGS_NONE, HAILO_FORMAT_ORDER_HAILO_NMS,
        HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS, HAILO_FORMAT_ORDER_HAILO_NMS_BY_SCORE,
        HAILO_FORMAT_ORDER_HAILO_NMS_WITH_BYTE_MASK, HAILO_FORMAT_ORDER_NHWC,
        HAILO_FORMAT_TYPE_FLOAT32, HAILO_FORMAT_TYPE_UINT8, HAILO_H2D_STREAM,
        HAILO_PIPELINE_ELEM_STATS_NONE, HAILO_SCHEDULING_ALGORITHM_ROUND_ROBIN,
        HAILO_VSTREAM_STATS_NONE,
    },
    ffi::{
        hailo_configure_vdevice, hailo_create_hef_file,
        hailo_create_input_vstreams, hailo_create_output_vstreams, hailo_create_vdevice,
        hailo_get_output_vstream_frame_size, hailo_hef_get_all_vstream_infos,
        hailo_init_configure_params_by_vdevice, hailo_init_vdevice_params,
        hailo_release_hef, hailo_release_input_vstreams, hailo_release_output_vstreams,
        hailo_release_vdevice, hailo_vstream_read_raw_buffer, hailo_vstream_write_raw_buffer,
    },
    handles::{
        hailo_configured_network_group, hailo_hef,
        hailo_input_vstream, hailo_output_vstream, hailo_vdevice,
    },
    status::HAILO_SUCCESS,
    types::{
        hailo_bbox_float32_t, hailo_format_t, hailo_format_order_t,
        hailo_input_vstream_params_by_name_t, hailo_output_vstream_params_by_name_t,
        hailo_vdevice_params_t, hailo_vstream_info_t, hailo_vstream_params_t,
    },
};

use super::base::{InferenceError, InferenceModel};

// Maximum number of vstream infos we expect per HEF (generous upper bound).
const MAX_VSTREAM_INFOS: usize = 32;

/// Convert a `hailo_status` code to `InferenceError::Hailo` if not success.
#[inline]
fn check(status: hailort_sys::status::hailo_status) -> Result<(), InferenceError> {
    if status == HAILO_SUCCESS {
        Ok(())
    } else {
        #[allow(clippy::cast_possible_truncation)]
        Err(InferenceError::Hailo(status as i32))
    }
}

/// Return a `hailo_format_t` with the given type, NHWC order, and no flags.
fn make_format(type_: hailort_sys::enums::hailo_format_type_t) -> hailo_format_t {
    hailo_format_t {
        type_,
        order: HAILO_FORMAT_ORDER_NHWC,
        flags: HAILO_FORMAT_FLAGS_NONE,
    }
}

/// True if `order` is one of the host-side NMS user formats whose output buffer
/// is a packed list of bbox records rather than a 3-D tensor.
#[inline]
fn is_nms_order(order: hailo_format_order_t) -> bool {
    order == HAILO_FORMAT_ORDER_HAILO_NMS
        || order == HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS
        || order == HAILO_FORMAT_ORDER_HAILO_NMS_BY_SCORE
        || order == HAILO_FORMAT_ORDER_HAILO_NMS_WITH_BYTE_MASK
}

/// Build default `hailo_vstream_params_t` for a stream.
fn default_vstream_params(format: hailo_format_t, timeout_ms: u32) -> hailo_vstream_params_t {
    hailo_vstream_params_t {
        user_buffer_format: format,
        timeout_ms,
        queue_size: HAILO_DEFAULT_VSTREAM_QUEUE_SIZE,
        vstream_stats_flags: HAILO_VSTREAM_STATS_NONE,
        pipeline_elements_stats_flags: HAILO_PIPELINE_ELEM_STATS_NONE,
    }
}

/// Single-frame Hailo 8 NPU inference model.
///
/// Mirrors `HailoInferenceModel` from `robot/vision/inference/hailo.py`.
///
/// # Lifecycle
///
/// 1. `new()` opens the VDevice (with the round-robin scheduler enabled), loads
///    the HEF, configures the network group, and creates one input + one output
///    virtual stream. With the scheduler active, HailoRT activates core-ops
///    implicitly on first vstream use — explicit activate/deactivate is illegal.
/// 2. `infer()` writes one frame and reads back outputs.
/// 3. `close()` / `Drop` releases all HailoRT resources in reverse order.
pub struct HailoInferenceModel {
    pub(super) vdevice: hailo_vdevice,
    pub(super) hef: hailo_hef,
    /// Kept alive for the lifetime of the vstreams; under scheduler-driven
    /// activation, HailoRT manages activate/deactivate internally.
    #[allow(dead_code)]
    pub(super) configured_group: hailo_configured_network_group,
    pub(super) input_vstream: hailo_input_vstream,
    pub(super) output_vstream: hailo_output_vstream,
    /// Pre-allocated flat input buffer (H × W × C bytes, u8).
    pub(super) input_buffer: Vec<u8>,
    /// Pre-allocated flat output buffer.  For raw NHWC float32 outputs this is
    /// `output_elems × sizeof(f32)` bytes; for NMS outputs it is the host frame
    /// size as reported by `hailo_get_output_vstream_frame_size`.
    pub(super) output_buffer: Vec<u8>,
    /// Number of f32 elements in the output (only meaningful for NHWC).
    pub(super) output_elems: usize,
    /// Logical output shape, e.g. `[H, W, C]` for NHWC or
    /// `[num_classes, max_bboxes_per_class, 5]` for NMS_BY_CLASS.
    pub(super) output_shape: Vec<usize>,
    /// Output format order — controls how the raw bytes from the vstream are
    /// reshaped back into an `Array<f32, IxDyn>` in `infer()`.
    pub(super) output_order: hailo_format_order_t,
    /// For NMS_BY_CLASS: number of classes (rows in the per-class index).
    pub(super) nms_num_classes: u32,
    /// For NMS_BY_CLASS: maximum bboxes per class (the padded row count).
    pub(super) nms_max_bboxes_per_class: u32,
    pub(super) closed: bool,
}

// SAFETY: The HailoRT runtime synchronizes internally; these opaque pointers
// are owned by this struct and all access goes through &mut self, which
// prevents data races. The VStream handles may be safely moved to another
// thread that then becomes the exclusive owner.
unsafe impl Send for HailoInferenceModel {}

impl HailoInferenceModel {
    /// Open a Hailo 8 NPU model from `hef_path` and prepare it for inference.
    ///
    /// `timeout_ms` is forwarded to both input and output virtual streams.
    ///
    /// # Errors
    /// Returns `InferenceError::Hailo(code)` for any non-zero `hailo_status`.
    /// Returns `InferenceError::InvalidShape` if the HEF has no usable vstreams.
    pub fn new(hef_path: &Path, timeout_ms: u32) -> Result<Self, InferenceError> {
        // ---------- 1. VDevice ----------
        let mut vdevice_params: hailo_vdevice_params_t = unsafe {
            // SAFETY: `hailo_init_vdevice_params` fills a fully owned, stack-allocated
            // struct via its out-pointer.  The pointer is valid for the duration of the call.
            let mut p = MaybeUninit::<hailo_vdevice_params_t>::uninit();
            check(hailo_init_vdevice_params(p.as_mut_ptr()))?;
            p.assume_init()
        };
        vdevice_params.scheduling_algorithm = HAILO_SCHEDULING_ALGORITHM_ROUND_ROBIN;

        let vdevice = unsafe {
            // SAFETY: `vdevice_params` is fully initialised; the out-pointer receives
            // a newly allocated handle that we are responsible for releasing.
            let mut handle = MaybeUninit::<hailo_vdevice>::uninit();
            check(hailo_create_vdevice(
                &mut vdevice_params as *mut _,
                handle.as_mut_ptr(),
            ))?;
            handle.assume_init()
        };

        // ---------- 2. HEF ----------
        let c_path = CString::new(
            hef_path
                .to_str()
                .ok_or_else(|| InferenceError::InvalidShape("HEF path is not valid UTF-8".into()))?,
        )
        .map_err(|e| InferenceError::InvalidShape(e.to_string()))?;

        let hef = unsafe {
            // SAFETY: `c_path` is a valid NUL-terminated C string; the out-pointer
            // receives a newly allocated HEF handle.
            let mut handle = MaybeUninit::<hailo_hef>::uninit();
            check(hailo_create_hef_file(handle.as_mut_ptr(), c_path.as_ptr()))?;
            handle.assume_init()
        };

        // ---------- 3. Configure vdevice ----------
        let mut configure_params = unsafe {
            // SAFETY: both `vdevice` and `hef` are live valid handles; the struct is
            // fully initialised by this call.
            let mut p = MaybeUninit::uninit();
            // NOTE: the actual C signature is `(hef, vdevice, params)` — the
            // first two arguments are reversed compared to most other VDevice
            // APIs in HailoRT. Mismatching this order was the original cause
            // of the segfault inside `libhailort.so`'s protobuf parser.
            check(hailo_init_configure_params_by_vdevice(
                hef,
                vdevice,
                p.as_mut_ptr(),
            ))?;
            p.assume_init()
        };

        const MAX_GROUPS: usize = 8;
        let mut ng_buf = {
            // Build an array of MaybeUninit without requiring Copy.
            let mut arr: [MaybeUninit<hailo_configured_network_group>; MAX_GROUPS] =
                unsafe { MaybeUninit::uninit().assume_init() };
            for slot in &mut arr {
                *slot = MaybeUninit::uninit();
            }
            arr
        };
        let mut ng_count: usize = MAX_GROUPS;

        unsafe {
            // SAFETY: `configure_params` is initialised; `ng_buf` has capacity `ng_count`
            // and we pass a pointer to its first element.
            check(hailo_configure_vdevice(
                vdevice,
                hef,
                &mut configure_params as *mut _,
                ng_buf[0].as_mut_ptr(),
                &mut ng_count as *mut _,
            ))?;
        }

        if ng_count == 0 {
            return Err(InferenceError::InvalidShape(
                "HEF contains no network groups".into(),
            ));
        }
        // SAFETY: hailo_configure_vdevice filled the first `ng_count` elements.
        let configured_group = unsafe { ng_buf[0].assume_init() };

        // ---------- 4. (Scheduler-driven activation) ----------
        // The vdevice was created with HAILO_SCHEDULING_ALGORITHM_ROUND_ROBIN,
        // so HailoRT activates the core-op implicitly when vstreams are used.
        // Explicit `hailo_activate_network_group` returns
        // HAILO_INVALID_OPERATION in this mode and must NOT be called.

        // ---------- 5. Query vstream shapes from HEF ----------
        // Allocate the buffer without relying on Copy for hailo_vstream_info_t.
        let mut vstream_info_buf: Vec<MaybeUninit<hailo_vstream_info_t>> =
            (0..MAX_VSTREAM_INFOS)
                .map(|_| MaybeUninit::<hailo_vstream_info_t>::uninit())
                .collect();
        let mut vstream_count: usize = MAX_VSTREAM_INFOS;

        unsafe {
            // SAFETY: `hef` is live; buffer has capacity `vstream_count`; NULL name
            // selects the default network group.
            check(hailo_hef_get_all_vstream_infos(
                hef,
                std::ptr::null(),
                vstream_info_buf[0].as_mut_ptr(),
                &mut vstream_count as *mut _,
            ))?;
        }

        // Partition into input (H2D) and output (D2H) infos.
        let mut input_infos: Vec<hailo_vstream_info_t> = Vec::new();
        let mut output_infos: Vec<hailo_vstream_info_t> = Vec::new();
        for i in 0..vstream_count {
            // SAFETY: indices 0..vstream_count were initialised by `hailo_hef_get_vstream_infos`.
            // `assume_init_read` copies the value out without moving from the Vec slot.
            let info = unsafe { vstream_info_buf[i].assume_init_read() };
            if info.direction == HAILO_H2D_STREAM {
                input_infos.push(info);
            } else {
                output_infos.push(info);
            }
        }

        if input_infos.is_empty() {
            return Err(InferenceError::InvalidShape(
                "HEF has no input vstreams".into(),
            ));
        }
        if output_infos.is_empty() {
            return Err(InferenceError::InvalidShape(
                "HEF has no output vstreams".into(),
            ));
        }

        let in_info = &input_infos[0];
        let out_info = &output_infos[0];

        // Inputs are always 3-D image tensors (HEFs we ship use NHWC u8 input).
        // SAFETY: `shape` union field is valid for non-NMS vstreams.
        let in_shape = unsafe { in_info.__bindgen_anon_1.shape };
        let input_size =
            (in_shape.height as usize) * (in_shape.width as usize) * (in_shape.features as usize);

        // The output may be a regular 3-D tensor (NHWC) or an NMS bbox stream.
        // Inspect `out_info.format.order` to choose the correct user format
        // and ndarray shape.
        let out_order = out_info.format.order;
        let nms = is_nms_order(out_order);

        let (output_elems, output_shape, nms_num_classes, nms_max_bboxes_per_class);
        if nms {
            // SAFETY: when `format.order` is one of the NMS orders, the union
            // member that is live is `nms_shape`, not `shape`.
            let nms_shape = unsafe { out_info.__bindgen_anon_1.nms_shape };
            output_elems = 0; // not used on the NMS path
            // Downstream `parse_yolo_output` expects `(num_classes, max_det, 5)`
            // with columns `[y1, x1, y2, x2, score]`.  That maps directly onto
            // NMS_BY_CLASS, so emit that shape regardless of which NMS variant
            // we got — the parser treats unused/empty rows as score-0
            // detections, which `FindClass` filters out via `min_conf`.
            output_shape = vec![
                nms_shape.number_of_classes as usize,
                nms_shape.max_bboxes_per_class as usize,
                5,
            ];
            nms_num_classes = nms_shape.number_of_classes;
            nms_max_bboxes_per_class = nms_shape.max_bboxes_per_class;
        } else {
            // SAFETY: non-NMS vstreams expose the 3-D shape variant.
            let out_shape_3d = unsafe { out_info.__bindgen_anon_1.shape };
            output_elems = (out_shape_3d.height as usize)
                * (out_shape_3d.width as usize)
                * (out_shape_3d.features as usize);
            output_shape = vec![
                out_shape_3d.height as usize,
                out_shape_3d.width as usize,
                out_shape_3d.features as usize,
            ];
            nms_num_classes = 0;
            nms_max_bboxes_per_class = 0;
        }

        // ---------- 6. Create input vstream (u8, NHWC) ----------
        let in_params = build_input_vstream_params(in_info, timeout_ms);
        let input_vstream = unsafe {
            // SAFETY: `configured_group` is live; `in_params` is a valid 1-element
            // C array; the out-pointer receives the created stream handle.
            let mut handle = MaybeUninit::<hailo_input_vstream>::uninit();
            check(hailo_create_input_vstreams(
                configured_group,
                &in_params as *const _,
                1,
                handle.as_mut_ptr(),
            ))?;
            handle.assume_init()
        };

        // ---------- 7. Create output vstream ----------
        // For NMS-enabled HEFs we must request the native NMS user format
        // (HailoRT explicitly rejects NHWC for NMS streams).  Pass the format
        // straight through from the vstream info; the float32 type that ships
        // in NMS infos already matches our `hailo_bbox_float32_t` decoder.
        let out_params = build_output_vstream_params(out_info, timeout_ms);
        let output_vstream = unsafe {
            // SAFETY: `configured_group` is live; `out_params` is a valid 1-element
            // C array; the out-pointer receives the created stream handle.
            let mut handle = MaybeUninit::<hailo_output_vstream>::uninit();
            check(hailo_create_output_vstreams(
                configured_group,
                &out_params as *const _,
                1,
                handle.as_mut_ptr(),
            ))?;
            handle.assume_init()
        };

        // Output buffer size: for NMS streams the host frame size is dynamic
        // (count prefix + N × bbox record per class) so we ask HailoRT.  For
        // raw NHWC float32 we already know it from the 3-D shape.
        let output_buffer_bytes = if nms {
            let mut sz: usize = 0;
            unsafe {
                // SAFETY: `output_vstream` is a valid live handle returned just
                // above; out-pointer is to a stack-allocated `usize`.
                check(hailo_get_output_vstream_frame_size(
                    output_vstream,
                    &mut sz as *mut usize,
                ))?;
            }
            sz
        } else {
            output_elems * std::mem::size_of::<f32>()
        };

        Ok(Self {
            vdevice,
            hef,
            configured_group,
            input_vstream,
            output_vstream,
            input_buffer: vec![0u8; input_size],
            output_buffer: vec![0u8; output_buffer_bytes],
            output_elems,
            output_shape,
            output_order: out_order,
            nms_num_classes,
            nms_max_bboxes_per_class,
            closed: false,
        })
    }
}

/// Build a `hailo_input_vstream_params_by_name_t` for the given vstream info.
fn build_input_vstream_params(
    info: &hailo_vstream_info_t,
    timeout_ms: u32,
) -> hailo_input_vstream_params_by_name_t {
    let fmt = make_format(HAILO_FORMAT_TYPE_UINT8);
    let params = default_vstream_params(fmt, timeout_ms);
    let mut result = hailo_input_vstream_params_by_name_t {
        name: [0u8; 128],
        params,
    };
    // Copy the stream name from vstream_info into the params struct.
    for (dst, &src) in result.name.iter_mut().zip(info.name.iter()) {
        *dst = src;
    }
    result
}

/// Build a `hailo_output_vstream_params_by_name_t` for the given vstream info.
///
/// The user format mirrors `info.format` so NMS-enabled HEFs (whose order is
/// `HAILO_FORMAT_ORDER_HAILO_NMS_BY_*`) get the format they require — HailoRT
/// rejects NHWC for those streams.  For non-NMS outputs we still want float32
/// dequantized data, so we override the type on the NHWC path.
fn build_output_vstream_params(
    info: &hailo_vstream_info_t,
    timeout_ms: u32,
) -> hailo_output_vstream_params_by_name_t {
    let fmt = if is_nms_order(info.format.order) {
        // Pass the native NMS format straight through.  HailoRT will emit
        // packed `hailo_bbox_float32_t` records on the host side.
        hailo_format_t {
            type_: info.format.type_,
            order: info.format.order,
            flags: HAILO_FORMAT_FLAGS_NONE,
        }
    } else {
        // Regular 3-D tensor: keep the historical NHWC float32 user format.
        make_format(HAILO_FORMAT_TYPE_FLOAT32)
    };
    let params = default_vstream_params(fmt, timeout_ms);
    let mut result = hailo_output_vstream_params_by_name_t {
        name: [0u8; 128],
        params,
    };
    for (dst, &src) in result.name.iter_mut().zip(info.name.iter()) {
        *dst = src;
    }
    result
}

impl InferenceModel for HailoInferenceModel {
    /// Run single-frame inference.
    ///
    /// `input` must have the same flat byte count as the model's input shape.
    ///
    /// # Errors
    /// Returns `InferenceError::Closed` if the model has been closed.
    /// Returns `InferenceError::Hailo(code)` on HailoRT failure.
    fn infer(&mut self, input: &Array<u8, IxDyn>) -> Result<Array<f32, IxDyn>, InferenceError> {
        if self.closed {
            return Err(InferenceError::Closed);
        }

        // Copy input into pre-allocated flat buffer.
        let flat: Vec<u8> = input.iter().copied().collect();
        if flat.len() != self.input_buffer.len() {
            return Err(InferenceError::InvalidShape(format!(
                "expected {} bytes, got {}",
                self.input_buffer.len(),
                flat.len()
            )));
        }
        self.input_buffer.copy_from_slice(&flat);

        unsafe {
            // SAFETY: `input_vstream` is live; `input_buffer` has the correct byte
            // count for the model's input shape as determined at construction time.
            check(hailo_vstream_write_raw_buffer(
                self.input_vstream,
                self.input_buffer.as_ptr().cast(),
                self.input_buffer.len(),
            ))?;
        }

        unsafe {
            // SAFETY: `output_vstream` is live; `output_buffer` was sized to
            // the host frame size at construction time (either NHWC bytes or
            // the NMS frame size returned by HailoRT).
            check(hailo_vstream_read_raw_buffer(
                self.output_vstream,
                self.output_buffer.as_mut_ptr().cast(),
                self.output_buffer.len(),
            ))?;
        }

        if is_nms_order(self.output_order) {
            // Parse a packed NMS_BY_CLASS frame into a (num_classes, max_det, 5)
            // ndarray with rows `[y_min, x_min, y_max, x_max, score]`.
            //
            // Wire layout (host side, packed, little-endian):
            //   for each class:
            //     float32 bbox_count
            //     hailo_bbox_float32_t[bbox_count]   // 5 × f32 = 20 bytes
            //
            // Empty rows past `bbox_count` stay zero-filled, so their score is
            // 0.0 and the downstream `FindClass` filter drops them via
            // `min_conf`.
            return parse_nms_by_class(
                &self.output_buffer,
                self.nms_num_classes as usize,
                self.nms_max_bboxes_per_class as usize,
            );
        }

        // Reinterpret output bytes as f32 (little-endian from HailoRT).
        let f32_data: Vec<f32> = self
            .output_buffer
            .chunks_exact(std::mem::size_of::<f32>())
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();

        Array::from_shape_vec(IxDyn(&self.output_shape), f32_data)
            .map_err(|e| InferenceError::InvalidShape(e.to_string()))
    }

    fn close(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;

        unsafe {
            // SAFETY: all handles are live and in valid state; released in reverse
            // creation order to satisfy HailoRT ownership invariants.
            // HailoRT 4.23 uses plural release functions that take a pointer + count.
            hailo_release_output_vstreams(&self.output_vstream as *const _, 1);
            hailo_release_input_vstreams(&self.input_vstream as *const _, 1);
            // No explicit deactivate: scheduler-driven activation means HailoRT
            // tears down the core-op when the configured group is released
            // (which happens as part of `hailo_release_vdevice`).
            hailo_release_hef(self.hef);
            hailo_release_vdevice(self.vdevice);
        }
    }
}

impl Drop for HailoInferenceModel {
    fn drop(&mut self) {
        self.close();
    }
}

/// Decode a packed `HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS` host frame into a
/// `(num_classes, max_bboxes_per_class, 5)` ndarray.
///
/// Each row is `[y_min, x_min, y_max, x_max, score]`, matching the column
/// order Python emits and `parse_yolo_output` expects.
///
/// Rows past `bbox_count` for a class are filled with zeros; their score is
/// then below any sane `min_conf` so `FindClass` discards them downstream.
fn parse_nms_by_class(
    buffer: &[u8],
    num_classes: usize,
    max_bboxes_per_class: usize,
) -> Result<Array<f32, IxDyn>, InferenceError> {
    let bbox_size = std::mem::size_of::<hailo_bbox_float32_t>();
    debug_assert_eq!(bbox_size, 5 * std::mem::size_of::<f32>());

    let mut out = vec![0f32; num_classes * max_bboxes_per_class * 5];
    let mut cursor = 0usize;

    for class_idx in 0..num_classes {
        // Read `float32 bbox_count` for this class.
        if cursor + 4 > buffer.len() {
            return Err(InferenceError::InvalidShape(format!(
                "NMS buffer underrun reading bbox_count for class {class_idx}"
            )));
        }
        let count_f = f32::from_le_bytes([
            buffer[cursor],
            buffer[cursor + 1],
            buffer[cursor + 2],
            buffer[cursor + 3],
        ]);
        cursor += 4;
        let count = count_f as usize;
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
            // hailo_bbox_float32_t is repr(C, packed) with field order
            // y_min, x_min, y_max, x_max, score — copy verbatim.
            for k in 0..5 {
                let f = f32::from_le_bytes([
                    buffer[off + k * 4],
                    buffer[off + k * 4 + 1],
                    buffer[off + k * 4 + 2],
                    buffer[off + k * 4 + 3],
                ]);
                out[class_row_base + j * 5 + k] = f;
            }
        }
        cursor += count * bbox_size;
    }

    Array::from_shape_vec(
        IxDyn(&[num_classes, max_bboxes_per_class, 5]),
        out,
    )
    .map_err(|e| InferenceError::InvalidShape(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Closing a model twice must not double-free or panic (guard logic test).
    #[test]
    fn double_close_guard_is_idempotent() {
        struct Guard {
            closed: bool,
        }
        impl Guard {
            fn close(&mut self) {
                if self.closed {
                    return;
                }
                self.closed = true;
            }
        }
        let mut g = Guard { closed: false };
        g.close();
        g.close();
        assert!(g.closed);
    }

    /// `InferenceError::Hailo` must display the status code.
    #[test]
    fn hailo_error_display() {
        let err = InferenceError::Hailo(42);
        assert_eq!(err.to_string(), "HailoRT status 42");
    }

    /// Parse a hand-crafted NMS_BY_CLASS frame: 2 classes, max 3 bboxes each.
    /// Class 0 has 1 bbox, class 1 has 2 bboxes.  The result must be padded
    /// to (2, 3, 5) with zeros in unused rows.
    #[test]
    fn parse_nms_by_class_basic() {
        let mut buf: Vec<u8> = Vec::new();
        // Class 0: 1 bbox.
        buf.extend_from_slice(&1.0f32.to_le_bytes());
        for v in [0.1f32, 0.2, 0.3, 0.4, 0.9] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        // Class 1: 2 bboxes.
        buf.extend_from_slice(&2.0f32.to_le_bytes());
        for v in [0.5f32, 0.6, 0.7, 0.8, 0.7] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for v in [0.11f32, 0.22, 0.33, 0.44, 0.55] {
            buf.extend_from_slice(&v.to_le_bytes());
        }

        let arr = parse_nms_by_class(&buf, 2, 3).expect("parse ok");
        assert_eq!(arr.shape(), &[2, 3, 5]);
        assert!((arr[[0, 0, 4]] - 0.9).abs() < 1e-6);
        assert_eq!(arr[[0, 1, 4]], 0.0); // padded
        assert!((arr[[1, 0, 0]] - 0.5).abs() < 1e-6);
        assert!((arr[[1, 1, 4]] - 0.55).abs() < 1e-6);
        assert_eq!(arr[[1, 2, 4]], 0.0); // padded
    }
}
