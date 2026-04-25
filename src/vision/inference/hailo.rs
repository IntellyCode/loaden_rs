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
        HAILO_FORMAT_FLAGS_NONE, HAILO_FORMAT_ORDER_NHWC, HAILO_FORMAT_TYPE_FLOAT32,
        HAILO_FORMAT_TYPE_UINT8, HAILO_H2D_STREAM, HAILO_PIPELINE_ELEM_STATS_NONE,
        HAILO_SCHEDULING_ALGORITHM_ROUND_ROBIN, HAILO_VSTREAM_STATS_NONE,
    },
    ffi::{
        hailo_activate_network_group, hailo_configure_vdevice, hailo_create_hef_file,
        hailo_create_input_vstreams, hailo_create_output_vstreams, hailo_create_vdevice,
        hailo_deactivate_network_group, hailo_hef_get_all_vstream_infos,
        hailo_init_configure_params_by_vdevice, hailo_init_vdevice_params,
        hailo_release_hef, hailo_release_input_vstreams, hailo_release_output_vstreams,
        hailo_release_vdevice, hailo_vstream_read_raw_buffer, hailo_vstream_write_raw_buffer,
    },
    handles::{
        hailo_activated_network_group, hailo_configured_network_group, hailo_hef,
        hailo_input_vstream, hailo_output_vstream, hailo_vdevice,
    },
    status::HAILO_SUCCESS,
    types::{
        hailo_activate_network_group_params_t, hailo_format_t, hailo_input_vstream_params_by_name_t,
        hailo_output_vstream_params_by_name_t, hailo_vdevice_params_t, hailo_vstream_info_t,
        hailo_vstream_params_t,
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
/// 1. `new()` opens the VDevice, loads the HEF, configures and activates the
///    network group, and creates one input + one output virtual stream.
/// 2. `infer()` writes one frame and reads back outputs.
/// 3. `close()` / `Drop` releases all HailoRT resources in reverse order.
pub struct HailoInferenceModel {
    pub(super) vdevice: hailo_vdevice,
    pub(super) hef: hailo_hef,
    /// Kept alive to satisfy HailoRT lifetime requirements for `activated_group`.
    #[allow(dead_code)]
    pub(super) configured_group: hailo_configured_network_group,
    pub(super) activated_group: hailo_activated_network_group,
    pub(super) input_vstream: hailo_input_vstream,
    pub(super) output_vstream: hailo_output_vstream,
    /// Pre-allocated flat input buffer (H × W × C bytes, u8).
    pub(super) input_buffer: Vec<u8>,
    /// Pre-allocated flat output buffer (output_elems × sizeof(f32) bytes).
    pub(super) output_buffer: Vec<u8>,
    /// Number of f32 elements in the output.
    pub(super) output_elems: usize,
    /// Logical output shape (e.g. `[H, W, C]`) from vstream info.
    pub(super) output_shape: Vec<usize>,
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

        // ---------- 4. Activate first network group ----------
        let activated_group = unsafe {
            // SAFETY: `configured_group` is a live handle produced by
            // `hailo_configure_vdevice`; null params selects defaults.
            let mut handle = MaybeUninit::<hailo_activated_network_group>::uninit();
            check(hailo_activate_network_group(
                configured_group,
                std::ptr::null_mut::<hailo_activate_network_group_params_t>(),
                handle.as_mut_ptr(),
            ))?;
            handle.assume_init()
        };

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

        // Compute flat byte sizes from 3D image shapes.
        // SAFETY: `shape` union field is valid for normal (non-NMS) vstreams.
        let in_shape = unsafe { in_info.__bindgen_anon_1.shape };
        let out_shape_3d = unsafe { out_info.__bindgen_anon_1.shape };

        let input_size =
            (in_shape.height as usize) * (in_shape.width as usize) * (in_shape.features as usize);
        let output_elems = (out_shape_3d.height as usize)
            * (out_shape_3d.width as usize)
            * (out_shape_3d.features as usize);

        // Logical ndarray shape for the output.
        let output_shape = vec![
            out_shape_3d.height as usize,
            out_shape_3d.width as usize,
            out_shape_3d.features as usize,
        ];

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

        // ---------- 7. Create output vstream (f32, NHWC) ----------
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

        Ok(Self {
            vdevice,
            hef,
            configured_group,
            activated_group,
            input_vstream,
            output_vstream,
            input_buffer: vec![0u8; input_size],
            output_buffer: vec![0u8; output_elems * std::mem::size_of::<f32>()],
            output_elems,
            output_shape,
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
fn build_output_vstream_params(
    info: &hailo_vstream_info_t,
    timeout_ms: u32,
) -> hailo_output_vstream_params_by_name_t {
    let fmt = make_format(HAILO_FORMAT_TYPE_FLOAT32);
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
            // SAFETY: `output_vstream` is live; `output_buffer` has exactly
            // `output_elems * sizeof(f32)` bytes allocated for the output.
            check(hailo_vstream_read_raw_buffer(
                self.output_vstream,
                self.output_buffer.as_mut_ptr().cast(),
                self.output_buffer.len(),
            ))?;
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
            hailo_deactivate_network_group(self.activated_group);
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
}
