//! Hailo AI accelerator (`VDevice`) abstraction.
//!
//! Mirrors `VDevice` ownership in Python's `HardwareContext` — the context owns
//! exactly one `VDevice` and exposes it under a lock so all `HailoInferenceModel`
//! instances share the same physical NPU.  Creating a second `VDevice` against
//! the same Hailo 8 returns `HAILO_OUT_OF_PHYSICAL_DEVICES`.
//!
//! Two impls live here:
//!   - `FakeVDevice` (simulate only) — no-op stub.
//!   - `RpiVDevice` (real hardware on Linux only) — owns a raw `hailo_vdevice`
//!     handle and releases it in `Drop`.

#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
#[allow(unsafe_code)]
mod real {
    use std::mem::MaybeUninit;

    use hailort_sys::{
        enums::HAILO_SCHEDULING_ALGORITHM_ROUND_ROBIN,
        ffi::{hailo_create_vdevice, hailo_init_vdevice_params, hailo_release_vdevice},
        handles::hailo_vdevice,
        status::HAILO_SUCCESS,
        types::hailo_vdevice_params_t,
    };

    use super::VDevice;

    /// Real-hardware `VDevice` — owns one `hailo_vdevice` handle for the whole
    /// process.  Released in `Drop`.
    pub struct RpiVDevice {
        handle: hailo_vdevice,
    }

    // SAFETY: The HailoRT runtime synchronises internally; the handle is moved
    // into this struct and accessed only through `&self`/`&mut self` paths
    // gated by the surrounding `Mutex<Box<dyn VDevice>>`.
    unsafe impl Send for RpiVDevice {}
    unsafe impl Sync for RpiVDevice {}

    impl RpiVDevice {
        /// Open the single shared Hailo 8 VDevice with the round-robin scheduler.
        ///
        /// # Panics
        /// Panics if HailoRT cannot allocate the VDevice — there is no graceful
        /// fallback on real hardware.
        #[must_use]
        pub fn new() -> Self {
            let mut vdevice_params: hailo_vdevice_params_t = unsafe {
                // SAFETY: out-pointer to a stack-allocated struct that the call
                // fully initialises.
                let mut p = MaybeUninit::<hailo_vdevice_params_t>::uninit();
                let s = hailo_init_vdevice_params(p.as_mut_ptr());
                assert!(s == HAILO_SUCCESS, "hailo_init_vdevice_params failed: {s}");
                p.assume_init()
            };
            vdevice_params.scheduling_algorithm = HAILO_SCHEDULING_ALGORITHM_ROUND_ROBIN;

            let handle = unsafe {
                // SAFETY: `vdevice_params` is fully initialised; the out-pointer
                // receives a newly allocated handle owned by this struct.
                let mut h = MaybeUninit::<hailo_vdevice>::uninit();
                let s = hailo_create_vdevice(&mut vdevice_params as *mut _, h.as_mut_ptr());
                assert!(s == HAILO_SUCCESS, "hailo_create_vdevice failed: {s}");
                h.assume_init()
            };

            Self { handle }
        }

        /// Return the raw `hailo_vdevice` handle owned by this struct.
        ///
        /// The caller MUST hold the surrounding mutex guard for the duration
        /// of any HailoRT call that uses the returned handle.
        #[must_use]
        pub fn as_raw(&self) -> hailo_vdevice {
            self.handle
        }
    }

    impl Default for RpiVDevice {
        fn default() -> Self {
            Self::new()
        }
    }

    impl VDevice for RpiVDevice {
        fn close(&mut self) {
            // No-op: handle is released by Drop.  HailoRT does not provide an
            // idempotent "close" hook separate from release.
        }

        fn as_raw_hailo(&self) -> hailo_vdevice {
            self.handle
        }
    }

    impl Drop for RpiVDevice {
        fn drop(&mut self) {
            unsafe {
                // SAFETY: `handle` is live (constructed in `new`) and has not
                // been released elsewhere — `RpiVDevice` is the sole owner.
                hailo_release_vdevice(self.handle);
            }
        }
    }
}

#[cfg(all(not(feature = "simulate"), target_os = "linux"))]
pub use real::RpiVDevice;

/// Hailo VDevice trait — implemented by `FakeVDevice` on simulate and
/// `RpiVDevice` on real hardware.  Kept minimal: the only shared method is
/// `close`, which mirrors Python's `__del__` cleanup hook.
///
/// On real hardware an additional `as_raw_hailo()` method exposes the raw
/// `hailo_vdevice` FFI handle.  `HardwareContext::hailo_raw()` uses this to
/// hand the handle to `HailoInferenceModel::new` while still routing access
/// through the shared mutex (mirroring Python's `with hailo_bus() as vdevice`).
pub trait VDevice: Send + Sync {
    fn close(&mut self);

    /// Return the raw `hailo_vdevice` handle.  Real-hardware only.
    #[cfg(all(not(feature = "simulate"), target_os = "linux"))]
    fn as_raw_hailo(&self) -> hailort_sys::handles::hailo_vdevice;
}

// ---------------------------------------------------------------------------
// Sim impl
// ---------------------------------------------------------------------------

/// No-op `VDevice` stub for simulation.
#[cfg(feature = "simulate")]
pub struct FakeVDevice;

#[cfg(feature = "simulate")]
impl VDevice for FakeVDevice {
    fn close(&mut self) {}
}
