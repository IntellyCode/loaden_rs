#![cfg(not(feature = "simulate"))]

//! Intel RealSense camera driver using the `realsense-rust` safe high-level wrapper.
//!
//! Mirrors `RealSenseCamera` from
//! `robot/hardware/modules/camera/realsense_camera.py`.
//!
//! Enabled only with the `hardware-realsense` Cargo feature. The default build
//! is not affected.

use std::collections::HashSet;
use std::sync::Mutex;
use std::time::Duration;

use ndarray::{Array2, Array3};
use realsense_rust::{
    config::Config,
    context::Context,
    frame::{ColorFrame as RsColorFrame, DepthFrame as RsDepthFrame, PixelKind},
    kind::{Rs2DistortionModel, Rs2Format, Rs2ProductLine, Rs2StreamKind},
    pipeline::{ActivePipeline, InactivePipeline},
};

use super::frame::{ColorFrame, DepthFrame};
use super::intrinsics::{DistortionModel, Intrinsics};
use super::Camera;

// ---------------------------------------------------------------------------
// RealSenseCamera
// ---------------------------------------------------------------------------

/// RealSense camera backed by `realsense-rust`.
///
/// Call [`Camera::setup`] before [`Camera::read`]. The `device` parameter of
/// `setup` is ignored: the RealSense SDK auto-enumerates connected devices
/// (per user's explicit confirmation).
///
/// `ActivePipeline` holds `NonNull` raw pointers that are not `Sync`. We wrap
/// it in a `Mutex` so that `RealSenseCamera` satisfies the `Camera: Sync`
/// bound. The mutex is acquired on every `read` / `setup` / `close` call —
/// these are already blocking operations so the lock contention is negligible.
pub struct RealSenseCamera {
    pipeline: Mutex<Option<ActivePipeline>>,
    depth_intrinsics: Intrinsics,
    color_intrinsics: Intrinsics,
}

impl RealSenseCamera {
    /// Construct an uninitialised camera. Call [`Camera::setup`] before use.
    #[must_use]
    pub fn new() -> Self {
        let dummy = Intrinsics {
            width: 0,
            height: 0,
            fx: 0.0,
            fy: 0.0,
            ppx: 0.0,
            ppy: 0.0,
            coeffs: [0.0; 5],
            model: DistortionModel::None,
        };
        Self {
            pipeline: Mutex::new(None),
            depth_intrinsics: dummy,
            color_intrinsics: dummy,
        }
    }
}

impl Default for RealSenseCamera {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Camera trait impl
// ---------------------------------------------------------------------------

impl Camera for RealSenseCamera {
    /// Configure and start the RealSense pipeline.
    ///
    /// `device` is ignored; the SDK picks the first available device.
    /// Panics if no RealSense device is connected.
    fn setup(&mut self, _device: &str, width: u32, height: u32, fps: u32) {
        // Stop any running pipeline first (mirrors Python's `if self._pipeline is not None`).
        {
            let mut guard = self.pipeline.lock().expect("pipeline mutex poisoned");
            if let Some(active) = guard.take() {
                let _ = active.stop();
            }
        }

        let ctx = Context::new()
            .expect("Failed to create RealSense context");

        let devices = ctx.query_devices(HashSet::from([Rs2ProductLine::Any]));
        assert!(
            !devices.is_empty(),
            "No RealSense devices found. Ensure the camera is connected and librealsense2 is installed."
        );

        let pipeline = InactivePipeline::try_from(&ctx)
            .expect("Failed to create RealSense pipeline from context");

        let mut cfg = Config::new();
        cfg.enable_stream(
            Rs2StreamKind::Color,
            None,
            width as usize,
            height as usize,
            Rs2Format::Rgb8,
            fps as usize,
        )
        .expect("Failed to enable RealSense color stream");
        cfg.enable_stream(
            Rs2StreamKind::Depth,
            None,
            width as usize,
            height as usize,
            Rs2Format::Z16,
            fps as usize,
        )
        .expect("Failed to enable RealSense depth stream");

        let active = pipeline
            .start(Some(cfg))
            .expect("Failed to start RealSense pipeline");

        let profile = active.profile();
        let streams = profile.streams();

        let depth_stream = streams
            .iter()
            .find(|s| s.kind() == Rs2StreamKind::Depth)
            .expect("No depth stream in pipeline profile");
        let color_stream = streams
            .iter()
            .find(|s| s.kind() == Rs2StreamKind::Color)
            .expect("No color stream in pipeline profile");

        let rs_depth_intr = depth_stream
            .intrinsics()
            .expect("Failed to get depth stream intrinsics");
        let rs_color_intr = color_stream
            .intrinsics()
            .expect("Failed to get color stream intrinsics");

        self.depth_intrinsics = map_intrinsics(&rs_depth_intr);
        self.color_intrinsics = map_intrinsics(&rs_color_intr);
        *self.pipeline.lock().expect("pipeline mutex poisoned") = Some(active);
    }

    /// Wait up to 5 000 ms for a (color, depth) frame pair.
    ///
    /// Panics if either frame is absent — mirrors Python's `raise RuntimeError`.
    fn read(&mut self) -> (ColorFrame, DepthFrame) {
        let mut guard = self.pipeline.lock().expect("pipeline mutex poisoned");
        let pipeline = guard
            .as_mut()
            .expect("RealSenseCamera::read called before setup");

        let composite = pipeline
            .wait(Some(Duration::from_millis(5000)))
            .expect("RealSense pipeline timed out or errored waiting for frames");

        // No alignment performed (no rs.align / align.process call); matches
        // Python tests/vfh-kernel-optimized which removed the rs.align step.

        // --- color ---
        let mut color_frames: Vec<RsColorFrame> = composite.frames_of_type::<RsColorFrame>();
        let color_rs = color_frames
            .pop()
            .expect("RealSense camera did not return a color frame");

        let h = color_rs.height();
        let w = color_rs.width();

        let mut color_buf: Vec<u8> = Vec::with_capacity(h * w * 3);
        for row in 0..h {
            for col in 0..w {
                match color_rs
                    .get(col, row)
                    .expect("color pixel index out of range")
                {
                    PixelKind::Rgb8 { r, g, b } => {
                        color_buf.push(*r);
                        color_buf.push(*g);
                        color_buf.push(*b);
                    }
                    _ => panic!("Unexpected pixel kind for color frame (expected Rgb8)"),
                }
            }
        }
        // Safety: we filled exactly h*w*3 bytes.
        let color_array =
            Array3::from_shape_vec((h, w, 3), color_buf).expect("color shape mismatch");

        // --- depth ---
        let mut depth_frames: Vec<RsDepthFrame> = composite.frames_of_type::<RsDepthFrame>();
        let depth_rs = depth_frames
            .pop()
            .expect("RealSense camera did not return a depth frame");

        let dh = depth_rs.height();
        let dw = depth_rs.width();

        let mut depth_buf: Vec<u16> = Vec::with_capacity(dh * dw);
        for row in 0..dh {
            for col in 0..dw {
                match depth_rs
                    .get(col, row)
                    .expect("depth pixel index out of range")
                {
                    PixelKind::Z16 { depth } => {
                        depth_buf.push(*depth);
                    }
                    _ => panic!("Unexpected pixel kind for depth frame (expected Z16)"),
                }
            }
        }
        let depth_array =
            Array2::from_shape_vec((dh, dw), depth_buf).expect("depth shape mismatch");

        (ColorFrame::new(color_array), DepthFrame::new(depth_array))
    }

    fn depth_intrinsics(&self) -> Intrinsics {
        self.depth_intrinsics
    }

    fn color_intrinsics(&self) -> Intrinsics {
        self.color_intrinsics
    }

    /// Stop the RealSense pipeline and release resources.
    fn close(&mut self) {
        let mut guard = self.pipeline.lock().expect("pipeline mutex poisoned");
        if let Some(active) = guard.take() {
            let _ = active.stop();
        }
    }
}

// ---------------------------------------------------------------------------
// Intrinsics mapping helper
// ---------------------------------------------------------------------------

/// Convert a `realsense_rust` [`Rs2Intrinsics`] into our [`Intrinsics`].
fn map_intrinsics(rs: &realsense_rust::base::Rs2Intrinsics) -> Intrinsics {
    let dist = rs.distortion();
    Intrinsics {
        width: rs.width() as u32,
        height: rs.height() as u32,
        fx: rs.fx(),
        fy: rs.fy(),
        ppx: rs.ppx(),
        ppy: rs.ppy(),
        coeffs: dist.coeffs,
        model: map_distortion_model(dist.model),
    }
}

/// Map `realsense_rust`'s distortion model enum to our [`DistortionModel`].
fn map_distortion_model(model: Rs2DistortionModel) -> DistortionModel {
    match model {
        Rs2DistortionModel::None => DistortionModel::None,
        Rs2DistortionModel::BrownConrady => DistortionModel::BrownConrady,
        Rs2DistortionModel::BrownConradyInverse => DistortionModel::InverseBrownConrady,
        Rs2DistortionModel::BrownConradyModified => DistortionModel::ModifiedBrownConrady,
        Rs2DistortionModel::KannalaBrandt => DistortionModel::KannalaBrandt4,
        // FThetaFisheye has no direct equivalent; fall back to None.
        Rs2DistortionModel::FThetaFisheye => DistortionModel::None,
    }
}
