#![cfg(not(feature = "simulate"))]

//! Intel RealSense camera driver using the `realsense-rust` safe high-level wrapper.

use std::collections::HashSet;
use std::sync::Mutex;
use std::time::Duration;

use ndarray::{Array2, Array3};
use realsense_rust::{
    config::Config,
    context::Context,
    frame::{ColorFrame as RsColorFrame, DepthFrame as RsDepthFrame},
    kind::{Rs2DistortionModel, Rs2Format, Rs2ProductLine, Rs2StreamKind},
    pipeline::{ActivePipeline, InactivePipeline},
    processing_blocks::align::Align,
};

use super::frame::{ColorFrame, DepthFrame};
use super::intrinsics::{DistortionModel, Intrinsics};
use super::Camera;

/// RealSense camera backed by `realsense-rust`.
pub struct RealSenseCamera {
    pipeline: Mutex<Option<ActivePipeline>>,
    align: Mutex<Option<Align>>,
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
            align: Mutex::new(None),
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

// SAFETY: All mutable state inside `RealSenseCamera` is guarded by a `Mutex`, so the struct
// can safely be sent across threads and shared by reference.  The underlying librealsense2
// C API is documented as thread-safe; `realsense-rust 1.3` simply does not propagate that
// guarantee to `Align` (and similar processing-block wrappers) via `Send`/`Sync` impls.
unsafe impl Send for RealSenseCamera {}
unsafe impl Sync for RealSenseCamera {}

impl Camera for RealSenseCamera {
    /// Configure and start the RealSense pipeline. Panics if no device is connected.
    fn setup(&mut self, _device: &str, width: u32, height: u32, fps: u32) {
        if let Some(active) = self.pipeline.lock().expect("pipeline mutex poisoned").take() {
            let _ = active.stop();
        }

        let ctx = Context::new().expect("Failed to create RealSense context");
        let devices = ctx.query_devices(HashSet::from([Rs2ProductLine::Any]));
        assert!(!devices.is_empty(), "No RealSense devices found.");

        let pipeline =
            InactivePipeline::try_from(&ctx).expect("Failed to create RealSense pipeline");

        let mut cfg = Config::new();
        cfg.enable_stream(Rs2StreamKind::Color, None, width as usize, height as usize, Rs2Format::Rgb8, fps as usize)
            .expect("Failed to enable color stream");
        cfg.enable_stream(Rs2StreamKind::Depth, None, width as usize, height as usize, Rs2Format::Z16, fps as usize)
            .expect("Failed to enable depth stream");

        let active = pipeline.start(Some(cfg)).expect("Failed to start RealSense pipeline");
        let streams = active.profile().streams();

        let depth_stream = streams.iter().find(|s| s.kind() == Rs2StreamKind::Depth)
            .expect("No depth stream in pipeline profile");
        let color_stream = streams.iter().find(|s| s.kind() == Rs2StreamKind::Color)
            .expect("No color stream in pipeline profile");

        self.depth_intrinsics = map_intrinsics(&depth_stream.intrinsics().expect("depth intrinsics"));
        self.color_intrinsics = map_intrinsics(&color_stream.intrinsics().expect("color intrinsics"));
        *self.pipeline.lock().expect("pipeline mutex poisoned") = Some(active);
        let align = Align::new(Rs2StreamKind::Color, 10).expect("Failed to create Align processing block");
        *self.align.lock().expect("align mutex poisoned") = Some(align);
    }

    /// Wait up to 2 000 ms for a (color, depth) frame pair aligned to the colour viewport.
    fn read(&mut self) -> (ColorFrame, DepthFrame) {
        let mut guard = self.pipeline.lock().expect("pipeline mutex poisoned");
        let pipeline = guard.as_mut().expect("RealSenseCamera::read called before setup");

        let composite = pipeline
            .wait(Some(Duration::from_millis(2000)))
            .expect("RealSense pipeline timed out waiting for frames");

        let mut align_guard = self.align.lock().expect("align mutex poisoned");
        let aligned = if let Some(align) = align_guard.as_mut() {
            align.queue(composite).expect("Align::queue failed");
            align.wait(Duration::from_millis(100)).expect("Align::wait failed")
        } else {
            composite
        };

        let mut color_frames: Vec<RsColorFrame> = aligned.frames_of_type::<RsColorFrame>();
        let color_rs = color_frames.pop().expect("No color frame returned");
        let (h, w) = (color_rs.height(), color_rs.width());

        // SAFETY: color stream configured as Rgb8; buffer is h*w*3 contiguous bytes.
        let color_buf: Vec<u8> = unsafe {
            std::slice::from_raw_parts(color_rs.get_data() as *const _ as *const u8, h * w * 3).to_vec()
        };
        let color_array = Array3::from_shape_vec((h, w, 3), color_buf).expect("color shape mismatch");

        let mut depth_frames: Vec<RsDepthFrame> = aligned.frames_of_type::<RsDepthFrame>();
        let depth_rs = depth_frames.pop().expect("No depth frame returned");
        let (dh, dw) = (depth_rs.height(), depth_rs.width());

        // SAFETY: depth stream configured as Z16; buffer is dh*dw contiguous u16 values.
        let depth_buf: Vec<u16> = unsafe {
            std::slice::from_raw_parts(depth_rs.get_data() as *const _ as *const u16, dh * dw).to_vec()
        };
        let depth_array = Array2::from_shape_vec((dh, dw), depth_buf).expect("depth shape mismatch");

        (ColorFrame::new(color_array), DepthFrame::new(depth_array))
    }

    fn depth_intrinsics(&self) -> Intrinsics {
        self.depth_intrinsics
    }

    fn color_intrinsics(&self) -> Intrinsics {
        self.color_intrinsics
    }

    fn close(&mut self) {
        self.align.lock().expect("align mutex poisoned").take();
        if let Some(active) = self.pipeline.lock().expect("pipeline mutex poisoned").take() {
            let _ = active.stop();
        }
    }
}

/// Convert a `realsense_rust` intrinsics struct into our [`Intrinsics`].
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

/// Map `realsense_rust`'s distortion model to our [`DistortionModel`].
fn map_distortion_model(model: Rs2DistortionModel) -> DistortionModel {
    match model {
        Rs2DistortionModel::None => DistortionModel::None,
        Rs2DistortionModel::BrownConrady => DistortionModel::BrownConrady,
        Rs2DistortionModel::BrownConradyInverse => DistortionModel::InverseBrownConrady,
        Rs2DistortionModel::BrownConradyModified => DistortionModel::ModifiedBrownConrady,
        Rs2DistortionModel::KannalaBrandt => DistortionModel::KannalaBrandt4,
        Rs2DistortionModel::FThetaFisheye => DistortionModel::None, // no direct equivalent
    }
}
