/// Distortion model used by the camera.
///
/// Matches the models exposed by the Intel `RealSense` SDK.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DistortionModel {
    None,
    BrownConrady,
    InverseBrownConrady,
    ModifiedBrownConrady,
    KannalaBrandt4,
}

/// Camera intrinsic parameters.
///
/// Mirrors the duck-typed intrinsics object from `pyrealsense2`.
#[derive(Debug, Clone, Copy)]
pub struct Intrinsics {
    pub width: u32,
    pub height: u32,
    pub fx: f32,
    pub fy: f32,
    pub ppx: f32,
    pub ppy: f32,
    pub coeffs: [f32; 5],
    pub model: DistortionModel,
}
