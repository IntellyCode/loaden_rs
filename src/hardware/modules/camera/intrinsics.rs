/// Distortion model used by the camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DistortionModel {
    None,
    BrownConrady,
    InverseBrownConrady,
    ModifiedBrownConrady,
    KannalaBrandt4,
}

/// Camera intrinsic parameters.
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
