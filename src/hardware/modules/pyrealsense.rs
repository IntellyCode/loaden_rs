use crate::hardware::modules::camera::Intrinsics;

/// Deproject a 2D pixel with depth into 3D camera coordinates using a pinhole model.
#[must_use]
pub fn deproject_pixel_to_point(intr: &Intrinsics, pixel: (f32, f32), depth: f32) -> [f32; 3] {
    let (x, y) = pixel;
    let big_x = (x - intr.ppx) / intr.fx * depth;
    let big_y = (y - intr.ppy) / intr.fy * depth;
    let big_z = depth;
    [big_x, big_y, big_z]
}
