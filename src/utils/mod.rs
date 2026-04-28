pub mod curves;
pub mod data;
pub mod exp_moving_avg;
pub mod median;
pub mod similarity;

pub use curves::{parabola_2_points, parabola_3_points, quadratic_bezier};
pub use data::Data;
pub use exp_moving_avg::{EmaScalar, EmaVec};
pub use median::Median;
pub use similarity::{cosine_similarity, l2_normalize};
