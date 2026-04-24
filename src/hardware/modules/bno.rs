/// IMU operating-mode constants from the BNO055 data-sheet.
pub const IMUPLUS_MODE: u8 = 0x08;
pub const NDOF_MODE: u8 = 0x0C;

// ---------------------------------------------------------------------------
// Trait
// ---------------------------------------------------------------------------

/// BNO055 9-DOF IMU abstraction.
///
/// All tuple-valued Python properties become fixed-size arrays:
/// - `euler`, `linear_acceleration`, `gravity` → `[f64; 3]`
/// - `quaternion` → `[f64; 4]`
/// - `calibration_status` → `[i32; 4]`  (sys, gyro, accel, mag)
pub trait Bno055: Send + Sync {
    fn euler(&self) -> [f64; 3];
    fn calibration_status(&self) -> [i32; 4];
    fn temperature(&self) -> i32;
    fn linear_acceleration(&self) -> [f64; 3];
    fn gravity(&self) -> [f64; 3];
    fn quaternion(&self) -> [f64; 4];
    fn mode(&self) -> u8;
    fn set_mode(&mut self, mode: u8);
}

// ---------------------------------------------------------------------------
// Sim impl
// ---------------------------------------------------------------------------

/// No-op BNO055 for simulation.  Returns sensible static values identical to
/// the Python stub (calibration fully done, gravity pointing down, rest zero).
pub struct FakeBno055 {
    mode: u8,
}

impl FakeBno055 {
    #[must_use]
    pub fn new() -> Self {
        Self {
            mode: IMUPLUS_MODE,
        }
    }
}

impl Default for FakeBno055 {
    fn default() -> Self {
        Self::new()
    }
}

impl Bno055 for FakeBno055 {
    fn euler(&self) -> [f64; 3] {
        [0.0, 0.0, 0.0]
    }

    fn calibration_status(&self) -> [i32; 4] {
        [3, 3, 3, 3]
    }

    fn temperature(&self) -> i32 {
        25
    }

    fn linear_acceleration(&self) -> [f64; 3] {
        [0.0, 0.0, 0.0]
    }

    fn gravity(&self) -> [f64; 3] {
        [0.0, 0.0, 9.81]
    }

    fn quaternion(&self) -> [f64; 4] {
        [0.0, 0.0, 0.0, 0.0]
    }

    fn mode(&self) -> u8 {
        self.mode
    }

    fn set_mode(&mut self, mode: u8) {
        self.mode = mode;
    }
}
