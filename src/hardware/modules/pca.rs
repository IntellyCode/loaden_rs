use std::sync::Mutex;

// ---------------------------------------------------------------------------
// Traits
// ---------------------------------------------------------------------------

/// A single PWM output channel on a PCA9685 board.
pub trait PcaChannel: Send + Sync {
    fn duty_cycle(&self) -> u16;
    fn set_duty_cycle(&mut self, value: u16);
}

/// PCA9685 16-channel PWM driver abstraction.
pub trait Pca9685: Send + Sync {
    fn frequency(&self) -> f64;
    fn set_frequency(&mut self, hz: f64);
    fn deinit(&mut self);
    /// Return a mutable reference to channel `idx` (0-based, 0..=15).
    fn channel_mut(&mut self, idx: usize) -> &mut dyn PcaChannel;
}

// ---------------------------------------------------------------------------
// Sim impl
// ---------------------------------------------------------------------------

pub struct FakePcaChannel {
    duty_cycle: u16,
}

impl FakePcaChannel {
    fn new() -> Self {
        Self { duty_cycle: 0 }
    }
}

impl PcaChannel for FakePcaChannel {
    fn duty_cycle(&self) -> u16 {
        self.duty_cycle
    }

    fn set_duty_cycle(&mut self, value: u16) {
        self.duty_cycle = value;
    }
}

/// No-op PCA9685 driver for simulation.  Holds 16 independent channels.
pub struct FakePca9685 {
    frequency: f64,
    channels: [FakePcaChannel; 16],
}

impl FakePca9685 {
    #[must_use]
    pub fn new() -> Self {
        Self {
            frequency: 50.0,
            channels: std::array::from_fn(|_| FakePcaChannel::new()),
        }
    }
}

impl Default for FakePca9685 {
    fn default() -> Self {
        Self::new()
    }
}

impl Pca9685 for FakePca9685 {
    fn frequency(&self) -> f64 {
        self.frequency
    }

    fn set_frequency(&mut self, hz: f64) {
        self.frequency = hz;
    }

    fn deinit(&mut self) {}

    fn channel_mut(&mut self, idx: usize) -> &mut dyn PcaChannel {
        &mut self.channels[idx]
    }
}

/// Thread-safe wrapper around `FakePca9685` for use across threads.
///
/// When a `Mutex`-wrapped variant is needed, callers can wrap `FakePca9685`
/// themselves.  This type is provided as a convenience.
pub struct SharedFakePca9685(pub Mutex<FakePca9685>);

impl SharedFakePca9685 {
    #[must_use]
    pub fn new() -> Self {
        Self(Mutex::new(FakePca9685::new()))
    }
}

impl Default for SharedFakePca9685 {
    fn default() -> Self {
        Self::new()
    }
}
