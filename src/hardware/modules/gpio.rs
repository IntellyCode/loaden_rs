use std::collections::HashMap;
use std::sync::{Arc, Mutex};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

pub const BCM: &str = "BCM";
pub const OUT: &str = "OUT";
pub const HIGH: u8 = 1;
pub const LOW: u8 = 0;

// ---------------------------------------------------------------------------
// Traits
// ---------------------------------------------------------------------------

/// PWM channel abstraction.
pub trait Pwm: Send + Sync {
    fn start(&self, duty_cycle: f64);
    fn change_duty_cycle(&self, duty_cycle: f64);
    fn stop(&self);
}

/// GPIO controller abstraction.
///
/// `pwm` returns a `Box<dyn Pwm>` so the real-hw impl can return an rppal PWM
/// object while callers work through the trait uniformly.
///
/// Note: the Python stub called `GPIO.setmode(BCM)` and `GPIO.setwarnings(False)`
/// at module load.  In Rust there is no module load side-effect; callers that need
/// this behaviour should call these methods explicitly after constructing the object.
pub trait Gpio: Send + Sync {
    fn setmode(&self, mode: &str);
    fn setwarnings(&self, value: bool);
    fn setup(&self, pin: u32, mode: &str);
    fn output(&self, pin: u32, value: u8);
    /// Create a new PWM channel on `pin` at `frequency` Hz.
    ///
    /// For `FakeGpio`, the returned object is also tracked in an internal list
    /// so that tests can call [`FakeGpio::pwms_snapshot`] to inspect all
    /// created channels.
    fn pwm(&self, pin: u32, frequency: f64) -> Box<dyn Pwm>;
    fn cleanup(&self, pins: &[u32]);
}

// ---------------------------------------------------------------------------
// Sim impl — FakePwm
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct FakePwmInner {
    duty_cycle: f64,
    started: bool,
    stopped: bool,
}

/// A no-op PWM channel for simulation.  State is accessible via `Arc<Mutex<_>>`
/// so tests (or future diagnostics) can inspect it.
pub struct FakePwm {
    pub pin: u32,
    pub frequency: f64,
    inner: Arc<Mutex<FakePwmInner>>,
}

impl FakePwm {
    #[must_use]
    pub fn new(pin: u32, frequency: f64) -> Self {
        Self {
            pin,
            frequency,
            inner: Arc::new(Mutex::new(FakePwmInner {
                duty_cycle: 0.0,
                started: false,
                stopped: false,
            })),
        }
    }

    /// # Panics
    /// Panics if the inner mutex is poisoned.
    #[must_use]
    pub fn duty_cycle(&self) -> f64 {
        self.inner.lock().unwrap().duty_cycle
    }

    /// # Panics
    /// Panics if the inner mutex is poisoned.
    #[must_use]
    pub fn started(&self) -> bool {
        self.inner.lock().unwrap().started
    }

    /// # Panics
    /// Panics if the inner mutex is poisoned.
    #[must_use]
    pub fn stopped(&self) -> bool {
        self.inner.lock().unwrap().stopped
    }
}

impl Pwm for FakePwm {
    fn start(&self, duty_cycle: f64) {
        let mut g = self.inner.lock().unwrap();
        g.started = true;
        g.duty_cycle = duty_cycle;
    }

    fn change_duty_cycle(&self, duty_cycle: f64) {
        self.inner.lock().unwrap().duty_cycle = duty_cycle;
    }

    fn stop(&self) {
        self.inner.lock().unwrap().stopped = true;
    }
}

// ---------------------------------------------------------------------------
// Sim impl — FakeGpio
// ---------------------------------------------------------------------------

/// Snapshot of a single tracked `FakePwm` channel — returned by
/// [`FakeGpio::pwms_snapshot`] for test assertions.
#[derive(Debug, Clone)]
pub struct FakePwmSnapshot {
    pub pin: u32,
    pub frequency: f64,
    pub duty_cycle: f64,
    pub started: bool,
    pub stopped: bool,
}

#[derive(Debug, Default)]
struct FakeGpioInner {
    mode: Option<String>,
    warnings: Option<bool>,
    setup_calls: Vec<(u32, String)>,
    outputs: HashMap<u32, u8>,
    cleaned: Option<Vec<u32>>,
    /// All `FakePwm` instances created via `pwm()`, kept as shared refs so
    /// that test snapshots reflect the latest state.
    pwms: Vec<Arc<Mutex<FakePwmInner>>>,
    pwm_pins: Vec<(u32, f64)>,
}

/// A no-op GPIO controller for simulation.  All state is stored inside a
/// `Mutex` so `FakeGpio` can be shared across threads (`Send + Sync`).
pub struct FakeGpio {
    inner: Mutex<FakeGpioInner>,
}

impl FakeGpio {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(FakeGpioInner::default()),
        }
    }

    /// # Panics
    /// Panics if the inner mutex is poisoned.
    pub fn mode(&self) -> Option<String> {
        self.inner.lock().unwrap().mode.clone()
    }

    /// # Panics
    /// Panics if the inner mutex is poisoned.
    pub fn warnings(&self) -> Option<bool> {
        self.inner.lock().unwrap().warnings
    }

    /// # Panics
    /// Panics if the inner mutex is poisoned.
    pub fn setup_calls(&self) -> Vec<(u32, String)> {
        self.inner.lock().unwrap().setup_calls.clone()
    }

    /// # Panics
    /// Panics if the inner mutex is poisoned.
    pub fn outputs(&self) -> HashMap<u32, u8> {
        self.inner.lock().unwrap().outputs.clone()
    }

    /// # Panics
    /// Panics if the inner mutex is poisoned.
    pub fn cleaned(&self) -> Option<Vec<u32>> {
        self.inner.lock().unwrap().cleaned.clone()
    }

    /// Snapshot of all PWM channels created since the last [`reset_state`].
    ///
    /// # Panics
    /// Panics if the inner mutex is poisoned.
    pub fn pwms_snapshot(&self) -> Vec<FakePwmSnapshot> {
        let g = self.inner.lock().unwrap();
        g.pwms
            .iter()
            .zip(g.pwm_pins.iter())
            .map(|(arc, (pin, freq))| {
                let inner = arc.lock().unwrap();
                FakePwmSnapshot {
                    pin: *pin,
                    frequency: *freq,
                    duty_cycle: inner.duty_cycle,
                    started: inner.started,
                    stopped: inner.stopped,
                }
            })
            .collect()
    }

    /// Reset all recorded state — mirrors the Python `reset_gpio` pytest fixture.
    ///
    /// # Panics
    /// Panics if the inner mutex is poisoned.
    pub fn reset_state(&self) {
        let mut g = self.inner.lock().unwrap();
        *g = FakeGpioInner::default();
    }
}

impl Default for FakeGpio {
    fn default() -> Self {
        Self::new()
    }
}

impl Gpio for FakeGpio {
    fn setmode(&self, mode: &str) {
        self.inner.lock().unwrap().mode = Some(mode.to_string());
    }

    fn setwarnings(&self, value: bool) {
        self.inner.lock().unwrap().warnings = Some(value);
    }

    fn setup(&self, pin: u32, mode: &str) {
        self.inner
            .lock()
            .unwrap()
            .setup_calls
            .push((pin, mode.to_string()));
    }

    fn output(&self, pin: u32, value: u8) {
        self.inner.lock().unwrap().outputs.insert(pin, value);
    }

    fn pwm(&self, pin: u32, frequency: f64) -> Box<dyn Pwm> {
        let shared_inner = Arc::new(Mutex::new(FakePwmInner {
            duty_cycle: 0.0,
            started: false,
            stopped: false,
        }));
        {
            let mut g = self.inner.lock().unwrap();
            g.pwms.push(Arc::clone(&shared_inner));
            g.pwm_pins.push((pin, frequency));
        }
        Box::new(FakePwm {
            pin,
            frequency,
            inner: shared_inner,
        })
    }

    fn cleanup(&self, pins: &[u32]) {
        self.inner.lock().unwrap().cleaned = Some(pins.to_vec());
    }
}
