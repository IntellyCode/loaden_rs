/// Common interface that every motor implementation must satisfy.
///
/// Mirrors `robot/motion/motor/abstract.py`.  The Python `Protocol` used
/// `*args, **kwargs` for `start`; in Rust we choose a single `f64` scalar
/// (`value`) which is the speed percentage for DC motors and the angle in
/// degrees for servo motors.
pub trait MotorProtocol: Send {
    /// Human-readable identifier used in log messages and configuration
    /// lookups.
    fn name(&self) -> &str;

    /// `true` while the motor is active (between a successful `start` and the
    /// matching `stop`).
    fn is_running(&self) -> bool;

    /// Begin motor activity.
    ///
    /// `value` is the primary scalar argument — speed (−100..100 %) for DC
    /// motors, angle (degrees) for servo motors.  Implementations should
    /// guard against double-start and log the transition.
    fn start(&mut self, value: f64);

    /// Cease motor activity and release resources.
    ///
    /// Implementations should guard against calling stop on an idle motor.
    fn stop(&mut self);
}
