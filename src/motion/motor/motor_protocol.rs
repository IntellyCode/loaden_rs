/// Common interface that every motor implementation must satisfy.
pub trait MotorProtocol: Send {
    fn name(&self) -> &str;
    fn is_running(&self) -> bool;
    fn start(&mut self, value: f64);
    fn stop(&mut self);
}
