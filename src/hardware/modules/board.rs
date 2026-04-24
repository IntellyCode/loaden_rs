/// Pin name constants mirroring the Python `_FakeBoard` / real `board` module.
/// These are plain string tags — no trait needed.
pub struct Board;

impl Board {
    pub const SCL: &'static str = "SCL";
    pub const SDA: &'static str = "SDA";
    pub const SCLK: &'static str = "SCLK";
    pub const MOSI: &'static str = "MOSI";
    pub const MISO: &'static str = "MISO";
    pub const D5: &'static str = "D5";
}
