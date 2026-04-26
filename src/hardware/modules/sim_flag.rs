/// Returns `true` when the `SIMULATE` env-var is set to "1", "true", or "yes"
/// (case-insensitive).  Callers that want a startup log should invoke this
/// function explicitly and log the result themselves.
#[must_use]
pub fn simulate() -> bool {
    std::env::var("SIMULATE")
        .is_ok_and(|v| matches!(v.to_lowercase().as_str(), "1" | "true" | "yes"))
}

/// Returns the active simulation camera mode (`"sim"` or `"bag"`).
///
/// Reads `SIM_CAMERA` once at startup via [`std::sync::OnceLock`].
/// Defaults to `"sim"` when the env var is unset.
/// Panics if the value is not one of `"sim"` or `"bag"` (mirrors Python's
/// `assert SIM_CAMERA in ("bag", "sim")`).
///
/// # Panics
/// - When called while [`simulate()`] is `false` (mirrors Python's
///   `assert not SIMULATE or SIM_CAMERA in (...)`).
/// - When `SIM_CAMERA` is set to a value other than `"sim"` or `"bag"`.
#[must_use]
pub fn sim_camera() -> &'static str {
    use std::sync::OnceLock;

    static SIM_CAMERA: OnceLock<String> = OnceLock::new();

    assert!(
        simulate(),
        "sim_camera() must only be called when simulate() is true (SIMULATE env var not set)"
    );

    SIM_CAMERA.get_or_init(|| {
        let raw = std::env::var("SIM_CAMERA").unwrap_or_else(|_| "sim".to_owned());
        let lower = raw.to_lowercase();
        assert!(
            matches!(lower.as_str(), "sim" | "bag"),
            "SIM_CAMERA must be \"sim\" or \"bag\", got: {raw:?}"
        );
        lower
    })
}
