/// Returns `true` when the `SIMULATE` env-var is set to "1", "true", or "yes".
#[must_use]
pub fn simulate() -> bool {
    std::env::var("SIMULATE")
        .is_ok_and(|v| matches!(v.to_lowercase().as_str(), "1" | "true" | "yes"))
}

/// Returns the active simulation camera mode (`"sim"` or `"bag"`).
///
/// # Panics
/// Panics if `SIMULATE` is false or `SIM_CAMERA` is not `"sim"` or `"bag"`.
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
