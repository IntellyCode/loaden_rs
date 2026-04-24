/// Returns `true` when the `SIMULATE` env-var is set to "1", "true", or "yes"
/// (case-insensitive).  Callers that want a startup log should invoke this
/// function explicitly and log the result themselves.
#[must_use]
pub fn simulate() -> bool {
    std::env::var("SIMULATE")
        .map(|v| matches!(v.to_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
}
