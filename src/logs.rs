use std::collections::HashMap;
use std::path::Path;

use tracing::warn;
use tracing_appender::rolling;
use tracing_subscriber::filter::EnvFilter;
use tracing_subscriber::fmt;
use tracing_subscriber::prelude::*;

/// Initialise the global tracing subscriber.
///
/// # Parameters
/// - `path`          — When `Some`, a daily-rotating log file is created inside that directory
///                     (the directory is created if it does not exist).
/// - `level`         — Minimum level for the stderr sink and the file sink.
///                     Recognised values: TRACE, DEBUG, INFO, WARN / WARNING, ERROR.
///                     Python-only levels are mapped: SUCCESS → INFO, CRITICAL → ERROR.
/// - `mode`          — `Some("default")` or `None`: add a stderr sink.
///                     `Some("tabular")`: **no-op** — TabularSink is not ported to Rust
///                     (it was a debug-only rich terminal UI, not production-critical).
/// - `module_levels` — Optional per-module overrides, e.g. `{"my_module": "DEBUG"}`.
///                     Applied as `EnvFilter` directives.
///
/// # Note on Python level mapping
/// - `SUCCESS`  (loguru custom) → `INFO`
/// - `CRITICAL` (loguru alias)  → `ERROR`
/// - `WARNING`  (loguru alias)  → `WARN`
pub fn setup_logging(
    path: Option<&Path>,
    level: &str,
    mode: Option<&str>,
    module_levels: Option<&HashMap<String, String>>,
) {
    let level = normalise_level(level);

    // Build an EnvFilter starting from the global level.
    let mut filter_str = level.to_string();

    if let Some(ml) = module_levels {
        for (module, lvl) in ml {
            let lvl = normalise_level(lvl);
            filter_str.push_str(&format!(",{}={}", module, lvl));
        }
    }

    let env_filter = EnvFilter::try_new(&filter_str)
        .unwrap_or_else(|_| EnvFilter::new("info"));

    let registry = tracing_subscriber::registry().with(env_filter);

    match mode {
        Some("tabular") => {
            // TabularSink (rich Live terminal UI) is not ported — debug convenience only.
            warn!("tabular mode not supported in Rust port");
            // Still install a minimal subscriber so tracing calls don't panic.
            let _ = registry.with(fmt::layer().with_writer(std::io::stderr)).try_init();
        }
        // "default" or None: stderr sink.
        _ => {
            if let Some(dir) = path {
                std::fs::create_dir_all(dir).expect("failed to create log directory");
                let file_appender = rolling::daily(dir, "robot.log");
                let file_layer = fmt::layer().with_writer(file_appender);
                let stderr_layer = fmt::layer().with_writer(std::io::stderr);
                let _ = registry.with(file_layer).with(stderr_layer).try_init();
            } else {
                let stderr_layer = fmt::layer().with_writer(std::io::stderr);
                let _ = registry.with(stderr_layer).try_init();
            }
        }
    }
}

/// Emit a structured INFO record representing a tabular key/value update.
///
/// Fields: `key`, `value`, `kind="tab"`.
pub fn tab(key: &str, value: &str) {
    tracing::info!(key = key, value = value, kind = "tab");
}

/// Emit a structured INFO record representing a variable snapshot.
///
/// Fields: `name`, `value`, `kind="var"`.
pub fn var(name: &str, value: &str) {
    tracing::info!(name = name, value = value, kind = "var");
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Normalise Python/loguru level names to tracing-compatible strings.
fn normalise_level(level: &str) -> &str {
    match level.to_uppercase().as_str() {
        "SUCCESS" => "info",
        "CRITICAL" => "error",
        "WARNING" => "warn",
        "WARN" => "warn",
        "ERROR" => "error",
        "INFO" => "info",
        "DEBUG" => "debug",
        "TRACE" => "trace",
        _ => "info",
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_setup_logging_does_not_panic() {
        // Both calls must complete without panicking.
        // try_init() returns Err if a subscriber is already set — that is fine.
        setup_logging(None, "DEBUG", Some("default"), None);
        setup_logging(None, "INFO", Some("tabular"), None);
    }
}
