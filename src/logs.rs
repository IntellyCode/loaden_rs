use std::collections::HashMap;
use std::fmt::Write as FmtWrite;
use std::path::Path;

use tracing::warn;
use tracing_appender::rolling;
use tracing_subscriber::filter::EnvFilter;
use tracing_subscriber::fmt;
use tracing_subscriber::prelude::*;

/// Initialise the global tracing subscriber.
///
/// - `path` — optional daily-rotating log directory.
/// - `level` — minimum level; Python aliases (SUCCESS, CRITICAL, WARNING) are mapped.
/// - `mode` — `"default"` or `None`: stderr. `"tabular"`: no-op (not ported).
/// - `module_levels` — per-module overrides applied as `EnvFilter` directives.
///
/// # Panics
/// Panics if `path` is `Some` and the log directory cannot be created.
#[allow(clippy::implicit_hasher)]
pub fn setup_logging(
    path: Option<&Path>,
    level: &str,
    mode: Option<&str>,
    module_levels: Option<&HashMap<String, String>>,
) {
    let level = normalise_level(level);
    let mut filter_str = level.to_string();
    if let Some(ml) = module_levels {
        for (module, lvl) in ml {
            let _ = write!(filter_str, ",{module}={}", normalise_level(lvl));
        }
    }
    let env_filter = EnvFilter::try_new(&filter_str).unwrap_or_else(|_| EnvFilter::new("info"));
    let registry = tracing_subscriber::registry().with(env_filter);

    match mode {
        Some("tabular") => {
            warn!("tabular mode not supported in Rust port");
            let _ = registry.with(fmt::layer().with_writer(std::io::stderr)).try_init();
        }
        _ => {
            if let Some(dir) = path {
                std::fs::create_dir_all(dir).expect("failed to create log directory");
                let _ = registry
                    .with(fmt::layer().with_writer(rolling::daily(dir, "robot.log")))
                    .with(fmt::layer().with_writer(std::io::stderr))
                    .try_init();
            } else {
                let _ = registry.with(fmt::layer().with_writer(std::io::stderr)).try_init();
            }
        }
    }
}

/// Reconfigure logging from a loaded `Config`'s logging block.
///
/// Convenience wrapper used by both binary entry points to avoid duplicating the
/// level/module-level extraction logic.
pub fn reconfigure_from_config(config: &crate::config::Config) {
    let log = config.logging();
    let path = log.path.as_deref().map(std::path::Path::new);
    let level = format!("{:?}", log.default_level).to_uppercase();
    let module_levels: HashMap<String, String> = log
        .module_levels
        .iter()
        .map(|(k, v)| (k.clone(), format!("{v:?}").to_uppercase()))
        .collect();
    setup_logging(path, &level, Some(&log.mode), Some(&module_levels));
}

/// Emit a structured INFO record for a tabular key/value update.
pub fn tab(key: &str, value: &str) {
    tracing::info!(key = key, value = value, kind = "tab");
}

/// Emit a structured INFO record for a variable snapshot.
pub fn var(name: &str, value: &str) {
    tracing::info!(name = name, value = value, kind = "var");
}

fn normalise_level(level: &str) -> &str {
    match level.to_uppercase().as_str() {
        "CRITICAL" | "ERROR" => "error",
        "WARNING" | "WARN" => "warn",
        "DEBUG" => "debug",
        "TRACE" => "trace",
        _ => "info",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_setup_logging_does_not_panic() {
        setup_logging(None, "DEBUG", Some("default"), None);
        setup_logging(None, "INFO", Some("tabular"), None);
    }
}
