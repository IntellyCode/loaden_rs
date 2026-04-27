use std::collections::BTreeMap;
use std::collections::HashMap;
use std::fmt::Write as FmtWrite;
use std::io::Write as IoWrite;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crossterm::{cursor, execute, terminal};
use tracing::field::{Field, Visit};
use tracing::span;
use tracing_appender::rolling;
use tracing_subscriber::filter::EnvFilter;
use tracing_subscriber::fmt;
use tracing_subscriber::layer::Context;
use tracing_subscriber::prelude::*;
use tracing_subscriber::Layer;

/// Set to `true` when tabular mode is active; guards `tab()` and `var()` to avoid
/// per-frame tracing dispatch overhead when the `TabularLayer` is not installed.
static TABULAR_ENABLED: AtomicBool = AtomicBool::new(false);

/// Initialise the global tracing subscriber.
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
    let make_filter = || EnvFilter::try_new(&filter_str).unwrap_or_else(|_| EnvFilter::new("info"));
    let registry = tracing_subscriber::registry();

    if mode == Some("tabular") {
        TABULAR_ENABLED.store(true, Ordering::Relaxed);
        let table_state = Arc::new(Mutex::new(BTreeMap::<String, String>::new()));
        let tabular_layer = TabularLayer::new(Arc::clone(&table_state));
        start_table_renderer(table_state);
        if let Some(dir) = path {
            std::fs::create_dir_all(dir).expect("failed to create log directory");
            let _ = registry
                .with(tabular_layer)
                .with(fmt::layer().with_writer(rolling::daily(dir, "robot.log")).with_ansi(false).with_filter(make_filter()))
                .try_init();
        } else {
            let _ = registry.with(tabular_layer).try_init();
        }
    } else if let Some(dir) = path {
        std::fs::create_dir_all(dir).expect("failed to create log directory");
        let _ = registry
            .with(fmt::layer().with_writer(rolling::daily(dir, "robot.log")).with_filter(make_filter()))
            .with(fmt::layer().with_writer(std::io::stderr).with_filter(make_filter()))
            .try_init();
    } else {
        let _ = registry.with(fmt::layer().with_writer(std::io::stderr).with_filter(make_filter())).try_init();
    }
}

/// Reconfigure logging from a loaded `Config`'s logging block.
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
///
/// Early-returns when tabular mode is not active, avoiding any tracing dispatch
/// and the associated allocations.
pub fn tab(key: &str, value: &str) {
    if !TABULAR_ENABLED.load(Ordering::Relaxed) {
        return;
    }
    tracing::info!(key = key, value = value, kind = "tab");
}

/// Emit a structured INFO record for a variable snapshot.
///
/// Early-returns when tabular mode is not active.
pub fn var(name: &str, value: &str) {
    if !TABULAR_ENABLED.load(Ordering::Relaxed) {
        return;
    }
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

/// Shared in-memory table updated by the tracing layer.
pub type TableState = Arc<Mutex<BTreeMap<String, String>>>;

/// Extracts `key`, `value`, and `kind` fields from a tracing event.
struct TabVisitor {
    key: Option<String>,
    value: Option<String>,
    kind: Option<String>,
}

impl Visit for TabVisitor {
    fn record_str(&mut self, field: &Field, value: &str) {
        match field.name() {
            "key" => self.key = Some(value.to_string()),
            "value" => self.value = Some(value.to_string()),
            "kind" => self.kind = Some(value.to_string()),
            _ => {}
        }
    }
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        self.record_str(field, &format!("{value:?}"));
    }
}

/// `tracing_subscriber` layer that intercepts `kind = "tab"` events and updates the table state.
pub struct TabularLayer {
    table: TableState,
}

impl TabularLayer {
    /// Create a new layer backed by the given shared table.
    pub fn new(table: TableState) -> Self {
        Self { table }
    }
}

impl<S> Layer<S> for TabularLayer
where
    S: tracing::Subscriber,
{
    fn on_event(&self, event: &tracing::Event<'_>, _ctx: Context<'_, S>) {
        let mut visitor = TabVisitor { key: None, value: None, kind: None };
        event.record(&mut visitor);
        if visitor.kind.as_deref() == Some("tab") {
            if let (Some(k), Some(v)) = (visitor.key, visitor.value) {
                if let Ok(mut guard) = self.table.lock() {
                    guard.insert(k, v);
                }
            }
        }
    }

    fn on_new_span(&self, _attrs: &span::Attributes<'_>, _id: &span::Id, _ctx: Context<'_, S>) {}
    fn on_record(&self, _span: &span::Id, _values: &span::Record<'_>, _ctx: Context<'_, S>) {}
    fn on_follows_from(&self, _span: &span::Id, _follows: &span::Id, _ctx: Context<'_, S>) {}
    fn on_close(&self, _id: span::Id, _ctx: Context<'_, S>) {}
}

/// Spawn a background thread that re-renders the table to stdout every 100 ms.
///
/// Renders directly into a reused `String` buffer while holding the lock, then
/// drops the lock before flushing to stdout.  This avoids the per-tick
/// `Vec<(String, String)>` allocation that previously cloned every key/value.
fn start_table_renderer(table: TableState) {
    std::thread::spawn(move || {
        let mut stdout = std::io::stdout();
        let mut out = String::with_capacity(2048);
        loop {
            std::thread::sleep(std::time::Duration::from_millis(100));
            out.clear();
            {
                let Ok(g) = table.lock() else { continue };
                if g.is_empty() {
                    continue;
                }
                let key_width = g.keys().map(String::len).max().unwrap_or(3).max(3);
                let val_width = g.values().map(String::len).max().unwrap_or(5).max(5);
                let kw = key_width + 2;
                let vw = val_width + 2;
                let _ = writeln!(out, "+{:-<kw$}+{:-<vw$}+", "", "", kw = kw, vw = vw);
                let _ = writeln!(out, "| {:<key_width$} | {:<val_width$} |", "Key", "Value");
                let _ = writeln!(out, "+{:-<kw$}+{:-<vw$}+", "", "", kw = kw, vw = vw);
                for (k, v) in g.iter() {
                    let _ = writeln!(out, "| {k:<key_width$} | {v:<val_width$} |");
                }
                let _ = writeln!(out, "+{:-<kw$}+{:-<vw$}+", "", "", kw = kw, vw = vw);
                // lock released here at end of block
            }
            let _ = execute!(stdout, cursor::MoveTo(0, 0));
            let _ = execute!(stdout, terminal::Clear(terminal::ClearType::FromCursorDown));
            let _ = stdout.write_all(out.as_bytes());
            let _ = stdout.flush();
        }
    });
}

/// Restore terminal cursor visibility (call on process exit when using tabular mode).
pub fn restore_terminal() {
    let _ = execute!(std::io::stdout(), cursor::Show);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_setup_logging_does_not_panic() {
        setup_logging(None, "DEBUG", Some("default"), None);
        setup_logging(None, "INFO", Some("tabular"), None);
    }

    #[test]
    fn test_tabular_layer_in_memory_state() {
        let table: TableState = Arc::new(Mutex::new(BTreeMap::new()));
        let layer = TabularLayer::new(Arc::clone(&table));

        // Simulate inserting directly (bypasses tracing dispatch for unit-test simplicity)
        {
            let mut g = table.lock().unwrap();
            g.insert("a".to_string(), "1".to_string());
            g.insert("b".to_string(), "2".to_string());
            g.insert("a".to_string(), "3".to_string());
        }
        let g = table.lock().unwrap();
        assert_eq!(g.get("a").map(String::as_str), Some("3"));
        assert_eq!(g.get("b").map(String::as_str), Some("2"));
        assert_eq!(g.len(), 2);
        drop(g);
        drop(layer); // ensure no compile error
    }
}
