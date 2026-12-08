//! Production logging policy for the node process.
//!
//! The default is deliberately quiet: lifecycle events from this crate at
//! `info`, Raft's own internal state machine at `warn` (its INFO stream is a
//! state dump on every tick), and tower-http's per-request span at `off`.
//! Operators opt into more detail with `--log-filter`/`REKHA_LOG`.
//!
//! Logs always go to stderr so stdout stays usable for command output. The
//! `auto` format is text on a terminal and JSON when redirected or
//! containerised; ANSI is only emitted on a terminal.

use std::io::IsTerminal;
use std::sync::atomic::{AtomicBool, Ordering};

use clap::ValueEnum;
use tracing_subscriber::EnvFilter;

static ACTIVE: AtomicBool = AtomicBool::new(false);

/// Minimum level when no explicit filter is supplied.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum LogLevel {
    Trace,
    Debug,
    Info,
    Warn,
    Error,
}

impl LogLevel {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Trace => "trace",
            Self::Debug => "debug",
            Self::Info => "info",
            Self::Warn => "warn",
            Self::Error => "error",
        }
    }
}

/// Output format. `Auto` resolves to text on a terminal, JSON otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum LogFormat {
    Auto,
    Text,
    Json,
}

/// Logging options collected from `init`/`join`.
pub(crate) struct LogConfig {
    pub(crate) level: Option<LogLevel>,
    pub(crate) filter: Option<String>,
    pub(crate) format: LogFormat,
}

/// Install the process-wide subscriber.
///
/// # Errors
///
/// Returns an error for an invalid filter directive or if a subscriber is
/// already installed. A bad logging flag is a configuration mistake and must
/// fail before the node opens its data directory, not silently fall back.
pub(crate) fn init(config: LogConfig) -> Result<(), Box<dyn std::error::Error>> {
    let filter = selected_filter(&config);
    let env_filter = EnvFilter::try_new(&filter).map_err(|e| -> Box<dyn std::error::Error> {
        format!("invalid log filter `{filter}`: {e}").into()
    })?;

    let format = resolved_format(config.format);
    let ansi = format == LogFormat::Text && stderr_is_terminal() && color_allowed();

    match format {
        LogFormat::Text => tracing_subscriber::fmt()
            .with_env_filter(env_filter)
            .with_writer(std::io::stderr)
            .with_ansi(ansi)
            .with_target(true)
            .with_level(true)
            .with_thread_ids(false)
            .with_thread_names(false)
            .with_file(false)
            .with_line_number(false)
            .compact()
            .try_init()
            .map_err(|e| -> Box<dyn std::error::Error> {
                format!("could not install the log subscriber: {e}").into()
            })?,
        LogFormat::Json => tracing_subscriber::fmt()
            .json()
            .flatten_event(false)
            .with_current_span(true)
            .with_span_list(false)
            .with_env_filter(env_filter)
            .with_writer(std::io::stderr)
            .with_ansi(false)
            .try_init()
            .map_err(|e| -> Box<dyn std::error::Error> {
                format!("could not install the log subscriber: {e}").into()
            })?,
        LogFormat::Auto => unreachable!("resolved above"),
    }

    ACTIVE.store(true, Ordering::Relaxed);
    Ok(())
}

/// Whether [`init`] has installed the subscriber.
pub(crate) fn is_active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

fn selected_filter(config: &LogConfig) -> String {
    if let Some(filter) = config
        .filter
        .as_deref()
        .map(str::trim)
        .filter(|f| !f.is_empty())
    {
        return filter.to_string();
    }
    if let Some(level) = config.level {
        return default_filter(level);
    }
    if let Ok(filter) = std::env::var("RUST_LOG")
        && !filter.trim().is_empty()
    {
        return filter;
    }
    default_filter(LogLevel::Info)
}

fn default_filter(level: LogLevel) -> String {
    // `tower_http` only carries the default "started processing request"
    // events. Our own `rekha_api::http` span/response events are the ones an
    // operator wants, so keep the library's own trace off at every level.
    format!(
        "{},openraft=warn,tower_http=off,hyper=warn,rustls=warn,reqwest=warn,axum=warn",
        level.as_str()
    )
}

fn resolved_format(format: LogFormat) -> LogFormat {
    match format {
        LogFormat::Auto if stderr_is_terminal() => LogFormat::Text,
        LogFormat::Auto => LogFormat::Json,
        other => other,
    }
}

fn stderr_is_terminal() -> bool {
    std::io::stderr().is_terminal()
}

fn color_allowed() -> bool {
    std::env::var_os("NO_COLOR").is_none()
        && std::env::var("TERM")
            .map(|term| term != "dumb")
            .unwrap_or(true)
}
