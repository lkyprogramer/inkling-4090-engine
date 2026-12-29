// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! In-process HTTP access logging and Prometheus metrics (`GET /metrics`).
//!
//! All metric updates are lock-free atomics with low-cardinality labels (`route`, `status_class`, `outcome`).
//! Access logs write one structured JSON line per HTTP request to stderr via a bounded background
//! channel so connection-limit rejections never block the accepting thread.

use crate::limits::short;
use serde_json::json;
use std::fmt::Write as _;
use std::io::Write as _;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Prometheus text exposition content type (version 0.0.4).
pub(crate) const PROMETHEUS_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

/// Bounded log queue size for the background stderr writer.
const LOG_CHANNEL_CAPACITY: usize = 1024;

/// Maximum bytes kept for an unknown route path in access logs.
const MAX_LOG_PATH_BYTES: usize = 200;

/// Standard vLLM-aligned histogram bucket boundaries (seconds).
const E2E_BUCKETS: [f64; 18] = [0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 120.0, 240.0, 480.0];
const TTFT_BUCKETS: [f64; 19] = [0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0];
const TPOT_BUCKETS: [f64; 16] = [0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0];

/// Metrics use the same path patterns as dispatch, including for methods rejected with 405.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Route {
    Known(&'static crate::routes::RouteSpec),
    Unknown,
}

impl Route {
    pub(crate) fn from_path(path: &str) -> Self {
        crate::routes::ROUTES.iter().find(|spec| spec.pattern.match_path(path).is_some()).map_or(Self::Unknown, Self::Known)
    }

    fn index(self) -> usize {
        match self {
            Self::Known(spec) => spec.id as usize,
            Self::Unknown => crate::routes::ROUTES.len(),
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        use crate::routes::PathPattern;
        let Self::Known(spec) = self else { return "unknown" };
        match spec.pattern {
            PathPattern::Exact(path) => path,
            PathPattern::PrefixSegment(_) => "/v1/models/{id}",
        }
    }
}

/// Low-cardinality HTTP status class label for `astral_http_requests_total`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum StatusClass {
    S2xx = 0,
    S4xx = 1,
    S5xx = 2,
    Other = 3,
}

impl StatusClass {
    const ALL: [Self; 4] = [Self::S2xx, Self::S4xx, Self::S5xx, Self::Other];

    pub(crate) fn from_status(status: u16) -> Self {
        match status {
            200..=299 => Self::S2xx,
            400..=499 => Self::S4xx,
            500..=599 => Self::S5xx,
            _ => Self::Other,
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::S2xx => "2xx",
            Self::S4xx => "4xx",
            Self::S5xx => "5xx",
            Self::Other => "other",
        }
    }
}

/// Low-cardinality terminal outcome label for `astral_stream_outcomes_total`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum StreamOutcome {
    Completed = 0,
    ServerError = 1,
    InvalidToolCall = 2,
    ClientDisconnected = 3,
}

impl StreamOutcome {
    const ALL: [Self; 4] = [Self::Completed, Self::ServerError, Self::InvalidToolCall, Self::ClientDisconnected];

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::ServerError => "server_error",
            Self::InvalidToolCall => "invalid_tool_call",
            Self::ClientDisconnected => "client_disconnected",
        }
    }
}

/// Lock-free atomic Prometheus histogram storing non-cumulative bucket counts and nanosecond sum.
struct Histogram<const N: usize> {
    bounds: [f64; N],
    buckets: [AtomicU64; N],
    overflow: AtomicU64,
    sum_ns: AtomicU64,
}

impl<const N: usize> Histogram<N> {
    fn new(bounds: [f64; N]) -> Self {
        Self { bounds, buckets: std::array::from_fn(|_| AtomicU64::new(0)), overflow: AtomicU64::new(0), sum_ns: AtomicU64::new(0) }
    }

    fn observe(&self, d: Duration) {
        let secs = d.as_secs_f64();
        let ns = d.as_nanos().min(u64::MAX as u128) as u64;
        self.sum_ns.fetch_add(ns, Ordering::Relaxed);
        for (i, &bound) in self.bounds.iter().enumerate() {
            if secs <= bound {
                self.buckets[i].fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
        self.overflow.fetch_add(1, Ordering::Relaxed);
    }

    fn render(&self, out: &mut String, name: &str, help: &str) {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} histogram");
        let mut cumulative = 0u64;
        for (i, &bound) in self.bounds.iter().enumerate() {
            cumulative += self.buckets[i].load(Ordering::Relaxed);
            let _ = writeln!(out, "{name}_bucket{{le=\"{bound}\"}} {cumulative}");
        }
        cumulative += self.overflow.load(Ordering::Relaxed);
        let _ = writeln!(out, "{name}_bucket{{le=\"+Inf\"}} {cumulative}");
        let sum_secs = self.sum_ns.load(Ordering::Relaxed) as f64 / 1e9;
        let _ = writeln!(out, "{name}_sum {sum_secs}");
        let _ = writeln!(out, "{name}_count {cumulative}");
    }
}

/// In-process lock-free metrics state shared by the HTTP server and inference handlers.
pub(crate) struct Metrics {
    http_requests: [[AtomicU64; 4]; crate::routes::ROUTES.len() + 1],
    stream_outcomes: [[AtomicU64; 4]; crate::routes::ROUTES.len() + 1],
    pub(crate) open_connections: Arc<AtomicUsize>,
    pub(crate) fast_connections: Arc<AtomicUsize>,
    prompt_tokens_total: AtomicU64,
    generation_tokens_total: AtomicU64,
    e2e_latency: Histogram<18>,
    ttft: Histogram<19>,
    tpot: Histogram<16>,
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}

impl Metrics {
    pub(crate) fn new() -> Self {
        Self {
            http_requests: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0))),
            stream_outcomes: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0))),
            open_connections: Arc::new(AtomicUsize::new(0)),
            fast_connections: Arc::new(AtomicUsize::new(0)),
            prompt_tokens_total: AtomicU64::new(0),
            generation_tokens_total: AtomicU64::new(0),
            e2e_latency: Histogram::new(E2E_BUCKETS),
            ttft: Histogram::new(TTFT_BUCKETS),
            tpot: Histogram::new(TPOT_BUCKETS),
        }
    }

    pub(crate) fn record_http_request(&self, route: Route, status: u16) {
        let class = StatusClass::from_status(status);
        self.http_requests[route.index()][class as usize].fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_stream_outcome(&self, route: Route, outcome: StreamOutcome) {
        self.stream_outcomes[route.index()][outcome as usize].fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn add_prompt_tokens(&self, n: u64) {
        self.prompt_tokens_total.fetch_add(n, Ordering::Relaxed);
    }

    pub(crate) fn add_generation_tokens(&self, n: u64) {
        self.generation_tokens_total.fetch_add(n, Ordering::Relaxed);
    }

    pub(crate) fn observe_e2e(&self, d: Duration) {
        self.e2e_latency.observe(d);
    }

    pub(crate) fn observe_ttft(&self, d: Duration) {
        self.ttft.observe(d);
    }

    pub(crate) fn observe_tpot(&self, d: Duration) {
        self.tpot.observe(d);
    }

    pub(crate) fn open_connections_count(&self) -> usize {
        self.open_connections.load(Ordering::Relaxed) + self.fast_connections.load(Ordering::Relaxed)
    }

    /// Renders all metrics in Prometheus text exposition format (version 0.0.4).
    pub(crate) fn render(&self, running: usize, waiting: usize) -> String {
        let mut out = String::with_capacity(4096);

        let _ = writeln!(out, "# HELP vllm:num_requests_running Number of requests currently running on GPU.");
        let _ = writeln!(out, "# TYPE vllm:num_requests_running gauge");
        let _ = writeln!(out, "vllm:num_requests_running {running}");

        let _ = writeln!(out, "# HELP vllm:num_requests_waiting Number of requests waiting to be processed.");
        let _ = writeln!(out, "# TYPE vllm:num_requests_waiting gauge");
        let _ = writeln!(out, "vllm:num_requests_waiting {waiting}");

        let _ = writeln!(out, "# HELP vllm:prompt_tokens_total Total prompt tokens in requests admitted to the engine queue, including cached tokens and requests later cancelled.");
        let _ = writeln!(out, "# TYPE vllm:prompt_tokens_total counter");
        let _ = writeln!(out, "vllm:prompt_tokens_total {}", self.prompt_tokens_total.load(Ordering::Relaxed));

        let _ = writeln!(out, "# HELP vllm:generation_tokens_total Number of generation tokens processed.");
        let _ = writeln!(out, "# TYPE vllm:generation_tokens_total counter");
        let _ = writeln!(out, "vllm:generation_tokens_total {}", self.generation_tokens_total.load(Ordering::Relaxed));

        self.e2e_latency.render(&mut out, "vllm:e2e_request_latency_seconds", "Histogram of end to end request latency in seconds.");
        self.ttft.render(&mut out, "vllm:time_to_first_token_seconds", "Histogram of time to first token in seconds.");
        self.tpot.render(&mut out, "vllm:time_per_output_token_seconds", "Histogram of time per output token in seconds.");

        let _ = writeln!(out, "# HELP astral_http_requests_total Total HTTP requests handled by route and status class.");
        let _ = writeln!(out, "# TYPE astral_http_requests_total counter");
        for route in crate::routes::ROUTES.iter().map(Route::Known).chain([Route::Unknown]) {
            for class in StatusClass::ALL {
                let count = self.http_requests[route.index()][class as usize].load(Ordering::Relaxed);
                if count > 0 {
                    let _ = writeln!(out, "astral_http_requests_total{{route=\"{}\",status_class=\"{}\"}} {count}", route.as_str(), class.as_str());
                }
            }
        }

        let _ = writeln!(out, "# HELP astral_stream_outcomes_total Total streaming responses terminated by route and outcome.");
        let _ = writeln!(out, "# TYPE astral_stream_outcomes_total counter");
        for route in crate::routes::ROUTES.iter().map(Route::Known).chain([Route::Unknown]) {
            for outcome in StreamOutcome::ALL {
                let count = self.stream_outcomes[route.index()][outcome as usize].load(Ordering::Relaxed);
                if count > 0 {
                    let _ = writeln!(out, "astral_stream_outcomes_total{{route=\"{}\",outcome=\"{}\"}} {count}", route.as_str(), outcome.as_str());
                }
            }
        }

        let _ = writeln!(out, "# HELP astral_http_open_connections Current number of open HTTP connections.");
        let _ = writeln!(out, "# TYPE astral_http_open_connections gauge");
        let _ = writeln!(out, "astral_http_open_connections {}", self.open_connections_count());

        out
    }
}

/// Structured HTTP request log entry (never contains prompt/completion text, body, or auth headers).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct HttpLogEntry {
    pub(crate) timestamp: String,
    pub(crate) method: String,
    pub(crate) path: String,
    pub(crate) status: u16,
    pub(crate) duration_ms: f64,
    pub(crate) error_code: Option<&'static str>,
    pub(crate) request_id: Option<String>,
}

impl HttpLogEntry {
    pub(crate) fn new(method: &str, path: &str, status: u16, duration: Duration, error_code: Option<&'static str>, request_id: Option<String>) -> Self {
        let duration_ms = ((duration.as_secs_f64() * 1e3) * 1e3).round() / 1e3;
        Self { timestamp: utc_timestamp_now(), method: method.to_string(), path: short(path.to_string(), MAX_LOG_PATH_BYTES), status, duration_ms, error_code, request_id }
    }

    pub(crate) fn to_json_line(&self) -> String {
        let mut obj = json!({
            "timestamp": self.timestamp,
            "event": "http_request",
            "method": self.method,
            "path": self.path,
            "status": self.status,
            "duration_ms": self.duration_ms,
        });
        if let Some(code) = self.error_code {
            obj["error_code"] = json!(code);
        }
        if let Some(id) = &self.request_id {
            obj["request_id"] = json!(id);
        }
        obj.to_string()
    }
}

/// Non-blocking structured HTTP access logger.
#[derive(Clone)]
pub(crate) struct HttpLogger {
    hook: Option<Arc<dyn Fn(HttpLogEntry) + Send + Sync>>,
}

impl Default for HttpLogger {
    fn default() -> Self {
        Self { hook: None }
    }
}

impl HttpLogger {
    #[cfg(test)]
    pub(crate) fn with_hook(hook: Arc<dyn Fn(HttpLogEntry) + Send + Sync>) -> Self {
        Self { hook: Some(hook) }
    }

    pub(crate) fn log(&self, entry: HttpLogEntry) {
        if let Some(hook) = &self.hook {
            hook(entry);
            return;
        }
        // Best-effort non-blocking send to the background stderr writer.
        let _ = stderr_sender().try_send(entry.to_json_line());
    }
}

fn stderr_sender() -> &'static mpsc::SyncSender<String> {
    static TX: OnceLock<mpsc::SyncSender<String>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel::<String>(LOG_CHANNEL_CAPACITY);
        let _ = std::thread::Builder::new().name("astral-http-log".into()).spawn(move || {
            let stderr = std::io::stderr();
            for line in rx {
                let mut lock = stderr.lock();
                let _ = writeln!(lock, "{line}");
            }
        });
        tx
    })
}

/// Formats the current wall-clock time as ISO-8601 UTC (`YYYY-MM-DDTHH:MM:SS.mmmZ`).
fn utc_timestamp_now() -> String {
    let dur = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    format_utc_timestamp(dur.as_secs(), dur.subsec_millis())
}

/// Converts Unix epoch seconds and milliseconds to `YYYY-MM-DDTHH:MM:SS.mmmZ`.
fn format_utc_timestamp(secs: u64, millis: u32) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;
    // Howard Hinnant's civil-from-days algorithm.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}.{millis:03}Z")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utc_timestamp_formats_known_epochs() {
        assert_eq!(format_utc_timestamp(0, 0), "1970-01-01T00:00:00.000Z");
        assert_eq!(format_utc_timestamp(1_709_164_800, 42), "2024-02-29T00:00:00.042Z");
    }

    #[test]
    fn metrics_render_prometheus_exposition() {
        let m = Metrics::new();
        m.record_http_request(Route::from_path("/v1/completions"), 200);
        m.record_http_request(Route::from_path("/v1/completions"), 503);
        m.record_http_request(Route::Unknown, 404);
        m.record_http_request(Route::from_path("/v1/models/a%2Fb"), 200);
        assert_eq!(Route::from_path("/v1/models/a/b"), Route::Unknown);
        m.open_connections.store(3, Ordering::Relaxed);
        m.fast_connections.store(1, Ordering::Relaxed);
        m.add_prompt_tokens(12);
        m.add_generation_tokens(5);
        m.observe_ttft(Duration::from_millis(15));
        m.observe_tpot(Duration::from_millis(30));
        m.observe_e2e(Duration::from_millis(400));

        let text = m.render(1, 2);
        assert!(text.contains("vllm:num_requests_running 1\n"), "{text}");
        assert!(text.contains("vllm:num_requests_waiting 2\n"), "{text}");
        assert!(text.contains("vllm:prompt_tokens_total 12\n"), "{text}");
        assert!(text.contains("vllm:generation_tokens_total 5\n"), "{text}");
        assert!(text.contains("vllm:e2e_request_latency_seconds_bucket{le=\"0.5\"} 1\n"), "{text}");
        assert!(text.contains("vllm:e2e_request_latency_seconds_bucket{le=\"+Inf\"} 1\n"), "{text}");
        assert!(text.contains("vllm:e2e_request_latency_seconds_count 1\n"), "{text}");
        assert!(text.contains("vllm:time_to_first_token_seconds_bucket{le=\"0.02\"} 1\n"), "{text}");
        assert!(text.contains("vllm:time_per_output_token_seconds_bucket{le=\"0.05\"} 1\n"), "{text}");
        assert!(text.contains("astral_http_requests_total{route=\"/v1/completions\",status_class=\"2xx\"} 1\n"), "{text}");
        assert!(text.contains("astral_http_requests_total{route=\"/v1/completions\",status_class=\"5xx\"} 1\n"), "{text}");
        assert!(text.contains("astral_http_requests_total{route=\"unknown\",status_class=\"4xx\"} 1\n"), "{text}");
        assert!(text.contains("astral_http_requests_total{route=\"/v1/models/{id}\",status_class=\"2xx\"} 1\n"), "{text}");
        assert!(!text.contains("a%2Fb"));
        assert!(text.contains("astral_http_open_connections 4\n"), "{text}");
        assert!(text.contains("# TYPE astral_stream_outcomes_total counter\n"), "{text}");
        assert!(!text.contains("astral_stream_outcomes_total{"), "{text}");
    }

    #[test]
    fn metrics_render_stream_outcomes_by_route_and_outcome() {
        let m = Metrics::new();
        m.record_stream_outcome(Route::from_path("/v1/chat/completions"), StreamOutcome::Completed);
        m.record_stream_outcome(Route::from_path("/v1/chat/completions"), StreamOutcome::ServerError);
        m.record_stream_outcome(Route::from_path("/v1/chat/completions"), StreamOutcome::InvalidToolCall);
        m.record_stream_outcome(Route::from_path("/v1/completions"), StreamOutcome::ClientDisconnected);
        m.record_stream_outcome(Route::from_path("/v1/responses"), StreamOutcome::Completed);

        let text = m.render(0, 0);
        assert!(text.contains("# HELP astral_stream_outcomes_total "), "{text}");
        assert!(text.contains("# TYPE astral_stream_outcomes_total counter\n"), "{text}");
        assert!(text.contains("astral_stream_outcomes_total{route=\"/v1/chat/completions\",outcome=\"completed\"} 1\n"), "{text}");
        assert!(text.contains("astral_stream_outcomes_total{route=\"/v1/chat/completions\",outcome=\"server_error\"} 1\n"), "{text}");
        assert!(text.contains("astral_stream_outcomes_total{route=\"/v1/chat/completions\",outcome=\"invalid_tool_call\"} 1\n"), "{text}");
        assert!(text.contains("astral_stream_outcomes_total{route=\"/v1/completions\",outcome=\"client_disconnected\"} 1\n"), "{text}");
        assert!(text.contains("astral_stream_outcomes_total{route=\"/v1/responses\",outcome=\"completed\"} 1\n"), "{text}");
        assert!(!text.contains("astral_stream_outcomes_total{route=\"/v1/completions\",outcome=\"completed\"}"), "{text}");
    }
}
