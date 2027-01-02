// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! `astral-api`: OpenAI-compatible HTTP server for Inkling 2 Mini and (Q4-15) Qwen4.
//!
//! Endpoints: `GET /health` (the engine runs; 503 once it stopped), `GET /ready` (a request would be queued now),
//! `GET /metrics` (Prometheus exposition format), `GET /v1/models` and `GET /v1/models/{id}`, `POST /v1/completions`,
//! `POST /v1/chat/completions` (streaming with `"stream": true`, as Server-Sent Events) and
//! `POST /tokenize`; with ASTRAL_RESPONSES=1 (Qwen4) also `POST /v1/responses` and `GET /v1/codex/models` ([`responses`]). One engine thread owns the GPU and runs requests one at a time from a
//! bounded queue; with a draft (`--draft`), every request uses DSpark speculative decoding.
//!
//! Decoding is greedy unless the request sets `temperature` above 0; then `top_k` (Qwen4; default off), `top_p` (default 1)
//! and `seed` (default: one per request) apply. A fixed seed gives the same tokens with and without a
//! draft.

#![forbid(unsafe_code)]

pub mod chat;
mod chat_cache;
pub mod draft_vocab;
pub mod engine;
mod error;
mod generate;
mod hosts;
pub mod http;
mod limits;
mod listen;
mod obs;
mod params;
pub mod qwen4chat;
pub mod qwen4engine;
mod responses;
mod routes;
mod shutdown;

use astral_core::{AstralError, Result};
use chat::{InklingChat, OutputParser, Part};
use engine::{Engine, EngineConfig, Event, Job, Readiness, SubmitError};
use error::ApiErr;
use generate::*;
use hosts::Hosts;
use limits::{Cap, Limits};
use listen::*;
use params::*;
use qwen4chat::{Qwen4Chat, Qwen4Parser};
use serde_json::{json, Value};
use shutdown::*;
pub use shutdown::{resolve_shutdown_timeout, Shutdown, DEFAULT_SHUTDOWN_TIMEOUT};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerConfig {
    pub engine: EngineConfig,
    /// Directory with `tokenizer.json` (the native checkpoint).
    pub tokenizer_dir: PathBuf,
    pub host: String,
    pub port: u16,
    pub model_name: String,
    /// Explicit origins allowed to read responses cross-origin (empty disables CORS).
    pub cors_allowed_origins: Vec<String>,
    /// Names this server is addressed by beside addresses, `localhost` and `host` (`*`: any).
    pub allowed_hosts: Vec<String>,
}

/// Q4-15: a model's chat protocol.
enum Proto {
    Inkling(Box<InklingChat>),
    Qwen4(Box<Qwen4Chat>),
}

impl Proto {
    fn stop_ids(&self) -> Vec<u32> {
        match self {
            Self::Inkling(ic) => ic.stop_ids(),
            Self::Qwen4(q) => q.stop_ids(),
        }
    }

    fn cap(&self) -> Cap {
        match self {
            Self::Inkling(ic) => ic.cap,
            Self::Qwen4(q) => q.cap,
        }
    }
}

/// The answer parser of a chat request.
enum Parser {
    Inkling(OutputParser),
    Qwen4(Qwen4Parser),
}

impl Parser {
    fn push(&mut self, t: u32, tk: &tokenizers::Tokenizer) -> Option<(Part, String)> {
        match self {
            Self::Inkling(p) => p.push(t, tk),
            Self::Qwen4(p) => p.push(t, tk),
        }
    }

    fn finish(&mut self, tk: &tokenizers::Tokenizer) -> Option<(Part, String)> {
        match self {
            Self::Inkling(p) => p.finish(tk),
            Self::Qwen4(p) => p.finish(tk),
        }
    }

    fn content(&self) -> &str {
        match self {
            Self::Inkling(p) => &p.content,
            Self::Qwen4(p) => &p.content,
        }
    }

    fn content_mut(&mut self) -> &mut String {
        match self {
            Self::Inkling(p) => &mut p.content,
            Self::Qwen4(p) => &mut p.content,
        }
    }

    fn reasoning(&self) -> &str {
        match self {
            Self::Inkling(p) => &p.reasoning,
            Self::Qwen4(p) => &p.reasoning,
        }
    }

    /// Whether `t`, the next token to push, is a token of the reasoning (the marker that ends it is not).
    fn in_reasoning(&self, t: u32) -> bool {
        match self {
            Self::Inkling(p) => p.in_reasoning(t),
            Self::Qwen4(p) => p.in_reasoning() && !p.closes_reasoning(t),
        }
    }

    fn tool_calls(&self, prefix: &str) -> std::result::Result<Vec<Value>, String> {
        match self {
            Self::Inkling(p) => p.tool_calls(prefix),
            Self::Qwen4(p) => p.tool_calls(prefix),
        }
    }
}

struct App {
    engine: Arc<Engine>,
    tok: tokenizers::Tokenizer,
    proto: Proto,
    model: String,
    next_id: AtomicU64,
    /// Start time of the server: part of the tool-call ids, so histories that cross a restart do not collide.
    boot: u64,
    /// `/v1/responses` (ASTRAL_RESPONSES=1, Qwen4).
    responses: Option<responses::Responses>,
    /// Exact origins allowed for CORS responses; empty means no CORS headers are emitted.
    cors_allowed_origins: Vec<String>,
    hosts: Hosts,
    /// SSE keepalive interval for streaming endpoints.
    keepalive: Duration,
    limits: Limits,
    metrics: Arc<obs::Metrics>,
    logger: obs::HttpLogger,
}

/// Retry-After delay (seconds) advertised on transient 503 overload responses.
pub(crate) const OVERLOAD_RETRY_AFTER_SECS: u32 = 1;

/// Outcome of a handled HTTP request for access logging and metrics.
pub(crate) struct RequestOutcome {
    pub(crate) status: u16,
    pub(crate) error_code: Option<&'static str>,
    pub(crate) generation_id: Option<String>,
    pub(crate) stream_outcome: Option<obs::StreamOutcome>,
}

impl RequestOutcome {
    pub(crate) fn ok(status: u16, generation_id: Option<String>) -> Self {
        Self { status, error_code: None, generation_id, stream_outcome: None }
    }

    pub(crate) fn error(status: u16, code: &'static str, generation_id: Option<String>) -> Self {
        Self { status, error_code: Some(code), generation_id, stream_outcome: None }
    }

    pub(crate) fn from_api_err(err: &ApiErr, generation_id: Option<String>) -> Self {
        Self { status: err.status, error_code: Some(err.code), generation_id, stream_outcome: None }
    }

    /// How an SSE reply ended: its status was sent long before.
    pub(crate) fn stream(outcome: obs::StreamOutcome, generation_id: Option<String>) -> Self {
        let error_code = (outcome != obs::StreamOutcome::Completed).then_some(outcome.as_str());
        Self { status: 200, error_code, generation_id, stream_outcome: Some(outcome) }
    }

    /// The client went away before the end of its reply.
    pub(crate) fn disconnected(streaming: bool, generation_id: Option<String>) -> Self {
        let outcome = obs::StreamOutcome::ClientDisconnected;
        Self { status: 200, error_code: Some(outcome.as_str()), generation_id, stream_outcome: streaming.then_some(outcome) }
    }
}

pub(crate) fn submit_error_to_api_err(err: SubmitError) -> ApiErr {
    match err {
        SubmitError::QueueFull => ApiErr::new(503, "server_is_overloaded", None, err.message()).with_retry_after(OVERLOAD_RETRY_AFTER_SECS),
        SubmitError::Draining | SubmitError::Stopped => ApiErr::new(503, "engine_unavailable", None, err.message()),
    }
}

impl App {
    fn cors_origin<'a>(&self, req: &'a http::Request) -> Option<&'a str> {
        let origin = req.origin.as_deref()?;
        self.cors_allowed_origins.iter().any(|allowed| allowed == origin).then_some(origin)
    }
}

/// Normalizes configured CORS origins and merges any comma-separated entries from `ASTRAL_CORS_ALLOWED_ORIGINS`.
fn parse_cors_origins(configured: &[String], env_val: Option<&str>) -> Vec<String> {
    let mut origins = Vec::new();
    let mut push = |raw: &str| {
        for part in raw.split(',') {
            let trimmed = part.trim();
            if !trimmed.is_empty() && !trimmed.contains(['\r', '\n']) && !origins.iter().any(|o| o == trimmed) {
                origins.push(trimmed.to_string());
            }
        }
    };
    for entry in configured {
        push(entry);
    }
    if let Some(v) = env_val {
        push(v);
    }
    origins
}

fn cors_allowed_origins_from_env(configured: &[String]) -> Vec<String> {
    let env_val = astral_core::settings::var("ASTRAL_CORS_ALLOWED_ORIGINS").ok();
    parse_cors_origins(configured, env_val.as_deref())
}

fn is_json_content_type(content_type: Option<&str>) -> bool {
    content_type.and_then(|v| v.split(';').next()).is_some_and(|media_type| media_type.trim().eq_ignore_ascii_case("application/json"))
}

fn is_supported_content_encoding(content_encoding: Option<&str>) -> bool {
    content_encoding.is_none_or(|v| v.split(',').map(str::trim).filter(|s| !s.is_empty()).all(|coding| coding.eq_ignore_ascii_case("identity")))
}

/// Wall-clock nanoseconds at start (truncated to 64 bits).
fn boot_id() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)
}

/// Serves until the supplied shutdown handle is triggered, then drains pending requests.
pub fn serve_with_shutdown(cfg: ServerConfig, shutdown: Arc<Shutdown>, shutdown_timeout: Duration) -> Result<()> {
    serve_with_shutdown_with(cfg, shutdown, shutdown_timeout, Engine::start)
}

fn serve_with_shutdown_with(cfg: ServerConfig, shutdown: Arc<Shutdown>, shutdown_timeout: Duration, start_engine: impl FnOnce(EngineConfig) -> Result<Arc<Engine>>) -> Result<()> {
    let shutdown_timeout = resolve_shutdown_timeout(Some(shutdown_timeout))?;
    let mut ic = InklingChat::from_file(&cfg.tokenizer_dir.join("tokenizer.json")).map_err(AstralError::Invalid)?;
    let limits = Limits::from_env().map_err(AstralError::Invalid)?;
    let (listener, bound) = bind_listener(&cfg.host, cfg.port)?;
    if shutdown.is_requested() {
        return Ok(());
    }
    let engine = start_engine(cfg.engine.clone())?;
    ic.cap = Cap::new(&ic.tok, engine.capacity as usize);
    let what = if engine.draft { format!("draft k = {}", engine.k) } else { "no draft".into() };
    let cors_allowed_origins = cors_allowed_origins_from_env(&cfg.cors_allowed_origins);
    let app = App {
        engine,
        tok: ic.tok.clone(),
        proto: Proto::Inkling(Box::new(ic)),
        model: cfg.model_name.clone(),
        next_id: AtomicU64::new(1),
        boot: boot_id(),
        responses: None,
        cors_allowed_origins,
        hosts: Hosts::new(&cfg.host, &cfg.allowed_hosts),
        keepalive: http::SSE_KEEPALIVE,
        limits,
        metrics: Arc::new(obs::Metrics::new()),
        logger: obs::HttpLogger::default(),
    };
    listen(app, listener, bound, cfg.engine.queue, &what, shutdown, shutdown_timeout)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4ServerConfig {
    pub engine: qwen4engine::Qwen4Config,
    /// The release's `tokenizer-compat/tokenizer.json`.
    pub tokenizer: PathBuf,
    pub host: String,
    pub port: u16,
    pub model_name: String,
    /// Explicit origins allowed to read responses cross-origin (empty disables CORS).
    pub cors_allowed_origins: Vec<String>,
    /// Names this server is addressed by beside addresses, `localhost` and `host` (`*`: any).
    pub allowed_hosts: Vec<String>,
}

fn validate_thinking_budget_with(mut get_os: impl FnMut(&str) -> Option<std::ffi::OsString>) -> Result<Option<usize>> {
    let Some(raw) = get_os("ASTRAL_Q4_THINKING_BUDGET") else {
        return Ok(None);
    };
    let Ok(v) = raw.into_string() else {
        return Ok(None);
    };
    match v.parse::<usize>().ok().filter(|&n| n >= 1) {
        Some(n) => Ok(Some(n)),
        None => Err(AstralError::Invalid(format!("ASTRAL_Q4_THINKING_BUDGET={v}: a positive integer"))),
    }
}

/// Serves until the supplied shutdown handle is triggered, then drains pending requests.
pub fn serve_qwen4_with_shutdown(cfg: Qwen4ServerConfig, shutdown: Arc<Shutdown>, shutdown_timeout: Duration) -> Result<()> {
    serve_qwen4_with_shutdown_with(cfg, shutdown, shutdown_timeout, astral_core::settings::var_os, qwen4engine::start)
}

fn serve_qwen4_with_shutdown_with(
    cfg: Qwen4ServerConfig,
    shutdown: Arc<Shutdown>,
    shutdown_timeout: Duration,
    mut get_os: impl FnMut(&str) -> Option<std::ffi::OsString>,
    start_engine: impl FnOnce(qwen4engine::Qwen4Config) -> Result<Arc<Engine>>,
) -> Result<()> {
    let shutdown_timeout = resolve_shutdown_timeout(Some(shutdown_timeout))?;
    let mut q = Qwen4Chat::from_file(&cfg.tokenizer).map_err(AstralError::Invalid)?;
    let limits = Limits::from_env().map_err(AstralError::Invalid)?;
    let responses = responses::Responses::from_env_with(&cfg.model_name, &mut get_os).map_err(AstralError::Invalid)?;
    let think_budget = validate_thinking_budget_with(&mut get_os)?;
    let (listener, bound) = bind_listener(&cfg.host, cfg.port)?;
    if shutdown.is_requested() {
        return Ok(());
    }
    let engine = start_engine(cfg.engine.clone())?;
    q.cap = Cap::new(&q.tok, engine.capacity as usize);
    let what = if engine.draft { format!("DFlash2 draft, block {}", engine.k + 1) } else { "no draft".into() };
    if let Some(r) = &responses {
        eprintln!("astral: POST /v1/responses on{}", if r.catalog.is_some() { ", Codex model catalog at GET /v1/codex/models" } else { "" });
    }
    if default_sampling() {
        eprintln!("astral: chat requests without sampling fields use the release's (temperature 1.0, top_p 0.95, top_k 20)");
    }
    if let Some(n) = think_budget {
        eprintln!("astral: thinking budget {n} tokens for requests without one (then the reasoning is closed for them)");
    }
    let cors_allowed_origins = cors_allowed_origins_from_env(&cfg.cors_allowed_origins);
    let app = App {
        engine,
        tok: q.tok.clone(),
        proto: Proto::Qwen4(Box::new(q)),
        model: cfg.model_name.clone(),
        next_id: AtomicU64::new(1),
        boot: boot_id(),
        responses,
        cors_allowed_origins,
        hosts: Hosts::new(&cfg.host, &cfg.allowed_hosts),
        keepalive: http::SSE_KEEPALIVE,
        limits,
        metrics: Arc::new(obs::Metrics::new()),
        logger: obs::HttpLogger::default(),
    };
    listen(app, listener, bound, cfg.engine.queue, &what, shutdown, shutdown_timeout)
}

/// The message for an answer whose tool call cannot be used. The words "server error" make clients such as pi send the request again.
pub(crate) fn malformed_call(why: &str) -> String {
    format!("server error: the model wrote a tool call that cannot be used ({why}); send the request again")
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

#[cfg(test)]
mod tests;
