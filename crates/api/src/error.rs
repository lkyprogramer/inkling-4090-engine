// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Shared OpenAI-compatible error responses and request parameter validation across
//! `/v1/chat/completions`, `/v1/completions`, and `/v1/responses`.

use crate::http;
use crate::limits::short;
use serde_json::{json, Map, Value};
use std::io;
use std::net::TcpStream;

/// Fields that only hint (caching, metadata, routing) and do not change the answer.
pub(crate) const HINTS: &[&str] = &[
    "prompt_cache_key",
    "prompt_cache_options",
    "prompt_cache_retention",
    "client_metadata",
    "metadata",
    "user",
    "safety_identifier",
    "service_tier",
    "stream_options",
    "access_programs",
    "request_country",
];

/// An error answered before the stream starts (or for non-streaming responses): the HTTP status and OpenAI's error object.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ApiErr {
    pub(crate) status: u16,
    pub(crate) code: &'static str,
    pub(crate) param: Option<String>,
    pub(crate) message: String,
    pub(crate) retry_after: Option<u32>,
}

impl ApiErr {
    pub(crate) fn new(status: u16, code: &'static str, param: Option<&str>, message: impl Into<String>) -> Self {
        // Messages repeat values of the request: cut, so that an error is never as large as what it is about.
        Self { status, code, param: param.map(|p| short(p.to_string(), 200)), message: short(message.into(), 1000), retry_after: None }
    }

    pub(crate) fn with_retry_after(mut self, secs: u32) -> Self {
        self.retry_after = Some(secs);
        self
    }

    /// A request this server does not take (400 `invalid_request_error`).
    pub(crate) fn bad(param: &str, message: impl Into<String>) -> Self {
        Self::new(400, "invalid_value", Some(param), message)
    }

    /// A field or value that this server does not implement (400 `unsupported_value`).
    pub(crate) fn unsupported(param: &str, message: impl Into<String>) -> Self {
        Self::new(400, "unsupported_value", Some(param), message)
    }

    pub(crate) fn respond(&self, stream: &mut TcpStream, cors: Option<&str>) -> io::Result<()> {
        http::respond_json_with_headers(stream, self.status, &self.body(), cors, self.retry_after)
    }

    pub(crate) fn respond_pending(&self, pending: &http::PendingResponse, stream: &mut TcpStream) -> io::Result<()> {
        pending.respond_json(stream, self.status, &self.body())
    }

    pub(crate) fn body(&self) -> Value {
        let kind = if self.status >= 500 { "server_error" } else { "invalid_request_error" };
        json!({ "error": { "message": self.message, "type": kind, "param": self.param, "code": self.code } })
    }
}

/// Validates that `model` is present, a string, and matches the served model id.
pub(crate) fn validate_model(o: &Map<String, Value>, model: &str) -> Result<(), ApiErr> {
    match o.get("model") {
        Some(Value::String(m)) if m == model => Ok(()),
        Some(Value::String(m)) => Err(ApiErr::new(404, "model_not_found", Some("model"), format!("model {m:?} is not served here (this server serves {model:?})"))),
        None | Some(Value::Null) => Err(ApiErr::bad("model", "missing model")),
        Some(v) => Err(ApiErr::bad("model", format!("model must be a string, got {v}"))),
    }
}

/// Strictly parses an optional boolean parameter (`None` or `null` yields `default`; non-booleans return 400 `invalid_value`).
pub(crate) fn opt_bool(o: &Map<String, Value>, key: &str, param: &str, default: bool) -> Result<bool, ApiErr> {
    match o.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(v) => Err(ApiErr::bad(param, format!("{param} must be a boolean, got {v}"))),
    }
}

/// Validates `tool_choice`: absent, `null`, or `"auto"` only.
pub(crate) fn validate_tool_choice(o: &Map<String, Value>) -> Result<(), ApiErr> {
    match o.get("tool_choice") {
        None | Some(Value::Null) => Ok(()),
        Some(Value::String(s)) if s == "auto" => Ok(()),
        Some(v) => Err(ApiErr::unsupported("tool_choice", format!("tool_choice {v} is not supported (auto only)"))),
    }
}

/// Rejects unsupported non-default OpenAI parameters on `/v1/chat/completions` and `/v1/completions`
/// while accepting explicit no-op defaults and benign hint fields (such as `user` and `metadata`).
pub(crate) fn validate_openai_params(o: &Map<String, Value>, chat_req: bool) -> Result<(), ApiErr> {
    if let Some(rf) = o.get("response_format").filter(|v| !v.is_null())
        && rf.get("type").and_then(Value::as_str) != Some("text")
    {
        return Err(ApiErr::unsupported("response_format", "only plain text response_format is supported (no json_schema or json_object)"));
    }
    if o.get("n").is_some_and(|v| !v.is_null() && v.as_u64() != Some(1)) {
        return Err(ApiErr::unsupported("n", "only n = 1 is supported"));
    }
    if o.get("frequency_penalty").is_some_and(|v| !v.is_null() && v.as_f64() != Some(0.0)) {
        return Err(ApiErr::unsupported("frequency_penalty", "frequency_penalty is not supported (must be 0 or omitted)"));
    }
    if o.get("presence_penalty").is_some_and(|v| !v.is_null() && v.as_f64() != Some(0.0)) {
        return Err(ApiErr::unsupported("presence_penalty", "presence_penalty is not supported (must be 0 or omitted)"));
    }
    if let Some(lb) = o.get("logit_bias").filter(|v| !v.is_null())
        && !lb.as_object().is_some_and(Map::is_empty)
    {
        return Err(ApiErr::unsupported("logit_bias", "logit_bias is not supported"));
    }
    if let Some(lp) = o.get("logprobs").filter(|v| !v.is_null()) {
        let noop = lp == &Value::Bool(false) || (!chat_req && lp.as_u64() == Some(0));
        if !noop {
            return Err(ApiErr::unsupported("logprobs", "logprobs are not supported"));
        }
    }
    if o.get("top_logprobs").is_some_and(|v| !v.is_null() && v.as_u64() != Some(0)) {
        return Err(ApiErr::unsupported("top_logprobs", "logprobs are not supported"));
    }
    if !opt_bool(o, "parallel_tool_calls", "parallel_tool_calls", true)? {
        return Err(ApiErr::unsupported("parallel_tool_calls", "parallel_tool_calls false is not supported"));
    }
    if chat_req {
        validate_tool_choice(o)?;
    }
    Ok(())
}
