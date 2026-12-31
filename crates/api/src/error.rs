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
        self.respond_opt_body(stream, cors, false)
    }

    pub(crate) fn respond_opt_body(&self, stream: &mut TcpStream, cors: Option<&str>, head_only: bool) -> io::Result<()> {
        http::respond_json_with_headers(stream, self.status, &self.body(), cors, self.retry_after, head_only)
    }

    pub(crate) fn respond_pending(&self, pending: &http::PendingResponse, stream: &mut TcpStream) -> io::Result<()> {
        pending.respond_json_with_retry(stream, self.status, &self.body(), self.retry_after)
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

/// Validates a function tool's `strict`: absent, `null` or `false` only (`true` returns 400 `unsupported_value`; non-booleans
/// return 400 `invalid_value`).
pub(crate) fn validate_tool_strict(tool: &Map<String, Value>, param: &str) -> Result<(), ApiErr> {
    match tool.get("strict") {
        None | Some(Value::Null | Value::Bool(false)) => Ok(()),
        Some(Value::Bool(true)) => Err(ApiErr::unsupported(&format!("{param}.strict"), "strict tool schemas are not supported")),
        Some(_) => Err(ApiErr::bad(&format!("{param}.strict"), "strict must be a boolean or null")),
    }
}

/// Validates the `tools` of a chat request: function tools with a name and without `strict: true`. A bare definition (no `type`,
/// or its fields beside it) passes, as the templates take it, and nothing is rewritten: an accepted tool's prompt stays as it is.
pub(crate) fn validate_chat_tools(o: &Map<String, Value>) -> Result<(), ApiErr> {
    let Some(tools) = o.get("tools").filter(|v| !v.is_null()) else { return Ok(()) };
    for (i, tool) in tools.as_array().ok_or_else(|| ApiErr::bad("tools", "tools must be a list"))?.iter().enumerate() {
        let param = format!("tools[{i}]");
        let tool = tool.as_object().ok_or_else(|| ApiErr::bad(&param, "a tool must be an object"))?;
        match tool.get("type") {
            None | Some(Value::Null) => {}
            Some(Value::String(ty)) if ty == "function" => {}
            Some(ty) => return Err(ApiErr::unsupported(&format!("{param}.type"), format!("tool type {ty} is not supported (function only)"))),
        }
        let (f, at) = match tool.get("function") {
            Some(f) => (f.as_object().ok_or_else(|| ApiErr::bad(&format!("{param}.function"), "function must be an object"))?, format!("{param}.function")),
            None => (tool, param),
        };
        validate_tool_strict(f, &at)?;
        if f.get("name").and_then(Value::as_str).is_none_or(str::is_empty) {
            return Err(ApiErr::bad(&format!("{at}.name"), "a tool needs a name"));
        }
    }
    Ok(())
}

/// Validates `parallel_tool_calls`: absent, `null`, or `true` only (`false` returns 400 `unsupported_value`;
/// non-booleans return 400 `invalid_value`).
pub(crate) fn validate_parallel_tool_calls(o: &Map<String, Value>) -> Result<(), ApiErr> {
    if !opt_bool(o, "parallel_tool_calls", "parallel_tool_calls", true)? {
        return Err(ApiErr::unsupported("parallel_tool_calls", "parallel_tool_calls false is not supported"));
    }
    Ok(())
}

/// `(temperature, top_p, seed)` of a request, None for greedy decoding (no temperature, or 0).
pub(crate) fn parse_sampling(body: &Value, default_seed: impl Fn() -> u64) -> Result<Option<(f32, f32, u64)>, ApiErr> {
    let num = |k: &str| match body.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_f64().map(Some).ok_or_else(|| ApiErr::bad(k, format!("{k} must be a number"))),
    };
    let (t, top_p) = (num("temperature")?.unwrap_or(0.0), num("top_p")?.unwrap_or(1.0));
    let seed = match body.get("seed") {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.as_u64().or_else(|| v.as_i64().map(|s| s as u64)).ok_or_else(|| ApiErr::bad("seed", "seed must be an integer"))?),
    };
    if !(0.0..=2.0).contains(&t) {
        return Err(ApiErr::bad("temperature", format!("temperature must be between 0 and 2, got {t}")));
    }
    if !(0.0..=1.0).contains(&top_p) {
        return Err(ApiErr::bad("top_p", format!("top_p must be between 0 and 1, got {top_p}")));
    }
    // Too small to sample from in f32: greedy, the limit of both.
    if t < 1e-3 || top_p < 1e-6 {
        return Ok(None);
    }
    Ok(Some((t as f32, (top_p as f32).min(1.0), seed.unwrap_or_else(default_seed))))
}

/// Q4-21 (audit F4): a request's `top_k` (absent, null, 0 or -1: off), applied before top_p when sampling; an integral
/// number (20 or 20.0), refused otherwise.
pub(crate) fn parse_top_k(body: &Value) -> Result<u32, ApiErr> {
    let v = match body.get("top_k") {
        None | Some(Value::Null) => return Ok(0),
        Some(v) => v,
    };
    match v.as_f64() {
        Some(k) if k == -1.0 || k == 0.0 => Ok(0),
        Some(k) if k >= 1.0 && k.fract() == 0.0 => Ok(if k >= f64::from(u32::MAX) { u32::MAX } else { k as u32 }),
        _ => Err(ApiErr::bad("top_k", format!("top_k must be a positive integer or -1, got {v}"))),
    }
}

/// Parses a request's thinking budget (`thinking_token_budget` or `thinking_budget`) along with its parameter name,
/// returning `None` if absent or null.
pub(crate) fn parse_think_budget_param(body: &Value) -> Result<Option<(&'static str, usize)>, ApiErr> {
    for k in ["thinking_token_budget", "thinking_budget"] {
        match body.get(k) {
            None | Some(Value::Null) => {}
            Some(v) => {
                let n = v.as_u64().filter(|&n| n >= 1).ok_or_else(|| ApiErr::bad(k, format!("{k} must be a positive integer, got {v}")))?;
                return Ok(Some((k, n as usize)));
            }
        }
    }
    Ok(None)
}

/// Parses a request's thinking budget (`thinking_token_budget` or `thinking_budget`), returning `None` if absent or null.
pub(crate) fn parse_think_budget(body: &Value) -> Result<Option<usize>, ApiErr> {
    parse_think_budget_param(body).map(|o| o.map(|(_, n)| n))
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
    validate_parallel_tool_calls(o)?;
    if chat_req {
        validate_tool_choice(o)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_parallel_tool_calls_enforces_bool_and_true() {
        for v in [json!({}), json!({"parallel_tool_calls": null}), json!({"parallel_tool_calls": true})] {
            assert_eq!(validate_parallel_tool_calls(v.as_object().unwrap()), Ok(()), "{v}");
        }
        let err = validate_parallel_tool_calls(json!({"parallel_tool_calls": false}).as_object().unwrap()).unwrap_err();
        assert_eq!((err.status, err.code, err.param.as_deref()), (400, "unsupported_value", Some("parallel_tool_calls")));
        for bad in [json!("false"), json!(0), json!(1), json!({})] {
            let err = validate_parallel_tool_calls(json!({"parallel_tool_calls": bad}).as_object().unwrap()).unwrap_err();
            assert_eq!((err.status, err.code, err.param.as_deref()), (400, "invalid_value", Some("parallel_tool_calls")));
        }
    }

    #[test]
    fn validate_chat_tools_names_the_field() {
        let f = json!({"name": "f", "parameters": {"type": "object"}});
        for ok in [json!(null), json!([]), json!([{"type": "function", "function": f}, {"function": f}, f]), json!([{"type": "function", "function": {"name": "f", "strict": false}}])] {
            assert_eq!(validate_chat_tools(json!({"tools": ok}).as_object().unwrap()), Ok(()), "{ok}");
        }
        for (tools, code, param) in [
            (json!("f"), "invalid_value", "tools"),
            (json!([f, 42]), "invalid_value", "tools[1]"),
            (json!([{"type": "web_search"}]), "unsupported_value", "tools[0].type"),
            (json!([{"type": "function", "function": "f"}]), "invalid_value", "tools[0].function"),
            (json!([{"type": "function", "function": {}}]), "invalid_value", "tools[0].function.name"),
            (json!([{"type": "function"}]), "invalid_value", "tools[0].name"),
            (json!([f, {"type": "function", "function": {"name": "f", "strict": true}}]), "unsupported_value", "tools[1].function.strict"),
            (json!([{"type": "function", "function": {"name": "f", "strict": "false"}}]), "invalid_value", "tools[0].function.strict"),
        ] {
            let err = validate_chat_tools(json!({"tools": tools}).as_object().unwrap()).unwrap_err();
            assert_eq!((err.status, err.code, err.param.as_deref()), (400, code, Some(param)), "{tools}");
        }
    }

    #[test]
    fn parse_sampling_reports_exact_param() {
        assert_eq!(parse_sampling(&json!({}), || 7), Ok(None));
        assert_eq!(parse_sampling(&json!({"temperature": 0.7, "top_p": 0.9, "seed": 42}), || 7), Ok(Some((0.7, 0.9, 42))));
        for (body, param) in [
            (json!({"temperature": -0.1}), "temperature"),
            (json!({"temperature": 2.1}), "temperature"),
            (json!({"temperature": "1"}), "temperature"),
            (json!({"top_p": -0.1}), "top_p"),
            (json!({"top_p": 1.1}), "top_p"),
            (json!({"top_p": "0.5"}), "top_p"),
            (json!({"seed": 1.5}), "seed"),
            (json!({"seed": "42"}), "seed"),
        ] {
            let err = parse_sampling(&body, || 7).unwrap_err();
            assert_eq!((err.status, err.code, err.param.as_deref()), (400, "invalid_value", Some(param)), "{body}");
        }
    }

    #[test]
    fn parse_top_k_reports_exact_param() {
        assert_eq!(parse_top_k(&json!({})), Ok(0));
        assert_eq!(parse_top_k(&json!({"top_k": null})), Ok(0));
        assert_eq!(parse_top_k(&json!({"top_k": 0})), Ok(0));
        assert_eq!(parse_top_k(&json!({"top_k": -1})), Ok(0));
        assert_eq!(parse_top_k(&json!({"top_k": 20})), Ok(20));
        assert_eq!(parse_top_k(&json!({"top_k": 20.0})), Ok(20));
        for body in [json!({"top_k": 2.5}), json!({"top_k": -3}), json!({"top_k": "20"})] {
            let err = parse_top_k(&body).unwrap_err();
            assert_eq!((err.status, err.code, err.param.as_deref()), (400, "invalid_value", Some("top_k")), "{body}");
        }
    }

    #[test]
    fn parse_think_budget_validates_both_keys() {
        assert_eq!(parse_think_budget(&json!({})), Ok(None));
        assert_eq!(parse_think_budget(&json!({"thinking_token_budget": null, "thinking_budget": null})), Ok(None));
        assert_eq!(parse_think_budget(&json!({"thinking_token_budget": 12})), Ok(Some(12)));
        assert_eq!(parse_think_budget(&json!({"thinking_budget": 9})), Ok(Some(9)));
        assert_eq!(parse_think_budget(&json!({"thinking_token_budget": 3, "thinking_budget": 9})), Ok(Some(3)));
        assert_eq!(parse_think_budget(&json!({"thinking_token_budget": null, "thinking_budget": 9})), Ok(Some(9)));
        assert_eq!(parse_think_budget_param(&json!({"thinking_token_budget": 12})), Ok(Some(("thinking_token_budget", 12))));
        assert_eq!(parse_think_budget_param(&json!({"thinking_budget": 9})), Ok(Some(("thinking_budget", 9))));
        assert_eq!(parse_think_budget_param(&json!({"thinking_token_budget": null, "thinking_budget": 9})), Ok(Some(("thinking_budget", 9))));
        for key in ["thinking_token_budget", "thinking_budget"] {
            for bad in [json!(0), json!(-1), json!(2.5), json!("8"), json!(true)] {
                let err = parse_think_budget(&json!({ key: bad })).unwrap_err();
                assert_eq!((err.status, err.code, err.param.as_deref()), (400, "invalid_value", Some(key)), "{key}={bad}");
            }
        }
    }
}
