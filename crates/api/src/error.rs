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

/// Parses a request's thinking budget (`thinking_token_budget` or `thinking_budget`), returning `None` if absent or null.
pub(crate) fn parse_think_budget(body: &Value) -> Result<Option<usize>, ApiErr> {
    for k in ["thinking_token_budget", "thinking_budget"] {
        match body.get(k) {
            None | Some(Value::Null) => {}
            Some(v) => {
                let n = v.as_u64().filter(|&n| n >= 1).ok_or_else(|| ApiErr::bad(k, format!("{k} must be a positive integer, got {v}")))?;
                return Ok(Some(n as usize));
            }
        }
    }
    Ok(None)
}

/// The most bytes of tool names and descriptions a request may turn into: a namespace's description counts once for the
/// namespace and once for each member it is written into.
pub(crate) const MAX_TOOL_TEXT: usize = 4 << 20;

/// Byte-size accounting for tool names and descriptions across `/v1/chat/completions` and `/v1/responses`.
#[derive(Default)]
pub(crate) struct ToolTextBudget(usize);

impl ToolTextBudget {
    pub(crate) fn tool_text_bytes(o: &Map<String, Value>) -> usize {
        ["name", "description"].iter().filter_map(|k| o.get(*k).and_then(Value::as_str)).map(str::len).sum()
    }

    pub(crate) fn spend(&mut self, bytes: usize, param: &str) -> Result<(), ApiErr> {
        self.0 = self.0.saturating_add(bytes);
        if self.0 > MAX_TOOL_TEXT {
            return Err(ApiErr::bad(param, format!("the tools' names and descriptions, a namespace's once per member, exceed {MAX_TOOL_TEXT} bytes")));
        }
        Ok(())
    }
}

/// Supported tool entry types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ToolType {
    Function,
    Namespace,
}

/// Validates `tool["type"]`: `"function"` (and `"namespace"` when `allow_namespace` is true) only.
pub(crate) fn validate_tool_type(tool: &Map<String, Value>, param: &str, allow_namespace: bool) -> Result<ToolType, ApiErr> {
    match tool.get("type") {
        Some(Value::String(s)) if s == "function" => Ok(ToolType::Function),
        Some(Value::String(s)) if allow_namespace && s == "namespace" => Ok(ToolType::Namespace),
        Some(Value::String(ty)) => {
            let allowed = if allow_namespace { "function and namespace only" } else { "function only" };
            Err(ApiErr::unsupported(&format!("{param}.type"), format!("tool type {ty:?} is not supported ({allowed}; disable hosted tools such as web search in the client)")))
        }
        None | Some(Value::Null) => Err(ApiErr::bad(&format!("{param}.type"), "a tool needs a type")),
        Some(v) => Err(ApiErr::bad(&format!("{param}.type"), format!("tool type must be a string, got {v}"))),
    }
}

/// Validates a tool's `strict` flag: absent, `null`, or `false` only (`true` returns 400 `unsupported_value`;
/// non-booleans return 400 `invalid_value`).
pub(crate) fn validate_tool_strict(tool: &Map<String, Value>, param: &str) -> Result<(), ApiErr> {
    match tool.get("strict") {
        None | Some(Value::Null | Value::Bool(false)) => Ok(()),
        Some(Value::Bool(true)) => Err(ApiErr::unsupported(&format!("{param}.strict"), "strict tool schemas are not supported")),
        Some(_) => Err(ApiErr::bad(&format!("{param}.strict"), "strict must be a boolean or null")),
    }
}

/// Validates that a tool object has a non-empty string `name`.
pub(crate) fn validate_tool_name<'a>(o: &'a Map<String, Value>, param: &str) -> Result<&'a str, ApiErr> {
    match o.get("name").and_then(Value::as_str) {
        Some(name) if !name.is_empty() => Ok(name),
        Some(_) => Err(ApiErr::bad(param, "tool name must not be empty")),
        None => Err(ApiErr::bad(param, "a tool needs a name")),
    }
}

/// Canonical chat function tool definition (`{"type": "function", "function": {...}}`), without `strict` or arbitrary fields.
pub(crate) fn canonical_function_tool(name: &str, description: Option<&str>, parameters: Option<&Value>) -> Value {
    let mut f = Map::new();
    f.insert("name".into(), json!(name));
    if let Some(d) = description.filter(|d| !d.is_empty()) {
        f.insert("description".into(), json!(d));
    }
    if let Some(p) = parameters.filter(|v| !v.is_null()) {
        f.insert("parameters".into(), p.clone());
    }
    json!({ "type": "function", "function": f })
}

/// Validates and normalizes `tools` for direct chat-template calls (accepting canonical wrapped
/// function tools as well as bare function definitions without `type`/`function`, while rejecting
/// non-array `tools`, unsupported `type` values, `strict: true`, non-boolean `strict`, and missing names).
pub(crate) fn normalize_template_tools(tools: Option<&Value>) -> Result<Vec<Value>, ApiErr> {
    let Some(list) = tools.filter(|v| !v.is_null()) else { return Ok(Vec::new()) };
    let list = list.as_array().ok_or_else(|| ApiErr::bad("tools", "tools must be a list"))?;
    let mut out = Vec::with_capacity(list.len());
    for (i, t) in list.iter().enumerate() {
        let param = format!("tools[{i}]");
        let o = t.as_object().ok_or_else(|| ApiErr::bad(&param, "a tool must be an object"))?;
        let (f, f_param) = if o.contains_key("type") {
            validate_tool_type(o, &param, false)?;
            let fp = format!("{param}.function");
            let f = o.get("function").and_then(Value::as_object).ok_or_else(|| ApiErr::bad(&fp, "a function tool needs a function object"))?;
            (f, fp)
        } else if !o.contains_key("function") {
            (o, param)
        } else {
            return Err(ApiErr::bad(&format!("{param}.type"), "a tool needs a type"));
        };
        validate_tool_strict(f, &f_param)?;
        let name = validate_tool_name(f, &format!("{f_param}.name"))?;
        let desc = f.get("description").and_then(Value::as_str);
        out.push(canonical_function_tool(name, desc, f.get("parameters")));
    }
    Ok(out)
}

/// Validates and normalizes `tools` for `/v1/chat/completions` into canonical function-tool definitions.
pub(crate) fn validate_and_normalize_chat_tools(tools: Option<&Value>) -> Result<Vec<Value>, ApiErr> {
    let Some(list) = tools.filter(|v| !v.is_null()) else { return Ok(Vec::new()) };
    let list = list.as_array().ok_or_else(|| ApiErr::bad("tools", "tools must be a list"))?;
    let mut budget = ToolTextBudget::default();
    let mut out = Vec::with_capacity(list.len());
    for (i, t) in list.iter().enumerate() {
        let param = format!("tools[{i}]");
        let o = t.as_object().ok_or_else(|| ApiErr::bad(&param, "a tool must be an object"))?;
        validate_tool_type(o, &param, false)?;
        let f_param = format!("{param}.function");
        let f = o.get("function").and_then(Value::as_object).ok_or_else(|| ApiErr::bad(&f_param, "a function tool needs a function object"))?;
        validate_tool_strict(f, &f_param)?;
        budget.spend(ToolTextBudget::tool_text_bytes(f), &param)?;
        let name = validate_tool_name(f, &format!("{f_param}.name"))?;
        let desc = f.get("description").and_then(Value::as_str);
        out.push(canonical_function_tool(name, desc, f.get("parameters")));
    }
    Ok(out)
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
        validate_and_normalize_chat_tools(o.get("tools"))?;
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
        for key in ["thinking_token_budget", "thinking_budget"] {
            for bad in [json!(0), json!(-1), json!(2.5), json!("8"), json!(true)] {
                let err = parse_think_budget(&json!({ key: bad })).unwrap_err();
                assert_eq!((err.status, err.code, err.param.as_deref()), (400, "invalid_value", Some(key)), "{key}={bad}");
            }
        }
    }

    #[test]
    fn validate_and_normalize_chat_tools_enforces_contract_and_strips_strict() {
        assert_eq!(validate_and_normalize_chat_tools(None), Ok(Vec::new()));
        assert_eq!(validate_and_normalize_chat_tools(Some(&Value::Null)), Ok(Vec::new()));
        assert_eq!(validate_and_normalize_chat_tools(Some(&json!([]))), Ok(Vec::new()));

        let base = json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Fetch weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        }]);
        let expected = validate_and_normalize_chat_tools(Some(&base)).unwrap();
        assert_eq!(expected, base.as_array().unwrap().clone());
        for strict in [json!(false), Value::Null] {
            let mut with_strict = base.clone();
            with_strict[0]["function"]["strict"] = strict;
            let got = validate_and_normalize_chat_tools(Some(&with_strict)).unwrap();
            assert_eq!(got, expected);
            assert!(got[0]["function"].get("strict").is_none());
        }

        let plain = json!({"type": "function", "function": {"name": "plain"}});
        for (tools, code, param) in [
            (json!("not_a_list"), "invalid_value", "tools"),
            (json!({"type": "function"}), "invalid_value", "tools"),
            (json!([42]), "invalid_value", "tools[0]"),
            (json!([{"function": {"name": "f"}}]), "invalid_value", "tools[0].type"),
            (json!([{"type": null, "function": {"name": "f"}}]), "invalid_value", "tools[0].type"),
            (json!([{"type": 123, "function": {"name": "f"}}]), "invalid_value", "tools[0].type"),
            (json!([{"type": "web_search"}]), "unsupported_value", "tools[0].type"),
            (json!([{"type": "namespace", "name": "ns", "tools": []}]), "unsupported_value", "tools[0].type"),
            (json!([{"type": "function"}]), "invalid_value", "tools[0].function"),
            (json!([{"type": "function", "function": "bad"}]), "invalid_value", "tools[0].function"),
            (json!([{"type": "function", "function": {}}]), "invalid_value", "tools[0].function.name"),
            (json!([{"type": "function", "function": {"name": ""}}]), "invalid_value", "tools[0].function.name"),
            (json!([{"type": "function", "function": {"name": 7}}]), "invalid_value", "tools[0].function.name"),
            (json!([plain, {"type": "function", "function": {"name": "f", "strict": true}}]), "unsupported_value", "tools[1].function.strict"),
            (json!([{"type": "function", "function": {"name": "f", "strict": "false"}}]), "invalid_value", "tools[0].function.strict"),
            (json!([{"type": "function", "function": {"name": "f", "strict": 1}}]), "invalid_value", "tools[0].function.strict"),
        ] {
            let err = validate_and_normalize_chat_tools(Some(&tools)).unwrap_err();
            assert_eq!((err.status, err.code, err.param.as_deref()), (400, code, Some(param)), "{tools}");
            // validate_openai_params enforces the same rules when chat_req = true, and skips tools when chat_req = false.
            let body = json!({"tools": tools});
            let o = body.as_object().unwrap();
            assert_eq!(validate_openai_params(o, true).unwrap_err(), err);
            assert_eq!(validate_openai_params(o, false), Ok(()));
        }

        // Byte-size budget matches MAX_TOOL_TEXT.
        let huge = "d".repeat(MAX_TOOL_TEXT + 1);
        let err = validate_and_normalize_chat_tools(Some(&json!([{"type": "function", "function": {"name": "f", "description": huge}}]))).unwrap_err();
        assert_eq!((err.status, err.code, err.param.as_deref()), (400, "invalid_value", Some("tools[0]")));
    }
}
