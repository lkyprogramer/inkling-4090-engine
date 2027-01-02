// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! What a request asks for: its body, caller, prompt, stop strings, budgets.

use super::*;

pub(super) fn model_object(app: &App) -> Value {
    json!({ "id": app.model, "object": "model", "created": now(), "owned_by": "astral", "max_model_len": app.engine.capacity })
}

/// A parsed request body and the bytes reserved for it, given back with it.
pub(super) struct Body {
    pub(super) json: Value,
    pub(super) _room: Option<limits::Taken>,
}

/// The JSON of a request body, whose bytes are freed.
pub(super) fn parse(raw: Vec<u8>) -> serde_json::Result<Value> {
    serde_json::from_slice(&raw)
}

/// A turn among the requests of this one's client; None when it has too many.
/// Keys strictly on the connection peer IP by default; uses `Authorization` only with `ASTRAL_TRUST_AUTH_CLIENT_KEY=1`.
pub(super) fn client_turn(app: &App, stream: &TcpStream, req: &http::Request) -> Option<limits::Counted<u64>> {
    let key = if app.limits.trust_auth_client_key { client_of(stream, req) } else { peer_client_key(stream) };
    app.limits.client_requests.take(key)
}

/// The client by its connection address.
pub(super) fn peer_client_key(stream: &TcpStream) -> u64 {
    http::client_key(stream.peer_addr().ok().map(|a| a.ip()))
}

/// The client: by its `Authorization` header, else by its address.
pub(super) fn client_of(stream: &TcpStream, req: &http::Request) -> u64 {
    req.client.unwrap_or_else(|| peer_client_key(stream))
}

pub(super) fn too_many(stream: &mut TcpStream, cors: Option<&str>) -> std::io::Result<RequestOutcome> {
    let err = ApiErr::new(429, "rate_limit_exceeded", None, "too many requests of this client at once");
    err.respond(stream, cors)?;
    Ok(RequestOutcome::from_api_err(&err, None))
}

/// Runs `f`, which renders and tokenises a prompt, in one of the turns to do so ([`Limits::tokenizers`]); `param` names the field
/// its errors are about. Every endpoint tokenises here.
pub(super) fn tokenized<T>(app: &App, param: &str, f: impl FnOnce() -> std::result::Result<T, String>) -> std::result::Result<T, ApiErr> {
    let Some(_turn) = app.limits.tokenizers.take(limits::TURN_TIME) else {
        return Err(ApiErr::new(503, "server_is_overloaded", None, "server busy: too many prompts are being tokenized").with_retry_after(OVERLOAD_RETRY_AFTER_SECS));
    };
    f().map_err(|e| {
        if e != limits::TOO_LONG {
            return ApiErr::bad(param, e);
        }
        let (max, cap) = (app.proto.cap().max(chat_cache::counting()), app.engine.capacity);
        ApiErr::new(400, "context_length_exceeded", Some(param), format!("prompt of more than {max} tokens exceeds the context window of {cap} tokens"))
    })
}

/// What a request's headers and connection say of who sent it.
pub(super) struct Caller {
    /// Q4-25: its scheduling class, and the `x-openai-subagent` value it came with (for the request log).
    pub(super) class: engine::Class,
    pub(super) subagent: Option<String>,
    /// ASTRAL_CACHE_PER_CLIENT=1: the client, whose cached states no other one gets.
    pub(super) client: Option<u64>,
}

impl Caller {
    pub(super) fn of(stream: &TcpStream, req: &http::Request) -> Self {
        let apart = astral_core::settings::var_os("ASTRAL_CACHE_PER_CLIENT").is_some_and(|v| v == "1");
        Caller { class: engine::Class::from_headers(req.priority.as_deref(), req.subagent.as_deref()), subagent: req.subagent.clone(), client: apart.then(|| client_of(stream, req)) }
    }

    /// Whose cached states the request `o` may start from ([`Job::salt`]): those of requests with the same `cache_salt`, or of all
    /// without one.
    pub(super) fn salt(&self, o: &serde_json::Map<String, Value>) -> std::result::Result<u64, ApiErr> {
        let salt = match o.get("cache_salt") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if !s.is_empty() => Some(s),
            Some(_) => return Err(ApiErr::bad("cache_salt", "cache_salt must be a string that is not empty")),
        };
        Ok(if salt.is_none() && self.client.is_none() { 0 } else { http::client_key((salt, self.client)) | 1 })
    }
}

/// `enable_thinking` (top level, else `chat_template_kwargs`), the boolean switch other servers
/// accept: `false` means reasoning effort "none" when the request gives no effort (absent or null);
/// an explicit effort always wins, `true` keeps the default. It must be a boolean or null even when
/// `reasoning_effort` is also present.
pub(super) fn thinking_alias(body: &Value, effort: Option<&Value>) -> std::result::Result<Option<Value>, String> {
    let flag = body.get("enable_thinking").filter(|v| !v.is_null()).or_else(|| body.get("chat_template_kwargs").and_then(|k| k.get("enable_thinking")));
    let enabled = match flag {
        None | Some(Value::Null) => None,
        Some(Value::Bool(b)) => Some(*b),
        Some(v) => return Err(format!("enable_thinking must be a boolean, got {v}")),
    };
    if !matches!(effort, None | Some(Value::Null)) {
        return Ok(effort.cloned());
    }
    match enabled {
        None | Some(true) => Ok(effort.cloned()),
        Some(false) => Ok(Some(Value::String("none".into()))),
    }
}

/// v3.0.464: `ASTRAL_Q4_DEFAULT_SAMPLING=1` (default off): Qwen4 chat requests without sampling fields use the release's.
pub(super) fn default_sampling() -> bool {
    astral_core::settings::var_os("ASTRAL_Q4_DEFAULT_SAMPLING").is_some_and(|v| v == "1")
}

/// v3.0.465: `ASTRAL_Q4_THINKING_BUDGET=<n>` (default off): the thinking budget of a request that sends none.
pub(super) fn default_think_budget() -> Option<usize> {
    astral_core::settings::var("ASTRAL_Q4_THINKING_BUDGET").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n >= 1)
}

/// v3.0.465: a Qwen4 request's thinking budget: `asked` (parsed from `thinking_token_budget` or `thinking_budget`), else the
/// server's default; none when the prompt does not leave the reasoning open (it ends with `<think>`: an effort other than off).
pub(super) fn think_budget(q: &Qwen4Chat, asked: Option<usize>, prompt: &[u32]) -> std::result::Result<Option<engine::ThinkBudget>, String> {
    match asked.or_else(default_think_budget) {
        Some(budget) if prompt.last() == Some(&q.c.think_open) => Ok(Some(engine::ThinkBudget { budget, close: q.c.think_close, tool_open: q.c.tool_open, end: q.budget_end()? })),
        _ => Ok(None),
    }
}

/// Q4-21 (audit F6): a prompt given as token ids, each within u32 (a larger one is refused, not truncated).
pub(super) fn token_ids(a: &[Value]) -> std::result::Result<Vec<u32>, String> {
    a.iter().map(|x| x.as_u64().and_then(|v| u32::try_from(v).ok()).ok_or_else(|| format!("token id {x} is out of range"))).collect()
}

/// Prepared prompt tokens, Qwen4 system-turn anchors, and validated Qwen4 chat options (when applicable).
pub(super) struct PreparedPrompt {
    pub(super) ids: Vec<u32>,
    pub(super) anchors: Vec<usize>,
    pub(super) qwen4: Option<qwen4chat::Options>,
}

/// The prompt token ids of a request.
pub(super) fn prompt_ids(app: &App, body: &Value, chat_req: bool) -> std::result::Result<Vec<u32>, ApiErr> {
    prompt_ids_anchored(app, body, chat_req, 0).map(|p| p.ids)
}

/// Q4-26: [`prompt_ids`] and where a Qwen4 chat prompt's leading system turns end ([`qwen4chat::Qwen4Chat::render_anchored_salted`];
/// none otherwise), together with validated Qwen4 chat options when rendered for Qwen4.
pub(super) fn prompt_ids_anchored(app: &App, body: &Value, chat_req: bool, salt: u64) -> std::result::Result<PreparedPrompt, ApiErr> {
    let o = body.as_object().ok_or_else(|| ApiErr::bad("body", "the request body must be a JSON object"))?;
    if chat_req {
        let msgs = o.get("messages").ok_or_else(|| ApiErr::bad("messages", "missing messages"))?;
        error::validate_tool_choice(o)?;
        error::validate_chat_tools(o)?;
        return match &app.proto {
            Proto::Qwen4(q) => {
                let opt = qwen4chat::Options::from_body(body)?;
                let (ids, anchors) = tokenized(app, "messages", || q.render_anchored_salted(msgs, o.get("tools"), opt, salt))?;
                Ok(PreparedPrompt { ids, anchors, qwen4: Some(opt) })
            }
            Proto::Inkling(ic) => {
                let effort = o.get("reasoning_effort").filter(|v| !v.is_null()).or_else(|| o.get("chat_template_kwargs").and_then(|k| k.get("reasoning_effort")));
                let effort = thinking_alias(body, effort).map_err(|e| ApiErr::bad("enable_thinking", e))?;
                chat::parse_effort(effort.as_ref()).map_err(|e| ApiErr::bad("reasoning_effort", e))?;
                let ids = tokenized(app, "messages", || ic.render_salted(msgs, o.get("tools"), effort.as_ref(), salt))?;
                Ok(PreparedPrompt { ids, anchors: Vec::new(), qwen4: None })
            }
        };
    }
    if o.get("messages").is_some_and(|v| !v.is_null()) {
        return Err(ApiErr::bad("messages", "messages is only supported on /v1/chat/completions"));
    }
    let text = match o.get("prompt") {
        Some(Value::String(s)) => s,
        Some(Value::Array(a)) if a.iter().all(|x| x.is_u64()) => return token_ids(a).map(|ids| PreparedPrompt { ids, anchors: Vec::new(), qwen4: None }).map_err(|e| ApiErr::bad("prompt", e)),
        Some(Value::Array(a)) if a.len() == 1 => match &a[0] {
            Value::String(s) => s,
            Value::Array(ids) if ids.iter().all(|x| x.is_u64()) => return token_ids(ids).map(|ids| PreparedPrompt { ids, anchors: Vec::new(), qwen4: None }).map_err(|e| ApiErr::bad("prompt", e)),
            _ => return Err(ApiErr::bad("prompt", "prompt must be a string or a list of token ids")),
        },
        Some(Value::Array(_)) => return Err(ApiErr::unsupported("prompt", "batched prompts are not supported; send one prompt per request")),
        _ => return Err(ApiErr::bad("prompt", "missing prompt")),
    };
    let ids = tokenized(app, "prompt", || {
        app.proto.cap().check(0, text.len(), chat_cache::counting())?;
        Ok(app.tok.encode(text.as_str(), false).map_err(|e| format!("tokenize: {e}"))?.get_ids().to_vec())
    })?;
    Ok(PreparedPrompt { ids, anchors: Vec::new(), qwen4: None })
}

pub(super) fn tokenize(app: &App, stream: &mut TcpStream, body: Body, cors: Option<&str>) -> std::io::Result<RequestOutcome> {
    let ids = chat_cache::without_cache(|| prompt_ids(app, &body.json, body.json.get("messages").is_some()));
    drop(body);
    match ids {
        Ok(ids) => {
            use std::fmt::Write;
            // Written as text at once: a JSON value for every id would take eight times the ids' memory.
            let mut out = String::with_capacity(ids.len() * 7 + 64);
            out.push_str("{\"tokens\":[");
            for (i, id) in ids.iter().enumerate() {
                let _ = write!(out, "{}{id}", if i == 0 { "" } else { "," });
            }
            let _ = write!(out, "],\"count\":{},\"max_model_len\":{}}}", ids.len(), app.engine.capacity);
            http::respond_with_cors(stream, 200, "application/json", out.as_bytes(), cors)?;
            Ok(RequestOutcome::ok(200, None))
        }
        Err(e) => {
            e.respond(stream, cors)?;
            Ok(RequestOutcome::from_api_err(&e, None))
        }
    }
}

/// Every stop string is looked for after every token, so there are few and they are short (OpenAI takes 4).
pub(super) const MAX_STOPS: usize = 16;
pub(super) const MAX_STOP_BYTES: usize = 256;

pub(super) fn stop_strings(body: &Value) -> std::result::Result<Vec<String>, String> {
    let one = |v: &Value| v.as_str().map(str::to_string).ok_or(format!("stop must be a string or a list of strings, got {v}"));
    let all = match body.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(a)) => a.iter().map(one).collect::<std::result::Result<_, _>>()?,
        Some(v) => vec![one(v)?],
    };
    let all: Vec<String> = all.into_iter().filter(|s| !s.is_empty()).collect();
    if all.len() > MAX_STOPS || all.iter().any(|s| s.len() > MAX_STOP_BYTES) {
        return Err(format!("stop takes at most {MAX_STOPS} strings of at most {MAX_STOP_BYTES} bytes"));
    }
    Ok(all)
}

/// Bytes at the end of `text` that may be the start of a stop string (the longest suffix that is a
/// proper prefix of one): not sent until the next text decides.
pub(super) fn held(text: &str, stops: &[String]) -> usize {
    stops.iter().flat_map(|s| s.char_indices().take_while(|&(i, _)| i <= text.len()).map(move |(i, _)| &s[..i])).filter(|p| text.ends_with(p)).map(str::len).max().unwrap_or(0)
}

/// How far `text` may be shown: up to the first stop string (true: found), else up to what is held back.
pub(super) fn shown(text: &str, stops: &[String]) -> (usize, bool) {
    match stops.iter().filter_map(|s| text.find(s.as_str())).min() {
        Some(cut) => (cut, true),
        None => (text.len() - held(text, stops), false),
    }
}

/// Parses `stream_options` for `/v1/chat/completions` and `/v1/completions`, returning whether usage should be streamed.
/// Non-null `stream_options` requires `stream: true`, and only `include_usage` is accepted inside the object.
pub(super) fn parse_stream_options(o: &serde_json::Map<String, Value>, streaming: bool) -> std::result::Result<bool, ApiErr> {
    let Some(v) = o.get("stream_options").filter(|v| !v.is_null()) else {
        return Ok(false);
    };
    if !streaming {
        return Err(ApiErr::bad("stream_options", "stream_options is only allowed when stream is true"));
    }
    let Some(so) = v.as_object() else {
        return Err(ApiErr::bad("stream_options", format!("stream_options must be an object, got {v}")));
    };
    for k in so.keys() {
        if k != "include_usage" {
            return Err(ApiErr::bad(&format!("stream_options.{k}"), format!("unknown stream_options field: {k}")));
        }
    }
    error::opt_bool(so, "include_usage", "stream_options.include_usage", false)
}

/// The output budget a request runs with: the one asked for (cut to `room` when `clamp`; an error past it otherwise, worded as a
/// context overflow so that clients compact and retry), else the room (chat) or 16 (completions).
pub(super) fn fit_budget(asked: Option<(&str, usize)>, room: usize, chat_req: bool, clamp: bool, prompt: usize) -> std::result::Result<usize, String> {
    match asked {
        Some((param, m)) if m > room && !clamp => Err(format!("{param} {m} exceeds the context window: {room} tokens left after a {prompt}-token prompt")),
        Some((_, m)) => Ok(m.min(room)),
        None => Ok(if chat_req { room } else { 16.min(room) }),
    }
}

/// The output budget asked for along with its parameter name: `max_completion_tokens`, else `max_tokens`; null means absent.
/// Both keys are validated whenever non-null; `max_completion_tokens` takes precedence when both are valid.
pub(super) fn budget_param(body: &Value) -> std::result::Result<Option<(&'static str, usize)>, ApiErr> {
    let mut chosen = None;
    for k in ["max_completion_tokens", "max_tokens"] {
        match body.get(k) {
            None | Some(Value::Null) => {}
            Some(v) => {
                let m = v.as_u64().filter(|&m| m >= 1).and_then(|m| usize::try_from(m).ok()).ok_or_else(|| ApiErr::bad(k, format!("{k} must be a positive integer, got {v}")))?;
                chosen.get_or_insert((k, m));
            }
        }
    }
    Ok(chosen)
}

/// The output budget asked for: `max_completion_tokens`, else `max_tokens`; null means absent.
#[cfg(test)]
pub(super) fn budget(body: &Value) -> std::result::Result<Option<usize>, String> {
    budget_param(body).map(|o| o.map(|(_, m)| m)).map_err(|e| e.message)
}
