// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! `POST /v1/responses` for Qwen4 (`ASTRAL_RESPONSES=1`, default off): the stateless part of OpenAI's Responses API that
//! the Codex client speaks, on the same template, parser, queue and engine as `/v1/chat/completions`.
//!
//! A request is turned into the chat messages and tools a chat request would send, so both render the same prompt (and so
//! reuse the same kept prefix). Nothing is stored: `store` must be false or absent, and `previous_response_id`, item
//! references, background runs and conversations are refused. The reasoning goes back to the client as a `reasoning` item
//! with its text (`reasoning_text`); the client sends it back and it is rendered as the turn's reasoning again, so the next
//! request extends the prompt the engine has kept. Tools are `function`s, and `namespace`s of functions, whose members the
//! model sees as `<namespace>__<name>` (a name that would clash with another is refused); the answer's calls go back as
//! `function_call` items with the client's namespace and name. A tool call is sent only once the whole batch has been
//! read (`response.output_item.done` is where clients run it). A call whose markup does not parse against the tools, or
//! that the answer left unclosed, goes out with its raw text as `arguments` (not JSON), so the client reports the error
//! to the model instead of running it; a batch with a call that has no `<function=NAME>`, or that names an unknown tool,
//! fails the response (`invalid_tool_call`) without running anything.
//!
//! Without sampling fields a request samples with the release's settings (temperature 1, top_p 0.95, top_k 20); Codex
//! sends none, and greedy decoding loops on long agent tasks. Without `max_output_tokens` the output (reasoning
//! included) is capped at ASTRAL_RESPONSES_MAX_OUTPUT (default 32,768); an answer cut there ends `response.incomplete`
//! (`max_output_tokens`) with no tool call. ASTRAL_CODEX_CATALOG names a Codex model catalog (`{"models": [...]}`) served
//! at `GET /v1/codex/models`.

use crate::chat::Part;
use crate::engine::{Event, Job};
use crate::error::{opt_bool, parse_sampling, parse_think_budget, parse_top_k, validate_model, validate_parallel_tool_calls, validate_tool_choice, validate_tool_strict, ApiErr, HINTS};
use crate::http;
use crate::obs::StreamOutcome;
use crate::qwen4chat::{Options, Qwen4Parser};
use crate::{tokenized, App, Body, CancelOnDrop, Proto, CLIENT_CHECK};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::io;
use std::net::TcpStream;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{mpsc, Arc};
use std::time::Instant;

/// The output cap of a request without `max_output_tokens` (the one pi asks for).
const DEFAULT_MAX_OUTPUT: usize = 32768;
/// The release's recommended sampling: temperature, top_p, top_k.
const RELEASE_SAMPLING: (f64, f64, u64) = (1.0, 0.95, 20);

/// A request's sampling fields (`temperature`, `top_p`, `top_k`, and `seed` as sent), each absent or null one filled with the
/// release's recommended value; also how many were filled.
pub(crate) fn release_sampling<'a>(get: impl Fn(&str) -> Option<&'a Value>) -> (Value, usize) {
    let mut s = Map::new();
    let mut filled = 0;
    for (k, d) in [("temperature", json!(RELEASE_SAMPLING.0)), ("top_p", json!(RELEASE_SAMPLING.1)), ("top_k", json!(RELEASE_SAMPLING.2))] {
        let v = get(k).filter(|v| !v.is_null()).cloned().unwrap_or_else(|| {
            filled += 1;
            d
        });
        s.insert(k.into(), v);
    }
    if let Some(seed) = get("seed") {
        s.insert("seed".into(), seed.clone());
    }
    (Value::Object(s), filled)
}

/// The longest tool or namespace name, in bytes: a namespace's name is part of every member's.
const MAX_TOOL_NAME: usize = 128;
/// The most bytes of tool names and descriptions a request may turn into: a namespace's description counts once for the
/// namespace and once for each member it is written into.
const MAX_TOOL_TEXT: usize = 4 << 20;

/// The namespace whose members keep their bare names (Codex's default).
const DEFAULT_NAMESPACE: &str = "functions";

/// The server's Responses settings, from the environment at start.
pub(crate) struct Responses {
    pub(crate) max_output: usize,
    /// The Codex model catalog (compact JSON), served at `GET /v1/codex/models`.
    pub(crate) catalog: Option<Vec<u8>>,
}

impl Responses {
    /// None unless ASTRAL_RESPONSES=1.
    pub(crate) fn from_env(model: &str) -> Result<Option<Self>, String> {
        if !astral_core::settings::var_os("ASTRAL_RESPONSES").is_some_and(|v| v == "1") {
            return Ok(None);
        }
        let max_output = match astral_core::settings::var("ASTRAL_RESPONSES_MAX_OUTPUT") {
            Ok(v) => v.parse::<usize>().ok().filter(|&m| m >= 1).ok_or_else(|| format!("ASTRAL_RESPONSES_MAX_OUTPUT must be a positive integer, got {v:?}"))?,
            Err(_) => DEFAULT_MAX_OUTPUT,
        };
        let catalog = astral_core::settings::var_os("ASTRAL_CODEX_CATALOG").map(|p| load_catalog(Path::new(&p), model)).transpose()?;
        Ok(Some(Self { max_output, catalog }))
    }

    #[cfg(test)]
    pub(crate) fn for_test(catalog: Option<Vec<u8>>) -> Self {
        Self { max_output: DEFAULT_MAX_OUTPUT, catalog }
    }
}

/// A catalog file, checked: a non-empty `models` list with an entry for the served model.
fn load_catalog(path: &Path, model: &str) -> Result<Vec<u8>, String> {
    let raw = std::fs::read(path).map_err(|e| format!("ASTRAL_CODEX_CATALOG {}: {e}", path.display()))?;
    let v: Value = serde_json::from_slice(&raw).map_err(|e| format!("ASTRAL_CODEX_CATALOG {}: {e}", path.display()))?;
    let models = v.get("models").and_then(Value::as_array).filter(|m| !m.is_empty()).ok_or_else(|| format!("ASTRAL_CODEX_CATALOG {}: needs a non-empty \"models\" list", path.display()))?;
    if !models.iter().any(|m| m.get("slug").and_then(Value::as_str) == Some(model)) {
        return Err(format!("ASTRAL_CODEX_CATALOG {}: no model has the slug {model:?} this server serves", path.display()));
    }
    serde_json::to_vec(&v).map_err(|e| e.to_string())
}

/// The model-facing names of a request's tools: `(namespace, name)` of each.
#[derive(Default, Debug)]
struct Names {
    by_model: HashMap<String, (Option<String>, String)>,
}

impl Names {
    /// The namespace a call keeps (None for the default one).
    fn namespace(ns: Option<&str>) -> Option<&str> {
        ns.filter(|n| !n.is_empty() && *n != DEFAULT_NAMESPACE)
    }

    /// The name the model sees for `name` in `ns`.
    fn model_name(ns: Option<&str>, name: &str) -> String {
        match Self::namespace(ns) {
            Some(ns) => format!("{ns}__{name}"),
            None => name.to_string(),
        }
    }

    fn add(&mut self, ns: Option<&str>, name: &str, param: &str) -> Result<String, ApiErr> {
        if name.len() > MAX_TOOL_NAME || ns.is_some_and(|n| n.len() > MAX_TOOL_NAME) {
            return Err(ApiErr::bad(param, format!("tool and namespace names may have at most {MAX_TOOL_NAME} bytes")));
        }
        if name.is_empty() || name.contains(['>', '<']) || name.chars().any(char::is_whitespace) {
            return Err(ApiErr::bad(param, format!("tool name {name:?}: names must be non-empty, without whitespace, < or >")));
        }
        if let Some(ns) = Self::namespace(ns)
            && (ns.contains(['>', '<']) || ns.chars().any(char::is_whitespace))
        {
            return Err(ApiErr::bad(param, format!("namespace {ns:?}: names must be without whitespace, < or >")));
        }
        let m = Self::model_name(ns, name);
        if self.by_model.contains_key(&m) {
            return Err(ApiErr::bad(param, format!("tool {m:?} is given twice (namespace members are named <namespace>__<name>)")));
        }
        self.by_model.insert(m.clone(), (Self::namespace(ns).map(str::to_string), name.to_string()));
        Ok(m)
    }
}

/// A Responses request as the chat request it renders like.
struct Request {
    messages: Value,
    tools: Value,
    names: Names,
    opt: Options,
    effort: String,
    sampling: Option<(f32, f32, u64)>,
    top_k: u32,
    max_output: Option<usize>,
    think_budget: Option<usize>,
    stream: bool,
    /// Echoed in the response object.
    instructions: Value,
}

/// Fields read below.
const READ: &[&str] = &[
    "model",
    "input",
    "instructions",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "reasoning",
    "include",
    "store",
    "stream",
    "temperature",
    "top_p",
    "top_k",
    "seed",
    "cache_salt",
    "max_output_tokens",
    "thinking_token_budget",
    "thinking_budget",
    "previous_response_id",
    "background",
    "conversation",
    "text",
    "truncation",
    "max_tool_calls",
    "top_logprobs",
];

/// The fields of `o` no one reads, for the log: the first few by name (cut), the rest counted.
fn unknown_fields(o: &Map<String, Value>) -> Option<String> {
    let mut unknown = o.keys().filter(|k| !READ.contains(&k.as_str()) && !HINTS.contains(&k.as_str()));
    let named: Vec<String> = unknown.by_ref().take(5).map(|k| format!("{:?}", k.chars().take(64).collect::<String>())).collect();
    let more = match unknown.count() {
        0 => String::new(),
        n => format!(" and {n} more"),
    };
    (!named.is_empty()).then(|| format!("{}{more}", named.join(", ")))
}

fn absent(v: Option<&Value>) -> bool {
    matches!(v, None | Some(Value::Null))
}

impl Request {
    fn parse(body: &Value, model: &str, default_seed: impl Fn() -> u64) -> Result<Self, ApiErr> {
        let o = body.as_object().ok_or_else(|| ApiErr::bad("body", "the request body must be a JSON object"))?;
        validate_model(o, model)?;
        if let Some(fields) = unknown_fields(o) {
            eprintln!("astral: /v1/responses ignores unknown fields: {fields}");
        }
        if o.get("store").is_some_and(|v| v != &Value::Bool(false) && !v.is_null()) {
            return Err(ApiErr::unsupported("store", "this server keeps no responses: send store false (or leave it out) and the whole conversation in input"));
        }
        for (k, why) in [
            ("previous_response_id", "this server keeps no responses: send the whole conversation in input"),
            ("conversation", "this server keeps no conversations: send the whole conversation in input"),
            ("max_tool_calls", "max_tool_calls is not supported"),
        ] {
            if !absent(o.get(k)) {
                return Err(ApiErr::unsupported(k, why));
            }
        }
        if o.get("background").is_some_and(|v| v != &Value::Bool(false) && !v.is_null()) {
            return Err(ApiErr::unsupported("background", "background responses are not supported"));
        }
        if o.get("top_logprobs").is_some_and(|v| !v.is_null() && v.as_u64() != Some(0)) {
            return Err(ApiErr::unsupported("top_logprobs", "logprobs are not supported"));
        }
        if let Some(t) = o.get("truncation").filter(|v| !v.is_null())
            && t.as_str() != Some("disabled")
        {
            return Err(ApiErr::unsupported("truncation", "only truncation \"disabled\" is supported"));
        }
        if let Some(t) = o.get("text").filter(|v| !v.is_null()) {
            let t = t.as_object().ok_or_else(|| ApiErr::bad("text", "text must be an object"))?;
            if let Some(f) = t.get("format").filter(|v| !v.is_null())
                && f.get("type").and_then(Value::as_str) != Some("text")
            {
                return Err(ApiErr::unsupported("text.format", "only plain text output is supported (no json_schema or json_object)"));
            }
            if !absent(t.get("verbosity")) {
                return Err(ApiErr::unsupported("text.verbosity", "verbosity is not supported"));
            }
        }
        validate_tool_choice(o)?;
        if let Some(inc) = o.get("include").filter(|v| !v.is_null()) {
            let inc = inc.as_array().ok_or_else(|| ApiErr::bad("include", "include must be a list"))?;
            // The reasoning comes back as text in every response, so a client asking for it in encrypted form gets it so.
            if let Some(x) = inc.iter().find(|x| x.as_str() != Some("reasoning.encrypted_content")) {
                return Err(ApiErr::unsupported("include", format!("include {x} is not supported")));
            }
        }
        let stream = opt_bool(o, "stream", "stream", false)?;
        validate_parallel_tool_calls(o)?;
        let effort = match o.get("reasoning").filter(|v| !v.is_null()) {
            None => None,
            Some(r) => {
                let r = r.as_object().ok_or_else(|| ApiErr::bad("reasoning", "reasoning must be an object"))?;
                match r.get("summary") {
                    None | Some(Value::Null) => {}
                    Some(Value::String(s)) if s == "auto" => {}
                    Some(Value::String(s)) => {
                        return Err(ApiErr::unsupported("reasoning.summary", format!("reasoning.summary {s:?} is not supported (auto or null only)")));
                    }
                    Some(v) => return Err(ApiErr::bad("reasoning.summary", format!("reasoning.summary must be a string, got {v}"))),
                }
                match r.get("effort") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(e)) => Some(e.clone()),
                    Some(v) => return Err(ApiErr::bad("reasoning.effort", format!("reasoning.effort must be a string, got {v}"))),
                }
            }
        };
        let opt = Options::from_body(&json!({ "reasoning_effort": effort })).map_err(|e| ApiErr::unsupported("reasoning.effort", e.message))?;
        // Sampling: the request's fields, else the release's.
        let (s, _) = release_sampling(|k| o.get(k));
        let sampling = parse_sampling(&s, default_seed)?;
        let top_k = parse_top_k(&s)?;
        let think_budget = parse_think_budget(body)?;
        let max_output = match o.get("max_output_tokens") {
            None | Some(Value::Null) => None,
            Some(v) => Some(v.as_u64().filter(|&m| m >= 1).ok_or_else(|| ApiErr::bad("max_output_tokens", format!("max_output_tokens must be a positive integer, got {v}")))? as usize),
        };
        let instructions = match o.get("instructions") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.as_str()),
            Some(v) => return Err(ApiErr::bad("instructions", format!("instructions must be a string, got {v}"))),
        };
        let (tools, names) = convert_tools(o.get("tools"))?;
        let messages = convert_input(o.get("input"), instructions)?;
        Ok(Self {
            messages: Value::Array(messages),
            tools: Value::Array(tools),
            names,
            opt,
            effort: opt.effort.name().to_string(),
            sampling,
            top_k,
            max_output,
            think_budget,
            stream,
            instructions: instructions.map_or(Value::Null, |s| json!(s)),
        })
    }
}

/// A chat tool definition of a Responses function tool, named `name` for the model.
fn chat_function(t: &Map<String, Value>, name: &str, prefix: Option<&str>) -> Value {
    let mut f = Map::new();
    f.insert("name".into(), json!(name));
    let desc = t.get("description").and_then(Value::as_str).filter(|d| !d.is_empty());
    match (prefix, desc) {
        (Some(p), Some(d)) => f.insert("description".into(), json!(format!("{p}\n\n{d}"))),
        (Some(p), None) => f.insert("description".into(), json!(p)),
        (None, Some(d)) => f.insert("description".into(), json!(d)),
        (None, None) => None,
    };
    if let Some(p) = t.get("parameters").filter(|v| !v.is_null()) {
        f.insert("parameters".into(), p.clone());
    }
    json!({ "type": "function", "function": f })
}

/// The request's tools as the response object repeats them: only the fields this server reads. Everything here is in the prompt or
/// counted by [`convert_tools`], so a request that fits the context has a small one.
fn echo_tools(tools: Option<&Value>) -> Value {
    fn echo(t: &Value) -> Value {
        let Some(o) = t.as_object() else { return Value::Null };
        let namespace = o.get("type").and_then(Value::as_str) == Some("namespace");
        let keep = |(k, v): (&String, &Value)| {
            let v = match k.as_str() {
                "type" | "name" | "description" if v.is_string() => v.clone(),
                "strict" if !namespace && (v.is_boolean() || v.is_null()) => v.clone(),
                "parameters" if !namespace => v.clone(),
                "tools" if namespace => Value::Array(v.as_array().into_iter().flatten().map(echo).collect()),
                _ => return None,
            };
            Some((k.clone(), v))
        };
        Value::Object(o.iter().filter_map(keep).collect())
    }
    match tools {
        None | Some(Value::Null) => json!([]),
        Some(Value::Array(a)) => Value::Array(a.iter().map(echo).collect()),
        Some(_) => Value::Null,
    }
}

/// Responses tools to chat tools: functions, and the function members of namespaces.
fn convert_tools(tools: Option<&Value>) -> Result<(Vec<Value>, Names), ApiErr> {
    let mut names = Names::default();
    let mut out = Vec::new();
    let Some(list) = tools.filter(|v| !v.is_null()) else { return Ok((out, names)) };
    let list = list.as_array().ok_or_else(|| ApiErr::bad("tools", "tools must be a list"))?;
    // Counted before anything is copied: a namespace's description goes into each of its members.
    let mut text = 0usize;
    let mut spend = |bytes: usize, param: &str| {
        text = text.saturating_add(bytes);
        if text > MAX_TOOL_TEXT {
            return Err(ApiErr::bad(param, format!("the tools' names and descriptions, a namespace's once per member, exceed {MAX_TOOL_TEXT} bytes")));
        }
        Ok(())
    };
    let size = |o: &Map<String, Value>| ["name", "description"].iter().filter_map(|k| o.get(*k).and_then(Value::as_str)).map(str::len).sum::<usize>();
    for (i, t) in list.iter().enumerate() {
        let param = format!("tools[{i}]");
        let o = t.as_object().ok_or_else(|| ApiErr::bad(&param, "a tool must be an object"))?;
        let name = |o: &Map<String, Value>, p: &str| o.get("name").and_then(Value::as_str).map(str::to_string).ok_or_else(|| ApiErr::bad(p, "a tool needs a name"));
        match o.get("type").and_then(Value::as_str) {
            Some("function") => {
                validate_tool_strict(o, &param)?;
                spend(size(o), &param)?;
                let n = name(o, &param)?;
                let m = names.add(None, &n, &param)?;
                out.push(chat_function(o, &m, None));
            }
            Some("namespace") => {
                spend(size(o), &param)?;
                let ns = name(o, &param)?;
                let members = o.get("tools").and_then(Value::as_array).ok_or_else(|| ApiErr::bad(&param, "a namespace needs a tools list"))?;
                let prefix = o.get("description").and_then(Value::as_str).filter(|d| !d.trim().is_empty() && Names::namespace(Some(&ns)).is_some());
                for (j, mt) in members.iter().enumerate() {
                    let mp = format!("{param}.tools[{j}]");
                    let mo = mt.as_object().ok_or_else(|| ApiErr::bad(&mp, "a tool must be an object"))?;
                    if mo.get("type").and_then(Value::as_str).is_some_and(|ty| ty != "function") {
                        return Err(ApiErr::unsupported(&mp, format!("namespace member type {} is not supported (function only)", mo["type"])));
                    }
                    validate_tool_strict(mo, &mp)?;
                    spend(size(mo) + prefix.map_or(0, str::len), &mp)?;
                    let n = name(mo, &mp)?;
                    let m = names.add(Some(&ns), &n, &mp)?;
                    out.push(chat_function(mo, &m, prefix));
                }
            }
            Some(ty) => {
                return Err(ApiErr::unsupported(
                    &format!("{param}.type"),
                    format!("tool type {ty:?} is not supported (function and namespace only; disable hosted tools such as web search in the client)"),
                ))
            }
            None => return Err(ApiErr::bad(&format!("{param}.type"), "a tool needs a type")),
        }
    }
    Ok((out, names))
}

/// The text of a content list (or string) whose parts are all text; `what` names it in errors.
fn text_parts(content: Option<&Value>, param: &str, kinds: &[&str]) -> Result<Vec<String>, ApiErr> {
    match content {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(vec![s.clone()]),
        Some(Value::Array(parts)) => parts
            .iter()
            .enumerate()
            .map(|(j, p)| {
                let pp = format!("{param}[{j}]");
                let ty = p.get("type").and_then(Value::as_str).unwrap_or("");
                if !kinds.contains(&ty) {
                    return Err(ApiErr::unsupported(&pp, format!("content part type {ty:?} is not supported here (text only)")));
                }
                p.get("text").and_then(Value::as_str).map(str::to_string).ok_or_else(|| ApiErr::bad(&pp, "a text part needs text"))
            })
            .collect(),
        Some(v) => Err(ApiErr::bad(param, format!("content must be a string or a list of parts, got {v}"))),
    }
}

/// Chat content of text parts: the string when there is one, the parts otherwise (each its own segment, as chat parts are).
fn chat_content(parts: Vec<String>) -> Value {
    match <[String; 1]>::try_from(parts) {
        Ok([one]) => json!(one),
        Err(parts) => Value::Array(parts.into_iter().map(|t| json!({ "type": "text", "text": t })).collect()),
    }
}

/// The assistant turn being collected: reasoning, then text, then calls.
#[derive(Default)]
struct Turn {
    reasoning: Option<String>,
    content: Vec<String>,
    calls: Vec<Value>,
}

impl Turn {
    fn message(self) -> Value {
        let mut m = Map::new();
        m.insert("role".into(), json!("assistant"));
        m.insert("content".into(), if self.content.is_empty() { json!("") } else { chat_content(self.content) });
        if let Some(r) = self.reasoning {
            m.insert("reasoning_content".into(), json!(r));
        }
        if !self.calls.is_empty() {
            m.insert("tool_calls".into(), Value::Array(self.calls));
        }
        Value::Object(m)
    }
}

/// Responses input to chat messages. Items in order: messages (user, system, developer as system, assistant), then each
/// assistant turn's reasoning, text and `function_call`s, then a `function_call_output` for each call before anything else.
fn convert_input(input: Option<&Value>, instructions: Option<&str>) -> Result<Vec<Value>, ApiErr> {
    let mut msgs = Vec::new();
    if let Some(i) = instructions {
        msgs.push(json!({ "role": "system", "content": i }));
    }
    let items = match input {
        Some(Value::String(s)) => {
            msgs.push(json!({ "role": "user", "content": s }));
            return Ok(msgs);
        }
        Some(Value::Array(items)) if !items.is_empty() => items,
        None | Some(Value::Null) | Some(Value::Array(_)) => return Err(ApiErr::bad("input", "input is empty")),
        Some(v) => return Err(ApiErr::bad("input", format!("input must be a string or a list of items, got {v}"))),
    };
    let mut turn: Option<Turn> = None;
    // Every call id seen: its place among the calls while it has no output, None once it has; and how many have none.
    let mut calls: HashMap<&str, Option<usize>> = HashMap::new();
    let mut open = 0usize;
    let first_open = |calls: &HashMap<&str, Option<usize>>| calls.iter().filter_map(|(c, at)| at.map(|at| (at, c.to_string()))).min().map(|(_, c)| c).unwrap_or_default();
    for (i, item) in items.iter().enumerate() {
        let param = format!("input[{i}]");
        let o = item.as_object().ok_or_else(|| ApiErr::bad(&param, "an input item must be an object"))?;
        let kind = match o.get("type").and_then(Value::as_str) {
            Some(t) => t,
            None if o.contains_key("role") => "message",
            None => return Err(ApiErr::bad(&format!("{param}.type"), "an input item needs a type")),
        };
        let role = o.get("role").and_then(Value::as_str);
        let assistant_part = matches!(kind, "reasoning" | "function_call") || (kind == "message" && role == Some("assistant"));
        if open > 0 && kind != "function_call_output" && !(kind == "function_call" && turn.is_some()) {
            return Err(ApiErr::bad(&param, format!("function_call {:?} has no function_call_output before this item", first_open(&calls))));
        }
        if !assistant_part && let Some(t) = turn.take() {
            msgs.push(t.message());
        }
        match kind {
            "message" => {
                let role = role.ok_or_else(|| ApiErr::bad(&format!("{param}.role"), "a message needs a role"))?;
                let cp = format!("{param}.content");
                match role {
                    "assistant" => {
                        let parts = text_parts(o.get("content"), &cp, &["output_text", "input_text", "text"])?;
                        let t = turn.get_or_insert_with(Turn::default);
                        if !t.calls.is_empty() {
                            let done = std::mem::take(t);
                            msgs.push(done.message());
                        }
                        turn.get_or_insert_with(Turn::default).content.extend(parts);
                    }
                    "user" | "system" | "developer" => {
                        let parts = text_parts(o.get("content"), &cp, &["input_text", "output_text", "text"])?;
                        msgs.push(json!({ "role": role, "content": chat_content(parts) }));
                    }
                    r => return Err(ApiErr::unsupported(&format!("{param}.role"), format!("message role {r:?} is not supported"))),
                }
            }
            "reasoning" => {
                let text = match o.get("content") {
                    Some(Value::Array(parts)) => {
                        let mut s = String::new();
                        for (j, p) in parts.iter().enumerate() {
                            match (p.get("type").and_then(Value::as_str), p.get("text").and_then(Value::as_str)) {
                                (Some("reasoning_text" | "text"), Some(t)) => s.push_str(t),
                                _ => return Err(ApiErr::bad(&format!("{param}.content[{j}]"), "reasoning content parts must be reasoning_text")),
                            }
                        }
                        s
                    }
                    None | Some(Value::Null) if o.get("encrypted_content").and_then(Value::as_str).is_some_and(|e| !e.is_empty()) => {
                        return Err(ApiErr::unsupported(
                            &format!("{param}.encrypted_content"),
                            "this reasoning item holds only encrypted content from another model, which this server cannot read: start a new conversation",
                        ));
                    }
                    None | Some(Value::Null) => String::new(),
                    Some(v) => return Err(ApiErr::bad(&format!("{param}.content"), format!("reasoning content must be a list, got {v}"))),
                };
                if let Some(t) = turn.take() {
                    msgs.push(t.message());
                }
                turn = Some(Turn { reasoning: Some(text), ..Turn::default() });
            }
            "function_call" => {
                let s = |k: &str| o.get(k).and_then(Value::as_str);
                let call_id = s("call_id").filter(|c| !c.is_empty()).ok_or_else(|| ApiErr::bad(&format!("{param}.call_id"), "a function_call needs a call_id"))?;
                let name = s("name").filter(|n| !n.is_empty()).ok_or_else(|| ApiErr::bad(&format!("{param}.name"), "a function_call needs a name"))?;
                let args = match o.get("arguments") {
                    None | Some(Value::Null) => "",
                    Some(Value::String(a)) => a.as_str(),
                    Some(v) => return Err(ApiErr::bad(&format!("{param}.arguments"), format!("arguments must be a JSON string, got {v}"))),
                };
                if calls.contains_key(call_id) {
                    return Err(ApiErr::bad(&format!("{param}.call_id"), format!("call_id {call_id:?} is used twice")));
                }
                calls.insert(call_id, Some(calls.len()));
                open += 1;
                let model_name = Names::model_name(s("namespace"), name);
                turn.get_or_insert_with(Turn::default).calls.push(json!({ "id": call_id, "type": "function", "function": { "name": model_name, "arguments": args } }));
            }
            "function_call_output" => {
                let call_id = o.get("call_id").and_then(Value::as_str).ok_or_else(|| ApiErr::bad(&format!("{param}.call_id"), "a function_call_output needs a call_id"))?;
                let state = calls.get_mut(call_id);
                if !matches!(state, Some(Some(_))) {
                    let why = if state.is_some() { "answers a call that already has an output" } else { "answers no earlier function_call" };
                    return Err(ApiErr::bad(&format!("{param}.call_id"), format!("call_id {call_id:?} {why}")));
                }
                calls.insert(call_id, None);
                open -= 1;
                let parts = text_parts(o.get("output"), &format!("{param}.output"), &["input_text", "output_text", "text"])?;
                msgs.push(json!({ "role": "tool", "tool_call_id": call_id, "content": chat_content(parts) }));
            }
            "item_reference" => return Err(ApiErr::unsupported(&param, "item references need stored items; this server keeps none: send the items themselves")),
            other => return Err(ApiErr::unsupported(&format!("{param}.type"), format!("input item type {other:?} is not supported"))),
        }
    }
    if open > 0 {
        return Err(ApiErr::bad("input", format!("function_call {:?} has no function_call_output", first_open(&calls))));
    }
    if let Some(t) = turn.take() {
        msgs.push(t.message());
    }
    Ok(msgs)
}

/// The state of a reasoning or message item.
#[derive(Default, PartialEq, Eq, Clone, Copy)]
enum ItemState {
    /// Not started (whitespace so far is held back).
    #[default]
    Idle,
    Open,
    Done,
}

#[derive(Default)]
struct TextItem {
    state: ItemState,
    id: String,
    index: usize,
    held: String,
    text: String,
}

/// Pre-serialized static segments of a `/v1/responses` JSON object, split around the five
/// dynamic fields (`status`, `error`, `incomplete_details`, `output`, `usage`) so echoed
/// `tools` schemas and `instructions` serialize once per request in exact key order.
struct ResponseBase {
    before_status: Vec<u8>,
    between_incomplete_and_output: Vec<u8>,
    between_output_and_usage: Vec<u8>,
}

const BETWEEN_STATUS_AND_ERROR: &[u8] = b",\"background\":false,\"error\":";
const BETWEEN_ERROR_AND_INCOMPLETE: &[u8] = b",\"incomplete_details\":";
const AFTER_USAGE: &[u8] = b",\"metadata\":{}}";

impl ResponseBase {
    fn new(id: &str, created: u64, max_tokens: usize, model: &str, req: &Request, echoed: &Value) -> Self {
        let (t, p) = req.sampling.map_or((0.0, 1.0), |(t, p, _)| (f64::from(t), f64::from(p)));
        let mut before_status = Vec::with_capacity(64 + id.len());
        before_status.extend_from_slice(b"{\"id\":");
        serde_json::to_writer(&mut before_status, id).unwrap();
        before_status.extend_from_slice(b",\"object\":\"response\",\"created_at\":");
        serde_json::to_writer(&mut before_status, &created).unwrap();
        before_status.extend_from_slice(b",\"status\":");

        let mut between_incomplete_and_output = Vec::with_capacity(96 + model.len());
        between_incomplete_and_output.extend_from_slice(b",\"instructions\":");
        serde_json::to_writer(&mut between_incomplete_and_output, &req.instructions).unwrap();
        between_incomplete_and_output.extend_from_slice(b",\"max_output_tokens\":");
        serde_json::to_writer(&mut between_incomplete_and_output, &max_tokens).unwrap();
        between_incomplete_and_output.extend_from_slice(b",\"model\":");
        serde_json::to_writer(&mut between_incomplete_and_output, model).unwrap();
        between_incomplete_and_output.extend_from_slice(b",\"output\":");

        let mut between_output_and_usage = Vec::with_capacity(256 + req.effort.len());
        between_output_and_usage.extend_from_slice(b",\"parallel_tool_calls\":true,\"previous_response_id\":null,\"reasoning\":{\"effort\":");
        serde_json::to_writer(&mut between_output_and_usage, &req.effort).unwrap();
        between_output_and_usage.extend_from_slice(b",\"summary\":null},\"store\":false,\"temperature\":");
        serde_json::to_writer(&mut between_output_and_usage, &json!(t)).unwrap();
        between_output_and_usage.extend_from_slice(b",\"top_p\":");
        serde_json::to_writer(&mut between_output_and_usage, &json!(p)).unwrap();
        between_output_and_usage.extend_from_slice(b",\"text\":{\"format\":{\"type\":\"text\"}},\"tool_choice\":\"auto\",\"tools\":");
        serde_json::to_writer(&mut between_output_and_usage, echoed).unwrap();
        between_output_and_usage.extend_from_slice(b",\"truncation\":\"disabled\",\"usage\":");

        Self { before_status, between_incomplete_and_output, between_output_and_usage }
    }

    fn parts<'a>(&'a self, status_json: &'a [u8], error_json: &'a [u8], incomplete_details_json: &'a [u8], output_json: &'a [u8], usage_json: &'a [u8]) -> [&'a [u8]; 11] {
        [
            &self.before_status,
            status_json,
            BETWEEN_STATUS_AND_ERROR,
            error_json,
            BETWEEN_ERROR_AND_INCOMPLETE,
            incomplete_details_json,
            &self.between_incomplete_and_output,
            output_json,
            &self.between_output_and_usage,
            usage_json,
            AFTER_USAGE,
        ]
    }
}

/// The response being written: the items, and (streaming) the events.
struct Output<'a> {
    /// The request's tag (boot and number), in the item ids.
    n: String,
    streaming: bool,
    seq: u64,
    last: Instant,
    gone: bool,
    base: ResponseBase,
    items: Vec<Value>,
    reasoning: TextItem,
    message: TextItem,
    stream: http::EventStream<'a>,
}

impl Output<'_> {
    /// Sends one response lifecycle event (streaming), serializing only the dynamic fields
    /// around the cached static segments.
    fn emit_response(&mut self, kind: &str, status_json: &[u8], error: Option<&Value>, incomplete_details: Option<&[u8]>, usage: Option<&Value>) {
        if !self.streaming || self.gone {
            return;
        }
        let error_buf = error.map(|v| serde_json::to_vec(v).unwrap());
        let output_buf = (!self.items.is_empty()).then(|| serde_json::to_vec(&self.items).unwrap());
        let usage_buf = usage.map(|v| serde_json::to_vec(v).unwrap());
        let error_json = error_buf.as_deref().unwrap_or(b"null");
        let incomplete_json = incomplete_details.unwrap_or(b"null");
        let output_json = output_buf.as_deref().unwrap_or(b"[]");
        let usage_json = usage_buf.as_deref().unwrap_or(b"null");

        let mut head = Vec::with_capacity(48 + kind.len());
        head.extend_from_slice(b"{\"type\":");
        serde_json::to_writer(&mut head, kind).unwrap();
        head.extend_from_slice(b",\"sequence_number\":");
        serde_json::to_writer(&mut head, &self.seq).unwrap();
        head.extend_from_slice(b",\"response\":");

        let resp = self.base.parts(status_json, error_json, incomplete_json, output_json, usage_json);
        let parts: [&[u8]; 13] = [&head, resp[0], resp[1], resp[2], resp[3], resp[4], resp[5], resp[6], resp[7], resp[8], resp[9], resp[10], b"}"];

        self.seq += 1;
        self.last = Instant::now();
        if self.stream.event_parts(kind, &parts).is_err() {
            self.gone = true;
        }
    }

    /// Writes a non-streaming terminal response directly from the cached static segments.
    fn respond_response(&mut self, pending: &http::PendingResponse, status_json: &[u8], incomplete_details: Option<&[u8]>, usage: &Value) -> io::Result<()> {
        let output_buf = (!self.items.is_empty()).then(|| serde_json::to_vec(&self.items).unwrap());
        let usage_buf = serde_json::to_vec(usage).unwrap();
        let incomplete_json = incomplete_details.unwrap_or(b"null");
        let output_json = output_buf.as_deref().unwrap_or(b"[]");
        let parts = self.base.parts(status_json, b"null", incomplete_json, output_json, &usage_buf);
        pending.respond_json_parts(self.stream.raw, 200, &parts)
    }

    /// Sends one event (streaming); a failed write marks the client gone.
    fn emit(&mut self, kind: &str, fields: Value) {
        if !self.streaming || self.gone {
            return;
        }
        let mut ev = Map::new();
        ev.insert("type".into(), json!(kind));
        ev.insert("sequence_number".into(), json!(self.seq));
        if let Value::Object(f) = fields {
            ev.extend(f);
        }
        self.seq += 1;
        self.last = Instant::now();
        if self.stream.event(kind, &Value::Object(ev).to_string()).is_err() {
            self.gone = true;
        }
    }

    /// Announces an item; every earlier item is done by then, so its place in the output is the next one.
    fn open_item(&mut self, item: Value) -> usize {
        let index = self.items.len();
        self.emit("response.output_item.added", json!({ "output_index": index, "item": item }));
        index
    }

    fn reasoning_delta(&mut self, text: &str) {
        let r = &mut self.reasoning;
        if r.state == ItemState::Done {
            return;
        }
        r.text.push_str(text);
        if r.state == ItemState::Idle {
            r.held.push_str(text);
            if r.held.trim().is_empty() {
                return;
            }
            let id = format!("rs_{}", self.n);
            let index = self.open_item(json!({ "type": "reasoning", "id": id, "summary": [], "content": [], "status": "in_progress" }));
            let held = std::mem::take(&mut self.reasoning.held);
            (self.reasoning.state, self.reasoning.id, self.reasoning.index) = (ItemState::Open, id, index);
            self.reasoning_event(&held);
        } else {
            self.reasoning_event(text);
        }
    }

    fn reasoning_event(&mut self, delta: &str) {
        let (id, index) = (self.reasoning.id.clone(), self.reasoning.index);
        self.emit("response.reasoning_text.delta", json!({ "item_id": id, "output_index": index, "content_index": 0, "delta": delta }));
    }

    /// Ends the reasoning item (if it started): its text goes back to the client for the next request.
    fn close_reasoning(&mut self, status: &str) {
        if self.reasoning.state != ItemState::Open {
            self.reasoning.state = ItemState::Done;
            return;
        }
        self.reasoning.state = ItemState::Done;
        let (id, index, text) = (self.reasoning.id.clone(), self.reasoning.index, self.reasoning.text.clone());
        self.emit("response.reasoning_text.done", json!({ "item_id": id, "output_index": index, "content_index": 0, "text": text }));
        let item = json!({ "type": "reasoning", "id": id, "summary": [], "content": [{ "type": "reasoning_text", "text": text }], "status": status });
        self.emit("response.output_item.done", json!({ "output_index": index, "item": item }));
        self.items.push(item);
    }

    fn content_delta(&mut self, text: &str) {
        if self.reasoning.state != ItemState::Done {
            self.close_reasoning("completed");
        }
        let m = &mut self.message;
        m.text.push_str(text);
        if m.state == ItemState::Idle {
            m.held.push_str(text);
            if m.held.trim().is_empty() {
                return;
            }
            let id = format!("msg_{}", self.n);
            let index = self.open_item(json!({ "type": "message", "id": id, "role": "assistant", "status": "in_progress", "content": [] }));
            let held = std::mem::take(&mut self.message.held);
            (self.message.state, self.message.id, self.message.index) = (ItemState::Open, id.clone(), index);
            self.emit("response.content_part.added", json!({ "item_id": id, "output_index": index, "content_index": 0, "part": { "type": "output_text", "text": "", "annotations": [] } }));
            self.text_event(&held);
        } else if m.state == ItemState::Open {
            self.text_event(text);
        }
    }

    fn text_event(&mut self, delta: &str) {
        let (id, index) = (self.message.id.clone(), self.message.index);
        self.emit("response.output_text.delta", json!({ "item_id": id, "output_index": index, "content_index": 0, "delta": delta, "logprobs": [] }));
    }

    fn close_message(&mut self, status: &str) {
        if self.message.state != ItemState::Open {
            self.message.state = ItemState::Done;
            return;
        }
        self.message.state = ItemState::Done;
        let (id, index, text) = (self.message.id.clone(), self.message.index, self.message.text.clone());
        let part = json!({ "type": "output_text", "text": text, "annotations": [] });
        self.emit("response.output_text.done", json!({ "item_id": id, "output_index": index, "content_index": 0, "text": text, "logprobs": [] }));
        self.emit("response.content_part.done", json!({ "item_id": id, "output_index": index, "content_index": 0, "part": part }));
        let item = json!({ "type": "message", "id": id, "role": "assistant", "status": status, "content": [part] });
        self.emit("response.output_item.done", json!({ "output_index": index, "item": item }));
        self.items.push(item);
    }

    fn function_call(&mut self, k: usize, call_id: &str, ns: Option<&str>, name: &str, args: &str) {
        let id = format!("fc_{}_{k}", self.n);
        let mut item = json!({ "type": "function_call", "id": id, "call_id": call_id, "name": name, "arguments": "", "status": "in_progress" });
        if let Some(ns) = ns {
            item["namespace"] = json!(ns);
        }
        let index = self.items.len();
        self.emit("response.output_item.added", json!({ "output_index": index, "item": item }));
        self.emit("response.function_call_arguments.delta", json!({ "item_id": id, "output_index": index, "delta": args }));
        self.emit("response.function_call_arguments.done", json!({ "item_id": id, "output_index": index, "arguments": args }));
        item["arguments"] = json!(args);
        item["status"] = json!("completed");
        self.emit("response.output_item.done", json!({ "output_index": index, "item": item }));
        self.items.push(item);
    }
}

/// `POST /v1/responses`.
pub(crate) fn handle(app: &App, stream: &mut TcpStream, body: Body, caller: crate::Caller, cors: Option<&str>, started: Instant) -> io::Result<crate::RequestOutcome> {
    let t_prompt = Instant::now();
    let (Some(cfg), Proto::Qwen4(q)) = (&app.responses, &app.proto) else {
        http::respond_error_with_cors(stream, 404, "not found", cors)?;
        return Ok(crate::RequestOutcome::error(404, "not_found", None));
    };
    let n = app.reserve_id();
    let mut req = match Request::parse(&body.json, &app.model, || app.default_seed(n)) {
        Ok(r) => r,
        Err(e) => {
            e.respond(stream, cors)?;
            return Ok(crate::RequestOutcome::from_api_err(&e, None));
        }
    };
    let salt = match body.json.as_object().map_or(Ok(0), |o| caller.salt(o)) {
        Ok(s) => s,
        Err(e) => {
            e.respond(stream, cors)?;
            return Ok(crate::RequestOutcome::from_api_err(&e, None));
        }
    };
    let echoed = echo_tools(body.json.get("tools"));
    drop(body);
    let (prompt, anchors) = match tokenized(app, "input", || q.render_anchored_salted(&req.messages, Some(&req.tools), req.opt, salt)) {
        Ok(p) => p,
        Err(e) => {
            e.respond(stream, cors)?;
            return Ok(crate::RequestOutcome::from_api_err(&e, None));
        }
    };
    let parser = q.parser(req.opt, Some(&req.tools)).given(Some(&req.messages));
    // Rendered: the messages are not held while the request waits and runs.
    req.messages = Value::Null;
    let spec_sampled = astral_core::settings::var_os("ASTRAL_Q4_SPEC_SAMPLE").is_some_and(|v| v == "1");
    let (use_draft, room) = app.engine.request_room(prompt.len(), req.sampling.is_none() || spec_sampled);
    let cap = app.engine.capacity;
    if room == 0 {
        let e = ApiErr::new(400, "context_length_exceeded", Some("input"), format!("the input of {} tokens exceeds the context window of {cap} tokens", prompt.len()));
        e.respond(stream, cors)?;
        return Ok(crate::RequestOutcome::from_api_err(&e, None));
    }
    let clamp = astral_core::settings::var_os("ASTRAL_CLAMP_MAX_TOKENS").is_some_and(|v| v == "1");
    let max_tokens = match req.max_output {
        None => cfg.max_output.min(room),
        Some(m) if m > room && !clamp => {
            let e = ApiErr::new(
                400,
                "context_length_exceeded",
                Some("max_output_tokens"),
                format!("max_output_tokens {m} exceeds the context window: {room} tokens left after the {}-token input", prompt.len()),
            );
            e.respond(stream, cors)?;
            return Ok(crate::RequestOutcome::from_api_err(&e, None));
        }
        Some(m) => m.min(room),
    }
    .min(app.limits.max_output);
    let (tx, rx) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let _cancel_on_drop = CancelOnDrop(cancel.clone());
    let halt = Arc::new(AtomicBool::new(false));
    let tag = format!("{:x}_{n}", app.boot);
    let id = format!("resp_{tag}");
    let trace = app.engine.request_trace(app.boot, &id);
    let prompt_ms = t_prompt.elapsed().as_secs_f64() * 1e3;
    let (class, marks, queued, yields) = Job::sched(caller.class, &prompt, salt);
    // v3.0.465: the request's thinking budget, else the server's default (ASTRAL_Q4_THINKING_BUDGET).
    let think = match crate::think_budget(q, req.think_budget, &prompt) {
        Ok(t) => t,
        Err(e) => {
            let err = ApiErr::new(500, "server_error", None, e);
            err.respond(stream, cors)?;
            return Ok(crate::RequestOutcome::from_api_err(&err, Some(id)));
        }
    };
    let names = q.tool_names(req.names.by_model.keys().map(String::as_str));
    let job = Job {
        prompt: prompt.clone(),
        max_tokens,
        stop_ids: app.proto.stop_ids(),
        use_draft,
        sampling: req.sampling,
        top_k: req.top_k,
        cancel,
        halt: halt.clone(),
        tx,
        trace: trace.clone(),
        salt,
        class,
        marks,
        queued,
        yields,
        anchors,
        think,
        names,
        active: None,
    };
    if let Err(e) = app.engine.submit(job) {
        let err = crate::submit_error_to_api_err(e);
        err.respond(stream, cors)?;
        return Ok(crate::RequestOutcome::from_api_err(&err, Some(id)));
    }
    app.metrics.add_prompt_tokens(prompt.len() as u64);
    if let Some(t) = &trace {
        t.record("request_prompt", json!({ "prompt_ms": prompt_ms, "prompt_tokens": prompt.len(), "subagent": caller.subagent }));
    }
    let created = crate::now();
    let base = ResponseBase::new(&id, created, max_tokens, &app.model, &req, &echoed);
    let streaming = req.stream;
    if streaming && http::sse_start_with_cors(stream, cors).is_err() {
        return Ok(crate::RequestOutcome::disconnected(true, Some(id)));
    }
    let stream = http::EventStream::new(stream, streaming, app.limits.time, &halt)?;
    let mut out = Output { n: tag.clone(), streaming, seq: 0, last: Instant::now(), gone: false, base, items: Vec::new(), reasoning: TextItem::default(), message: TextItem::default(), stream };
    if out.streaming {
        out.emit_response("response.created", br#""in_progress""#, None, None, None);
        out.emit_response("response.in_progress", br#""in_progress""#, None, None, None);
        if out.gone {
            return Ok(crate::RequestOutcome::disconnected(true, Some(id)));
        }
    }
    run(app, &mut out, &req, rx, parser, prompt.len(), &tag, &id, cors, started)
}

/// The usage object.
fn usage(prompt: usize, cached: usize, output: usize, reasoning: usize) -> Value {
    json!({
        "input_tokens": prompt, "input_tokens_details": { "cached_tokens": cached },
        "output_tokens": output, "output_tokens_details": { "reasoning_tokens": reasoning },
        "total_tokens": prompt + output,
    })
}

#[allow(clippy::too_many_arguments)]
fn run(
    app: &App,
    out: &mut Output<'_>,
    req: &Request,
    rx: mpsc::Receiver<Event>,
    mut parser: Qwen4Parser,
    prompt: usize,
    tag: &str,
    id: &str,
    cors: Option<&str>,
    started: Instant,
) -> io::Result<crate::RequestOutcome> {
    let mut pending = http::PendingResponse::new(out.streaming, cors);
    let (mut generated, mut reasoning_tokens, mut cached) = (0usize, 0usize, 0usize);
    let mut finish = "length";
    let mut error: Option<String> = None;
    let mut checked = Instant::now();
    let mut first_token_at: Option<Instant> = None;
    let mut last_token_at: Option<Instant> = None;
    loop {
        let ev = out.stream.clock.receive(&rx, out.stream.halt, CLIENT_CHECK.min(app.keepalive));
        if checked.elapsed() >= CLIENT_CHECK {
            if out.gone || out.stream.disconnected(&mut pending) {
                return Ok(crate::RequestOutcome::disconnected(out.streaming, Some(id.to_string())));
            }
            checked = Instant::now();
        }
        if out.streaming && out.last.elapsed() >= app.keepalive {
            out.emit_response("response.in_progress", br#""in_progress""#, None, None, None);
            if out.gone {
                return Ok(crate::RequestOutcome::disconnected(true, Some(id.to_string())));
            }
        }
        let token = match ev {
            Ok(Event::Token(t)) => {
                generated += 1;
                app.metrics.add_generation_tokens(1);
                let now = Instant::now();
                if first_token_at.is_none() {
                    first_token_at = Some(now);
                    app.metrics.observe_ttft(now.saturating_duration_since(started));
                } else if let Some(prev) = last_token_at {
                    app.metrics.observe_tpot(now.saturating_duration_since(prev));
                }
                last_token_at = Some(now);
                if parser.in_reasoning() && !parser.closes_reasoning(t) {
                    reasoning_tokens += 1;
                }
                Some(t)
            }
            Ok(Event::Done { finish: f, cached: c }) => {
                finish = f;
                cached = c.min(prompt);
                None
            }
            Ok(Event::Error(e)) => {
                error = Some(e);
                break;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                error = Some("the engine worker stopped before finishing the request".into());
                break;
            }
        };
        let delta = match token {
            Some(t) => parser.push(t, &app.tok),
            None => parser.finish(&app.tok),
        };
        match delta {
            Some((Part::Reasoning, d)) => out.reasoning_delta(&d),
            Some((Part::Content, d)) => out.content_delta(&d),
            _ => {}
        }
        if !parser.in_reasoning() && out.reasoning.state == ItemState::Open {
            out.close_reasoning("completed");
        }
        if out.gone {
            // Client gone: dropping rx cancels the request.
            return Ok(crate::RequestOutcome::disconnected(true, Some(id.to_string())));
        }
        if token.is_none() {
            break;
        }
    }
    let use_ = usage(prompt, cached, generated, reasoning_tokens);
    let fail = |out: &mut Output<'_>, pending: &http::PendingResponse, outcome: StreamOutcome, message: String| -> io::Result<crate::RequestOutcome> {
        let code = outcome.as_str();
        if out.streaming {
            let err = json!({ "code": code, "message": message });
            out.emit_response("response.failed", br#""failed""#, Some(&err), None, Some(&use_));
            if out.gone {
                return Ok(crate::RequestOutcome::disconnected(true, Some(id.to_string())));
            }
            return Ok(crate::RequestOutcome::stream(outcome, Some(id.to_string())));
        }
        pending.respond_json(out.stream.raw, 500, &json!({ "error": { "message": message, "type": "server_error", "param": null, "code": code } }))?;
        Ok(crate::RequestOutcome::error(500, code, Some(id.to_string())))
    };
    if let Some(e) = error {
        return fail(out, &pending, StreamOutcome::ServerError, e);
    }
    if finish == "length" {
        // Cut at the cap: what was written so far, marked incomplete, and no tool call (the batch may be unfinished).
        out.close_reasoning("incomplete");
        out.close_message("incomplete");
        let incomplete_details = Some(br#"{"reason":"max_output_tokens"}"#.as_slice());
        if out.streaming {
            out.emit_response("response.incomplete", br#""incomplete""#, None, incomplete_details, Some(&use_));
            if out.gone {
                return Ok(crate::RequestOutcome::disconnected(true, Some(id.to_string())));
            }
            app.metrics.observe_e2e(started.elapsed());
            return Ok(crate::RequestOutcome::stream(StreamOutcome::Completed, Some(id.to_string())));
        }
        out.respond_response(&pending, br#""incomplete""#, incomplete_details, &use_)?;
        app.metrics.observe_e2e(started.elapsed());
        return Ok(crate::RequestOutcome::ok(200, Some(id.to_string())));
    }
    let calls = match parser.tool_calls(tag) {
        Ok(c) => c,
        Err(e) => return fail(out, &pending, StreamOutcome::InvalidToolCall, crate::malformed_call(&e)),
    };
    let mut named = Vec::with_capacity(calls.len());
    for c in &calls {
        let f = &c["function"];
        let model_name = f["name"].as_str().unwrap_or_default();
        let Some((ns, name)) = req.names.by_model.get(model_name) else {
            return fail(out, &pending, StreamOutcome::InvalidToolCall, crate::malformed_call(&format!("the answer calls {model_name:?}, which is not one of the request's tools")));
        };
        named.push((c["id"].as_str().unwrap_or_default().to_string(), ns.clone(), name.clone(), f["arguments"].as_str().unwrap_or("{}").to_string()));
    }
    out.close_reasoning("completed");
    out.close_message("completed");
    for (k, (call_id, ns, name, args)) in named.iter().enumerate() {
        out.function_call(k, call_id, ns.as_deref(), name, args);
    }
    if out.streaming {
        out.emit_response("response.completed", br#""completed""#, None, None, Some(&use_));
        if out.gone {
            return Ok(crate::RequestOutcome::disconnected(true, Some(id.to_string())));
        }
        app.metrics.observe_e2e(started.elapsed());
        return Ok(crate::RequestOutcome::stream(StreamOutcome::Completed, Some(id.to_string())));
    }
    out.respond_response(&pending, br#""completed""#, None, &use_)?;
    app.metrics.observe_e2e(started.elapsed());
    Ok(crate::RequestOutcome::ok(200, Some(id.to_string())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Engine, JobReceiver};
    use crate::qwen4chat::{toy, Effort};
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::AtomicU64;
    use std::time::Duration;

    fn app(catalog: Option<&str>) -> (App, JobReceiver) {
        app_with_capacity(catalog, 1)
    }

    fn app_with_capacity(catalog: Option<&str>, capacity: usize) -> (App, JobReceiver) {
        let q = toy();
        let (engine, jobs) = Engine::test_engine_with_capacity(capacity);
        let responses = Some(Responses { max_output: 256, catalog: catalog.map(|c| c.as_bytes().to_vec()) });
        (
            App {
                engine,
                tok: q.tok.clone(),
                proto: Proto::Qwen4(Box::new(q)),
                model: "qwen4".into(),
                next_id: AtomicU64::new(1),
                boot: 0xab,
                responses,
                cors_allowed_origins: Vec::new(),
                hosts: crate::Hosts::any(),
                keepalive: http::SSE_KEEPALIVE,
                limits: Default::default(),
                metrics: Default::default(),
                logger: Default::default(),
            },
            jobs,
        )
    }

    /// One HTTP exchange with `handle`: a worker answers the queued job (if any) with `tokens`, then `finish` (`length` once
    /// the job's budget is used). The status line, the body and the job's prompt and budget.
    fn exchange(app: App, jobs: JobReceiver, request: &str, tokens: Vec<u32>, finish: &'static str) -> (String, String, Option<(Vec<u32>, usize)>) {
        exchange_with(app, jobs, request, move |job| {
            let finish = if tokens.len() >= job.max_tokens { "length" } else { finish };
            for t in tokens.into_iter().take(job.max_tokens) {
                if job.tx.send(Event::Token(t)).is_err() {
                    break;
                }
            }
            finish
        })
    }

    /// [`exchange`] with a worker that sends the job's tokens itself and says how it ended.
    fn exchange_with(app: App, jobs: JobReceiver, request: &str, answer: impl FnOnce(&Job) -> &'static str + Send + 'static) -> (String, String, Option<(Vec<u32>, usize)>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        client.write_all(request.as_bytes()).unwrap();
        let worker = std::thread::spawn(move || {
            let job = jobs.recv().ok()?;
            let finish = answer(&job);
            let _ = job.tx.send(Event::Done { finish, cached: 3 });
            Some((job.prompt, job.max_tokens))
        });
        let (server, _) = listener.accept().unwrap();
        crate::handle(&app, server).unwrap();
        drop(app);
        let job = worker.join().unwrap();
        let mut wire = String::new();
        client.read_to_string(&mut wire).unwrap();
        let (head, body) = wire.split_once("\r\n\r\n").unwrap();
        (head.lines().next().unwrap().to_string(), body.to_string(), job)
    }

    fn post(body: &Value) -> String {
        post_to("/v1/responses", body)
    }

    fn post_to(path: &str, body: &Value) -> String {
        let b = body.to_string();
        format!("POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}", b.len())
    }

    /// The events of a stream, each checked: its `event:` name is its type, sequence numbers count from 0.
    fn events(wire: &str) -> Vec<Value> {
        let evs: Vec<Value> = wire
            .split("\n\n")
            .filter(|b| !b.trim().is_empty() && !b.starts_with(':'))
            .map(|block| {
                let (name, data) = block.split_once('\n').unwrap();
                let v: Value = serde_json::from_str(data.strip_prefix("data: ").unwrap()).unwrap();
                assert_eq!(Some(v["type"].as_str().unwrap()), name.strip_prefix("event: "), "{block}");
                v
            })
            .collect();
        for (i, e) in evs.iter().enumerate() {
            assert_eq!(e["sequence_number"], json!(i), "{e}");
        }
        evs
    }

    /// The kinds of the events other than deltas.
    fn kinds(evs: &[Value]) -> Vec<&str> {
        evs.iter().map(|e| e["type"].as_str().unwrap()).filter(|k| !k.ends_with(".delta")).collect()
    }

    fn deltas(evs: &[Value], kind: &str) -> String {
        evs.iter().filter(|e| e["type"] == kind).map(|e| e["delta"].as_str().unwrap()).collect()
    }

    fn text(s: &str) -> Vec<u32> {
        s.bytes().map(u32::from).collect()
    }

    #[test]
    fn requests_render_as_the_chat_request() {
        let q = toy();
        let body = json!({
            "model": "qwen4", "instructions": "Be brief.",
            "input": [
                {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "dev rules"}]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "ctx"}, {"type": "input_text", "text": "fix it"}]},
                {"type": "reasoning", "id": "rs_1", "summary": [], "content": [{"type": "reasoning_text", "text": "look first"}]},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Reading."}]},
                {"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "exec", "arguments": "{\"cmd\":\"ls\"}"},
                {"type": "function_call", "id": "fc_2", "call_id": "c2", "namespace": "goals", "name": "create_goal", "arguments": "{\"objective\":\"x\"}"},
                {"type": "function_call_output", "call_id": "c2", "output": "made"},
                {"type": "function_call_output", "call_id": "c1", "output": [{"type": "input_text", "text": "a.rs"}]},
                {"type": "reasoning", "summary": [], "content": null},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done."}]},
                {"role": "user", "content": "thanks"},
            ],
            "tools": [
                {"type": "function", "name": "exec", "description": "Run.", "strict": false, "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}},
                {"type": "namespace", "name": "goals", "description": "Goal tools.", "tools": [
                    {"type": "function", "name": "create_goal", "parameters": {"type": "object", "properties": {"objective": {"type": "string"}}}}]},
                {"type": "namespace", "name": "functions", "tools": [{"type": "function", "name": "plain"}]},
            ],
            "reasoning": {"effort": "xhigh", "summary": "auto"}, "store": false, "stream": true, "include": ["reasoning.encrypted_content"],
            "prompt_cache_key": "k", "client_metadata": {"a": "b"}, "tool_choice": "auto", "parallel_tool_calls": true,
        });
        let req = Request::parse(&body, "qwen4", || 7).unwrap();
        let chat_messages = json!([
            {"role": "system", "content": "Be brief."},
            {"role": "developer", "content": "dev rules"},
            {"role": "user", "content": [{"type": "text", "text": "ctx"}, {"type": "text", "text": "fix it"}]},
            {"role": "assistant", "content": "Reading.", "reasoning_content": "look first", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "exec", "arguments": "{\"cmd\":\"ls\"}"}},
                {"id": "c2", "type": "function", "function": {"name": "goals__create_goal", "arguments": "{\"objective\":\"x\"}"}}]},
            {"role": "tool", "tool_call_id": "c2", "content": "made"},
            {"role": "tool", "tool_call_id": "c1", "content": "a.rs"},
            {"role": "assistant", "content": "Done.", "reasoning_content": ""},
            {"role": "user", "content": "thanks"},
        ]);
        let chat_tools = json!([
            {"type": "function", "function": {"name": "exec", "description": "Run.", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}},
            {"type": "function", "function": {"name": "goals__create_goal", "description": "Goal tools.", "parameters": {"type": "object", "properties": {"objective": {"type": "string"}}}}},
            {"type": "function", "function": {"name": "plain"}},
        ]);
        assert_eq!(req.messages, chat_messages);
        assert_eq!(req.tools, chat_tools);
        let opt = Options { effort: Effort::XHigh, preserve_thinking: true };
        assert_eq!(q.render(&req.messages, Some(&req.tools), req.opt).unwrap(), q.render(&chat_messages, Some(&chat_tools), opt).unwrap());
        assert_eq!(req.sampling.map(|(t, p, _)| (t, p)), Some((1.0, 0.95)));
        assert_eq!((req.top_k, req.stream, req.max_output, req.think_budget), (20, true, None, None));
        assert_eq!(req.names.by_model["goals__create_goal"], (Some("goals".to_string()), "create_goal".to_string()));
        assert_eq!(req.names.by_model["plain"], (None, "plain".to_string()));
    }

    #[test]
    fn requests_outside_the_stateless_subset_are_refused() {
        let ok = json!({"model": "qwen4", "input": "hi"});
        assert!(Request::parse(&ok, "qwen4", || 1).is_ok());
        let with = |k: &str, v: Value| {
            let mut b = ok.clone();
            b[k] = v;
            b
        };
        let call = |id: &str| json!({"type": "function_call", "call_id": id, "name": "f", "arguments": "{}"});
        for (body, status, param) in [
            (with("model", json!("gpt")), 404, "model"),
            (with("store", json!(true)), 400, "store"),
            (with("previous_response_id", json!("resp_1")), 400, "previous_response_id"),
            (with("background", json!(true)), 400, "background"),
            (with("tool_choice", json!("required")), 400, "tool_choice"),
            (with("parallel_tool_calls", json!(false)), 400, "parallel_tool_calls"),
            (with("parallel_tool_calls", json!("false")), 400, "parallel_tool_calls"),
            (with("text", json!({"format": {"type": "json_schema"}})), 400, "text.format"),
            (with("include", json!(["message.output_text.logprobs"])), 400, "include"),
            (with("reasoning", json!("high")), 400, "reasoning"),
            (with("reasoning", json!(123)), 400, "reasoning"),
            (with("reasoning", json!({"effort": "medium"})), 400, "reasoning.effort"),
            (with("reasoning", json!({"summary": 123})), 400, "reasoning.summary"),
            (with("reasoning", json!({"summary": "detailed"})), 400, "reasoning.summary"),
            (with("temperature", json!(3)), 400, "temperature"),
            (with("top_p", json!(1.5)), 400, "top_p"),
            (with("seed", json!("abc")), 400, "seed"),
            (with("top_k", json!(2.5)), 400, "top_k"),
            (with("thinking_token_budget", json!(0)), 400, "thinking_token_budget"),
            (with("thinking_budget", json!("8")), 400, "thinking_budget"),
            (with("tools", json!([{"type": "web_search"}])), 400, "tools[0].type"),
            (with("tools", json!([{"type": "function", "name": "a__b"}, {"type": "namespace", "name": "a", "tools": [{"type": "function", "name": "b"}]}])), 400, "tools[1].tools[0]"),
            (with("tools", json!([{"type": "function", "name": "bad name"}])), 400, "tools[0]"),
            (with("input", json!([{"type": "item_reference", "id": "x"}])), 400, "input[0]"),
            (with("input", json!([{"type": "function_call_output", "call_id": "c", "output": "x"}])), 400, "input[0].call_id"),
            (with("input", json!([call("c")])), 400, "input"),
            (with("input", json!([call("c"), {"role": "user", "content": "x"}])), 400, "input[1]"),
            (with("input", json!([call("c"), call("c")])), 400, "input[1].call_id"),
            (with("input", json!([{"type": "reasoning", "summary": [], "encrypted_content": "gAAA"}])), 400, "input[0].encrypted_content"),
            (with("input", json!([{"role": "user", "content": [{"type": "input_image", "image_url": "x"}]}])), 400, "input[0].content[0]"),
            (with("input", json!([{"type": "custom_tool_call", "call_id": "c", "name": "apply_patch", "input": ""}])), 400, "input[0].type"),
            (with("input", json!([])), 400, "input"),
        ] {
            let e = Request::parse(&body, "qwen4", || 1).err().unwrap_or_else(|| panic!("accepted {body}"));
            assert_eq!((e.status, e.param.as_deref()), (status, Some(param)), "{body}: {e:?}");
        }
        // Check exact error codes for reasoning.summary and parallel_tool_calls.
        assert_eq!(Request::parse(&with("parallel_tool_calls", json!(false)), "qwen4", || 1).err().unwrap().code, "unsupported_value");
        assert_eq!(Request::parse(&with("parallel_tool_calls", json!("false")), "qwen4", || 1).err().unwrap().code, "invalid_value");
        assert_eq!(Request::parse(&with("reasoning", json!("high")), "qwen4", || 1).err().unwrap().code, "invalid_value");
        assert_eq!(Request::parse(&with("reasoning", json!({"summary": 123})), "qwen4", || 1).err().unwrap().code, "invalid_value");
        assert_eq!(Request::parse(&with("reasoning", json!({"summary": "detailed"})), "qwen4", || 1).err().unwrap().code, "unsupported_value");
        assert!(Request::parse(&with("reasoning", json!({"summary": "auto"})), "qwen4", || 1).is_ok());
        assert!(Request::parse(&with("reasoning", json!({"summary": null})), "qwen4", || 1).is_ok());
        // The request's own settings win over the release's sampling and the cap.
        let r = Request::parse(&json!({"model": "qwen4", "input": "hi", "temperature": 0, "max_output_tokens": 9, "thinking_token_budget": 12}), "qwen4", || 1).unwrap();
        assert_eq!((r.sampling, r.max_output, r.think_budget), (None, Some(9), Some(12)));
    }

    #[test]
    fn a_namespace_cannot_multiply_its_text() {
        let member = |n: &str| json!({"type": "function", "name": n});
        let parse = |tools: Value| Request::parse(&json!({"model": "qwen4", "input": "hi", "tools": tools}), "qwen4", || 1);
        let space = |name: &str, desc: &str, n: usize| json!([{"type": "namespace", "name": name, "description": desc, "tools": (0..n).map(|i| member(&format!("f{i}"))).collect::<Vec<_>>()}]);
        // A 1 MiB description in 3 members (and once itself) is at the limit without the names, so past it with them.
        let mib = "d".repeat(1 << 20);
        let e = parse(space("ns", &mib, 3)).err().unwrap();
        assert_eq!((e.status, e.param.as_deref()), (400, Some("tools[0].tools[2]")), "{}", e.message.len());
        assert!(e.message.len() < 200);
        assert!(parse(space("ns", &mib, 2)).is_ok());
        // The default namespace's description goes into no member.
        let r = parse(space(DEFAULT_NAMESPACE, &mib, 100)).unwrap();
        assert!(r.tools[0]["function"].get("description").is_none());
        // Names: 128 bytes at most, a namespace's too.
        let (ok, long) = ("n".repeat(MAX_TOOL_NAME), "n".repeat(MAX_TOOL_NAME + 1));
        assert!(parse(space(&ok, "", 2)).is_ok());
        assert!(parse(json!([member(&ok)])).is_ok());
        assert_eq!(parse(space(&long, "", 1)).err().unwrap().param.as_deref(), Some("tools[0].tools[0]"));
        assert_eq!(parse(json!([member(&long)])).err().unwrap().param.as_deref(), Some("tools[0]"));
    }

    #[test]
    fn strict_tools_fail_before_generation_on_both_transports() {
        for stream in [false, true] {
            for strict in [json!(true), json!(1), json!("false")] {
                let f = json!({"type":"function","name":"f","strict":strict,"parameters":{"type":"object","required":["x"],"properties":{"x":{"type":"string"}},"additionalProperties":false}});
                let plain = json!({"type":"function","name":"plain"});
                for (tools, param) in [(json!([plain, f]), "tools[1].strict"), (json!([{"type":"namespace","name":"ns","tools":[plain, f]}]), "tools[0].tools[1].strict")] {
                    let body = json!({"model":"qwen4","input":"hi","stream":stream,"tools":tools});
                    let (a, jobs) = app(None);
                    let (status, wire, job) = exchange(a, jobs, &post(&body), vec![], "stop");
                    assert!(status.contains(" 400 ") && job.is_none(), "{status} {wire}");
                    let error = &serde_json::from_str::<Value>(&wire).unwrap()["error"];
                    assert_eq!(error["param"], param);
                    assert_eq!(error["code"], if strict == true { "unsupported_value" } else { "invalid_value" });
                }
            }
        }
    }

    #[test]
    fn false_and_null_preserve_the_same_tools_as_omission() {
        let f = json!({"type":"function","name":"f"});
        let mut tools = json!([f, {"type":"namespace","name":"ns","tools":[f]}]);
        let (expected, _) = convert_tools(Some(&tools)).unwrap();
        for v in [json!(false), Value::Null] {
            tools[0]["strict"] = v.clone();
            tools[1]["tools"][0]["strict"] = v.clone();
            assert_eq!(convert_tools(Some(&tools)).unwrap().0, expected);
            assert_eq!(echo_tools(Some(&tools)), tools);
        }
    }

    #[test]
    fn the_echoed_tools_hold_only_the_fields_read() {
        let f = json!({"type": "function", "name": "f", "description": "d", "strict": false, "parameters": {"type": "object"}});
        let mut junk = f.clone();
        junk["x_blob"] = json!("junk");
        junk["tools"] = json!(["junk"]);
        let ns = json!([{"type": "namespace", "name": "n", "description": "e", "tools": [junk], "parameters": "junk", "strict": "junk"}, junk]);
        assert_eq!(echo_tools(Some(&ns)), json!([{"type": "namespace", "name": "n", "description": "e", "tools": [f]}, f]));
        assert_eq!((echo_tools(None), echo_tools(Some(&Value::Null))), (json!([]), json!([])));
    }

    #[test]
    fn call_ids_are_matched_in_any_order() {
        let call = |id: &str| json!({"type": "function_call", "call_id": id, "name": "f", "arguments": "{}"});
        let out = |id: &str| json!({"type": "function_call_output", "call_id": id, "output": "x"});
        let parse = |items: Vec<Value>| convert_input(Some(&Value::Array(items)), None);
        assert_eq!(parse(vec![call("a"), call("b"), call("c"), out("c"), out("a"), out("b")]).unwrap().len(), 4);
        for (items, param, message) in [
            // The first call without an output is the one named, whatever was answered.
            (vec![call("a"), call("b"), call("c"), out("a")], "input", "function_call \"b\" has no function_call_output"),
            (vec![call("b"), call("a"), json!({"role": "user", "content": "x"})], "input[2]", "function_call \"b\" has no function_call_output before this item"),
            (vec![call("a"), out("a"), out("a")], "input[2].call_id", "call_id \"a\" answers a call that already has an output"),
            (vec![call("a"), out("z")], "input[1].call_id", "call_id \"z\" answers no earlier function_call"),
            (vec![call("a"), out("a"), call("a")], "input[2].call_id", "call_id \"a\" is used twice"),
        ] {
            let e = parse(items).err().unwrap();
            assert_eq!((e.param.as_deref(), e.message.as_str()), (Some(param), message));
        }
        // Many calls, answered from the last: linear, so this ends at once.
        let n = 50_000;
        let ids: Vec<String> = (0..n).map(|i| format!("c{i}")).collect();
        assert_eq!(parse(ids.iter().map(|c| call(c)).chain(ids.iter().rev().map(|c| out(c))).collect()).unwrap().len(), n + 1);
    }

    #[test]
    fn unknown_fields_make_one_short_line() {
        let of = |v: Value| unknown_fields(v.as_object().unwrap());
        assert_eq!(of(json!({"model": "m", "input": "x"})), None);
        assert_eq!(of(json!({"model": "m", "x_a": 1, "x\nb": 2})).unwrap(), r#""x_a", "x\nb""#);
        let many: Map<String, Value> = (0..1000).map(|i| (format!("x{i}{}", "y".repeat(500)), json!(0))).collect();
        let line = unknown_fields(&many).unwrap();
        assert!(line.ends_with(" and 995 more") && line.len() < 400, "{line}");
    }

    #[test]
    fn a_streamed_answer_ends_completed_with_its_items() {
        let c = toy().c;
        let tokens = [text("\nplan it"), vec![c.think_close], text("\n\nAll good.")].concat();
        let body = json!({"model": "qwen4", "input": "hi", "stream": true, "reasoning": {"effort": "high"}});
        let (a, jobs) = app(None);
        let (status, wire, job) = exchange(a, jobs, &post(&body), tokens.clone(), "stop");
        assert!(status.ends_with("200 OK"), "{status}");
        let evs = events(&wire);
        assert_eq!(
            kinds(&evs),
            [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.reasoning_text.done",
                "response.output_item.done",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.completed",
            ]
        );
        assert_eq!(deltas(&evs, "response.reasoning_text.delta"), "\nplan it");
        assert_eq!(deltas(&evs, "response.output_text.delta"), "\n\nAll good.");
        let done = &evs.last().unwrap()["response"];
        let (prompt, budget) = job.unwrap();
        assert_eq!(budget, 256);
        assert_eq!(done["status"], "completed");
        assert_eq!(done["id"], "resp_ab_1");
        assert_eq!(done["output"][0], json!({"type": "reasoning", "id": "rs_ab_1", "summary": [], "content": [{"type": "reasoning_text", "text": "\nplan it"}], "status": "completed"}));
        assert_eq!(done["output"][1]["content"][0]["text"], "\n\nAll good.");
        assert_eq!(done["output"][1]["id"], "msg_ab_1");
        assert_eq!(done["output"].as_array().unwrap().len(), 2);
        assert_eq!(
            done["usage"],
            json!({"input_tokens": prompt.len(), "input_tokens_details": {"cached_tokens": 3}, "output_tokens": tokens.len(), "output_tokens_details": {"reasoning_tokens": 8}, "total_tokens": prompt.len() + tokens.len()})
        );
        assert_eq!((done["temperature"].as_f64(), done["reasoning"]["effort"].as_str(), done["max_output_tokens"].as_u64()), (Some(1.0), Some("high"), Some(256)));
        // Not streamed: the same response object.
        let (a, jobs) = app(None);
        let (status, plain, _) = exchange(a, jobs, &post(&json!({"model": "qwen4", "input": "hi", "reasoning": {"effort": "high"}})), tokens, "stop");
        assert!(status.ends_with("200 OK"), "{status}");
        let plain: Value = serde_json::from_str(&plain).unwrap();
        assert_eq!((&plain["output"], &plain["usage"], &plain["status"]), (&done["output"], &done["usage"], &done["status"]));
    }

    #[test]
    fn concurrent_chat_and_responses_reserve_their_seeds_before_queueing() {
        for explicit in [false, true] {
            let (a, jobs) = app_with_capacity(None, 4);
            assert_ne!(a.default_seed(1), a.default_seed((1 << 24) + 1));
            let barrier = std::sync::Barrier::new(4);
            std::thread::scope(|scope| {
                for i in 0..4 {
                    let (app, gate) = (&a, &barrier);
                    scope.spawn(move || {
                        let mut body = json!({"model":"qwen4", "temperature":1});
                        let path = if i % 2 == 0 {
                            body["messages"] = json!([{"role":"user","content":"go"}]);
                            "/v1/chat/completions"
                        } else {
                            body["input"] = json!("go");
                            "/v1/responses"
                        };
                        if explicit {
                            body["seed"] = json!(42);
                        }
                        gate.wait();
                        let wire = crate::tests::post(app, path, &body.to_string());
                        assert!(wire.starts_with("HTTP/1.1 200"), "{wire}");
                    });
                }
                let mut seeds = std::collections::HashSet::new();
                for _ in 0..4 {
                    let job = jobs.recv_timeout(Duration::from_secs(3)).unwrap().unwrap();
                    seeds.insert(job.sampling.unwrap().2);
                    job.tx.send(Event::Done { finish: "stop", cached: 0 }).unwrap();
                }
                if explicit {
                    assert_eq!(seeds, std::collections::HashSet::from([42]));
                } else {
                    assert_eq!(seeds.len(), 4);
                }
            });
        }
    }

    #[test]
    fn silent_responses_finish_incomplete_without_worker_acknowledgement() {
        for stream in [false, true] {
            let (mut a, jobs) = app(None);
            a.limits.time = Some(Duration::from_millis(50));
            let body = json!({"model":"qwen4","input":"go","stream":stream}).to_string();
            std::thread::scope(|scope| {
                let request = scope.spawn(|| crate::tests::post(&a, "/v1/responses", &body));
                let job = jobs.recv_timeout(Duration::from_secs(2)).unwrap().unwrap();
                job.tx.send(Event::Token(10)).unwrap();
                let wire = request.join().unwrap();
                assert!(job.halt.load(std::sync::atomic::Ordering::Relaxed));
                assert!(wire.contains(r#""status":"incomplete""#), "{wire}");
            });
        }
    }

    #[test]
    fn direct_tool_calls_spend_no_reasoning_tokens() {
        for stream in [false, true] {
            let c = toy().c;
            let generated = [vec![c.tool_open], text("\n<function=f>\n</function>\n"), vec![c.tool_close]].concat();
            let body = json!({"model":"qwen4","input":"go","reasoning":{"effort":"high"},"tools":[{"type":"function","name":"f"}],"stream":stream});
            let (a, jobs) = app(None);
            let (_, wire, _) = exchange(a, jobs, &post(&body), generated, "stop");
            let obj: Value = if stream { events(&wire).last().unwrap()["response"].clone() } else { serde_json::from_str(&wire).unwrap() };
            assert_eq!(obj["status"], "completed", "{wire}");
            assert_eq!(obj["usage"]["output_tokens_details"]["reasoning_tokens"], 0);
        }
    }

    #[test]
    fn tool_calls_go_out_once_the_batch_parses_and_come_back_as_the_same_prompt() {
        let c = toy().c;
        let call = "\n<function=goals__create_goal>\n<parameter=objective>\nship it\n</parameter>\n</function>\n";
        let generated = [text("plan"), vec![c.think_close, c.tool_open], text(call), vec![c.tool_close]].concat();
        let tools = json!([
            {"type": "function", "name": "exec", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}},
            {"type": "namespace", "name": "goals", "description": "Goal tools.", "tools": [
                {"type": "function", "name": "create_goal", "parameters": {"type": "object", "properties": {"objective": {"type": "string"}}}}]},
        ]);
        let input = json!([{"role": "user", "content": "go"}]);
        let body = json!({"model": "qwen4", "input": input, "tools": tools, "stream": true});
        let (a, jobs) = app(None);
        let (_, wire, job) = exchange(a, jobs, &post(&body), generated.clone(), "stop");
        let evs = events(&wire);
        assert_eq!(
            kinds(&evs),
            [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.reasoning_text.done",
                "response.output_item.done",
                "response.output_item.added",
                "response.function_call_arguments.done",
                "response.output_item.done",
                "response.completed",
            ]
        );
        let fc = json!({"type": "function_call", "id": "fc_ab_1_0", "call_id": "call_ab_1_0", "name": "create_goal", "arguments": "{\"objective\":\"ship it\"}", "status": "completed", "namespace": "goals"});
        let done = &evs.last().unwrap()["response"];
        assert_eq!(done["output"][1], fc);
        assert_eq!(evs[evs.len() - 2]["item"], fc);
        assert_eq!(evs[evs.len() - 2]["output_index"], 1);
        // The client sends the items back with the result: the prompt extends the one generated from.
        let mut next = input.as_array().unwrap().clone();
        next.extend(done["output"].as_array().unwrap().iter().cloned());
        next.push(json!({"type": "function_call_output", "call_id": "call_ab_1_0", "output": "goal set"}));
        let req = Request::parse(&json!({"model": "qwen4", "input": next, "tools": tools}), "qwen4", || 1).unwrap();
        let q = toy();
        let again = q.render(&req.messages, Some(&req.tools), req.opt).unwrap();
        let (prompt, _) = job.unwrap();
        let had = [prompt, generated].concat();
        assert_eq!(&again[..had.len()], &had[..]);
    }

    #[test]
    fn a_completed_tool_name_is_the_same_call_in_every_event() {
        // The model ends both names early. A client may take the name, the call id and the arguments from an item's first event,
        // its argument deltas, their end, its last event or the whole response (chat: from the chunks), so all must agree.
        let c = toy().c;
        let call = |name: &str, key: &str, value: &str| {
            let markup = format!("\n<function={name}>\n<parameter={key}>\n{value}\n</parameter>\n</function>\n");
            [vec![c.tool_open], text(&markup), vec![c.tool_close]].concat()
        };
        let cmd = "printf \"a\\tb\"\nls";
        let model = [text("plan"), vec![c.think_close], call("exec", "cmd", cmd), text("\n"), call("write", "chars", "y")].concat();
        let want = [("exec_command", json!({ "cmd": cmd }).to_string()), ("write_stdin", json!({"chars": "y"}).to_string())];
        let schema = |key: &str| json!({"type": "object", "properties": { key: {"type": "string"} }, "required": [key]});
        let tools = [("exec_command", schema("cmd")), ("write_stdin", schema("chars"))];
        let run = |path: &str, body: Value| {
            let (a, jobs) = app(None);
            let model = model.clone();
            let (status, wire, _) = exchange_with(a, jobs, &post_to(path, &body), move |job| {
                assert_eq!(crate::qwen4engine::tests::send_answer(job, &model), 2);
                "stop"
            });
            assert!(status.ends_with("200 OK"), "{status}: {wire}");
            wire
        };

        let flat: Vec<Value> = tools.iter().map(|(n, s)| json!({"type": "function", "name": n, "parameters": s})).collect();
        let body = |stream: bool| json!({"model": "qwen4", "input": "go", "tools": flat, "stream": stream});
        let evs = events(&run("/v1/responses", body(true)));
        let done = &evs.last().unwrap()["response"];
        assert_eq!(done["status"], "completed", "{done}");
        let calls: Vec<(usize, &Value)> = done["output"].as_array().unwrap().iter().enumerate().filter(|(_, o)| o["type"] == "function_call").collect();
        assert_eq!(calls.len(), 2);
        assert_ne!(calls[0].1["call_id"], calls[1].1["call_id"]);
        for ((index, fc), (name, args)) in calls.into_iter().zip(&want) {
            assert_eq!((fc["name"].as_str(), fc["arguments"].as_str()), (Some(*name), Some(args.as_str())));
            let of = |kind: &str| evs.iter().filter(|e| e["type"] == kind && e["output_index"] == json!(index)).collect::<Vec<_>>();
            let (added, parts) = (of("response.output_item.added"), of("response.function_call_arguments.delta"));
            let (ended, last) = (of("response.function_call_arguments.done"), of("response.output_item.done"));
            assert_eq!((added.len(), ended.len(), last.len()), (1, 1, 1));
            let mut first = fc.clone();
            (first["arguments"], first["status"]) = (json!(""), json!("in_progress"));
            assert_eq!(added[0]["item"], first);
            assert!(parts.iter().all(|e| e["item_id"] == fc["id"]));
            assert_eq!(parts.iter().map(|e| e["delta"].as_str().unwrap()).collect::<String>(), *args);
            assert_eq!((&ended[0]["item_id"], &ended[0]["arguments"]), (&fc["id"], &fc["arguments"]));
            assert_eq!(&last[0]["item"], fc);
        }
        let whole: Value = serde_json::from_str(&run("/v1/responses", body(false))).unwrap();
        assert_eq!(whole["output"], done["output"]);

        let nested: Vec<Value> = tools.iter().map(|(n, s)| json!({"type": "function", "function": {"name": n, "parameters": s}})).collect();
        let body = |stream: bool| json!({"model": "qwen4", "messages": [{"role": "user", "content": "go"}], "tools": nested, "max_tokens": 250, "stream": stream});
        let whole: Value = serde_json::from_str(&run("/v1/chat/completions", body(false))).unwrap();
        assert_eq!(whole["choices"][0]["finish_reason"], "tool_calls", "{whole}");
        let calls = whole["choices"][0]["message"]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.iter().map(|c| (c["function"]["name"].as_str().unwrap(), c["function"]["arguments"].as_str().unwrap().to_string())).collect::<Vec<_>>(), want);
        assert_ne!(calls[0]["id"], calls[1]["id"]);
        let wire = run("/v1/chat/completions", body(true));
        let mut joined: Vec<Value> = Vec::new();
        for data in wire.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|d| *d != "[DONE]") {
            let chunk: Value = serde_json::from_str(data).unwrap();
            for part in chunk["choices"][0]["delta"]["tool_calls"].as_array().into_iter().flatten() {
                let i = part["index"].as_u64().unwrap() as usize;
                if i == joined.len() {
                    let mut part = part.clone();
                    part.as_object_mut().unwrap().remove("index");
                    joined.push(part);
                } else {
                    let more = part["function"]["arguments"].as_str().unwrap();
                    let had = joined[i]["function"]["arguments"].as_str().unwrap().to_string();
                    joined[i]["function"]["arguments"] = json!(had + more);
                }
            }
        }
        assert_eq!(&joined, calls);
    }

    #[test]
    fn calls_that_do_not_parse_go_to_the_client_raw() {
        // An undeclared key, or a call the answer left unclosed: the response completes with the raw text as the arguments
        // (not JSON), which the client reports to the model.
        let c = toy().c;
        let tools = json!([{"type": "function", "name": "f", "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}}]);
        for (raw, close) in [("\n<function=f>\n<parameter=y>\n1\n</parameter>\n</function>\n", true), ("\n<function=f>\n", false)] {
            let tokens = [text("p"), vec![c.think_close, c.tool_open], text(raw), if close { vec![c.tool_close] } else { Vec::new() }].concat();
            let body = json!({"model": "qwen4", "input": "go", "tools": tools, "stream": true});
            let (a, jobs) = app(None);
            let (_, wire, _) = exchange(a, jobs, &post(&body), tokens, "stop");
            let evs = events(&wire);
            let last = evs.last().unwrap();
            assert_eq!(last["type"], "response.completed", "{raw:?}: {last}");
            let fc = &evs[evs.len() - 2]["item"];
            assert_eq!((fc["type"].as_str(), fc["name"].as_str(), fc["arguments"].as_str()), (Some("function_call"), Some("f"), Some(raw)), "{raw:?}");
        }
    }

    #[test]
    fn failed_and_cut_answers_run_no_tool() {
        let c = toy().c;
        let tools = json!([{"type": "function", "name": "f", "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}}]);
        let call = |name: &str| [vec![c.tool_open], text(&format!("\n<function={name}>\n<parameter=x>\n1\n</parameter>\n</function>\n")), vec![c.tool_close]].concat();
        let ran = |evs: &[Value]| evs.iter().any(|e| e["type"] == "response.output_item.done" && e["item"]["type"] == "function_call");
        for (name, tokens, extra) in [
            ("unknown tool", [text("p"), vec![c.think_close], call("g")].concat(), json!({})),
            ("no function name", [text("p"), vec![c.think_close, c.tool_open], text("\nplain\n"), vec![c.tool_close]].concat(), json!({})),
        ] {
            let mut body = json!({"model": "qwen4", "input": "go", "tools": tools, "stream": true});
            body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            let (a, jobs) = app(None);
            let (_, wire, _) = exchange(a, jobs, &post(&body), tokens, "stop");
            let evs = events(&wire);
            let last = evs.last().unwrap();
            assert_eq!((last["type"].as_str(), last["response"]["error"]["code"].as_str()), (Some("response.failed"), Some("invalid_tool_call")), "{name}: {last}");
            assert!(!ran(&evs), "{name}");
        }
        // Cut at max_output_tokens inside a call: incomplete, the text marked so, no call.
        let tokens = [text("p"), vec![c.think_close], text("Writing it"), call("f")].concat();
        let body = json!({"model": "qwen4", "input": "go", "tools": tools, "stream": true, "max_output_tokens": 16});
        let (a, jobs) = app(None);
        let (_, wire, job) = exchange(a, jobs, &post(&body), tokens, "stop");
        assert_eq!(job.unwrap().1, 16);
        let evs = events(&wire);
        let last = evs.last().unwrap();
        assert_eq!(last["type"], "response.incomplete");
        assert_eq!(last["response"]["incomplete_details"]["reason"], "max_output_tokens");
        assert_eq!(last["response"]["output"][1]["status"], "incomplete");
        assert_eq!(last["response"]["output"][1]["content"][0]["text"], "Writing it");
        assert!(!ran(&evs));
    }

    #[test]
    fn catalog_overlong_input_and_the_route_off() {
        let (a, jobs) = app(Some(r#"{"models":[{"slug":"qwen4"}]}"#));
        let (status, body, _) = exchange(a, jobs, "GET /v1/codex/models?client_version=0.178.0 HTTP/1.1\r\nHost: x\r\n\r\n", vec![], "stop");
        assert!(status.ends_with("200 OK"), "{status}");
        assert_eq!(body, r#"{"models":[{"slug":"qwen4"}]}"#);
        let (a, jobs) = app(None);
        let (status, body, job) = exchange(a, jobs, &post(&json!({"model": "qwen4", "input": "x".repeat(9000)})), vec![], "stop");
        assert!(status.contains(" 400 ") && job.is_none(), "{status}");
        assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["error"]["code"], "context_length_exceeded");
        let (status, body, _) = {
            let (a, jobs) = app(None);
            exchange(a, jobs, &post(&json!({"model": "other", "input": "x"})), vec![], "stop")
        };
        assert!(status.contains(" 404 "), "{status}");
        assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["error"]["code"], "model_not_found");
        let (mut a, jobs) = app(None);
        a.responses = None;
        let (status, _, _) = exchange(a, jobs, &post(&json!({"model": "qwen4", "input": "x"})), vec![], "stop");
        assert!(status.contains(" 404 "), "{status}");
        let dir = std::env::temp_dir().join(format!("astral-catalog-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("catalog.json");
        std::fs::write(&path, r#"{ "models": [ {"slug": "qwen4"} ] }"#).unwrap();
        assert_eq!(load_catalog(&path, "qwen4").unwrap(), br#"{"models":[{"slug":"qwen4"}]}"#);
        assert!(load_catalog(&path, "other").is_err());
        std::fs::write(&path, r#"{"models": []}"#).unwrap();
        assert!(load_catalog(&path, "qwen4").is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn responses_enforces_json_content_type_and_cors_allowlist() {
        let payload = json!({"model": "qwen4", "input": "hi", "stream": true}).to_string();
        let bad_req = format!("POST /v1/responses HTTP/1.1\r\nHost: x\r\nOrigin: https://example.invalid\r\nContent-Type: text/plain\r\nContent-Length: {}\r\n\r\n{payload}", payload.len());
        let (a, jobs) = app(None);
        let (status, _, job) = exchange(a, jobs, &bad_req, vec![], "stop");
        assert!(status.starts_with("HTTP/1.1 415 Unsupported Media Type"), "{status}");
        assert!(job.is_none());

        let (mut a, jobs) = app(None);
        a.cors_allowed_origins = vec!["https://codex.example".to_string()];
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let ok_req =
            format!("POST /v1/responses HTTP/1.1\r\nHost: x\r\nOrigin: https://codex.example\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\n\r\n{payload}", payload.len());
        client.write_all(ok_req.as_bytes()).unwrap();
        let worker = std::thread::spawn(move || {
            if let Ok(job) = jobs.recv() {
                let _ = job.tx.send(Event::Done { finish: "stop", cached: 0 });
            }
        });
        let (server, _) = listener.accept().unwrap();
        crate::handle(&a, server).unwrap();
        drop(a);
        worker.join().unwrap();
        let mut wire = String::new();
        client.read_to_string(&mut wire).unwrap();
        assert!(wire.starts_with("HTTP/1.1 200 OK\r\n"), "{wire}");
        assert!(wire.contains("\r\nAccess-Control-Allow-Origin: https://codex.example\r\n"), "{wire}");
        assert!(wire.contains("\r\nVary: Origin\r\n"), "{wire}");
    }

    #[test]
    fn stalled_responses_stream_emits_in_progress_keepalive() {
        let c = toy().c;
        let (mut a, jobs) = app(None);
        a.keepalive = Duration::from_millis(30);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        let req = post(&json!({"model": "qwen4", "input": "hi", "stream": true}));
        client.write_all(req.as_bytes()).unwrap();
        let (server, _) = listener.accept().unwrap();
        let handler = std::thread::spawn(move || crate::handle(&a, server));

        let job = jobs.recv().unwrap();
        std::thread::sleep(Duration::from_millis(90));
        for t in [vec![c.think_close], text("ok")].concat() {
            job.tx.send(Event::Token(t)).unwrap();
        }
        job.tx.send(Event::Done { finish: "stop", cached: 0 }).unwrap();

        let mut wire = String::new();
        client.read_to_string(&mut wire).unwrap();
        handler.join().unwrap().unwrap();
        let (_, body) = wire.split_once("\r\n\r\n").unwrap();
        let evs = events(body);
        let in_progress = evs.iter().filter(|e| e["type"] == "response.in_progress").count();
        assert!(in_progress >= 2, "expected initial + keepalive response.in_progress events: {evs:?}");
        assert_eq!(deltas(&evs, "response.output_text.delta"), "ok");
        assert_eq!(evs.last().unwrap()["type"], "response.completed");
    }

    #[test]
    fn parallel_tool_calls_false_is_rejected_before_generation() {
        for stream in [false, true] {
            let body = json!({"model": "qwen4", "input": "hi", "stream": stream, "parallel_tool_calls": false});
            let (a, jobs) = app(None);
            let (status, wire, job) = exchange(a, jobs, &post(&body), vec![], "stop");
            assert!(status.contains(" 400 ") && job.is_none(), "{status} {wire}");
            let error = &serde_json::from_str::<Value>(&wire).unwrap()["error"];
            assert_eq!(error["code"], "unsupported_value");
            assert_eq!(error["param"], "parallel_tool_calls");
        }
    }

    #[test]
    fn null_tools_echoes_empty_array_in_response() {
        let c = toy().c;
        let tokens = [vec![c.think_close], text("ok")].concat();
        let (a, jobs) = app(None);
        let (status, wire, _) = exchange(a, jobs, &post(&json!({"model": "qwen4", "input": "hi", "tools": null})), tokens, "stop");
        assert!(status.ends_with("200 OK"), "{status} {wire}");
        let resp: Value = serde_json::from_str(&wire).unwrap();
        assert_eq!(resp["tools"], json!([]));
        assert_eq!(resp["parallel_tool_calls"], json!(true));
    }

    #[test]
    fn responses_honors_and_validates_thinking_budget() {
        for key in ["thinking_token_budget", "thinking_budget"] {
            assert_eq!(unknown_fields(json!({"model": "qwen4", "input": "hi", key: 7}).as_object().unwrap()), None);

            // Valid per-request budget reaches Job.think.
            let (a, jobs) = app(None);
            let body = json!({"model": "qwen4", "input": "hi", key: 7}).to_string();
            std::thread::scope(|scope| {
                let req = scope.spawn(|| crate::tests::post(&a, "/v1/responses", &body));
                let job = jobs.recv_timeout(Duration::from_secs(2)).unwrap().unwrap();
                assert_eq!(job.think.as_ref().map(|t| t.budget), Some(7));
                job.tx.send(Event::Done { finish: "stop", cached: 0 }).unwrap();
                let wire = req.join().unwrap();
                assert!(wire.starts_with("HTTP/1.1 200 OK"), "{wire}");
            });

            // Invalid per-request budget returns 400 invalid_value with exact param and submits no job.
            let (a, jobs) = app(None);
            let (status, wire, job) = exchange(a, jobs, &post(&json!({"model": "qwen4", "input": "hi", key: 0})), vec![], "stop");
            assert!(status.contains(" 400 ") && job.is_none(), "{status} {wire}");
            let error = &serde_json::from_str::<Value>(&wire).unwrap()["error"];
            assert_eq!(error["code"], "invalid_value");
            assert_eq!(error["param"], key);
        }
    }

    #[test]
    fn responses_distinguishes_queue_full_and_stopped_worker_503_and_logs() {
        let entries = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = entries.clone();
        let (mut a, jobs) = app(None);
        a.logger = crate::obs::HttpLogger::with_hook(Arc::new(move |e| {
            sink.lock().unwrap().push(e);
        }));
        let send = |a: &App, body: &Value| -> String {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            client.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            client.write_all(post(body).as_bytes()).unwrap();
            let (server, _) = listener.accept().unwrap();
            crate::handle(a, server).unwrap();
            let mut wire = String::new();
            client.read_to_string(&mut wire).unwrap();
            wire
        };

        // Queue full -> 503 server_is_overloaded with Retry-After.
        a.engine.submit(Job::new_for_test(vec![1])).unwrap();
        let req = json!({"model": "qwen4", "input": "hi", "stream": false});
        let wire_full = send(&a, &req);
        let (head, body) = wire_full.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("HTTP/1.1 503 Service Unavailable\r\n"), "{head}");
        assert!(head.lines().any(|l| l == "Retry-After: 1"), "expected Retry-After on queue-full /v1/responses: {head}");
        let v: Value = serde_json::from_str(body).unwrap();
        assert_eq!(v["error"]["code"], "server_is_overloaded", "{v}");

        // Worker stopped -> 503 engine_unavailable with worker-stopped message and no Retry-After.
        drop(jobs);
        let wire_stopped = send(&a, &req);
        let (head, body) = wire_stopped.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("HTTP/1.1 503 Service Unavailable\r\n"), "{head}");
        assert!(!head.contains("Retry-After:"), "stopped worker /v1/responses must omit Retry-After: {head}");
        let v: Value = serde_json::from_str(body).unwrap();
        assert_eq!(v["error"]["code"], "engine_unavailable", "{v}");
        assert!(v["error"]["message"].as_str().is_some_and(|m| m.contains("stopped")), "{v}");

        let logged = entries.lock().unwrap();
        assert_eq!(logged.len(), 2, "{logged:?}");
        assert_eq!((logged[0].path.as_str(), logged[0].status, logged[0].error_code), ("/v1/responses", 503, Some("server_is_overloaded")));
        assert_eq!((logged[1].path.as_str(), logged[1].status, logged[1].error_code), ("/v1/responses", 503, Some("engine_unavailable")));
    }

    #[test]
    fn a_stream_is_counted_by_how_it_ended() {
        let c = toy().c;
        let body = json!({"model": "qwen4", "input": "hi", "tools": [{"type": "function", "name": "f"}], "stream": true});
        let (mut a, jobs) = app(None);
        a.keepalive = Duration::from_millis(50);
        for tokens in [[vec![c.think_close], text("ok")].concat(), [vec![c.think_close, c.tool_open], text("\nplain\n"), vec![c.tool_close]].concat(), Vec::new()] {
            let gone = tokens.is_empty();
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            client.write_all(post(&body).as_bytes()).unwrap();
            let (server, _) = listener.accept().unwrap();
            std::thread::scope(|s| {
                let handler = s.spawn(|| crate::handle(&a, server).unwrap());
                let job = jobs.recv().unwrap();
                if gone {
                    // Hangs up after the first bytes, while the answer is still to come.
                    assert!(client.read(&mut [0; 16]).unwrap() > 0);
                    drop(client);
                } else {
                    for t in tokens {
                        job.tx.send(Event::Token(t)).unwrap();
                    }
                    job.tx.send(Event::Done { finish: "stop", cached: 0 }).unwrap();
                    client.read_to_string(&mut String::new()).unwrap();
                }
                handler.join().unwrap();
            });
        }
        let text = a.metrics.render(0, 0);
        for outcome in ["completed", "invalid_tool_call", "client_disconnected"] {
            assert!(text.contains(&format!("astral_stream_outcomes_total{{route=\"/v1/responses\",outcome=\"{outcome}\"}} 1\n")), "{text}");
        }
    }

    #[test]
    fn preserialized_response_matches_value_json_byte_for_byte_across_all_lifecycle_events() {
        let reference_json = |resp: &Value| -> String {
            let expected = json!({
                "id": resp["id"],
                "object": "response",
                "created_at": resp["created_at"],
                "status": resp["status"],
                "background": false,
                "error": resp["error"],
                "incomplete_details": resp["incomplete_details"],
                "instructions": resp["instructions"],
                "max_output_tokens": resp["max_output_tokens"],
                "model": resp["model"],
                "output": resp["output"],
                "parallel_tool_calls": true,
                "previous_response_id": null,
                "reasoning": resp["reasoning"],
                "store": false,
                "temperature": resp["temperature"],
                "top_p": resp["top_p"],
                "text": { "format": { "type": "text" } },
                "tool_choice": "auto",
                "tools": resp["tools"],
                "truncation": "disabled",
                "usage": resp["usage"],
                "metadata": {},
            });
            expected.to_string()
        };

        let check_raw_sse = |wire_body: &str, want_kinds: &[&str]| {
            let blocks: Vec<&str> = wire_body.split("\n\n").filter(|b| !b.trim().is_empty() && !b.starts_with(':')).collect();
            let mut seen_kinds = Vec::new();
            for block in blocks {
                let (name_line, data_line) = block.split_once('\n').unwrap();
                let kind = name_line.strip_prefix("event: ").unwrap();
                let raw_data = data_line.strip_prefix("data: ").unwrap();
                let parsed: Value = serde_json::from_str(raw_data).unwrap();
                if matches!(kind, "response.created" | "response.in_progress" | "response.incomplete" | "response.failed" | "response.completed") {
                    seen_kinds.push(kind);
                    let ref_envelope =
                        format!("{{\"type\":{},\"sequence_number\":{},\"response\":{}}}", serde_json::to_string(kind).unwrap(), parsed["sequence_number"], reference_json(&parsed["response"]),);
                    assert_eq!(raw_data, ref_envelope, "byte-for-byte mismatch for {kind}");
                }
            }
            for want in want_kinds {
                assert!(seen_kinds.contains(want), "missing expected event {want} in {seen_kinds:?}");
            }
        };

        let c = toy().c;
        let tools = json!([{
            "type": "function",
            "name": "lookup",
            "description": "look up \"item\"\nwith newline",
            "strict": false,
            "parameters": { "type": "object", "properties": { "q": { "type": "string" } }, "required": ["q"] }
        }]);

        // 1. Streaming: response.created + initial + keepalive response.in_progress + response.completed.
        {
            let (mut a, jobs) = app(None);
            a.keepalive = Duration::from_millis(25);
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            client.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            let req = post(&json!({"model": "qwen4", "input": "hi", "instructions": "be \"concise\"\nnow", "tools": tools, "stream": true}));
            client.write_all(req.as_bytes()).unwrap();
            let (server, _) = listener.accept().unwrap();
            let handler = std::thread::spawn(move || crate::handle(&a, server));
            let job = jobs.recv().unwrap();
            std::thread::sleep(Duration::from_millis(75));
            for t in [vec![c.think_close], text("done")].concat() {
                job.tx.send(Event::Token(t)).unwrap();
            }
            job.tx.send(Event::Done { finish: "stop", cached: 2 }).unwrap();
            let mut wire = String::new();
            client.read_to_string(&mut wire).unwrap();
            handler.join().unwrap().unwrap();
            let (_, body) = wire.split_once("\r\n\r\n").unwrap();
            check_raw_sse(body, &["response.created", "response.in_progress", "response.completed"]);
            let in_progress_count = events(body).iter().filter(|e| e["type"] == "response.in_progress").count();
            assert!(in_progress_count >= 2, "expected initial + keepalive response.in_progress");
        }

        // 2. Streaming: response.incomplete (length) with null instructions and null tools -> [].
        {
            let (a, jobs) = app(None);
            let req = post(&json!({"model": "qwen4", "input": "hi", "instructions": null, "tools": null, "stream": true}));
            let (status, body, _) = exchange(a, jobs, &req, [vec![c.think_close], text("cut")].concat(), "length");
            assert!(status.ends_with("200 OK"), "{status}");
            check_raw_sse(&body, &["response.created", "response.in_progress", "response.incomplete"]);
            let last = events(&body).pop().unwrap();
            assert_eq!(last["response"]["instructions"], Value::Null);
            assert_eq!(last["response"]["tools"], json!([]));
            assert_eq!(last["response"]["incomplete_details"], json!({ "reason": "max_output_tokens" }));
        }

        // 3. Streaming: response.failed (engine error) with empty output.
        {
            let (a, jobs) = app(None);
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            client.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            let req = post(&json!({"model": "qwen4", "input": "hi", "tools": tools, "stream": true}));
            client.write_all(req.as_bytes()).unwrap();
            let (server, _) = listener.accept().unwrap();
            let handler = std::thread::spawn(move || crate::handle(&a, server));
            let job = jobs.recv().unwrap();
            job.tx.send(Event::Error("boom".into())).unwrap();
            let mut wire = String::new();
            client.read_to_string(&mut wire).unwrap();
            handler.join().unwrap().unwrap();
            let (_, body) = wire.split_once("\r\n\r\n").unwrap();
            check_raw_sse(body, &["response.created", "response.in_progress", "response.failed"]);
            let last = events(body).pop().unwrap();
            assert_eq!(last["response"]["error"], json!({ "code": "server_error", "message": "boom" }));
            assert_eq!(last["response"]["output"], json!([]));
        }

        // 4. Non-streaming: completed & incomplete byte-for-byte match and exact Content-Length.
        for (finish, want_status, extra_req) in [
            ("stop", "completed", json!({"model": "qwen4", "input": "hi", "instructions": "sys", "tools": tools, "stream": false})),
            ("length", "incomplete", json!({"model": "qwen4", "input": "hi", "instructions": null, "tools": null, "stream": false})),
        ] {
            let (a, jobs) = app(None);
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            client.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            client.write_all(post(&extra_req).as_bytes()).unwrap();
            let (server, _) = listener.accept().unwrap();
            let tokens = [vec![c.think_close], text("hi")].concat();
            let worker = std::thread::spawn(move || {
                let job = jobs.recv().unwrap();
                for t in tokens {
                    job.tx.send(Event::Token(t)).unwrap();
                }
                job.tx.send(Event::Done { finish, cached: 1 }).unwrap();
            });
            crate::handle(&a, server).unwrap();
            worker.join().unwrap();
            let mut wire = String::new();
            client.read_to_string(&mut wire).unwrap();
            let (head, body) = wire.split_once("\r\n\r\n").unwrap();
            assert!(head.starts_with("HTTP/1.1 200 OK\r\n"), "{head}");
            assert!(head.contains(&format!("\r\nContent-Length: {}\r\n", body.len())), "{head}");
            let parsed: Value = serde_json::from_str(body).unwrap();
            assert_eq!(parsed["status"], want_status);
            assert_eq!(body, reference_json(&parsed), "byte-for-byte mismatch for non-streaming {want_status}");
        }
    }
}
